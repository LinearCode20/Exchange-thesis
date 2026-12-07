"""Per-stock experiment: chronological 80/20 split → scale → train → test predictions → metrics.

  * The first 80% of trading days are the TRAINING segment; the last 20% are the TESTING segment.
  * Every model predicts the close of each TESTING day from the 60 days before it.
    Those 60 days are real (known) values, so the test is one-step-ahead and nothing is
    forecast beyond the data.
  * The MinMax scaler is fitted on the training segment only.
  * The tone of a day only uses calls whose report date is before that day (data.daily_tone).
  * The model after the last training epoch is used (no validation split, no selection).
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn

from config import Config, MODEL_SEED_OFFSET
from data import build_features, build_series, daily_tone, fetch_ten_year_chart, load_calls
from metrics import evaluate
from models import RecurrentRegressor

MODEL_KINDS = ("srnn", "gru", "lstm")


def make_windows(features: np.ndarray, targets: range, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Input windows (the `window` days before each target) and the scaled close of each target."""
    X = np.stack([features[i - window : i] for i in targets]).astype(np.float32)
    y = features[list(targets), 0].astype(np.float32)
    return X, y


def train_one(kind: str, X: np.ndarray, y: np.ndarray, n_features: int, cfg: Config, seed: int) -> nn.Module:
    """Adam + MSE on the training windows, for a fixed number of epochs."""
    torch.manual_seed(seed)
    model = RecurrentRegressor(kind, n_features, cfg.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()
    rng = np.random.default_rng(seed + 1)
    X_t, y_t = torch.from_numpy(X), torch.from_numpy(y)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = rng.permutation(len(X))
        epoch_loss = 0.0
        for start in range(0, len(order), cfg.batch):
            idx = torch.from_numpy(order[start : start + cfg.batch])
            optimizer.zero_grad()
            loss = loss_fn(model(X_t[idx]), y_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
            optimizer.step()
            epoch_loss += loss.item() * len(idx)
        print(f"    {kind.upper()} epoch {epoch:2d}/{cfg.epochs}  train MSE {epoch_loss / len(X):.6f}")

    model.eval()
    return model


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray) -> np.ndarray:
    return model(torch.from_numpy(X.astype(np.float32))).numpy()


def run_feature_set(
    key: str,
    n_features: int,
    closes_scaled: np.ndarray,
    tone: np.ndarray,
    train_end: int,
    closes: np.ndarray,
    scale_min: float,
    scale_max: float,
    cfg: Config,
    kinds=MODEL_KINDS,
) -> dict:
    """Trains the three models on one feature set and predicts the testing segment."""
    W = cfg.window
    n = len(closes)
    features = build_features(closes_scaled, tone, n_features)
    X_train, y_train = make_windows(features, range(W, train_end), W)
    X_test, _ = make_windows(features, range(train_end, n), W)
    actual_test = closes[train_end:]

    def unscale(v):
        return v * (scale_max - scale_min) + scale_min

    out = {"metrics": {}, "predictions": {}}
    for kind in kinds:
        print(f"  [{key}] training {kind.upper()} on {len(X_train)} windows")
        model = train_one(kind, X_train, y_train, n_features, cfg, cfg.seed + MODEL_SEED_OFFSET[kind])
        pred = unscale(predict(model, X_test))
        out["predictions"][kind] = pred
        out["metrics"][kind] = evaluate(actual_test, pred)
        m = out["metrics"][kind]
        print(f"    test  RMSE {m['rmse']}  MAE {m['mae']}  MAPE {m['mape']}%  R2 {m['r2']}")
    return out


def train_stock(symbol: str, name: str, cfg: Config, feature_keys, kinds=MODEL_KINDS) -> dict:
    print(f"\n=== {symbol} — {name} ===")
    chart = fetch_ten_year_chart(symbol)
    series = build_series(chart)
    dates = [r[0] for r in series]
    closes = np.array([r[1] for r in series])
    volumes = [r[2] for r in series]
    n = len(closes)
    train_end = n * cfg.split_pct // 100

    scale_min, scale_max = closes[:train_end].min(), closes[:train_end].max()
    closes_scaled = (closes - scale_min) / (scale_max - scale_min)

    calls = load_calls(symbol)
    tone = daily_tone(dates, calls)
    print(f"  {n} trading days ({dates[0]} → {dates[-1]})")
    print(f"  train {train_end} days ({dates[0]} → {dates[train_end - 1]}), "
          f"test {n - train_end} days ({dates[train_end]} → {dates[-1]})")
    print(f"  earnings calls with tone: {len(calls)}")

    features = {}
    for key in feature_keys:
        n_features = 2 if key == "price+transcript" else 1
        result = run_feature_set(key, n_features, closes_scaled, tone, train_end, closes, scale_min, scale_max, cfg, kinds)
        features[key] = {
            "metrics": result["metrics"],
            "test": {
                "dates": dates[train_end:],
                "actual": [round(float(v), 2) for v in closes[train_end:]],
                **{k: [round(float(v), 2) for v in result["predictions"][k]] for k in kinds},
            },
        }

    return {
        "symbol": symbol,
        "companyName": name,
        "currency": "USD",
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "framework": f"PyTorch {torch.__version__}",
        "config": cfg.to_json(),
        "dataPeriod": {"start": dates[0], "end": dates[-1], "years": 10},
        "records": n,
        "split": {
            "trainRecords": train_end,
            "testRecords": n - train_end,
            "trainStart": dates[0],
            "trainEnd": dates[train_end - 1],
            "testStart": dates[train_end],
            "testEnd": dates[-1],
        },
        "history": {
            "dates": dates,
            "close": [round(float(v), 4) for v in closes],
            "volume": volumes,
        },
        "calls": [
            {
                "year": c["year"],
                "quarter": c["quarter"],
                "fiscalDateEnding": c["fiscalDateEnding"],
                "callDate": c["callDate"],
                "reportTime": c.get("reportTime", ""),
                "positive": c["positive"],
                "negative": c["negative"],
                "uncertainty": c["uncertainty"],
                "toneRaw": c["toneRaw"],
                "toneZ": c["toneZ"],
                "tone": c["tone"],
            }
            for c in calls
        ],
        "features": features,
        "stats": stock_stats(closes),
    }


def stock_stats(closes: np.ndarray) -> dict:
    rets = np.diff(closes) / closes[:-1]
    return {
        "annualVolPct": round(float(rets.std(ddof=1) * math.sqrt(252) * 100), 2),
        "totalChangePct": round(float((closes[-1] - closes[0]) / closes[0] * 100), 1),
        "minClose": round(float(closes.min()), 2),
        "maxClose": round(float(closes.max()), 2),
    }
