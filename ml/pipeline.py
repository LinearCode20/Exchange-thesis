"""Per-stock experiment: split → scale → train (with validation) → test → 60-day forecast.

Leakage rules (see the thesis protocol):
  * chronological split: train | validation | test, in time order
  * MinMax scaler fitted on the TRAIN segment only
  * the tone for a day only uses calls dated before that day (data.daily_tone)
  * the 60-day forecast only uses values known on the prediction date
  * the test segment is never used for training or model selection
"""

from __future__ import annotations

import copy
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import torch
import torch.nn as nn

from config import Config, MODEL_SEED_OFFSET
from data import build_features, build_series, daily_tone, fetch_ten_year_chart, load_calls
from metrics import evaluate, persistence
from models import RecurrentRegressor

MODEL_KINDS = ("srnn", "gru", "lstm")


def next_trading_dates(last_day: str, n: int) -> list[str]:
    """The next n weekdays after last_day (no holiday calendar, same as the JS trainer)."""
    out: list[str] = []
    day = datetime.strptime(last_day, "%Y-%m-%d").date()
    while len(out) < n:
        day += timedelta(days=1)
        if day.weekday() < 5:
            out.append(day.isoformat())
    return out


def make_windows(features: np.ndarray, targets_idx: range, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Input windows ending the day before each target, and the scaled close of each target."""
    X = np.stack([features[i - window : i] for i in targets_idx]).astype(np.float32)
    y = features[list(targets_idx), 0].astype(np.float32)
    return X, y


def train_one(kind: str, X_tr, y_tr, X_va, y_va, n_features: int, cfg: Config, seed: int):
    """Train with Adam + MSE; keep the epoch with the lowest validation loss."""
    torch.manual_seed(seed)
    model = RecurrentRegressor(kind, n_features, cfg.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()
    rng = np.random.default_rng(seed + 1)

    X_tr_t, y_tr_t = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
    X_va_t, y_va_t = torch.from_numpy(X_va), torch.from_numpy(y_va)

    best_val, best_state, best_epoch = math.inf, None, 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = rng.permutation(len(X_tr))
        for start in range(0, len(order), cfg.batch):
            idx = torch.from_numpy(order[start : start + cfg.batch])
            optimizer.zero_grad()
            loss = loss_fn(model(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
            optimizer.step()

        if len(X_va) == 0:
            continue  # no validation: keep the last epoch (JS-style protocol)
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(X_va_t), y_va_t))
        if val_loss < best_val:
            best_val, best_state, best_epoch = val_loss, copy.deepcopy(model.state_dict()), epoch

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch, best_val = cfg.epochs, float("nan")
    model.eval()
    return model, {"bestEpoch": best_epoch, "bestValLoss": round(best_val, 6) if best_val == best_val else None}


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray) -> np.ndarray:
    return model(torch.from_numpy(X.astype(np.float32))).numpy()


@torch.no_grad()
def forecast(model: nn.Module, features: np.ndarray, window: int, horizon: int) -> np.ndarray:
    """Iterative forecast: each predicted close is appended to the window.
    The tone (if present) stays at its last known value."""
    n_features = features.shape[1]
    current = features[-window:].copy()
    tone_last = float(features[-1, 1]) if n_features == 2 else None
    out = []
    for _ in range(horizon):
        p = float(predict(model, current[None, :, :])[0])
        out.append(p)
        row = [p] if tone_last is None else [p, tone_last]
        current = np.vstack([current[1:], np.array(row, dtype=np.float32)])
    return np.array(out)


def run_feature_set(
    key: str,
    n_features: int,
    closes_scaled: np.ndarray,
    tone: np.ndarray,
    trainEnd: int,
    closes: np.ndarray,
    scale_min: float,
    scale_max: float,
    cfg: Config,
    kinds=MODEL_KINDS,
):
    W = cfg.window
    n = len(closes)
    features = build_features(closes_scaled, tone, n_features)

    # Validation = the last val_pct% of the TRAIN segment (model selection only).
    val_count = trainEnd * cfg.val_pct // 100
    val_start = trainEnd - val_count
    X_tr, y_tr = make_windows(features, range(W, val_start), W)
    if val_count > 0:
        X_va, y_va = make_windows(features, range(val_start, trainEnd), W)
    else:  # val_pct = 0: train on the whole train segment, no selection
        X_tr, y_tr = make_windows(features, range(W, trainEnd), W)
        X_va, y_va = np.empty((0, W, n_features), np.float32), np.empty((0,), np.float32)
    X_te, _ = make_windows(features, range(trainEnd, n), W)

    def unscale(v):
        return v * (scale_max - scale_min) + scale_min

    testActual = closes[trainEnd:]
    results = {"metrics": {}, "testPreds": {}, "future": {}, "training": {}}
    for kind in kinds:
        print(f"  [{key}] training {kind.upper()} ({len(X_tr)} train / {len(X_va)} val windows)")
        model, info = train_one(kind, X_tr, y_tr, X_va, y_va, n_features, cfg, cfg.seed + MODEL_SEED_OFFSET[kind])
        test_pred = unscale(predict(model, X_te))
        results["testPreds"][kind] = test_pred
        results["metrics"][kind] = evaluate(testActual, test_pred)
        results["future"][kind] = np.round(unscale(forecast(model, features, W, cfg.horizon)), 2)
        results["training"][kind] = info
        m = results["metrics"][kind]
        print(f"    best epoch {info['bestEpoch']}  test RMSE {m['rmse']}  MAE {m['mae']}  MAPE {m['mape']}%  R2 {m['r2']}")
    return results


def stock_stats(closes: np.ndarray) -> dict:
    rets = np.diff(closes) / closes[:-1]
    return {
        "annualVolPct": round(float(rets.std(ddof=1) * math.sqrt(252) * 100), 2),
        "totalChangePct": round(float((closes[-1] - closes[0]) / closes[0] * 100), 1),
        "minClose": round(float(closes.min()), 2),
        "maxClose": round(float(closes.max()), 2),
    }


def train_stock(symbol: str, name: str, cfg: Config, feature_keys, kinds=MODEL_KINDS) -> dict:
    print(f"\n=== {symbol} — {name} ===")
    chart = fetch_ten_year_chart(symbol)
    series = build_series(chart)
    dates = [r[0] for r in series]
    closes = np.array([r[1] for r in series])
    volumes = [r[2] for r in series]
    n = len(closes)
    print(f"  {n} trading days ({dates[0]} → {dates[-1]})")

    trainEnd = n * cfg.split_pct // 100
    scale_min, scale_max = closes[:trainEnd].min(), closes[:trainEnd].max()
    closes_scaled = (closes - scale_min) / (scale_max - scale_min)

    calls = load_calls(symbol)
    tone = daily_tone(dates, calls)
    print(f"  split: train {trainEnd} ({dates[0]} → {dates[trainEnd - 1]}), test {n - trainEnd} ({dates[trainEnd]} → {dates[-1]})")
    print(f"  transcript calls available: {len(calls)}")

    runs = {}
    for key in feature_keys:
        n_features = 2 if key == "price+transcript" else 1
        runs[key] = run_feature_set(key, n_features, closes_scaled, tone, trainEnd, closes, scale_min, scale_max, cfg, kinds)

    primary_key = "price+transcript" if "price+transcript" in runs else "price"
    primary = runs[primary_key]
    ablation = runs.get("price")
    testActual = closes[trainEnd:]
    persist = persistence(testActual, closes[trainEnd - 1 : n - 1])
    print(f"  PERSIST  RMSE {persist['rmse']}  MAE {persist['mae']}  MAPE {persist['mape']}%  R2 {persist['r2']}")

    def round2(arr):
        return [round(float(v), 2) for v in arr]

    last_day = dates[-1]
    artifact = {
        "symbol": symbol,
        "companyName": name,
        "currency": "USD",
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "framework": f"PyTorch {torch.__version__}",
        "config": cfg.to_json(),
        "features": primary_key,
        "transcriptCalls": [
            {
                "year": c["year"],
                "quarter": c["quarter"],
                "callDate": c["callDate"],
                "dateSource": c["dateSource"],
                "tone": c["tone"],
                "uncertainty": c["uncertainty"],
            }
            for c in calls
        ],
        "dataPeriod": {"start": dates[0], "end": last_day, "years": 10},
        "records": n,
        "split": {
            "trainRecords": trainEnd,
            "testRecords": n - trainEnd,
            "trainStart": dates[0],
            "trainEnd": dates[trainEnd - 1],
            "testStart": dates[trainEnd],
            "testEnd": last_day,
        },
        "history": {
            "dates": dates,
            "close": [round(v, 4) for v in closes.tolist()],
            "volume": volumes,
        },
        "metrics": primary["metrics"],
        "testSeries": {
            "dates": dates[trainEnd:],
            "actual": round2(testActual),
            **{k: round2(primary["testPreds"][k]) for k in kinds},
        },
        "future": {
            "dates": next_trading_dates(last_day, cfg.horizon),
            **{k: primary["future"][k].tolist() for k in kinds},
        },
        "metricsPriceOnly": ablation["metrics"] if ablation else None,
        "futurePriceOnly": {k: ablation["future"][k].tolist() for k in kinds} if ablation else None,
        "testSeriesPriceOnly": (
            {k: round2(ablation["testPreds"][k]) for k in kinds} if ablation else None
        ),
        "persistence": persist,
        "training": primary["training"],
        "stats": stock_stats(closes),
    }
    return artifact
