"""Per-stock experiment.

Chronological layout (see config.py):
    training   = days [window, val_start)        fits the weights
    validation = days [val_start, train_end)     chooses the best epoch (and tunes hyperparameters)
    testing    = days [train_end, n)             reported once per run; never used for any choice

Scaling is done per input window: for the prediction of day i, the 60 days before it are scaled
to [0, 1] with THEIR OWN min and max, and the target (close of day i) is scaled with the same two
numbers. The prediction is turned back into a price with those numbers. Only past data is used, so
no future information leaks in, and prices that move outside the training range (for example a long
rally) stay representable.

* Every testing day is predicted one step ahead from the `window` real trading days before it.
* The tone of a day only uses calls whose report date is before that day (data.daily_tone).
* Each model is trained with several seeds (config.SEEDS); the reported numbers are mean ± std.
"""

from __future__ import annotations

import copy
import math
import statistics
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn

from config import EXPECTED_QUARTERS, SEEDS, Config, MODEL_SEED_OFFSET
from data import daily_tone, load_calls, load_prices, tone_coverage
from metrics import evaluate
from models import RecurrentRegressor

MODEL_KINDS = ("srnn", "gru", "lstm")
MIN_RANGE = 1e-8  # a flat window (max == min) is scaled with range 1 instead of dividing by zero


def split_bounds(n: int, cfg: Config) -> tuple[int, int]:
    """(val_start, train_end). Training = [window, val_start); validation = [val_start, train_end);
    testing = [train_end, n)."""
    train_end = n * cfg.split_pct // 100
    val_start = train_end - n * cfg.val_pct // 100
    return val_start, train_end


def window_samples(closes: np.ndarray, tone: np.ndarray, targets: range, window: int, n_features: int):
    """Inputs, scaled targets and the (min, range) of each window, for the given target days.

    For target day i the input is the `window` days before it. Its closes are scaled with that
    window's own min and max; the tone (if used) is already in [-1, 1]."""
    X = np.zeros((len(targets), window, n_features), dtype=np.float32)
    y = np.zeros(len(targets), dtype=np.float32)
    lo = np.zeros(len(targets))
    span = np.zeros(len(targets))
    for k, i in enumerate(targets):
        past = closes[i - window : i]
        lo_k = past.min()
        span_k = max(past.max() - lo_k, MIN_RANGE)
        X[k, :, 0] = (past - lo_k) / span_k
        if n_features == 2:
            X[k, :, 1] = tone[i - window : i]
        y[k] = (closes[i] - lo_k) / span_k
        lo[k], span[k] = lo_k, span_k
    return X, y, lo, span


def train_one(kind, X_tr, y_tr, X_va, y_va, n_features: int, cfg: Config, seed: int):
    """Adam + MSE on the training windows. After every epoch the training and validation MSE are
    recorded. The weights of the epoch with the lowest VALIDATION MSE are returned."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = RecurrentRegressor(kind, n_features, cfg.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()
    rng = np.random.default_rng(seed + 1)
    X_t, y_t = torch.from_numpy(X_tr), torch.from_numpy(y_tr)
    Xv_t, yv_t = torch.from_numpy(X_va), torch.from_numpy(y_va)

    history = []
    best_val, best_state, best_epoch = math.inf, None, 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = rng.permutation(len(X_tr))
        running = 0.0
        for start in range(0, len(order), cfg.batch):
            idx = torch.from_numpy(order[start : start + cfg.batch])
            optimizer.zero_grad()
            loss = loss_fn(model(X_t[idx]), y_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
            optimizer.step()
            running += loss.item() * len(idx)
        train_mse = running / len(X_tr)
        val_mse = _mse(model, Xv_t, yv_t)
        history.append({"epoch": epoch, "trainMse": round(train_mse, 6), "valMse": round(val_mse, 6)})
        if val_mse < best_val:
            best_val, best_state, best_epoch = val_mse, copy.deepcopy(model.state_dict()), epoch

    model.load_state_dict(best_state)
    model.eval()
    return model, {"bestEpoch": best_epoch, "bestValMse": round(best_val, 6), "history": history}


@torch.no_grad()
def _mse(model: nn.Module, X: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    return float(nn.functional.mse_loss(model(X), y))


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray) -> np.ndarray:
    return model(torch.from_numpy(X.astype(np.float32))).numpy()


def _aggregate(per_seed: list[dict]) -> tuple[dict, dict]:
    keys = ("rmse", "mae", "mape", "r2")
    mean = {k: round(statistics.fmean(m[k] for m in per_seed), 4) for k in keys}
    std = {k: round(statistics.stdev(m[k] for m in per_seed), 4) if len(per_seed) > 1 else 0.0 for k in keys}
    return mean, std


def run_feature_set(
    key: str,
    n_features: int,
    closes: np.ndarray,
    tone: np.ndarray,
    val_start: int,
    train_end: int,
    cfg: Config,
    seeds=SEEDS,
    kinds=MODEL_KINDS,
) -> dict:
    W = cfg.window
    n = len(closes)
    train_idx, val_idx, test_idx = range(W, val_start), range(val_start, train_end), range(train_end, n)
    X_tr, y_tr, _, _ = window_samples(closes, tone, train_idx, W, n_features)
    X_va, y_va, _, _ = window_samples(closes, tone, val_idx, W, n_features)
    X_te, _, lo_te, span_te = window_samples(closes, tone, test_idx, W, n_features)
    actual_test = closes[train_end:]

    per_seed = {k: [] for k in kinds}
    loss = {k: [] for k in kinds}
    test_preds = {}  # predictions of the first seed (representative run, used for the charts)
    for s_index, seed in enumerate(seeds):
        for kind in kinds:
            print(f"  [{key}] seed {seed} {kind.upper()}: train {len(X_tr)} / val {len(X_va)} windows")
            model, info = train_one(kind, X_tr, y_tr, X_va, y_va, n_features, cfg, seed + MODEL_SEED_OFFSET[kind])
            pred = predict(model, X_te) * span_te + lo_te  # back to prices, window by window
            metrics = evaluate(actual_test, pred)
            per_seed[kind].append({"seed": seed, **metrics, "bestEpoch": info["bestEpoch"]})
            loss[kind].append({"seed": seed, "bestEpoch": info["bestEpoch"], "history": info["history"]})
            if s_index == 0:
                test_preds[kind] = pred
            print(f"    best epoch {info['bestEpoch']}  val MSE {info['bestValMse']}  "
                  f"test RMSE {metrics['rmse']}  R2 {metrics['r2']}")

    mean, std = {}, {}
    for kind in kinds:
        mean[kind], std[kind] = _aggregate(per_seed[kind])
    return {"metrics": mean, "metricsStd": std, "perSeed": per_seed, "loss": loss, "testPreds": test_preds}


def stock_stats(closes: np.ndarray) -> dict:
    rets = np.diff(closes) / closes[:-1]
    return {
        "annualVolPct": round(float(rets.std(ddof=1) * math.sqrt(252) * 100), 2),
        "totalChangePct": round(float((closes[-1] - closes[0]) / closes[0] * 100), 1),
        "minClose": round(float(closes.min()), 2),
        "maxClose": round(float(closes.max()), 2),
    }


def train_stock(symbol: str, name: str, cfg: Config, feature_keys, kinds=MODEL_KINDS, seeds=SEEDS) -> dict:
    print(f"\n=== {symbol} — {name} ===")
    rows = load_prices(symbol)
    dates = [r[0] for r in rows]
    closes = np.array([r[1] for r in rows])
    volumes = [r[2] for r in rows]
    n = len(closes)
    val_start, train_end = split_bounds(n, cfg)

    calls = load_calls(symbol)
    coverage = tone_coverage(dates, calls, EXPECTED_QUARTERS)
    tone = daily_tone(dates, calls)
    print(f"  {n} trading days ({dates[0]} → {dates[-1]})")
    print(f"  training   {dates[cfg.window]} → {dates[val_start - 1]}  ({val_start - cfg.window} windows)")
    print(f"  validation {dates[val_start]} → {dates[train_end - 1]}  ({train_end - val_start} windows)")
    print(f"  testing    {dates[train_end]} → {dates[-1]}  ({n - train_end} days)")
    print(f"  earnings calls with a tone: {len(calls)} / {EXPECTED_QUARTERS} expected")

    features = {}
    for key in feature_keys:
        n_features = 2 if key == "price+transcript" else 1
        result = run_feature_set(key, n_features, closes, tone, val_start, train_end, cfg, seeds=seeds, kinds=kinds)
        features[key] = {
            "metrics": result["metrics"],
            "metricsStd": result["metricsStd"],
            "perSeed": result["perSeed"],
            "loss": result["loss"],
            "test": {
                "dates": dates[train_end:],
                "actual": [round(float(v), 2) for v in closes[train_end:]],
                **{k: [round(float(v), 2) for v in result["testPreds"][k]] for k in kinds},
            },
        }

    return {
        "symbol": symbol,
        "companyName": name,
        "currency": "USD",
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "framework": f"PyTorch {torch.__version__}",
        "config": cfg.to_json(),
        "scaling": "per input window (min and max of the 60 days before each prediction)",
        "seeds": list(seeds),
        "dataPeriod": {"start": dates[0], "end": dates[-1], "years": 10},
        "records": n,
        "split": {
            "trainRecords": val_start - cfg.window,
            "validationRecords": train_end - val_start,
            "testRecords": n - train_end,
            "trainStart": dates[cfg.window],
            "trainEnd": dates[val_start - 1],
            "validationStart": dates[val_start],
            "validationEnd": dates[train_end - 1],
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
        "transcriptCoverage": coverage,
        "features": features,
        "stats": stock_stats(closes),
    }
