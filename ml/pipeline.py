"""Per-stock experiment.

Chronological layout (see config.py):
    training   = days [window, val_start)        fits the weights
    validation = days [val_start, train_end)     chooses the best epoch (and tunes hyperparameters)
    testing    = days [train_end, n)             reported once per run; never used for any choice

Target: the NEXT-DAY RETURN (%), not the price. A model that predicts the price level can score well
by copying yesterday's close ("tomorrow = today"); with a return target that shortcut is worth
nothing, so the three models have to learn the size and direction of the move. The predicted return
is turned back into a price with the last known close: price = close_before * (1 + return / 100).

Inputs for each of the `window` days before the target day:
    0. daily return (%), divided by the standard deviation of TRAINING returns (clipped at ±10)
    1. position of the close inside the window's own min–max range, in [0, 1] (trend context)
    2. earnings-call tone in [-1, 1]  (only for the "price+transcript" feature set)
Only past data is used: the return scale comes from the training days, the window from earlier days.

Two kinds of test predictions:
* 1 day ahead: every testing day is predicted from the `window` real days before it.
* h days ahead (config.HORIZONS): from each forecast origin the model is rolled forward h days on its
  OWN predictions (recursive forecast; the tone is held at its value on the origin day). Errors build
  up over the horizon, so this is where the three architectures differ visibly.
* The tone only uses calls that were public before the predicted day (data.daily_tone): an after-close
  call is used for the next day's close, the day the market reacts to it.
* The 1-day metrics are also reported for the days right after each call and for all other days.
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

from config import EXPECTED_QUARTERS, FEATURE_SETS, HORIZONS, POST_CALL_DAYS, SEEDS, Config, MODEL_SEED_OFFSET
from data import daily_tone, load_calls, load_prices, post_call_mask, tone_coverage
from metrics import evaluate
from models import RecurrentRegressor

MODEL_KINDS = ("srnn", "gru", "lstm")
MIN_RANGE = 1e-8  # a flat window (max == min) is scaled with range 1 instead of dividing by zero
RETURN_CLIP = 10.0  # inputs: scaled returns beyond ±10 standard deviations are clipped


def split_bounds(n: int, cfg: Config) -> tuple[int, int]:
    """(val_start, train_end). Training = [window, val_start); validation = [val_start, train_end);
    testing = [train_end, n)."""
    train_end = n * cfg.split_pct // 100
    val_start = train_end - n * cfg.val_pct // 100
    return val_start, train_end


def returns_pct(closes: np.ndarray) -> np.ndarray:
    """Daily return (%) of every day; day 0 has no previous close and gets 0."""
    r = np.zeros(len(closes))
    r[1:] = (closes[1:] / closes[:-1] - 1.0) * 100.0
    return r


def return_scale(closes: np.ndarray, end: int) -> float:
    """Standard deviation of the daily returns (%) of days [1, end): computed on TRAINING days only."""
    return float(max(returns_pct(closes)[1:end].std(ddof=1), MIN_RANGE))


def _features(buf: np.ndarray, tone_buf: np.ndarray | None, scale: float, n_features: int) -> np.ndarray:
    """Model inputs from closes buf (N, window + 1): the window's days plus the day before them.

    Shared by the training windows and the recursive forecast, so both see identical inputs."""
    rets = (buf[:, 1:] / buf[:, :-1] - 1.0) * 100.0 / scale
    past = buf[:, 1:]
    lo = past.min(axis=1, keepdims=True)
    span = np.maximum(past.max(axis=1, keepdims=True) - lo, MIN_RANGE)
    X = np.zeros((buf.shape[0], buf.shape[1] - 1, n_features), dtype=np.float32)
    X[:, :, 0] = np.clip(rets, -RETURN_CLIP, RETURN_CLIP)
    if n_features >= 2:
        X[:, :, 1] = (past - lo) / span
    if n_features >= 3 and tone_buf is not None:
        X[:, :, 2] = tone_buf
    return X


def window_samples(closes: np.ndarray, tone: np.ndarray, targets: range, window: int, n_features: int,
                   scale: float = 1.0):
    """Inputs, scaled return targets, the close before each target day, and the scale.

    For target day i the input is the `window` days before it (i - window .. i - 1); the target is
    the return of day i divided by `scale`. Predicted price = base * (1 + y * scale / 100)."""
    idx = np.asarray(list(targets), dtype=int)
    if len(idx) and idx.min() < window + 1:
        raise ValueError(f"target day {idx.min()} has no full window (first usable day: {window + 1})")
    offsets = np.arange(-window - 1, 0)  # closes i - window - 1 .. i - 1
    buf = closes[idx[:, None] + offsets]
    tone_buf = tone[idx[:, None] + offsets[1:]]
    X = _features(buf, tone_buf, scale, n_features)
    y = ((closes[idx] / closes[idx - 1] - 1.0) * 100.0 / scale).astype(np.float32)
    base = closes[idx - 1].astype(float)
    return X, y, base, np.full(len(idx), scale)


def to_price(base: np.ndarray, y_scaled: np.ndarray, scale: float) -> np.ndarray:
    return base * (1.0 + y_scaled * scale / 100.0)


@torch.no_grad()
def rollout(model: nn.Module, closes: np.ndarray, tone: np.ndarray, origins: np.ndarray, window: int,
            n_features: int, scale: float, steps: int) -> np.ndarray:
    """Recursive forecast: from each origin day o (last known close) predict days o+1 .. o+steps,
    feeding each predicted close back in as if it were real. Returns prices, shape (len(origins), steps).
    The tone of the forecast days is held at the origin day's value (no future calls are known)."""
    model.eval()
    offsets = np.arange(-window, 1)  # closes o - window .. o
    buf = closes[origins[:, None] + offsets].astype(float)
    tone_buf = tone[origins[:, None] + offsets[1:]].astype(float)
    out = np.zeros((len(origins), steps))
    for step in range(steps):
        X = _features(buf, tone_buf, scale, n_features)
        y = model(torch.from_numpy(X)).numpy().astype(float)
        nxt = to_price(buf[:, -1], y, scale)
        out[:, step] = nxt
        buf = np.concatenate([buf[:, 1:], nxt[:, None]], axis=1)
        tone_buf = np.concatenate([tone_buf[:, 1:], tone_buf[:, -1:]], axis=1)
    return out


def horizon_predictions(paths: np.ndarray, first_origin: int, test_start: int, n: int, h: int) -> np.ndarray:
    """h-day-ahead prediction of every testing day i: step h of the path that started at origin i - h."""
    rows = np.arange(test_start, n) - h - first_origin
    return paths[rows, h - 1]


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
    keys = [k for k in ("rmse", "mae", "mape", "r2", "da") if k in per_seed[0]]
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
    post_call=None,
) -> dict:
    """Trains every model and seed on one feature set. `post_call` marks the testing days inside the
    reaction window of an earnings call (see data.post_call_mask); those days get their own metrics."""
    W = cfg.window
    n = len(closes)
    scale = return_scale(closes, val_start)  # training days only
    train_idx, val_idx, test_idx = range(W + 1, val_start), range(val_start, train_end), range(train_end, n)
    X_tr, y_tr, _, _ = window_samples(closes, tone, train_idx, W, n_features, scale)
    X_va, y_va, _, _ = window_samples(closes, tone, val_idx, W, n_features, scale)
    X_te, _, base_te, _ = window_samples(closes, tone, test_idx, W, n_features, scale)
    actual_test = closes[train_end:]

    max_h = max(HORIZONS)
    first_origin = train_end - max_h  # origins before the testing segment only use known history
    origins = np.arange(first_origin, n - 1)

    per_seed = {k: [] for k in kinds}
    per_seed_h = {str(h): {k: [] for k in kinds} for h in HORIZONS}
    post = np.zeros(len(actual_test), dtype=bool) if post_call is None else np.asarray(post_call, dtype=bool)
    groups = {"postCall": post, "otherDays": ~post}
    per_seed_g = {g: {k: [] for k in kinds} for g in groups}
    loss = {k: [] for k in kinds}
    test_preds = {}  # predictions of the first seed (representative run, used for the charts)
    test_preds_h = {str(h): {} for h in HORIZONS}
    for s_index, seed in enumerate(seeds):
        for kind in kinds:
            print(f"  [{key}] seed {seed} {kind.upper()}: train {len(X_tr)} / val {len(X_va)} windows")
            model, info = train_one(kind, X_tr, y_tr, X_va, y_va, n_features, cfg, seed + MODEL_SEED_OFFSET[kind])
            pred = to_price(base_te, predict(model, X_te), scale)
            metrics = evaluate(actual_test, pred, base_te)
            per_seed[kind].append({"seed": seed, **metrics, "bestEpoch": info["bestEpoch"]})
            loss[kind].append({"seed": seed, "bestEpoch": info["bestEpoch"], "history": info["history"]})
            if s_index == 0:
                test_preds[kind] = pred
            for g, m in groups.items():
                if m.any():
                    per_seed_g[g][kind].append({"seed": seed, **evaluate(actual_test[m], pred[m], base_te[m])})
            paths = rollout(model, closes, tone, origins, W, n_features, scale, max_h)
            for h in HORIZONS:
                pred_h = horizon_predictions(paths, first_origin, train_end, n, h)
                m_h = evaluate(actual_test, pred_h, closes[train_end - h : n - h])
                per_seed_h[str(h)][kind].append({"seed": seed, **m_h})
                if s_index == 0:
                    test_preds_h[str(h)][kind] = pred_h
            print(f"    best epoch {info['bestEpoch']}  val MSE {info['bestValMse']}  "
                  f"test RMSE {metrics['rmse']}  dir {metrics['da']}%  "
                  f"| {max_h}-day RMSE {per_seed_h[str(max_h)][kind][-1]['rmse']}")

    mean, std = {}, {}
    for kind in kinds:
        mean[kind], std[kind] = _aggregate(per_seed[kind])
    horizons = {}
    for h in HORIZONS:
        hm, hs = {}, {}
        for kind in kinds:
            hm[kind], hs[kind] = _aggregate(per_seed_h[str(h)][kind])
        horizons[str(h)] = {"metrics": hm, "metricsStd": hs}
    by_days = {}
    for g, m in groups.items():
        if not m.any():
            continue
        gm, gs = {}, {}
        for kind in kinds:
            gm[kind], gs[kind] = _aggregate(per_seed_g[g][kind])
        by_days[g] = {"days": int(m.sum()), "metrics": gm, "metricsStd": gs}
    return {"metrics": mean, "metricsStd": std, "perSeed": per_seed, "loss": loss, "testPreds": test_preds,
            "horizons": horizons, "testPredsByHorizon": test_preds_h, "byDays": by_days}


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
    post_call = post_call_mask(dates, calls, POST_CALL_DAYS)[train_end:]
    print(f"  {n} trading days ({dates[0]} → {dates[-1]})")
    print(f"  training   {dates[cfg.window + 1]} → {dates[val_start - 1]}  ({val_start - cfg.window - 1} windows)")
    print(f"  validation {dates[val_start]} → {dates[train_end - 1]}  ({train_end - val_start} windows)")
    print(f"  testing    {dates[train_end]} → {dates[-1]}  ({n - train_end} days)")
    print(f"  earnings calls with a tone: {len(calls)} / {EXPECTED_QUARTERS} expected")

    features = {}
    for key in feature_keys:
        n_features = FEATURE_SETS[key]
        result = run_feature_set(key, n_features, closes, tone, val_start, train_end, cfg, seeds=seeds, kinds=kinds,
                                 post_call=post_call)
        features[key] = {
            "metrics": result["metrics"],
            "metricsStd": result["metricsStd"],
            "perSeed": result["perSeed"],
            "loss": result["loss"],
            "horizons": result["horizons"],
            "byDays": result["byDays"],
            "test": {
                "dates": dates[train_end:],
                "actual": [round(float(v), 2) for v in closes[train_end:]],
                **{k: [round(float(v), 2) for v in result["testPreds"][k]] for k in kinds},
                "byHorizon": {
                    h: {k: [round(float(v), 2) for v in preds[k]] for k in kinds}
                    for h, preds in result["testPredsByHorizon"].items()
                },
            },
        }

    return {
        "symbol": symbol,
        "companyName": name,
        "currency": "USD",
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "framework": f"PyTorch {torch.__version__}",
        "config": cfg.to_json(),
        "target": "next-day return (%), turned back into a price with the last known close",
        "scaling": "returns divided by the standard deviation of training returns; "
                   "close position scaled by the min and max of the 60 days before each prediction",
        "horizons": list(HORIZONS),
        "postCallDays": POST_CALL_DAYS,
        "seeds": list(seeds),
        "dataPeriod": {"start": dates[0], "end": dates[-1], "years": 10},
        "records": n,
        "split": {
            "trainRecords": val_start - cfg.window - 1,
            "validationRecords": train_end - val_start,
            "testRecords": n - train_end,
            "trainStart": dates[cfg.window + 1],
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
