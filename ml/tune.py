"""Checks the hyperparameters on the VALIDATION segment only.

For every combination in config.TUNING_GRID (hidden units × learning rate), every stock, both
feature sets and all three models are trained for TUNE_EPOCHS epochs with seed 42. The validation
MSE is recorded after each epoch. The score of a configuration is the mean of the best (lowest)
validation MSE over all runs. The testing segment is never read here.

Run:  python ml/tune.py          (long: roughly one to two hours on a CPU)
Output: data/tuning/tuning.json  (all curves and the chosen configuration)
"""

from __future__ import annotations

import itertools
import json
import statistics
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import DEFAULT, FEATURE_SETS, MODEL_SEED_OFFSET, STOCKS, TUNING_GRID  # noqa: E402
from data import daily_tone, load_calls, load_prices  # noqa: E402
from pipeline import MODEL_KINDS, return_scale, split_bounds, train_one, window_samples  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "tuning"
TUNE_EPOCHS = 30  # long enough to see whether 20 epochs is too few or too many
TUNE_SEED = 42


def prepared(symbol: str, cfg):
    """Closes, tone and split bounds for one stock. Only training and validation are used."""
    rows = load_prices(symbol)
    dates = [r[0] for r in rows]
    closes = np.array([r[1] for r in rows])
    n = len(closes)
    val_start, train_end = split_bounds(n, cfg)
    tone = daily_tone(dates, load_calls(symbol))
    return closes, tone, val_start, train_end


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    grid = list(itertools.product(TUNING_GRID["hidden"], TUNING_GRID["lr"]))
    print(f"Tuning on validation only: {len(grid)} configurations × {len(STOCKS)} stocks × "
          f"{len(FEATURE_SETS)} feature sets × 3 models, {TUNE_EPOCHS} epochs each.")

    data = {s: prepared(s, DEFAULT) for s in STOCKS}
    runs = []
    for hidden, lr in grid:
        cfg = replace(DEFAULT, hidden=hidden, lr=lr, epochs=TUNE_EPOCHS)
        for symbol, (closes, tone, val_start, train_end) in data.items():
            for key, n_features in FEATURE_SETS.items():
                scale = return_scale(closes, val_start)
                X_tr, y_tr, _, _ = window_samples(closes, tone, range(cfg.window + 1, val_start), cfg.window,
                                                  n_features, scale)
                X_va, y_va, _, _ = window_samples(closes, tone, range(val_start, train_end), cfg.window,
                                                  n_features, scale)
                for kind in MODEL_KINDS:
                    _, info = train_one(kind, X_tr, y_tr, X_va, y_va, n_features, cfg,
                                        TUNE_SEED + MODEL_SEED_OFFSET[kind])
                    runs.append({
                        "hidden": hidden, "lr": lr, "symbol": symbol, "features": key, "model": kind,
                        "bestEpoch": info["bestEpoch"], "bestValMse": info["bestValMse"],
                        "history": info["history"],
                    })
                    print(f"  hidden {hidden:>2} lr {lr:<6} {symbol:<4} {key:<17} {kind.upper():<4} "
                          f"best epoch {info['bestEpoch']:>2}  val MSE {info['bestValMse']}")

    summary = []
    for hidden, lr in grid:
        mine = [r for r in runs if r["hidden"] == hidden and r["lr"] == lr]
        summary.append({
            "hidden": hidden,
            "lr": lr,
            "meanBestValMse": round(statistics.fmean(r["bestValMse"] for r in mine), 6),
            "medianBestEpoch": statistics.median(r["bestEpoch"] for r in mine),
        })
    best = min(summary, key=lambda s: s["meanBestValMse"])
    default = next(s for s in summary if s["hidden"] == DEFAULT.hidden and s["lr"] == DEFAULT.lr)

    out = {
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rule": "lowest mean of the best validation MSE over all stocks, feature sets and models",
        "tuneEpochs": TUNE_EPOCHS,
        "batch": DEFAULT.batch,
        "grid": {k: list(v) for k, v in TUNING_GRID.items()},
        "currentDefault": {"hidden": DEFAULT.hidden, "lr": DEFAULT.lr, "epochs": DEFAULT.epochs, **default},
        "best": best,
        "summary": summary,
        "runs": runs,
    }
    (OUT_DIR / "tuning.json").write_text(json.dumps(out), encoding="utf-8")
    print("\nSummary (mean best validation MSE, lower is better):")
    for s in summary:
        print(f"  hidden {s['hidden']:>2}  lr {s['lr']:<6}  val MSE {s['meanBestValMse']}  median best epoch {s['medianBestEpoch']}")
    print(f"\nCurrent default (hidden {DEFAULT.hidden}, lr {DEFAULT.lr}): val MSE {default['meanBestValMse']}")
    print(f"Best on validation: hidden {best['hidden']}, lr {best['lr']}: val MSE {best['meanBestValMse']}")
    print(f"Written to {OUT_DIR / 'tuning.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
