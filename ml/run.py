"""Command-line entry point for the Python (PyTorch) training pipeline.

Examples (run from the project root):
    python ml/run.py                          # all stocks, both feature sets
    python ml/run.py --stock AAPL --epochs 2  # quick smoke test
    python ml/run.py --features price         # price-only run only

Output goes to data/results/ by default, which is what the dashboard reads
(/api/predict, /api/dataset-index) and what ml/track.py snapshots from.
The archived JavaScript results live in data/results-js-archive/ and are not used.
Pass --out-dir to write an experimental run somewhere else without touching the dashboard."""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))  # allow `python ml/run.py` from the root

from config import DEFAULT, FEATURE_SETS, STOCKS  # noqa: E402
from pipeline import MODEL_KINDS, train_stock  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "data" / "results"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train SRNN / GRU / LSTM with PyTorch.")
    p.add_argument("--stock", action="append", help="symbol (repeatable); default: all four")
    p.add_argument("--features", choices=list(FEATURE_SETS), action="append",
                   help="feature set (repeatable); default: both")
    p.add_argument("--kinds", default=",".join(MODEL_KINDS), help="comma list: srnn,gru,lstm")
    p.add_argument("--epochs", type=int, default=DEFAULT.epochs)
    p.add_argument("--val-pct", type=int, default=DEFAULT.val_pct,
                   help="validation share of the train segment; 0 = no validation (JS-style: last epoch)")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    return p.parse_args(argv)


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main(argv=None) -> int:
    # Windows consoles default to cp1252; make sure arrows and dashes print.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    symbols = [s.upper() for s in (args.stock or list(STOCKS))]
    unknown = [s for s in symbols if s not in STOCKS]
    if unknown:
        print(f"Unknown stock(s): {unknown}. Options: {list(STOCKS)}")
        return 1

    feature_keys = args.features or list(FEATURE_SETS)
    kinds = tuple(k.strip().lower() for k in args.kinds.split(",") if k.strip())
    cfg = replace(DEFAULT, epochs=args.epochs, val_pct=args.val_pct)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"PyTorch {torch.__version__} | window {cfg.window}, hidden {cfg.hidden}, "
          f"epochs {cfg.epochs}, split {cfg.split_pct}/{100 - cfg.split_pct}, features: {feature_keys}")

    index = []
    for symbol in symbols:
        set_seeds(cfg.seed)
        artifact = train_stock(symbol, STOCKS[symbol], cfg, feature_keys, kinds)
        path = out_dir / f"{symbol}.json"
        path.write_text(json.dumps(artifact), encoding="utf-8")
        print(f"  wrote {path} ({path.stat().st_size // 1024} KB)")
        index.append({
            "symbol": symbol,
            "name": artifact["companyName"],
            "records": artifact["records"],
            "period": {"start": artifact["dataPeriod"]["start"], "end": artifact["dataPeriod"]["end"]},
            "split": artifact["split"],
            "features": artifact["features"],
            "metrics": artifact["metrics"],
            "metricsPriceOnly": artifact["metricsPriceOnly"],
            "persistence": artifact["persistence"],  # baseline, same test segment as metrics
            "stats": artifact["stats"],
            "generatedAt": artifact["generatedAt"],
        })

    (out_dir / "_index.json").write_text(
        json.dumps({"config": cfg.to_json(), "generatedAt": index[-1]["generatedAt"], "stocks": index}),
        encoding="utf-8",
    )
    print(f"\nDone. {len(index)} stock(s). Output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
