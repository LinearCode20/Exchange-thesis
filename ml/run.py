"""Train SRNN, GRU and LSTM (PyTorch) for each stock, feature set and seed.

Run from the project root:
    python ml/run.py                          # all stocks, both feature sets, 5 seeds
    python ml/run.py --stock AAPL --seeds 42  # quick smoke test
    python ml/run.py --features price         # price-only run only

Prices come from data/prices/ (run ml/download_prices.py first).
Output: data/results/<SYMBOL>.json, which the dashboard reads through /api/predict."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))  # allow `python ml/run.py` from the root

from config import DEFAULT, FEATURE_SETS, SEEDS, STOCKS  # noqa: E402
from pipeline import MODEL_KINDS, train_stock  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "data" / "results"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train SRNN / GRU / LSTM with PyTorch.")
    p.add_argument("--stock", action="append", help="symbol (repeatable); default: all four")
    p.add_argument("--features", choices=list(FEATURE_SETS), action="append",
                   help="feature set (repeatable); default: both")
    p.add_argument("--kinds", default=",".join(MODEL_KINDS), help="comma list: srnn,gru,lstm")
    p.add_argument("--seeds", default=",".join(str(s) for s in SEEDS), help="comma list of seeds")
    p.add_argument("--epochs", type=int, default=DEFAULT.epochs)
    p.add_argument("--hidden", type=int, default=DEFAULT.hidden)
    p.add_argument("--lr", type=float, default=DEFAULT.lr)
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    return p.parse_args(argv)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)

    symbols = [s.upper() for s in (args.stock or list(STOCKS))]
    unknown = [s for s in symbols if s not in STOCKS]
    if unknown:
        print(f"Unknown stock(s): {unknown}. Options: {list(STOCKS)}")
        return 1

    feature_keys = args.features or list(FEATURE_SETS)
    kinds = tuple(k.strip().lower() for k in args.kinds.split(",") if k.strip())
    seeds = tuple(int(s) for s in args.seeds.split(",") if s.strip())
    cfg = replace(DEFAULT, epochs=args.epochs, hidden=args.hidden, lr=args.lr)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"PyTorch {torch.__version__} | window {cfg.window}, hidden {cfg.hidden}, epochs {cfg.epochs}, "
          f"batch {cfg.batch}, lr {cfg.lr} | train 70% / validation 10% / test 20% | "
          f"seeds {list(seeds)} | features {feature_keys}")

    for symbol in symbols:
        artifact = train_stock(symbol, STOCKS[symbol], cfg, feature_keys, kinds, seeds)
        path = out_dir / f"{symbol}.json"
        path.write_text(json.dumps(artifact), encoding="utf-8")
        print(f"  wrote {path} ({path.stat().st_size // 1024} KB)")

    print(f"\nDone. {len(symbols)} stock(s). Output: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
