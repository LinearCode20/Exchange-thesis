"""Download the daily prices ONCE for a fixed date range and save them locally.

    python ml/download_prices.py            # all four stocks
    python ml/download_prices.py --stock AAPL

Writes data/prices/<SYMBOL>.csv and data/prices/manifest.json (range, row count, download time).
Training reads these files and never downloads prices itself, so every run uses the same data.
Re-run only when you deliberately want a new snapshot; then retrain."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import STOCKS  # noqa: E402
from data import PRICE_DIR, PRICE_END, PRICE_START, download_prices, save_prices  # noqa: E402


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("--stock", action="append")
    args = p.parse_args()
    symbols = [s.upper() for s in (args.stock or list(STOCKS))]

    manifest = {"start": PRICE_START.isoformat(), "endExclusive": PRICE_END.isoformat(), "stocks": {}}
    for symbol in symbols:
        rows = download_prices(symbol)
        path = save_prices(symbol, rows)
        manifest["stocks"][symbol] = {"rows": len(rows), "first": rows[0][0], "last": rows[-1][0]}
        print(f"{symbol}: {len(rows)} trading days ({rows[0][0]} → {rows[-1][0]}) → {path}")

    manifest["downloadedAt"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (PRICE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"manifest → {PRICE_DIR / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
