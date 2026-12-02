"""Predicted vs actual tracking.

Each training run produces a 60-trading-day forecast. This script:
  1. saves that forecast once as a "snapshot" in data/tracking/<SYMBOL>.json
     (the snapshot is keyed by the last date of the data it was trained on),
  2. fetches the real closes from Yahoo Finance,
  3. fills in the actual price for every forecast date that has already happened,
     and computes the error (predicted − actual, and % of actual).

Forecast days whose actual price does not exist yet keep actual = null, which the
dashboard shows as "Pending". Run it daily (or after each training run):
    python ml/track.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import STOCKS  # noqa: E402
from data import UA  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "data" / "results"
TRACKING_DIR = ROOT / "data" / "tracking"
MODELS = ("srnn", "gru", "lstm")


def fetch_actual_closes(symbol: str) -> dict[str, float]:
    """Real daily closes for the last ~6 months, keyed by YYYY-MM-DD."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=6mo&interval=1d"
    res = requests.get(url, headers={"User-Agent": UA}, timeout=20)
    res.raise_for_status()
    result = res.json()["chart"]["result"][0]
    closes = result["indicators"]["quote"][0].get("close") or []
    out: dict[str, float] = {}
    for ts, close in zip(result["timestamp"], closes):
        if close is None:
            continue
        day = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        out[day] = float(close)
    return out


def load_tracking(symbol: str) -> dict:
    path = TRACKING_DIR / f"{symbol}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"symbol": symbol, "snapshots": []}


def add_snapshot_if_new(tracking: dict, artifact: dict) -> None:
    made_on = artifact["dataPeriod"]["end"]
    if any(s["madeOn"] == made_on for s in tracking["snapshots"]):
        return
    dates = artifact["future"]["dates"]
    tracking["snapshots"].append({
        "madeOn": made_on,
        "features": artifact["features"],
        "forecast": [
            {"date": d, "predicted": {m: artifact["future"][m][i] for m in MODELS}}
            for i, d in enumerate(dates)
        ],
    })


def fill_actuals(snapshot: dict, closes: dict[str, float]) -> None:
    rows = []
    for i, point in enumerate(snapshot["forecast"]):
        actual = closes.get(point["date"])
        errors = None
        if actual is not None and actual != 0:
            errors = {
                m: {
                    "error": round(point["predicted"][m] - actual, 4),
                    "pctError": round((point["predicted"][m] - actual) / actual * 100, 4),
                }
                for m in MODELS
            }
        rows.append({
            "day": i + 1,
            "date": point["date"],
            "predicted": point["predicted"],
            "actual": actual,
            "status": "actual" if actual is not None else "pending",
            "errors": errors,
        })
    snapshot["rows"] = rows
    snapshot["evaluatedDays"] = sum(1 for r in rows if r["actual"] is not None)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    TRACKING_DIR.mkdir(parents=True, exist_ok=True)
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    for symbol in STOCKS:
        artifact_path = RESULTS_DIR / f"{symbol}.json"
        if not artifact_path.exists():
            print(f"{symbol}: no artifact at {artifact_path}, skipped")
            continue
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        tracking = load_tracking(symbol)
        add_snapshot_if_new(tracking, artifact)
        closes = fetch_actual_closes(symbol)
        for snapshot in tracking["snapshots"]:
            fill_actuals(snapshot, closes)
        tracking["generatedAt"] = generated
        (TRACKING_DIR / f"{symbol}.json").write_text(json.dumps(tracking), encoding="utf-8")
        latest = tracking["snapshots"][-1]
        print(f"{symbol}: snapshot {latest['madeOn']} — {latest['evaluatedDays']}/{len(latest['rows'])} days have actual prices")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
