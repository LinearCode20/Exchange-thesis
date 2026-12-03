"""Predicted vs actual tracking.

Each training run produces a 60-trading-day forecast. This script:
  1. saves that forecast once as a "snapshot" in data/tracking/<SYMBOL>.json
     (the snapshot is keyed by the last date of the data it was trained on),
  2. fetches the real closes from Yahoo Finance,
  3. fills in the actual price for every forecast date that has already happened,
     and computes the error (predicted − actual, and % of actual).

Forecast days whose actual price does not exist yet keep actual = null, which the
dashboard shows as "Pending". A close only counts once the trading day has ended
in New York, so a live intraday price is never stored as the actual.
Run it daily (or after each training run):
    npm run track          # or: python ml/track.py
A GitHub Action (.github/workflows/track.yml) runs it every weekday after the close.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import STOCKS  # noqa: E402
from data import UA  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "data" / "results"
TRACKING_DIR = ROOT / "data" / "tracking"
MODELS = ("srnn", "gru", "lstm")
MARKET_TZ = ZoneInfo("America/New_York")
# Regular close is 16:00 New York time; wait a little for the official closing price.
FINAL_AFTER = time(16, 30)


def is_final(day: str, now: datetime | None = None) -> bool:
    """A daily close is final once its trading day has ended in New York.

    During market hours Yahoo's bar for today holds the live price, which must
    not be recorded as the actual close."""
    now_ny = (now or datetime.now(timezone.utc)).astimezone(MARKET_TZ)
    today = now_ny.date().isoformat()
    return day < today or (day == today and now_ny.time() >= FINAL_AFTER)


def fetch_actual_closes(symbol: str) -> dict[str, float]:
    """Final daily closes for the last ~6 months, keyed by YYYY-MM-DD (New York date).
    Today's bar is left out until the market has closed."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=6mo&interval=1d"
    res = requests.get(url, headers={"User-Agent": UA}, timeout=20)
    res.raise_for_status()
    result = res.json()["chart"]["result"][0]
    closes = result["indicators"]["quote"][0].get("close") or []
    out: dict[str, float] = {}
    for ts, close in zip(result["timestamp"], closes):
        if close is None:
            continue
        day = datetime.fromtimestamp(ts, tz=MARKET_TZ).strftime("%Y-%m-%d")
        if is_final(day):
            out[day] = float(close)
    return out


def load_tracking(symbol: str) -> dict:
    path = TRACKING_DIR / f"{symbol}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"symbol": symbol, "snapshots": []}


def add_snapshot(tracking: dict, artifact: dict) -> None:
    """Save the artifact's forecast as the snapshot for its data end date.

    One snapshot per data end date. If the models were retrained on the same
    data (same end date) and the forecast changed, the newer forecast replaces
    the old one; snapshots for earlier end dates are never touched."""
    made_on = artifact["dataPeriod"]["end"]
    dates = artifact["future"]["dates"]
    snapshot = {
        "madeOn": made_on,
        "features": artifact["features"],
        "generatedAt": artifact.get("generatedAt"),
        "forecast": [
            {"date": d, "predicted": {m: artifact["future"][m][i] for m in MODELS}}
            for i, d in enumerate(dates)
        ],
    }
    for i, existing in enumerate(tracking["snapshots"]):
        if existing["madeOn"] == made_on:
            if existing["forecast"] != snapshot["forecast"]:
                tracking["snapshots"][i] = snapshot
                print(f"  replaced snapshot {made_on} (retrained forecast)")
            return
    tracking["snapshots"].append(snapshot)
    tracking["snapshots"].sort(key=lambda s: s["madeOn"])


def fill_actuals(snapshot: dict, closes: dict[str, float]) -> None:
    """Attach actual closes and errors. An actual stored earlier is kept when the
    date has dropped out of the fetched range (Yahoo returns only ~6 months)."""
    stored = {r["date"]: r["actual"] for r in snapshot.get("rows", []) if r.get("actual") is not None}
    rows = []
    for i, point in enumerate(snapshot["forecast"]):
        actual = closes.get(point["date"], stored.get(point["date"]))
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
        before = json.dumps({k: v for k, v in tracking.items() if k != "generatedAt"}, sort_keys=True)
        add_snapshot(tracking, artifact)
        closes = fetch_actual_closes(symbol)
        for snapshot in tracking["snapshots"]:
            fill_actuals(snapshot, closes)
        latest = tracking["snapshots"][-1]
        status = f"snapshot {latest['madeOn']} — {latest['evaluatedDays']}/{len(latest['rows'])} days have actual prices"
        after = json.dumps({k: v for k, v in tracking.items() if k != "generatedAt"}, sort_keys=True)
        if after == before:
            print(f"{symbol}: no change ({status})")
            continue  # leave the file untouched, so the scheduled job only commits real updates
        tracking["generatedAt"] = generated
        (TRACKING_DIR / f"{symbol}.json").write_text(json.dumps(tracking), encoding="utf-8")
        print(f"{symbol}: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
