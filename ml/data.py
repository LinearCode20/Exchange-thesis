"""Data loading.

Prices: downloaded ONCE for a fixed date range and saved locally (data/prices/<SYMBOL>.csv),
so every training run uses exactly the same numbers. Training never calls the network.

Tone: the earnings-call tone per trading day (from scripts/build-tone.mjs). A call with report
date D changes the tone only from the trading day AFTER D onward (see daily_tone)."""

from __future__ import annotations

import csv
import json
import time
import warnings
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import quote

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
PRICE_DIR = ROOT / "data" / "prices"
TRANSCRIPT_DIR = ROOT / "data" / "transcripts"

def _load_period() -> tuple[date, date]:
    """The fixed study period from data/period.json (end is exclusive)."""
    raw = json.loads((ROOT / "data" / "period.json").read_text(encoding="utf-8"))
    return date.fromisoformat(raw["start"]), date.fromisoformat(raw["end"])


PRICE_START, PRICE_END = _load_period()

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)


# ---------------------------------------------------------------- prices --

def _epoch(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())


def download_prices(symbol: str, attempts: int = 4) -> list[tuple[str, float, float]]:
    """Daily (date, close, volume) for the fixed window, from Yahoo's chart endpoint."""
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol)}"
        f"?period1={_epoch(PRICE_START)}&period2={_epoch(PRICE_END)}&interval=1d"
    )
    last_error: Exception | None = None
    for _ in range(attempts):
        try:
            res = requests.get(url, headers={"User-Agent": UA}, timeout=20)
            res.raise_for_status()
            result = res.json()["chart"]["result"][0]
            return _rows_from_chart(result)
        except (requests.RequestException, KeyError, IndexError, RuntimeError, ValueError) as exc:
            last_error = exc
            time.sleep(2.5)
    raise RuntimeError(f"Yahoo chart download failed for {symbol}: {last_error}")


def _rows_from_chart(chart: dict) -> list[tuple[str, float, float]]:
    timestamps = chart.get("timestamp") or []
    if not timestamps:
        raise RuntimeError("empty chart payload")
    quote_block = chart["indicators"]["quote"][0]
    closes = quote_block.get("close") or []
    volumes = quote_block.get("volume") or []
    rows = []
    for i, ts in enumerate(timestamps):
        close = closes[i] if i < len(closes) else None
        if close is None:
            continue  # days without a close (e.g. halted) are skipped
        volume = volumes[i] if i < len(volumes) and volumes[i] is not None else 0
        day = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        rows.append((day, float(close), float(volume)))
    return rows


def save_prices(symbol: str, rows: list[tuple[str, float, float]]) -> Path:
    PRICE_DIR.mkdir(parents=True, exist_ok=True)
    path = PRICE_DIR / f"{symbol}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "close", "volume"])
        writer.writerows(rows)
    return path


def load_prices(symbol: str) -> list[tuple[str, float, float]]:
    """Saved daily prices for one stock. Raises if the file is missing (run ml/download_prices.py)."""
    path = PRICE_DIR / f"{symbol}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run: python ml/download_prices.py")
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [(r["date"], float(r["close"]), float(r["volume"])) for r in reader]


# ----------------------------------------------------------------- tone --

def load_calls(symbol: str) -> list[dict]:
    """Earnings calls with their tone, written by scripts/build-tone.mjs (oldest first)."""
    path = TRANSCRIPT_DIR / f"{symbol}.tone.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("calls", [])


# Report times after which the call is public by the end of its report day.
KNOWN_BY_CLOSE = ("post-market", "pre-market")


def tone_start(call: dict) -> tuple[str, bool]:
    """(report date, counts on the report day itself?).

    A post-market or pre-market call is public by the evening of its report date D, so its tone is
    put on day D's row. A model only reads the rows BEFORE the day it predicts, so this tone is first
    used for the close of D + 1: the day the market reacts to an after-close call. A call without a
    known report time is treated conservatively and counts from the trading day after D."""
    return call["callDate"], call.get("reportTime", "") in KNOWN_BY_CLOSE


def daily_tone(dates: list[str], calls: list[dict]) -> np.ndarray:
    """Tone value for each trading day (the row the model reads as input).

    See tone_start for the day a call starts to count. The value is held until the next call.
    Days before the first call are neutral (0); callers must report that with `tone_coverage`."""
    ordered = sorted(calls, key=lambda c: c["callDate"])
    out = np.zeros(len(dates))
    current = 0.0
    j = 0
    for i, day in enumerate(dates):
        while j < len(ordered):
            start, same_day = tone_start(ordered[j])
            if start < day or (same_day and start == day):
                current = float(ordered[j]["tone"])
                j += 1
            else:
                break
        out[i] = current
    return out


def post_call_mask(dates: list[str], calls: list[dict], days: int) -> np.ndarray:
    """True on the first `days` trading days strictly after each call's report date: the days on
    which the market reacts to the call (for an after-close call, the first of them is the reaction day)."""
    mask = np.zeros(len(dates), dtype=bool)
    for c in calls:
        first = next((i for i, d in enumerate(dates) if d > c["callDate"]), None)
        if first is not None:
            mask[first : first + days] = True
    return mask


def tone_coverage(dates: list[str], calls: list[dict], expected_quarters: int | None = None) -> dict:
    """How much of the period has a real tone, and what is missing. Never silent: the warnings
    are printed and stored in the results file."""
    first_call = min((c["callDate"] for c in calls), default=None)
    days_before_first_call = sum(1 for d in dates if first_call is None or d < first_call)
    neutral_calls = sum(1 for c in calls if c.get("toneZ") is None)
    info = {
        "calls": len(calls),
        "expectedQuarters": expected_quarters,
        "daysWithoutToneSignal": days_before_first_call,
        "callsWithoutRelativeTone": neutral_calls,
        "warnings": [],
    }
    if not calls:
        info["warnings"].append("No earnings-call tone data: the transcript feature is neutral (0) on every day.")
    if expected_quarters and len(calls) < expected_quarters:
        info["warnings"].append(
            f"Only {len(calls)} of {expected_quarters} expected quarters have a transcript with a reported date."
        )
    for w in info["warnings"]:
        warnings.warn(w, stacklevel=2)
        print(f"  WARNING: {w}")
    return info

