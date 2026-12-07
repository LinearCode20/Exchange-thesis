"""Data loading: Yahoo Finance daily closes, and the earnings-call tone per trading day.

No future information is used: a call with report date D changes the tone only from
the trading day AFTER D onward (see daily_tone)."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
TRANSCRIPT_DIR = ROOT / "data" / "transcripts"

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)


def fetch_ten_year_chart(symbol: str, attempts: int = 4) -> dict:
    """10 years of daily candles from Yahoo's chart endpoint (retries on failure)."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol)}?range=10y&interval=1d"
    last_error: Exception | None = None
    for _ in range(attempts):
        try:
            res = requests.get(url, headers={"User-Agent": UA}, timeout=20)
            res.raise_for_status()
            result = res.json()["chart"]["result"][0]
            if not result.get("timestamp"):
                raise RuntimeError("empty chart payload")
            return result
        except (requests.RequestException, KeyError, IndexError, RuntimeError, ValueError) as exc:
            last_error = exc
            time.sleep(2.5)
    raise RuntimeError(f"Yahoo chart download failed for {symbol}: {last_error}")


def build_series(chart: dict) -> list[tuple[str, float, float]]:
    """(date, close, volume) per trading day. Days without a close are skipped."""
    timestamps = chart["timestamp"]
    quote_block = chart["indicators"]["quote"][0]
    closes = quote_block.get("close") or []
    volumes = quote_block.get("volume") or []
    rows = []
    for i, ts in enumerate(timestamps):
        close = closes[i] if i < len(closes) else None
        if close is None:
            continue
        volume = volumes[i] if i < len(volumes) and volumes[i] is not None else 0
        day = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")
        rows.append((day, float(close), float(volume)))
    return rows


def load_calls(symbol: str) -> list[dict]:
    """Earnings calls with their tone, written by scripts/build-tone.mjs (oldest first)."""
    path = TRANSCRIPT_DIR / f"{symbol}.tone.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("calls", [])


def daily_tone(dates: list[str], calls: list[dict]) -> np.ndarray:
    """Tone value for each trading day.

    A call with report date D only counts from trading days strictly after D (the
    market must see the results first). The value is held until the next call.
    Days before the first call are neutral (0)."""
    ordered = sorted(calls, key=lambda c: c["callDate"])
    out = np.zeros(len(dates))
    current = 0.0
    j = 0
    for i, day in enumerate(dates):
        while j < len(ordered) and ordered[j]["callDate"] < day:
            current = float(ordered[j]["tone"])
            j += 1
        out[i] = current
    return out


def build_features(closes_scaled: np.ndarray, tone: np.ndarray, n_features: int) -> np.ndarray:
    """Rows = trading days. Column 0 = scaled close; column 1 (optional) = tone."""
    if n_features == 1:
        return closes_scaled.reshape(-1, 1)
    return np.column_stack([closes_scaled, tone])
