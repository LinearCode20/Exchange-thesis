"""Forecast accuracy metrics, computed on real (inverse-scaled) prices."""

from __future__ import annotations

import numpy as np


def evaluate(actual, predicted) -> dict:
    """RMSE, MAE, MAPE (%) and R². MAPE skips days with an actual price of 0."""
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    err = p - a

    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    nonzero = a != 0
    mape = float(np.mean(np.abs(err[nonzero] / a[nonzero])) * 100) if nonzero.any() else float("nan")
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((a - a.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "mape": round(mape, 4),
        "r2": round(r2, 4),
    }


def persistence(actual, closes_before) -> dict:
    """Naive baseline: tomorrow's price = today's price (the bar any model must beat)."""
    return evaluate(actual, closes_before)
