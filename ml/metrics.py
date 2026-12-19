"""Prediction accuracy on the test segment, computed on real (inverse-scaled) prices."""

from __future__ import annotations

import numpy as np


def evaluate(actual, predicted, reference=None) -> dict:
    """RMSE, MAE, MAPE (%) and R². MAPE skips days with an actual price of 0.

    With `reference` (the last known close before each prediction), also the direction accuracy
    "da": the % of days on which the predicted move (up or down from the reference) had the same
    sign as the real move. Days on which the price did not move are skipped."""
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

    out = {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "mape": round(mape, 4),
        "r2": round(r2, 4),
    }
    if reference is not None:
        ref = np.asarray(reference, dtype=float)
        moved = a != ref
        hits = np.sign(p[moved] - ref[moved]) == np.sign(a[moved] - ref[moved])
        out["da"] = round(float(hits.mean() * 100), 2) if moved.any() else float("nan")
    return out
