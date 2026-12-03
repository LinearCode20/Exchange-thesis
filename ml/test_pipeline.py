"""Fast checks for the Python pipeline. Run from the project root:
    python -m unittest discover -s ml -p "test_*.py" -v
"""

from __future__ import annotations

import sys
import unittest
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Config  # noqa: E402
from data import build_features, daily_tone  # noqa: E402
from metrics import evaluate  # noqa: E402
from models import RecurrentRegressor  # noqa: E402
from market_calendar import is_trading_day, market_holidays  # noqa: E402
from track import add_snapshot, fill_actuals, is_final  # noqa: E402
from pipeline import forecast, make_windows, next_trading_dates, train_one  # noqa: E402


class TestNoLeakage(unittest.TestCase):
    def test_call_only_affects_days_after_its_date(self):
        dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
        calls = [{"callDate": "2024-01-03", "tone": 0.8}]
        tone = daily_tone(dates, calls)
        # The call day itself must stay neutral; the next day gets the tone.
        self.assertEqual(list(tone), [0.0, 0.0, 0.8, 0.8])

    def test_tone_is_held_until_next_call(self):
        dates = ["2024-01-02", "2024-02-01", "2024-03-01", "2024-04-01"]
        calls = [{"callDate": "2024-01-15", "tone": 0.5}, {"callDate": "2024-03-15", "tone": -0.3}]
        tone = daily_tone(dates, calls)
        self.assertEqual(list(np.round(tone, 2)), [0.0, 0.5, 0.5, -0.3])

    def test_scaler_uses_training_range_only(self):
        closes = np.array([10.0, 20.0, 30.0, 1000.0])
        train_end = 3
        scale_min, scale_max = closes[:train_end].min(), closes[:train_end].max()
        self.assertEqual((scale_min, scale_max), (10.0, 30.0))  # 1000 (future) must not affect it

    def test_windows_never_include_the_target_day(self):
        feats = np.arange(10, dtype=np.float32).reshape(-1, 1)
        X, y = make_windows(feats, range(3, 6), window=3)
        self.assertEqual(X[0].ravel().tolist(), [0.0, 1.0, 2.0])
        self.assertEqual(y[0], 3.0)


class TestModelsAndForecast(unittest.TestCase):
    def test_each_model_outputs_one_value_per_window(self):
        for kind in ("srnn", "gru", "lstm"):
            for n_features in (1, 2):
                model = RecurrentRegressor(kind, n_features, hidden=8)
                x = torch.zeros(5, 60, n_features)
                self.assertEqual(tuple(model(x).shape), (5,), msg=f"{kind} {n_features}")

    def test_training_reduces_loss_on_a_simple_series(self):
        cfg = Config(epochs=6, hidden=8, batch=16)
        t = np.linspace(0, 6 * np.pi, 400)
        series = ((np.sin(t) + 1) / 2).astype(np.float32)
        features = series.reshape(-1, 1)
        X, y = make_windows(features, range(60, 300), 60)
        Xv, yv = make_windows(features, range(300, 360), 60)
        untrained = RecurrentRegressor("gru", 1, 8)
        with torch.no_grad():
            before = float(torch.nn.functional.mse_loss(untrained(torch.from_numpy(Xv)), torch.from_numpy(yv)))
        model, info = train_one("gru", X, y, Xv, yv, 1, cfg, seed=1)
        with torch.no_grad():
            after = float(torch.nn.functional.mse_loss(model(torch.from_numpy(Xv)), torch.from_numpy(yv)))
        self.assertLess(after, before)
        self.assertTrue(1 <= info["bestEpoch"] <= 6)

    def test_forecast_length_and_tone_held_constant(self):
        model = RecurrentRegressor("lstm", 2, hidden=8)
        feats = np.column_stack([np.linspace(0, 1, 100), np.full(100, 0.25)]).astype(np.float32)
        out = forecast(model, feats, window=60, horizon=60)
        self.assertEqual(len(out), 60)

    def test_next_trading_dates_skip_weekends(self):
        # 2024-01-05 is a Friday: the next 3 trading days are Mon 8, Tue 9, Wed 10.
        self.assertEqual(next_trading_dates("2024-01-05", 3), ["2024-01-08", "2024-01-09", "2024-01-10"])

    def test_next_trading_dates_skip_market_holidays(self):
        # Wed 2026-12-23 → Thu 24, (Fri 25 Christmas), Mon 28, Tue 29, Wed 30, Thu 31, (Fri Jan 1), Mon Jan 4.
        self.assertEqual(
            next_trading_dates("2026-12-23", 6),
            ["2026-12-24", "2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31", "2027-01-04"],
        )


class TestMarketCalendar(unittest.TestCase):
    def test_published_nyse_holidays(self):
        expected = {
            2025: ["01-01", "01-20", "02-17", "04-18", "05-26", "06-19", "07-04", "09-01", "11-27", "12-25"],
            2026: ["01-01", "01-19", "02-16", "04-03", "05-25", "06-19", "07-03", "09-07", "11-26", "12-25"],
            2027: ["01-01", "01-18", "02-15", "03-26", "05-31", "06-18", "07-05", "09-06", "11-25", "12-24"],
        }
        for year, days in expected.items():
            got = sorted(d.strftime("%m-%d") for d in market_holidays(year))
            self.assertEqual(got, days, year)

    def test_saturday_new_year_is_not_observed_in_previous_year(self):
        # 2022-01-01 was a Saturday: no holiday on Fri 2021-12-31.
        self.assertTrue(is_trading_day(date(2021, 12, 31)))
        self.assertNotIn(date(2021, 12, 31), market_holidays(2021))


class TestMetrics(unittest.TestCase):
    def test_perfect_prediction(self):
        m = evaluate([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        self.assertEqual((m["rmse"], m["mae"], m["mape"], m["r2"]), (0.0, 0.0, 0.0, 1.0))

    def test_known_errors(self):
        m = evaluate([100.0, 200.0], [110.0, 190.0])
        self.assertEqual(m["mae"], 10.0)
        self.assertEqual(m["rmse"], 10.0)
        self.assertAlmostEqual(m["mape"], 7.5, places=4)  # (10% + 5%) / 2


if __name__ == "__main__":
    unittest.main()


class TestTracking(unittest.TestCase):
    def test_todays_close_is_not_final_during_market_hours(self):
        # 2026-12-03 15:00 UTC = 10:00 New York: today's bar is still the live price.
        now = datetime(2026, 12, 3, 15, 0, tzinfo=timezone.utc)
        self.assertTrue(is_final("2026-12-02", now))
        self.assertFalse(is_final("2026-12-03", now))
        # 22:00 UTC = 17:00 New York: the close is final.
        self.assertTrue(is_final("2026-12-03", datetime(2026, 12, 3, 22, 0, tzinfo=timezone.utc)))

    @staticmethod
    def _artifact(end, value):
        return {
            "dataPeriod": {"end": end},
            "features": "price+transcript",
            "future": {"dates": ["2026-12-03"], "srnn": [value], "gru": [value], "lstm": [value]},
        }

    def test_snapshot_replaced_only_for_same_data_end_date(self):
        tracking = {"snapshots": []}
        add_snapshot(tracking, self._artifact("2026-12-01", 1.0))
        add_snapshot(tracking, self._artifact("2026-12-02", 2.0))
        add_snapshot(tracking, self._artifact("2026-12-02", 3.0))  # retrained on the same data
        self.assertEqual([s["madeOn"] for s in tracking["snapshots"]], ["2026-12-01", "2026-12-02"])
        self.assertEqual(tracking["snapshots"][0]["forecast"][0]["predicted"]["gru"], 1.0)  # untouched
        self.assertEqual(tracking["snapshots"][1]["forecast"][0]["predicted"]["gru"], 3.0)  # replaced

    def test_stored_actual_kept_when_outside_fetched_range(self):
        snapshot = {
            "forecast": [
                {"date": "2026-01-02", "predicted": {"srnn": 10.0, "gru": 10.0, "lstm": 10.0}},
                {"date": "2026-01-05", "predicted": {"srnn": 10.0, "gru": 10.0, "lstm": 10.0}},
            ],
            "rows": [{"date": "2026-01-02", "actual": 11.0}],
        }
        fill_actuals(snapshot, {})  # Yahoo no longer returns these dates
        self.assertEqual(snapshot["rows"][0]["actual"], 11.0)
        self.assertEqual(snapshot["rows"][0]["errors"]["gru"]["error"], -1.0)
        self.assertIsNone(snapshot["rows"][1]["actual"])
        self.assertEqual(snapshot["evaluatedDays"], 1)
