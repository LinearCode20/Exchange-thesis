"""Checks for the Python pipeline. Run from the project root:
    python -m unittest discover -s ml -p "test_*.py" -v
"""

from __future__ import annotations

import json
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Config, EXPECTED_QUARTERS  # noqa: E402
from data import PRICE_DIR, daily_tone, load_prices, post_call_mask, tone_coverage  # noqa: E402
from metrics import evaluate  # noqa: E402
from models import RecurrentRegressor  # noqa: E402
from pipeline import (  # noqa: E402
    _aggregate, horizon_predictions, return_scale, rollout, split_bounds, to_price, train_one, window_samples,
)


class TestSplit(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.n = 2512
        self.val_start, self.train_end = split_bounds(self.n, self.cfg)

    def test_test_segment_is_the_last_20_percent(self):
        self.assertEqual(self.train_end, 2009)
        self.assertEqual(self.n - self.train_end, 503)

    def test_validation_is_inside_the_first_80_percent_and_chronological(self):
        self.assertEqual(self.train_end - self.val_start, 251)  # 10% of all days
        self.assertLess(self.val_start, self.train_end)

    def test_training_windows_end_before_validation_starts(self):
        self.assertLess(max(range(self.cfg.window, self.val_start)), self.val_start)


class TestReturnInputsAndTarget(unittest.TestCase):
    def test_target_is_the_next_day_return_and_round_trips_to_the_price(self):
        closes = np.linspace(50, 240, 300)  # a long rally, far above any earlier level
        X, y, base, _ = window_samples(closes, np.zeros(300), range(100, 300), window=60, n_features=2, scale=1.5)
        np.testing.assert_allclose(base, closes[99:299])
        np.testing.assert_allclose(to_price(base, y, 1.5), closes[100:300], rtol=1e-5)

    def test_window_uses_only_days_before_the_target(self):
        closes = np.arange(1, 301, dtype=float)
        X, _, _, _ = window_samples(closes, np.zeros(300), range(100, 101), window=60, n_features=2)
        expected = (closes[40:100] / closes[39:99] - 1) * 100  # returns of days 40..99, nothing later
        np.testing.assert_allclose(X[0, :, 0], expected, rtol=1e-5)

    def test_position_feature_is_scaled_by_its_own_window(self):
        closes = np.arange(1, 201, dtype=float)
        X, _, _, _ = window_samples(closes, np.zeros(200), range(100, 103), window=60, n_features=2)
        self.assertEqual(X[0, 0, 1], 0.0)  # oldest day of the window is the minimum
        self.assertEqual(X[0, -1, 1], 1.0)  # newest day of the window is the maximum

    def test_return_scale_uses_only_the_given_days(self):
        closes = np.concatenate([np.linspace(100, 110, 100), np.linspace(110, 500, 100)])
        self.assertAlmostEqual(return_scale(closes, 100), return_scale(closes[:100], 100))

    def test_flat_window_does_not_divide_by_zero(self):
        closes = np.full(200, 42.0)
        X, y, _, _ = window_samples(closes, np.zeros(200), range(100, 102), window=60, n_features=2)
        self.assertTrue(np.all(np.isfinite(X)) and np.all(np.isfinite(y)))

    def test_too_early_target_is_rejected(self):
        with self.assertRaises(ValueError):
            window_samples(np.ones(200), np.zeros(200), range(60, 62), window=60, n_features=2)

    def test_feature_shapes_for_both_input_sets(self):
        closes = np.linspace(1, 2, 200)
        tone = np.linspace(-1, 1, 200)
        X2, _, _, _ = window_samples(closes, tone, range(100, 110), 60, 2)
        X3, _, _, _ = window_samples(closes, tone, range(100, 110), 60, 3)
        self.assertEqual(X2.shape, (10, 60, 2))
        self.assertEqual(X3.shape, (10, 60, 3))
        self.assertAlmostEqual(float(X3[0, 0, 2]), float(tone[40]), places=5)  # tone column = tone of each input day


class _ConstantReturn(torch.nn.Module):
    """Stand-in model that always predicts the same scaled return."""

    def __init__(self, value: float):
        super().__init__()
        self.value = value

    def forward(self, x):
        return torch.full((x.shape[0],), self.value)


class TestRecursiveForecast(unittest.TestCase):
    def test_rollout_compounds_its_own_predictions(self):
        closes = np.full(200, 100.0)
        paths = rollout(_ConstantReturn(1.0), closes, np.zeros(200), np.array([150]), 60, 2, scale=1.0, steps=3)
        np.testing.assert_allclose(paths[0], [101.0, 102.01, 103.0301])  # +1% a day on its own forecasts

    def test_rollout_reads_nothing_after_the_origin(self):
        a = np.linspace(100, 120, 200)
        b = a.copy()
        b[151:] = 1.0  # change every day after the origin
        model = RecurrentRegressor("gru", 2, hidden=4)
        pa = rollout(model, a, np.zeros(200), np.array([150]), 60, 2, 1.0, 5)
        pb = rollout(model, b, np.zeros(200), np.array([150]), 60, 2, 1.0, 5)
        np.testing.assert_allclose(pa, pb)

    def test_horizon_prediction_starts_h_days_before_the_target(self):
        paths = np.arange(30 * 5, dtype=float).reshape(30, 5)  # 30 origins starting at day 10, 5 steps
        pred = horizon_predictions(paths, first_origin=10, test_start=20, n=40, h=3)
        # day 20 -> origin 17 (row 7), step 3 (column 2)
        self.assertEqual(pred[0], paths[7, 2])
        self.assertEqual(len(pred), 20)


class TestToneTiming(unittest.TestCase):
    def test_call_without_known_time_counts_from_the_next_trading_day(self):
        dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
        calls = [{"callDate": "2024-01-03", "tone": 0.8}]
        self.assertEqual(list(daily_tone(dates, calls)), [0.0, 0.0, 0.8, 0.8])

    def test_after_close_call_is_on_its_report_day_row(self):
        dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
        calls = [{"callDate": "2024-01-03", "reportTime": "post-market", "tone": 0.8}]
        self.assertEqual(list(daily_tone(dates, calls)), [0.0, 0.8, 0.8, 0.8])

    def test_after_close_tone_is_first_used_for_the_reaction_day_not_before(self):
        # Call after the close of day 100. Predicting day 100 must not see it; predicting day 101 must.
        dates = [f"d{i:04d}" for i in range(200)]
        calls = [{"callDate": dates[100], "reportTime": "post-market", "tone": 0.9}]
        tone = daily_tone(dates, calls)
        closes = np.linspace(100, 120, 200)
        X, _, _, _ = window_samples(closes, tone, range(100, 102), window=60, n_features=3)
        self.assertTrue(np.all(X[0, :, 2] == 0.0))  # target day 100: inputs end on day 99
        self.assertAlmostEqual(float(X[1, -1, 2]), 0.9, places=5)  # target day 101: last input row is day 100

    def test_post_call_days_are_the_days_after_the_report(self):
        dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"]
        mask = post_call_mask(dates, [{"callDate": "2024-01-03"}], days=2)
        self.assertEqual(list(mask), [False, False, True, True, False, False])

    def test_tone_is_held_until_the_next_call(self):
        dates = ["2024-01-02", "2024-02-01", "2024-03-01", "2024-04-01"]
        calls = [{"callDate": "2024-01-15", "tone": 0.5}, {"callDate": "2024-03-15", "tone": -0.3}]
        self.assertEqual(list(np.round(daily_tone(dates, calls), 2)), [0.0, 0.5, 0.5, -0.3])

    def test_calls_are_applied_in_date_order(self):
        dates = ["2024-01-02", "2024-06-03"]
        calls = [{"callDate": "2024-05-01", "tone": 0.4}, {"callDate": "2024-02-01", "tone": -0.6}]
        self.assertEqual(list(np.round(daily_tone(dates, calls), 2)), [0.0, 0.4])


class TestCoverageWarnings(unittest.TestCase):
    def test_missing_calls_produce_warnings_not_silent_zeros(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            info = tone_coverage(["2024-01-02", "2024-06-03"], [], expected_quarters=EXPECTED_QUARTERS)
        self.assertTrue(info["warnings"])
        self.assertTrue(any("No earnings-call tone data" in str(w.message) for w in caught))

    def test_partial_coverage_is_reported(self):
        calls = [{"callDate": "2024-01-03", "tone": 0.1, "toneZ": 0.2}] * 10
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            info = tone_coverage(["2024-01-02", "2024-06-03"], calls, expected_quarters=40)
        self.assertEqual(info["calls"], 10)
        self.assertTrue(any("Only 10 of 40" in w for w in info["warnings"]))

    def test_full_coverage_has_no_warning(self):
        calls = [{"callDate": "2024-01-03", "tone": 0.1, "toneZ": 0.2}] * 40
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            info = tone_coverage(["2024-01-02", "2024-06-03"], calls, expected_quarters=40)
        self.assertEqual(info["warnings"], [])


class TestPrices(unittest.TestCase):
    def test_saved_prices_are_one_row_per_day_in_order(self):
        if not (PRICE_DIR / "AAPL.csv").exists():
            self.skipTest("run ml/download_prices.py first")
        rows = load_prices("AAPL")
        dates = [r[0] for r in rows]
        self.assertEqual(dates, sorted(dates))
        self.assertEqual(len(dates), len(set(dates)))
        period = json.loads((PRICE_DIR.parent / "period.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(dates[0], period["start"])
        self.assertLess(dates[-1], period["end"])  # end is exclusive


class TestModelsAndTraining(unittest.TestCase):
    def test_each_model_outputs_one_value_per_window(self):
        for kind in ("srnn", "gru", "lstm"):
            for n_features in (2, 3):
                model = RecurrentRegressor(kind, n_features, hidden=8)
                x = torch.zeros(5, 60, n_features)
                self.assertEqual(tuple(model(x).shape), (5,), msg=f"{kind} {n_features}")

    def _sine_data(self):
        t = np.linspace(0, 6 * np.pi, 400)
        closes = (np.sin(t) + 1) / 2 + 1.0
        X, y, _, _ = window_samples(closes, np.zeros(400), range(61, 361), 60, 2)
        return X[:200], y[:200], X[200:260], y[200:260]

    def test_training_records_loss_for_every_epoch(self):
        cfg = Config(epochs=5, hidden=8, batch=16)
        X, y, Xv, yv = self._sine_data()
        _, info = train_one("gru", X, y, Xv, yv, 2, cfg, seed=1)
        self.assertEqual([h["epoch"] for h in info["history"]], [1, 2, 3, 4, 5])
        for h in info["history"]:
            self.assertIn("trainMse", h)
            self.assertIn("valMse", h)

    def test_best_epoch_is_the_lowest_validation_loss(self):
        cfg = Config(epochs=5, hidden=8, batch=16)
        X, y, Xv, yv = self._sine_data()
        _, info = train_one("lstm", X, y, Xv, yv, 2, cfg, seed=2)
        lowest = min(h["valMse"] for h in info["history"])
        self.assertEqual(info["bestValMse"], lowest)
        self.assertEqual(info["bestEpoch"], next(h["epoch"] for h in info["history"] if h["valMse"] == lowest))

    def test_training_reduces_training_loss(self):
        cfg = Config(epochs=6, hidden=8, batch=16)
        X, y, Xv, yv = self._sine_data()
        _, info = train_one("gru", X, y, Xv, yv, 2, cfg, seed=1)
        self.assertLess(info["history"][-1]["trainMse"], info["history"][0]["trainMse"])


class TestSeedsAndMetrics(unittest.TestCase):
    def test_mean_and_std_over_seeds(self):
        runs = [{"rmse": 1.0, "mae": 2.0, "mape": 3.0, "r2": 0.5},
                {"rmse": 3.0, "mae": 4.0, "mape": 5.0, "r2": 0.9}]
        mean, std = _aggregate(runs)
        self.assertEqual(mean["rmse"], 2.0)
        self.assertAlmostEqual(std["rmse"], round(np.std([1.0, 3.0], ddof=1), 4))

    def test_perfect_prediction(self):
        m = evaluate([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        self.assertEqual((m["rmse"], m["mae"], m["mape"], m["r2"]), (0.0, 0.0, 0.0, 1.0))

    def test_known_errors(self):
        m = evaluate([100.0, 200.0], [110.0, 190.0])
        self.assertEqual(m["mae"], 10.0)
        self.assertEqual(m["rmse"], 10.0)
        self.assertAlmostEqual(m["mape"], 7.5, places=4)

    def test_direction_accuracy(self):
        # reference 100: real moves up, down, up; predicted up, up, down -> 1 of 3 right
        m = evaluate([110.0, 90.0, 105.0], [101.0, 102.0, 99.0], reference=[100.0, 100.0, 100.0])
        self.assertAlmostEqual(m["da"], 33.33, places=2)
        self.assertNotIn("da", evaluate([1.0], [1.0]))


if __name__ == "__main__":
    unittest.main()
