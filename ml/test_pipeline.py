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
from data import PRICE_DIR, daily_tone, load_prices, tone_coverage  # noqa: E402
from metrics import evaluate  # noqa: E402
from models import RecurrentRegressor  # noqa: E402
from pipeline import _aggregate, split_bounds, train_one, window_samples  # noqa: E402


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


class TestPerWindowScaling(unittest.TestCase):
    def test_inputs_are_scaled_by_their_own_window(self):
        closes = np.arange(1, 201, dtype=float)  # 1, 2, ..., 200
        X, y, lo, span = window_samples(closes, np.zeros(200), range(100, 103), window=60, n_features=1)
        self.assertTrue(np.all(X[:, :, 0] >= 0.0) and np.all(X[:, :, 0] <= 1.0))
        self.assertEqual(X[0, 0, 0], 0.0)  # oldest day of the window is the minimum
        self.assertEqual(X[0, -1, 0], 1.0)  # newest day of the window is the maximum

    def test_target_and_prediction_round_trip_to_the_price(self):
        closes = np.linspace(50, 240, 300)  # a long rally, far above any earlier level
        X, y, lo, span = window_samples(closes, np.zeros(300), range(100, 300), window=60, n_features=1)
        recovered = y * span + lo
        np.testing.assert_allclose(recovered, closes[100:300], rtol=1e-6)

    def test_window_uses_only_days_before_the_target(self):
        closes = np.arange(300, dtype=float)
        _, _, lo, span = window_samples(closes, np.zeros(300), range(100, 105), window=60, n_features=1)
        self.assertEqual(lo[0], closes[40:100].min())  # the 60 days before day 100, nothing later
        self.assertEqual(lo[0] + span[0], closes[40:100].max())

    def test_flat_window_does_not_divide_by_zero(self):
        closes = np.full(200, 42.0)
        X, y, lo, span = window_samples(closes, np.zeros(200), range(100, 102), window=60, n_features=1)
        self.assertTrue(np.all(np.isfinite(X)) and np.all(np.isfinite(y)))
        self.assertTrue(np.all(span > 0))

    def test_feature_shapes_for_both_input_sets(self):
        closes = np.linspace(1, 2, 200)
        tone = np.linspace(-1, 1, 200)
        X1, _, _, _ = window_samples(closes, tone, range(100, 110), 60, 1)
        X2, _, _, _ = window_samples(closes, tone, range(100, 110), 60, 2)
        self.assertEqual(X1.shape, (10, 60, 1))
        self.assertEqual(X2.shape, (10, 60, 2))
        self.assertAlmostEqual(float(X2[0, 0, 1]), float(tone[40]), places=5)  # tone column = tone of each input day


class TestToneTiming(unittest.TestCase):
    def test_call_only_counts_from_the_next_trading_day(self):
        dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
        calls = [{"callDate": "2024-01-03", "tone": 0.8}]
        self.assertEqual(list(daily_tone(dates, calls)), [0.0, 0.0, 0.8, 0.8])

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
            for n_features in (1, 2):
                model = RecurrentRegressor(kind, n_features, hidden=8)
                x = torch.zeros(5, 60, n_features)
                self.assertEqual(tuple(model(x).shape), (5,), msg=f"{kind} {n_features}")

    def _sine_data(self):
        t = np.linspace(0, 6 * np.pi, 400)
        closes = (np.sin(t) + 1) / 2 + 1.0
        X, y, _, _ = window_samples(closes, np.zeros(400), range(60, 360), 60, 1)
        return X[:200], y[:200], X[200:260], y[200:260]

    def test_training_records_loss_for_every_epoch(self):
        cfg = Config(epochs=5, hidden=8, batch=16)
        X, y, Xv, yv = self._sine_data()
        _, info = train_one("gru", X, y, Xv, yv, 1, cfg, seed=1)
        self.assertEqual([h["epoch"] for h in info["history"]], [1, 2, 3, 4, 5])
        for h in info["history"]:
            self.assertIn("trainMse", h)
            self.assertIn("valMse", h)

    def test_best_epoch_is_the_lowest_validation_loss(self):
        cfg = Config(epochs=5, hidden=8, batch=16)
        X, y, Xv, yv = self._sine_data()
        _, info = train_one("lstm", X, y, Xv, yv, 1, cfg, seed=2)
        lowest = min(h["valMse"] for h in info["history"])
        self.assertEqual(info["bestValMse"], lowest)
        self.assertEqual(info["bestEpoch"], next(h["epoch"] for h in info["history"] if h["valMse"] == lowest))

    def test_training_reduces_training_loss(self):
        cfg = Config(epochs=6, hidden=8, batch=16)
        X, y, Xv, yv = self._sine_data()
        _, info = train_one("gru", X, y, Xv, yv, 1, cfg, seed=1)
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


if __name__ == "__main__":
    unittest.main()
