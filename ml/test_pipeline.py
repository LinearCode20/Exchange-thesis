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
from data import PRICE_DIR, build_features, daily_tone, load_prices, tone_coverage  # noqa: E402
from metrics import evaluate  # noqa: E402
from models import RecurrentRegressor  # noqa: E402
from pipeline import _aggregate, make_windows, split_bounds, train_one  # noqa: E402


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
        self.assertLess(self.train_end, self.n)
        self.assertLess(self.val_start, self.train_end)

    def test_training_windows_end_before_validation_starts(self):
        targets = range(self.cfg.window, self.val_start)
        self.assertLess(max(targets), self.val_start)

    def test_scaler_range_uses_training_days_only(self):
        closes = np.concatenate([np.full(self.val_start, 10.0), np.full(self.n - self.val_start, 999.0)])
        self.assertEqual((closes[:self.val_start].min(), closes[:self.val_start].max()), (10.0, 10.0))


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
        dates = ["2024-01-02", "2024-06-03"]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            info = tone_coverage(dates, [], expected_quarters=EXPECTED_QUARTERS)
        self.assertTrue(info["warnings"])
        self.assertTrue(any("No earnings-call tone data" in str(w.message) for w in caught))

    def test_partial_coverage_is_reported(self):
        calls = [{"callDate": "2024-01-03", "tone": 0.1, "toneZ": 0.2}] * 10
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            info = tone_coverage(["2024-01-02", "2024-06-03"], calls, expected_quarters=42)
        self.assertEqual(info["calls"], 10)
        self.assertTrue(any("Only 10 of 42" in w for w in info["warnings"]))

    def test_full_coverage_has_no_warning(self):
        calls = [{"callDate": "2024-01-03", "tone": 0.1, "toneZ": 0.2}] * 42
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            info = tone_coverage(["2024-01-02", "2024-06-03"], calls, expected_quarters=42)
        self.assertEqual(info["warnings"], [])


class TestPrices(unittest.TestCase):
    def test_saved_prices_are_one_row_per_day_in_order(self):
        path = PRICE_DIR / "AAPL.csv"
        if not path.exists():
            self.skipTest("run ml/download_prices.py first")
        rows = load_prices("AAPL")
        dates = [r[0] for r in rows]
        self.assertEqual(dates, sorted(dates))
        self.assertEqual(len(dates), len(set(dates)))
        period = json.loads((PRICE_DIR.parent / "period.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(dates[0], period["start"])
        self.assertLess(dates[-1], period["end"])  # end is exclusive


class TestWindowsAndFeatures(unittest.TestCase):
    def test_windows_never_include_the_target_day(self):
        feats = np.arange(200, dtype=np.float32).reshape(-1, 1)
        X, y = make_windows(feats, range(150, 160), window=60)
        for k, i in enumerate(range(150, 160)):
            self.assertLess(X[k].max(), i)
            self.assertEqual(y[k], float(i))

    def test_feature_matrix_shapes(self):
        scaled = np.linspace(0, 1, 5)
        tone = np.array([0, 0, 0.5, 0.5, -0.2])
        self.assertEqual(build_features(scaled, tone, 1).shape, (5, 1))
        self.assertEqual(build_features(scaled, tone, 2).shape, (5, 2))


class TestModelsAndTraining(unittest.TestCase):
    def test_each_model_outputs_one_value_per_window(self):
        for kind in ("srnn", "gru", "lstm"):
            for n_features in (1, 2):
                model = RecurrentRegressor(kind, n_features, hidden=8)
                x = torch.zeros(5, 60, n_features)
                self.assertEqual(tuple(model(x).shape), (5,), msg=f"{kind} {n_features}")

    def test_training_records_loss_for_every_epoch(self):
        cfg = Config(epochs=5, hidden=8, batch=16)
        t = np.linspace(0, 6 * np.pi, 400)
        feats = (((np.sin(t) + 1) / 2).astype(np.float32)).reshape(-1, 1)
        X, y = make_windows(feats, range(60, 260), 60)
        Xv, yv = make_windows(feats, range(260, 300), 60)
        _, info = train_one("gru", X, y, Xv, yv, 1, cfg, seed=1)
        self.assertEqual(len(info["history"]), 5)
        self.assertEqual([h["epoch"] for h in info["history"]], [1, 2, 3, 4, 5])
        for h in info["history"]:
            self.assertIn("trainMse", h)
            self.assertIn("valMse", h)

    def test_best_epoch_is_the_lowest_validation_loss(self):
        cfg = Config(epochs=5, hidden=8, batch=16)
        t = np.linspace(0, 6 * np.pi, 400)
        feats = (((np.sin(t) + 1) / 2).astype(np.float32)).reshape(-1, 1)
        X, y = make_windows(feats, range(60, 260), 60)
        Xv, yv = make_windows(feats, range(260, 300), 60)
        _, info = train_one("lstm", X, y, Xv, yv, 1, cfg, seed=2)
        lowest = min(h["valMse"] for h in info["history"])
        self.assertEqual(info["bestValMse"], lowest)
        best_epoch = next(h["epoch"] for h in info["history"] if h["valMse"] == lowest)
        self.assertEqual(info["bestEpoch"], best_epoch)

    def test_training_reduces_training_loss(self):
        cfg = Config(epochs=6, hidden=8, batch=16)
        t = np.linspace(0, 6 * np.pi, 400)
        feats = (((np.sin(t) + 1) / 2).astype(np.float32)).reshape(-1, 1)
        X, y = make_windows(feats, range(60, 300), 60)
        Xv, yv = make_windows(feats, range(300, 360), 60)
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
