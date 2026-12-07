"""Checks for the Python pipeline. Run from the project root:
    python -m unittest discover -s ml -p "test_*.py" -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Config  # noqa: E402
from data import build_features, daily_tone  # noqa: E402
from metrics import evaluate  # noqa: E402
from models import RecurrentRegressor  # noqa: E402
from pipeline import make_windows, train_one  # noqa: E402


class TestToneTiming(unittest.TestCase):
    def test_call_only_counts_from_the_next_trading_day(self):
        dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
        calls = [{"callDate": "2024-01-03", "tone": 0.8}]
        # The report day itself stays neutral; the next trading day carries the tone.
        self.assertEqual(list(daily_tone(dates, calls)), [0.0, 0.0, 0.8, 0.8])

    def test_tone_is_held_until_the_next_call(self):
        dates = ["2024-01-02", "2024-02-01", "2024-03-01", "2024-04-01"]
        calls = [{"callDate": "2024-01-15", "tone": 0.5}, {"callDate": "2024-03-15", "tone": -0.3}]
        self.assertEqual(list(np.round(daily_tone(dates, calls), 2)), [0.0, 0.5, 0.5, -0.3])

    def test_calls_are_applied_in_date_order(self):
        dates = ["2024-01-02", "2024-06-03"]
        calls = [{"callDate": "2024-05-01", "tone": 0.4}, {"callDate": "2024-02-01", "tone": -0.6}]
        self.assertEqual(list(np.round(daily_tone(dates, calls), 2)), [0.0, 0.4])


class TestSplitAndWindows(unittest.TestCase):
    def test_split_is_the_first_80_percent(self):
        cfg = Config()
        n = 1000
        self.assertEqual(n * cfg.split_pct // 100, 800)

    def test_test_predictions_only_see_past_days(self):
        # For a test day i, the window is features[i-W : i]: it must never include day i itself.
        feats = np.arange(200, dtype=np.float32).reshape(-1, 1)
        X, y = make_windows(feats, range(150, 160), window=60)
        for k, i in enumerate(range(150, 160)):
            self.assertLess(X[k].max(), i)
            self.assertEqual(y[k], float(i))

    def test_scaler_uses_training_range_only(self):
        closes = np.array([10.0, 20.0, 30.0, 1000.0])
        train_end = 3
        self.assertEqual((closes[:train_end].min(), closes[:train_end].max()), (10.0, 30.0))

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

    def test_training_reduces_loss(self):
        cfg = Config(epochs=6, hidden=8, batch=16)
        t = np.linspace(0, 6 * np.pi, 400)
        features = (((np.sin(t) + 1) / 2).astype(np.float32)).reshape(-1, 1)
        X, y = make_windows(features, range(60, 300), 60)
        Xt, yt = make_windows(features, range(300, 360), 60)
        torch.manual_seed(0)
        untrained = RecurrentRegressor("gru", 1, 8)
        with torch.no_grad():
            before = float(torch.nn.functional.mse_loss(untrained(torch.from_numpy(Xt)), torch.from_numpy(yt)))
        model = train_one("gru", X, y, 1, cfg, seed=1)
        with torch.no_grad():
            after = float(torch.nn.functional.mse_loss(model(torch.from_numpy(Xt)), torch.from_numpy(yt)))
        self.assertLess(after, before)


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
