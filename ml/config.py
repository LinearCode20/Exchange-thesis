"""Experiment settings (one place, used by every model and feature set).

Chronological layout of every stock's daily series:

    |<------------- first 80% ------------->|<- final 20% ->|
    |<--- training 70% --->|<- validation ->|    testing     |
                            (last 10% of the first 80%)

* Training: fits the weights.
* Validation: used ONLY to choose hyperparameters (ml/tune.py) and the best epoch of each run.
* Testing: the final 20%, used once per run for the reported numbers. Never used for any choice.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    window: int = 60  # input window (trading days) before each predicted day
    hidden: int = 64  # recurrent hidden units (same for all models); chosen on validation (ml/tune.py)
    epochs: int = 20  # same training budget for all models
    batch: int = 32
    lr: float = 0.003  # learning rate; chosen on validation (ml/tune.py)
    split_pct: int = 80  # first 80% of the days = training + validation; last 20% = testing
    val_pct: int = 10  # validation share of ALL days (the last 10% of the first 80%)
    clip_norm: float = 1.0
    seed: int = 42  # base seed; the reported runs use SEEDS below

    def to_json(self) -> dict:
        return {
            "window": self.window,
            "hidden": self.hidden,
            "epochs": self.epochs,
            "batch": self.batch,
            "lr": self.lr,
            "splitPct": self.split_pct,
            "valPct": self.val_pct,
            "clipNorm": self.clip_norm,
            "seed": self.seed,
        }


# Five independent runs per model and feature set. Reported as mean ± standard deviation.
SEEDS = (42, 43, 44, 45, 46)

# Grid searched on the VALIDATION segment only (ml/tune.py). The chosen values become DEFAULT.
TUNING_GRID = {
    "hidden": (16, 32, 64),
    "lr": (0.001, 0.003),
}

STOCKS = {
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft Corporation",
    "NVDA": "NVIDIA Corporation",
    "TSLA": "Tesla, Inc.",
}

# Fiscal quarters per stock whose real report date falls inside data/period.json (transcript coverage).
EXPECTED_QUARTERS = 40  # fiscal quarters whose call falls inside data/period.json (2016-01-01 → 2026-01-01)

# Seed offsets so the three models do not share an initialisation stream.
MODEL_SEED_OFFSET = {"srnn": 101, "gru": 202, "lstm": 303}

# The two input feature sets shown on the dashboard. Value = number of input features per day:
# price = daily return + position of the close in its window; price+transcript adds the call tone.
FEATURE_SETS = {"price": 2, "price+transcript": 3}

# Test forecasts are reported 1, 5, 20 and 60 trading days ahead (recursive forecast, see pipeline.py).
HORIZONS = (1, 5, 20, 60)

# Tone check: the 1-day results are also reported on the first 5 trading days after each earnings
# call (the market's reaction window), where the tone should matter most, and on all other days.
POST_CALL_DAYS = 5

DEFAULT = Config()
