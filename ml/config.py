"""Experiment settings (one place, used by every model and feature set)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    window: int = 60  # input window (trading days)
    hidden: int = 32  # recurrent hidden units (same for all models)
    epochs: int = 20  # same training budget for all models
    batch: int = 32
    lr: float = 0.001
    split_pct: int = 80  # first 80% of the days = training, last 20% = testing (chronological)
    clip_norm: float = 1.0
    seed: int = 42

    def to_json(self) -> dict:
        return {
            "window": self.window,
            "hidden": self.hidden,
            "epochs": self.epochs,
            "batch": self.batch,
            "lr": self.lr,
            "splitPct": self.split_pct,
            "clipNorm": self.clip_norm,
            "seed": self.seed,
        }


STOCKS = {
    "AAPL": "Apple Inc.",
    "MSFT": "Microsoft Corporation",
    "NVDA": "NVIDIA Corporation",
    "TSLA": "Tesla, Inc.",
}

# Seed offsets so the three models do not share an initialisation stream.
MODEL_SEED_OFFSET = {"srnn": 101, "gru": 202, "lstm": 303}

# The two input feature sets shown on the dashboard. Value = number of input features per day.
FEATURE_SETS = {"price": 1, "price+transcript": 2}

DEFAULT = Config()
