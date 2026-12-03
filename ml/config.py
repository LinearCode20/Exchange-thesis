"""Shared experiment settings. Kept identical to the JavaScript trainer
(the JavaScript trainer that was used before the Python migration)."""

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Config:
    window: int = 60  # input window (trading days)
    horizon: int = 60  # future days to project
    hidden: int = 32  # recurrent hidden units (same for all models)
    epochs: int = 20  # same training budget for all models
    batch: int = 32
    lr: float = 0.001
    split_pct: int = 80  # chronological train / test split
    val_pct: int = 10  # last 10% of the TRAIN segment is validation (model selection)
    clip_norm: float = 1.0
    seed: int = 42

    def to_json(self) -> dict:
        """Same keys the Next.js dashboard reads from data/results/*.json."""
        return {
            "window": self.window,
            "horizon": self.horizon,
            "hidden": self.hidden,
            "epochs": self.epochs,
            "batch": self.batch,
            "lr": self.lr,
            "splitPct": self.split_pct,
            "valPct": self.val_pct,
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

FEATURE_SETS = {"price": 1, "price+transcript": 2}

DEFAULT = Config()
