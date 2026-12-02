"""The three recurrent models: SRNN (baseline), GRU and LSTM (proposed).

All three read a window of shape (batch, window, n_features) and return one
predicted scaled close per sample. They use the same hidden size, output head
and training budget (see config.py)."""

from __future__ import annotations

import torch
import torch.nn as nn


class RecurrentRegressor(nn.Module):
    def __init__(self, kind: str, n_features: int, hidden: int = 32):
        super().__init__()
        kind = kind.lower()
        if kind == "srnn":
            self.rnn = nn.RNN(n_features, hidden, nonlinearity="tanh", batch_first=True)
        elif kind == "gru":
            self.rnn = nn.GRU(n_features, hidden, batch_first=True)
        elif kind == "lstm":
            self.rnn = nn.LSTM(n_features, hidden, batch_first=True)
        else:
            raise ValueError(f"unknown model kind: {kind}")
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.rnn(x)  # (batch, window, hidden)
        return self.head(output[:, -1, :]).squeeze(-1)  # predict from the last step
