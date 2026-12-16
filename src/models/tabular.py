"""Tabular models for Edge-IIoTset."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.ts_models import Detector


class TabularAE(Detector):
    """Under-complete auto-encoder trained on normal traffic only.
    Score = mean squared reconstruction error. LayerNorm (not BatchNorm) so
    that the federated state has no running statistics."""
    kind = "reconstruct"

    def __init__(self, d_in: int, hidden=(128, 64), latent: int = 16, dropout: float = 0.1):
        super().__init__()

        def mlp(sizes):
            layers = []
            for a, b in zip(sizes[:-2], sizes[1:-1]):
                layers += [nn.Linear(a, b), nn.LayerNorm(b), nn.GELU(), nn.Dropout(dropout)]
            layers.append(nn.Linear(sizes[-2], sizes[-1]))
            return nn.Sequential(*layers)
        self.enc = mlp([d_in, *hidden, latent])
        self.dec = mlp([latent, *reversed(hidden), d_in])

    def forward(self, x):
        return self.dec(self.enc(x))

    def loss(self, x):
        return F.mse_loss(self(x).float(), x.float())

    @torch.no_grad()
    def score(self, x):
        return (self(x).float() - x.float()).pow(2).mean(1)


class MLPClassifier(nn.Module):
    """Supervised binary classifier (used only in the leakage audit)."""

    def __init__(self, d_in: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)
