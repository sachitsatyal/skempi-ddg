"""Frozen ESM-2 embeddings -> MLP head. The floor every other model must beat."""
from __future__ import annotations

import torch
import torch.nn as nn


class DeltaMLP(nn.Module):
    """Predicts ddG from the (mutant - wild-type) embedding difference.

    `mode` controls what the head sees:
      delta  -- difference only (default; cheapest, usually strongest)
      concat -- [wt, mut, delta]
    """

    def __init__(self, dim: int, hidden: int = 512, dropout: float = 0.2,
                 mode: str = "delta"):
        super().__init__()
        self.mode = mode
        in_dim = dim if mode == "delta" else dim * 3
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        if self.mode == "delta":
            x = batch["delta"]
        else:
            x = torch.cat([batch["wt"], batch["mut"], batch["delta"]], dim=-1)
        return self.net(x).squeeze(-1)
