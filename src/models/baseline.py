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


class HeteroscedasticDeltaMLP(nn.Module):
    """Predicts ddG and its own uncertainty: two heads on a shared trunk.

    The variance head learns input-dependent noise, so sigma reflects how hard
    a given mutation is rather than how much five seeds happened to disagree.
    Trained with beta-NLL (see train.beta_nll_loss), which keeps the mean fit
    from degrading -- plain Gaussian NLL lets a model "give up" on difficult
    points by inflating their variance instead of predicting them.
    """

    def __init__(self, dim: int, hidden: int = 512, dropout: float = 0.2,
                 mode: str = "delta", min_logvar: float = -7.0,
                 max_logvar: float = 3.0):
        super().__init__()
        self.mode = mode
        self.min_logvar, self.max_logvar = min_logvar, max_logvar
        in_dim = dim if mode == "delta" else dim * 3
        self.trunk = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.mean_head = nn.Linear(hidden // 2, 1)
        self.logvar_head = nn.Linear(hidden // 2, 1)
        # Start near the data variance rather than at 1.0, so early training is
        # not dominated by a wildly wrong variance estimate.
        nn.init.constant_(self.logvar_head.bias, 1.0)

    def forward(self, batch: dict[str, torch.Tensor]):
        if self.mode == "delta":
            x = batch["delta"]
        else:
            x = torch.cat([batch["wt"], batch["mut"], batch["delta"]], dim=-1)
        h = self.trunk(x)
        mu = self.mean_head(h).squeeze(-1)
        logvar = self.logvar_head(h).squeeze(-1).clamp(self.min_logvar, self.max_logvar)
        return mu, logvar
