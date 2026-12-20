"""Interface GNN over the mutated complex.

Nodes are interface residues, features are [wt one-hot | mut one-hot |
is_mutated | side | optional per-residue ESM-2]. Edge features carry the CA-CA
distance through an RBF expansion so the network sees geometry, not just
topology.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class RBFExpansion(nn.Module):
    def __init__(self, n_rbf: int = 16, cutoff: float = 12.0):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0.0, cutoff, n_rbf))
        self.gamma = 1.0 / (self.centers[1] - self.centers[0]).item() ** 2

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        return torch.exp(-self.gamma * (d - self.centers) ** 2)


class InterfaceGNN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden: int = 256,
        n_layers: int = 3,
        dropout: float = 0.2,
        n_rbf: int = 16,
        cutoff: float = 12.0,
        heteroscedastic: bool = False,
        min_logvar: float = -7.0,
        max_logvar: float = 3.0,
    ):
        super().__init__()
        from torch_geometric.nn import GINEConv, global_mean_pool, global_max_pool

        self.rbf = RBFExpansion(n_rbf, cutoff)
        self.edge_proj = nn.Linear(n_rbf, hidden)
        self.node_proj = nn.Linear(in_dim, hidden)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(n_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, hidden)
            )
            self.convs.append(GINEConv(mlp, edge_dim=hidden))
            self.norms.append(nn.LayerNorm(hidden))

        self._mean_pool = global_mean_pool
        self._max_pool = global_max_pool
        self.dropout = nn.Dropout(dropout)
        self.heteroscedastic = heteroscedastic
        self.min_logvar, self.max_logvar = min_logvar, max_logvar
        self.head = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2 if heteroscedastic else 1),
        )
        if heteroscedastic:
            nn.init.constant_(self.head[-1].bias[1:], 1.0)

    def forward(self, data) -> torch.Tensor:
        x = self.node_proj(data.x)
        e = self.edge_proj(self.rbf(data.edge_attr))

        for conv, norm in zip(self.convs, self.norms):
            h = conv(x, data.edge_index, e)
            x = norm(x + self.dropout(h))     # residual: shallow graphs oversmooth fast

        batch = getattr(data, "batch", torch.zeros(x.shape[0], dtype=torch.long,
                                                   device=x.device))
        # Mutated residues carry the signal, so pool them separately from the
        # whole interface rather than letting them average away.
        is_mut = data.x[:, 40:41]
        mut_pool = self._mean_pool(x * is_mut, batch)
        g = torch.cat([self._mean_pool(x, batch), self._max_pool(x, batch), mut_pool], dim=-1)
        out = self.head(g)
        if not self.heteroscedastic:
            return out.squeeze(-1)
        mu, logvar = out[:, 0], out[:, 1].clamp(self.min_logvar, self.max_logvar)
        return mu, logvar
