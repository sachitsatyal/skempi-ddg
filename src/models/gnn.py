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


def masked_mean_pool(x: torch.Tensor, mask: torch.Tensor, batch: torch.Tensor,
                     n_graphs: int):
    """Mean of x over the masked nodes of each graph, plus a per-graph flag.

    Returns (pooled, has_any) where pooled[g] is the mean of x over nodes of
    graph g whose mask is 1, or zeros if that graph has none, and has_any[g] is
    1.0 when graph g has at least one masked node.

    Deliberately NOT global_mean_pool(x * mask): that divides by the graph's
    total node count, so one mutated residue in a 100-node interface arrives
    attenuated 100x, and the attenuation varies with interface size.
    """
    summed = torch.zeros(n_graphs, x.shape[-1], device=x.device, dtype=x.dtype)
    summed.index_add_(0, batch, x * mask)
    counts = torch.zeros(n_graphs, 1, device=x.device, dtype=x.dtype)
    counts.index_add_(0, batch, mask)
    return summed / counts.clamp(min=1.0), (counts > 0).to(x.dtype)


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
        struct_dim: int = 42,
        embed_proj_dim: int | None = None,
        embed_dropout: float = 0.3,
        global_dim: int = 0,
        global_proj_dim: int = 128,
    ):
        super().__init__()
        from torch_geometric.nn import GINEConv, global_mean_pool, global_max_pool

        self.rbf = RBFExpansion(n_rbf, cutoff)
        self.edge_proj = nn.Linear(n_rbf, hidden)
        # Node features mix 0/1 one-hots with raw ESM-2 embeddings on a quite
        # different scale. Without normalising first, the projection is
        # dominated by the embedding block and the model does not train.
        # Node features are [wt one-hot(20) | mut one-hot(20) | is_mut | side |
        # per-residue ESM-2(1280)]. Feeding 1280 raw embedding dims per node
        # into a 4k-graph training set overfits within one epoch, so the
        # embedding block is squeezed first and dropped out heavily, while the
        # 42 structural dims pass through untouched.
        self.struct_dim = struct_dim
        emb_dim = max(0, in_dim - struct_dim)
        if embed_proj_dim and emb_dim > 0:
            self.embed_proj = nn.Sequential(
                nn.LayerNorm(emb_dim),
                nn.Linear(emb_dim, embed_proj_dim),
                nn.GELU(),
                nn.Dropout(embed_dropout),
            )
            effective_in = struct_dim + embed_proj_dim
        else:
            self.embed_proj = None
            effective_in = in_dim

        self.node_norm = nn.LayerNorm(effective_in)
        self.node_proj = nn.Linear(effective_in, hidden)

        # Graph-level pooled sequence delta, when supplied.
        self.global_dim = global_dim
        if global_dim:
            self.global_proj = nn.Sequential(
                nn.LayerNorm(global_dim),
                nn.Linear(global_dim, global_proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        else:
            self.global_proj = None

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
        # 3 pooled vectors + a scalar flag saying whether any mutated residue
        # is actually inside the interface shell.
        readout_dim = hidden * 3 + 1 + (global_proj_dim if global_dim else 0)
        self.head = nn.Sequential(
            nn.Linear(readout_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2 if heteroscedastic else 1),
        )
        if heteroscedastic:
            nn.init.constant_(self.head[-1].bias[1:], 1.0)

    def forward(self, data) -> torch.Tensor:
        if self.embed_proj is not None:
            structural = data.x[:, : self.struct_dim]
            squeezed = self.embed_proj(data.x[:, self.struct_dim :])
            node_in = torch.cat([structural, squeezed], dim=-1)
        else:
            node_in = data.x
        x = self.node_proj(self.node_norm(node_in))
        e = self.edge_proj(self.rbf(data.edge_attr))

        for conv, norm in zip(self.convs, self.norms):
            h = conv(x, data.edge_index, e)
            x = norm(x + self.dropout(h))     # residual: shallow graphs oversmooth fast

        batch = getattr(data, "batch", torch.zeros(x.shape[0], dtype=torch.long,
                                                   device=x.device))
        n_graphs = int(batch.max().item()) + 1 if batch.numel() else 1

        # Mutated residues carry the signal, so pool them separately. Averaging
        # over MUTATED nodes, not over all nodes: global_mean_pool divides by
        # total node count, which attenuates a single substitution ~100x and
        # makes the signal depend on interface size.
        # ~30% of records have every mutation outside the interface shell, so
        # mut_pool is an all-zero block for them; has_mut says which case it is.
        is_mut = data.x[:, 40:41]
        mut_pool, has_mut = masked_mean_pool(x, is_mut, batch, n_graphs)

        parts = [self._mean_pool(x, batch), self._max_pool(x, batch), mut_pool, has_mut]
        if self.global_proj is not None:
            parts.append(self.global_proj(data.graph_delta.view(n_graphs, -1)))
        g = torch.cat(parts, dim=-1)
        out = self.head(g)
        if not self.heteroscedastic:
            return out.squeeze(-1)
        mu, logvar = out[:, 0], out[:, 1].clamp(self.min_logvar, self.max_logvar)
        return mu, logvar
