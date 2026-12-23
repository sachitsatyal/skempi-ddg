"""Torch datasets. Sequence features are cached to disk; graphs are built once.

ESM-2 forward passes dominate runtime, so embeddings are precomputed into a
single .pt cache keyed by (pdb_id, chain, mutation_str). Build it with:

    python -m src.data.embed --records data/processed/records.parquet
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .structure import (
    choose_numbering,
    extract_interface,
    mutate_sequence,
    mutation_node_indices_best,
    to_graph,
)

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {a: i for i, a in enumerate(AA)}


__all__ = [
    "AA",
    "AA_INDEX",
    "InterfaceGraphDataset",
    "SequencePairDataset",
    "load_records",
    "mutate_sequence",   # re-exported from .structure for backwards compatibility
]


class SequencePairDataset(Dataset):
    """Returns precomputed (wt_embedding, mut_embedding, ddg) triples.

    The model sees the difference vector; keeping both sides lets you try
    concatenation or a siamese head without re-embedding.
    """

    def __init__(self, records: pd.DataFrame, cache_path: Path):
        self.records = records.reset_index(drop=True)
        cache = torch.load(cache_path, map_location="cpu")
        self.emb: dict[str, torch.Tensor] = cache["embeddings"]
        self.dim: int = cache["dim"]
        missing = [
            k for k in self._keys() if k[0] not in self.emb or k[1] not in self.emb
        ]
        if missing:
            raise KeyError(
                f"{len(missing)} records have no cached embedding; "
                f"re-run src.data.embed. First: {missing[0]}"
            )

    def _keys(self):
        for _, r in self.records.iterrows():
            yield (f"{r.complex_key}|wt", f"{r.complex_key}|{r.mutation_str}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int):
        r = self.records.iloc[i]
        wt = self.emb[f"{r.complex_key}|wt"]
        mut = self.emb[f"{r.complex_key}|{r.mutation_str}"]
        return {
            "wt": wt.float(),
            "mut": mut.float(),
            "delta": (mut - wt).float(),
            "y": torch.tensor(float(r.ddg), dtype=torch.float32),
            "n_mutations": int(r.n_mutations),
        }


class InterfaceGraphDataset(Dataset):
    """Interface graphs with per-node ESM-2 features and a mutation mask.

    Graphs are cached in memory on first access; with ~350 structures and
    ~100 nodes each this is a few hundred MB at most.
    """

    def __init__(
        self,
        records: pd.DataFrame,
        pdb_dir: Path,
        node_embeddings: Path | None = None,
        *,
        cutoff: float = 8.0,
        knn: int = 16,
        radius: float = 12.0,
        strict: bool = False,
        delta_embeddings: Path | None = None,
    ):
        self.records = records.reset_index(drop=True)
        self.pdb_dir = Path(pdb_dir)
        self.cutoff, self.knn, self.radius = cutoff, knn, radius
        self.strict = strict
        self._cache: dict[str, object] = {}
        self.node_emb = (
            torch.load(node_embeddings, map_location="cpu")["embeddings"]
            if node_embeddings
            else None
        )
        # Pooled mutant-minus-wild-type embedding, as a graph-level feature.
        # Node features are wild-type only, so without this the GNN competes
        # with the sequence baseline while being denied the baseline's main
        # signal. With it, structure has to add value on top of sequence --
        # which is the question actually worth answering.
        self.delta_emb = None
        if delta_embeddings is not None:
            same = (node_embeddings is not None
                    and Path(delta_embeddings) == Path(node_embeddings))
            self.delta_emb = (self.node_emb if same
                              else torch.load(delta_embeddings,
                                              map_location="cpu")["embeddings"])
        self.missing_delta = 0
        # Mutations that resolved but lie outside the interface shell, and
        # mutations that could not be resolved at all. Both are reported rather
        # than silently dropped -- see report().
        self.off_interface: list[tuple[str, str]] = []
        self.unresolved: list[tuple[str, str, str]] = []
        self.fallback_column = 0

    def _interface(self, r):
        """Interface, graph, and the numbering scheme chosen for this complex.

        The numbering is decided once from all of this complex's records, for
        the same reason as in embed.py: resolving token by token lets two
        mutations of one record collide on a single residue index.
        """
        key = r.complex_key
        if key not in self._cache:
            pdb_path = self.pdb_dir / f"{r.pdb_id}.pdb"
            iface = extract_interface(
                pdb_path, r.chains_a, r.chains_b, cutoff=self.cutoff
            )
            same = self.records[self.records.complex_key == key]
            cands = [str(v or "") for v in same["mutation_str"]]
            if "mutation_pdb" in same.columns:
                cands += [str(v or "") for v in same["mutation_pdb"]]
            numbering, _vote = choose_numbering(iface, [c for c in cands if c])
            self._cache[key] = (
                iface,
                to_graph(iface, knn=self.knn, radius=self.radius),
                numbering,
            )
        return self._cache[key]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int):
        r = self.records.iloc[i]
        iface, graph, numbering = self._interface(r)

        candidates = [r.mutation_str, str(getattr(r, "mutation_pdb", "") or "")]
        try:
            node_idx, used, _nb = mutation_node_indices_best(
                iface, candidates, numbering
            )
            if used != r.mutation_str:
                self.fallback_column += 1
        except ValueError as exc:
            self.unresolved.append((r.complex_key, r.mutation_str, str(exc)))
            if self.strict:
                raise
            node_idx = [-1] * len(r.mutation_str.split(","))

        # -1 means the mutation resolved in the chain but sits outside the
        # interface shell. Common and expected; it must NOT be written to the
        # graph, since index -1 would silently mark the last node instead.
        if all(j < 0 for j in node_idx):
            self.off_interface.append((r.complex_key, r.mutation_str))

        n = graph.num_nodes
        wt_onehot = torch.zeros(n, 20)
        mut_onehot = torch.zeros(n, 20)
        is_mut = torch.zeros(n, 1)
        for j, aa in enumerate(iface.res_aa):
            if aa in AA_INDEX:
                wt_onehot[j, AA_INDEX[aa]] = 1.0
                mut_onehot[j, AA_INDEX[aa]] = 1.0

        for tok, j in zip(r.mutation_str.split(","), node_idx):
            if j < 0:
                continue
            new_aa = tok.strip()[-1]
            if new_aa in AA_INDEX:
                mut_onehot[j] = 0.0
                mut_onehot[j, AA_INDEX[new_aa]] = 1.0
                is_mut[j, 0] = 1.0

        feats = [wt_onehot, mut_onehot, is_mut, graph.side.unsqueeze(-1).float()]
        if self.node_emb is not None:
            key = f"{r.complex_key}|nodes"
            if key in self.node_emb:
                feats.append(self.node_emb[key].float())

        out = graph.clone()
        out.x = torch.cat(feats, dim=-1)

        if self.delta_emb is not None:
            wt = self.delta_emb.get(f"{r.complex_key}|wt")
            mut = self.delta_emb.get(f"{r.complex_key}|{r.mutation_str}")
            if wt is None or mut is None:
                self.missing_delta += 1
                dim = wt.shape[-1] if wt is not None else (
                    mut.shape[-1] if mut is not None else 0)
                delta = torch.zeros(dim)
            else:
                delta = (mut - wt).float()
            out.graph_delta = delta.unsqueeze(0)      # (1, D); collates to (B, D)
        out.y = torch.tensor([float(r.ddg)], dtype=torch.float32)
        out.record_id = torch.tensor([i], dtype=torch.long)
        return out


    def report(self) -> str:
        """Call after one pass over the dataset to see what the graph missed."""
        n = max(1, len(self.records))
        return (
            f"interface graphs: {len(self._cache)} complexes cached\n"
            f"  mutations outside the interface shell : {len(self.off_interface)} "
            f"({100.0 * len(self.off_interface) / n:.1f}%) -- no mutation mark in the graph\n"
            f"  resolved via the other mutation column: {self.fallback_column}\n"
            f"  unresolved                            : {len(self.unresolved)} "
            f"({100.0 * len(self.unresolved) / n:.1f}%)"
            + (f"\n  records missing a delta embedding     : {self.missing_delta}"
               if self.delta_emb is not None else "")
        )


def load_records(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)
