"""Interface extraction and graph construction from SKEMPI PDB files.

The graph is built over INTERFACE residues only (anything within
`interface_cutoff` heavy-atom distance of the partner side), which keeps each
graph to ~40-120 nodes instead of ~500 and makes the GNN train on a laptop.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from pathlib import Path

import numpy as np

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M", "SEC": "C", "PYL": "K",
}


@dataclass
class Interface:
    """One side-resolved interface, ready to be turned into a graph."""
    res_ids: list[tuple[str, str]]   # (chain, resnum_with_icode)
    res_aa: list[str]                # one-letter codes, aligned to res_ids
    coords: np.ndarray               # (N, 3) CA coordinates
    side: np.ndarray                 # (N,) 0 = chains_a, 1 = chains_b
    seqs: dict[str, str]             # chain -> full one-letter sequence
    seq_index: list[int]             # position of each node in its chain seq
    # Full chain, not just the interface: chain -> {pdb resnum -> index in seqs}.
    # Mutations are resolved against this, because many SKEMPI mutations lie
    # outside the interface shell but still need a sequence position.
    resnum_index: dict[str, dict[str, int]]

    def node_of(self) -> dict[tuple[str, int], int]:
        """(chain, sequence index) -> node position in the interface graph."""
        return {(c, si): i for i, ((c, _p), si)
                in enumerate(zip(self.res_ids, self.seq_index))}


def _resnum(residue) -> str:
    _, num, icode = residue.get_id()
    return f"{num}{icode.strip()}"


def load_structure(pdb_path: Path):
    from Bio.PDB import PDBParser
    parser = PDBParser(QUIET=True)
    return parser.get_structure(pdb_path.stem, str(pdb_path))


def extract_interface(
    pdb_path: Path,
    chains_a: str,
    chains_b: str,
    *,
    cutoff: float = 8.0,
    model_index: int = 0,
) -> Interface:
    from Bio.PDB import Selection

    model = load_structure(pdb_path)[model_index]
    set_a, set_b = set(chains_a), set(chains_b)

    def side_residues(chain_set: set[str]):
        out = []
        for chain in model:
            if chain.id not in chain_set:
                continue
            for res in chain:
                if res.get_id()[0] != " ":          # skip hetero/water
                    continue
                if res.get_resname() not in THREE_TO_ONE:
                    continue
                if "CA" not in res:
                    continue
                out.append((chain.id, res))
        return out

    res_a, res_b = side_residues(set_a), side_residues(set_b)
    if not res_a or not res_b:
        raise ValueError(f"{pdb_path.stem}: empty side (a={len(res_a)}, b={len(res_b)})")

    # Heavy-atom coordinates per residue, for the distance test.
    def heavy(res):
        return np.array([a.coord for a in res if a.element != "H"], dtype=np.float32)

    heavy_b = [heavy(r) for _, r in res_b]
    stacked_b = np.concatenate(heavy_b, axis=0)
    owner_b = np.concatenate([np.full(len(h), i) for i, h in enumerate(heavy_b)])

    keep_a: set[int] = set()
    keep_b: set[int] = set()
    for i, (_, r) in enumerate(res_a):
        ha = heavy(r)
        d = np.linalg.norm(ha[:, None, :] - stacked_b[None, :, :], axis=-1)
        hit = d.min(axis=0) <= cutoff
        if hit.any():
            keep_a.add(i)
            keep_b.update(np.unique(owner_b[hit]).tolist())

    selected = (
        [(res_a[i], 0) for i in sorted(keep_a)] + [(res_b[i], 1) for i in sorted(keep_b)]
    )
    if not selected:
        raise ValueError(f"{pdb_path.stem}: no interface residues within {cutoff} A")

    # Full chain sequences, so a sequence model can be indexed consistently.
    seqs: dict[str, str] = {}
    chain_order: dict[str, list[str]] = {}
    resnum_index: dict[str, dict[str, int]] = {}
    for chain in model:
        if chain.id not in set_a | set_b:
            continue
        aas, ids = [], []
        for res in chain:
            if res.get_id()[0] != " " or res.get_resname() not in THREE_TO_ONE:
                continue
            aas.append(THREE_TO_ONE[res.get_resname()])
            ids.append(_resnum(res))
        seqs[chain.id] = "".join(aas)
        chain_order[chain.id] = ids
        # Last occurrence wins only if a resnum repeats, which it should not;
        # built forwards so the first occurrence is kept.
        resnum_index[chain.id] = {}
        for i, rid in enumerate(ids):
            resnum_index[chain.id].setdefault(rid, i)

    res_ids, res_aa, coords, side, seq_index = [], [], [], [], []
    for (chain_id, res), s in selected:
        rid = _resnum(res)
        res_ids.append((chain_id, rid))
        res_aa.append(THREE_TO_ONE[res.get_resname()])
        coords.append(res["CA"].coord)
        side.append(s)
        seq_index.append(chain_order[chain_id].index(rid))

    return Interface(
        res_ids=res_ids,
        res_aa=res_aa,
        coords=np.asarray(coords, dtype=np.float32),
        side=np.asarray(side, dtype=np.int64),
        seqs=seqs,
        seq_index=seq_index,
        resnum_index=resnum_index,
    )


def to_graph(iface: Interface, *, knn: int = 16, radius: float = 12.0):
    """Build a torch_geometric Data object: kNN edges capped at `radius`."""
    import torch
    from torch_geometric.data import Data

    xyz = torch.from_numpy(iface.coords)
    n = xyz.shape[0]
    d = torch.cdist(xyz, xyz)
    d.fill_diagonal_(float("inf"))

    k = min(knn, n - 1) if n > 1 else 0
    if k == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 1), dtype=torch.float32)
    else:
        dist, idx = torch.topk(d, k, largest=False)
        src = torch.arange(n).unsqueeze(1).expand(-1, k).reshape(-1)
        dst = idx.reshape(-1)
        w = dist.reshape(-1)
        mask = w <= radius
        edge_index = torch.stack([src[mask], dst[mask]], dim=0)
        edge_attr = w[mask].unsqueeze(-1)

    return Data(
        pos=xyz,
        edge_index=edge_index,
        edge_attr=edge_attr,
        side=torch.from_numpy(iface.side),
        num_nodes=n,
    )


MUT_RE = re.compile(r"^(?P<wt>[A-Z])(?P<chain>[A-Za-z0-9])(?P<pos>-?\d+[A-Za-z]?)(?P<mut>[A-Z])$")


def mutate_sequence(seq: str, pos: int, wt: str, mut: str) -> str:
    """Apply one substitution at 0-based `pos`, verifying the wild type first."""
    if not 0 <= pos < len(seq):
        raise ValueError(f"position {pos} outside sequence of length {len(seq)}")
    if seq[pos] != wt:
        raise ValueError(f"expected {wt} at {pos}, found {seq[pos]}")
    return seq[:pos] + mut + seq[pos + 1:]


def resolve_residue_in(
    iface: Interface, chain: str, pos: str, wt: str, numbering: str
) -> int:
    """Index of a mutation in its chain sequence under ONE numbering scheme.

      "pdb"     -- the deposited PDB's own residue numbers, with gaps and
                   insertion codes
      "cleaned" -- 1-based sequential within the chain, as used by SKEMPI's
                   renumbered structures

    Raises if the position is absent or the wild-type letter disagrees. Looks at
    the WHOLE chain, not only interface residues: many SKEMPI mutations are
    second-shell or distal.
    """
    if chain not in iface.seqs:
        raise ValueError(f"chain {chain} not in structure")
    seq = iface.seqs[chain]

    if numbering == "pdb":
        idx = iface.resnum_index.get(chain, {}).get(pos)
        if idx is None:
            raise ValueError(f"position {pos} not found in chain {chain} (pdb numbering)")
    elif numbering == "cleaned":
        m = re.match(r"^(-?\d+)", pos)
        if m is None:
            raise ValueError(f"position {pos} is not numeric (cleaned numbering)")
        idx = int(m.group(1)) - 1
        if not 0 <= idx < len(seq):
            raise ValueError(
                f"position {pos} outside chain {chain} of length {len(seq)} "
                f"(cleaned numbering)"
            )
    else:
        raise ValueError(f"unknown numbering: {numbering!r}")

    if seq[idx] != wt:
        raise ValueError(
            f"wild-type {wt} != {seq[idx]} at chain {chain} index {idx} "
            f"({numbering} numbering)"
        )
    return idx


def parse_mutations_consistent(
    iface: Interface, mutation_str: str, numbering: str
) -> list[tuple[str, int, str, str, str]]:
    """Resolve every token of one record under a SINGLE numbering scheme.

    Mixing schemes within a record lets two tokens collide on one index -- one
    overwrites the other and the wild-type check then fails, or worse, passes.
    Duplicate indices are rejected outright.
    """
    out: list[tuple[str, int, str, str, str]] = []
    seen: dict[tuple[str, int], tuple[str, str]] = {}   # (chain, idx) -> (token, mut)
    for token in mutation_str.split(","):
        tok = token.strip()
        m = MUT_RE.match(tok)
        if m is None:
            raise ValueError(f"unparseable mutation token: {tok!r}")
        idx = resolve_residue_in(iface, m["chain"], m["pos"], m["wt"], numbering)
        key = (m["chain"], idx)
        if key in seen:
            prev_tok, prev_mut = seen[key]
            if prev_mut == m["mut"]:
                # SKEMPI lists some mutations twice in one record. Identical
                # substitutions are redundancy, not a conflict: keep one.
                continue
            raise ValueError(
                f"{tok} and {prev_tok} both resolve to chain {key[0]} index "
                f"{key[1]} under {numbering} numbering, with different "
                f"substitutions ({prev_mut} vs {m['mut']})"
            )
        seen[key] = (tok, m["mut"])
        out.append((m["chain"], idx, m["wt"], m["mut"], numbering))
    return out


NUMBERINGS = ("pdb", "cleaned")


def choose_numbering(
    iface: Interface, mutation_strings: list[str]
) -> tuple[str, dict[str, int]]:
    """Pick one numbering for a whole complex, by majority vote over its records.

    Single-point mutations are often ambiguous on their own -- both schemes can
    land on residues sharing a wild-type letter. Multi-point records are far
    more constrained, so deciding per complex lets the informative records fix
    the scheme for the ambiguous ones. Ties go to "pdb", since the structures
    are the deposited RCSB files.
    """
    counts: dict[str, int] = {n: 0 for n in NUMBERINGS}
    both_same = both_diff = 0

    for ms in mutation_strings:
        resolved: dict[str, list[int]] = {}
        for numbering in NUMBERINGS:
            try:
                targets = parse_mutations_consistent(iface, ms, numbering)
            except ValueError:
                continue
            counts[numbering] += 1
            resolved[numbering] = [t[1] for t in targets]
        if len(resolved) == len(NUMBERINGS):
            if resolved["pdb"] == resolved["cleaned"]:
                both_same += 1      # the choice cannot matter
            else:
                both_diff += 1      # genuinely ambiguous: same wild-type letter,
                                    # different residue
    counts["both_same"] = both_same
    counts["both_diff"] = both_diff

    best = max(NUMBERINGS, key=lambda n: (counts[n], n == "pdb"))
    return best, counts


def parse_mutations_best(
    iface: Interface, candidates: list[str], numbering: str
) -> tuple[list[tuple[str, int, str, str, str]], str, str]:
    """Resolve a record, preferring the complex's chosen numbering.

    Tries each candidate mutation string (SKEMPI gives two columns) under the
    chosen numbering first, then under the other as a last resort. Returns
    (targets, string used, numbering used) so the caller can report how often
    the fallback was needed.
    """
    last: Exception | None = None
    order = [numbering] + [n for n in NUMBERINGS if n != numbering]
    for nb in order:
        for cand in candidates:
            if not cand:
                continue
            try:
                return parse_mutations_consistent(iface, cand, nb), cand, nb
            except ValueError as exc:
                last = exc
    raise ValueError(str(last) if last else "no candidate mutation strings given")


def mutation_node_indices_best(
    iface: Interface, candidates: list[str], numbering: str
) -> tuple[list[int], str, str]:
    """Node positions for a record, trying both SKEMPI mutation columns.

    The graph path must resolve mutations exactly as the embedding path does.
    When it used the cleaned column alone, 48.7% of records failed to resolve
    and silently reached the model with no mutation marked -- the GNN was being
    shown an interface without being told what changed in it.

    Returns (node indices, mutation string used, numbering used). -1 marks a
    mutation that resolved in the chain but lies outside the interface shell.
    """
    targets, used, nb = parse_mutations_best(iface, candidates, numbering)
    node_of = iface.node_of()
    return [node_of.get((chain, idx), -1) for chain, idx, _w, _m, _n in targets], used, nb


def mutation_node_indices(
    iface: Interface, mutation_str: str, numbering: str = "pdb"
) -> list[int]:
    """Node positions in the interface graph for each mutation.

    Returns -1 for a mutation that resolves in the chain but lies outside the
    interface shell -- a real and common case, not an error. The caller decides
    whether to widen the cutoff or leave those nodes unmarked.
    """
    node_of = iface.node_of()
    return [
        node_of.get((chain, idx), -1)
        for chain, idx, _wt, _mut, _nb in parse_mutations_consistent(
            iface, mutation_str, numbering
        )
    ]
