"""Precompute ESM-2 embeddings for every (complex, mutation) pair.

Each CHAIN is embedded separately. ESM-2 is a single-chain model: concatenating
the two sides of a complex into one sequence creates a chimera it was never
trained on, and makes per-residue indexing ambiguous. Per-chain embedding also
lets the wild-type chains be reused across every mutation of that complex, which
is a large speedup since most mutations touch only one chain.

Mutation positions are resolved against the WHOLE chain (see
structure.resolve_residue), not just the interface shell -- many SKEMPI
mutations are second-shell or distal, and a sequence model needs only the
chain index.

Three cache entry kinds are written:
  <complex>|wt            length-weighted mean embedding of all chains
  <complex>|<mutation>    same, with the mutated chain(s) re-embedded
  <complex>|nodes         per-residue features for interface residues (--nodes)

    python -m src.data.embed --records data/processed/records.parquet \
        --pdb-dir data/raw/pdbs --out data/processed/esm_embeddings.pt --nodes
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from .structure import (
    choose_numbering,
    extract_interface,
    mutate_sequence,
    parse_mutations_best,
)


@torch.no_grad()
def embed_chain(model, alphabet, seq: str, layer: int, device: str, max_len: int):
    """Embed one chain. Returns (pooled (D,), per_residue (L, D), kept_length).

    per_residue is aligned to seq[:max_len] with BOS/EOS stripped, so
    per_residue[i] is the representation of seq[i].
    """
    bc = alphabet.get_batch_converter()
    kept = min(len(seq), max_len)
    _, _, toks = bc([("s", seq[:kept])])
    toks = toks.to(device)
    reps = model(toks, repr_layers=[layer], return_contacts=False)["representations"][layer]
    per_res = reps[0, 1 : 1 + kept]
    return per_res.mean(dim=0).float().cpu(), per_res.float().cpu(), kept


def weighted_pool(chain_pooled: dict[str, torch.Tensor],
                  chain_len: dict[str, int]) -> torch.Tensor:
    """Length-weighted mean over chains == mean over all residues of the complex."""
    total = sum(chain_len.values())
    acc = None
    for c, vec in chain_pooled.items():
        w = chain_len[c] / total
        acc = vec * w if acc is None else acc + vec * w
    return acc


def classify_failure(err: str) -> str:
    if "matches no numbering" in err:
        return "wild-type matches neither numbering"
    if "not found in chain" in err:
        return "position absent from chain"
    if "not in structure" in err:
        return "chain absent from structure"
    if "past the" in err:
        return "past length cap"
    if err.startswith("interface:"):
        return "interface extraction"
    if "unparseable" in err:
        return "unparseable token"
    return "other"


def main() -> None:
    import esm

    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, default=Path("data/processed/records.parquet"))
    ap.add_argument("--pdb-dir", type=Path, default=Path("data/raw/pdbs"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/esm_embeddings.pt"))
    ap.add_argument("--checkpoint", default="esm2_t33_650M_UR50D")
    ap.add_argument("--layer", type=int, default=33)
    ap.add_argument("--max-len", type=int, default=2560,
                    help="Per-chain residue cap. ESM-2 uses rotary embeddings so it "
                         "accepts sequences past its 1024 training crop; this only "
                         "bounds memory.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--nodes", action="store_true", help="Also cache per-residue features.")
    args = ap.parse_args()

    model, alphabet = getattr(esm.pretrained, args.checkpoint)()
    model = model.eval().to(args.device)

    df = pd.read_parquet(args.records)
    embeddings: dict[str, torch.Tensor] = {}
    failures: list[tuple[str, str]] = []
    truncations: list[tuple[str, str, int, int]] = []
    numbering_used: Counter[str] = Counter()
    numbering_chosen: Counter[str] = Counter()
    column_used: Counter[str] = Counter()
    ambiguous_complexes: list[tuple[str, dict]] = []
    benign_ties = 0
    fallback_numbering = 0
    off_interface = 0
    embed_dim: int | None = None

    for complex_key, grp in tqdm(df.groupby("complex_key"), desc="complexes"):
        r0 = grp.iloc[0]
        try:
            iface = extract_interface(args.pdb_dir / f"{r0.pdb_id}.pdb",
                                      r0.chains_a, r0.chains_b)
        except Exception as exc:  # noqa: BLE001
            failures.append((complex_key, f"interface: {exc}"))
            continue

        # --- wild type: embed every chain once, reuse for all mutations ---
        wt_pooled: dict[str, torch.Tensor] = {}
        wt_per_res: dict[str, torch.Tensor] = {}
        chain_len: dict[str, int] = {}
        for c, seq in iface.seqs.items():
            if len(seq) > args.max_len:
                truncations.append((complex_key, c, len(seq), args.max_len))
            pooled, per_res, kept = embed_chain(
                model, alphabet, seq, args.layer, args.device, args.max_len
            )
            wt_pooled[c], wt_per_res[c], chain_len[c] = pooled, per_res, kept

        if not chain_len:
            failures.append((complex_key, "no chains"))
            continue

        embeddings[f"{complex_key}|wt"] = weighted_pool(wt_pooled, chain_len)
        if embed_dim is None:
            embed_dim = int(embeddings[f"{complex_key}|wt"].shape[-1])

        # --- per-residue features for the interface graph ---
        if args.nodes:
            try:
                rows = []
                for (c, _p), si in zip(iface.res_ids, iface.seq_index):
                    if si >= wt_per_res[c].shape[0]:
                        raise IndexError(
                            f"interface residue chain {c} index {si} is past the "
                            f"{args.max_len}-residue cap"
                        )
                    rows.append(wt_per_res[c][si])
                embeddings[f"{complex_key}|nodes"] = torch.stack(rows)
            except (IndexError, KeyError) as exc:
                failures.append((f"{complex_key}|nodes", str(exc)))

        node_of = iface.node_of()

        # One numbering for the whole complex, decided by majority vote over its
        # records. Per-token choice let two tokens of one record collide on the
        # same index, and could silently pick the wrong residue whenever both
        # schemes happened to land on the same wild-type letter.
        candidates_all = [str(v or "") for v in grp["mutation_str"]]
        if "mutation_pdb" in grp.columns:
            candidates_all += [str(v or "") for v in grp["mutation_pdb"]]
        numbering, vote = choose_numbering(iface, [c for c in candidates_all if c])
        numbering_chosen[numbering] += 1
        if vote["pdb"] == vote["cleaned"]:
            # A tie only matters if the schemes disagree on which residue they
            # mean. Where every record resolves to identical indices under both,
            # the choice is a formality.
            if vote["both_diff"] > 0:
                ambiguous_complexes.append((complex_key, vote))
            else:
                benign_ties += 1

        # --- mutants: re-embed only the chains the mutation touches ---
        for _, r in grp.iterrows():
            try:
                targets, used, used_nb = parse_mutations_best(
                    iface,
                    [r.mutation_str, str(getattr(r, "mutation_pdb", "") or "")],
                    numbering,
                )
                column_used["cleaned" if used == r.mutation_str else "pdb_column"] += 1
                numbering_used[used_nb] += 1
                if used_nb != numbering:
                    fallback_numbering += 1
            except ValueError as exc:
                failures.append((f"{complex_key}|{r.mutation_str}", str(exc)))
                continue

            try:
                mutated_seqs: dict[str, str] = {}
                for chain, idx, wt, mut, numbering in targets:
                    if idx >= chain_len[chain]:
                        raise IndexError(
                            f"mutation chain {chain} index {idx} is past the "
                            f"{args.max_len}-residue cap"
                        )
                    base = mutated_seqs.get(chain, iface.seqs[chain])
                    mutated_seqs[chain] = mutate_sequence(base, idx, wt, mut)
                    if (chain, idx) not in node_of:
                        off_interface += 1

                mut_pooled = dict(wt_pooled)
                for chain, seq in mutated_seqs.items():
                    pooled, _, _ = embed_chain(
                        model, alphabet, seq, args.layer, args.device, args.max_len
                    )
                    mut_pooled[chain] = pooled

                embeddings[f"{complex_key}|{r.mutation_str}"] = weighted_pool(
                    mut_pooled, chain_len
                )
            except (IndexError, ValueError) as exc:
                failures.append((f"{complex_key}|{r.mutation_str}", str(exc)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "embeddings": embeddings,
            "dim": embed_dim,
            "checkpoint": args.checkpoint,
            "layer": args.layer,
            "max_len": args.max_len,
            "per_chain": True,
        },
        args.out,
    )

    n_wt = sum(1 for k in embeddings if k.endswith("|wt"))
    n_nodes = sum(1 for k in embeddings if k.endswith("|nodes"))
    n_mut = len(embeddings) - n_wt - n_nodes
    print("\n--- embed summary ---")
    print(f"complexes (wt)      : {n_wt}")
    print(f"mutant embeddings   : {n_mut} / {len(df)} records "
          f"({100.0 * n_mut / max(1, len(df)):.1f}%)")
    print(f"node feature sets   : {n_nodes}")
    print(f"embedding dim       : {embed_dim}")
    if numbering_chosen:
        tot = sum(numbering_chosen.values())
        print("numbering per complex: " + ", ".join(
            f"{k}={v} ({100.0 * v / tot:.1f}%)" for k, v in numbering_chosen.most_common()
        ))
        print(f"  tied, both schemes identical  : {benign_ties} (choice cannot matter)")
        print(f"  tied, schemes DISAGREE         : {len(ambiguous_complexes)} "
              f"(same wild-type letter, different residue)")
        print(f"  records needing the other one : {fallback_numbering}")
    if column_used:
        tot = sum(column_used.values())
        print("mutation column     : " + ", ".join(
            f"{k}={v} ({100.0 * v / tot:.1f}%)" for k, v in column_used.most_common()
        ))
    if numbering_used:
        total = sum(numbering_used.values())
        print("numbering resolved  : " + ", ".join(
            f"{k}={v} ({100.0 * v / total:.1f}%)" for k, v in numbering_used.most_common()
        ))
    print(f"mutations off-interface: {off_interface} "
          f"(fine for sequence models; unmarked in the graph)")
    print(f"wrote               : {args.out}")

    if truncations:
        print(f"\n[warn] {len(truncations)} chains truncated to {args.max_len}:")
        for key, c, n, cap in truncations[:5]:
            print(f"       {key} chain {c}: {n} -> {cap}")

    if failures:
        kinds: Counter[str] = Counter(classify_failure(e) for _, e in failures)
        print(f"\n[warn] {len(failures)} failures:")
        for kind, n in kinds.most_common():
            print(f"       {kind:<34}: {n}")
        print("       first 5:")
        for key, err in failures[:5]:
            print(f"       {key}: {err}")
        Path(args.out).with_suffix(".failures.txt").write_text(
            "\n".join(f"{k}\t{e}" for k, e in failures), encoding="utf-8"
        )
        print(f"       full list -> {Path(args.out).with_suffix('.failures.txt')}")

    if ambiguous_complexes:
        print(f"\n[warn] {len(ambiguous_complexes)} complexes are genuinely "
              f"ambiguous; defaulted to pdb numbering:")
        for key, vote in ambiguous_complexes[:10]:
            print(f"       {key}: {vote['both_diff']} record(s) differ between schemes")


if __name__ == "__main__":
    main()
