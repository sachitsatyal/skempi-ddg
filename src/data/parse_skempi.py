"""Turn the raw SKEMPI v2 CSV into clean ddG records.

ddG convention used throughout this repo:

    dG   = R * T * ln(Kd)
    ddG  = dG_mut - dG_wt = R * T * ln(Kd_mut / Kd_wt)

So ddG > 0 means the mutation WEAKENS binding (higher Kd). This is the
convention in most of the SKEMPI literature; state it in any plot you make,
because the opposite sign convention is also common and silently flips
Spearman.

    python -m src.data.parse_skempi --csv data/raw/skempi_v2.csv \
        --out data/processed/records.parquet
"""
from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

R_KCAL = 1.98720425864083e-3  # kcal / (mol * K)

# e.g. "LI38G" -> wt=L chain=I pos=38 mut=G ; "TI17A" ; "YA82F"
MUT_RE = re.compile(r"^(?P<wt>[A-Z])(?P<chain>[A-Za-z0-9])(?P<pos>-?\d+[A-Za-z]?)(?P<mut>[A-Z])$")


@dataclass(frozen=True)
class Mutation:
    wt: str
    chain: str
    pos: str          # kept as str: SKEMPI has insertion codes like "100A"
    mut: str

    def __str__(self) -> str:
        return f"{self.wt}{self.chain}{self.pos}{self.mut}"


def parse_mutations(field: str) -> list[Mutation] | None:
    """Parse the comma-separated 'Mutation(s)_cleaned' field. None if malformed."""
    if not isinstance(field, str) or not field.strip():
        return None
    out: list[Mutation] = []
    for token in field.split(","):
        m = MUT_RE.match(token.strip())
        if m is None:
            return None
        out.append(Mutation(m["wt"], m["chain"], m["pos"], m["mut"]))
    return out


def parse_temperature(value, default_k: float) -> float:
    """SKEMPI temperatures appear as '298', '298 (assumed)', '25C', or blank."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return default_k
    s = str(value)
    m = re.search(r"(\d+(?:\.\d+)?)", s)
    if m is None:
        return default_k
    t = float(m.group(1))
    if t < 100:          # given in Celsius
        t += 273.15
    if not (250.0 <= t <= 350.0):
        return default_k
    return t


def compute_ddg(kd_wt: float, kd_mut: float, temp_k: float) -> float:
    return R_KCAL * temp_k * np.log(kd_mut / kd_wt)


def build_records(df: pd.DataFrame, *, max_abs_ddg: float, default_temp_k: float) -> pd.DataFrame:
    rows: list[dict] = []
    dropped: dict[str, int] = {}

    def drop(reason: str) -> None:
        dropped[reason] = dropped.get(reason, 0) + 1

    for _, r in df.iterrows():
        pdb_field = str(r["#Pdb"])                      # "1CSE_E_I"
        parts = pdb_field.split("_")
        if len(parts) < 3:
            drop("bad_pdb_field")
            continue
        pdb_id, chains_a, chains_b = parts[0], parts[1], parts[2]

        muts = parse_mutations(r.get("Mutation(s)_cleaned"))
        if muts is None:
            drop("unparseable_mutation")
            continue

        kd_wt = pd.to_numeric(r.get("Affinity_wt_parsed"), errors="coerce")
        kd_mut = pd.to_numeric(r.get("Affinity_mut_parsed"), errors="coerce")
        if not (np.isfinite(kd_wt) and np.isfinite(kd_mut)) or kd_wt <= 0 or kd_mut <= 0:
            drop("missing_affinity")
            continue

        temp_k = parse_temperature(r.get("Temperature"), default_temp_k)
        ddg = compute_ddg(kd_wt, kd_mut, temp_k)
        if not np.isfinite(ddg) or abs(ddg) > max_abs_ddg:
            drop("ddg_out_of_range")
            continue

        rows.append(
            dict(
                pdb_id=pdb_id.upper(),
                chains_a=chains_a,
                chains_b=chains_b,
                complex_key=f"{pdb_id.upper()}_{chains_a}_{chains_b}",
                mutation_str=",".join(str(m) for m in muts),
                # SKEMPI's other numbering. Kept because the two columns
                # disagree and only one matches the deposited RCSB structure;
                # resolve_residue decides per mutation which one fits.
                mutation_pdb=str(r.get("Mutation(s)_PDB") or ""),
                n_mutations=len(muts),
                mut_chains="".join(sorted({m.chain for m in muts})),
                kd_wt=float(kd_wt),
                kd_mut=float(kd_mut),
                temp_k=float(temp_k),
                ddg=float(ddg),
                protein_1=r.get("Protein 1"),
                protein_2=r.get("Protein 2"),
                hold_out_type=r.get("Hold_out_type"),
                reference=r.get("Reference"),
            )
        )

    out = pd.DataFrame(rows)

    # Identical mutation measured in several papers -> average, keep a count.
    # Doing this BEFORE splitting matters: otherwise duplicates of one mutation
    # land on both sides of the split and inflate the score.
    key = ["complex_key", "mutation_str"]
    agg = (
        out.groupby(key, as_index=False)
        .agg(
            ddg=("ddg", "mean"),
            ddg_std=("ddg", "std"),
            n_measurements=("ddg", "size"),
            pdb_id=("pdb_id", "first"),
            chains_a=("chains_a", "first"),
            chains_b=("chains_b", "first"),
            n_mutations=("n_mutations", "first"),
            mut_chains=("mut_chains", "first"),
            mutation_pdb=("mutation_pdb", "first"),
            temp_k=("temp_k", "mean"),
            protein_1=("protein_1", "first"),
            protein_2=("protein_2", "first"),
            hold_out_type=("hold_out_type", "first"),
        )
    )
    agg["ddg_std"] = agg["ddg_std"].fillna(0.0)

    print("--- parse summary ---")
    print(f"raw rows            : {len(df)}")
    for reason, n in sorted(dropped.items(), key=lambda kv: -kv[1]):
        print(f"dropped {reason:<20}: {n}")
    print(f"usable measurements : {len(out)}")
    print(f"unique mutations    : {len(agg)}")
    print(f"unique complexes    : {agg['complex_key'].nunique()}")
    print(f"unique PDB ids      : {agg['pdb_id'].nunique()}")
    print(f"ddG mean/std        : {agg['ddg'].mean():.2f} / {agg['ddg'].std():.2f} kcal/mol")
    print(f"single-point muts   : {(agg['n_mutations'] == 1).sum()}")
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=Path("data/raw/skempi_v2.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/records.parquet"))
    ap.add_argument("--max-abs-ddg", type=float, default=10.0)
    ap.add_argument("--default-temp-k", type=float, default=298.15)
    args = ap.parse_args()

    df = pd.read_csv(args.csv, sep=";", low_memory=False)
    records = build_records(df, max_abs_ddg=args.max_abs_ddg, default_temp_k=args.default_temp_k)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    records.to_parquet(args.out, index=False)
    print(f"\n[ok] wrote {args.out}")


if __name__ == "__main__":
    main()
