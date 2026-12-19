"""Fetch SKEMPI v2 and the PDB structures it references.

SKEMPI v2 is distributed as a single semicolon-delimited CSV. We do not
vendor it: it has its own licence terms, and the download is small.

    python -m src.data.download --out data/raw
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

SKEMPI_CSV_URL = "https://life.bsc.es/pid/skempi2/database/download/skempi_v2.csv"
RCSB_PDB_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"


def download_csv(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / "skempi_v2.csv"
    if dest.exists():
        print(f"[skip] {dest} exists")
        return dest
    print(f"[get ] {SKEMPI_CSV_URL}")
    urllib.request.urlretrieve(SKEMPI_CSV_URL, dest)
    print(f"[ok  ] {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def download_pdbs(pdb_ids: list[str], out_dir: Path) -> None:
    """Fetch each PDB once. SKEMPI references ~350 structures, so this is small."""
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = []
    for i, pdb_id in enumerate(sorted(set(pdb_ids)), 1):
        dest = out_dir / f"{pdb_id.upper()}.pdb"
        if dest.exists():
            continue
        url = RCSB_PDB_URL.format(pdb_id=pdb_id.upper())
        try:
            urllib.request.urlretrieve(url, dest)
            print(f"[{i:4d}] {pdb_id}")
        except Exception as exc:  # noqa: BLE001 - want the id, not a traceback
            missing.append((pdb_id, str(exc)))
            if dest.exists():
                dest.unlink()
    if missing:
        print(f"\n[warn] {len(missing)} structures failed:", file=sys.stderr)
        for pdb_id, err in missing:
            print(f"       {pdb_id}: {err}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    ap.add_argument("--structures", action="store_true",
                    help="Also download the referenced PDB files (~350 files, ~500MB).")
    args = ap.parse_args()

    csv_path = download_csv(args.out)

    if args.structures:
        import pandas as pd
        df = pd.read_csv(csv_path, sep=";", low_memory=False)
        pdb_ids = [str(v).split("_")[0] for v in df["#Pdb"].dropna()]
        download_pdbs(pdb_ids, args.out / "pdbs")


if __name__ == "__main__":
    main()
