"""Leakage-safe splits.

This is the single most important file in the repo. If homologous complexes
appear on both sides of a split, every downstream number is meaningless and
you will see a suspiciously good Spearman (~0.8) that collapses on anything
real.

Three strategies, in increasing strictness:

  random      -- row-level shuffle. LEAKS. Provided only so you can quantify
                 how much it inflates the score, and say so in the README.
  group_pdb   -- group by PDB id. No structure appears in two folds.
  group_cluster -- group by sequence-identity cluster across complexes. The
                 honest one: 1CSE and 1ACB are different PDB ids but the same
                 protease/inhibitor pair, so group_pdb still leaks across them.

Default is group_pdb because it needs no external tool. Run group_cluster
before you publish numbers; it needs mmseqs2 (see cluster_complexes docstring).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit


def _groups(df: pd.DataFrame, strategy: str) -> np.ndarray:
    if strategy == "random":
        return np.arange(len(df))
    if strategy == "group_pdb":
        return df["pdb_id"].to_numpy()
    if strategy == "group_cluster":
        if "cluster_id" not in df.columns:
            raise ValueError(
                "group_cluster needs a 'cluster_id' column. Run "
                "src.data.cluster --records ... first, or fall back to group_pdb."
            )
        return df["cluster_id"].to_numpy()
    raise ValueError(f"unknown split strategy: {strategy!r}")


def holdout_split(
    df: pd.DataFrame,
    *,
    strategy: str = "group_pdb",
    test_fraction: float = 0.15,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carve off a final test set. Call this ONCE, then never look at it again."""
    groups = _groups(df, strategy)
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
    dev_idx, test_idx = next(splitter.split(df, groups=groups))
    dev, test = df.iloc[dev_idx].copy(), df.iloc[test_idx].copy()
    assert_no_leakage(dev, test, strategy)
    return dev, test


def cv_folds(
    df: pd.DataFrame,
    *,
    strategy: str = "group_pdb",
    n_folds: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Grouped K-fold over the dev set. Returns (train_idx, val_idx) positions."""
    groups = _groups(df, strategy)
    if strategy == "random":
        from sklearn.model_selection import KFold
        return list(KFold(n_splits=n_folds, shuffle=True, random_state=0).split(df))
    return list(GroupKFold(n_splits=n_folds).split(df, groups=groups))


def assert_no_leakage(train: pd.DataFrame, test: pd.DataFrame, strategy: str) -> None:
    """Hard guard. Import this in tests and call it after every split you make."""
    if strategy == "random":
        return
    col = {"group_pdb": "pdb_id", "group_cluster": "cluster_id"}[strategy]
    overlap = set(train[col]) & set(test[col])
    if overlap:
        raise AssertionError(
            f"LEAKAGE: {len(overlap)} {col} values in both train and test: "
            f"{sorted(overlap)[:10]}"
        )
    # A second, cheaper check that catches re-parsing bugs: no identical
    # (complex, mutation) pair on both sides.
    tr = set(zip(train["complex_key"], train["mutation_str"]))
    te = set(zip(test["complex_key"], test["mutation_str"]))
    dup = tr & te
    if dup:
        raise AssertionError(f"LEAKAGE: {len(dup)} identical mutations in both splits")


def split_report(train: pd.DataFrame, test: pd.DataFrame) -> str:
    def side(name: str, d: pd.DataFrame) -> str:
        return (
            f"{name:<6} n={len(d):<6} complexes={d['complex_key'].nunique():<4} "
            f"pdbs={d['pdb_id'].nunique():<4} "
            f"ddG mean={d['ddg'].mean():+.2f} std={d['ddg'].std():.2f}"
        )
    return "\n".join([side("train", train), side("test", test)])


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, default=Path("data/processed/records.parquet"))
    ap.add_argument("--strategy", default="group_pdb",
                    choices=["random", "group_pdb", "group_cluster"])
    ap.add_argument("--test-fraction", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    args = ap.parse_args()

    df = pd.read_parquet(args.records)
    dev, test = holdout_split(
        df, strategy=args.strategy, test_fraction=args.test_fraction, seed=args.seed
    )
    print(split_report(dev, test))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev.to_parquet(args.out_dir / f"dev_{args.strategy}.parquet", index=False)
    test.to_parquet(args.out_dir / f"test_{args.strategy}.parquet", index=False)
    print(f"\n[ok] wrote dev/test to {args.out_dir}")


if __name__ == "__main__":
    main()
