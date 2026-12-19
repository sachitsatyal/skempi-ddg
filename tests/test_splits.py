"""The tests that matter: splits must not leak, and ddG must have the right sign."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.parse_skempi import compute_ddg, parse_mutations, parse_temperature
from src.data.splits import assert_no_leakage, cv_folds, holdout_split


def toy_records(n_pdb: int = 20, per_pdb: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for p in range(n_pdb):
        pdb = f"{p:04d}"
        for m in range(per_pdb):
            rows.append(dict(
                pdb_id=pdb,
                complex_key=f"{pdb}_A_B",
                mutation_str=f"AA{m}G",
                ddg=float(rng.normal(1.0, 1.5)),
                n_mutations=1,
            ))
    return pd.DataFrame(rows)


def test_holdout_has_no_shared_pdb():
    df = toy_records()
    dev, test = holdout_split(df, strategy="group_pdb", test_fraction=0.2, seed=0)
    assert set(dev.pdb_id).isdisjoint(set(test.pdb_id))
    assert len(dev) + len(test) == len(df)


def test_cv_folds_have_no_shared_pdb():
    df = toy_records().reset_index(drop=True)
    for tr_idx, va_idx in cv_folds(df, strategy="group_pdb", n_folds=5):
        tr, va = df.iloc[tr_idx], df.iloc[va_idx]
        assert set(tr.pdb_id).isdisjoint(set(va.pdb_id))


def test_leakage_guard_fires():
    df = toy_records().reset_index(drop=True)
    # Deliberately overlapping slices: the same PDB lands on both sides.
    train = df[df.pdb_id.isin({"0000", "0001", "0002"})]
    test = df[df.pdb_id.isin({"0002", "0003"})]
    with pytest.raises(AssertionError, match="LEAKAGE"):
        assert_no_leakage(train, test, "group_pdb")


def test_leakage_guard_catches_duplicate_mutations():
    """Even with disjoint PDBs, an identical (complex, mutation) pair must fail."""
    df = toy_records().reset_index(drop=True)
    train = df[df.pdb_id == "0000"]
    test = train.copy()
    test["pdb_id"] = "9999"          # disjoint ids, same mutations
    with pytest.raises(AssertionError, match="identical mutations"):
        assert_no_leakage(train, test, "group_pdb")


def test_random_split_is_detectably_leaky():
    """Documents the thing the README claims: random splits share complexes."""
    df = toy_records().reset_index(drop=True)
    dev, test = holdout_split(df, strategy="random", test_fraction=0.2, seed=0)
    assert set(dev.pdb_id) & set(test.pdb_id)


def test_ddg_sign_convention():
    # Weaker binding = larger Kd = positive ddG.
    assert compute_ddg(kd_wt=1e-9, kd_mut=1e-6, temp_k=298.15) > 0
    assert compute_ddg(kd_wt=1e-6, kd_mut=1e-9, temp_k=298.15) < 0
    # 1000-fold loss at 298K is about 4.1 kcal/mol.
    assert 4.0 < compute_ddg(1e-9, 1e-6, 298.15) < 4.2


def test_mutation_parsing():
    muts = parse_mutations("LI38G,TI17A")
    assert muts is not None and len(muts) == 2
    assert (muts[0].wt, muts[0].chain, muts[0].pos, muts[0].mut) == ("L", "I", "38", "G")
    assert parse_mutations("garbage") is None
    assert parse_mutations("") is None


def test_temperature_parsing():
    assert parse_temperature("298", 298.15) == 298.0
    assert parse_temperature("25", 298.15) == pytest.approx(298.15)  # Celsius
    assert parse_temperature("298 (assumed)", 300.0) == 298.0
    assert parse_temperature(None, 298.15) == 298.15
    assert parse_temperature("9999", 298.15) == 298.15
