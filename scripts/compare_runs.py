"""Paired comparison of two runs on the records they share.

    python -m scripts.compare_runs --a runs/gnn --b runs/baseline

Comparing two models by asking whether their marginal confidence intervals
overlap is a conservative and underpowered test: both are evaluated on the SAME
complexes, so the comparison is paired. A model that is better on nearly every
complex by a small margin will show heavily overlapping marginal intervals and
a paired difference that excludes zero.

Resampling is at the COMPLEX level for both statistics, because mutations
within one interface are not independent observations.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def load(run: Path) -> pd.DataFrame:
    d = np.load(run / "oof.npz", allow_pickle=True)
    preds = d["predictions"]
    covered = (d["covered"].astype(bool) if "covered" in d.files
               else ~np.all(np.isnan(preds), axis=0))
    if "log_vars" in d.files:
        var = np.exp(d["log_vars"][:, covered]).mean(axis=0)
        mu = preds[:, covered].mean(axis=0)
        sigma = np.sqrt(var + preds[:, covered].var(axis=0, ddof=1))
    else:
        mu = np.nanmean(preds[:, covered], axis=0)
        sigma = np.nanstd(preds[:, covered], axis=0, ddof=1)
    return pd.DataFrame({
        "key": d["complex_key"][covered],
        "mut": d["mutation_str"][covered],
        "y": d["y"].astype(float)[covered],
        "mu": mu,
        "sigma": sigma,
    })


def per_complex_rhos(df: pd.DataFrame, col: str, min_n: int) -> dict[str, float]:
    out = {}
    for key, g in df.groupby("key"):
        if len(g) >= min_n and g["y"].nunique() > 1:
            r = stats.spearmanr(g["y"], g[col]).statistic
            if np.isfinite(r):
                out[key] = float(r)
    return out


def paired_bootstrap(keys, stat_fn, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    keys = np.asarray(keys, dtype=object)
    vals = []
    for _ in range(n_boot):
        sampled = keys[rng.integers(0, len(keys), len(keys))]
        v = stat_fn(sampled)
        if v is not None and np.isfinite(v):
            vals.append(v)
    vals = np.asarray(vals, float)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)),
            float((vals <= 0).mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True, help="run expected to be better")
    ap.add_argument("--b", type=Path, required=True, help="reference run")
    ap.add_argument("--min-n", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    a, b = load(args.a), load(args.b)
    merged = a.merge(b, on=["key", "mut"], suffixes=("_a", "_b"))
    if len(merged) == 0:
        raise SystemExit("no shared records between the two runs")
    if not np.allclose(merged["y_a"], merged["y_b"]):
        raise SystemExit("targets disagree between runs; are these the same split?")
    merged = merged.rename(columns={"y_a": "y"})

    print(f"A = {args.a.name}   B = {args.b.name}")
    print(f"shared records: {len(merged)}  complexes: {merged['key'].nunique()}\n")

    # --- global Spearman, complex-level bootstrap ---
    by_key = {k: g for k, g in merged.groupby("key")}
    keys = list(by_key)

    def global_diff(sampled):
        g = pd.concat([by_key[k] for k in sampled])
        if g["y"].nunique() < 2:
            return None
        return (stats.spearmanr(g["y"], g["mu_a"]).statistic
                - stats.spearmanr(g["y"], g["mu_b"]).statistic)

    rho_a = stats.spearmanr(merged["y"], merged["mu_a"]).statistic
    rho_b = stats.spearmanr(merged["y"], merged["mu_b"]).statistic
    lo, hi, p_le0 = paired_bootstrap(keys, global_diff, args.n_boot, args.seed)
    print("global Spearman")
    print(f"  A {rho_a:.3f}   B {rho_b:.3f}   difference {rho_a - rho_b:+.3f}")
    print(f"  paired 95% CI on the difference: ({lo:+.3f}, {hi:+.3f})")
    print(f"  bootstrap P(difference <= 0) = {p_le0:.3f}"
          f"{'   <- excludes zero' if lo > 0 else ''}\n")

    # --- per-complex Spearman, paired on the same complexes ---
    ra = per_complex_rhos(merged.rename(columns={"mu_a": "m"}), "m", args.min_n)
    rb = per_complex_rhos(merged.rename(columns={"mu_b": "m"}), "m", args.min_n)
    shared = sorted(set(ra) & set(rb))
    diffs = {k: ra[k] - rb[k] for k in shared}

    def pc_diff(sampled):
        return float(np.mean([diffs[k] for k in sampled]))

    lo, hi, p_le0 = paired_bootstrap(shared, pc_diff, args.n_boot, args.seed)
    mean_a = float(np.mean([ra[k] for k in shared]))
    mean_b = float(np.mean([rb[k] for k in shared]))
    wins = sum(1 for k in shared if diffs[k] > 0)
    print(f"per-complex Spearman  ({len(shared)} complexes with >= {args.min_n} mutations)")
    print(f"  A {mean_a:.3f}   B {mean_b:.3f}   difference {mean_a - mean_b:+.3f}")
    print(f"  paired 95% CI on the difference: ({lo:+.3f}, {hi:+.3f})")
    print(f"  bootstrap P(difference <= 0) = {p_le0:.3f}"
          f"{'   <- excludes zero' if lo > 0 else ''}")
    print(f"  A better on {wins}/{len(shared)} complexes "
          f"({100.0 * wins / len(shared):.0f}%)")

    # Sign test: ignores effect size, so it is not swayed by a few big wins.
    res = stats.binomtest(wins, len(shared), 0.5)
    print(f"  sign test p = {res.pvalue:.2e}")


if __name__ == "__main__":
    main()
