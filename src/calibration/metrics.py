"""Regression metrics plus the calibration diagnostics that are the point.

Most protein ddG papers report Spearman and stop. The differentiator for this
project is showing that the model's uncertainty ranks its own errors, which
takes: empirical coverage, a reliability curve, and error stratified by
predicted interval width.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy import stats


@dataclass
class PointMetrics:
    n: int
    rmse: float
    mae: float
    pearson: float
    spearman: float
    r2: float

    def as_dict(self) -> dict:
        return asdict(self)


def point_metrics(y: np.ndarray, yhat: np.ndarray) -> PointMetrics:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    resid = yhat - y
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return PointMetrics(
        n=len(y),
        rmse=float(np.sqrt(np.mean(resid ** 2))),
        mae=float(np.mean(np.abs(resid))),
        pearson=float(stats.pearsonr(y, yhat).statistic),
        spearman=float(stats.spearmanr(y, yhat).statistic),
        r2=float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
    )


def per_complex_spearman(y, yhat, complex_keys, *, min_n: int = 10) -> dict:
    """Spearman within each complex, then averaged.

    Report this next to the global number. Global Spearman is partly driven by
    between-complex variation in mean ddG, which a model can get right without
    ranking mutations within any single interface -- the thing an antibody
    engineer actually cares about.
    """
    import pandas as pd
    df = pd.DataFrame({"y": y, "yhat": yhat, "key": complex_keys})
    rhos = []
    for key, g in df.groupby("key"):
        if len(g) >= min_n and g["y"].nunique() > 1:
            rhos.append(stats.spearmanr(g["y"], g["yhat"]).statistic)
    rhos = np.asarray(rhos, float)
    rhos = rhos[np.isfinite(rhos)]
    return {
        "n_complexes": int(len(rhos)),
        "mean_spearman": float(rhos.mean()) if len(rhos) else float("nan"),
        "median_spearman": float(np.median(rhos)) if len(rhos) else float("nan"),
    }


def empirical_coverage(y, lower, upper) -> float:
    y = np.asarray(y, float)
    return float(np.mean((y >= np.asarray(lower)) & (y <= np.asarray(upper))))


def interval_width(lower, upper) -> dict:
    w = np.asarray(upper, float) - np.asarray(lower, float)
    return {"mean_width": float(w.mean()), "median_width": float(np.median(w))}


def gaussian_calibration_curve(y, mu, sigma, n_bins: int = 10):
    """Observed vs expected coverage across nominal levels.

    Returns (expected, observed). A perfectly calibrated model lies on y = x;
    plot both and the diagonal.
    """
    y, mu, sigma = (np.asarray(v, float) for v in (y, mu, sigma))
    sigma = np.clip(sigma, 1e-6, None)
    z = np.abs(y - mu) / sigma
    expected = np.linspace(1.0 / n_bins, 1.0, n_bins)
    observed = np.array([
        float(np.mean(z <= stats.norm.ppf(0.5 + p / 2.0))) for p in expected
    ])
    return expected, observed


def expected_calibration_error(y, mu, sigma, n_bins: int = 10) -> float:
    expected, observed = gaussian_calibration_curve(y, mu, sigma, n_bins)
    return float(np.mean(np.abs(observed - expected)))


def error_by_uncertainty(y, mu, sigma, n_bins: int = 5) -> list[dict]:
    """The headline plot: RMSE and Spearman inside each uncertainty quintile.

    If the model knows when it is wrong, RMSE rises and Spearman falls
    monotonically from the most confident bin to the least.
    """
    y, mu, sigma = (np.asarray(v, float) for v in (y, mu, sigma))
    order = np.argsort(sigma)
    out = []
    for b, idx in enumerate(np.array_split(order, n_bins)):
        if len(idx) < 3:
            continue
        rho = stats.spearmanr(y[idx], mu[idx]).statistic if np.ptp(y[idx]) > 0 else np.nan
        out.append({
            "bin": b,
            "n": int(len(idx)),
            "mean_sigma": float(sigma[idx].mean()),
            "rmse": float(np.sqrt(np.mean((mu[idx] - y[idx]) ** 2))),
            "spearman": float(rho) if np.isfinite(rho) else None,
        })
    return out


def bootstrap_ci(y, yhat, statistic="spearman", n_boot: int = 1000, seed: int = 0):
    """Percentile CI. Always report one: with n~500 test rows, Spearman moves
    by +/-0.05 between seeds and an uncaveated point estimate invites doubt."""
    rng = np.random.default_rng(seed)
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    fn = {"spearman": lambda a, b: stats.spearmanr(a, b).statistic,
          "pearson": lambda a, b: stats.pearsonr(a, b).statistic,
          "rmse": lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))}[statistic]
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if np.ptp(y[i]) == 0:
            continue
        vals.append(fn(y[i], yhat[i]))
    vals = np.asarray(vals, float)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
