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


def per_complex_spearman(y, yhat, complex_keys, *, min_n: int = 10,
                         n_boot: int = 1000, seed: int = 0) -> dict:
    """Spearman within each complex, then averaged, with a bootstrap CI.

    Report this next to the global number. Global Spearman is partly driven by
    between-complex variation in mean ddG, which a model can get right without
    ranking mutations within any single interface -- the thing an antibody
    engineer actually cares about.

    The CI resamples COMPLEXES, not records: the quantity is a mean over
    complexes, so the complex is the unit of variation. Resampling records
    would understate the interval badly, since records within one interface are
    far from independent.
    """
    import pandas as pd

    df = pd.DataFrame({"y": y, "yhat": yhat, "key": complex_keys})
    rhos = []
    for _key, g in df.groupby("key"):
        if len(g) >= min_n and g["y"].nunique() > 1:
            rhos.append(stats.spearmanr(g["y"], g["yhat"]).statistic)
    rhos = np.asarray(rhos, float)
    rhos = rhos[np.isfinite(rhos)]

    out = {
        "n_complexes": int(len(rhos)),
        "mean_spearman": float(rhos.mean()) if len(rhos) else float("nan"),
        "median_spearman": float(np.median(rhos)) if len(rhos) else float("nan"),
        "mean_spearman_ci95": None,
    }
    if len(rhos) >= 5:
        rng = np.random.default_rng(seed)
        boots = np.array([
            rhos[rng.integers(0, len(rhos), len(rhos))].mean() for _ in range(n_boot)
        ])
        out["mean_spearman_ci95"] = [float(np.percentile(boots, 2.5)),
                                     float(np.percentile(boots, 97.5))]
    return out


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
    """RMSE inside each uncertainty quantile, WITH the target spread beside it.

    Raw RMSE rising with sigma is not evidence that the model knows when it is
    wrong. High-sigma samples tend to be the large-|ddG| cases, and large
    targets produce large absolute errors whatever the model does. `std_y` and
    `rmse_over_std` expose that confound: only if the normalised ratio rises
    does the model genuinely degrade where it is less certain.
    """
    y, mu, sigma = (np.asarray(v, float) for v in (y, mu, sigma))
    order = np.argsort(sigma)
    out = []
    for b, idx in enumerate(np.array_split(order, n_bins)):
        if len(idx) < 3:
            continue
        rmse = float(np.sqrt(np.mean((mu[idx] - y[idx]) ** 2)))
        std_y = float(y[idx].std())
        rho = stats.spearmanr(y[idx], mu[idx]).statistic if np.ptp(y[idx]) > 0 else np.nan
        out.append({
            "bin": b,
            "n": int(len(idx)),
            "mean_sigma": float(sigma[idx].mean()),
            "rmse": rmse,
            "std_y": std_y,
            "rmse_over_std": float(rmse / std_y) if std_y > 0 else None,
            "spearman": float(rho) if np.isfinite(rho) else None,
        })
    return out


def _rank_residual(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Residual of a after removing the linear effect of b (both already ranks)."""
    design = np.column_stack([np.ones_like(b), b])
    beta, *_ = np.linalg.lstsq(design, a, rcond=None)
    return a - design @ beta


def partial_spearman(x, y, control) -> float:
    """Spearman between x and y with the influence of `control` removed.

    Used for the claim this project rests on: sigma correlating with |error|
    only counts as error-awareness once predicted magnitude is accounted for,
    because sigma also grows with |prediction| for purely mechanical reasons.
    """
    rx, ry, rc = (stats.rankdata(np.asarray(v, float)) for v in (x, y, control))
    return float(stats.spearmanr(_rank_residual(rx, rc), _rank_residual(ry, rc)).statistic)


def uncertainty_report(y, mu, sigma, *, n_bins: int = 5, n_boot: int = 1000,
                       seed: int = 0) -> dict:
    """Everything needed to judge an uncertainty estimate, honestly.

    `partial_rho` is the headline: Spearman(sigma, |error|) controlling for
    |prediction|. `raw_rho` is reported beside it so the gap is visible rather
    than hidden.
    """
    y, mu, sigma = (np.asarray(v, float) for v in (y, mu, sigma))
    err = np.abs(mu - y)
    raw = float(stats.spearmanr(sigma, err).statistic)
    partial = partial_spearman(sigma, err, np.abs(mu))

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if np.ptp(sigma[i]) == 0:
            continue
        boots.append(partial_spearman(sigma[i], err[i], np.abs(mu[i])))
    boots = np.asarray(boots, float)
    boots = boots[np.isfinite(boots)]

    bins = error_by_uncertainty(y, mu, sigma, n_bins)
    ratios = [b["rmse_over_std"] for b in bins if b["rmse_over_std"] is not None]

    return {
        "raw_rho": raw,
        "partial_rho": partial,
        "partial_rho_ci95": [float(np.percentile(boots, 2.5)),
                             float(np.percentile(boots, 97.5))] if len(boots) else None,
        # Undefined when there is no raw association to decompose: dividing by
        # a near-zero raw rho yields a meaningless (often >1) "share".
        "confound_share": float(1.0 - partial / raw) if abs(raw) > 0.05 else None,
        "mean_sigma": float(sigma.mean()),
        "rmse": float(np.sqrt(np.mean((mu - y) ** 2))),
        "sigma_scale_ratio": float(np.sqrt(np.mean((mu - y) ** 2)) / sigma.mean())
        if sigma.mean() > 0 else None,
        "bins": bins,
        "normalised_trend": (
            float(ratios[-1] - ratios[0]) if len(ratios) >= 2 else None
        ),
    }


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
