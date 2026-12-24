"""Metrics for judging an uncertainty estimate.

These exist because the first version of this repo's uncertainty figure showed
RMSE rising with sigma and that was read as error-awareness. It was not: sigma
also tracked |ddG|, and large targets produce large absolute errors whatever
the model does. Every metric here is built to separate those two things.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.calibration.conformal import ensemble_statistics
from src.calibration.metrics import (
    error_by_uncertainty,
    partial_spearman,
    uncertainty_report,
)


# --- partial correlation ---------------------------------------------------

def test_partial_spearman_removes_a_pure_confound():
    """sigma and |error| share a driver and have no link of their own:
    the partial correlation must collapse while the raw one stays high."""
    rng = np.random.default_rng(0)
    magnitude = rng.uniform(0, 10, 4000)
    sigma = magnitude + rng.normal(0, 0.3, 4000)
    err = magnitude + rng.normal(0, 0.3, 4000)

    from scipy import stats
    raw = stats.spearmanr(sigma, err).statistic
    partial = partial_spearman(sigma, err, magnitude)
    assert raw > 0.9
    assert abs(partial) < 0.2


def test_partial_spearman_keeps_a_real_association():
    """A link that does not run through the control must survive."""
    rng = np.random.default_rng(1)
    magnitude = rng.uniform(0, 10, 4000)
    shared = rng.normal(0, 1, 4000)
    sigma = magnitude + shared
    err = magnitude + shared
    assert partial_spearman(sigma, err, magnitude) > 0.5


def test_partial_spearman_of_unrelated_variables_is_near_zero():
    rng = np.random.default_rng(2)
    a, b, c = (rng.normal(size=3000) for _ in range(3))
    assert abs(partial_spearman(a, b, c)) < 0.1


# --- binned diagnostics ----------------------------------------------------

def test_error_by_uncertainty_reports_target_spread():
    rng = np.random.default_rng(3)
    y = rng.normal(0, 2, 2000)
    mu = y + rng.normal(0, 1, 2000)
    sigma = np.abs(y) + rng.uniform(0, 0.1, 2000)
    bins = error_by_uncertainty(y, mu, sigma, n_bins=5)

    assert len(bins) == 5
    for b in bins:
        assert "std_y" in b and "rmse_over_std" in b
    # The confound is present by construction: std_y must climb with sigma.
    assert bins[-1]["std_y"] > bins[0]["std_y"]


def test_normalised_ratio_falls_when_noise_is_homoscedastic():
    """Constant-variance error with sigma as a pure magnitude proxy. Absolute
    RMSE is flat across bins while the target spread grows, so the normalised
    ratio must fall -- the model is relatively BETTER where sigma is high."""
    rng = np.random.default_rng(4)
    y = rng.normal(0, 2, 6000)
    mu = y + rng.normal(0, 1.0, 6000)
    sigma = np.abs(y)
    bins = error_by_uncertainty(y, mu, sigma, n_bins=5)
    rmses = [b["rmse"] for b in bins]
    ratios = [b["rmse_over_std"] for b in bins]

    assert max(rmses) - min(rmses) < 0.1           # raw RMSE essentially flat
    assert bins[-1]["std_y"] > 5 * bins[0]["std_y"]
    assert ratios[-1] < 0.5 * ratios[0]            # normalised: no degradation


# --- the summary -----------------------------------------------------------

def test_uncertainty_report_exposes_the_confound_share():
    """sigma is nothing but a magnitude proxy, and error happens to scale with
    magnitude too. Raw rho looks convincing; nearly all of it is the confound."""
    rng = np.random.default_rng(5)
    n = 4000
    magnitude = rng.uniform(0.5, 8.0, n)
    y = magnitude * rng.choice([-1.0, 1.0], n)
    mu = y + rng.normal(0, 0.3 * magnitude)        # error scales with magnitude
    sigma = np.abs(mu) + rng.uniform(0, 0.05, n)   # sigma is just |prediction|

    rep = uncertainty_report(y, mu, sigma, n_boot=100)
    assert rep["raw_rho"] > 0.3                    # looks informative
    assert rep["partial_rho"] < 0.15               # and almost none of it is real
    assert rep["confound_share"] > 0.5
    assert rep["partial_rho_ci95"] is not None
    assert rep["sigma_scale_ratio"] > 0


def test_confound_share_is_none_when_there_is_no_raw_association():
    """Dividing by a near-zero raw rho would produce a nonsense share."""
    rng = np.random.default_rng(8)
    y = rng.normal(0, 2, 2000)
    mu = y + rng.normal(0, 1, 2000)
    sigma = rng.uniform(0.5, 1.5, 2000)            # carries no information
    rep = uncertainty_report(y, mu, sigma, n_boot=50)
    assert abs(rep["raw_rho"]) < 0.1
    assert rep["confound_share"] is None


def test_uncertainty_report_rewards_genuinely_informative_sigma():
    """When sigma really is the noise scale, partial rho should be clearly
    positive -- this is what the NLL head is meant to achieve."""
    rng = np.random.default_rng(6)
    n = 5000
    true_sigma = rng.uniform(0.2, 3.0, n)
    y = rng.normal(0, 2, n)
    mu = y + rng.normal(0, true_sigma)
    rep = uncertainty_report(y, mu, true_sigma, n_boot=100)
    assert rep["partial_rho"] > 0.25


# --- ensembling ------------------------------------------------------------

def test_ensemble_statistics_without_log_vars_is_epistemic_only():
    preds = np.array([[1.0, 2.0], [1.2, 2.4], [0.8, 1.6]])
    mean, sigma = ensemble_statistics(preds)
    assert np.allclose(mean, preds.mean(axis=0))
    assert np.allclose(sigma, preds.std(axis=0, ddof=1))


def test_ensemble_statistics_adds_aleatoric_variance():
    preds = np.array([[1.0, 2.0], [1.0, 2.0]])      # no disagreement at all
    log_vars = np.log(np.array([[4.0, 9.0], [4.0, 9.0]]))
    mean, sigma = ensemble_statistics(preds, log_vars)
    assert np.allclose(mean, [1.0, 2.0])
    # Epistemic is zero, so sigma is purely the learned noise: sqrt(4), sqrt(9).
    assert np.allclose(sigma, [2.0, 3.0])


def test_total_variance_is_aleatoric_plus_epistemic():
    preds = np.array([[1.0], [3.0]])                 # epistemic var = 2.0 (ddof=1)
    log_vars = np.log(np.array([[1.0], [1.0]]))      # aleatoric var = 1.0
    _mean, sigma = ensemble_statistics(preds, log_vars)
    assert np.allclose(sigma, np.sqrt(3.0))


def test_heteroscedastic_sigma_is_larger_than_seed_spread_alone():
    rng = np.random.default_rng(7)
    preds = rng.normal(0, 0.1, (5, 500))
    log_vars = np.full((5, 500), np.log(1.5))
    _m, epistemic_only = ensemble_statistics(preds)
    _m2, total = ensemble_statistics(preds, log_vars)
    assert total.mean() > 5 * epistemic_only.mean()


# --- per-complex Spearman -------------------------------------------------

def test_per_complex_ci_resamples_complexes_not_records():
    """The statistic is a mean over complexes, so the complex is the unit of
    variation. Resampling records would give a spuriously tight interval,
    because mutations within one interface are not independent."""
    from src.calibration.metrics import per_complex_spearman

    rng = np.random.default_rng(0)
    y, yhat, keys = [], [], []
    for c in range(40):                      # 40 complexes x 20 mutations
        base = rng.normal(0, 2, 20)
        noise = rng.normal(0, 1.0, 20)
        y.extend(base)
        yhat.extend(base + noise)
        keys.extend([f"C{c}"] * 20)

    rep = per_complex_spearman(y, yhat, keys, n_boot=300)
    assert rep["n_complexes"] == 40
    lo, hi = rep["mean_spearman_ci95"]
    assert lo < rep["mean_spearman"] < hi
    # 40 complexes is few: the interval should be visibly wide, not hairline.
    assert hi - lo > 0.02


def test_per_complex_ignores_complexes_below_min_n():
    from src.calibration.metrics import per_complex_spearman

    rng = np.random.default_rng(1)
    y, yhat, keys = [], [], []
    for c in range(10):
        n = 20 if c < 6 else 3               # 4 complexes too small to count
        base = rng.normal(0, 2, n)
        y.extend(base)
        yhat.extend(base + rng.normal(0, 1, n))
        keys.extend([f"C{c}"] * n)

    rep = per_complex_spearman(y, yhat, keys, min_n=10, n_boot=100)
    assert rep["n_complexes"] == 6


def test_per_complex_ci_is_none_when_too_few_complexes():
    from src.calibration.metrics import per_complex_spearman

    rng = np.random.default_rng(2)
    y, yhat, keys = [], [], []
    for c in range(3):
        base = rng.normal(0, 2, 20)
        y.extend(base)
        yhat.extend(base + rng.normal(0, 1, 20))
        keys.extend([f"C{c}"] * 20)

    rep = per_complex_spearman(y, yhat, keys, n_boot=100)
    assert rep["n_complexes"] == 3
    assert rep["mean_spearman_ci95"] is None


def test_per_complex_detects_a_better_model():
    from src.calibration.metrics import per_complex_spearman

    rng = np.random.default_rng(3)
    y, good, bad, keys = [], [], [], []
    for c in range(30):
        base = rng.normal(0, 2, 25)
        y.extend(base)
        good.extend(base + rng.normal(0, 0.5, 25))
        bad.extend(base + rng.normal(0, 3.0, 25))
        keys.extend([f"C{c}"] * 25)

    g = per_complex_spearman(y, good, keys, n_boot=300)
    b = per_complex_spearman(y, bad, keys, n_boot=300)
    assert g["mean_spearman"] > b["mean_spearman"]
    assert g["mean_spearman_ci95"][0] > b["mean_spearman_ci95"][1]
