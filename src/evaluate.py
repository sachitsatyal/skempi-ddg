"""Evaluate a finished run: point metrics, calibration, and the three figures.

    python -m src.evaluate --run runs/gnn --config config/base.yaml

Conformal quantiles are fitted on the out-of-fold predictions, never on test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from .calibration.conformal import (
    NormalizedConformal,
    SplitConformal,
    ensemble_statistics,
)
from .calibration.metrics import (
    bootstrap_ci,
    empirical_coverage,
    error_by_uncertainty,
    expected_calibration_error,
    gaussian_calibration_curve,
    interval_width,
    per_complex_spearman,
    point_metrics,
)


def figure_reliability(y, mu, sigma, out: Path, n_bins: int = 10) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    exp, obs = gaussian_calibration_curve(y, mu, sigma, n_bins)
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.plot([0, 1], [0, 1], "--", color="0.6", lw=1, label="perfect")
    ax.plot(exp, obs, "o-", lw=1.8, label="model")
    ax.set_xlabel("expected coverage")
    ax.set_ylabel("observed coverage")
    ax.set_title(f"Reliability (ECE = {expected_calibration_error(y, mu, sigma):.3f})")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def figure_error_by_uncertainty(y, mu, sigma, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bins = error_by_uncertainty(y, mu, sigma, n_bins=5)
    x = np.arange(len(bins))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.0, 3.6))
    a1.bar(x, [b["rmse"] for b in bins], color="#4C72B0")
    a1.set_xticks(x, [f"Q{b['bin'] + 1}" for b in bins])
    a1.set_ylabel("RMSE (kcal/mol)")
    a1.set_title("Error by uncertainty quintile")
    rho = [b["spearman"] for b in bins]
    a2.plot(x, rho, "o-", color="#C44E52")
    a2.set_xticks(x, [f"Q{b['bin'] + 1}" for b in bins])
    a2.set_ylabel("Spearman")
    a2.set_title("Ranking quality by uncertainty")
    for ax in (a1, a2):
        ax.set_xlabel("confident  ->  uncertain")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def figure_scatter(y, mu, lower, upper, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    err = np.stack([mu - lower, upper - mu])
    ax.errorbar(y, mu, yerr=err, fmt="o", ms=3, lw=0.6, alpha=0.45, color="#4C72B0")
    lim = [min(y.min(), mu.min()) - 0.5, max(y.max(), mu.max()) + 0.5]
    ax.plot(lim, lim, "--", color="0.5", lw=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("experimental ddG (kcal/mol)")
    ax.set_ylabel("predicted ddG (kcal/mol)")
    ax.set_title("Predictions with 90% conformal intervals")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("config/base.yaml"))
    ap.add_argument("--test-predictions", type=Path, default=None,
                    help="npz with 'predictions' (n_models, n_test) and 'y'. "
                         "Omit to report out-of-fold only.")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    alpha = cfg["calibration"]["alpha"]
    fig_dir = args.run / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    oof = np.load(args.run / "oof.npz", allow_pickle=True)
    y_oof = oof["y"].astype(float)
    mu_oof, sigma_oof = ensemble_statistics(oof["predictions"])

    report: dict = {
        "oof": point_metrics(y_oof, mu_oof).as_dict(),
        "oof_per_complex": per_complex_spearman(y_oof, mu_oof, oof["complex_key"]),
    }
    lo_ci, hi_ci = bootstrap_ci(y_oof, mu_oof, "spearman")
    report["oof"]["spearman_ci95"] = [lo_ci, hi_ci]

    # Fit conformal on out-of-fold residuals.
    split_cp = SplitConformal(alpha).calibrate(y_oof, mu_oof)
    norm_cp = NormalizedConformal(alpha).calibrate(y_oof, mu_oof, sigma_oof)
    report["conformal"] = {
        "alpha": alpha,
        "split_q": split_cp.q_,
        "normalized_q": norm_cp.q_,
    }

    if args.test_predictions is not None:
        test = np.load(args.test_predictions, allow_pickle=True)
        y_t = test["y"].astype(float)
        mu_t, sigma_t = ensemble_statistics(test["predictions"])

        lo_s, hi_s = split_cp.predict(mu_t)
        lo_n, hi_n = norm_cp.predict(mu_t, sigma_t)

        report["test"] = point_metrics(y_t, mu_t).as_dict()
        report["test"]["spearman_ci95"] = list(bootstrap_ci(y_t, mu_t, "spearman"))
        report["test"]["ece"] = expected_calibration_error(
            y_t, mu_t, sigma_t, cfg["calibration"]["n_bins"]
        )
        report["test"]["coverage_split"] = empirical_coverage(y_t, lo_s, hi_s)
        report["test"]["coverage_normalized"] = empirical_coverage(y_t, lo_n, hi_n)
        report["test"]["width_split"] = interval_width(lo_s, hi_s)
        report["test"]["width_normalized"] = interval_width(lo_n, hi_n)
        report["test"]["error_by_uncertainty"] = error_by_uncertainty(y_t, mu_t, sigma_t)

        figure_reliability(y_t, mu_t, sigma_t, fig_dir / "reliability.png")
        figure_error_by_uncertainty(y_t, mu_t, sigma_t, fig_dir / "error_by_uncertainty.png")
        figure_scatter(y_t, mu_t, lo_n, hi_n, fig_dir / "scatter_intervals.png")
    else:
        figure_reliability(y_oof, mu_oof, sigma_oof, fig_dir / "reliability_oof.png")
        figure_error_by_uncertainty(y_oof, mu_oof, sigma_oof,
                                    fig_dir / "error_by_uncertainty_oof.png")

    (args.run / "report.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=float))
    print(f"\n[ok] figures in {fig_dir}")


if __name__ == "__main__":
    main()
