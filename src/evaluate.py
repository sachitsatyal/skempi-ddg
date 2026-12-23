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
    uncertainty_report,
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
    ax.set_title(
        f"Reliability, raw ensemble $\\sigma$ (ECE = "
        f"{expected_calibration_error(y, mu, sigma):.3f})\nbefore conformal rescaling"
    )
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def figure_error_by_uncertainty(y, mu, sigma, out: Path) -> None:
    """Three panels, because the obvious one panel is misleading on its own.

    Left:   raw RMSE per sigma quintile, with the target spread overlaid. The
            bars rising is NOT evidence of error-awareness if std(y) rises too.
    Middle: RMSE normalised by each bin's own spread. This is the honest view.
    Right:  raw vs partial Spearman(sigma, |error|), the latter controlling for
            predicted magnitude.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rep = uncertainty_report(y, mu, sigma, n_bins=5, n_boot=400)
    bins = rep["bins"]
    x = np.arange(len(bins))
    labels = [f"Q{b['bin'] + 1}" for b in bins]

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(11.5, 3.6))

    a1.bar(x - 0.2, [b["rmse"] for b in bins], width=0.4,
           color="#4C72B0", label="RMSE")
    a1.bar(x + 0.2, [b["std_y"] for b in bins], width=0.4,
           color="#BBBBBB", label="std(y) in bin")
    a1.set_xticks(x, labels)
    a1.set_ylabel("kcal/mol")
    a1.set_title("Raw error vs target spread")
    a1.legend(frameon=False, fontsize=8)

    ratios = [b["rmse_over_std"] for b in bins]
    a2.plot(x, ratios, "o-", color="#55A868", lw=1.8)
    a2.axhline(ratios[0], ls="--", lw=1, color="0.6")
    a2.set_xticks(x, labels)
    a2.set_ylabel("RMSE / std(y)")
    a2.set_title("Normalised error\n(flat = no real degradation)")

    a3.bar([0, 1], [rep["raw_rho"], rep["partial_rho"]],
           color=["#BBBBBB", "#C44E52"])
    a3.set_xticks([0, 1], ["raw", "partial\n(ctrl |pred|)"])
    a3.set_ylabel(r"Spearman($\sigma$, |error|)")
    a3.set_title("Error-awareness")
    for i, v in enumerate([rep["raw_rho"], rep["partial_rho"]]):
        a3.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)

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
    preds = oof["predictions"]                       # (n_members, n_records)
    if "covered" in oof.files:
        covered = oof["covered"].astype(bool)
    else:
        # Runs predating the coverage mask: a record is covered if any member
        # produced a prediction for it.
        covered = ~np.all(np.isnan(preds), axis=0)
    if not covered.all():
        print(f"[warn] evaluating the {covered.sum()}/{len(covered)} records with "
              f"out-of-fold predictions")

    y_oof = oof["y"].astype(float)[covered]
    log_vars = oof["log_vars"][:, covered] if "log_vars" in oof.files else None
    mu_oof, sigma_oof = ensemble_statistics(preds[:, covered], log_vars)

    report: dict = {
        "heteroscedastic": log_vars is not None,
        "oof": point_metrics(y_oof, mu_oof).as_dict(),
        "oof_per_complex": per_complex_spearman(y_oof, mu_oof,
                                                oof["complex_key"][covered]),
        "oof_uncertainty": uncertainty_report(y_oof, mu_oof, sigma_oof),
    }
    if "n_mutations" in oof.files:
        nm = oof["n_mutations"].astype(int)[covered]
        for label, mask in (("single_point", nm == 1), ("multi_point", nm > 1)):
            if mask.sum() > 20:
                report[f"oof_{label}"] = point_metrics(y_oof[mask], mu_oof[mask]).as_dict()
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
        test_lv = test["log_vars"] if "log_vars" in test.files else None
        mu_t, sigma_t = ensemble_statistics(test["predictions"], test_lv)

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
        report["test"]["uncertainty"] = uncertainty_report(y_t, mu_t, sigma_t)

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
