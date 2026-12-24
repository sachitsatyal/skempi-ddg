"""Collect every run's report.json into one comparison table.

    python -m scripts.summarise_runs            # all runs
    python -m scripts.summarise_runs --runs baseline gnn gnn_structonly

Prints a markdown table ready to paste into RESULTS.md, so the numbers there
are copied from the reports rather than retyped by hand.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def fmt(value, lo_hi=None, places: int = 3) -> str:
    if value is None:
        return "—"
    s = f"{value:.{places}f}"
    if lo_hi:
        s += f" ({lo_hi[0]:.{places}f}–{lo_hi[1]:.{places}f})"
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--runs", nargs="*", default=None)
    args = ap.parse_args()

    names = args.runs or sorted(
        d.name for d in args.runs_dir.iterdir()
        if (d / "report.json").exists()
    )

    rows = []
    for name in names:
        path = args.runs_dir / name / "report.json"
        if not path.exists():
            print(f"[skip] {name}: no report.json (run src.evaluate)")
            continue
        r = json.loads(path.read_text())
        oof, pc = r.get("oof", {}), r.get("oof_per_complex", {})
        unc = r.get("oof_uncertainty", {})
        rows.append({
            "run": name,
            "spearman": fmt(oof.get("spearman"), oof.get("spearman_ci95")),
            "per_complex": fmt(pc.get("mean_spearman"), pc.get("mean_spearman_ci95")),
            "rmse": fmt(oof.get("rmse")),
            "r2": fmt(oof.get("r2")),
            "single": fmt((r.get("oof_single_point") or {}).get("spearman")),
            "partial_rho": fmt(unc.get("partial_rho"), unc.get("partial_rho_ci95")),
        })

    headers = ["run", "spearman", "per_complex", "rmse", "r2", "single", "partial_rho"]
    titles = ["Run", "Spearman (95% CI)", "Per-complex ρ (95% CI)", "RMSE", "R²",
              "Single-pt ρ", "Partial ρ (σ vs err)"]
    print("| " + " | ".join(titles) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        print("| " + " | ".join(str(row[h]) for h in headers) + " |")


if __name__ == "__main__":
    main()
