---
license: mit
tags:
  - protein
  - protein-protein-interaction
  - binding-affinity
  - uncertainty-quantification
  - conformal-prediction
datasets:
  - skempi-v2
metrics:
  - spearmanr
  - rmse
---

# Calibrated ΔΔG prediction for protein–protein interfaces

## What this is

An ensemble that predicts the change in binding free energy (ΔΔG, kcal/mol)
when interface residues are mutated, with calibrated 90% prediction intervals.

**Sign convention: positive ΔΔG = the mutation weakens binding** (higher Kd).
The opposite convention is also common in this literature; mixing them silently
flips the sign of every correlation.

## Results

<!-- Fill from runs/<name>/report.json. Report group_pdb numbers as headline. -->

| Model | Split | Spearman (95% CI) | RMSE | Per-complex ρ | ECE | 90% coverage |
|---|---|---|---|---|---|---|
| ESM-2 frozen + MLP | group_pdb | — | — | — | — | — |
| ESM-2 + LoRA | group_pdb | — | — | — | — | — |
| Interface GNN | group_pdb | — | — | — | — | — |
| Interface GNN | random (leaky) | — | — | — | — | — |

The random-split row is included deliberately: the gap between it and
`group_pdb` is the size of the leakage effect, and it is the number to be
suspicious of in any ΔΔG paper that does not state its splitting scheme.

## Training data

SKEMPI v2, filtered to records with parsed Kd on both the wild-type and mutant
side. Identical mutations measured in multiple papers were averaged before
splitting, with the between-paper spread retained as `ddg_std` — it is roughly
0.4 kcal/mol, which is the effective noise floor on RMSE.

## Splits

Grouped by PDB ID: no structure appears in both training and test. This still
leaks across homologous complexes with different PDB IDs (1CSE and 1ACB are the
same protease/inhibitor pair), so a sequence-identity clustered split is the
stricter standard; see `src/data/splits.py`.

## Uncertainty

Deep ensemble (5 members × 5 folds) for the mean and spread, then **normalized
split conformal** calibrated on out-of-fold residuals. Raw ensemble σ
underestimates total uncertainty — it captures epistemic spread only and
excludes experimental noise — so it is not reported as a confidence interval on
its own.

Conformal coverage guarantees assume exchangeability, which grouped splits
break. Empirical test coverage is reported above; where it falls below the
nominal 90%, that is a real finding about held-out complexes, not a fixed bug.

## Limitations

- Single-point and small multi-point mutations at **existing** interfaces only.
  This does not do de novo design, does not propose new binders, and has no
  wet-lab validation.
- Mutations falling outside the interface shell are excluded, which biases the
  evaluation toward interface-proximal substitutions.
- SKEMPI is enriched for a handful of well-studied systems (proteases,
  barnase/barstar, antibody–antigen pairs); performance on an unrelated
  interface class is unmeasured.

## Intended use

Ranking candidate interface mutations for experimental follow-up, and as a
worked example of calibrated evaluation in protein ML. Not a substitute for
measurement.
