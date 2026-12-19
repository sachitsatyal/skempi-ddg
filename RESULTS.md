# Results log

Every number here was produced by the commands shown, on PDB-grouped splits
unless stated otherwise. Figures referenced live under `runs/<name>/figures/`.

Hardware: RTX 5090 (32GB), torch 2.11.0+cu128, ESM-2 650M (`esm2_t33_650M_UR50D`).

---

## 1. Dataset

```
python -m src.data.parse_skempi --csv data/raw/skempi_v2.csv \
    --out data/processed/records.parquet
```

| | |
|---|---|
| raw SKEMPI v2 rows | 7,085 |
| dropped: missing affinity | 287 |
| dropped: \|ddG\| > 10 kcal/mol | 17 |
| usable measurements | 6,781 |
| **unique mutations** | **5,898** |
| unique complexes | 341 |
| unique PDB IDs | 338 |
| single-point mutations | 4,184 (71%) |
| ddG mean / std | +1.21 / 2.01 kcal/mol |

Positive mean confirms the sign convention empirically: mutations at an
optimised interface weaken binding on average.

Only 4.3% of rows were dropped, and none for unparseable mutations or malformed
PDB fields.

## 2. Splits

```
python -m src.data.splits --records data/processed/records.parquet \
    --strategy group_pdb
```

| | n | complexes | PDB IDs | ddG mean | ddG std |
|---|---|---|---|---|---|
| train | 5,133 | 289 | 287 | +1.21 | 2.05 |
| test | 765 | 52 | 51 | +1.23 | 1.79 |

Means agree to 0.02 kcal/mol, so the holdout is not a biased slice. Test spread
is narrower (1.79 vs 2.05), which mildly attenuates correlation on the test set
for reasons unrelated to model quality.

765 test rows put the bootstrap CI on Spearman at roughly ±0.06, so differences
below about 0.05 between models are not distinguishable.

## 3. Embedding cache

```
python -m src.data.embed --records data/processed/records.parquet \
    --pdb-dir data/raw/pdbs --out data/processed/esm_embeddings.pt --nodes
```

| | |
|---|---|
| mutant embeddings | 5,898 / 5,898 (100.0%) |
| embedding dimension | 1,280 |
| numbering: PDB | 300 complexes (88.0%) |
| numbering: 1-based cleaned | 41 complexes (12.0%) |
| ties where both schemes give identical indices | 260 |
| **ties where schemes genuinely disagree** | **11** |
| records needing the non-chosen numbering | 3 |
| mutations outside the interface shell | 1,755 (29.8%) |

See *Limitations* below for the 11 ambiguous complexes.

## 4. Baseline: frozen ESM-2 + MLP on the pooled delta

```
python -m src.train --config config/base.yaml --model baseline --run-name baseline
python -m src.evaluate --run runs/baseline --config config/base.yaml
```

Out-of-fold, 5 ensemble members x 5 grouped folds, n = 5,133.

| metric | value |
|---|---|
| Spearman | **0.433** (95% CI 0.408 – 0.456) |
| Pearson | 0.526 |
| RMSE | 1.760 kcal/mol |
| MAE | 1.224 |
| R² | 0.260 |

**Per-complex Spearman (n = 105 complexes with >= 10 mutations): mean 0.260,
median 0.285.**

The gap between global 0.433 and within-complex 0.260 says most of the global
correlation comes from the model knowing which interfaces are generally
mutation-sensitive, not from ranking mutations within one interface. The
second number is the harder and more useful one.

Pearson exceeding Spearman indicates the model captures large-effect hotspots
better than it orders the many near-neutral mutations.

## 5. The leakage gap

```
python -m src.train --config config/random.yaml --model baseline \
    --run-name baseline_random
```

Identical model and data; only the split strategy differs.

| | group_pdb | random (leaky) | inflation |
|---|---|---|---|
| Spearman | 0.433 | 0.633 | +0.20 |
| Pearson | 0.526 | 0.726 | +0.20 |
| RMSE | 1.760 | 1.379 | -22% |
| R² | 0.260 | 0.524 | **x2.0** |

Random splitting roughly doubles apparent R² and adds 0.20 to Spearman. This is
the number to keep in mind when reading any ddG paper that does not state how
it split.

## 6. Uncertainty: deep-ensemble sigma is mostly an artefact

Ensemble spread over 5 members, out-of-fold.

| | |
|---|---|
| mean sigma | 0.203 |
| RMSE | 1.760 |
| sigma percentiles (5/25/50/75/95) | 0.035 / 0.079 / 0.141 / 0.246 / 0.574 |
| ECE, raw Gaussian intervals | 0.376 |
| coverage at 90% nominal, raw sigma | ~17% |

Sigma is about 8.7x too small: it measures epistemic disagreement between
seeds and excludes measurement noise and misspecification, which dominate here.
Conformal rescaling fixes marginal coverage but not the underlying scale.

### The confound

Binning by sigma and recomputing within each quintile:

| quintile | mean sigma | std(y) | RMSE | RMSE / std(y) |
|---|---|---|---|---|
| Q1 (confident) | 0.046 | 1.42 | 1.39 | 0.98 |
| Q2 | 0.091 | 1.62 | 1.49 | 0.92 |
| Q3 | 0.142 | 1.91 | 1.65 | 0.87 |
| Q4 | 0.222 | 2.02 | 1.82 | 0.90 |
| Q5 (uncertain) | 0.514 | 2.79 | 2.29 | 0.82 |

RMSE rises monotonically with sigma, which looks like error-awareness. It is
not: `std(y)` rises faster, and the normalised ratio *falls*. High-sigma samples
are disproportionately large-|ddG| hotspots, and large targets produce large
absolute errors regardless of competence.

### Controlling for it

| | Spearman(sigma, \|error\|) |
|---|---|
| raw | 0.217 |
| **partial, controlling for \|prediction\|** | **0.120** |

About 45% of the apparent signal survives. With n = 5,133 that 0.120 is
statistically solid (SE ~0.014) but practically modest.

**The partial correlation is the number to report.** Quoting 0.217 unqualified
would overstate the result.

## 7. Open items

- Gaussian NLL head predicting mean and log-variance, so sigma learns
  input-dependent noise instead of seed disagreement. Pre-registered success
  criterion: **partial rho >= 0.25** for the uncertainty story to carry the
  project; 0.15–0.25 is a modest positive; below 0.15 and the headline becomes
  the leakage gap and the per-complex analysis.
- Replace the error-by-uncertainty panel with one normalised by bin spread.
- Label the reliability figure as pre-calibration and pair it with
  post-conformal coverage.
- `predict.py`: the holdout has never been scored. Deliberate — it stays sealed
  until model selection is done.
- Interface GNN, then ESM-2 + LoRA.
- Sensitivity check: drop the 11 ambiguous complexes and confirm metrics hold.

## Limitations

**Numbering ambiguity.** 11 of 341 complexes (~84 records, 1.4%) have mutation
positions that resolve under both numbering schemes to *different* residues
sharing a wild-type letter. These default to PDB numbering:

`1BP3_A_B` (6 records), `1CHO_EFG_I` (38), `1DVF_AB_CD` (2), `1WQJ_I_B` (2),
`2VIR_AB_C` (2), `3BT1_A_U` (22), `3M63_A_B` (2), `3MZG_A_B` (2),
`3NGB_HL_G` (4), `4HFK_A_BD` (2), and one further complex.

**Homology leakage within group_pdb.** Grouping by PDB ID still allows
homologous complexes with different IDs (1CSE and 1ACB are the same
protease/inhibitor pair) to span the split. A sequence-identity clustered split
is stricter and is not yet implemented.

**Off-interface mutations in the graph.** 1,755 records (29.8%) have all
mutations outside the 8 Å interface shell. They are fully usable by the
sequence models but carry no mutation mark in the GNN. Widening
`gnn.interface_cutoff` to 10.0 is an untested ablation.

**Noise floor.** Identical mutations measured in different papers differ by
roughly 0.4 kcal/mol, retained as `ddg_std`. An RMSE below that would indicate
a problem rather than a result.
