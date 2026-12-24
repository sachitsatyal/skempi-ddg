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

## 7. Heteroscedastic NLL head: a negative result

A learned log-variance head was built to fix §6's scale problem, with a
threshold written down before it ran: **partial rho >= 0.25**.

Two runs, differing only in how checkpoints were selected.

| | baseline (point) | `baseline_nll` | `baseline_nll_v2` |
|---|---|---|---|
| selection criterion | val RMSE | val RMSE | **val NLL** |
| Spearman | **0.433** (0.408–0.456) | 0.426 (0.403–0.450) | 0.389 (0.365–0.414) |
| RMSE | 1.760 | 1.759 | 1.809 |
| mean sigma | 0.203 | 1.438 | 1.469 |
| sigma scale ratio | 8.68 | 1.22 | **1.23** |
| conformal normalised q | 21.16 | 2.09 | 2.01 |
| raw rho(sigma, \|err\|) | 0.217 | -0.001 | -0.027 |
| **partial rho** | **0.120** (0.094–0.148) | 0.013 (-0.017–0.041) | **-0.032** (-0.060–-0.005) |
| normalised trend | -0.155 | -0.114 | -0.270 |

### What worked

The scale problem is solved. Mean sigma moved from 8.7x too small to within
25% of RMSE, and the conformal normalised quantile fell from 21.16 to about
2.0. beta-NLL preserved the mean fit in the first run (Spearman 0.426 vs
0.433, overlapping CIs).

### What did not

The first run was not a fair test: checkpoints were selected on validation
RMSE, a criterion blind to variance quality, and the chosen epoch had two
epochs of NLL training behind it. That is itself the finding worth recording —
**selecting a probabilistic model on a point metric makes any subsequent
uncertainty number meaningless.**

Selecting on validation NLL (`baseline_nll_v2`) fixed the method and did not
change the outcome. Best epoch was 5, the first epoch after warmup; validation
NLL then failed to improve for fifteen consecutive epochs. The variance head is
not undertrained, it is being fitted to a signal that is not present.

Three independent confirmations:

- sigma is nearly constant: 5th–95th percentile 1.12 to 1.72, a 1.5x range,
  against the ensemble sigma's 16x
- partial rho is **-0.032** with CI excluding zero: slightly backwards, not
  merely absent
- sigma correlates with nothing measurable — |prediction| 0.032, mutation count
  -0.036, |error| -0.027

And it cost accuracy: Spearman fell from 0.433 to 0.389.

### Single- vs multi-point (available from these runs)

| | n | Spearman | RMSE |
|---|---|---|---|
| single-point | 3,801 | 0.374 | 1.505 |
| multi-point | 1,332 | 0.406 | 2.479 |

Multi-point mutations rank better but predict worse, the same range-restriction
effect as §6: they span a wider ddG range, which makes ranking easier and exact
prediction harder. Published SKEMPI numbers are usually single-point only, so
that is the comparable row.

### Conclusion

Against the pre-registered criteria this lands in the third branch: below 0.15.
A learned heteroscedastic variance is **not** recoverable from a pooled
sequence-delta embedding on this task. One substitution averaged into a 1,280-d
vector over hundreds of residues leaves nothing for a variance head to key on.

The point model with ensemble sigma and conformal rescaling remains the
configuration: weak but significantly positive error-awareness (partial rho
0.120), correct marginal coverage after calibration, and the better mean.

The uncertainty question is re-opened for the interface GNN, where the mutated
residue is an explicit node feature with its structural neighbourhood rather
than an average. The same 0.25 threshold applies there.

## 8. Interface GNN

```
python -m src.train --config config/gnn.yaml --model gnn --run-name gnn
python -m src.evaluate --run runs/gnn --config config/base.yaml
```

GINE over interface residues with RBF distance edges, per-residue ESM-2 node
features squeezed to 64 dims, and the pooled sequence delta fed in at the
readout so the model must improve on the sequence baseline rather than compete
with it. 432,661 parameters against 4,106 training records per fold.

| | baseline | **GNN** | delta |
|---|---|---|---|
| Spearman | 0.433 (0.408–0.456) | **0.541 (0.520–0.560)** | +0.108 |
| Pearson | 0.526 | 0.570 | +0.044 |
| RMSE | 1.760 | **1.691** | -0.069 |
| R² | 0.260 | **0.318** | +0.058 |
| **per-complex mean rho** | 0.260 | **0.409** | **+0.149** |
| per-complex median rho | 0.285 | 0.446 | +0.161 |

Confidence intervals do not overlap. The within-complex gain is the more
meaningful one: ranking mutations inside a single interface is what the task is
actually for, and it improved 57% in relative terms, against 25% for the global
figure. Structure helps most exactly where it should.

| | n | Spearman | RMSE |
|---|---|---|---|
| single-point | 3,801 | 0.511 | 1.431 |
| multi-point | 1,332 | 0.582 | 2.273 |

Single-point 0.511 is the number comparable with published SKEMPI figures,
which are usually single-point only.

### Same-fold check

Fold 0 alone, one ensemble member, identical held-out records:

| | Spearman | RMSE | R² |
|---|---|---|---|
| baseline | 0.502 | 2.150 | 0.229 |
| GNN | 0.598 | 2.082 | 0.277 |

Fold 0 is easier than average (the baseline scores 0.502 there against its
0.433 five-fold mean), which is why single-fold numbers are not quoted as
results anywhere in this file.

### Three bugs on the way here

The GNN produced R^2 of **-0.004** on its first run — worse than predicting the
mean. In order of discovery:

1. **Half the graph dataset had no mutation labelled.** `embed.py` resolved
   mutations through both SKEMPI mutation columns; `dataset.py` used only the
   cleaned column. 2,499 of 5,133 records (48.7%) silently failed to resolve
   and reached the model with nothing marked as mutated. Both paths now call
   one shared function, `mutation_node_indices_best`. Unresolved went to 0 and
   off-interface records fell from 2,763 to 595 — correctly resolved mutations
   mostly *are* at the interface.
2. **No input normalisation.** Node features mix 0/1 one-hots with raw ESM-2
   embeddings; without a LayerNorm first, the projection is dominated by the
   embedding block and the model does not train. The baseline MLP always had
   one.
3. **The mutation signal was divided by graph size.** `mut_pool` used
   `global_mean_pool(x * is_mut)`, dividing the mutated-node sum by *total*
   node count, so one substitution in a 100-node interface arrived attenuated
   100x, by an amount that varied with interface size.

After those, the model trained but overfit within one epoch at ~1M parameters.
Halving depth and width, squeezing the per-residue embeddings to 64 dims with
0.4 dropout, and raising weight decay fixed it.

### Uncertainty: the threshold fails again

| | baseline | GNN |
|---|---|---|
| raw rho(sigma, \|err\|) | 0.217 | 0.309 |
| **partial rho** | **0.120** (0.094–0.148) | **0.125** (0.098–0.151) |
| confound share | 0.447 | 0.597 |
| sigma scale ratio | 8.68 | 5.04 |
| normalised trend | -0.155 | -0.193 |

Partial rho is 0.125 against the baseline's 0.120 — indistinguishable. Making
the mutated residue an explicit node with its structural neighbourhood, rather
than one substitution averaged over hundreds of residues, did **not** improve
error-awareness.

This is a cleaner negative than section 7's, because this model demonstrably
works. The pre-registered criterion (partial rho >= 0.25) fails on both
representations, and the raw figure is now 60% confound rather than 45%.

### Known conservatism

Checkpoints are selected on validation RMSE while the headline metric is
Spearman. On fold 0 the baseline's rho peaked at 0.534 on epoch 5 but selection
took epoch 0 at rho 0.502, costing it about 0.03. Both models use the same
rule, chosen before any of these results existed, and it was left alone rather
than switched once it became clear which model it favoured.

## 9. Ablations: what each feature source contributes

Four models, identical splits, identical training procedure. Node features are
`[wt one-hot | mut one-hot | is_mutated | side | per-residue ESM-2]`; the
graph-level delta is the pooled mutant-minus-wild-type embedding.

| run | message passing | ESM-2 | global rho (95% CI) | per-complex rho (95% CI) | RMSE | R² | single-pt rho |
|---|---|---|---|---|---|---|---|
| `gnn_nomp` | no | no | 0.406 (0.381–0.430) | 0.254 (0.204–0.305) | 1.869 | 0.166 | 0.383 |
| `baseline` | — | pooled delta only | 0.433 (0.408–0.456) | 0.260 (0.203–0.320) | 1.760 | 0.260 | — |
| `gnn_structonly` | yes | no | 0.451 (0.427–0.472) | 0.351 (0.296–0.408) | 1.851 | 0.182 | 0.435 |
| **`gnn`** | yes | nodes + delta | **0.541 (0.520–0.560)** | **0.409 (0.360–0.461)** | **1.691** | **0.318** | **0.511** |

`gnn_nomp` keeps every feature of `gnn_structonly` and sets `n_layers: 0`, so
it has residue identity and interface membership but no graph propagation. It
exists because ddG is substantially predictable from substitution type alone --
mutating anything to glycine or proline usually hurts -- and without this
control, "structure helps" could just be chemistry.

### Paired comparisons

Marginal confidence intervals are the wrong instrument here: all four models are
evaluated on the SAME complexes, so the comparison is paired. Resampling is at
the complex level, since mutations within one interface are not independent.

| comparison | global delta (95% CI) | per-complex delta (95% CI) | A better on | sign test |
|---|---|---|---|---|
| `gnn` - `baseline` | **+0.108** (+0.047, +0.186) | **+0.150** (+0.100, +0.200) | 76/105 (72%) | p = 5.1e-06 |
| `gnn` - `gnn_structonly` | **+0.090** (+0.033, +0.151) | +0.057 (+0.003, +0.110) | 60/105 (57%) | p = 0.17 |
| `gnn_structonly` - `gnn_nomp` | +0.045 (-0.008, +0.098) | **+0.097** (+0.039, +0.155) | 73/105 (70%) | p = 7.8e-05 |
| `gnn_structonly` - `baseline` | +0.018 (-0.072, +0.113) | **+0.093** (+0.022, +0.165) | 66/105 (63%) | p = 0.011 |

Reproduce any row with `python -m scripts.compare_runs --a runs/X --b runs/Y`.

### What this decomposes to

**Globally, structure and sequence are interchangeable.** Structure plus residue
identity scores 0.451 against the sequence baseline's 0.433, and the paired
difference is +0.018 with P(delta <= 0) = 0.35. Two entirely different feature
sets, statistically indistinguishable.

**Within a complex, structure is clearly better.** The same pair differs by
+0.093 per-complex, better on 63% of complexes, sign test p = 0.011.

**Message passing contributes only within complexes.** `gnn_structonly` over
`gnn_nomp` is +0.045 globally with a CI spanning zero, but +0.097 per-complex
on 70% of complexes at p = 7.8e-05. Interface geometry helps rank mutations at
one site; it does not help judge which interfaces are generally sensitive.

So: **ESM-2 identifies which interfaces are mutation-sensitive, and geometry
identifies which mutation within one.** The global metric mostly measures the
first, which is why most of this file reports both.

### One result that does not hold up as cleanly

`gnn` over `gnn_structonly` per-complex: the bootstrap CI excludes zero
(+0.003 lower bound) while the sign test does not (60/105, p = 0.17). The mean
improves but the win rate barely beats chance, so the gain comes from larger
improvements on a subset of complexes rather than a broad advantage. Adding the
sequence delta to a structural model helps globally (+0.090, clearly) and helps
per-complex on average but not reliably.

### Leakage inflates the within-complex metric most

`baseline_random` -- the same baseline under random splitting -- scores 0.393
per-complex against the honest 0.260. Leakage adds +0.133 there, against +0.200
globally, but in relative terms it inflates the within-complex figure by 51%.
A leaky evaluation flatters precisely the metric that matters for the use case.

## 10. Open items

- ~~Gaussian NLL head~~ — done, negative on this representation (section 7).
  Re-test on the GNN against the same 0.25 threshold.
- ~~Normalised error-by-uncertainty panel~~ — done, now three panels showing
  RMSE against target spread, the normalised ratio, and raw vs partial rho.
- ~~Label the reliability figure as pre-calibration~~ — done.
- `predict.py`: the holdout has never been scored. Deliberate — it stays sealed
  until model selection is done.
- ~~Interface GNN~~ — done, section 8: 0.541 global, 0.409 per-complex.
- ~~Ablations: structure-only, no-message-passing~~ — done, section 9.
- Remaining ablations: 10 A interface shell, heteroscedastic GNN.
- ESM-2 + LoRA.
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
