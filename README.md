# Calibrated ΔΔG prediction for protein–protein interfaces

Sequence- and structure-based prediction of binding affinity change upon
mutation (ΔΔG) on **SKEMPI v2**, with calibrated prediction intervals.

**Sign convention: positive ΔΔG means the mutation weakens binding** (higher
Kd). The opposite convention is also used in this literature.

The point of this repo is not a new architecture. It is a ΔΔG predictor that
reports **how well it knows when it is wrong** — via deep ensembles, normalized
conformal prediction, and error stratified by predicted uncertainty — evaluated
under splits that do not leak homologous complexes between train and test.

## Results

<!-- Fill in from runs/<name>/report.json once trained. -->

| Model | Split | Spearman (95% CI) | RMSE | Per-complex ρ | ECE | 90% coverage |
|---|---|---|---|---|---|---|
| ESM-2 650M frozen + MLP | group_pdb | — | — | — | — | — |
| ESM-2 650M + LoRA | group_pdb | — | — | — | — | — |
| Interface GNN | group_pdb | — | — | — | — | — |
| Interface GNN | random (leaky) | — | — | — | — | — |

Expect Spearman near **0.55** on PDB-grouped splits. The random-split row is
reported on purpose: the gap between the two is the size of the leakage effect,
and a ΔΔG paper that does not say how it split is reporting the leaky number.

## Quick start

```bash
git clone <your-repo-url> && cd skempi-ddg
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest tests/ -q          # 8 tests, mostly leakage guards
bash scripts/run_all.sh   # download -> parse -> split -> embed -> train -> eval
```

`run_all.sh` takes about 6 hours end to end on one 24GB GPU, most of it in the
ESM-2 embedding cache (step 4) and the LoRA fine-tune.

## Pipeline

```
src/data/download.py      SKEMPI v2 CSV + referenced PDB structures from RCSB
src/data/parse_skempi.py  Kd pairs -> ddG, dedup across papers, sanity filters
src/data/splits.py        PDB-grouped / clustered splits + hard leakage guards
src/data/structure.py     interface extraction, kNN graph, mutation->node mapping
src/data/embed.py         ESM-2 embedding cache (pooled + per-residue)
src/models/baseline.py    frozen embeddings -> MLP on the delta vector
src/models/esm_lora.py    LoRA fine-tune, siamese WT/mutant encoding
src/models/gnn.py         GINE over interface residues, RBF distance edges
src/calibration/          conformal intervals + calibration metrics
src/train.py              grouped CV, ensembling, out-of-fold predictions
src/evaluate.py           metrics, calibration report, the three figures
```

## Three design decisions worth knowing about

**Splits are grouped by PDB, and guarded.** `assert_no_leakage` runs on every
split and raises rather than warns. Random splitting is still available, solely
so the leakage gap can be quantified and reported. The stricter
sequence-identity clustered split is the one to run before publishing numbers —
PDB grouping still leaks across homologous complexes like 1CSE / 1ACB.

**Duplicates are averaged before splitting, not after.** The same mutation often
appears in several papers. Averaging afterwards puts copies of one measurement
on both sides of the split. The between-paper spread is kept as `ddg_std`, and
at roughly 0.4 kcal/mol it is the effective noise floor — an RMSE below it means
something is wrong.

**Uncertainty is conformalized, not raw.** Ensemble σ over 5 members captures
epistemic spread only and is systematically too narrow. Normalized split
conformal, fitted on out-of-fold residuals, rescales it to the right magnitude.
Conformal's coverage guarantee assumes exchangeability, which grouped splits
break — so empirical coverage is measured and reported rather than assumed.

## Figures

`src/evaluate.py` writes three to `runs/<name>/figures/`:

1. **reliability.png** — observed vs expected coverage, with ECE.
2. **error_by_uncertainty.png** — RMSE and Spearman per uncertainty quintile.
   If the model knows when it is wrong, error rises monotonically from the most
   confident bin to the least. This is the headline plot.
3. **scatter_intervals.png** — predicted vs experimental with 90% intervals.

## Scope

Single-point and small multi-point mutations at **existing** interfaces. No de
novo design, no generative sampling, no wet-lab validation. SKEMPI is enriched
for a few well-studied systems, so performance on an unrelated interface class
is unmeasured.

## Data

SKEMPI v2 (Jankauskaitė et al., *Bioinformatics* 2019) is downloaded at build
time under its own terms and is not vendored here. Structures come from RCSB.

## License

MIT (code). Data retains its original license.

## VS Code

`.vscode/` is committed: interpreter path, pytest discovery, ruff on save, and
run configurations for every pipeline stage.

1. Open the repo folder (**File → Open Folder**, not a parent directory — the
   `python -m src.train` imports resolve relative to the workspace root).
2. Install the recommended extensions when prompted (Python, Pylance, debugpy,
   Ruff, Jupyter, YAML, GitLens).
3. **Ctrl/Cmd+Shift+P → Python: Select Interpreter** → `./.venv/bin/python`.
   On Windows that path is `.venv\Scripts\python.exe`; update
   `python.defaultInterpreterPath` in `.vscode/settings.json` to match.
4. The Testing sidebar should show 8 tests. If it shows none, run
   **Python: Configure Tests** → pytest → `tests`.

Run configurations in the Debug panel are numbered in pipeline order, so F5 on
"1. Parse SKEMPI" through "5. Evaluate run" walks the whole project. Use
"4b. Train GNN (1 member, fast debug)" when stepping through the training loop —
it trains one ensemble member instead of five.
