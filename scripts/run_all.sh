#!/usr/bin/env bash
# End-to-end pipeline. Run from the repo root.
set -euo pipefail

echo "== 1. download SKEMPI v2 + structures =="
python -m src.data.download --out data/raw --structures

echo "== 2. parse into ddG records =="
python -m src.data.parse_skempi \
    --csv data/raw/skempi_v2.csv \
    --out data/processed/records.parquet

echo "== 3. make the holdout split (run ONCE) =="
python -m src.data.splits \
    --records data/processed/records.parquet \
    --strategy group_pdb

echo "== 4. cache ESM-2 embeddings =="
python -m src.data.embed \
    --records data/processed/records.parquet \
    --pdb-dir data/raw/pdbs \
    --out data/processed/esm_embeddings.pt \
    --nodes

echo "== 5. train =="
python -m src.train --config config/base.yaml --model baseline --run-name baseline
python -m src.train --config config/base.yaml --model esm_lora --run-name esm_lora
python -m src.train --config config/base.yaml --model gnn      --run-name gnn

echo "== 6. evaluate =="
for run in baseline esm_lora gnn; do
    python -m src.evaluate --run "runs/${run}" --config config/base.yaml
done

echo "done"
