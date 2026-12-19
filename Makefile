.PHONY: install test lint data train eval clean

install:
	pip install -r requirements.txt
	pip install -e .

test:
	pytest tests/ -q

lint:
	ruff check src tests || true

data:
	python -m src.data.download --out data/raw --structures
	python -m src.data.parse_skempi
	python -m src.data.splits --strategy group_pdb

train:
	python -m src.train --config config/base.yaml --model baseline --run-name baseline

eval:
	python -m src.evaluate --run runs/baseline --config config/base.yaml

clean:
	find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache
