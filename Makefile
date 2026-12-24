PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
CONFIG ?= configs/local_m3_dev.yaml

.PHONY: help install test audit-raw build-dataset train backtest full-pipeline

help:
	@echo "TraT Research Lab Commands:"
	@echo "  make install        Install package in editable mode"
	@echo "  make test           Run unit & anti-cheat invariant test suite"
	@echo "  make audit-raw      Run Audit Gate 0 (provenance & raw schema integrity)"
	@echo "  make build-dataset  Build leakage-free post-migration dataset + Gates 1 & 2"
	@echo "  make train          Run Gate 3 + train Transformer & baselines + Gate 4"
	@echo "  make backtest       Run post-migration non-HFT backtest + Gate 5"
	@echo "  make full-pipeline  Run entire gated pipeline end-to-end (CONFIG=$(CONFIG))"

install:
	uv pip install --python $(PYTHON) -e .

test:
	$(PYTEST)

audit-raw:
	$(PYTHON) scripts/run_stage0_audit.py --config $(CONFIG)

build-dataset:
	$(PYTHON) scripts/build_dataset.py --config $(CONFIG)

train:
	$(PYTHON) scripts/train.py --config $(CONFIG)

backtest:
	$(PYTHON) scripts/evaluate_backtest.py --config $(CONFIG)

full-pipeline:
	$(PYTHON) scripts/run_full_pipeline.py --config $(CONFIG)
