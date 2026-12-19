PYTHON ?= python3
export MPLBACKEND := Agg

.PHONY: help install pipeline test lint typecheck manifest check clean

help:  ## Show the available targets
	@grep -E '^[a-z]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-10s %s\n", $$1, $$2}'

install:  ## Install the pinned runtime and test dependencies
	$(PYTHON) -m pip install -r requirements-dev.txt

pipeline:  ## Run the analysis stages (needs the inputs described in docs/inputs.md)
	$(PYTHON) reproduce.py

test:  ## Run the code checks
	$(PYTHON) -m pytest -q tests

lint:  ## Run Ruff static analysis
	$(PYTHON) -m ruff check .

typecheck:  ## Run Pyright type analysis
	$(PYTHON) -m pyright

manifest:  ## Regenerate MANIFEST.sha256
	$(PYTHON) scripts/update_manifest.py --write

check:  ## Verify the manifest, lint, type-check and run the tests
	$(PYTHON) scripts/update_manifest.py --check
	$(PYTHON) -m ruff check .
	$(PYTHON) -m pyright
	$(PYTHON) -m pytest -q tests

clean:  ## Remove caches
	rm -rf runs .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
