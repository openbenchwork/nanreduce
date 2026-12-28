PYTHON ?= uv run python

.PHONY: sync lock lint test reports gate gate-check build verify all clean

sync:
	uv sync --extra dev

lock:
	uv lock

lint:
	uv run ruff check .

test:
	uv run pytest -q

reports:
	$(PYTHON) experiments/run_experiments.py

gate:
	$(PYTHON) experiments/check_gate.py
	$(PYTHON) experiments/check_gate.py --check

gate-check:
	$(PYTHON) experiments/check_gate.py --check

build:
	uv build

verify: reports gate
	$(PYTHON) experiments/check_gate.py --check

all: lint test gate build

clean:
	rm -rf build dist .pytest_cache .ruff_cache
