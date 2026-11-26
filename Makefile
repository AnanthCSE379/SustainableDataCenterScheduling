# Keep project dependencies separate from the system Python installation.
PYTHON ?= python3.12
VENV ?= .venv
VENV_PYTHON := $(VENV)/bin/python
PYTHON_FILES := train.py schedule.py eda.py dashboard.py src tests

.DEFAULT_GOAL := help
.PHONY: help install format format-check lint test check dashboard inspect-demo train-smoke

help:
	@echo "make install       Create a Python environment and install dependencies"
	@echo "make format        Format maintained Python code with Black"
	@echo "make format-check  Check formatting without changing files"
	@echo "make lint          Check for syntax and undefined-name errors with Ruff"
	@echo "make test          Run the unit and integration test suite"
	@echo "make check         Run formatting checks, linting, and tests"
	@echo "make train-smoke   Run a fast 20-iteration EDRL smoke training + scheduling check"
	@echo "make dashboard     Open the read-only local scheduling inspector"
	@echo "make inspect-demo  Record one heuristic diagnostic trace for the inspector"

$(VENV_PYTHON):
	$(PYTHON) -m venv "$(VENV)"

install: $(VENV_PYTHON)
	"$(VENV_PYTHON)" -m pip install -r requirements.txt

format: $(VENV_PYTHON)
	"$(VENV_PYTHON)" -m black $(PYTHON_FILES)

format-check: $(VENV_PYTHON)
	"$(VENV_PYTHON)" -m black --check $(PYTHON_FILES)

lint: $(VENV_PYTHON)
	"$(VENV_PYTHON)" -m ruff check $(PYTHON_FILES)

test: $(VENV_PYTHON)
	"$(VENV_PYTHON)" -B -m pytest -q

check: format-check lint test

train-smoke: $(VENV_PYTHON)
	"$(VENV_PYTHON)" -B train.py --smoke --run-id smoke-check

dashboard: $(VENV_PYTHON)
	"$(VENV_PYTHON)" -m streamlit run dashboard.py --server.address 127.0.0.1 --browser.gatherUsageStats false

inspect-demo: $(VENV_PYTHON)
	"$(VENV_PYTHON)" -B -m src.inspection --record-diagnostic
