# Keep project dependencies separate from the system Python installation.
PYTHON ?= python3.12
VENV ?= .venv
VENV_PYTHON := $(VENV)/bin/python
PYTHON_FILES := train.py eda.py dashboard.py src tests

.DEFAULT_GOAL := help
.PHONY: help install format format-check lint test check dashboard inspect-demo

help:
	@echo "make install       Create a Python 3.12 environment and install dependencies"
	@echo "make format        Format maintained Python code with Black"
	@echo "make format-check  Check formatting without changing files"
	@echo "make lint          Check for syntax and undefined-name errors with Ruff"
	@echo "make test          Run the focused test suite (does not start training)"
	@echo "make check         Run formatting checks, linting, and tests"
	@echo "make dashboard     Open the read-only local scheduling inspector"
	@echo "make inspect-demo  Record ONE May heuristic episode (no RL training)"
	@echo "Override the interpreter if needed: make install PYTHON=/path/to/python3.12"

$(VENV_PYTHON):
	$(PYTHON) -m venv "$(VENV)"

install: $(VENV_PYTHON)
	"$(VENV_PYTHON)" -m pip install -r requirements.txt

# Only format writes source files; the other quality checks are read-only.
format: $(VENV_PYTHON)
	"$(VENV_PYTHON)" -m black $(PYTHON_FILES)

format-check: $(VENV_PYTHON)
	"$(VENV_PYTHON)" -m black --check $(PYTHON_FILES)

lint: $(VENV_PYTHON)
	"$(VENV_PYTHON)" -m ruff check $(PYTHON_FILES)

test: $(VENV_PYTHON)
	"$(VENV_PYTHON)" -B -m pytest -q

check: format-check lint test

dashboard: $(VENV_PYTHON)
	"$(VENV_PYTHON)" -m streamlit run dashboard.py --server.address 127.0.0.1 --browser.gatherUsageStats false

inspect-demo: $(VENV_PYTHON)
	"$(VENV_PYTHON)" -B -m src.inspection --record-diagnostic
