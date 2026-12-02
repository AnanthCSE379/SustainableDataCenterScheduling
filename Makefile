PYTHON ?= python3
VENV ?= .venv
VENV_PYTHON := $(VENV)/bin/python
RUN_PYTHON := $(if $(wildcard $(VENV_PYTHON)),$(VENV_PYTHON),$(PYTHON))

DEVICE ?= cpu
ITERATIONS ?= 1500
MODEL ?= results/exp2_additive_forecast_alldefer/best_model.pt
PYTHON_FILES := train.py schedule.py eda.py dashboard.py scripts src tests

.DEFAULT_GOAL := help
.PHONY: help install format format-check lint test check \
	train-smoke train-baseline train-defer-6h train-defer-24h \
	eval-val eval-test dashboard inspect-demo

help:
	@echo "make install          Create .venv and install dependencies"
	@echo "make format           Format Python files with Black"
	@echo "make format-check     Check formatting without modifying files"
	@echo "make lint             Check syntax and undefined names with Ruff"
	@echo "make test             Run the test suite (pytest if available, else unittest)"
	@echo "make check            Run format-check, lint, and test"
	@echo "make train-smoke      Run a quick 20-iteration training check"
	@echo "make train-baseline   Train stabilized paper baseline (paper_ci, no defer)"
	@echo "make train-defer-6h   Train 6h point-CI forecast + additive reward + defer"
	@echo "make train-defer-24h  Train 24h job-window CI forecast + additive reward + defer"
	@echo "make eval-val         Freeze weights on June validation (MODEL=...)"
	@echo "make eval-test        Evaluate frozen model on July test split (MODEL=...)"
	@echo "make dashboard        Start the local Streamlit dashboard"
	@echo "make inspect-demo     Record a sample heuristic trace for the dashboard"

$(VENV_PYTHON):
	$(PYTHON) -m venv "$(VENV)"

install: $(VENV_PYTHON)
	"$(VENV_PYTHON)" -m pip install -r requirements.txt

format:
	"$(RUN_PYTHON)" -m black $(PYTHON_FILES)

format-check:
	"$(RUN_PYTHON)" -m black --check $(PYTHON_FILES)

lint:
	"$(RUN_PYTHON)" -m ruff check $(PYTHON_FILES)

UNITTEST_FILES := $(filter-out tests/test_eda.py,$(wildcard tests/test_*.py))

test:
	@if "$(RUN_PYTHON)" -c "import pytest" 2>/dev/null; then \
		"$(RUN_PYTHON)" -B -m pytest -q; \
	else \
		"$(RUN_PYTHON)" -B -m unittest -v $(UNITTEST_FILES); \
	fi

check: format-check lint test

train-smoke:
	"$(RUN_PYTHON)" -B train.py --smoke --run-id smoke-check --device "$(DEVICE)"

train-baseline:
	"$(RUN_PYTHON)" -B train.py \
		--run-id baseline_paper_ci \
		--state-mode paper_ci \
		--reward-mode paper \
		--iterations "$(ITERATIONS)" \
		--device "$(DEVICE)"

train-defer-6h:
	"$(RUN_PYTHON)" -B train.py \
		--run-id exp2_defer_6h \
		--state-mode paper_ci_forecast \
		--reward-mode additive_relative \
		--defer-horizons 900,3600,10800,21600 \
		--max-total-defer 21600 \
		--min-defer-runtime 0 \
		--iterations "$(ITERATIONS)" \
		--device "$(DEVICE)"

train-defer-24h:
	"$(RUN_PYTHON)" -B train.py \
		--run-id exp3_window_24h \
		--state-mode paper_ci_window_forecast \
		--reward-mode additive_relative \
		--defer-horizons 900,3600,10800,21600,43200,86400 \
		--max-total-defer 86400 \
		--min-defer-runtime 0 \
		--iterations "$(ITERATIONS)" \
		--device "$(DEVICE)"

eval-val:
	"$(RUN_PYTHON)" -B schedule.py --model "$(MODEL)" --split val --device "$(DEVICE)"

eval-test:
	"$(RUN_PYTHON)" -B schedule.py --model "$(MODEL)" --split test --device "$(DEVICE)"

dashboard:
	"$(RUN_PYTHON)" -m streamlit run dashboard.py --server.address 127.0.0.1 --browser.gatherUsageStats false

inspect-demo:
	"$(RUN_PYTHON)" -B -m src.inspection --record-diagnostic
