PYTHON ?= python3
VENV ?= .venv
VENV_PYTHON := $(VENV)/bin/python
RUN_PYTHON := $(if $(wildcard $(VENV_PYTHON)),$(VENV_PYTHON),$(PYTHON))

DEVICE ?= cpu
ITERATIONS ?= 700
SEEDS ?= 1,2,3,4
WORKERS ?= 6
RUN_ID ?= exp8_effective_wait_48h
CARBON_FILE ?=
VC_BACKFILL ?=
MODEL ?= results/exp8_effective_wait_48h/final_model.pt
PYTHON_FILES := train.py schedule.py eda.py dashboard.py scripts src tests

CARBON_FLAG := $(if $(CARBON_FILE),--carbon-file "$(CARBON_FILE)",)
BACKFILL_FLAG := $(if $(VC_BACKFILL),--vc-backfill,)

.DEFAULT_GOAL := help
.PHONY: help install format format-check lint test check \
	train-smoke train-baseline train-defer-6h train-defer-24h train-defer-48h train-model12 multiseed-exp8 \
	eval-val eval-test eval-baselines-28d eval-custom-grid eval-transfer eval-carbon-easy eval-vc-backfill \
	compare-28d dashboard inspect-demo

help:
	@echo "make install             Create .venv and install dependencies"
	@echo "make format              Format Python files with Black"
	@echo "make format-check        Check formatting without modifying files"
	@echo "make lint                Check syntax and undefined names with Ruff"
	@echo "make test                Run the test suite (pytest if available, else unittest)"
	@echo "make check               Run format-check, lint, and test"
	@echo "make train-smoke         Run a quick 20-iteration training check"
	@echo "make train-baseline      Train stabilized paper baseline (paper_ci, no defer)"
	@echo "make train-defer-6h      Train 6h forecast + additive reward + defer"
	@echo "make train-defer-24h     Train 24h effective forecast + energy-weighted reward"
	@echo "make train-defer-48h     Train 48h effective forecast + energy-weighted reward"
	@echo "make train-model12       Train 48h effective-wait model (optional CARBON_FILE=..., VC_BACKFILL=1)"
	@echo "make multiseed-exp8      Train and evaluate Model 12 + W(s) across extra seeds (SEEDS=...)"
	@echo "make eval-val            Freeze weights on June validation (MODEL=...)"
	@echo "make eval-test           Evaluate frozen model on July test split (MODEL=...)"
	@echo "make eval-baselines-28d  Run 28-day July SJF and EASY-Backfill baselines"
	@echo "make eval-custom-grid    Freeze June and test 28 July days for a custom grid (RUN_ID=...)"
	@echo "make eval-transfer       Run zero-shot IT-NO -> DE and GB transfer on 28 July days"
	@echo "make eval-carbon-easy    Sweep Carbon-Aware EASY on June val and test on 28 July days"
	@echo "make eval-vc-backfill    Evaluate Model 12 with per-VC EASY-Backfill on 28 July days"
	@echo "make compare-28d         Print 28-day July comparison table from saved results"
	@echo "make dashboard           Start the local Streamlit dashboard"
	@echo "make inspect-demo        Record a sample heuristic trace for the dashboard"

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
		--run-id exp6_effective_energy_may15_1500 \
		--split-preset may15_jun10 \
		--state-mode paper_ci_window_effective \
		--reward-mode additive_energy_weighted \
		--defer-horizons 3600,10800,21600,43200,86400 \
		--max-total-defer 86400 \
		--min-defer-runtime 300 \
		--epsilon-start 0.4 \
		--epsilon-min 0.02 \
		--epsilon-decay 0.9973 \
		--learning-rate 1e-4 \
		--lr-schedule cosine \
		--lr-min 1e-5 \
		--iterations 1500 \
		--device "$(DEVICE)"

train-defer-48h:
	"$(RUN_PYTHON)" -B train.py \
		--run-id exp7_effective_energy_48h \
		--split-preset may15_jun10 \
		--state-mode paper_ci_window_effective \
		--reward-mode additive_energy_weighted \
		--defer-horizons 3600,10800,21600,43200,86400,129600,172800 \
		--max-total-defer 172800 \
		--min-defer-runtime 300 \
		--epsilon-start 0.4 \
		--epsilon-min 0.02 \
		--epsilon-decay 0.995 \
		--learning-rate 1e-4 \
		--lr-schedule cosine \
		--lr-min 1e-5 \
		--iterations 600 \
		--device "$(DEVICE)"

train-model12:
	"$(RUN_PYTHON)" -B train.py \
		--run-id "$(RUN_ID)" \
		--split-preset may15_jun10 \
		--state-mode paper_ci_window_effective_wait \
		--reward-mode additive_energy_weighted \
		--defer-horizons 3600,10800,21600,43200,86400,129600,172800 \
		--max-total-defer 172800 \
		--min-defer-runtime 300 \
		--epsilon-start 0.4 \
		--epsilon-min 0.02 \
		--epsilon-decay 0.9955 \
		--learning-rate 1e-4 \
		--lr-schedule cosine \
		--lr-min 1e-5 \
		--iterations "$(ITERATIONS)" \
		--device "$(DEVICE)" \
		$(CARBON_FLAG) \
		$(BACKFILL_FLAG)

multiseed-exp8:
	"$(RUN_PYTHON)" -B scripts/run_multiseed_exp8.py --seeds "$(SEEDS)" --device "$(DEVICE)"

eval-val:
	"$(RUN_PYTHON)" -B schedule.py --model "$(MODEL)" --split val --device "$(DEVICE)"

eval-test:
	"$(RUN_PYTHON)" -B schedule.py --model "$(MODEL)" --split test --device "$(DEVICE)"

eval-baselines-28d:
	"$(RUN_PYTHON)" -B scripts/eval_28day_baselines.py

eval-custom-grid:
	"$(RUN_PYTHON)" -B scripts/eval_custom_grid.py --run-id "$(RUN_ID)" --workers "$(WORKERS)"

eval-transfer:
	"$(RUN_PYTHON)" -B scripts/eval_zero_shot_transfer.py --workers "$(WORKERS)"

eval-carbon-easy:
	"$(RUN_PYTHON)" -B scripts/eval_carbon_easy.py --workers "$(WORKERS)"

eval-vc-backfill:
	"$(RUN_PYTHON)" -B scripts/eval_vc_backfill.py --workers "$(WORKERS)"

compare-28d:
	"$(RUN_PYTHON)" -B scripts/compare_28day.py

dashboard:
	"$(RUN_PYTHON)" -m streamlit run dashboard.py --server.address 127.0.0.1 --browser.gatherUsageStats false

inspect-demo:
	"$(RUN_PYTHON)" -B -m src.inspection --record-diagnostic
