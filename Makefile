PYTHON ?= python3
VENV ?= .venv
VENV_PYTHON := $(VENV)/bin/python
RUN_PYTHON := $(if $(wildcard $(VENV_PYTHON)),$(VENV_PYTHON),$(PYTHON))

DEVICE ?= cpu
ITERATIONS ?= 700
SEEDS ?= 0,1,2
WORKERS ?= 8
RUN_ID ?= exp10_action_conditioned_48h
CARBON_FILE ?=
VC_BACKFILL ?=
MIN_DEFER_GH ?=
MODEL ?= results/exp10_action_conditioned_48h/best_model.pt
PYTHON_FILES := train.py schedule.py eda.py dashboard.py scripts src tests

CARBON_FLAG := $(if $(CARBON_FILE),--carbon-file "$(CARBON_FILE)",)
BACKFILL_FLAG := $(if $(VC_BACKFILL),--vc-backfill,)
DEFER_GH_FLAG := $(if $(MIN_DEFER_GH),--min-defer-gpu-hours "$(MIN_DEFER_GH)",)

.DEFAULT_GOAL := help
.PHONY: help install format format-check lint test check \
	train-smoke train-baseline train-exp8 train-exp10 multiseed-exp8 multiseed-exp10 train-cvar \
	eval-val eval-test eval-baselines-28d eval-custom-grid eval-transfer eval-carbon-easy \
	eval-vc-backfill eval-carbon-scaler eval-sef-power-cap eval-filter-score-forecaster \
	export-tables-pdf compare-28d dashboard inspect-demo

help:
	@echo "make install                       Create .venv and install dependencies"
	@echo "make format                        Format Python files with Black"
	@echo "make format-check                  Check formatting without modifying files"
	@echo "make lint                          Check syntax and undefined names with Ruff"
	@echo "make test                          Run the full unit test suite"
	@echo "make check                         Run format-check, lint, and test"
	@echo "make train-smoke                   Run a quick 20-iteration training check"
	@echo "make train-baseline                Train paper baseline (paper_ci, no defer)"
	@echo "make train-exp8                    Train Model 8 (flat 48h effective-wait D3QN)"
	@echo "make train-exp10                   Train Model 10 (Action-Conditioned 48h D3QN)"
	@echo "make multiseed-exp8                Train/eval Model 8 across seeds (SEEDS=...)"
	@echo "make multiseed-exp10               Train/eval Model 10 across IT-NO, DE, GB (3 seeds)"
	@echo "make train-cvar                    Train/eval CVaR-Lagrangian AC-D3QN (3 budgets)"
	@echo "make eval-val                      Freeze weights on June validation (MODEL=...)"
	@echo "make eval-test                     Evaluate frozen model on July test split (MODEL=...)"
	@echo "make eval-baselines-28d            Run 28-day July SJF and EASY-Backfill baselines"
	@echo "make eval-custom-grid              Freeze June and test 28 July days (RUN_ID=...)"
	@echo "make eval-transfer                 Run zero-shot IT-NO -> DE/GB transfer on 28 July days"
	@echo "make eval-carbon-easy              Sweep Carbon-Aware EASY on June val and July 28d"
	@echo "make eval-vc-backfill              Compare per-VC EASY-Backfill vs FIFO on 28 July days"
	@echo "make eval-carbon-scaler            Run CarbonScaler (POMACS '23) June/July benchmark"
	@echo "make eval-sef-power-cap            Run SEF and TPDS '25 Power-Cap June/July benchmark"
	@echo "make eval-filter-score-forecaster  Run K8s Filter-Score and causal GBDT/LSTM forecasters"
	@echo "make export-tables-pdf             Generate plain B&W benchmark and forecaster PDF tables"
	@echo "make compare-28d                   Print 28-day July comparison table from saved results"
	@echo "make dashboard                     Start the local Streamlit dashboard"
	@echo "make inspect-demo                  Record a sample heuristic trace for the dashboard"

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

train-exp8:
	"$(RUN_PYTHON)" -B train.py \
		--run-id exp8_effective_wait_48h \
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
		$(BACKFILL_FLAG) \
		$(DEFER_GH_FLAG)

train-exp10:
	"$(RUN_PYTHON)" -B train.py \
		--run-id "$(RUN_ID)" \
		--arch action_conditioned \
		--hidden 64,64 \
		--heads 64,32 \
		--batch-size 256 \
		--split-preset may15_jun10 \
		--state-mode paper_ci_window_effective_wait \
		--reward-mode additive_energy_weighted \
		--defer-horizons 3600,10800,21600,43200,86400,129600,172800 \
		--max-total-defer 172800 \
		--min-defer-runtime 3600 \
		--epsilon-start 0.4 \
		--epsilon-min 0.1 \
		--epsilon-decay 0.995 \
		--learning-rate 1e-4 \
		--iterations "$(ITERATIONS)" \
		--device "$(DEVICE)" \
		$(CARBON_FLAG) \
		$(BACKFILL_FLAG) \
		$(DEFER_GH_FLAG)

multiseed-exp8:
	"$(RUN_PYTHON)" -B scripts/run_multiseed_exp8.py --seeds "$(SEEDS)" --device "$(DEVICE)"

multiseed-exp10:
	"$(RUN_PYTHON)" -B scripts/run_multiseed_exp10.py --plan IT-NO:0,1,2 DE:0,1,2 GB:0,1,2 --device "$(DEVICE)"

train-cvar:
	"$(RUN_PYTHON)" -B scripts/train_and_eval_cvar_lagrangian.py --episodes 270 --val-every 30 --workers "$(WORKERS)"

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

eval-carbon-scaler:
	"$(RUN_PYTHON)" -B scripts/eval_carbon_scaler.py --workers "$(WORKERS)"

eval-sef-power-cap:
	"$(RUN_PYTHON)" -B scripts/eval_sef_and_power_cap.py --workers "$(WORKERS)"

eval-filter-score-forecaster:
	"$(RUN_PYTHON)" -B scripts/eval_filter_score_and_forecaster.py --workers "$(WORKERS)"

export-tables-pdf:
	"$(RUN_PYTHON)" -B scripts/export_results_tables_pdf.py
	"$(RUN_PYTHON)" -B scripts/export_multiseed_forecaster_pdf.py

compare-28d:
	"$(RUN_PYTHON)" -B scripts/compare_28day.py

dashboard:
	"$(RUN_PYTHON)" -m streamlit run dashboard.py --server.address 127.0.0.1 --browser.gatherUsageStats false

inspect-demo:
	"$(RUN_PYTHON)" -B -m src.inspection --record-diagnostic
