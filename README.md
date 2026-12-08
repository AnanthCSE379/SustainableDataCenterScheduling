# Sustainable Data Center Scheduling

Spatio-temporal carbon-aware GPU job scheduling on the Marconi100 supercomputer trace (`N = 259,091` unseen July test jobs) using Action-Conditioned Ensemble Reinforcement Learning (D3QN), evaluated under a strict zero-leakage temporal split across three power grids (`IT-NO`, `DE`, `GB`) and non-oracle causal carbon forecasts.

The base multi-VC formulation builds on:

> Y. Wang, W. Sun, P. Ren, and G. Harrison, *"Multi-Objective Low-Carbon Scheduling Method for Data Centers Based on Ensemble Reinforcement Learning,"* IEEE Transactions on Smart Grid, vol. 17, no. 1, pp. 297-308, Jan. 2026.

## Overview

- **Cluster model:** The 980-node (3,920-GPU) Marconi100 cluster is partitioned into 8 virtual clusters (VCs) with heterogeneous carbon multipliers in `[1.0, 1.2]`. Jobs are non-preemptive and fixed-width by default, with verified non-overlapping slot assignments (`verify_schedule`).
- **Action space:** Immediate placement on one of the 8 VCs, or single-step temporal deferral across 7 horizons (`1h, 3h, 6h, 12h, 24h, 36h, 48h`) with interval-gap packing so earlier idle slots remain usable for shorter jobs. Jobs shorter than `--min-defer-runtime` (`3600s` in Model 10) cannot be deferred.
- **State (`paper_ci_window_effective_wait`, 19 dims):** Arrival time, GPU demand, runtime, signed per-VC load in `[-1, 1]` (`+idle/cap` if immediate, `-wait/(wait + runtime)` if queued), current window mean CI, and 7 congestion-adjusted horizon scores `delta_eff_h = delta_win_h + 0.20 * ((cluster_occ_h + clean_occ_h) / 2)^2`.
- **Reward (`additive_energy_weighted`):** Energy-weighted relative carbon saving `(1 - actual/ref) * ln(1 + GPU-hours)` paired with job QoS `runtime / (runtime + wait)`.
- **Models:**
  - **Model 8 (`Exp8`):** 3-agent flat D3QN ensemble with state-conditioned weighting `W(s)`.
  - **Model 10 (`Exp10`, primary):** 3-agent Decima-style Action-Conditioned Dueling DQN (`src/action_conditioned.py`) sharing one 14-dim per-action scorer across all VCs and deferral horizons, combined at inference via job-size-adaptive weighting `W(s)` (`GPU-hours >= 16` uses June-frozen carbon-focused weights; smaller jobs use QoS-focused weights).
  - **Model 11/12 (`Exp12`):** 3-agent Action-Conditioned MaskablePPO ensemble (`src/maskableppo_ensemble.py`).
  - **CVaR-Lagrangian AC-D3QN:** Single primal-dual Constrained MDP ablation (`src/cvar_lagrangian_d3qn.py`) optimizing carbon subject to a Rockafellar-Uryasev `CVaR_95(1 - QoS) <= d_max` tail constraint with PID-damped dual ascent.
- **Baselines:**
  - Standard HPC & queue heuristics: `Earliest-Finish (FIFO)`, `EASY-Backfill`, `SJF`, `Round-Robin`, `Cleanest-Idle`, `Lowest-Carbon`, `Carbon-Aware EASY`.
  - Energy-ordered & power-capped HPC: `SEF`, `EASY-SEF`, `Carbon-EASY-SEF` (`src/shortest_energy_first.py`); `EASY+PC` (FCFS/SAF) and `Greedy Knapsack` (Wait/Stretch/Backfill) with Eq. (1)-(3) power prediction and CLT `g_99` checks (`src/power_cap_schedulers.py`, Carastan-Santos et al., IEEE TPDS 2025).
  - Industry & elastic cloud: Kubernetes two-stage `Filter-Score` (`src/filter_score.py`, spatial and spatio-temporal); `CarbonScaler` Algorithm 1 (`src/carbon_scaler.py`, Hanafy et al., POMACS/SIGMETRICS 2023).
- **Non-oracle causal forecasting (`src/carbon_forecaster.py`):** Strictly causal 72-hour univariate `GBDT` (L2-regularized second-order histogram trees) and PyTorch `LSTM` forecasters trained strictly on pre-validation history (`< 2021-06-11`), compared against 24h diurnal `Persistence` and `Oracle` CI while billing actual CO2 on ground-truth grid CI.

## Project Layout

```text
train.py                                  Training CLI for D3QN ensembles
schedule.py                               Evaluate trained checkpoints on val/test splits
config.json                               Default split and training settings
dashboard.py                              Local Streamlit viewer for schedules and traces
eda.py                                    Dataset exploratory analysis
Makefile                                  Targets for install, test, train, eval, and PDF export

src/
  data.py                                 Marconi100 job loader and prefix-sum carbon integration
  environment.py                          Multi-VC GPU simulator, gap-packing deferrals, verifier
  rewards.py                              QoS/carbon rewards, scalarization, Welford stats
  model.py                                D3QN, batched ensemble networks, shared replay buffer
  action_conditioned.py                   Shared per-action dueling network (Model 10)
  evaluate.py                             Heuristics, queue baselines, Pareto sweeps, EDRLScheduler
  train.py                                Main D3QN training loop and June validation
  maskableppo.py                          MaskablePPO with invalid-action masking
  maskableppo_ensemble.py                 3-agent MaskablePPO ensemble (Model 11/12)
  carbon_scaler.py                        CarbonScaler (POMACS '23) Algorithm 1 + cluster simulator
  shortest_energy_first.py                SEF, EASY-SEF, and Carbon-EASY-SEF schedulers
  power_cap_schedulers.py                 EASY+PC and Greedy Knapsack (IEEE TPDS '25)
  filter_score.py                         Kubernetes two-stage Filter-Score scheduler
  carbon_forecaster.py                    Causal 72h GBDT/LSTM/Persistence forecasters & wrappers
  cvar_lagrangian_d3qn.py                 CVaR-Constrained PID-Lagrangian AC-D3QN
  inspection.py                           Optional SQLite trace recorder for the dashboard

scripts/
  run_multiseed_exp10.py                  Train/eval Model 10 across IT-NO, DE, GB (3 seeds)
  run_multiseed_exp8.py                   Train/eval Model 8 across seeds
  eval_carbon_easy.py                     June sweep & July 28d eval for Carbon-Aware EASY
  eval_carbon_scaler.py                   June/July CarbonScaler benchmark
  eval_sef_and_power_cap.py               June/July SEF & TPDS '25 Power-Cap benchmark
  eval_filter_score_and_forecaster.py     June/July K8s Filter-Score & 3-grid causal forecasters
  train_and_eval_cvar_lagrangian.py       Train/val/test CVaR-Lagrangian AC-D3QN (3 budgets)
  eval_custom_grid.py                     Freeze June weights and evaluate 28 July days
  eval_zero_shot_transfer.py              Zero-shot IT-NO -> DE/GB transfer evaluation
  export_results_tables_pdf.py            Export plain B&W 3-grid benchmark tables PDF
  export_multiseed_forecaster_pdf.py      Export plain B&W multi-seed & forecaster loss tables PDF
  carbon_emissions_data_extraction.py     Download historical actual CI (Electricity Maps v5)
  carbon_forecasts_past_extraction.py     Download historical forecasts (Electricity Maps v5)

tests/                                    86 unit & integration tests (unittest discovery)
data/                                     Marconi100 job logs and external grid CI CSVs
results/                                  Checkpoints, verified JSON reports, and PDF tables
```

## Setup

```bash
make install
# or:
python3 -m pip install -r requirements.txt
```

Place Marconi100 job parquet files under `data/processed/` and grid carbon CSVs under `data/external/` (`carbon_emissions_data_15m.csv` for `IT-NO`, `carbon_emissions_DE_5m.csv` for `DE`, `carbon_emissions_GB_5m.csv` for `GB`).

## Usage

Strict zero-leakage temporal split:
- **Train:** `2021-05-15` to `2021-06-10` (27 days; causal forecasters trained strictly `< 2021-06-11`).
- **Validation / Freeze:** 8 stratified June days (`2021-06-17` to `2021-06-29`).
- **Unseen Test:** 28 July days (`2021-07-02` to `2021-07-29`, `N = 259,091` jobs).

```bash
# Run all 86 unit tests
make test

# Train Model 10 (Action-Conditioned D3QN, 700 iterations)
make train-exp10
make multiseed-exp10

# Train CVaR-Lagrangian AC-D3QN ablation (3 budgets)
make train-cvar

# Run baseline & forecaster benchmarks
make eval-carbon-easy
make eval-carbon-scaler
make eval-sef-power-cap
make eval-filter-score-forecaster

# Export plain black-and-white summary PDF tables
make export-tables-pdf
```

## Verified Results (28 Unseen July Days, `N = 259,091` Jobs)

Composite score: `Score = 0.5 * (QoS * 100 + CO2_Saved_vs_FIFO_%)`. Multi-seed results report `mean +/- sample SD` (`ddof=1`, 3 seeds). Full tables are also exported in `results/benchmark_tables_all_grids.pdf` and `results/multiseed_multigrid_forecaster_tables.pdf`.

### 1. Italy (`IT-NO`, `EF = 250,891.3 kg`) Main Comparison (Oracle CI)

| Policy | CO2 (kg) | vs FIFO | Spatial CF | Temporal CI | QoS | P95 Wait | Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earliest-Finish (FIFO) | 250,891.3 | +0.00% | +0.00% | +0.00% | 0.8528 | 2.47h | 42.64 |
| EASY-Backfill | 251,207.3 | +0.13% | +0.11% | +0.01% | 0.8999 | 0.97h | 44.93 |
| SJF | 248,271.9 | -1.04% | +0.12% | -1.16% | 0.9048 | 1.52h | 45.76 |
| Cleanest-Idle | 247,446.2 | -1.37% | -1.41% | +0.01% | 0.8546 | 2.55h | 43.42 |
| Lowest-Carbon | 224,430.9 | -10.55% | -8.65% | -2.07% | 0.1412 | 149.59h | 12.33 |
| SEF (cleanest VC) | 247,464.5 | -1.37% | -1.35% | -0.01% | 0.9385 | 0.55h | 47.61 |
| Carbon-EASY-SEF (`t16, 48h`) | 221,388.8 | -11.76% | -2.92% | -9.10% | 0.9476 | 0.81h | 53.26 |
| EASY+PC SAF (TPDS '25, `p50`, cln) | 245,337.0 | -2.21% | -1.44% | -0.78% | 0.8191 | 3.57h | 42.06 |
| Knapsack Stretch+BF (TPDS '25, `p50`, cln) | 245,707.9 | -2.07% | -1.39% | -0.67% | 0.7834 | 4.47h | 40.20 |
| K8s Filter-Score LeastAllocated | 252,112.6 | +0.49% | +0.49% | +0.00% | 0.8514 | 2.53h | 42.33 |
| K8s Filter-Score Carbon-Wait-Soft | 232,456.1 | -7.35% | -6.33% | -1.08% | 0.9148 | 13.75h | 49.42 |
| K8s Filter-Score ST (June frozen) | 222,657.3 | -11.25% | -2.85% | -8.64% | 0.9411 | 6.00h | 52.68 |
| CarbonScaler Vanilla (`4x` Linear, 48h)* | 221,100.1 | -11.87% | -0.05% | -11.82% | 0.8997 | 3.46h | 50.92 |
| CarbonScaler Spatial Suspend-Resume (48h)* | 213,546.3 | -14.88% | -5.55% | -9.88% | 0.9478 | 1.24h | 54.83 |
| Carbon-Aware EASY (`t16, 48h`) | 221,447.4 | -11.74% | -2.90% | -9.09% | 0.9402 | 0.91h | 52.88 |
| Model 8 (Flat D3QN + `W(s)`, 5-seed) | 223,684.2 | -10.84% +/- 0.28 | -5.55% | -5.50% | 0.9424 | 3.03h | 52.54 |
| Model 11/12 (MaskablePPO Ens. + `W(s)`) | 222,083.9 | -11.48% | -4.39% | -7.42% | 0.9484 | 0.92h | 53.16 |
| CVaR-Lagrangian AC-D3QN (`d=0.65`) | 229,650.1 | -8.47% | -4.62% | -4.03% | 0.9364 | 1.00h | 51.05 |
| **Model 10 (AC-D3QN + `W(s)`, 3-seed)** | **220,782.0** | **-12.00% +/- 0.73** | **-4.99%** | **-7.38%** | **0.9501** | **0.80h** | **53.51** |
| **Model 10 (AC-D3QN + `W(s)`, seed 0)** | **218,691.4** | **-12.83%** | **-5.73%** | **-7.53%** | **0.9501** | **0.69h** | **53.92** |

*\*CarbonScaler permits 15-minute preemptive suspend-resume and/or elastic scaling; all other rows are non-preemptive fixed-width schedulers.*

### 2. Multi-Grid & Causal Carbon Forecaster Results (Billed on Ground-Truth July CI)

| Grid | Forecast (48h MAE / MAPE) | Model 10 (3s) CO2 / QoS / Score | Carbon-Aware EASY CO2 / QoS / Score | K8s-ST CO2 / QoS / Score |
| :--- | :--- | :--- | :--- | :--- |
| **IT-NO** | Oracle | -12.00% +/- 0.73 / 0.9501 / **53.51** | -11.74% / 0.9402 / 52.88 | -11.25% / 0.9411 / 52.68 |
| **IT-NO** | GBDT (`24.0g / 10.3%`) | -10.06% +/- 0.36 / 0.9496 / **52.51** | -10.02% / 0.9463 / 52.33 | -9.82% / 0.9364 / 51.73 |
| **IT-NO** | LSTM (`28.0g / 11.5%`) | -8.99% +/- 0.26 / 0.9497 / 51.98 | -9.75% / 0.9447 / **52.11** | -9.35% / 0.9372 / 51.54 |
| **IT-NO** | Persist. 24h (`33.1g / 14.6%`) | -8.25% +/- 1.02 / 0.9502 / **51.63** | -2.66% / 0.9306 / 47.86 | -3.36% / 0.9308 / 48.22 |
| **DE** | Oracle | -14.80% +/- 0.03 / 0.9420 / 54.50 | -15.60% / 0.9347 / **54.54** | -14.73% / 0.9308 / 53.91 |
| **DE** | GBDT (`59.2g / 18.2%`) | -9.24% +/- 0.70 / 0.9491 / **52.08** | -9.54% / 0.9387 / 51.70 | -8.85% / 0.9329 / 51.07 |
| **DE** | LSTM (`56.4g / 17.0%`) | -10.03% +/- 0.32 / 0.9484 / 52.43 | -10.55% / 0.9444 / **52.49** | -9.81% / 0.9353 / 51.67 |
| **DE** | Persist. 24h (`68.1g / 21.0%`) | -8.63% +/- 0.67 / 0.9511 / **51.87** | -7.85% / 0.9475 / 51.30 | -6.27% / 0.9364 / 49.96 |
| **GB** | Oracle | Native: -11.75% / 0.9458 / 53.16<br>ZS (`IT->GB`): -13.05% / 0.9448 / **53.76** | -13.36% / 0.9311 / 53.24 | -12.67% / 0.9314 / 52.91 |
| **GB** | GBDT (`35.8g / 15.8%`) | Native: -7.09% / 0.9475 / 50.92<br>ZS (`IT->GB`): -7.96% / 0.9501 / **51.49** | -8.06% / 0.9460 / 51.33 | -7.86% / 0.9371 / 50.79 |
| **GB** | LSTM (`39.1g / 17.5%`) | Native: -7.37% / 0.9469 / 51.03<br>ZS (`IT->GB`): -8.69% / 0.9490 / **51.80** | -8.03% / 0.9447 / 51.25 | -7.97% / 0.9362 / 50.80 |
| **GB** | Persist. 24h (`41.1g / 18.4%`) | Native: -6.43% / 0.9458 / 50.50<br>ZS (`IT->GB`): -8.32% / 0.9484 / **51.58** | -5.71% / 0.9459 / 50.15 | -4.31% / 0.9341 / 48.86 |
