# Sustainable Data Center Scheduling

GPU job scheduling for data centers using Ensemble Reinforcement Learning (D3QN) to lower carbon emissions while keeping job wait times (QoS) low.

The base model comes from:

> Y. Wang, W. Sun, P. Ren, and G. Harrison, *"Multi-Objective Low-Carbon Scheduling Method for Data Centers Based on Ensemble Reinforcement Learning,"* IEEE Transactions on Smart Grid, vol. 17, no. 1, pp. 297-308, Jan. 2026.

On top of the base setup, this repo adds stabilized training (Huber loss, LayerNorm, cosine LR decay), single-step job deferral with interval-gap packing, congestion-adjusted job-window carbon forecasts, and energy-weighted carbon rewards.

## How It Works

- **Cluster model:** The Marconi100 GPU cluster is split into 8 virtual clusters (VCs) with different carbon multipliers in `[1.0, 1.2]`. Jobs inside each VC run in non-preemptive FIFO order.
- **Agents:** Three D3QN agents train together on a shared replay buffer with different Carbon vs. QoS preferences: `(1.8, 0.2)`, `(1.0, 1.0)`, and `(0.2, 1.8)`. At inference, their Z-normalized Q-values are combined with weights `W = (w_CE, w_bal, w_QoS)`.
- **Actions:** Pick one of the 8 VCs for immediate placement, or (when enabled) pick a single-step `DEFER` horizon (for example `1h..24h` or `1h..48h`) to reserve clean future GPU slots while leaving earlier gaps open for shorter jobs. Short jobs below `--min-defer-runtime` (default `300s` in the 24h/48h runs) cannot be deferred.
- **State modes (`--state-mode`):**
  - `paper` (11 dims): arrival time, GPU demand, runtime, and idle GPUs on each VC.
  - `paper_ci` (12 dims): adds current grid carbon intensity.
  - `paper_ci_forecast` (`12 + H` dims): adds point-in-time relative carbon deltas at each defer horizon.
  - `paper_ci_window_forecast` (`12 + H` dims): uses average carbon intensity over the job's runtime window `[t, t + L]` and shifted windows `[t + h, t + h + L]`.
  - `paper_ci_window_forecast_occ` (`12 + 3H` dims): adds future cluster-wide and clean-VC booked occupancy fractions in `[0, 1]` at each defer horizon `t + h`.
  - `paper_ci_window_effective` (`12 + H` dims): folds future occupancy into one effective score per horizon: `delta_eff = delta_win + 0.20 * ((cluster_occ + clean_occ) / 2)^2`.
- **Reward modes (`--reward-mode`):**
  - `paper`: multiplicative log-carbon and QoS reward from the paper.
  - `additive_relative`: linear sum of relative carbon saving `clip(1 - actual/ref, -1, 1)` and QoS `runtime / (runtime + wait)`.
  - `additive_energy_weighted`: multiplies the relative carbon saving by `ln(1 + GPU-hours)` so heavier jobs carry more carbon weight than tiny short jobs.

## Project Layout

```text
train.py              Training CLI (supports --background and --resume)
schedule.py           Evaluate trained models on single days or val/test splits
config.json           Default multi-day split and training settings
dashboard.py          Local Streamlit viewer for schedules and traces
eda.py                Dataset exploratory analysis
Makefile              Shortcuts for install, tests, training, and evaluation

src/
  data.py             Marconi100 job loader and piecewise carbon integration
  environment.py      Multi-VC GPU simulator, interval-gap deferrals, schedule checks
  rewards.py          QoS/carbon rewards, scalarization, running stats
  model.py            D3QN, batched ensemble networks, shared replay buffer
  evaluate.py         Baselines, Pareto sweeps, operating-point selection, plots
  train.py            Main training loop, checkpointing, validation
  inspection.py       Optional SQLite step trace recorder for the dashboard

scripts/              Carbon data extraction and analysis/plotting scripts
tests/                Unit and integration tests
docs/                 Reference paper (paper.pdf) and notes
data/                 Job logs and external carbon intensity CSVs
results/              Saved runs, checkpoints, reports, and plots
```

## Setup

```bash
# Create .venv and install packages
make install

# Or install directly with pip
python3 -m pip install -r requirements.txt
```

Place the Marconi100 job parquet files under `data/processed/` and the grid carbon CSV under `data/external/` (for example `data/external/carbon_emissions_data_15m.csv` for `IT-NO`, or `data/external/carbon_emissions_DE_5m.csv` for `DE`).

To download another grid zone from Electricity Maps API v5:

```bash
python3 scripts/carbon_emissions_data_extraction.py --zone DE --granularity 5_minutes \
  --output data/external/carbon_emissions_DE_5m.csv
```

## Usage

### 1. Train

The default split in `config.json` trains on May (`2021-05-02` to `2021-05-31`), validates and freezes ensemble weights on June, and tests on July. The `--split-preset may15_jun10` split trains on 27 days (`2021-05-15` to `2021-06-10`), validates on 8 stratified June days (`Jun 17-29`), and leaves July untouched.

```bash
# Quick 20-iteration sanity check
make train-smoke

# Stabilized paper baseline (no defer)
make train-baseline

# 6h point-CI forecast + additive reward + defer
make train-defer-6h

# 24h effective window forecast + energy-weighted reward (May 15-Jun 10, 1500 iters)
make train-defer-24h

# 48h effective window forecast + energy-weighted reward (May 15-Jun 10, 600 iters)
make train-defer-48h
```

Or run `train.py` directly with custom flags:

```bash
python3 train.py \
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
  --device cpu

# Resume an interrupted run
python3 train.py --run-id exp7_effective_energy_48h --resume

# Run in the background (logs to results/<run_id>/training.log)
python3 train.py --background --run-id my_run --iterations 600 --device cpu
```

Outputs are saved under `results/<run_id>/` (`best_model.pt`, `final_model.pt`, `checkpoint.pt`, `convergence.png`, `pareto_front_val.png`, `frozen_validation.json`, and `evaluation_report.json`).

### 2. Evaluate and Schedule

```bash
# Freeze ensemble weights on the June validation split
make eval-val MODEL=results/exp7_effective_energy_48h/best_model.pt

# Evaluate on the July test split using frozen June weights
make eval-test MODEL=results/exp7_effective_energy_48h/best_model.pt

# Schedule a single day with explicit weights (w_CE, w_bal, w_QoS)
python3 schedule.py --model results/exp7_effective_energy_48h/best_model.pt \
  --day 2021-07-08 --weights 0.5 0.3 0.2

# Sweep the full Pareto front for a single day
python3 schedule.py --model results/exp7_effective_energy_48h/best_model.pt \
  --day 2021-06-29 --pareto
# Run 28-day July SJF and EASY-Backfill baselines (saved once into results/full_july_28day_benchmark.json)
make eval-baselines-28d

# Print instant 28-day comparison table from saved results
make compare-28d

# Evaluate a new trained model on all 28 July days and append to the comparison table
python3 scripts/compare_28day.py --eval-model results/exp7_effective_energy_48h/best_model.pt --prefix exp7_check
```

### 3. Tests and Dashboard

```bash
# Run unit tests
make test

# Check formatting, lint, and tests
make check

# Open the local Streamlit dashboard
make dashboard
```

## Main Results (28-Day Unseen July, 259,091 Jobs, Italy IT-NO)

All RL models were evaluated once on `2021-07-02` through `2021-07-29` using weights frozen strictly on June validation (`v2`, `e2_0`, `e3` trained on May; `e6_1500` and `e7_48h` trained on `May 15-Jun 10`).

| Policy | CO2 (kg) | vs FIFO | vs Cleanest-Idle | Pooled QoS | Mean Wait | P99 Wait |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Historical Log | 247,357 | -1.41% | -0.04% | 0.3520 | 11.6h | 95.8h |
| Earliest-Finish (FIFO) | 250,891 | 0.00% | +1.39% | 0.8528 | 25m | 7.2h |
| Cleanest-Idle | 247,446 | -1.37% | 0.00% | 0.8546 | 25m | 7.1h |
| SJF (Shortest Job First) | 248,272 | -1.04% | +0.33% | 0.9048 | 22m | 9.1h |
| EASY-Backfill | 251,207 | +0.13% | +1.52% | 0.8999 | 9m | 2.7h |
| Lowest-Carbon (greedy VC) | 224,431 | -10.55% | -9.30% | 0.1412 | 46.1h | 181.7h |
| Paper Baseline `v2` (balanced) | 248,382 | -1.00% | +0.38% | 0.9058 | 40m | 16.1h |
| `e2_0` (6h defer, carbon-focused) | 235,981 | -5.94% | -4.63% | 0.7838 | 3.1h | 51.1h |
| `e6_1500` (24h, `delta_eff` + energy reward, carbon) | 228,468 | -8.94% | -7.67% | 0.9083 | 1.3h | 32.3h |
| `e7_48h` (48h, Iter 300, carbon-focused) | 227,579 | -9.29% | -8.03% | 0.9162 | 50m | 21.5h |
| `e7_48h` (48h, Iter 600, carbon-focused) | 225,979 | -9.93% | -8.68% | 0.9092 | 1.3h | 43.4h |
| `e7_48h` (48h, Iter 600, min-carbon) | 224,959 | -10.34% | -9.09% | 0.8792 | 1.7h | 48.0h |
