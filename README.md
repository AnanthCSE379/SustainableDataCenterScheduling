# Sustainable Data Center Scheduling

GPU job scheduling for data centers using Ensemble Reinforcement Learning (D3QN) to lower carbon emissions while keeping job wait times (QoS) low.

The base model comes from:

> Y. Wang, W. Sun, P. Ren, and G. Harrison, *"Multi-Objective Low-Carbon Scheduling Method for Data Centers Based on Ensemble Reinforcement Learning,"* IEEE Transactions on Smart Grid, vol. 17, no. 1, pp. 297–308, Jan. 2026.

On top of the base setup, this repo adds stabilized training (Huber loss + LayerNorm), single-step job deferral with interval-gap packing, grid carbon forecast features (point-in-time and full job-window averages), and linear relative carbon rewards.

## How It Works

- **Cluster model:** The Marconi100 GPU cluster is split into 8 virtual clusters (VCs) with different carbon multipliers in `[1.0, 1.2]`. Jobs inside each VC run in non-preemptive FIFO order.
- **Agents:** Three D3QN agents train together on a shared replay buffer with different Carbon vs. QoS preferences: `(1.8, 0.2)`, `(1.0, 1.0)`, and `(0.2, 1.8)`. At inference, their Z-normalized Q-values are combined with weights `W = (w_CE, w_bal, w_QoS)`.
- **Actions:** Pick one of the 8 VCs for immediate placement, or (when enabled) pick a single-step `DEFER` horizon (for example `15m, 1h, 3h, 6h, 12h, 24h`) to reserve clean future GPU slots while leaving earlier gaps open for shorter jobs.
- **State modes (`--state-mode`):**
  - `paper` (11 dims): arrival time, GPU demand, runtime, and idle GPUs on each VC.
  - `paper_ci` (12 dims): adds current grid carbon intensity.
  - `paper_ci_forecast` (`12 + H` dims): adds point-in-time relative carbon deltas at each defer horizon.
  - `paper_ci_window_forecast` (`12 + H` dims): replaces point snapshots with average carbon intensity over the job's actual runtime window `[t, t + L]` and shifted windows `[t + h, t + h + L]`.
- **Reward modes (`--reward-mode`):**
  - `paper`: multiplicative log-carbon and QoS reward from the paper.
  - `additive_relative`: linear combination of relative carbon saving `clip(1 - actual/ref, -1, 1)` and QoS `runtime / (runtime + wait)`.

## Project Layout

```text
train.py              Training CLI (supports --background and --resume)
schedule.py           Evaluate trained models on single days or val/test splits
config.json           Default multi-day split and training settings
dashboard.py          Local Streamlit viewer for schedules and traces
eda.py                Dataset exploratory analysis
Makefile              Common shortcuts for install, tests, training, and evaluation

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

Make sure the Marconi100 job files and carbon intensity CSVs (for example `data/external/carbon_emissions_data_15m.csv` for `IT-NO`, or `data/external/carbon_emissions_DE_5m.csv` for `DE`) are placed under `data/`.

To fetch another grid zone from Electricity Maps API v5:

```bash
python3 scripts/carbon_emissions_data_extraction.py --zone DE --granularity 5_minutes \
  --output data/external/carbon_emissions_DE_5m.csv
```

## Usage

### 1. Train

The default split in `config.json` trains on May (`2021-05-02` to `2021-05-31`), validates and freezes ensemble weights on June, and tests on July.

```bash
# Quick 20-iteration sanity check
make train-smoke

# Stabilized paper baseline (no defer)
make train-baseline

# Additive relative reward + 6h point-CI forecast + unmasked defer
make train-defer-6h

# Additive relative reward + 24h job-window CI forecast + unmasked defer
make train-defer-24h
```

Or run `train.py` directly with custom flags:

```bash
python3 train.py \
  --run-id exp3_window24h_alldefer \
  --state-mode paper_ci_window_forecast \
  --reward-mode additive_relative \
  --defer-horizons 900,3600,10800,21600,43200,86400 \
  --max-total-defer 86400 \
  --min-defer-runtime 0 \
  --iterations 1500 \
  --device cpu

# Resume an interrupted run
python3 train.py --run-id exp3_window24h_alldefer --resume

# Run in the background (logs to results/<run_id>/training.log)
python3 train.py --background --run-id my_run --iterations 1500 --device cpu
```

Outputs are saved to `results/<run_id>/` (`best_model.pt`, `final_model.pt`, `checkpoint.pt`, `convergence.png`, `pareto_front_val.png`, `frozen_validation.json`, and `evaluation_report.json`).

### 2. Evaluate and Schedule

```bash
# Freeze ensemble weights on the June validation split
make eval-val MODEL=results/exp2_additive_forecast_alldefer/best_model.pt

# Run one-shot evaluation on the July test split using frozen June weights
make eval-test MODEL=results/exp2_additive_forecast_alldefer/best_model.pt

# Schedule a single day with explicit weights (w_CE, w_bal, w_QoS)
python3 schedule.py --model results/exp2_additive_forecast_alldefer/best_model.pt \
  --day 2021-07-08 --weights 0.6 0.2 0.2

# Sweep the full Pareto front for a single day
python3 schedule.py --model results/exp2_additive_forecast_alldefer/best_model.pt \
  --day 2021-06-29 --pareto
```

### 3. Tests and Dashboard

```bash
# Run tests
make test

# Check formatting and lint
make check

# Open the local Streamlit dashboard
make dashboard
```

## Main Results (28-Day Unseen July, 259,091 Jobs, Italy IT-NO)

All RL models below were trained on May only, with weights frozen on June validation and evaluated on `2021-07-02` through `2021-07-29`.

| Policy | CO₂ (kg) | vs FIFO | vs Cleanest-Idle | Pooled QoS | Mean Wait | P99 Wait |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Historical Log | 247,357 | -1.41% | -0.04% | 0.3520 | 11.6h | 95.8h |
| Earliest-Finish (FIFO) | 250,891 | 0.00% | +1.39% | 0.8528 | 25m | 7.2h |
| Cleanest-Idle | 247,446 | -1.37% | 0.00% | 0.8546 | 25m | 7.1h |
| Lowest-Carbon (greedy VC) | 224,431 | -10.55% | -9.30% | 0.1412 | 46.1h | 181.7h |
| Paper Baseline `v2` (balanced) | 248,382 | -1.00% | +0.38% | 0.9058 | 40m | 16.1h |
| `e2_0` (6h defer, balanced) | 245,298 | -2.23% | -0.87% | 0.8856 | 1.3h | 26.6h |
| `e2_0` (6h defer, carbon-focused) | 235,981 | -5.94% | -4.63% | 0.7838 | 3.1h | 51.1h |
| `e3` (24h window-CI, static carbon-focused) | 240,414 | -4.18% | -2.84% | 0.7866 | 1.8h | 23.7h |
| `e3` + state-dependent weights (`>= 4 GPUh`) | 233,260 | -7.03% | -5.73% | 0.8938 | 1.0h | 24.0h |
