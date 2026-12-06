# Sustainable Data Center Scheduling

GPU job scheduling for data centers using Ensemble Reinforcement Learning (D3QN) to lower carbon emissions while keeping job wait times (QoS) low.

The base model comes from:

> Y. Wang, W. Sun, P. Ren, and G. Harrison, *"Multi-Objective Low-Carbon Scheduling Method for Data Centers Based on Ensemble Reinforcement Learning,"* IEEE Transactions on Smart Grid, vol. 17, no. 1, pp. 297-308, Jan. 2026.

On top of the base setup, this repo adds stabilized training (Huber loss, LayerNorm, cosine LR decay), single-step job deferral with interval-gap packing, congestion-adjusted job-window carbon forecasts, signed per-VC wait features, energy-weighted carbon rewards, job-size adaptive ensemble weighting `W(s)`, toggleable per-VC EASY-Backfill, and multi-grid evaluation (`IT-NO`, `DE`, `GB`).

## How It Works

- **Cluster model:** The Marconi100 GPU cluster is split into 8 virtual clusters (VCs) with carbon multipliers in `[1.0, 1.2]`. Jobs inside each VC run in non-preemptive FIFO order by default, or synchronized per-VC EASY-Backfill when `--vc-backfill` is enabled.
- **Agents:** Three D3QN agents train together on a shared replay buffer with Carbon vs. QoS preferences `(1.8, 0.2)`, `(1.0, 1.0)`, and `(0.2, 1.8)`. At inference, their Z-normalized Q-values are combined with weights `W = (w_CE, w_bal, w_QoS)`.
- **Adaptive weighting `W(s)`:** At inference (no retraining), jobs with `GPU-hours >= 16` use the June-frozen carbon-focused weights and smaller jobs use the June-frozen QoS-focused weights.
- **Actions:** Pick one of the 8 VCs for immediate placement, or pick a single-step `DEFER` horizon (`1h..48h`) to reserve clean future GPU slots while leaving earlier gaps open for shorter jobs. Jobs shorter than `--min-defer-runtime` (`300s` in the 24h/48h runs) cannot be deferred.
- **State modes (`--state-mode`):**
  - `paper` (11 dims): arrival time, GPU demand, runtime, and idle GPUs on each VC.
  - `paper_ci` (12 dims): adds current grid carbon intensity.
  - `paper_ci_forecast` (`12 + H` dims): adds point-in-time relative carbon deltas at each defer horizon.
  - `paper_ci_window_forecast` (`12 + H` dims): uses average carbon intensity over `[t, t + L]` and shifted windows `[t + h, t + h + L]`.
  - `paper_ci_window_forecast_occ` (`12 + 3H` dims): adds future cluster-wide and clean-VC booked occupancy fractions in `[0, 1]` at each defer horizon.
  - `paper_ci_window_effective` (`12 + H` dims): folds future occupancy into one effective score per horizon: `delta_eff = delta_win + 0.20 * ((cluster_occ + clean_occ) / 2)^2`.
  - `paper_ci_window_effective_wait` (`12 + H` dims, Model 12): keeps the 19-dim shape and replaces per-VC idle GPUs with signed per-VC load in `[-1, 1]` (`+idle/cap` if immediate, `-wait/(wait + runtime)` if queued, `-1` if capacity is too small).
- **Reward modes (`--reward-mode`):**
  - `paper`: multiplicative log-carbon and QoS reward from the paper.
  - `additive_relative`: linear sum of relative carbon saving `clip(1 - actual/ref, -1, 1)` and QoS `runtime / (runtime + wait)`.
  - `additive_energy_weighted`: scales the relative carbon saving by `ln(1 + GPU-hours)` so heavier jobs carry more carbon weight.

## Project Layout

```text
train.py              Training CLI (supports --background, --resume, --carbon-file, --vc-backfill)
schedule.py           Evaluate trained models on single days or val/test splits
config.json           Default multi-day split and training settings
dashboard.py          Local Streamlit viewer for schedules and traces
eda.py                Dataset exploratory analysis
Makefile              Shortcuts for install, tests, training, and evaluation

src/
  data.py             Marconi100 job loader and piecewise carbon integration
  environment.py      Multi-VC GPU simulator, interval-gap deferrals, per-VC backfill, checks
  rewards.py          QoS/carbon rewards, scalarization, running stats
  model.py            D3QN, batched ensemble networks, shared replay buffer
  evaluate.py         Baselines (FIFO, SJF, EASY, Carbon-Aware EASY), Pareto sweeps, plots
  train.py            Main training loop, checkpointing, validation
  inspection.py       Optional SQLite step trace recorder for the dashboard

scripts/
  carbon_emissions_data_extraction.py     Download historical actual CI (Electricity Maps v5)
  carbon_forecasts_past_extraction.py     Download historical past forecasts (Electricity Maps v5)
  run_multiseed_exp8.py                   Train and evaluate Model 12 + W(s) across multiple seeds
  eval_custom_grid.py                     Freeze June weights and test 28 July days on any grid
  eval_zero_shot_transfer.py              Zero-shot IT-NO -> DE and GB transfer benchmark
  eval_carbon_easy.py                     June sweep and 28-day July test for Carbon-Aware EASY
  eval_vc_backfill.py                     Compare per-VC EASY-Backfill vs per-VC FIFO on Model 12
  eval_28day_baselines.py                 Run 28-day July SJF and EASY-Backfill baselines
  compare_28day.py                        Print 28-day July comparison table from saved results
  comparison_plots.py                     Generate multi-model comparison plots

tests/                Unit and integration tests
docs/                 Reference paper (paper.pdf) and comparison PDF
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

Place the Marconi100 job parquet files under `data/processed/` and the grid carbon CSV under `data/external/` (default `data/external/carbon_emissions_data_15m.csv` for `IT-NO`, plus optional `carbon_emissions_DE_5m.csv` and `carbon_emissions_GB_5m.csv`).

To download another grid zone from Electricity Maps API v5:

```bash
# Historical actual carbon intensity (5-minute granularity)
python3 scripts/carbon_emissions_data_extraction.py \
  --zone GB --granularity 5_minutes \
  --token "<YOUR_TOKEN>" \
  --output data/external/carbon_emissions_GB_5m.csv

# Historical past forecasts (within Electricity Maps 365-day retention window)
python3 scripts/carbon_forecasts_past_extraction.py \
  --zone IT-NO --start 2026-06-01T00:00:00Z --end 2026-06-30T23:00:00Z \
  --horizon-hours 72 --granularity hourly --token "<YOUR_TOKEN>" --resume
```

## Usage

### 1. Train

The `--split-preset may15_jun10` split trains on 27 days (`2021-05-15` to `2021-06-10`), validates and freezes ensemble weights on 8 stratified June days (`Jun 17-29`), and leaves all 28 July test days (`2021-07-02` to `2021-07-29`) untouched.

```bash
# Quick 20-iteration sanity check
make train-smoke

# Train Model 12 (48h effective-wait, 700 iters, default IT-NO grid)
make train-model12

# Train Model 12 on a custom grid (e.g. Germany or UK)
make train-model12 RUN_ID=exp8_effective_wait_48h_DE \
  CARBON_FILE=data/external/carbon_emissions_DE_5m.csv

# Train Model 12 with per-VC EASY-Backfill enabled
make train-model12 RUN_ID=exp8_vc_backfill VC_BACKFILL=1

# Run multi-seed reproducibility study (extra seeds 1,2,3,4)
make multiseed-exp8 SEEDS=1,2,3,4
```

Outputs are saved under `results/<run_id>/` (`best_model.pt`, `final_model.pt`, `checkpoint.pt`, `convergence.png`, `pareto_front_val.png`, `frozen_validation.json`, and `evaluation_report.json`).

### 2. Evaluate

```bash
# Print 28-day July comparison table from saved IT-NO results
make compare-28d

# Freeze June weights and evaluate a custom-grid run on 28 unseen July days
make eval-custom-grid RUN_ID=exp8_effective_wait_48h_DE

# Run zero-shot IT-NO -> DE and GB transfer benchmark
make eval-transfer

# Sweep Carbon-Aware EASY on June val and test on 28 unseen July days
make eval-carbon-easy

# Compare per-VC EASY-Backfill vs per-VC FIFO on Model 12
make eval-vc-backfill
```

### 3. Tests and Dashboard

```bash
make test
make check
make dashboard
```

## Results (28-Day Unseen July, 259,091 Jobs)

All models and heuristics were selected strictly on June validation and evaluated once on `2021-07-02` through `2021-07-29`.

### Italy (`IT-NO`) Main Comparison

| Policy | CO2 (kg) | vs FIFO | vs EASY | Spatial CF | Temporal CI | Pooled QoS | Mean Wait | P95 Wait |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Historical Log | 247,357 | -1.41% | -1.53% | - | - | 0.3520 | 11.6h | - |
| Earliest-Finish (FIFO) | 250,891 | 0.00% | -0.13% | 0.00% | 0.00% | 0.8528 | 1,510s | 2.5h |
| EASY-Backfill | 251,207 | +0.13% | 0.00% | +0.11% | +0.02% | 0.8999 | 563s | 1.0h |
| SJF (Shortest Job First) | 248,272 | -1.04% | -1.17% | +0.12% | -1.16% | 0.9048 | 1,316s | 1.5h |
| Cleanest-Idle | 247,446 | -1.37% | -1.50% | -1.41% | +0.04% | 0.8546 | 1,523s | 2.6h |
| Lowest-Carbon (greedy VC) | 224,431 | -10.55% | -10.66% | -8.65% | -2.08% | 0.1412 | 46.1h | 149.6h |
| Carbon-Aware EASY (`t=16, c=48`) | 221,447 | -11.74% | -11.85% | -2.90% | -9.08% | 0.9402 | 3,707s | 0.9h |
| Paper Baseline `v2` (balanced) | 248,382 | -1.00% | -1.12% | - | - | 0.9058 | 2,400s | - |
| `e6_1500` (24h, carbon-focused) | 228,468 | -8.94% | -9.05% | - | - | 0.9083 | 4,680s | - |
| Model 12 + `W(s)` (5-seed mean +/- std) | 223,684 +/- 695 | -10.84% +/- 0.28% | -10.96% +/- 0.28% | -5.55% | -5.50% | 0.9424 +/- 0.0045 | 4,532s | 3.0h |
| Model 12 + `W(s)` (Seed 0, VC FIFO) | 223,264 | -11.01% | -11.12% | -5.58% | -5.63% | 0.9477 | 3,171s | 1.1h |
| Model 12 + `W(s)` (Seed 0, VC Backfill) | 223,474 | -10.93% | -11.04% | -5.44% | -5.69% | 0.9482 | 2,934s | 1.0h |

### Multi-Grid Native vs. Zero-Shot Transfer (`IT-NO`, `DE`, `GB`)

Zero-shot rows evaluate the Italy-trained Seed 0 model and its Italy-frozen June weights directly on Germany (`DE`) and UK (`GB`) with no retraining or target-grid tuning.

| Target Grid | Policy | CO2 (kg) | vs FIFO | Spatial CF | Temporal CI | Pooled QoS | Mean Wait | P95 Wait |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Italy (`IT-NO`) | Model 12 + `W(s)` (Seed 0) | 223,264 | -11.01% | -5.58% | -5.63% | 0.9477 | 3,171s | 1.1h |
| Italy (`IT-NO`) | Carbon-Aware EASY (`t=16, c=48`) | 221,447 | -11.74% | -2.90% | -9.08% | 0.9402 | 3,707s | 0.9h |
| Germany (`DE`) | Model 12 + `W(s)` (DE native) | 358,926 | -13.24% | -4.66% | -9.07% | 0.9414 | 3,406s | 1.5h |
| Germany (`DE`) | Model 12 + `W(s)` (`IT-NO -> DE` zero-shot) | 358,813 | -13.27% | -4.85% | -8.82% | 0.9392 | 5,624s | 1.5h |
| Germany (`DE`) | Carbon-Aware EASY (`t=16, c=48`) | 349,176 | -15.60% | -2.84% | -13.23% | 0.9347 | 3,610s | 1.3h |
| UK (`GB`) | Model 12 + `W(s)` (GB native) | 234,084 | -10.47% | -5.43% | -5.27% | 0.9358 | 4,040s | 3.2h |
| UK (`GB`) | Model 12 + `W(s)` (`IT-NO -> GB` zero-shot) | 231,969 | -11.28% | -5.52% | -6.04% | 0.9438 | 3,022s | 2.4h |
| UK (`GB`) | Carbon-Aware EASY (`t=16, c=48`) | 226,534 | -13.36% | -2.80% | -10.86% | 0.9311 | 3,502s | 1.6h |

### Current Findings and Limitations

- **Reproducibility and transfer:** Model 12 + `W(s)` is tight across 5 seeds (`-10.84% +/- 0.28%` vs FIFO, `0.9424` QoS) and transfers zero-shot from Italy to Germany (`-13.27%` vs `-13.24%` native) and UK (`-11.28%` vs `-10.47%` native).
- **Spatial vs. temporal gap vs. Carbon-Aware EASY:** Model 12 achieves roughly `2x` better spatial VC routing (`-5.5%` vs `-2.9%`) and higher QoS (`0.948` vs `0.940` on IT-NO), but under oracle 48h CI lookahead the simple Carbon-Aware EASY heuristic captures more temporal shifting (`-9.1%` vs `-5.6%` on IT-NO) and currently leads on total CO2 across all three grids.
