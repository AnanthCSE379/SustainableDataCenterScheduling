# Sustainable Data Center Scheduling (EDRL)

Faithful implementation of:

> Y. Wang, W. Sun, P. Ren, and G. Harrison, **"Multi-Objective Low-Carbon Scheduling Method for Data Centers Based on Ensemble Reinforcement Learning,"** *IEEE Transactions on Smart Grid*, vol. 17, no. 1, pp. 297–308, Jan. 2026.

## Paper Fidelity Summary (`edrl-paper-v1`)

| Component | Paper Reference | Implementation |
|---|---|---|
| Workload tuple | Eq. (1): $(J_i^{id}, J_i^{at}, J_i^{gpu}, J_i^L)$ | `src/data.py` (`Job`, `Request`, `Outcome`) |
| Virtual clusters | Eq. (2): $J=8$ VCs, $VC_j^{CI} \sim U[1.0, 1.2]$ | `src/environment.py` (`virtual_topology`) |
| State space | Eq. (3): $[J_i^{at}, J_i^{gpu}, J_i^L, N_t^{VC_1}, \dots, N_t^{VC_J}]$ ($3+J=11$ dims) | `SchedulingEnv.observation()` + static `input_scale` |
| Action space | Eq. (4): capacity-feasible VCs; busy VCs queue in non-preemptive FIFO order | `SchedulingEnv.mask()` & `step()` (no artificial QoS blocking) |
| QoS reward | Eqs. (5)–(7): $J_i^T = \max_k T_{i,k}^{wait} + J_i^L$, $R_i^{QoS}=J_i^L/J_i^T$, $F=1+R_i^{QoS}$ | `src/rewards.py` |
| Carbon reward | Eqs. (8)–(9): $R_i^{CE}=VC_j^{CI}\sum_k \int_{st_k}^{et_k}\Gamma(t)\,dt$ (600 W/GPU), $G=\frac{1}{1+\ln(e+R_i^{CE})}$ | `src/data.py` & `src/rewards.py` |
| Preference scalarization | Eq. (14)–(15): $P_{i,n}=G^{\lambda_{CE,n}} F^{\lambda_{QoS,n}}$ with $\lambda \in \{(1.8,0.2),(1.0,1.0),(0.2,1.8)\}$, running Z-score $Z(P_{i,n})$ | `src/rewards.py` (`scalarize`, `RunningStats`) |
| Base agent (D3QN) | Section III-A & IV-A: 3×128 ReLU trunk, 64–32 Value & Advantage heads, Eq. (11) Double DQN, Eq. (12) Dueling, MSE loss, Adam $\alpha=10^{-4}$, $\gamma=0.99$ | `src/model.py` (`DuelingNetwork`, `D3QN`) |
| Soft target update | Algorithm 1 line 15 (Polyak averaging, $\tau=0.01$): $\hat{\theta} \leftarrow (1-\tau)\hat{\theta} + \tau\theta$ | `src/model.py` (`target.lerp_(online, tau)`) |
| Ensemble voting & $Z(Q)$ | Algorithm 1 lines 5 & 16: per-learner running $(\mu_{Q,n}, \sigma_{Q,n})$ saved into checkpoints & inference exports; $a_i = \arg\max_a W \cdot Z(Q)^T$ | `src/model.py` & `src/evaluate.py` (`combined_q`, `EDRLScheduler`) |
| Exploration | Algorithm 1 line 21: $\epsilon$ decays multiplicatively $0.4 \to 0.1$ with $\epsilon_{decay}=0.995$ per iteration | `D3QN.epsilon` & `end_episode()` |

## Repository Layout

```text
train.py           CLI launcher for Algorithm 1 EDRL training
schedule.py        Post-training scheduling CLI: load a trained model, schedule any day, build Pareto front & plots
config.json        Paper hyperparameters and experiment configuration
eda.py             Standalone descriptive time-series EDA
dashboard.py       Read-only Streamlit inspection UI
Makefile           Convenience targets (install, test, train-smoke, dashboard)

src/
  data.py          Job loading (Eq. 1) and exact piecewise carbon integration (Eq. 8) with tail wrapping
  rewards.py       Exact Eqs. (5)-(9), (13)-(15) and Welford RunningStats
  environment.py   Arrival-driven multi-VC FIFO GPU simulator (Eqs. 2-4) with schedule verifier
  model.py         D3QN base agent, SharedReplayBuffer, RunningStats, InferenceAgent
  evaluate.py      combined_q, EDRLScheduler, baselines, Pareto front, and paper Figs. 4-6 plotting
  train.py         Algorithm 1 co-training loop, checkpoint/resume, and end-of-run evaluation
  inspection.py    Optional SQLite per-action trace recorder for dashboard playback

tests/             Unit and integration tests (compatible with both pytest and unittest)
docs/paper.pdf     Reference paper
```

## Quick Start

### 1. Train the EDRL Ensemble (Algorithm 1)

```bash
# Fast smoke run (20 iterations)
python3 train.py --day 2021-06-16 --smoke --run-id smoke_june16

# Full paper case study (800 iterations, matching Section IV-B)
python3 train.py --day 2021-06-16 --iterations 800 --run-id case_june16

# Resume an interrupted run
python3 train.py --day 2021-06-16 --iterations 800 --run-id case_june16 --resume
```

Training automatically exports:
- `results/<run_id>/final_model.pt` (and `models/trained/<run_id>/final_model.pt`)
- `results/<run_id>/convergence.png` (Fig. 4)
- `results/<run_id>/schedule_comparison.png` (Fig. 5)
- `results/<run_id>/pareto_front.png` (Fig. 6)
- `results/<run_id>/schedule_qos_focused.csv` & `schedule_carbon_focused.csv`
- `results/<run_id>/evaluation_report.json`

### 2. Schedule Jobs Using a Trained Model (`schedule.py`)

```bash
# Generate full Pareto front + QoS/Carbon schedules + Fig. 5 & 6 plots:
python3 schedule.py --model results/case_june16/final_model.pt --day 2021-06-16 --pareto

# Schedule with specific ensemble weights W = (w_Carbon, w_Balanced, w_QoS):
python3 schedule.py --model results/case_june16/final_model.pt --day 2021-06-16 --weights 0.8 0.1 0.1
```

Or use `EDRLScheduler` directly in Python:

```python
from src.evaluate import EDRLScheduler

scheduler = EDRLScheduler.load("results/case_june16/final_model.pt")
result = scheduler.schedule_day(env, weights=(0.7, 0.2, 0.1))
print(result["metrics"])
```

### 3. Run Tests

```bash
# With pytest (inside .venv):
make test

# Or with stdlib unittest:
python3 -m unittest discover -s tests -p "test_[!e]*.py" -v
```
