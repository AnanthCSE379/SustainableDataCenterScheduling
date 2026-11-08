# Sustainable Data Center Scheduling

A reinforcement-learning experiment that assigns each arriving job to a virtual
cluster, aiming to reduce carbon cost while protecting service quality.

**Training is paused.** The current implementation is `paper-vc-v4`; its reward
and scheduling checks pass, but useful real-workload RL improvement is not yet
established. Do not mistake old saved models for verified current results.

## Start here

1. Read this page for the project layout.
2. Read [the code guide](docs/code_guide.md) for variables, units and schemas.
3. Read [the reward explanation](docs/reward.md) for the objective and shaping.
4. Read [the data notes](docs/data.md) for provenance and limitations.

For independent offline study, use the detailed [study guide](docs/study_guide.md)
and its PDF at `output/pdf/codebase-study-guide.pdf`. It includes a bottom-up
reading order, worked examples, safe-edit recipes, schema/function references,
and the Streamlit design as of its October 29 snapshot. The inspector is now
implemented; use the current instructions below and in the code guide for it.
PDF rebuilding instructions are included in the guide; no AI service is required.

When reading the source, start with the `# CORE:` sections. Follow `step()` in
`src/environment.py`, the shared action loop in `src/train.py`, and `learn()`
in `src/model.py`. The `# SETUP:` sections build the inputs. You can skip
`# MISCELLANEOUS:` sections on a first pass through the algorithm.

## Only the essentials

```text
train.py          Training launcher; this is the only training entry point
eda.py            Optional time-series plots; does not train
dashboard.py      Read-only Streamlit training/queue inspector
config.json       Experiment settings
Makefile          Install, format, lint, and test commands
requirements.txt  Runtime, test, and code-quality dependencies
pyproject.toml    Test and formatting settings

src/
  data.py         Read jobs/carbon; integrate energy; estimate missing power
  environment.py  Arrival -> VC -> FIFO GPU reservations and accounting
  rewards.py      Business utility, fixed scale and reward shaping
  model.py        D3QN network, replay buffer, learning and saving/loading
  train.py        Three-agent training, May selection and frozen evaluation
  evaluate.py     Heuristics, ensemble action selection and result comparisons
  inspection.py   Compact action recording, queue playback, and May diagnostic
  __init__.py     Import compatibility needed by existing cached data

tests/
  helpers.py           Shared tiny synthetic fixtures
  test_data.py         Data preparation, integration and cache compatibility
  test_environment.py  Routing, resource conservation and observation layout
  test_rewards.py      Carbon/QoS utility, service guards and shaping
  test_model.py        D3QN math, learning, checkpoints and inference
  test_training.py     Pipeline, May-only selection, safety gates and resume
  test_eda.py          Correct time-series plots and missing-data handling
  test_inspection.py   Playback, exact rewards, resume, and read-only UI

docs/
  paper.pdf       Reference research paper
  code_guide.md   Detailed code/schema reference
  reward.md       Current reward design and evidence
  data.md         Dataset coverage, provenance and caveats

data/             Local input tables and carbon data — Git-ignored
models/           Local predictors/weights/checkpoints — Git-ignored
results/          Generated logs, plots, metrics and historical evidence — Git-ignored
```

Maintained code is in `src/`, not in model exports or historical result folders.
There is no separate backend/frontend service tree. The dashboard is a local
inspection interface, not a training launcher.

## Inspect training and scheduling

```bash
make install
make dashboard
```

Open `http://127.0.0.1:8501`. Select a run, phase, seed, and episode, then use
**Next**, **Previous**, the action slider, or direct action entry. Action 0 is the
initial state. All eight VC cards, queue tables, reservation timelines, action
histograms, and cumulative rewards reflect the chosen action. Switch between
the assignment instant and the next arrival/final drain to see time advancing.

The ready-to-use `dashboard-may-demo` trace contains all **2,763 actions** from
May 1 using earliest-finish. It is a heuristic diagnostic, **not trained-model
performance**. Recreate once on a new checkout with `make inspect-demo`; this
may prepare/fill missing-power estimates if caches are absent, but never trains
RL or evaluates June. A completed diagnostic is reused, not overwritten.

Future fresh training runs automatically record every action to
`results/RUN_ID/inspection.sqlite`. The dashboard cannot start/resume/stop
training. Old runs have summaries only: missing action histories and exact
returns are explicitly unavailable. Source changes mean old training runs must
not be resumed by rewriting their saved fingerprints.

Learning reward, business utility, and provisional carbon are labeled separately.
Three agents share one schedule but receive different rewards. Tables are paged,
and timelines group identical branch start/end times for the current table page;
exact node/GPU reservations are separately inspectable.

The final real-case measurement used about **3.6 MB**: simulation took **4.46 s**
without recording and **6.75 s** with recording, about **51%** overhead in one
paired timing (not a learner-throughput benchmark). Assignments and all metrics
were identical, with every job accounted for and the final ledger drained.
Its single-day size projection for the configured
3,200 daily episodes is about **19.9 GB** of traces, excluding checkpoints and
temporary-save headroom. See `results/dashboard-may-demo/diagnostic_report.json`.
Every episode is retained; there is no automatic deletion. Plan disk space before
starting a long run.

## What happens to one job?

1. Build an observation from its demand, known runtime, existing reservations
   and the last completed carbon bin.
2. Mask routes that cannot fit it or would avoidably violate service bounds.
3. Choose a VC using the three agents' standardized Q scores.
4. Reserve that VC's GPU slots in FIFO order and account for the entire execution.
5. Record physical carbon/QoS separately from centered/shaped learning feedback.

Actions are VC indices, not minute-by-minute admission quotas. The simulation
explicitly assumes recorded runtimes are known. It follows the paper's separate
GPU-branch starts, not a validated production gang/MPI scheduler.

Selection fits eligible May 1–21 cases and checks May 22–26. Final fitting uses
eligible May cases. Settings are frozen before June evaluation; June has already
been inspected historically and is development data, not an untouched test set.

Power/emissions remain **provisional**. Shared-node attribution, estimated power,
resource proxies and synthetic VC multipliers prevent verified physical-emissions
claims. The service bound of 0.95 is an engineering default, not an M100 SLA.

## Check the project

From this folder, install once using Python 3.12. Dependencies stay in the
Git-ignored `.venv/` folder; no environment activation is needed:

```bash
make install
make format        # Apply Black formatting
make lint          # Check syntax and undefined names with Ruff
make test          # Run tests, without starting production training
make check         # Check formatting, lint, and tests together
```

`make` lists the commands. `make format-check` checks formatting without editing.
To select a particular interpreter, use
`make install PYTHON=/path/to/python3.12`. A different environment location can
be selected with `VENV=/path/to/venv` (use it consistently for every command).
Linting uses the focused rules in `pyproject.toml`, not every optional Ruff rule.

The focused suite currently passes **118 checks**, including recorder-on/off
learner equivalence, interruption recovery, and Streamlit navigation.

Optional carbon plot, without training:

```bash
.venv/bin/python -B eda.py --only carbon
```

Do not resume an old experiment under changed source/settings. Any future
training needs an explicitly chosen fresh run ID and a bounded May check first.

## Where did the old files go?

Superseded diagnostic scripts, old test layouts and historical reports were
removed from the active tree. Exact pre-cleanup copies are recoverable from:

`results/archive/structure-cleanup-20261025.tar.gz`

Existing datasets, model files, logs and experiment results were not deleted or
moved. The archive is historical reference, not another supported entry point.
