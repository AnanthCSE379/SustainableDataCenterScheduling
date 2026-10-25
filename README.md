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

## Only the essentials

```text
train.py          Training launcher; this is the only training entry point
eda.py            Optional time-series plots; does not train
config.json       Experiment settings
requirements.txt  Runtime/test dependencies
pyproject.toml    Test and formatting settings

src/
  data.py         Read jobs/carbon; integrate energy; estimate missing power
  environment.py  Arrival -> VC -> FIFO GPU reservations and accounting
  rewards.py      Business utility, fixed scale and reward shaping
  model.py        D3QN network, replay buffer, learning and saving/loading
  train.py        Three-agent training, May selection and frozen evaluation
  evaluate.py     Heuristics, ensemble action selection and result comparisons
  __init__.py     Import compatibility needed by existing cached data

tests/
  helpers.py           Shared tiny synthetic fixtures
  test_data.py         Data preparation, integration and cache compatibility
  test_environment.py  Routing, resource conservation and observation layout
  test_rewards.py      Carbon/QoS utility, service guards and shaping
  test_model.py        D3QN math, learning, checkpoints and inference
  test_training.py     Pipeline, May-only selection, safety gates and resume
  test_eda.py          Correct time-series plots and missing-data handling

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
There is no backend/frontend or separate collection of training/audit launchers.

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

From this folder, using the working Python 3.12 interpreter:

```bash
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -B -m pytest -q
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -B train.py --help
```

The focused suite currently passes **100 checks**, including a reverse-order run.

Optional carbon plot, without training:

```bash
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -B eda.py --only carbon
```

Do not resume an old experiment under changed source/settings. Any future
training needs an explicitly chosen fresh run ID and a bounded May check first.

## Where did the old files go?

Superseded diagnostic scripts, old test layouts and historical reports were
removed from the active tree. Exact pre-cleanup copies are recoverable from:

`results/archive/structure-cleanup-20261025.tar.gz`

Existing datasets, model files, logs and experiment results were not deleted or
moved. The archive is historical reference, not another supported entry point.
