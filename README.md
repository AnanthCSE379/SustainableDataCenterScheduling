# Sustainable Data Center Scheduling

The scheduler now **chooses a virtual cluster for each arriving job**, rather
than deciding how many jobs to admit each minute. No new training has started.

## How it works

1. A job arrives with its GPU demand and known duration.
2. Three D3QN agents score the virtual clusters. Their standardized Q scores
   are combined into one routing decision.
3. The selected cluster assigns GPU slots in FIFO order. Each assignment
   records the logical node, GPU slot, start and finish. Busy clusters queue
   work; there is no HOLD action, admission quota or minute-by-minute polling.
4. The simulator counts the entire execution, including queued execution tails.
   It calculates the paper's per-job carbon/QoS reward, using trace-based power.
5. All three agents learn from that same decision, with different objective
   preferences and separate networks/replay buffers.

Job duration comes from `run_time` (seconds), not `time_limit` (maximum requested
minutes). Treating recorded duration as known at arrival is an explicit
paper-reference simulation assumption, not a production runtime prediction.
The strict paper observation is arrival time, GPU demand, duration, and idle
GPUs per virtual cluster. It does not include a carbon forecast or future power.

The paper allows different GPU branches of one job to start at different times.
That is implemented literally; it is **not a validated MPI/gang-job execution
model for real M100 deployment**. Missing/zero GPU requests use explicitly
reported allocated-node proxies. See the audit before interpreting results.

## Essential files

```text
data/          Original inputs and prepared tables (Git-ignored)
models/        Power estimates, inference models, checkpoints (Git-ignored)
results/       Logs, caches, metrics, old experiments (Git-ignored)
src/
  data.py         Load jobs, identify power, integrate carbon
  environment.py  Virtual clusters, FIFO execution, node/GPU assignments
  model.py        D3QN, Huber loss, replay and saving/loading
  train.py        Daily-case ensemble co-training, May selection, June evaluation
  evaluate.py     Routing baselines, Q-score ensemble and benchmark reporting
tests/         Numerical, scheduling, learning and resume checks
docs/          Research paper, implementation audit and dataset audit
train.py       Single entry point
config.json    Settings
```

`src/__init__.py` also keeps old saved data importable. Existing datasets,
models and result folders have not been deleted or rewritten.

## Paper alignment and remaining differences

Read [the implementation audit](docs/paper_implementation_audit.md). It maps
the equations and Algorithm 1 to the implementation, lists remaining
differences with justifications, and records empirical evidence.

Defaults: eight logical VCs, gamma 0.99 **per job**, paper network/Adam settings,
epsilon 0.4 to 0.1 with factor 0.995 **per completed daily case**, multiplicative
carbon/QoS reward, per-agent minibatch reward Z-scores, standardized ensemble
Q-scores, and the target-update convention printed in Algorithm 1. Huber loss
and identified trace/estimated power are retained intentionally.

The default budget is now **800 complete daily cases per phase/seed**, not
300,000 admission decisions. This follows the paper's case-pass convention but
is not a claim that 800 is sufficient for M100; its heavier example uses 1,800.
It can take much longer than the old decision budget. `--steps N` explicitly
switches to a bounded decision budget for a diagnostic run.

Selection uses eligible May 1-21 cases and May 22-26 validation cases. Final
training uses all eligible May cases. Entire days without guaranteed complete
tails are excluded and listed; individual jobs are never dropped to improve a
comparison. June remains outside fitting and model selection.

Power/emissions remain **provisional** because node power is not isolated
per-job power, among other limitations. The synthetic VC carbon multipliers
are modeling assumptions, not measured differences between physical M100 nodes.

## Verification and commands

Use the working Python 3.12 interpreter:

```bash
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -m pytest -q
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 train.py --help
```

The opt-in real-May diagnostic only simulates schedules; it does not fit or train:

```bash
PYTHONPATH=. /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -B tests/verify_vc.py
```

It reads existing local job/power fixtures and replaces their cached carbon with
the current five-minute CSV. Evidence is saved under
`results/vc-implementation-verification/`. Normal preparation uses a new cache
version that fingerprints both job tables and carbon. Old caches are preserved.

Future VC training requires a **new run ID** (default `may-vc-v1`). The old
admission-model checkpoints cannot resume as routing models; their state,
action and reward meanings differ. New ensemble checkpoints are atomic and
omit immutable datasets. Small inference-only exports omit replay/optimizers.

The completed October 18 experiment used the old admission design. Its results
do not establish the performance of this implementation. No new June evaluation
or production training was performed during this change.
