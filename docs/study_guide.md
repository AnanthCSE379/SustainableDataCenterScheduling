# Sustainable Data Center Scheduling

## An independent developer's study guide

Code snapshot: 29 October 2026. Current protocol: `paper-vc-v4`.
Audience: the project owner returning to the code without an AI assistant.

This is a textbook for the repository, not a claim that the experiment has
achieved useful scheduling gains. It explains what exists, why it exists, how to
check it, and which ideas remain proposals. The source and tests are the final
authority if you change the code after this snapshot.

> Read slowly, use tiny examples, and keep evidence. You do not need to understand
> all of reinforcement learning before understanding this scheduler. Most of the
> hard correctness questions are about time, resources, units, and comparisons.

# 1. Start here: your route through the project

## 1.1 What this program actually does

The program simulates a stream of jobs. When one job arrives, a policy chooses
one virtual cluster (VC). A deterministic reservation algorithm assigns that
job's GPU branches to slots in that VC. The simulator calculates waiting,
complete execution energy, provisional carbon, and rewards. Three D3QN learners
learn different objective preferences from the same sequence of selected routes.

There is no production connection to MARCONI, no job submission to a real
scheduler, no web frontend currently implemented, and no minute-by-minute HOLD
action. The current action is a zero-based VC index. Choosing a VC is not the
same thing as choosing an arbitrary physical node: slot placement inside that
VC is deterministic.

[[FIGURE:system]]

## 1.2 Implemented, historical, and proposed are different labels

| Label | Meaning in this guide |
|---|---|
| Implemented | Present in the inspected source and current configuration. |
| Historical evidence | A previous report or run; not rerun merely by writing this guide. |
| Verified for this guide | A check actually executed during preparation of this guide. |
| Proposed | An idea or agreed implementation plan that is not in the code yet. |
| Superseded | A previous design that must not be mistaken for the present system. |

Implemented: arrival-driven VC routing, known-length GPU branches, additive
business utility, fixed May carbon scaling, reference centering, reservation
potential shaping, service masks, D3QN, ensemble scores, May fitting, and frozen
June evaluation logic.

Proposed: the Streamlit inspector with complete per-action traces. Neither
`dashboard.py` nor `src/inspection.py` exists at this snapshot. Do not spend time
looking for their implementation. Chapter 16 contains the complete agreed plan.

Superseded: the original minute-level admission action set and initial
300,000-decision budget. The current configuration uses 800 complete daily cases
per training phase/seed. Older result directories may use entirely different
actions, rewards, observations, or protocols.

## 1.3 Bottom-up reading order

Do not start by reading `src/train.py` from top to bottom. It coordinates nearly
everything and is difficult to understand before the pieces it connects.

| Order | Read | What you should understand when finished |
|---|---|---|
| 0 | This guide, Chapters 1-2 | Vocabulary, units, arrays, heaps, and safety. |
| 1 | `src/data.py` | Job records, carbon integration, preparation, and assumptions. |
| 2 | `src/model.py` | A standalone learner; it knows vectors and actions, not jobs. |
| 3 | `src/rewards.py` | Business utility, centering, shaping, and fixed calibration. |
| 4 | `src/environment.py` | The actual scheduling mechanics and observations. |
| 5 | `src/evaluate.py` | Heuristics, ensemble choice, Pareto filtering, reports. |
| 6 | `src/train.py` | How complete cases, learners, gates, and artifacts connect. |
| 7 | Root `train.py`, `config.json`, tooling | Safe launch, configuration, and verification. |
| 8 | `eda.py` | Describing the trace without confusing it with policy results. |
| 9 | `src/__init__.py` | Why saved old objects still import correctly. |

Read each corresponding test module immediately after its source module. You
will see small examples of the contract before facing the full dataset. Shared
fixtures live in `tests/helpers.py`; Chapter 11 explains them independently.

Each module chapter repeats the external inputs it needs. That repetition is
intentional. You should be able to stay in one chapter and one source file
instead of repeatedly jumping through the repository.

## 1.4 Two study paths

The first pass is about mechanics: job records, units, one route, one reward,
one target update, and the training phase diagram. Do not change anything yet.
The second pass is about ownership: run the small tests, predict outputs before
running them, then make one isolated change on a separate branch and prove its
effect. Read the function atlas and schema reference when examining exact names.

A suggested ten-session route is: foundations; data records/integration; data
preparation; learner; reward math; environment; evaluation; training/artifacts;
tests/debugging; inspector implementation. There is no requirement to do these
during exams. This guide is designed to remain useful when you return.

## 1.5 Scope of the verification

For this guide, `make check` passed: formatting checked 16 maintained Python
files, the configured Ruff rules passed, and pytest reported 100 passed with 14
third-party Matplotlib/Pyparsing deprecation warnings in 10.48 seconds. These are
synthetic correctness checks, including tiny learning tests. No production
training was started or resumed. The timing is a measurement of this run only.

The three-job scheduling example in Chapter 6 was also executed and its outputs
checked. The raw M100 archive conversion was not re-audited for this document.
Previously reported May reward evidence is labeled historical. Passing tests
does not establish physical emissions provenance or real-workload RL success.

# 2. Foundations you need before opening a source file

## 2.1 The shortest useful vocabulary

A job is one retained record with a submission time, resource information,
recorded duration, and an execution-power profile. A decision routes one arriving
job. An episode, also called a case, is one UTC submission day plus all of its
execution tails. One day can appear repeatedly in different training episodes.

A VC is a fixed subset of logical nodes. A node has a configured number of
simulated GPU slots. A GPU branch is one slot reservation for one job. A warm
job was already executing at midnight according to the trace. A policy is a
rule mapping the current observation and legal actions to a VC.

An observation is the limited numeric vector passed to the neural network.
Simulator state is much larger: reservations, complete profiles, job outcomes,
routes, and accounting. A reward is learning feedback, not a physical metric.
A checkpoint is saved mutable training state; an inference export is much
smaller and cannot resume training.

## 2.2 Units: write them beside every calculation

| Quantity | Stored unit | Common mistake |
|---|---|---|
| Absolute time | UTC Unix seconds | Treating it as local time or a duration. |
| Runtime, waiting, profile edges | Seconds | Confusing source time-limit minutes with runtime seconds. |
| Observation durations | Days before network scaling | Dividing by 3,600 twice or forgetting 86,400. |
| Power | Watts | Calling a power sample an energy amount. |
| Energy | kWh | Forgetting division by 3,600,000 for W-seconds. |
| Carbon intensity | gCO2eq/kWh | Calling the API series actual site emissions. |
| Emissions | Provisional kgCO2eq | Dropping the additional grams-to-kilograms factor. |
| GPU demand | Integer simulated slots | Treating a proxy as an observed GPU request. |

The basic arithmetic is:

```text
energy_kwh = sum(power_watts * duration_seconds) / 3_600_000
carbon_kg  = sum(power_watts * intensity_g_per_kwh * seconds)
             / 3_600_000_000
```

For example, 1,000 W for one hour consumes 1 kWh. At 200 gCO2eq/kWh it incurs
0.2 kgCO2eq. At a constant carbon intensity and the same VC multiplier, moving
unchanged execution to another time cannot change carbon cost. If it does, find
an accounting bug before running learning.

## 2.3 The array notation used everywhere

`F` is feature count, currently 28. `J` is action/VC count, currently 8. `B` is
minibatch size, configured initially as 128 but subject to CPU profiling. `C` is
replay capacity, currently 100,000. `N` is a number of profile intervals.

`float32[F]` is one observation, not F different jobs. `float[B,F]` is a batch
of observations. `float[B,J]` is a Q value for every action in every batch row.
`bool[J]` is an action mask; True means legal. A two-element reward vector is
always ordered `[carbon_component, qos_component]`.

The same word can mean different things. The `states` argument in a D3QN
constructor is an integer feature count. The replay key `states` is an array of
actual observation vectors. `capacity` in the environment is a node count, while
`service_decision()['capacity']` is a Boolean VC feasibility vector.

## 2.4 Python ideas worth learning here

Dataclasses group named fields. `frozen=True` prevents rebinding those fields,
but does not freeze the contents of a NumPy array. Never alter a shared cached
power array in place when trying an experiment.

A dictionary maps IDs to records. List order matters for features, VCs, and
agents. A set is useful for uniqueness but has no policy meaning. NumPy Boolean
indexing chooses entries; broadcasting can silently produce the wrong shape,
so check dimensions explicitly.

A min-heap keeps the smallest tuple first. A tuple `(release_time, slot_id)` is
ordered by time and then ID. Only the first heap entry is guaranteed smallest;
the whole underlying list is not globally sorted. `heapq.nsmallest(k, heap)`
returns the k earliest entries without mutating the heap. `heappop` and
`heappush` mutate it.

PyTorch modules contain trainable parameters. A forward pass predicts values;
`loss.backward()` computes gradients; Adam updates parameters. `no_grad()`
prevents creating a training graph. Copying a target network initially is not
the same thing as updating it after each learning step.

## 2.5 Three boundaries that protect the experiment

The information boundary: future arrivals, measured future power, and future
actual carbon do not enter observations. Known recorded runtime is an explicit
simulation assumption, not a production-safe forecast. Outcomes may be used to
settle offline rewards without being observations.

The data boundary: May is used for fitting and model selection. June has already
influenced development and is not an untouched test set. A date in a cached file
is not automatically a fitting example; inspect the actual selection mask.

The artifact boundary: datasets, predictors, replay, and results are local
artifacts. Source, settings, tests, and human-readable documentation are versioned.
Never delete the only raw source copy merely because processed tables exist.

# 3. Study `src/data.py`: where numbers acquire meaning

## 3.1 Prerequisites and contract

You need only dataclasses, arrays, timestamps, and the unit conversions from
Chapter 2. No neural-network or scheduling knowledge is needed. Inputs are job
Parquet tables and an external carbon CSV. Outputs are immutable-by-convention
job records, a carbon series, topology inventory, allocation mappings, fitted
missing-power estimates, and a provenance manifest.

The module does no preparation on import. The explicit `prepare()` call can
read large files, fit a predictor, and write caches. Do not treat calling it as a
harmless inspection if you are trying to avoid all filesystem writes.

## 3.2 Read the three records first

`Request` stores job identity, submit time, historical allocated nodes/cores,
GPU request, requested time limit, and compatibility fields named
`predicted_runtime` and `predicted_power_w`. Only some of these reach the policy.
Allocated nodes and cores are proxies for resource requirements; their presence
does not prove what was requested before the historical scheduler ran.

`Outcome` stores recorded runtime, profile edges, profile watts, quality label,
original start/end, and historical state. `Job` pairs one Request and one Outcome.
Separating the records helps audit the information boundary. It does not, by
itself, guarantee causality: current observations deliberately read recorded
runtime from Outcome under the known-length assumption.

For N intervals, `edges` has N+1 entries and `watts` has N. Edges start at zero,
increase strictly, and end at runtime. `watts[i]` applies on
`[edges[i], edges[i+1])`. For example, edges `[0,20,50]` and watts `[1000,2000]`
mean 20 seconds at 1 kW and then 30 seconds at 2 kW.

## 3.3 `Carbon`: piecewise-constant intensity, not a neural predictor

The constructor accepts equally spaced bin-start timestamps and nonnegative
finite intensities. It permits 300, 900, or 1,800 second bins and rejects gaps,
duplicates, and irregular spacing. Coverage ends one bin after the last start.
The current five-minute input covers April through July 2021; the old filename
still says `15m`, so trust the timestamps and validation, not the filename.

`at(t)` returns the value of the bin containing t. `primitive(times)` integrates
intensity from coverage start to each time using a cumulative prefix array plus
a partial-bin contribution. `integral(a,b)` subtracts two primitives. These
results have intensity-seconds units, not kilograms.

At exact coverage end, `primitive()` can calculate a completed integral;
`at()` cannot ask for a new bin beyond the end. This distinction prevents
off-by-one mistakes when a job ends exactly on a coverage boundary.

`forecast()` is a legacy previous-day lookup. It is not called by current v4
observations. The existence of a forecast function is not evidence that the
policy has forecasting information.

## 3.4 `profile_cost`: integrate the job at its simulated time

Inputs are an Outcome, Carbon, simulated start timestamp, and optional offsets
`left` and `right`. The function intersects the requested slice with each power
interval. Nonempty intervals contribute watts times seconds to energy and watts
times integrated carbon intensity to emissions.

The profile retains its shape when shifted. It is not stretched to a different
runtime. `left` and `right` are relative to the simulated start, not absolute
timestamps. A warm job uses a positive left offset so only its remaining tail is
accounted after midnight.

Worked varying-carbon example: a 1,000 W job runs for 600 seconds. The first
300 seconds have intensity 100; the next 300 have intensity 300. Energy is
600/3,600 = 1/6 kWh. Emissions are
`(1000*100*300 + 1000*300*300)/3_600_000_000 = 1/30 kg`.
The average intensity here is 200 because the energy is equally split.

`cumulative_profile()` independently splits at both power and carbon boundaries.
It returns relative edges and cumulative energy/carbon. That independent route
is useful for tests; do not assume it is the scheduler's main accounting cache.

## 3.5 `derive_profile`: why some power traces are rejected

The assumed sample timestamps lie on the UTC 20-second grid. The first offset is
`ceil(original_start/20)*20 - original_start`. Expected sample count follows that
alignment and runtime. Wrong-length, empty, negative, or insufficiently finite
profiles return None instead of being stretched or zero-filled.

At least 90% of the supplied samples must be finite. Accepted missing samples
are linearly interpolated over sample indices. First and last readings extend
to the actual execution boundaries. A reading exactly at completion contributes
no interval. These are explicit modeling choices, not proof of sensor alignment.

Example tested in the suite: samples `[1000,2000,3000]`, original start 2 seconds,
runtime 58 seconds produce edges `[0,38,58]` with watts `[1000,2000]`. The sample
at completion has zero duration and is discarded. Predict this output before
reading the implementation: it teaches more than memorizing the loop.

## 3.6 Preparation: follow the two branches

First compute input SHA256 hashes. If a prepared cache exists, load it and require
the same fingerprints. A mismatch raises an error; the code does not quietly
overwrite old experimental provenance. Pickles must be trusted local files.

Without a cache, read scalar metadata and node-power arrays in batches. Duplicate
job IDs are rejected across input files. PREEMPTED records are excluded.
Malformed timing/resource rows are counted and skipped. Other recorded states
are not all filtered to COMPLETED: the retained cohort is defined by the code,
not by an assumption about the filename.

Resource inventory is the union of nodes in retained historical executions
starting before June. Original allocations are stored for warm work and
retrospective history. Newly routed jobs are not forced to their old placements.

For each job, derive a provisional power profile. A failed profile initially
gets an estimated label. Runtime is recorded runtime, not a trained estimate.

The missing-power model uses seven request-derived features: log nodes, log
cores, log nonnegative requested GPUs, missing-GPU flag, log requested time
limit, and sine/cosine of submission time of day. This seven-feature vector is
NOT the 28-feature D3QN observation.

Fit a `HistGradientBoostingRegressor` on usable May mean powers transformed with
`log1p`. Selection preparation uses submissions on/after May 1 whose original
execution finishes strictly before May 22. Final preparation moves the cutoff
to June 1. At least 100 usable positive-power fitting examples are required.
Predictions are transformed back and floored at 1 W. Only missing/invalid power
profiles are replaced by a constant predicted-power profile.

## 3.7 What gets saved, and what does not

The prepared bundle has `jobs`, `carbon`, `capacity`, `allocations`,
`node_labels`, and `manifest`. Cache names still use `vc_v3`; that cache-format
label is independent of training protocol `paper-vc-v4`. Renaming them merely
for visual consistency would duplicate data and risk breaking compatibility.

The manifest records fitting cutoff, input hashes, quality counts, assumptions,
and inventory. The `fitting_jobs` count is the date-mask count, not necessarily
the exact usable positive-power subset used by the predictor. The historical
key `predictor_metrics_are_holdout` is metadata, not a freshly computed accuracy
report. There is no runtime model in the saved power-model dictionary.

The loader consumes jobs and carbon only. Cooling/facility tables are available
to EDA but do not enter the current RL reward. CPU/memory power must not be added
to node totals. Shared-node attribution and sample alignment remain unresolved;
both `trace_provisional` and `estimated` carbon are provisional.

## 3.8 Your checkpoint before moving on

Explain why `profile_cost()` changes carbon but not energy when a profile is
shifted into different carbon bins. Explain why a cache can contain June jobs
without fitting on June. Explain why `predicted_runtime` is misleading as a name
in this implementation. Run `make test` or the focused data test command in
Chapter 10. Do not change cache schemas until these answers feel straightforward.

# 4. Study `src/model.py`: a learner that does not know about jobs

## 4.1 Prerequisites and contract

This file needs numeric vectors, Boolean masks, basic neural-network vocabulary,
and no dataset details. Constructor inputs are feature count F, action count J,
and D3QNConfig. The learner consumes transitions and predicts Q scores. It never
selects workload days, reads Parquet, calculates carbon, or allocates GPUs.

A Q score estimates discounted future learning return. It is not a probability,
carbon amount, QoS ratio, or direct promise of performance. Its numerical scale
depends on the agent's reward preference and learning state.

## 4.2 Configuration is an executable contract

Default architecture: shared layers 128-128-128; each value/advantage branch has
64-32 hidden units. Adam learning rate is 0.0001. Gamma is 0.99 per arrival.
Replay capacity is 100,000, batch size initially 128, and learning starts after
1,000 stored transitions. Require `batch_size <= learning_starts <= capacity`.

Exploration starts at 0.4, multiplies by 0.995 after each completed episode, and
has a floor of 0.1. Reading epsilon does not advance it. A checkpoint or a partial
case does not count as a completed episode. The floor is reached at 277 complete
episodes with these values, as tested.

There are legacy switches: linear epsilon schedule, elapsed discounting,
minibatch reward Z scores, and standard target mixing. Current v4 uses
multiplicative epsilon, decision discounting, no batch reward normalization,
and the printed paper target convention. `D3QNConfig.paper()` enables legacy
batch Z scores; it is not the configuration factory for the present additive run.

## 4.3 Dueling architecture: calculate one output by hand

The shared trunk creates features. The value head returns one number V for the
state. The advantage head returns J action advantages A. The output is:

```text
Q(s,a) = V(s) + A(s,a) - mean_over_all_actions(A(s,*))
```

If V=2 and advantages are `[1,3,5]`, mean advantage is 3 and Q is `[0,2,4]`.
This exact case appears in the tests. The mean is over all action outputs,
including actions that may later be illegal. Do not change the dueling mean to
legal-only without treating it as an architecture change.

[[FIGURE:network]]

Input scaling divides each raw feature by a fixed positive divisor. These
divisors are reconstructed from configuration and apply to online, target, and
inference networks. The scale buffer is not a persistent weight-dictionary key,
so saving only raw weights without config loses essential behavior.

## 4.4 Replay: a circular notebook, not the entire training history

Replay owns preallocated arrays. Append writes at `position`, advances it modulo
capacity, and caps `size`. Once full, old entries are overwritten. Sampling uses
random indices with replacement; repeated rows in a batch are legal. Indexed
sampling avoids converting a whole deque into a list on every update.

Each row stores current state, action, actual learner reward, next state,
termination flag, NEXT-state legal mask, and legacy-named discount exponent
`minutes`. In v4 that exponent is always 1, even if the next job arrives hours
later. All-False next masks are allowed only for true terminals.

Append copies into owned arrays. Samples are copies. Modifying an original
observation after storing it must not alter replay. Replay cannot reconstruct
every training episode: it is bounded, sampled out of order, and lacks a complete
queue ledger. This is why the proposed inspector needs separate action traces.

## 4.5 Double DQN: select with online, evaluate with target

For a nonterminal transition:

```text
next_action = argmax over LEGAL actions of Q_online(next_state, action)
target_y    = reward + gamma * Q_target(next_state, next_action)
```

For a terminal transition, target_y is just reward. No target gradients are
created. The next mask belongs to the next state, not the just-taken action.

Worked example: reward=2, gamma=0.5, online next scores `[10,1]`, target next
scores `[3,7]`. If both actions are legal, online selects action 0 and y=3.5.
Do not take target's maximum of 7: that would not be Double DQN. If only action 1
is legal and the legacy exponent is 2, y=2+0.5^2*7=3.75. If terminal, y=2.
These are the suite's hand-calculated cases.

## 4.6 Follow `learn()` in its actual order

1. Return None until the replay warm-up threshold is reached.
2. Sample a minibatch and convert arrays to tensors.
3. Predict online Q for the actions actually taken, using `gather`.
4. Keep rewards unchanged in v4; construct legal Double-DQN targets.
5. Compute Huber loss with `smooth_l1_loss`.
6. Reject nonfinite loss; zero old gradients; backpropagate.
7. Calculate and validate gradient norm; update online parameters with Adam.
8. Update target parameters; increment update counter and record diagnostics.

For error e=predicted-target, default Huber loss is 0.5*e^2 for |e| below 1,
and |e|-0.5 beyond 1, averaged over the batch. It reduces extreme-error influence
relative to squared loss. It does not fix reward hacking or make bad rewards good.
There is no current gradient clipping, prioritized replay, n-step target,
distributional DQN, or recurrent memory.

## 4.7 The target-update convention is unusual: do not swap it accidentally

Current `target_update='paper'` means:

```text
target_new = tau * target_old + (1 - tau) * online_new
```

At tau=0.01 the target becomes 99% online on each update. The common convention
called `standard` uses 1% online instead. The implementation explicitly supports
both and tests them. These are radically different smoothing rates even though
the same word 'tau' is used. The guide records the paper's printed convention;
it does not assert that this convention is the best practical choice.

## 4.8 Exploration and the shared training loop

Standalone `D3QN.act(..., explore=True)` can explore and increments the learner's
step count. Ensemble training does not call it: the coordinator chooses one
shared action externally and increments every agent's steps once. If you later
call `act()` and also increment counters in the trainer, schedules can advance
twice. Keep ownership of counters explicit.

`end_episode()` increments completed cases. Epsilon is a function of that count
for multiplicative scheduling. Gamma discounts decisions: 0.99^69 is about 0.5.
That is roughly 69 arrivals, not 69 minutes. In a bursty workload the effective
physical-time horizon can vary substantially.

## 4.9 Checkpoints and inference exports

A full learner payload stores config, dimensions, online/target weights, Adam,
valid replay arrays, multiple RNG states, step/update/episode counters, and caller
context. Restoring only weights is not exact resume. The tests compare the next
Adam/replay update after load against uninterrupted training.

`InferenceAgent` contains only online behavior and refuses exploration. It
cannot learn. `load_inference()` is a single-learner convenience export cache;
the three-agent pipeline uses ensemble export logic in the training module.
Do not interchange their file formats simply because both use `.pt`.

The full replay arrays alone cost about 245 bytes per valid row for F=28, J=8:
224 for two float32 state vectors, 8 action, 4 reward, 1 terminal, 4 exponent,
and 8 mask bytes. At 100,000 entries that is 24.5 MB per learner, 73.5 MB across
three, before weights, Adam, context, serialization overhead, and temporary
atomic-save copies. This estimate is not a measured checkpoint size.

The code allocates CPU networks and calls `.numpy()` on their outputs. It does
not currently offer a general CUDA/MPS device switch. Do not infer support from
what hardware the machine owns. Loading untrusted pickle-based checkpoints can
execute code; accept only trusted artifacts.

## 4.10 Your checkpoint before moving on

Calculate the dueling and Double-DQN examples without running them. Identify
which mask is stored in replay. Explain why two agents can share actions yet
learn different Q values. Run the focused model tests and look especially at
resume equivalence, target convention, scaling, and the tiny multi-seed task.
Toy-task success is evidence of basic learning math, not scheduling performance.

# 5. Study `src/rewards.py`: what the agent is being paid for

## 5.1 Prerequisites and contract

Inputs are nonnegative provisional kg, QoS in [0,1], a frozen positive carbon
scale, objective weights, and reservation pressures in seconds. A two-component
vector always means `[carbon, QoS]`. This module does not schedule jobs or train
networks. It defines business components, scalarization, centering, potential
shaping, and the May calibration record.

Business utility chooses checkpoints. Centered components plus shared shaping
feed replay. Paper-style reward helpers remain for historical comparisons. A
field called reward may refer to any of these, so inspect its definition before
plotting it.

## 5.2 Business objective: preserve the meaning of total carbon

Let C be actual provisional job kg, C0 a fixed May kg/job scale, q the runtime
divided by turnaround, and wc/wq the two preference weights.

```text
business_components = [-C/C0, q]
business_utility    = -wc*C/C0 + wq*q
```

For a fixed complete cohort of N jobs, summed utility is
`-wc*total_carbon/C0 + wq*N*mean_QoS`. That identity matters: moving the same
carbon total between jobs cannot improve the sum through nonlinear compression.

The current historical calibration is C0=1.0772212077572032 provisional kg/job,
from 64,314 fitting jobs, as recorded in reward documentation. Recompute from
the exact frozen inputs before treating that number as applicable to a new run.
The scale is not mean electricity intensity and is not an estimate of unavoidable
carbon for the current job.

## 5.3 Reference centering: remove predictable per-job offsets

For each job, reference carbon is its unchanged full power profile executed at
submission, multiplied by the mean of all frozen VC factors. It does not depend
on the chosen VC or queue history. It is not an earliest-finish baseline, not a
learned baseline, and not necessarily a feasible physical schedule.

```text
centered_components = [(reference_C - C)/C0, q - 1]
centered_utility    = wc*(reference_C-C)/C0 + wq*(q-1)
```

The reference removes much of the variation caused simply by receiving different
jobs. Subtracting 1 from QoS removes its guaranteed positive offset; it does not
change how sensitive QoS is to delay. Never claim centering itself magnifies the
service penalty. There is no division by each job's own energy/carbon, so saving
an absolute kilogram still matters consistently across job sizes.

For a fixed arrival sequence with a fixed number of decisions, the difference
from business utility at each step is `wc*reference_C/C0 - wq`, independent of
the policy. The discounted sum of those offsets is also policy-independent.
Re-audit that argument if you add HOLD, dropping jobs, reordering arrivals,
variable-length episodes, or history-dependent references.

## 5.4 Reservation potential: feedback about congestion debt

For each VC, pressure is the mean positive remaining release horizon of its
GPU slots, including reservations made for queued branches. Across VCs:

```text
z       = RMS(pressure_in_seconds) / 3600
Phi(s)  = -0.1 * z / (1 + z)
shaping = gamma * Phi(next_state) - Phi(current_state)
```

Pressure is known from already made reservations. It is not actual utilization,
energy, remaining job count, or a forecast of future arrivals. RMS is sensitive
to concentrated pressure, but VCs have different capacities and are not simply
interchangeable. `np.hypot.reduce` calculates a numerically stable RMS.

[[FIGURE:reward]]

The current strength bounds Phi between -0.1 and 0. The shaping term is bounded
in magnitude by 0.1 with these settings. Every agent gets the same shaping term,
added outside its carbon/QoS weights. There is no switch bonus, diversity bonus,
equal-action-count target, or invented physical fatigue model.

Do not interpret positive shaping as proof of improved congestion: with gamma
below 1, even an unchanged negative potential produces a positive difference.
Its interpretation comes from the complete discounted trajectory, not an
isolated sign.

## 5.5 Why terminal handling is essential

For T complete steps, with true terminal Phi=0:

```text
sum(t=0..T-1) gamma^t * shaping_t = -Phi(initial_state)
```

Intermediate potentials cancel. With K steps of an unfinished prefix the
remaining term is `gamma^K*Phi(state_K) - Phi(initial)`. A checkpoint or budget
cutoff is not a terminal event. Falsely zeroing potential at every save changes
the objective and can create a reward loophole.

This establishes a constant return offset across complete trajectories from the
same initial case, subject to fixed episode/arrival assumptions. It does not
prove neural learning convergence, better sample efficiency, or improved real
scheduling. The learner discounts arrivals while checkpoint ranking uses pooled
undiscounted mean business utility; that horizon mismatch remains worth studying.

## 5.6 One numerical example through the whole formula

This is teaching arithmetic, not production calibration. Set C0=0.1 kg,
reference_C=0.05 kg, actual C=0.04 kg. Runtime is 600 seconds and maximum branch
wait is 300, so q=600/900=2/3. Let Phi before be 0, Phi after be -0.04,
gamma=0.99, and use balanced weights (1,1).

Business utility is `-0.4 + 2/3 = 0.2666667`. Centered utility is
`0.1 - 1/3 = -0.2333333`. Shaping is `0.99*(-0.04)-0 = -0.0396`.
Actual learning reward is therefore -0.2729333. A negative learning reward here
is not inconsistent with positive business utility; they differ by deliberate
offsets and shaping. Plotting them as the same quantity would mislead you.

## 5.7 Service protection is not a huge reward penalty

The environment masks avoidably bad service routes before action selection.
At the current minimum q=0.95, maximum allowed wait is
`runtime*(1/0.95 - 1)`, about 5.263% of runtime. A ten-minute job gets about
31.58 seconds. A one-hour job gets about 189.47 seconds.

If no capacity-legal VC satisfies the bound, only shortest-wait ties remain
legal and the excess is logged. The job is not dropped. Final validation also
compares job-by-job excess against earliest-finish; a good mean alone cannot
hide worsened jobs. These physical/service constraints differ from shaping.

Strict service rules reduce the available carbon-delay trade-off. If almost all
legal choices start immediately, carbon optimization may mostly pick between
static VC factors. Measure legal alternatives and their waits before blaming
the learner for a small temporal shift.

## 5.8 The historical paper reward and why v4 differs

Legacy components are `G=1/(1+log(e+1000*C))` and `F=1+q`, combined as
`G^wc * F^wq`. This code explicitly converts kg to grams in that formula. The
paper itself uses a carbon-intensity integral and constant GPU-power assumption
in its case-study estimate; do not assume those units match this implementation.

The nonlinear compressed carbon reward can prefer redistributing carbon among
jobs even when total carbon does not improve. V4 intentionally uses a fixed
linear carbon cost for the business objective and disables minibatch reward Z
scores. Q-score standardization at ensemble action selection is retained; it is
not the same normalization.

## 5.9 Evidence and limits

Historical May 1/May 16 diagnostics covered 5,903 unique jobs and three heuristic
schedules, or 17,709 decisions, with identical-action comparison replays. Raw
assignments, energy, carbon, QoS, and service results agreed when reward-only
adjustments were switched. Centering reduced cross-job reward standard deviation
by 91.9%-95.7%. This is not measured TD-error variance or trained-policy gain.

Of 294 historical deterministic probes, 279 had equal immediate QoS across
legal routes. Preferences disagreed on immediate best route in only five. This
does not prove optimal long-horizon agreement, but it explains why forced action
variety is not a valid default fix.

Before moving on, explain why zero-wait centered QoS is zero, why Phi must be
observed, and why same-action comparisons are the right first test for a reward
refactor. The reward tests check these contracts, not publication-level success.

# 6. Study `src/environment.py`: the scheduler itself

## 6.1 Prerequisites and external inputs

You need a Job with submit time, demand/proxy, known positive runtime, and a
valid power profile; a Carbon series covering all execution; node capacity;
episode start, arrival-end, and deadline; frozen topology/reward settings; and
optional warm-job allocations. No learner is needed to run an environment.

Outputs are an observation, a legal-action mask, a deterministic reservation
plan, per-action settlement, complete-case metrics, and a compact mutable-state
snapshot. The class follows a Gym-style return tuple but does not subclass
Gymnasium Env. A generic Gym wrapper cannot assume all Gym APIs exist.

## 6.2 Validate before constructing a schedule

`validate_profile()` checks increasing edges, exact runtime coverage, matching
array sizes, finite watts, and nonnegative power. `gpu_demand()` uses a consistent
positive GPU request directly, requiring an integer not exceeding allocated nodes
times GPUs per node. Missing requests and CPU-only zero requests use a flagged
node-times-slots proxy. This is a simulator assumption, not proof of real GPUs.

The constructor sorts jobs by `(submit, job_id)` and rejects duplicate IDs,
invalid arrivals, impossible sizes, missing carbon/window coverage, invalid
preferences, and inconsistent topology. Source order is not the arrival order.
Jobs with the same submit timestamp are processed in increasing job ID.

## 6.3 `virtual_topology`: fixed synthetic partitions

The topology factory places the largest allocated-node job size in the first
VC and splits remaining nodes as evenly as possible among the other J-1 VCs.
It requires enough remaining nodes to give each VC at least one. It does not
attempt a learned or physical partitioning strategy.

GPU capacity equals VC nodes times configured GPUs per node. Carbon multipliers
are drawn once from Uniform[1.0,1.2] using the topology seed and stay frozen.
Changing that seed changes the experimental environment, not just model
initialization. These factors are synthetic heterogeneity, not measured hardware
efficiency or per-node electricity supplies.

## 6.4 `reset`: warm work and a fresh daily case

Warm jobs must have started before midnight and finish after it. Their original
node labels are mapped into logical inventory indices. If multiple warm records
share a node, that node is reserved once until the latest warm end; every GPU on
that node is conservatively occupied. This is not exact historical GPU placement.

Remaining warm energy/carbon is integrated from midnight, not charged for the
already elapsed part. Warm carbon uses the mean factor of its allocated VCs.
Whole-node occupancy is deduplicated, but per-job power attribution remains
provisional: deduplicating resources does not prove power has no double count.

Each VC gets a min-heap of `(release_time, local_slot_id)`. `slot_nodes` maps a
VC-local slot ID to a logical node. Runtime dictionaries, rewards, action counts,
service outcomes, and truncation state are reset. The current clock is the first
arrival, which may be later than midnight.

## 6.5 Capacity and service masks

`capacity_mask()` asks whether the job could fit in each VC at some time. A busy
VC can remain legal by queuing. It does not ask only whether enough GPUs are idle
right now. Terminal/truncated states have no legal actions.

`service_decision()` looks at the k earliest available slots, where k is job
demand. The latest of those releases determines this job's maximum branch wait
in that VC. It compares wait with the QoS-derived bound and optional absolute
wait bound. If none passes, keep shortest-wait ties. Cached results are cleared
after a committed action.

`mask()` combines capacity with service when enabled. `preview()` calls mask
again, so a caller cannot bypass service protection by directly calling step
with a capacity-only legal VC. This defense matters for custom baselines.

## 6.6 Observe exactly 28 features, not the entire table

For eight VCs in `queue_pressure` mode:

| Index block | Contents | Source and limitation |
|---|---|---|
| 0 | Arrival offset from midnight, days | Submission time; not historical start. |
| 1 | Simulated GPU demand | Requested count or flagged node-based proxy. |
| 2 | Known runtime, days | Recorded Outcome runtime under an oracle assumption. |
| 3-10 | Idle slots per VC | Already-made reservation release times. |
| 11-18 | Maximum branch wait per VC, days | Current job's reservation calculation. |
| 19 | Last fully completed carbon bin | Actual past bin, not forecast or future CI. |
| 20-27 | Reservation pressure per VC, days | Average positive slot-release horizon. |

Raw durations are in days. Network divisors of 1/24 convert them into hours;
demand and idle counts are divided by capacities, and CI by 1,000. The raw
observation is not already fully normalized. Paper mode has 3+J features,
queue_carbon has 4+2J, and queue_pressure has 4+3J.

Missing: explicit job count per VC, the full queue-length distribution, future
arrivals, actual future carbon, job energy/power, original route, historical
waiting, and original outcome state. Current wait/pressure features improve on
idle counts alone but do not make the complete reservation calendar observable.
Distinct calendars may produce the same vector: state aliasing remains possible.

## 6.7 `preview`: VC choice becomes concrete slots

Pick the k smallest heap entries in the selected VC. For each selected slot,
start is `max(job.submit, slot_release)` and end is start+known runtime.
Ties use slot ID. Different branches may start at different times. The preview
returns the plan without committing it. The agent does not decide the slot list.

`assignments[job_id]` stores `(logical_node, node_local_gpu, start, end)` per
branch. A node-local GPU number is not a VC-local slot number. A logical node
index is not its original dataset label. Keep these three coordinate systems
separate whenever you add visualizations or resource checks.

## 6.8 `step`: read the five stages in order

1. Preview legality and test full-tail coverage before changing reservations.
2. Pop selected earliest slots, push new releases, and store routes/assignments.
3. Integrate branch-weighted full-job energy/carbon; calculate QoS and reward
   components; record service outcomes.
4. Advance to the next arriving job. At completion, advance to the latest cohort
   end, warm end, or arrival-day end so all execution is accounted.
5. Calculate next potential, add shared shaping, and return the next observation
   with actual learning reward and detailed info.

If a branch exceeds the allowed deadline, the action is not committed. Return
truncated=True with zero reward and an explanation; accepted metrics refuse this
case. The trainer raises before storing that transition. Do not treat truncation
as a good zero-carbon result.

The simulator settles a job's full future execution cost when it is routed.
That is an offline accounting technique, not electricity consumed instantly at
arrival. A dashboard must label cumulative settled cost separately from actual
clock-time consumption.

## 6.9 GPU branches preserve the original job's total energy

The profile is a whole-job power estimate, not one independent copy per GPU.
For k branches, each branch gets 1/k of profile energy. Equal branch start times
are grouped for efficient integration. Carbon is then multiplied by the chosen
VC factor. Multiplying the full profile by k would inflate energy incorrectly.

QoS uses the latest branch completion: runtime/(latest_end-submit), equivalently
runtime/(runtime+maximum_branch_wait). It is not based only on the first branch
start. A job can be partially running before its last branch starts.

## 6.10 Verified three-job example

Use two VCs, one node each, two GPU slots per node, factors both 1. All three
jobs arrive at offset 0. Job 1 needs one GPU for 120 seconds, job 2 one GPU for
60 seconds, and job 3 two GPUs for 60 seconds. Each whole job has 1,000 W.
Route all three to VC0. To isolate mechanics, service protection, centering, and
shaping are disabled in this teaching case, and C0=0.1 kg.

| Job | Reserved VC0 GPU intervals in seconds | Maximum wait | QoS |
|---|---|---|---|
| 1 | GPU0: [0,120) | 0 | 1 |
| 2 | GPU1: [0,60) | 0 | 1 |
| 3 | GPU1: [60,120), GPU0: [120,180) | 120 | 1/3 |

[[FIGURE:branches]]

At constant 100 gCO2eq/kWh, emitted job kg are 0.0033333333, 0.0016666667,
and 0.0016666667. Total energy is 0.0666666667 kWh, total provisional carbon
0.0066666667 kg, mean QoS 0.7777777778, action counts `[3,0]`.
Job 3 has only 60 seconds of whole-job energy, not 120: its two shifted branches
split its profile. These exact outputs were reproduced while preparing the guide.

Under current service rules, routing job 3 to congested VC0 while empty VC1 is
available would be masked. Do not use this intentionally unguarded example as a
claim about allowed current-policy behavior.

## 6.11 FIFO, draining, and verification

The chosen VC processes arrivals in order through earliest-slot reservations.
Later short jobs do not backfill ahead of already reserved work on a slot.
This is not a gang/MPI scheduler: real distributed jobs can require simultaneous
resources, network locality, memory, and synchronization absent here.

`verify_assignments()` checks every cohort job has the right branch count,
distinct GPUs, chosen-VC membership, no starts before submission, correct branch
length, coverage, and nonoverlapping GPU intervals including warm work.
`metrics()` first requires complete accounting and calls that verifier.

Mean QoS weights jobs equally. Bounded slowdown uses a 60-second runtime floor.
Throughput divides cohort jobs by the full case-plus-drain duration. Reported GPU
utilization has cohort GPU-seconds in its numerator and all capacity over that
horizon in its denominator; warm work is not included in the numerator. It is
not a complete measured utilization metric.

## 6.12 Snapshot/resume and safe editing

`state_dict()` saves only mutable reservations, counters, accumulated rewards,
and accounting, plus job IDs/topology/protocol. It does not duplicate immutable
jobs, power profiles, or carbon into every checkpoint. Restore requires matching
job order, topology, and protocol. Derived service caches are discarded.

If you add a mutable field that affects later decisions, add it to snapshots and
test resume equivalence. If you add an observation, update feature count,
observation_scale, tests, schema documentation, and protocol compatibility. If
you alter branches or masks, test resources and full-tail accounting before
touching learning hyperparameters.

# 7. Study `src/evaluate.py`: choosing actions and judging outcomes

## 7.1 Prerequisites and contract

An environment exposes observation(), mask(), preview(), step(), and metrics().
An agent exposes q_values(state). This module performs action selection and
complete-case evaluation, not gradient updates. It also contains historical
reward helpers; those are not the current training objective.

## 7.2 The two kinds of weights

Preference weights have length two: `[carbon_weight, qos_weight]`, used to build
each learner's reward. Ensemble weights have length three: one nonnegative
weight per agent, used to combine their scores. Do not swap them or treat
ensemble weight changes as retraining an agent's objective.

`combined_q()` obtains J Q scores from each agent, calculates mean and standard
deviation over its legal actions, standardizes them with a 1e-8 deviation floor,
and combines agents using normalized ensemble weights. Illegal final scores are
-infinity. We standardize over actions, not jobs in a replay minibatch.

Example: agent A scores `[100,200]` and agent B scores `[3,1]`, both legal.
Their standardized scores are `[-1,1]` and `[1,-1]`. Equal mixture weights tie,
and argmax chooses the lower index. Unequal score scales alone do not let A
dominate. Standardization does not guarantee meaningful preference diversity;
if all agents rank the same VC first, the ensemble usually agrees.

With one legal action, all standardized legal scores are zero and that action
must win regardless of preferences. Inspect masks before interpreting action
concentration as policy collapse.

## 7.3 The implemented baselines

Earliest-finish minimizes the current job's latest branch end. Lowest-carbon
minimizes the fixed synthetic VC factor, not future actual carbon. Round-robin
chooses a counter-indexed member of the currently legal VCs; with changing masks
it is not a permanent fixed cycle through all IDs.

All use identical masks, resources, and execution tails. Historical-log results
are produced separately in the training module using original starts/placements;
they are retrospective comparisons, not another feasible learned policy.

FCFS admission, reservation backfilling, and carbon-threshold HOLD policies were
part of an earlier admission-oriented plan. They are not the current VC baseline
implementations. Do not label earliest-finish as backfilling or claim a direct
comparison with an unimplemented policy.

## 7.4 Pareto points and frozen mixtures

`pareto()` keeps evaluated rows for which no other row has both lower/equal
cohort carbon and higher/equal mean QoS, with at least one strict improvement.
Example: (carbon=10,QoS=.9) dominates (12,.8); neither it nor (9,.85) dominates
the other. A set of nondominated evaluated points is not proof of the global
true Pareto frontier.

`weight_grid(0.1)` generates all three-agent nonnegative mixtures summing to one
on the 0.1 simplex grid: 66 combinations. Three single-agent policies are also
evaluated, so a complete case has 69 policy rows even though grid endpoints may
duplicate a single agent's behavior. Freeze the grid on May. A June-best point
is descriptive, not permission to choose deployment weights using June.

## 7.5 Reports are summaries, not diagnoses

`rollout()` insists on complete cases and rejects missing tails.
`build_report()` reads saved June rows, counts carbon-reducing ensemble points
that match or improve each baseline's mean QoS, and writes provisional-emissions
and June-development warnings. Matching mean QoS alone is not a complete service
tail analysis; inspect p95 wait/slowdown and service excess separately.

The current generated report offers candidate ablations when benchmarks fail.
It does not run those ablations or establish a causal diagnosis. An automated
sentence suggesting fragmentation is not evidence that fragmentation caused the
failure. Keep report generation separate from experiment execution.

# 8. Study `src/train.py`: the coordinator, not the neural network

## 8.1 Prerequisites and a one-page recap

Prepared data gives sorted jobs, carbon, inventory, and manifests. A simulator
routes one arrival and returns next state, two raw/centered reward components,
shared shaping, QoS, and next mask. A D3QN consumes transitions and learns. An
ensemble combines standardized legal Q scores. This module connects those
contracts and defines fitting dates, budgets, validation, saving, and reports.

It does no production work on import. `main()` parses explicit CLI requests and
holds an OS worker lock. Root `train.py` is the separate user-facing launcher.

## 8.2 Small utilities first

`json_default()` converts NumPy scalars/arrays for JSON and rejects unknown types.
`write_json()` writes a temporary file and atomically replaces the final path;
NaN/Infinity are refused. `worker_lock()` uses nonblocking flock: an existing
lock filename is not itself proof of a live worker. A duplicate must fail
without overwriting a genuine worker's status.

`case_jobs()` selects a submission-day cohort and historically executing warm
jobs. It does not reconstruct all historical queued jobs submitted earlier.
`month_boundary()` determines the next UTC month. `make_env()` creates the
simulator with the earlier of month boundary and carbon coverage as deadline.
Original allocations bind warm work only.

## 8.3 Eligibility is deliberately conservative

`eligible_days()` rejects an entire case if original tails or a conservative
policy-independent execution bound cannot fit before the deadline. The bound
uses a late initial release, total GPU work divided by the smallest VC capacity,
and the longest runtime. It can exclude days that some particular good policy
could finish, but avoids selecting favorable policies merely to make cases fit.

No individual inconvenient job may be removed to manufacture carbon savings.
An empty day is not an eligible episode. Day exclusions and reasons are saved.
The eligibility check temporarily uses unshaped paper-mode construction so it
can validate geometry before carbon-scale fitting; this does not select a
paper-reward training policy.

## 8.4 Understand the whole run before the inner loop

```text
read current or frozen config; validate protocol and fingerprints
prepare selection data; find eligible May fitting/validation days
fit/freeze May carbon scale; benchmark disposable CPU updates
save config/source/input contracts; establish May baselines
train selection phase, seed 0; choose best passing May checkpoint
evaluate frozen mixture grid on May; save frozen selection
prepare final May-only power estimates; keep original reward scale
for each final seed 0,1,2, sequentially:
    train on eligible May days; apply May health/service checks
    export compact model; evaluate eligible frozen June cases once
combine rows; build benchmark report; mark complete
```

Selection fitting days are eligible May 1-21. Validation candidates are May
22-26. Final fitting candidates are all May days, subject to coverage. June
candidates in code are June 2,9,16,23. Not every calendar date necessarily
survives eligibility. Editing `month` in JSON does not change these hard-coded
date ranges.

Final-phase May checks overlap final fitting days. They are health checks, not
new held-out validation. Settings and mixture grid freeze before June, but June
was already inspected historically and remains development data.

## 8.5 What CPU profiling really establishes

`profile_cpu()` collects up to 128 real-case transitions with an earliest-finish
heuristic, then times disposable D3QN updates for threads 1,2,4 and batches 64,128.
It has five warm-up updates and thirty timed updates per candidate. It does not
train a production agent and does not measure end-to-end simulation throughput.

Its selected batch/thread values are written into frozen run configuration.
Therefore `config.json` batch_size=128 is not proof a particular run used 128.
Read that run's configuration and CPU profile. Profiling simulation, trace
recording, and data preparation remains separate work.

## 8.6 The shared-action inner loop

Each phase creates three independent online/target/Adam/replay systems. Agent
seeds are `phase_seed*10 + agent_index`. A separate window RNG chooses
exploration and future workload days. It starts at the first eligible day; later
complete episodes sample days with replacement.

At each arrival, fetch state and mask. With epsilon probability choose uniformly
among legal VCs; otherwise choose the integrated standardized-Q argmax. Call
simulator.step once. Reject a truncated execution before replay insertion.

For every agent, increment steps once and store the same state/action/next state
but its own scalar reward: preference-weighted learning components plus shared
shaping. Call learn at the configured gradient interval. Separate replay buffers
hold duplicated transition sequences with different rewards; they do not mean
three independent environment rollouts.

At done, append complete-case metrics, call end_episode for each learner, choose
the next fitting day, and make a fresh simulator. A step budget can end halfway
through a case: keep it nonterminal in replay and snapshots.

## 8.7 What a 'budget' means now

The configuration must contain exactly one of `episodes_per_phase` or
`steps_per_agent`. The current JSON chooses 800 completed cases. That is 800
selection cases for seed 0 plus 800 final cases for each of three seeds, before
early stopping. The three learners are co-trained within each case, not trained
in three separate 800-episode schedules.

CLI `--steps N` replaces the episode budget with a shared decision budget per
phase/seed. It is not a total across the whole pipeline. `--smoke` forces a
2,000-decision selection run, validation/checkpoint every 2,000, and returns
before final training/June. It still does actual small learning and May checks;
it is not a read-only command.

## 8.8 Validation and checkpoint selection

Every validation interval, run complete May cases with exploration off. In
additive mode, score is the job-count-weighted average of case mean unshaped
business utility. It is not shaped reward and not the unweighted average of
unequal-size day means.

Require each day's mean QoS to be at least minimum_qos_ratio (currently .95)
times earliest-finish's mean. Separately, if required, service_gate ensures no
job's bound excess is worse than earliest-finish for that case. The absolute
per-job floor .95 and the relative mean floor .95 are different constraints.

Best score improves only on a passing validation. Consecutive failures can end
a phase after the decision warm-up threshold; current values are six failures
and 50,000 decisions. A latest resumable state is saved on early stop. If no
acceptable best checkpoint exists, the phase raises and June is refused.

## 8.9 Latest, best, and export are not interchangeable

The latest checkpoint context includes iteration, current day, config, input
hashes, environment, window RNG, history, and failure counters. Use it for exact
resume, subject to source/config/input compatibility.

The best checkpoint includes full learner payloads but its context is a
selection snapshot with iteration, validation results, and topology. It lacks
the complete mutable simulator/day/config context required by the normal resume
path. Treat it as the selected model for inference/evaluation, not as the latest
resumable training state.

Compact ensemble exports keep protocol, topology, per-agent config/dimensions,
and online weights. They omit replay, Adam, target training state, and window
position. Rename extensions only for organization, never as a format conversion.

## 8.10 Progress files and their limits

`status.json` is the latest status; its shape differs for training, smoke,
completion, and failure. `progress.jsonl` appends a snapshot every 1,000 decisions
or budget finish. `validation.jsonl` appends validation scores and gates.
Episode history JSON is written when a phase exits normally; while running,
history also lives in checkpoint context.

Consequently, existing logs do not contain every action, every queue state, or
live per-agent episode return curves. The existing environment reports scalar
reward sums under its evaluation weights, not necessarily all three replay
preferences. Do not fabricate per-agent cumulative curves from incomplete fields.

`last_diagnostics` includes loss, gradient norm, Q mean, target mean, and reward
statistics. The legacy names normalized_reward_mean/std refer to unchanged
learner rewards when normalization='none'. Seeing that key is not evidence of
hidden batch normalization.

## 8.11 Resume and reproducibility

Resume requires the same current protocol, saved config, input hashes, and hashes
of every `src/*.py` file. Even comments/formatting change source hashes. Never
rewrite stored hashes to force an old run to continue under changed semantics.
Add a new run ID after a genuine source change.

This strict source check does not hash root launcher, EDA, or documentation in
the same function. That is the current coverage, not a complete environment lock.
Requirements pin direct packages, not every transitive version or OS behavior.
Checkpoint tests establish exact tiny resume under the tested environment, not
universal bitwise reproducibility across hardware and library changes.

Previously completed June seed outputs are checked and reused on matching resume.
Changing source/config/input and rerunning June produces a different experiment,
not continuation of an untouched evaluation.

# 9. Launchers, configuration, and compatibility

## 9.1 Root `train.py` versus `src/train.py`

Root train.py is a convenience CLI. Without `--background` it delegates to the
training module. With `--background`, its narrower parser accepts run ID and
resume, creates a detached child, writes pid.json, and appends training.log.
It sets numerical-library thread environment limits for the child and uses
stdin DEVNULL. It does not automatically run caffeinate or resume a stopped PID.

Do not combine `--background` with `--smoke` or `--steps`: the background parser
does not accept those flags. Foreground smoke is the supported bounded entry
point. If independently implementing a background bounded launcher, preserve
argument validation and duplicate protection rather than pasting arbitrary shell
commands into the code.

The PID check uses signal zero to test liveness. PID reuse, permissions, and a
stopped process can make this more subtle than a status string. An OS flock is
the stronger protection inside the actual worker. A status file saying paused
does not prove that no process exists. Do not use broad pkill commands.

## 9.2 `config.json`: categories, not a magic bag of settings

Group keys mentally into reward/service, observations, learner math, experiment
budgets/dates, ensemble preferences, topology, and provenance labels. The complete
key reference appears in the appendix. Some controls are metadata: `month`,
`provenance_verified`, and `note` do not implement alternate date logic or
physical validation. `provenance_verified=true` would not resolve power evidence.

Never silently use defaults from the paper factory while config says additive
v4. Changing observation mode changes neural input dimension and scale. Changing
VC count changes action dimension, topology, masks, and branch coordinates.
Changing gamma changes both learner targets and shaping. These are protocol
changes, not cosmetic settings.

## 9.3 Why `src/__init__.py` is not unnecessary clutter

Pickle records an object's original module path. Earlier caches used long dotted
module names that no longer exist as folders. `_checkpoint_alias()` registers
those old import paths as aliases for the current modules in sys.modules. It
creates in-memory namespace modules, not duplicate source files.

Deleting this compatibility layer can break real local caches before you even
reach training. Do not remove it because a folder cleanup looks simpler. The
legacy-cache test deliberately serializes objects under old names and verifies
they still load. A future cache migration should be explicit, backed up, and
tested before aliases are retired.

## 9.4 Tooling files and what they guarantee

The Makefile creates a local Python 3.12 virtual environment and uses its Python
for install, Black formatting, Ruff linting, and pytest. `make` only shows help.
`make format` edits formatting; `make format-check` does not. `make check` combines
format checking, configured lint rules, and tests. No target starts training.

Requirements contain pinned direct runtime/test/tool dependencies. They are not
a complete transitive lock. Ruff currently selects focused syntax and undefined
name/export checks (E9, F821, F822, F823), not every style or unused-import rule.
Passing lint does not prove numerical correctness or code simplicity.

`.gitignore` excludes datasets, models, results, environments, common checkpoint
extensions, and caches. Check ignored status before adding artifacts. A tracked
file is not untracked merely by later adding an ignore rule. Keep the only raw
data backup outside any cleanup target.

# 10. A command manual with explicit side effects

## 10.1 Safe inspection and small checks

Run these from the project folder. They do not launch production training.
Tests may create temporary synthetic artifacts. EDA creates only its own outputs.

```bash
cd /Users/ananth/Documents/SustainableDataCenterScheduling
git status --short
make
make format-check
make lint
make test
.venv/bin/python -B train.py --help
.venv/bin/python -B eda.py --help
```

Focused tests help localize failures:

```bash
.venv/bin/python -B -m pytest tests/test_data.py -q
.venv/bin/python -B -m pytest tests/test_model.py -q
.venv/bin/python -B -m pytest tests/test_rewards.py -q
.venv/bin/python -B -m pytest tests/test_environment.py -q
.venv/bin/python -B -m pytest tests/test_training.py -q
.venv/bin/python -B -m pytest tests/test_eda.py -q
```

Use `-k keyword` to narrow a failing test or `-x` to stop at the first failure.
Do not delete a failing regression merely to make the suite green.

## 10.2 Commands that write or compute materially

```bash
make install
make format
.venv/bin/python -B eda.py --only carbon
.venv/bin/python -B eda.py --only scheduling
```

Install downloads dependencies and creates/updates .venv. Format edits maintained
Python files, which can change source fingerprints. EDA writes outputs under
results/eda by default. Scheduling EDA uses fixed May-July cohorts and rejects
date filters. It does not train RL or import the training module.

```bash
.venv/bin/python -B train.py --prepare-only --run-id may-prepare-review
```

Prepare-only may read large tables, fit the missing-power predictor, and write
caches/models if matching caches do not already exist. It does not mean no work
or no writes. Use a distinct run ID and understand the cache contract first.

## 10.3 Explicit learning commands: references for later, not executed here

First check no old worker is still alive, that disk has headroom, and source
changes justify a new run ID. Do not overwrite existing results. The example IDs
below are suggestions; choose unused IDs when you actually run them.

```bash
# Bounded selection smoke; this DOES learn on May.
.venv/bin/python -B train.py --smoke --run-id may-v4-smoke-review

# Full configured experiment; foreground with macOS sleep prevention.
caffeinate -i .venv/bin/python -B train.py --run-id may-v4-independent

# Exact same-source/config/input resume only.
caffeinate -i .venv/bin/python -B train.py --resume --run-id may-v4-independent
```

A caffeinate wrapper around the foreground process lasts while that process
runs. Wrapping the short-lived background launcher itself is not a guarantee
the detached worker stays caffeinated. Background production launch exists as
`.venv/bin/python -B train.py --background --run-id UNUSED_ID`; decide separately
how to manage sleep and lifecycle. No long command in this chapter was executed
to prepare the guide.

Smoke can fail a May service/validation gate; that failure must be analyzed, not
silenced. `--steps N` on a non-smoke run bounds each phase/seed, not the entire
pipeline, and can proceed to final fitting and June evaluation. If you want
May-only diagnostics, do not assume a small --steps argument alone enforces that.

## 10.4 Inspect an existing run without loading giant checkpoints

```bash
tail -n 30 results/RUN_ID/training.log
tail -n 3 results/RUN_ID/progress.jsonl
.venv/bin/python -m json.tool results/RUN_ID/status.json
.venv/bin/python -m json.tool results/RUN_ID/configuration.json
du -sh models/checkpoints/RUN_ID results/RUN_ID
```

Replace RUN_ID before executing. Status, logs, and frozen configuration are the
first diagnostics. Do not repeatedly deserialize multi-agent replay just to ask
whether progress changed. A launched PID is not completed training.

# 11. Study the tests as executable documentation

## 11.1 The test-reading method

Read arrange, act, assert. First identify the tiny synthetic world being built.
Then calculate the expected behavior independently. Finally read the assertion.
The best tests use a second route to the result: an event sweep instead of a
heap, hand arithmetic instead of another call to the function under test.

An assertion documents the contract for a specific case. It does not prove
coverage of every malformed input, fair real-world baselines, or successful
training. Parameterized tests explain why collected test count exceeds the
number of top-level test functions.

## 11.2 `tests/helpers.py`

Shared fixtures build synthetic jobs, constant carbon, tiny bundles, small model
configurations, and shaped environments. Their timestamps can say May/June
without reading real data. `capture_learner_rewards()` intercepts rewards that
actually reach the target calculation; this catches discrepancies between a nice
formula in a helper and what replay learning really uses.

The tiny configurations shrink networks and budgets only for plumbing tests.
Do not copy them into production and claim enough learning. Modules should use
shared helpers rather than importing one test module from another.

## 11.3 Data and environment tests

Data tests independently reconcile carbon/profile integrals, check sample-grid
handling, validate multiple carbon cadences and gaps, prove May-only power fitting
using deliberately extreme June powers, and load old cached class names.

Environment tests check arrival clocks rather than minute ticks, explicit node
assignments, FIFO and completion boundaries, busy-but-legal VCs, absence of future
power/carbon in observations, staggered branches, constant-carbon invariance,
varying-carbon hand arithmetic, resource proxies, truncation, warm occupancy,
randomized resource conservation, and all observation indices/units.

Important case: a future power array may be changed without changing the current
observation. By contrast, changing recorded runtime changes observation index 2
under the explicit known-length assumption. Do not mislabel the latter as a test
proving production causality.

## 11.4 Reward tests

Read tests for additive reward direction and units, fixed May calibration,
learner reward scaling, service masks and fallback exploitation, per-job service
gates, observation causality, centering offsets, bounded potential, and complete
discounted identities. They also ensure checkpoint ranking excludes learning
shaping and that legacy conventions do not quietly enter additive training.

Before changing rewards, write down two controlled schedules with expected order.
Equal service and cleaner execution must improve carbon utility. Equal carbon and
longer maximum waiting must worsen QoS. Same-action reward-only ablations must
preserve resources and physical metrics. Terminal/cutoff handling needs its own
test because it can create a loophole invisible in a one-step example.

## 11.5 Model and pipeline tests

Model tests fix known Q outputs to check dueling and Double-DQN targets, validate
masks/replay copies, learn a two-state task across seeds, check epsilon decay,
verify both target conventions, and compare scaling/checkpoint/inference outputs.

Pipeline tests verify shared actions/separate rewards, exact interruption/resume,
old protocol rejection, locks, cache invalidation, whole-day eligibility,
episode budgets, compact exports, May freezing before synthetic June evaluation,
no reevaluation on resume, best passing checkpoint selection, and early-stop
failure handling. These use synthetic bundles, not a hidden production training
run inside pytest.

EDA tests verify chronological plots, missing-bin gaps, nonfabricated GPU
requests, exact overlap integrals, and output safety. Source/schema coverage
tests catch missing documentation keys; they do not establish scientific truth.

## 11.6 A minimal new-regression pattern

```python
def test_my_change_preserves_a_specific_contract():
    # Arrange the smallest synthetic state that exposes the issue.
    # Act once, or perform one complete tiny schedule.
    # Assert a hand-computed number and the relevant invariant.
    # Include the boundary case that previously failed.
    pass
```

This is a pattern, not a test to paste unchanged. Replace pass with evidence.
Keep tests deterministic, bounded, and independent of giant local datasets.
If an exact example needs a disabled service guard to isolate mechanics, state
that explicitly so readers do not confuse it with the production policy.

# 12. Study `eda.py`: learn from the trace without overclaiming

## 12.1 Prerequisites and contract

EDA reads selected source columns and carbon/facility series. It writes plain
chronological plots, CSV summaries, and provenance notes. It does not evaluate a
trained policy or import the training module. It is deliberately separate from
model artifacts so descriptive data inspection does not require training.

Read general loaders, then daily/hourly aggregation, then interval_hourly,
scheduling_features/cohort_summary, scheduling_eda, generate, and main. The file
is long because it contains multiple descriptive analyses; length alone is not
evidence that a new modeling layer exists.

## 12.2 General time-series analysis

`utc()` normalizes dates; `restrict()` uses inclusive start/exclusive end and
rejects empty plots. `load_carbon()` detects cadence and inserts NaNs for missing
bins so plots break at gaps. This descriptive loader can represent missing
coverage, whereas the simulator's Carbon constructor refuses incomplete series.

`read_columns()` avoids nested power arrays unless needed. `daily_jobs()` groups
by submission day and reports recorded arrivals, mean/median runtime/wait,
known requests, and missing request counts. Missing GPUs remain missing, not zero
and not node-times-four proxies. EDA includes all recorded job states in these
general plots; that is a different cohort from preparation's PREEMPTED exclusion.

`hourly_power()` averages available facility-minute meter readings and records
coverage counts. An hourly mean kW is not an hourly energy total without further
time integration. Facility IT/cooling meters are not isolated job power or proof
of M100-only physical emissions. The scheduler does not optimize those meter
streams in the present implementation.

## 12.3 Exact occupancy and richer scheduling summaries

`interval_hourly()` performs an event sweep over start/end events, computes a
cumulative occupancy integral, and divides differences by bin widths. It handles
partial-hour jobs and carry-in work. Weights can represent jobs or requested
GPUs; neither automatically means measured physical utilization.

`scheduling_features()` adds historical runtime, wait, QoS, missing/zero/
inconsistent GPU flags, requested GPU-hours, separately labeled modeled proxy
GPU-hours, and a hypothetical extra-minute QoS. These outcome-derived columns
must not be copied into policy observations merely because they are informative.

`cohort_summary()` reports runtime/wait tails, work concentration, request
coverage, and proxy work fractions. Its all_vcs_fit diagnostic currently compares
against a hard-coded 408-GPU smallest VC from a recorded topology. If you change
topology, update or explicitly parameterize that EDA assumption; it is not a
universal property of the data.

## 12.4 Interpret carbon variation correctly

Scheduling EDA compares daily/monthly carbon ranges, endpoint changes over one
and four hours, and carbon intensity weighted by observed requested GPU-hours.
None of these is a feasible carbon-saving percentage or a power-weighted physical
emissions calculation. Low-carbon hours matter only if enough job energy can
move into them without violating service/capacity constraints.

The top 1% of jobs by GPU-hours can account for much of work even if short jobs
dominate job count. Carbon is energy-weighted; mean QoS is job-weighted. A policy
can look good on one metric while hurting the other because they weight the
population differently. That is a reason to report cohorts, not invent a new
reward before measuring the effect.

## 12.5 Reproducibility and limitations

Scheduling EDA uses fixed May-July submissions and available carry-in records for
occupancy. It optionally reads the old May eligibility file to describe those
historical fitting cohorts; absence of that file does not define a new split.
It writes script/input fingerprints and reconciles counts/work/integrals.

Execution-month extracts omit jobs absent from supplied files, especially near
boundaries. A plotting script cannot recover them. July is descriptive here;
inspecting its distributions weakens a later claim that it was entirely unseen.
Outputs must not overwrite data, models, or training-source folders.

# 13. The research paper versus this implementation

## 13.1 What is genuinely preserved

The reference is Wang, Sun, Ren, and Harrison, Multi-Objective Low-Carbon
Scheduling Method for Data Centers Based on Ensemble Reinforcement Learning,
IEEE Transactions on Smart Grid 17(1), 2026, DOI 10.1109/TSG.2025.3620106.
The local paper is `docs/paper.pdf`.

Arrival-driven routing to a VC, FIFO-style GPU branch reservations, warm work,
three preference pairs, synthetic VC factors in [1,1.2], D3QN dueling/Double-Q
structure, 128-128-128 trunk, 64-32 heads, Adam at 1e-4, gamma .99,
epsilon .4 to .1 with .995 episode decay, and the printed target update are
preserved or closely followed. Shared centralized action choice with separate
learners is consistent with Algorithm 1, although the paper's prose is not fully
consistent about shared experience. Do not pretend its text removes all
implementation ambiguity.

## 13.2 Deliberate differences and adaptations

| Aspect | Paper | Current implementation |
|---|---|---|
| Workload/site | Helios/SenseTime GPU workloads | M100 execution extracts with resource proxies. |
| Carbon input | Great Britain, 30-minute series | Supplied IT-NO five-minute series, April-July 2021. |
| Power estimate | Carbon-integral model and a 600 W/GPU case-study assumption | Provisional node-power profiles; May-only estimates when unusable. |
| State | Arrival, requested GPUs, length, idle GPUs per VC | Additional current-job wait, previous completed CI bin, reservation pressure, static scaling. |
| Scalar reward | Multiplicative transformed objectives; reward standardization discussed | Fixed-scaled additive business objective, reference centering, potential shaping. |
| Ensemble Q scale | Algorithm uses Z(Q); equation wording also discusses a modulus | Legal-action mean/std standardization, not a claim of resolving all paper ambiguity. |
| Loss | Squared TD loss in Algorithm 1 | Huber loss. |
| Service restrictions | Resource constraints and FIFO trade-off | Extra per-job QoS guard and validation service gates. |
| Fitting design | Repeated selected daily cases | Early-May selection, final eligible May fitting, repeated seeds, frozen June logic. |
| Accounting horizon | Illustrated case uses 36-hour comparison | Every eligible job tail accounted before month/carbon deadline. |

Both experiments simplify distributed-job constraints. Our recorded-runtime
oracle, allocated-node proxies, conservative warm occupancy, and synthetic
capacity partition are assumptions that require reporting, not details hidden
under 'same as paper'. This is now a modified research implementation, not an
exact reproduction apart from Huber loss.

## 13.3 What the reported paper result actually says

In its Case 1 discussion on printed page 306 (PDF page 10), the paper reports
about 115.46 kg for historical logs versus 87.55 and 86.46 kg for two proposed
schedules, roughly 24% reduction. It reports mean QoS about .90 for logs and
.93 and .82 for those schedules. One example improves service, the other reduces
service; '24% while keeping identical QoS' is too broad a reading.

Those results use a different trace, carbon series, assumptions, workload mix,
and baseline. They are not a required numerical target for M100. Likewise,
seeing five-minute carbon variation does not establish that 10%-20% savings are
available under our routing and service constraints. That is a hypothesis to
test, not a number the reward should be forced to produce.

Paper plots can refer to raw carbon-integral costs rather than the transformed
scalar learning reward. The text also discusses rewards with different desirable
directions. Label axes by actual formulas, not just 'carbon reward', when
comparing figures. Do not copy their numeric vertical scale into this project.

## 13.4 What can and cannot be concluded about M100

Historical cluster/node assignments are decisions in the trace, not obligations
for new jobs. Current routing ignores them except for warm/history work. It is
therefore not correct to diagnose today's poor QoS as being forced onto original
clusters without checking the current source.

Assuming a homogeneous virtual resource pool can create a meaningful controlled
simulation if explicitly reported. It does not prove that every real MARCONI or
M100 node is interchangeable or has the same GPU configuration. Do not substitute
hardware details for another MARCONI partition, or infer GPU counts from missing
trace fields. Network, memory, CPU-only jobs, real GPU types, and gang constraints
can change deployability even if the simulator is internally correct.

The guide does not assert that the paper is fraudulent or that the dataset makes
improvement impossible. Both are stronger claims than current evidence supports.
Separate demonstrable implementation bugs, modeling limitations, and untested
scientific hypotheses.

# 14. Debugging: turn disappointment into falsifiable questions

## 14.1 Start with correctness, not more epochs

First verify job count, accepted tail coverage, assignment conservation, energy
conservation under shifts, and no future observation fields. Then check whether
routes have meaningful legal alternatives. Only then investigate reward scales,
Q behavior, and training budget. More training cannot repair a wrong simulator
or an action space with no useful decisions.

Create a short evidence record for every experiment: question; precise source/
config/input identity; May cohort; policy/budget/seeds; metrics and uncertainty;
failing checks; interpretation; next bounded test. Treat a plausible story as
unproven until a targeted comparison supports it.

## 14.2 Symptom: the agent chooses one VC repeatedly

Possible legitimate causes: only one VC fits; service masks remove alternatives;
all legal VCs start immediately and one factor is cleanest; all agents agree;
argmax ties favor the smallest index. Possible faults: wrong action mask,
observation aliasing, lost queue information, corrupted scaling, or score logic.

Measure capacity-legal count, service-legal count, per-VC wait, chosen factor,
Q ranking, exploration flag, and next queue pressure at each decision. Compare
action distribution conditional on the legal set. A raw bar chart alone cannot
distinguish rational specialization from collapse. Do not add a diversity bonus
just to make the chart look balanced.

## 14.3 Symptom: carbon improves but QoS collapses

Check raw QoS versus shifted legacy QoS reward, maximum versus first-branch wait,
mean versus p95, fallback excess, and which protocol produced the result. Check
whether apparent savings omit jobs or tails. Test the service mask directly.
Compare raw objective components and actual replay rewards to ensure the QoS
term was not lost or scaled away.

Per-job bound excess against earliest-finish is stricter than a mean gate, but
does not make the modeled QoS a complete real service contract. Runtime oracle
and distributed-job assumptions remain. Report those limitations with results.

## 14.4 Symptom: reward rises but physical carbon does not improve

Separate business utility, centered reward, shaping, old paper utility, and
discounted returns. Keep job count and service matched. A different arrival day
has different unavoidable energy; comparing raw episode sums without cohort
context is misleading. A terminal shaping bonus is not kilograms saved.

Use same-action replay to isolate reward arithmetic. Then evaluate policies on
paired identical full cases. For constant carbon and equal factors, scheduling
time cannot save carbon at fixed energy; any observed gain needs investigation.

## 14.5 Symptom: meaningful CI variation but tiny attainable gains

Ask how much energy belongs to jobs that can move by one or four hours, how
strict service limits are, whether all legal routes start now, and whether
important jobs are long-running across many carbon bins. Fine input resolution
improves accounting but does not itself add scheduling flexibility or predictive
information. V4 sees only a past bin, not future carbon or job energy.

Static factors already reward one VC even at constant temporal CI. Compare all
factors=1 against synthetic factors before claiming temporal carbon intelligence.
Compare a causal CI-feature ablation against a no-CI state only on May. Use a
clairvoyant scheduler, if implemented, as a labeled upper-bound diagnostic, not
a deployable fair baseline.

## 14.6 Symptom: training is slow or storage grows unexpectedly

Time source loading, preparation, simulation, learner update, validation grid,
and checkpoint writing separately. A 66-mixture grid times several days/seeds is
real work even after learning stops. Check whether progress iteration changed,
whether validation is running, and whether a worker is stopped before declaring
a hang.

Replay and complete mutable state belong in latest resume checkpoints; static
dataset bundles do not. Inference exports are the right input for repeated
evaluation. Atomic saves temporarily need room for both old and new files.
Estimate a full-run footprint from measured artifacts and retain a verified
backup before any cleanup. Never solve storage by deleting random checkpoints
or the only original datasets.

## 14.7 Stop rules and honest reporting

Stop and fix if a numerical/resource test fails, a job disappears, coverage is
invented, future information enters observations, or losses become nonfinite.
If valid policies do not improve the matched-service heuristic frontier, report
that result. Do not keep inspecting June while describing it as untouched.

Suggested failure-report sections: benchmark and run IDs; complete accounting;
per-cohort metrics; candidate causes; targeted ablation evidence; rejected
explanations; bounded May-only retraining proposal; unresolved provenance.
A negative but well-controlled result is more useful than a misleading percentage.

# 15. Safe change recipes: what must move together

## 15.1 The universal editing loop

1. Read the current contract and write a one-sentence hypothesis.
2. Save/commit unrelated work and use a distinct branch/run identity.
3. Add the smallest regression that fails for the intended reason.
4. Make the smallest implementation change, not a simultaneous redesign.
5. Run focused tests, then make check, then one bounded May comparison.
6. Record source/config/input hashes and both intended and unintended effects.
7. Keep existing runs immutable; do not bypass resume safeguards.

No guide can guarantee every future edit is safe. The purpose of these recipes
is to make breakage visible early and preserve evidence when it happens.

## 15.2 Add explicit jobs-per-VC features

Decide what 'queued' means before coding. A job with no branch started is waiting;
a job with some branches started and others reserved for later is partially
running. A total assigned-job count monotonically increasing through an episode
is not current queue length.

Compute counts from already made assignments at the current arrival time only.
Add them to observation() and provide fixed interpretable divisors in
observation_scale(). Update dimension tests, docs, learner configuration/export
compatibility, and a state-aliasing example with equal idle counts but unequal
queues. Start a new protocol/run. Test whether counts add information beyond
current per-job wait and pressure rather than assuming they must help.

## 15.3 Change the reward or service bounds

Edit reward math in rewards.py and settlement/plumbing only where necessary.
Keep raw business metrics separate. Recalculate hand examples, direction tests,
actual replay capture, complete/cutoff shaping identities, checkpoint score
selection, and service fallback exploitation tests. Never tune on June.

If changing gamma, update shaping_gamma through topology and keep equality
validation. If changing C0 fitting, preserve May cutoff and frozen provenance.
If making service looser, describe the new feasible policy class and compare
at matched quality; do not call resulting savings a free improvement.

## 15.4 Replace oracle runtime with a predictor

This is a substantial proposed experiment, not currently implemented. Separate
requested walltime, predicted runtime, and actual simulated completion runtime.
Fit the predictor on eligible May-only outcomes. Avoid using actual future
duration indirectly in masks or candidate wait calculations if the production
policy would not know it.

Reservation-based scheduling currently relies on exact runtimes. A realistic
runtime-estimate design needs a policy for overrun, underrun, resource release,
and service evaluation, not just replacing observation index 2. Add events and
tests for estimation errors and compare with the oracle upper-bound simulation.
Do not use requested time limits as exact job length without evidence.

## 15.5 Change topology, hardware, or action semantics

VC count/size changes affect inventory mappings, masks, feature scales, neural
output width, stored topology, capacity tests, EDA's 408-GPU assumption, and
checkpoint compatibility. GPU-type heterogeneity needs runtime/energy effects
supported by evidence, not arbitrary hardware claims.

Adding HOLD, migration, node-level actions, preemption, or gang scheduling changes
the MDP and may invalidate centering/episode-length arguments. Treat it as a
separate simulator/protocol. Do not silently reintroduce the superseded admission
design while calling it paper-faithful VC routing.

## 15.6 Add a baseline or metric

A policy should choose only legal actions from the same observation/allowed
reservation information and execute through the same simulator. Label any oracle
lookahead. Keep cohorts, warm work, deadlines, power attribution, and accounting
identical. Add it to expected cached-baseline policy sets and report/tests where
appropriate so stale cache rows cannot masquerade as new comparisons.

For a metric, specify numerator, denominator, units, aggregation weighting,
inclusion of warm work, tail horizon, and missing values. Add an independent
small example and schema documentation. An average of day means is not the
same as a pooled job mean when day sizes differ.

## 15.7 Touch persistence or clean directories

Keep record class names/import aliases stable unless performing a verified
migration. Save every new decision-affecting mutable field; avoid immutable
dataset copies. Test latest-state interruption/resume and inference equality.
Best selected weights need not have complete resume context.

Before deleting, identify exact files, why they are unnecessary, where their
recoverable backup is, and whether active workers refer to them. Do not assume
a historical result is obsolete merely because a new protocol exists. The
October 25 cleanup archive retains old scripts/reports; it is reference material,
not another maintained implementation.

# 16. The agreed Streamlit inspector plan - NOT IMPLEMENTED

## 16.1 Purpose and explicit decisions

The requested interface is for understanding scheduling, not another overnight
training launcher. It must show overall episode returns, cumulative returns,
per-episode action distributions, and every action's effect on all VC queues.

Decisions already made: local Streamlit; inspection-only controls; retain every
future episode's full action history; prepare one labeled earliest-finish May
diagnostic for immediate use without RL learning. Existing old runs may supply
summaries, but their missing step-by-step histories cannot be reconstructed
honestly from sparse progress logs or a bounded replay buffer.

No dashboard source, Streamlit/Plotly dependency, trace database, or inspector
Make target has been added at this snapshot. The following names are proposed
interfaces, not commands that currently work.

## 16.2 Proposed minimal structure

Add root `dashboard.py` and supporting `src/inspection.py`. Keep recorder,
read-only reader, and queue reconstruction in the support module; do not create
a separate backend/frontend tree. Add focused inspector tests. Add pinned
Streamlit and Plotly requirements and include dashboard.py in formatting/linting.

Proposed commands: `make dashboard` binds localhost and opens the inspector;
`make inspect-demo` explicitly prepares the single May diagnostic. Importing or
opening the dashboard must not fit models, load giant checkpoints, simulate a
case, launch/resume workers, or change experiment settings.

## 16.3 Sidebar and training overview

Select run, phase, seed, and episode. Episode identity includes an index because
the same workload day can be sampled repeatedly. Keep phases/seeds/reward
protocols separate; do not splice incomparable curves.

Plot each agent's actual total learning reward per completed episode, cumulative
sum across episodes, and per-job average. Plot unshaped business utility
separately. Include status, decisions, completed cases, epsilon, last update,
and recorded storage size. A missing historical field must show unavailable,
not a fabricated zero or a reconstructed nonlinear utility from means.

All three agents share a selected action sequence; the UI must not pretend
there are three independently executed schedules. Future trace records must
save each agent's true replay reward because today's environment metrics can
use only the environment's evaluation weights.

## 16.4 Episode player and VC presentation

Provide action zero, Previous/Next, direct action-number input, and a slider.
Show current job/demand/known runtime, selected VC, random versus ensemble
choice, legal mask, service restriction/fallback, reward components, shaping,
and cumulative per-agent curves through the chosen prefix.

Show action counts/percentages for either the prefix or the full episode.
Conditional legal-choice counts help distinguish forced actions from preference.
Highlight the selected VC, but show all eight VCs at once with node/GPU capacity,
idle/running branches, waiting/partial jobs, and reservation pressure.

Each VC has an arrival-ordered queue table and an expandable reservation
timeline. Job/node/GPU details should be inspectable, with pagination rather
than silent omission. Classify no-start jobs as waiting, staggered-start jobs
as partial when appropriate, active complete-start jobs as running, and ended
jobs as completed. Mark warm reservations separately.

Provide two clock views: just after the route at that arrival time; and after
advancing to the next arrival or final drain. Otherwise GPU releases can appear
to be consequences of an action when they are simply time advancing. Use
half-open intervals [start,end) and preserve deterministic ordering of equal-time
arrivals. Retrospective full-job cost is not energy consumed so far at that time.

## 16.5 Compact, versioned recording

Use a SQLite database per Git-ignored results run directory with WAL mode.
Store episode headers/config/topology/fingerprints and initial warm reservations
once. Store each action's identity, timestamps, job metadata, raw observation,
legal mask, selected VC, exploration flag, service outcome, raw/centered reward
components, shared shaping, per-agent actual replay rewards, and new branch
reservation delta. Include completed/partial/truncated episode status.

Record Q scores when already evaluated for action selection. For random
exploration, say scores were not evaluated instead of performing extra inference
that changes overhead or implying a random action was chosen by Q values.

Store branch deltas as compact compressed arrays. Do not copy the complete
environment, all queues, power profiles, dataset bundle, Adam, or replay at each
action. Reconstruct a selected prefix using only its initial state and deltas;
later episode decisions must not leak into the displayed past.

Flush transaction batches every 250 actions or two seconds, at complete episodes,
and before checkpoints. Readers use read-only connections and only committed
rows. The UI can refresh the live overview every five seconds using Streamlit
fragments while preserving the selected episode/action.

## 16.6 Resume, failure, and disk safety

Each latest training checkpoint records a trace watermark. Flush trace before
saving that watermark. On resume, reconcile any trace suffix newer than the
checkpoint and append without duplicate episode/step IDs. The discarded suffix
is crash recovery of uncheckpointed work, not policy-based history pruning.
Show provisional progress clearly if a live suffix is not yet checkpointed.

Instrumented training must explicitly stop on recording failure; do not claim
full inspection history when writes failed. Never start a second worker from a
viewer. Preserve existing source-fingerprint protections and do not rewrite old
hashes to resume after instrumentation source changes.

Measure bytes per decision and recording overhead on the bounded May diagnostic.
Project full-run storage using actual case/phase/seed budgets, with headroom for
WAL and atomic checkpoint saves. Retain every episode as selected; no automatic
pruning or deletion. A compact design is a goal to measure, not a promise of a
fixed small database size for every workload.

## 16.7 Immediate May diagnostic and legacy handling

Prepare the first eligible May fitting day with earliest-finish, current frozen
reward rules, complete tails, and no RL learning. Store a clearly labeled
'heuristic diagnostic - not trained-policy performance' trace. It should make
the viewer useful immediately without pretending to reproduce an old learned
training episode.

Legacy runs show summary fields available in their saved artifacts and a clear
no-action-trace message. Never infer exact multiplicative scalar return from
mean components, replay a new policy, and label it the old episode. A new
inference rollout would be a new explicitly identified diagnostic instead.

## 16.8 Implementation order and acceptance

First implement recorder/reader and tiny queue reconstruction tests. Next wire
recording into training without changing actions/RNG/rewards; prove enabled and
disabled seeded tiny runs end with identical parameters and counters. Then build
the read-only UI; finally record the one real May heuristic episode and measure
overhead/storage. Do not start full training to test the interface.

Tests must cover same-time arrivals, exact releases, warm overlap, staggered
branches, masked/fallback routes, final draining, partial/truncated episodes,
per-agent reward sums, prefix/full action histograms, crash/resume reconciliation,
concurrent reading, empty results, malformed artifacts, and unsupported versions.
Use Streamlit AppTest for selectors/navigation and a browser for visual review.

Success: any future recorded episode can be selected, every action inspected,
all VCs understood, and reward/action/accounting totals reconciled with the
actual simulator. No viewer action silently starts production learning.

# 17. Research roadmap and idea register

## 17.1 Finish observability before increasing budgets

Priority 1 is the inspector plan above. Priority 2 is a bounded May check that
logs legal alternatives, actual rewards, gradients, and accounting. Only then
compare learning variants. Do not interpret earlier requests to 'continue' as
permanent permission to run changed objectives or restart training while the
owner is away.

The prior broad architecture plan included evidence gates: data/energy contract;
environment/resources; reward direction and scaling; baselines; small learning;
larger ensemble; May freeze; evaluation; and failure analysis. Keep that order.
The earlier admission-specific actions, one-/four-hour HOLD experiments, and
backfilling baselines are superseded by the requested routing architecture,
unless explicitly reopened as a new protocol.

## 17.2 May-only reward ablations

Compare raw additive utility, centering only, shaping only, and both. Keep state,
masks, topology, initializations, fitting cases, budgets, and evaluation cases
identical. Same-action replay first establishes arithmetic invariance; separate
learning runs then test whether learning improves. Expand seeds only after the
bounded pipeline and accounting are healthy.

Measure episode returns, per-job rewards, TD diagnostics, gradient norms,
per-cohort carbon, mean/p95 service, and matched-quality frontier. A lower
cross-job reward standard deviation alone does not settle the ablation.

## 17.3 Information and state ablations

Compare paper idle-only state, queue/previous-CI state, and current pressure
state; optionally add waiting/partial job counts after defining them precisely.
Use cases that deliberately have equal idle counts but different future
reservations to test whether added features resolve useful aliasing.

Job power/energy is not currently an observation. A future May-trained causal
energy estimate could help identify energy-important jobs, but measured future
power must not enter the policy. A causal carbon forecast is another separate
feature experiment; current forecast() being present does not implement it.

## 17.4 Identify attainable scheduling flexibility

Count routes with materially different starts and QoS under the service guard.
Estimate how much work can move within defined service budgets. Distinguish
temporal shifting gains from static synthetic-factor gains using factor=1
controls. Study short-job count versus long-job energy/work concentration.

One-/four-hour deferral ideas from the earlier plan can inform diagnostic
sensitivity bounds, but allowing explicit HOLD changes actions and episode
semantics. Report it as a different experiment, not a quiet modification to the
paper routing model or its potential-shaping proof.

## 17.5 Resource, runtime, and power assumptions

Compare valid positive-GPU-request cohorts with node-based proxy cohorts. Do
not drop awkward jobs inside one policy's evaluation without applying the same
cohort definition to every baseline. Quantify estimated versus trace-provisional
energy and check shared-node attribution before physical-emissions claims.

Runtime estimation requires a redesigned reservation/event treatment as described
earlier. Gang execution versus independent branches, resource fragmentation,
heterogeneous hardware, CPU/memory constraints, and network locality are separate
modeling studies. Changing all at once would make a result impossible to explain.

## 17.6 Targets, stopping, and final reporting

The desirable result is improvement against the heuristic frontier at matched
service, not necessarily the paper's 24% or a hoped-for 10%-20%. Use paired
workload windows and repeated seeds, with complete job/tail accounting and
provenance cohorts. Report variability, not a single cherry-picked episode.

If gains fail, attribute causes only when supported by ablations. Use May for
retraining proposals. June remains development after earlier inspection; a new
untouched set must be chosen before claiming a fresh final test. July has already
been described through EDA and should not be called pristine without qualification.

Keep Q-score normalization, Huber loss, identified power handling, carbon
multipliers, and gamma=.99 as the currently requested conventions. Testing an
alternative target smoothing rate or reward design is permitted research only
when explicitly identified, versioned, and compared - not silently substituted.

# 18. Exercises with answers: prove you understand the system

## 18.1 Energy and carbon

Question: a 2 kW job runs 30 minutes at 100 g/kWh, then 30 minutes at 300 g/kWh.
What are its energy and carbon before a VC factor? What if the factor is 1.2?

Answer: energy is 2 kWh; emissions are 0.4 kg. The factor makes emissions 0.48 kg
but does not change energy. If every hour had the same CI and factor, moving the
job would not reduce carbon.

## 18.2 Observation boundaries

Question: a table has job_state, original start, node-power samples, and runtime.
Can you pass all four into the policy because the file is already available?

Answer: no. Current state excludes historical state/start and future measured
power. Recorded runtime is deliberately used only under the known-length oracle
assumption, which must remain explicit. Offline availability is not a causal
submission-time information guarantee.

## 18.3 Service and branches

Question: a 600-second job's branches start 0 and 120 seconds after submission.
What is QoS? Can its first start give QoS=1? Does it meet the .95 bound?

Answer: QoS=600/(600+120)=.8333333; no, use the maximum branch wait. Allowed wait
is about 31.58 seconds, so this route is masked if another route meets service.
If no route meets it, shortest-wait fallback is allowed but the excess is logged.

## 18.4 Learning and target conventions

Question: online next Q is [2,9], target next Q [7,3], only the first action is
legal, reward=1, gamma=.99. What is the target? If terminal?

Answer: online chooses the first legal action, target evaluates 7, so y=7.93.
Terminal y=1. Never choose the illegal action because its Q is higher. With
paper tau=.01, target mixing uses 99% updated online parameters, not 1%.

## 18.5 Centering and shaping

Question: zero wait gives centered QoS contribution zero. Has QoS disappeared?
Can you zero Phi whenever a checkpoint is written?

Answer: QoS has not disappeared; additional waiting produces a negative change
from q-1, with the same slope/ranking as q. Checkpointing is not terminal; forcing
Phi=0 there invalidates the intended trajectory identity.

## 18.6 Shared actions and policy collapse

Question: all three replay buffers show the same actions. Is co-training broken?
One VC gets 90% of actions. Is that reward hacking?

Answer: shared actions are intentional; rewards/networks/optimizers are separate.
Concentration alone is inconclusive. Inspect legal masks, waits, capacity, factors,
Q rankings, exploration, and full outcomes. Forcing even counts is not a diagnosis.

## 18.7 Budgets and evaluation

Question: you pass --steps 2,000 without --smoke. Does that guarantee the whole
run stops after 2,000 decisions and never reaches June? Is final May validation
held out? Is June untouched now?

Answer: no to all. The budget applies per phase/seed; ordinary pipeline flow can
reach final fitting and June. Smoke is the bounded selection-only path. Final
May checks overlap final fitting and are health checks. June was previously
inspected and is development data.

## 18.8 Storage and historical reconstruction

Question: can a compact inference export resume learning? Can progress.jsonl and
the current bounded replay rebuild every old queue after every action?

Answer: no. Resume needs Adam, target, replay/RNG, counters, config, and mutable
environment position. Old sparse logs and overwritten replay lack a full action
ledger. Record future episodes explicitly; label new diagnostic simulations as
new runs rather than historical playback.

## 18.9 Your final independent-work checklist

You are ready for a small change when you can explain one job's full path,
calculate an interval integral, locate observation construction, distinguish four
reward/metric concepts, derive a Double-DQN target, identify next masks, explain
tau convention, and select the correct checkpoint for your purpose.

You are ready for a new experiment when the regression tests pass, the source/
config/input identity is recorded, a bounded May case completes with all jobs,
the baseline comparison is paired and fair, disk/process state is understood,
and your hypothesis has a testable failure condition. You do not need an AI's
approval to reason from those contracts.

# 19. Evidence, reading references, and keeping this guide current

## 19.1 Evidence hierarchy

The inspected source defines actual behavior. Tests establish particular
invariants in specified fixtures. Saved configuration/fingerprints identify an
experiment. Historical reports describe checks performed at that time. A plan
describes work to do. These are different kinds of evidence; none should silently
stand in for the others.

The guide is based on the current working tree, not merely the last Git commit.
Its generated appendix records per-file hashes and source line ranges. Earlier
Makefile/README/requirements edits were already uncommitted at inspection. This
document creation does not change production source or config.

## 19.2 Primary references for further study

The local scheduling paper is the source of its own equations, architecture,
algorithm, and case-study claims. Relevant PDF pages are 5 for state/action/reward,
6-7 for D3QN/ensemble/Algorithm 1, 8 for hyperparameters, and 10 for reported
carbon/QoS results. This guide paraphrases; it is not a redistribution of the
paper's full text or figures.

Potential-based shaping: Ng, Harada, and Russell, Policy Invariance Under Reward
Transformations: Theory and Application to Reward Shaping (1999).
https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf

Double DQN: van Hasselt, Guez, and Silver, Deep Reinforcement Learning with Double
Q-learning. https://arxiv.org/abs/1509.06461

Dueling architecture: Wang et al., Dueling Network Architectures for Deep
Reinforcement Learning. https://arxiv.org/abs/1511.06581

Streamlit documentation for the proposed inspector:
https://docs.streamlit.io/develop/api-reference/execution-flow/st.fragment
https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest

These links are optional further reading; the explanations and implementation
plan required to use this repository are included in the guide itself. Library
APIs can change, so verify documentation against pinned installed versions when
implementing new features.

## 19.3 How to update your own handbook

After an intentional change, update the relevant module chapter, schema/key
reference, safe-change recipe, experiment identity, and evidence status. Remove
'proposed' only when code and tests actually exist. Never carry historical
percentages into a new protocol's results section. Keep the readable Markdown
alongside source so you can edit explanations without needing a PDF editor.

The document-only builder is `docs/build_study_guide.py`. It reads the authored
Markdown, extracts source signatures/docstrings and current schemas, and creates
`output/pdf/codebase-study-guide.pdf`. It does not import project modules, load
models, or train anything. It can use the fonts packaged with ReportLab if the
optional cached authoring fonts are unavailable; no AI subscription is required.

```bash
# Optional documentation dependency; not needed to run the scheduler.
.venv/bin/python -m pip install reportlab
# Update the guide's verification claims before rebuilding a changed snapshot.
.venv/bin/python docs/build_study_guide.py
```

The builder does not run the tests for you. After source changes, run the checks,
update the dated verification text in both the guide and builder, and then
regenerate and visually inspect the PDF. Intermediate authoring manifests are
written under tmp/pdfs; no model/data directories are modified. Font differences
can change pagination on another machine without changing the authored content.

The PDF edition's appendices are generated directly from the inspected repository:
the precise schema/configuration reference, a complete source-definition atlas,
a test-function index, and a source fingerprint manifest. They are navigation
aids, not a second implementation.
