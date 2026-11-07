# Code guide and variable/schema reference

Start here if you have not worked on this project before. The current experiment
is `paper-vc-v4`. Training is paused; reading or importing code does not resume it.

## 1. Read the project in this order

1. `src/data.py`: what one job contains and how energy/carbon are integrated.
2. `src/environment.py`: how one arriving job is assigned to a virtual cluster.
3. `src/rewards.py`: raw objective, fixed scaling, reference centering, shaping.
4. `src/model.py`: one Double Dueling DQN, its replay buffer and saved state.
5. `src/train.py`: three learners, complete daily cases, May selection and resume.
6. `src/evaluate.py`: fixed routing policies, ensemble scores and comparisons.

Root `train.py` is only a launcher. `eda.py` makes descriptive time-series plots.
`dashboard.py` is the read-only Streamlit inspector; `src/inspection.py` records
and reconstructs its traces. Section 11 explains those new contracts.
`tests/` contains seven focused regression modules plus shared synthetic helpers.
They do not read the real workload or launch production training. Superseded
audit/pilot launchers are archived, not part of the supported project layout. `models/exports/d3qn.py`, if present, is the
original reference export, not the maintained implementation.

The implementation intentionally retains some historical public names and
dictionary keys so cached jobs/checkpoints remain readable. Descriptive local
names now explain calculations without changing those interfaces.

## 2. Vocabulary and units

| Term | Meaning |
|---|---|
| Job | One supplied trace record. The model sees a constructed observation, not its whole row. |
| Decision/step | Assign ONE currently arriving job to a VC. Not one minute. |
| Case/episode | One UTC submission day, including all its execution tails. |
| VC | Virtual cluster: a fixed subset of logical nodes. Action is its zero-based index. |
| GPU branch/slot | One simulated GPU reservation. Branches of a job may start separately. |
| Warm job | Already running at case midnight according to the trace; retained as initial occupancy. |
| Request vs outcome | Stored input/estimate record vs recorded execution evidence. This boundary is audited, not a claim that all proxy inputs were known at submission. |
| Absolute time | Float UTC Unix seconds, e.g. `submit`, `original_start`, branch start/end. |
| Duration | Seconds internally; observation runtimes/waits/pressure are in days before network scaling. |
| Power, energy, intensity, emissions | Watts; kWh; gCO2eq/kWh; provisional kgCO2eq respectively. |
| F, J, B, C, N | Feature count, VC count, replay batch size, replay capacity, power interval count. |

Trace power attribution is provisional. A trace-derived number is not a verified
per-job physical emission. Synthetic VC multipliers are assumptions. The
known-runtime and independently starting GPU-branch model is not a validated
production gang/MPI scheduler.

## 3. Source fields and job records

The loader consumes the following source columns. Other table fields are not
passed as a full row to the policy. The archived state/data audit contains the
historical classification of all 36 columns; current inputs are defined below.

| Source column | Stored use and caveat |
|---|---|
| `job_id` | Identity and joins; not a neural input. |
| `submit_time` | UTC arrival order and submitted-day membership. |
| `start_time`, `end_time` | Historical execution, fitting cutoffs, warm work and retrospective comparison. Not the new selected placement/timing. |
| `run_time` | Seconds; checked against end minus start. Explicit known-length simulation input, not a trained runtime prediction. |
| `time_limit` | Source minutes, converted to seconds in `walltime`. Not actual duration. |
| `num_nodes_alloc`, `num_cores_alloc` | Historical allocations used as resource/power-feature proxies. Not confirmed original resource requests. |
| `num_gpus_req` | Consistent positive request used directly; missing/zero uses a flagged node-based proxy. |
| `nodes` | Original node labels for warm/history mapping, not binding newly routed jobs. |
| `job_state` | Outcome/cohort label; PREEMPTED records are excluded during preparation. |
| `node_power_consumption` | Provisional aggregate power samples on the UTC 20-second grid. CPU/memory samples are not added to node totals. |

`Request` is a frozen dataclass with the following fields:

| Field | Type/unit and meaning |
|---|---|
| `job_id` | int identity. |
| `submit` | float UTC Unix seconds. |
| `nodes` | int historical allocated-node count. |
| `cores` | int historical allocated-core count. |
| `gpus` | float GPU request; -1 means missing, 0 means CPU-only. |
| `walltime` | float requested limit, seconds. |
| `predicted_runtime` | float seconds; compatibility field storing known recorded runtime in this implementation. |
| `predicted_power_w` | float watts; May-trained missing-power estimate. Not a current policy feature. |

`Outcome` fields:

| Field | Type/unit and meaning |
|---|---|
| `runtime` | float recorded execution seconds. |
| `edges` | NumPy float[N+1], seconds since simulated execution starts. Begins at zero and ends at runtime. |
| `watts` | NumPy float[N]; value i applies on `[edges[i], edges[i+1])`. |
| `quality` | string `trace_provisional` or `estimated`. Both remain provisional. |
| `original_start`, `original_end` | float UTC historical timestamps. |
| `state` | string historical scheduler outcome, such as COMPLETED. |

`Job` has exactly two fields: `request` (Request) and `outcome` (Outcome). Frozen record
bindings do not make embedded NumPy arrays immutable; do not modify shared cached
arrays. Existing class/field/import names are intentionally preserved for pickle.

`Carbon` contains `times` and `values` of shape [number of bins], a bin duration
`step`, coverage `[start, end)`, and `prefix`, a cumulative intensity-seconds
array. Actual input cadence is 300, 900 or 1,800 seconds. The historical filename
`carbon_emissions_data_15m.csv` does not determine cadence. `primitive()` and
`integral()` return intensity-seconds, not kilograms; `profile_cost()` combines
power with them and returns `(energy_kwh, emissions_kg)`.

## 4. Prepared bundle and topology

`prepare(root, final=False)` returns a dictionary:

| Key | Value |
|---|---|
| `jobs` | list[Job], sorted by submission then ID. Shared cache may contain multiple months. |
| `carbon` | Carbon series with historical context and execution-tail coverage. |
| `capacity` | int physical-node count, from nodes seen in executions starting before June. |
| `allocations` | dict[int, list[node label]], original placements for warm/history use. |
| `node_labels` | sorted original labels backing logical node indices. |
| `manifest` | hashes, counts, fitting cutoff, predictor phase and modeling assumptions. |

The manifest includes `files` (relative path/SHA256 records), `quality` (filtering
and power-coverage counts), `fitting_jobs`, `fitting_end_utc`, `final`, `metrics`,
`preparation_version`, `energy_status`, `energy_assumptions`, `resource_model`,
`data_censoring`, and `predictor_metrics_are_holdout`. The last name is historical
phase metadata, not evidence of a newly computed holdout benchmark. Source
fingerprints can include June/July tables without those jobs entering fitting.

Selection power fitting uses eligible May outcomes strictly before May 22;
final power fitting uses May outcomes strictly before June 1. No runtime model is
fitted. Cache format remains `vc_v3`; model protocol `paper-vc-v4` is separate.

Topology dictionary:

| Key | Value |
|---|---|
| `node_counts` | list[int] of length J; sum equals physical node capacity. |
| `gpus_per_node` | int slots per simulated node. |
| `carbon_multipliers` | float[J], frozen synthetic factors in [1,1.2]. |
| `seed`, `node_labels` | topology RNG identity and original-to-logical node inventory. |
| `observation_mode`, `reward_mode` | state layout and raw reward convention. |
| `reward_centering`, `reward_shaping` | learning feedback settings, separate from business utility. |
| `reward_scale` | frozen May calibration record described below; attached after case eligibility. |
| `service_min_qos`, `service_max_wait_seconds` | per-job service constraints. |
| `shaping_strength`, `shaping_time_scale_seconds`, `shaping_gamma` | bounded potential magnitude, seconds unit and learner-matched discount. |

The reward-scale record stores `version`, `carbon_scale_kg`, `reference`,
`fitting_days`, `fitting_jobs`, `trace_jobs`, `estimated_jobs`,
`fitting_end_exclusive_utc`, `maximum_recorded_end`, `vc_reference_factor`,
`job_ids_sha256` and `files`. The constant is shared across policies/phases;
`maximum_recorded_end` is UTC Unix seconds. Hashes and counts are evidence of
which fitting cohort was used, not extra model features.

## 5. Observation and action schemas

Current `queue_pressure` layout for eight VCs:

| Indices | Raw values | Network divides by |
|---|---|---|
| 0 | Arrival offset from case midnight, days | 1 |
| 1 | Current job's GPU demand/proxy | Maximum VC GPU capacity |
| 2 | Known runtime, days | 1/24, so the input becomes hours |
| 3–10 | Idle GPU slots per VC | That VC's GPU capacity |
| 11–18 | Maximum branch wait for this job per capacity-legal VC, days | 1/24 |
| 19 | Last fully completed CI bin, gCO2eq/kWh | 1000 |
| 20–27 | Average positive reservation-release horizon per VC, days | 1/24 |

For J VCs, lengths are 3+J in `paper`, 4+2J in `queue_carbon`, and 4+3J in
`queue_pressure`. Returned dtype is float32. A complete/truncated state's vector
is zeros. Carbon centering/reference costs are NOT observation fields. The
release-horizon proxy is not actual utilization, energy or future-arrival count.

An action is int in `[0,J)`, selecting a VC. `capacity_mask()` gives bool[J]
size-only feasibility; `mask()` adds service rules. A busy VC can be legal by
queuing. All-False masks occur after completion/truncation, not a legal action.

`service_decision()` returns `mask`, `capacity`, `waits` (seconds), `fallback`
and `allowed_wait` (seconds or None). Here `capacity` is a bool[J] vector;
elsewhere the same historical key names the int node count. Check context.
If no VC meets the bound, minimum-wait ties stay legal and the violation is
recorded. A 0.95 QoS bound is an engineering default, not a measured M100 SLA.

Reservation records:

- `slots[vc]`: min-heap of `(release_utc_seconds, vc_local_slot_index)`.
- `slot_nodes[vc][slot]`: logical node for a VC-local slot.
- `preview(action)`: `(vc_local_slot, start_utc, end_utc)` per selected branch.
- `assignments[job_id]`: `(logical_node, node_local_gpu, start_utc, end_utc)` per branch.
- `routes`, `starts`, `ends`: job-ID mappings to VC, earliest branch start and latest branch end.

Node-local GPU indices are NOT VC-local slot indices. Logical node indices are
NOT original dataset node labels. Those distinctions explain most placement code.

## 6. Transition and reward fields

`step(action)` returns `(next_observation, reward, done, truncated, info)`.
`reward` is actual learning feedback. `done` means all jobs and tails are fully
accounted; `truncated` rejects an uncovered tail without committing that job.

Successful `info` keys:

| Key(s) | Meaning |
|---|---|
| `job_id`, `virtual_cluster` | Current routed job and chosen zero-based VC. |
| `carbon_kg`, `carbon_grams` | Same provisional per-job emissions in explicit units. |
| `qos` | runtime / turnaround, in (0,1]. |
| `carbon_reward`, `qos_reward`, `paper_reward_components` | LEGACY paper utilities retained for comparison, even in v4. |
| `reward_components` | Raw business [carbon,QoS] components, not centered/shaped. |
| `learning_reward_components` | Centered [carbon,QoS] components for preference weighting. |
| `objective_reward` | Unshaped scalar business utility under the environment's weights. |
| `reference_carbon_kg` | Action/history-independent reference, or zero if centering is off. |
| `shaping_reward`, `potential_before`, `potential_after` | Shared potential difference and its boundary values. |
| `reward_mode` | additive or historical paper mode. |
| `discount_steps` | 1: each arrival advances one decision discount. |
| `action_mask` | NEXT-state bool[J] mask, not the previous state's mask. |
| `gpu_demand_source` | requested, missing_gpu_proxy, or cpu_only_proxy. |
| `service` | Nested status described next. |

`service` contains `enabled`, `fallback`, `violation`, `wait_seconds`,
`allowed_wait_seconds` and `excess_wait_seconds`. A truncated transition instead
returns only `job_id`, `action_mask` and `reason`, with zero reward. The trainer
rejects truncation before replay insertion.

Business components are `[-actual_kg/C0, qos]`; centered components are
`[(reference_kg-actual_kg)/C0, qos-1]`. Preferences weight these two entries.
`F = gamma*Phi(next)-Phi(now)` is added separately, with true terminal Phi=0.
The [reward explanation](reward.md) explains the identity and limitations.

## 7. Every completed-case metric

These keys are returned by `metrics()` only after full accounting/resource checks.
They are not all observations or rewards. JSON arrays preserve row/VC ordering;
job-ID keys in JSON dictionaries are strings.

| Keys | Type/unit and interpretation |
|---|---|
| `protocol`, `reward_mode` | strings identifying simulation/reward convention. |
| `jobs`, `completed`, `unfinished`, `decision_steps` | int counts; accepted complete cases have jobs=completed=decision_steps and unfinished=0. |
| `carbon_scale_kg` | fixed positive kg/job scale, or None for legacy paper mode. |
| `objective_reward_mean`, `objective_reward_sum` | unshaped scalar business utility; mean is used for v4 checkpoint ranking. |
| `training_reward_mean`, `training_reward_sum` | centered+shaped scalar feedback; never emissions or benchmark gains. |
| `mean_objective_components`, `mean_learning_components` | two-element raw/centered [carbon,QoS] means. |
| `reward_centering`, `reward_shaping` | bool and string settings. |
| `reference_carbon_kg_sum` | sum of per-job reference kg, not measured system emissions. |
| `centering_reward_sum`, `shaping_reward_sum` | undiscounted learning adjustments. |
| `discounted_objective_return`, `discounted_training_return` | discounted raw/learner sums over arrival decisions. |
| `discounted_centering_offset`, `discounted_shaping_return`, `initial_potential` | identity checks; complete discounted shaping equals minus initial potential. |
| `service_guard_enabled`, `service_min_qos`, `service_max_wait_seconds` | bool, ratio, optional seconds. |
| `service_violations`, `service_fallbacks` | job counts; equal under enabled current guards. |
| `service_violation_job_ids`, `service_excess_wait_by_job` | list[int] IDs and dict[string,float seconds] for violations only. |
| `service_excess_wait_seconds`, `service_restricted_decisions` | total excess seconds and number of decisions where service removed capacity-legal choices. |
| `gpu_branches` | total requested/proxied simulated branch count, not GPU-hours. |
| `energy_kwh`, `emissions_kg_provisional` | total case energy/kg INCLUDING remaining warm work. |
| `cohort_emissions_kg_provisional`, `warm_emissions_kg_provisional` | newly routed cohort vs retained warm kg; their sum is total kg. |
| `trace_emissions_kg_provisional`, `estimated_emissions_kg_provisional` | provenance split of total kg, including warm work. Neither is verified physical attribution. |
| `trace_jobs`, `estimated_jobs` | newly routed cohort counts by power provenance. |
| `gpu_demand_sources`, `recorded_job_states` | dictionaries of cohort counts by proxy/source or historical state. |
| `paper_mean_qos` | mean runtime/turnaround, the retained paper QoS metric. |
| `mean_bsd`, `p95_bsd` | bounded slowdown: max(1, turnaround/max(runtime,60 seconds)). |
| `mean_wait_seconds`, `p95_wait_seconds` | cohort wait based on latest branch start. |
| `action_counts` | int[J] routes per VC, sums to completed jobs. |
| `capacity`, `virtual_cluster_nodes`, `carbon_multipliers` | physical-node count, VC node counts, fixed factors. |
| `warm_reserved_nodes` | count of distinct initially occupied nodes. |
| `throughput_jobs_per_hour` | new cohort jobs / full case+drain duration in hours. |
| `gpu_utilization` | cohort GPU-seconds / all available GPU-seconds over full case+drain horizon; warm GPU work is not in its numerator. |
| `mean_carbon_reward`, `mean_qos_reward`, `paper_multiplicative_mean` | LEGACY G/F utilities. These do not select v4 checkpoints. |

Historical baseline rows are retrospective summaries and contain only a subset;
they are not interchangeable with full environment metric rows. JSONL progress
also contains counters/timing/model diagnostics, not another environment schema.

## 8. Configuration: all current and optional keys

JSON cannot contain explanatory comments; keep configuration values in
`config.json` and their descriptions here. Values below describe current defaults,
not a recommendation to start training.

| Key | Type/unit and purpose |
|---|---|
| `protocol` | string paper-vc-v4; rejects incompatible training resumes. |
| `month` | descriptive string label; run() enforces explicit May date ranges. Editing this alone does not switch the pipeline to another month. |
| `reward_mode` | additive; paper retained for reference diagnostics. |
| `reward_centering` | bool; subtract fixed per-job reference utility in learning only. |
| `reward_shaping` | none or reservation_potential. |
| `shaping_strength` | nonnegative dimensionless potential magnitude, default 0.1. |
| `shaping_time_scale_seconds` | positive pressure unit, default 3600 seconds. |
| `service_min_qos` | absolute per-job floor, 0.95; zero disables this bound. |
| `service_max_wait_seconds` | optional absolute wait bound; null leaves it disabled. |
| `require_service_gate` | bool; May validation must not worsen any job's excess vs earliest-finish. |
| `observation_mode` | paper, queue_carbon, or queue_pressure; current 28-field layout is queue_pressure. |
| `normalize_observations` | bool; use saved static input divisors, not fitted minibatch statistics. |
| `june_role` | report annotation: development_after_v1_inspection, not untouched test data. |
| `minimum_qos_ratio` | relative MEAN-QoS gate against earliest-finish, 0.95. Distinct from per-job service_min_qos. |
| `max_failed_validations` | consecutive failing validation rounds before early stop, once warm-up applies. |
| `gate_warmup_decisions` | shared job-decision threshold before failure-count early stopping. |
| `episodes_per_phase` | complete daily cases per phase/seed, 800. Mutually exclusive with steps_per_agent. |
| `steps_per_agent` | optional bounded SHARED decision count seen by each of the three agents; not three sequential independent schedules. |
| `seeds` | list of distinct nonnegative final-training seeds, run sequentially. |
| `preferences` | three [carbon,QoS] objective-weight pairs in saved agent order. |
| `virtual_clusters` | number of VCs, J=8; partition factory requires at least two. |
| `gpus_per_node` | positive simulated slot count per node, default 4. |
| `topology_seed` | RNG seed for fixed synthetic VC factors. |
| `training_ensemble_weights` | three AGENT mixture weights, not carbon/QoS preferences. |
| `validation_every`, `checkpoint_every`, `gradient_every` | shared decision intervals for full-case checks, snapshots and learner updates. |
| `replay_capacity` | transition capacity per learner, 100000; determines preallocated arrays. |
| `batch_size`, `learning_starts` | replay sample count and valid-transition warm-up threshold. Require batch <= warm-up <= capacity. |
| `gamma` | discount per arrival, 0.99. Shaping uses this SAME value. |
| `learning_rate` | Adam step size, 0.0001. |
| `tau`, `target_update` | 0.01 and paper: target = tau*old_target + (1-tau)*online. Standard convention reverses these weights. |
| `reward_normalization` | none in v4; batch_zscore is legacy-only and refused with additive training. |
| `discount_mode` | decision in v4; elapsed is legacy-only and refused with centering/shaping. |
| `epsilon_start`, `epsilon_min` | starting/floor exploration probability, 0.4/0.1. |
| `epsilon_schedule`, `epsilon_decay` | multiplicative with 0.995 PER COMPLETE CASE. |
| `epsilon_steps` | optional legacy linear-schedule decision horizon; not used by multiplicative decay. |
| `ensemble_resolution` | frozen three-agent mixture grid spacing, 0.1. |
| `cpu_threads` | optional/profile-selected PyTorch count; saved in frozen run config. |
| `hidden`, `heads` | optional MLP widths, defaults [128,128,128] and [64,32] for each branch. |
| `input_scale` | optional one-positive-divisor-per-feature array in learner config; training derives it from the environment when normalization is enabled. |
| `evaluation_preferences` | optional diagnostic-only [carbon,QoS] weights; QoS-only pilots use [0,1]. |
| `seed` | individual D3QN RNG seed; experiment seeds generate distinct learner identities. |
| `provenance_verified`, `note` | declarative metadata/warnings, not a physical provenance validation procedure. |

`D3QNConfig` is only the model subset. It does not contain dates, topology,
ensemble settings or service limits. A new baseline/pilot must explicitly record
its overridden settings rather than silently changing the production JSON.

## 9. Replay, model outputs and saved artifacts

Replay has C allocated rows; only `size` rows are valid until it fills:

| Field | Shape/dtype | Meaning |
|---|---|---|
| `states`, `next_states` | float32[C,F] | Current and next policy observations. |
| `actions` | int64[C] | Selected VC index. |
| `rewards` | float32[C] | Actual preference-specific centered+shaped feedback. |
| `terminated` | bool[C] | Actual full-case completion, not checkpoint/cutoff. |
| `masks` | bool[C,J] | NEXT-state legal-action mask. |
| `minutes` | float32[C] | Historical name for discount exponent; v4 stores 1 per decision. |

Sampling is with replacement; returned rows are copies. `position` is the next
write index, `size` the valid row count, and `rng` restores sampling exactly.
The network emits float[B,J] Q values. Online Q selects the legal next action;
target Q evaluates it. Huber loss is retained. Q-score normalization combines
agents at inference; it does not normalize replay rewards.

| Artifact | Important structure |
|---|---|
| Single-learner full checkpoint | config, states(feature count), actions(VC count), online/target weights, optimizer, replay, RNG states, counters, caller context. |
| Ensemble full checkpoint | protocol, agents(list of full learner payloads), context. Context holds phase/day position, config/input hashes, topology, environment snapshot, window RNG, episode history and validation counters. |
| Ensemble inference export | protocol, topology, agents(config/states/actions/online only). Cannot resume learning. |
| Environment snapshot | protocol, job_ids, topology, state(mutable reservations/accounting only). Immutable jobs/profiles are not copied into every snapshot. |
| `status.json`, `progress.jsonl` | latest/append-only progress: status, phase, seed, iteration, budget target/unit, episodes, epsilon, speed, diagnostics, last job, PID. Schema varies by training/completion/failure status. |
| `validation.jsonl` | iteration/phase/seed, unshaped score and definition, gate outcome, baseline QoS, per-job service checks, complete-case rows. |
| `reward_scale.json`, `frozen_selection.json` | original May calibration and frozen topology/config/grid/input hashes before June. |
| `pid.json`, `worker.lock`, `training.log` | launcher identity, OS lock handle, text output. File presence alone does not prove a live worker. |

`last_diagnostics` includes `loss`, `gradient_norm`, `q_mean`, `target_mean`,
`raw_reward_mean`, `normalized_reward_mean` and `normalized_reward_std`.
The last two names are legacy labels: with normalization=none they describe the
unchanged learner rewards, not an extra transformation. Model checkpoints use
pickle; load only trusted local artifacts. Data/model/result files remain ignored
by Git, while source/config/tests/this guide are intended for version control.

## 10. Focused tests and safe editing

The maintained suite is organized by responsibility, not by experiment version:

| File | What must remain correct |
|---|---|
| `tests/test_data.py` | May-only preparation, carbon-bin integration, power alignment and loading existing cached records. |
| `tests/test_environment.py` | Arrival/FIFO routing, node/GPU conservation, warm work, execution tails and all observation blocks. |
| `tests/test_rewards.py` | Carbon/QoS direction, fixed May scaling, service masks/fallbacks, shaping identities, actual replay rewards and checkpoint score protection. |
| `tests/test_model.py` | Dueling/Double-DQN equations, masks, numerical learning, target updates, checkpoint/resume and inference equality. |
| `tests/test_training.py` | Shared-action ensemble, May-only selection/freezing, exact resume, failure gates, duplicate workers and complete synthetic evaluation. |
| `tests/test_eda.py` | Source-only time-series plots and honest handling of missing readings. |
| `tests/helpers.py` | Small shared synthetic records, cases and network settings; not production data or another launcher. |

Run the maintained suite:

```bash
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -B -m pytest -q
```

Helpers are imported from one place; test modules no longer import historical
audit scripts or other test modules. Current reward/service/accounting/resume
regressions remain. Tests proving superseded paper-reward bugs, abandoned pilot
configurations, the old directory layout, or formatting-only history are archived.

Existing cached-data compatibility is still essential: the current data cache
contains records saved under earlier import paths. That compatibility code and
its focused test remain; deleting them would break real local inputs.

The historical full raw-table verifier, one-off May simulations, replay audits
and readability snapshot tool are no longer active commands. Their exact source
and reports are in `results/archive/structure-cleanup-20261025.tar.gz`. Previous
numerical evidence remains under `results/`. The previous readability pass
verified exact outputs for 48 schedules and tiny learner updates; that is
historical evidence, not a command that now exists in the active tree.

Production source, configuration, reward equations, stored schemas and models
were not changed by the file cleanup. Only tests/documentation were consolidated.
No data/model/results folder was deleted, and training remains paused.

Formatting/comments change source hashes when source is edited. Old experiment
evidence identifies its original revision, not today's bytes. Do not rewrite saved
hashes to force an old run to resume. This cleanup does not authorize training.

## 11. Action traces and the Streamlit inspector

Run `make dashboard` for a localhost-only, read-only viewer. `make inspect-demo`
explicitly records one complete May earliest-finish case, without RL training or
June evaluation. Preparation can fit a missing-power predictor if its matching
cache is absent. Opening the viewer never prepares data, loads checkpoints,
infers new policies, starts workers, or changes settings. The October 29 PDF is
a dated pre-implementation snapshot; this section describes the current addition.

`src.inspection.TraceRecorder` records every training action by default.
`train_ensemble(..., record_actions=False)` is an equivalence-test seam, not a
production JSON option. The policy, reward equations, state layout, and learner
updates remain unchanged. `combined_q(..., diagnostics=None)` can optionally
capture already computed Q values without extra forward passes or RNG draws.

Each run stores `inspection.sqlite` (schema version 1) under its ignored result
directory. SQLite WAL mode permits concurrent readers; batches commit every 250
actions or two seconds, and at episode completion/checkpoints. An in-flight slow
action may make wall-clock visibility lag longer; nothing flushes while Python
is blocked inside a step. Readers open `mode=ro` with query_only and a consistent
transaction; they never create or migrate databases.

| Table / field | Contract |
|---|---|
| metadata.run | Losslessly compressed finite JSON: run ID, protocol, kind, preferences, frozen config, input/source hashes and warnings. |
| episodes.id | `phase:seed:episode_number`; repeated visits to one day are separate episodes. |
| episodes.initial | One compressed initial record: midnight/first-arrival/end/deadline clocks, topology, conservative warm node end times, initial observation/potential. |
| episodes.status | partial, complete, or truncated; only complete episodes enter overall return curves. |
| episodes.summary | Verified simulator metrics plus actual float32 agent_reward_sums and separate agent_objective_sums; truncated records contain only a rejection reason. |
| actions keys | Unique `(phase, seed, iteration)` and `(episode_id, step)` prevent duplicate append. Step is one-based; playback zero is initial occupancy. |
| actions.payload | Compressed current-decision metadata, raw observation, masks, per-VC candidate waits/pressure, action/exploration flag, optional Q scores, settlement info, next clock and per-agent rewards. |
| actions.reservations | zlib-compressed structured arrays: int32 logical node, int32 node-local GPU, float64 UTC start/end; 24 uncompressed bytes per branch. |
| context.trace_watermark | Latest training checkpoint's phase/seed/iteration/episode/step after a forced trace flush. Not present on old uninstrumented checkpoints. |

Raw outcome power profiles, data bundles, replay, optimizer state, and complete
environment snapshots are not copied into action records. Random and heuristic
actions have no fabricated Q scores. Illegal standardized/combined scores are
stored as null, not nonfinite JSON values. Agent rewards match float32 replay
storage; tiny rounding relative to displayed float64 components is expected.

Latest-checkpoint recovery deletes only the uncheckpointed suffix of that
phase/seed and validates that the saved prefix is complete. Missing trace rows
or absent watermarks are an error, never permission to reconstruct an invented
history. Normal retention is every episode with no automatic pruning. Trace
write/commit failures propagate and stop instrumented training. Existing worker
locks and strict source/config/input fingerprint checks remain in force.

`read_overview()` reads episode totals without loading actions. `read_episode()`
reads one complete committed prefix. `reconstruct()` independently checks branch
geometry/nonoverlap and computes all VCs from initial occupancy plus only the
selected prefix. States use half-open [start,end) execution. It distinguishes
waiting, partially running, running, and completed jobs. The current runtime
oracle and provisional power/resource assumptions still apply.

Two playback clocks are available: just after the selected assignment at its
arrival timestamp, or after advancing to the next arrival/final drain. Physical
idle slots may include reserved gaps: the separately shown release-heap available
count is the simulator's conservative notion. Warm node occupancy appears
separately. Full-job settled carbon is retrospective, not electricity consumed
so far at the displayed clock. Future rows never enter past queue reconstruction.

Overview curves are partitioned by phase/seed and show each agent's episode
sum, optional job mean, and cumulative sum. Episode curves show full recorded
context with a selected-prefix marker. Reward types never mix business utility
with centered/shaped feedback or physical carbon. The three agents share one
schedule. Legacy summaries show only available stored fields: nonlinear scalar
returns and full queue histories cannot be recovered from component means.

Tables explicitly page all rows. Timelines draw only the current queue page,
group equal branch intervals, and link to exact paged node/GPU assignments.
Refreshing the overview does not reset playback controls. The catalog refresh
discovers newly started episodes. Storage figures include the live WAL.

Tests in `tests/test_inspection.py` cover both clocks at every synthetic action,
simultaneous arrivals, boundaries, warm reservations, partial branches, draining,
exact histograms/returns, no future prefix leakage, readonly concurrent readers,
unknown/corrupt schemas, crash suffix rollback, recorder-on/off weight/Adam/
replay/RNG equivalence, old missing-trace refusal, and Streamlit navigation.
The real May diagnostic checks identical assignments/metrics versus unrecorded
earliest-finish and independently verifies its final drain. Its report records
timing limitations, measured size, full-run size projection, and provenance.

A completed `make inspect-demo` is a reuse operation, not a new benchmark. To
generate a diagnostic after changing source/settings, explicitly choose a new
identity, for example `.venv/bin/python -B -m src.inspection --record-diagnostic
--run-id dashboard-may-review2`. Do not overwrite the old evidence. Production
training stays paused until a separate explicit launch with a fresh run ID.
