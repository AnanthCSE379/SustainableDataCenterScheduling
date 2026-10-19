# Paper implementation audit: virtual-cluster routing

Date: October 19, 2026. Protocol: `paper-vc-v1`.

## Outcome and limits

The maintained implementation now follows the paper's **arrival -> VC action ->
FIFO GPU execution -> per-job reward -> ensemble co-training** design. The
previous minute-admission controller was replaced, not relabeled. Old models,
datasets and experiment results remain untouched. No production training or
new June evaluation was launched.

This is a tested implementation of the scheduling/learning mechanisms, **not
an exact reproduction of the published experiment or its reported savings**.
M100 is not Helios. Trace power, request proxies, missing boundary records and
the known-length assumption require the qualifications below.

Source: Wang et al., *Multi-Objective Low-Carbon Scheduling Method for Data
Centers Based on Ensemble Reinforcement Learning*, local `docs/paper.pdf`,
especially pp. 5-8 (journal pp. 301-304), Eqs. 1-16 and Algorithm 1.

## What is implemented

| Paper requirement | Current implementation | Evidence |
|---|---|---|
| Eq. 1: arrival, GPU demand, job length | Submission-time cohort; valid GPU request; recorded `run_time` in seconds converted to days in state | Data preparation fixture, real May simulations |
| Eq. 2: VC ID, capacity, carbon factor | Eight logical VCs; fixed seeded factors Uniform[1,1.2]; capacity partition frozen from May | Topology test; evidence JSON |
| Eq. 3: job attributes plus idle GPUs per VC | Exactly 3 + J fields; arrival relative to case start in days, integer GPU demand, duration in days, J idle counts | Observation/isolation tests |
| Eq. 4: action is VC ID | One action per arriving job; busy VCs remain selectable; only VCs too small for the job are masked | Arrival/mask tests; action-count accounting |
| FIFO execution on available GPUs | Deterministic earliest-available, distinct GPU-branch reservations within the chosen VC | FIFO, boundary, randomized resource sweeps |
| Concrete execution placement | Every branch records logical node ID, within-node GPU, start, end | Assignment verifier; real May sweep |
| Nonpreemption | Reservations run for their complete known duration; no migration, preemption, or learned HOLD | Branch-duration/resource tests |
| Eq. 5-7 QoS | JT = latest branch completion - arrival = max branch wait + JL; QoS = JL/JT; F = 1 + QoS | Hand calculations, staggered branch test |
| Eq. 8-9 carbon reward | VC factor times integrated execution emissions; G = 1/(1+ln(e+CE)) | Constant/varying-CI and partial-profile tests; power exception below |
| Eq. 14 preference scalarization | G^lambda_carbon * F^lambda_QoS; preferences (1.8,.2), (1,1), (.2,1.8) | Shared-transition/different-reward test; controlled learning across three seeds |
| Eq. 15 reward Z-score | Each learner standardizes its own scalar rewards over its sampled minibatch, with population standard deviation and a zero-variance guard | Numerical reward-normalization test |
| Dueling/Double DQN | Value + advantage - mean advantage; online selects, target evaluates; terminal continuation zero | D3QN numerical tests and multiple-seed learning |
| Paper network/optimizer | 128-128-128 ReLU trunk; 64-32 value/advantage branches; Adam, learning rate .0001 | Maintained network/configuration, learning tests |
| Gamma .99 | Applied once per job transition, regardless of elapsed seconds or simultaneous arrivals | Target test with elapsed placeholder 999 |
| Target update, Algorithm 1 line 15 | target <- .01 * old_target + .99 * online | Explicit numerical convention test |
| Exploration, Algorithm 1 line 21 | Epsilon .4, multiply by .995 once per completed daily case, floor .1 | Floor, action-clock and resume tests |
| Ensemble action during training | One epsilon-greedy choice over combined standardized Q scores; all three learners receive that action/context and their own reward | Co-training wiring and checkpoint tests |
| Separate learner parameters/replay | Three networks, optimizers, replay arrays and sampling RNGs; no parameter averaging | Independent-buffer tests |
| Initial running work | Available historical running jobs preload reservations; remaining power accounted from case start to completion | Shared warm-node and partial-interval tests |
| Pareto evaluation | Cohort CE minimized and mean paper QoS maximized; individual policies and a frozen ensemble weight grid | Pareto test; evaluation implementation |
| Real-log comparison | Same submission cohort at original execution times; same synthetic node-to-VC factors, plus routing heuristics | `historical_log`; limitations below |

No minute-based decision loop, quotas, forced deferral budgets, additive waiting
penalty, elapsed-minute discount or independently trained agent trajectories
remain in the new scheduling/training path.

## Exact meaning of routing and FIFO

The neural policy selects **which virtual cluster**, not an arbitrary individual
node. That is Eq. 4. The selected VC's deterministic scheduler picks the actual
GPU slots and their owning nodes. Historical node/partition IDs do not constrain
new job placement. Original node IDs are used only to reconstruct warm overlap
and the retrospective historical-log comparison.

With known lengths, a slot calendar can reserve each job's future execution at
arrival. Earlier arrivals reserve first, ordered by submission time then job ID.
Later jobs cannot overtake an earlier reservation on the same GPU. The next
policy call occurs at the next arrival, including another job at the same
timestamp. There is no artificial one-minute wait.

Following the branch-wise interpretation of Eqs. 5 and 8, a multi-GPU job may
start its branches at different times. Its turnaround ends only when the last
branch finishes. All branches last JL and use distinct GPUs. This is not the
same as requiring every GPU of an MPI/gang job to start simultaneously.

## Deliberate exceptions and remaining non-equivalences

### 1. Power model: intentionally retained at the user's request

The paper's illustrative conversion assumes a fixed 600-W GPU. This code keeps
identified allocated-node power profiles and the existing May-fitted fallback
power estimator. It does not add CPU/memory component power to node totals.
Reconstructed 20-second sample alignment and the existing interpolation/quality
threshold are unchanged.

For staggered GPU branches, the job's total profile is divided equally among
its branches. Each branch's copy is shifted to its execution start. This
preserves execution energy rather than multiplying a whole-node profile by
the number of GPUs. Equal splitting is an assumption: the data cannot identify
each GPU's actual power separately.

Emissions are integrated in kg and converted to **grams before the logarithm**.
The selected unit matters to this nonlinear reward; it is not a harmless
display-only conversion. Eq. 8 itself omits an explicit power/unit conversion,
so its numerical reward scale cannot be claimed identical to this physical-power
adaptation. Raw kg, transformed carbon reward and QoS are separately recorded.

Raw W units and extraction sums were checked in the existing dataset audit.
Shared-node job attribution, absent per-sample timestamps in the tables, and
estimated/interpolated profiles still prevent verified physical-emissions
claims. Trace-derived and estimated job counts/emissions are reported separately.
Synthetic VC factors are not measured differences between M100 nodes.

### 2. Huber instead of the paper's squared TD loss: intentional

Algorithm 1 line 14 uses squared error. The implementation retains PyTorch
`smooth_l1_loss` (Huber, beta=1), as requested. Gradient norms are checked and
logged; the old extra gradient clipping was removed to avoid an unrequested
change to the printed optimization procedure.

### 3. M100 resources are not the paper's Helios resources

Eight VCs are retained, but Helios's GPU/day capacities and identifiers are
unavailable in M100. The present May-derived partition is:

`[256, 103, 103, 103, 102, 102, 102, 102]` logical nodes.

At the configured four GPUs per node, that is 973 nodes / 3,892 logical GPUs,
not additional invented hardware. One VC is large enough for the largest
observed May job; remaining nodes are divided evenly. Eight equal VCs would
make 1,024-GPU May jobs impossible to place. Large jobs consequently have fewer
legal VC actions. The paper does not supply an M100 partition to reproduce.

973 is a pool inferred from observed May nodes, not a verified inventory of
resources available to every user at every instant. Reservations, CPU/memory,
interconnect topology, software compatibility and administrative eligibility
are not enforced. The paper's independent-job/GPU model is implemented; this
is not proof that its counterfactual schedules are deployable on an HPC system.

### 4. Incomplete GPU requests require a disclosed data adaptation

Positive integral GPU requests not exceeding allocated_nodes * 4 are used as
given. Unknown requests use allocated_nodes * 4 and are labeled
`missing_gpu_proxy`. Known zero-GPU jobs are retained using the same conservative
resource proxy and labeled `cpu_only_proxy`; they are not described as real GPU
jobs. Inconsistent positive requests fail validation, rather than being silently
corrected. Whole-day eligibility records those failures if encountered.

May 1 / 16 / 22 have respectively 1,854 / 1,099 / 192 missing-GPU proxy jobs,
and 1 / 5 / 27 CPU-only proxy jobs. These are material assumptions, not rare
rounding errors. Separate requested-GPU-only experiments would be needed for a
strict GPU-workload claim. Automatically discarding them now would change the
approved workload and could make performance look better by omitting jobs.

PREEMPTED records remain excluded because the reference is nonpreemptive.
Other recorded failures, cancellations and timeouts remain modeled executions,
with state counts logged. A simulated "completed" job means its recorded
execution finished, not that the user's computation succeeded. The paper does
not specify an equivalent failure/censoring rule, so workload equivalence is
not claimed. GPU-only placement also does not preserve every recorded CPU/node
allocation constraint.

### 5. Known job length is a reference assumption, not an online predictor

The tables contain `run_time`, exactly `end_time - start_time`, in seconds.
`time_limit` is a requested upper bound in minutes, not job length. The strict
reference supplies recorded duration as JL. No runtime predictor is fitted or
used in the new path. The old Request field name `predicted_runtime` remains
for saved-data compatibility but receives the known duration in new preparation.

This matches the paper's supplied-JL state, but historical measured duration is
not automatically known to a real scheduler. Its portability across slots is
also an assumption. Production scheduling requires user estimates/predictions
and, for real multi-node jobs, a gang-execution model. Neither is silently
substituted for the paper reference.

### 6. Warm-state reconstruction is incomplete

Available pre-case running work is loaded, and shared physical nodes are
reserved once until their final overlapping historical job releases them.
Without allocated GPU IDs, all GPU slots on such nodes are conservatively
reserved. The paper's exact warm per-GPU allocation cannot be reconstructed.

The prepared tables also omit some month-boundary carry-in jobs; the existing
dataset audit documents 387 / 697 / 376 excluded raw carry-ins for May / June /
July, including 14 June carry-ins still running on June 2. This change cannot
recover records absent from the prepared inputs. Thus the warm state is all
**available** running work, not proven complete production occupancy. Historical
pending jobs submitted before the case are not invented or requeued.

### 7. Some paper conventions are ambiguous; choices are explicit

- Eq. 16 says divide Q by its modulus; Algorithm 1 uses Z(Q). Standardization
  across legal actions is retained as explicitly requested and consistent with
  Algorithm 1, not claimed identical to every interpretation of Eq. 16.
- Eq. 15 does not specify the population/window for mu and sigma. We use each
  learner's current training minibatch, population std, with an epsilon guard.
  No June statistics enter normalization. Evaluation reports raw objectives.
- The prose says independent buffers/experiences, while Algorithm 1 depicts one
  D and a common integrated action loop. We implement the common action loop
  with independent buffers, sampling RNGs and learner-specific scalar rewards.
- Algorithm 1 prints tau weighting the *old* target. The default follows that
  literally, even though conventional Polyak implementations often use the
  opposite naming. Legacy model loading preserves its old convention; old
  admission experiments cannot resume as routing experiments.

The strict Eq. 3 state does **not** include current CI, a CI forecast, queued
work summaries or future power, despite broader system descriptions discussing
CI inputs. The carbon curve settles rewards; arrival time can encode a
repeatable daily pattern. Adding causal CI/queue features could help across
different May/June days, but would be an explicitly labeled extension, not
something silently inserted into the paper state.

### 8. Study protocol differs because May-to-June generalization was requested

The paper trains selected day-specific cases repeatedly and evaluates those
cases. Here daily-case machinery is retained, but selection mixes eligible
May 1-21 days and validates on eligible May 22-26 days. Final fresh ensembles
train across all eligible May days. June is outside power fitting, RL updates,
normalization and checkpoint/weight selection. A fixed 0.1-resolution ensemble
grid is frozen from May before its June evaluation; a best June grid point is
not advertised as a preselected deployment policy.

Default training is **800 complete daily cases per phase/seed**. This replaces
the old 300,000-decision default because a paper iteration is a complete case
pass. The paper's heavier example uses 1,800 passes; 800 is not a claim of
M100 convergence or of enough exposure to every mixed May day. A bounded
`--steps N` diagnostic budget is still supported. No such run was launched.
Three seeds remain configured. Batch/replay/warm-up/T settings not specified
numerically by the paper are explicit local choices: 100k replay, 1,000 warm-up,
one update per decision, starting batch 128. CPU profiling may select batch
64/128 and 1/2/4 threads before an explicitly started run.

Entire days are excluded when original outcome/power records cross the month
boundary or a conservative policy-independent execution-tail bound exceeds
coverage. This prevents importing June execution outcomes into May training
or claiming savings from truncated jobs. It is stricter than merely testing
whether one favorable policy drains. Exclusions are recorded with job counts.
With current inputs, 14 May fitting days and May 22-23 validation days qualify;
16 May days qualify for final training. This is **not all May arrivals**.

The paper's exact GB half-hour CI series, Helios cases, original GPU placements,
authors' replay/batch settings and published result curves are not reproduced.
Five-minute IT-NO Electricity Maps data and full-tail integration replace those
inputs. Interpolation/finer timestamps do not by themselves prove more native
carbon information or guarantee a scheduling improvement.

## Empirical evidence

Commands use the verified Python 3.12 interpreter. Run from the project root:

```bash
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -m pytest -q
PYTHONPATH=. /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -B tests/verify_vc.py
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 train.py --help
git diff --check
```

The regression suite passed **62 tests**. A nonfatal joblib
warning reports unavailable physical-core detection under the sandbox; it does
not indicate a failed numerical check. Bounded synthetic learning diagnostics
use three seeds: carbon-heavy and QoS-heavy agents learn different correct VC
choices in a hand-controlled trade-off. Resume tests compare bit-identical
weights/Adam/replay behavior after a simulated interruption.
An additional bounded end-to-end test uses fabricated May/June records to
verify May freezing before evaluation and no repeated June evaluation on resume.
Those artificial test records are not the held-out June dataset.

The real-data diagnostic does not refit predictors or train networks. It reads
the existing selection job/power fixture, verifies its May-only fitting cutoff,
checks job-table content hashes, and explicitly replaces the old cached carbon
with the current CSV. This is a
read-only integration fixture, not reuse of the old carbon cache as new data.
Raw-table preparation is separately tested with synthetic May/June rows:
June's extreme power values cannot affect the fitted May power model.

Carbon SHA-256:
`fecaeab576fbfa2c04c2d0fcc54494e93f5d2bb74116d0d3bcb4b744e2390d2f`.
Detected bin width: **300 seconds**. New normal preparation uses `*_vc_v3.pkl`
and fingerprints the carbon CSV as well as all job tables. Old v2 caches,
checkpoints and completed reports are not modified.

### Real May routing simulations, not trained-model results

Carbon below is **cohort-only provisional kg**, including synthetic VC factors.
Fixed warm energy is separately accounted in the evidence JSON.

| Case day | Routing policy | Jobs / completed / decisions | Cohort kg | Mean paper QoS |
|---|---|---:|---:|---:|
| May 1 | Earliest finish | 2,763 / 2,763 / 2,763 | 4900.981 | 1.000000 |
| May 1 | Lowest VC factor | 2,763 / 2,763 / 2,763 | 4685.955 | 0.081387 |
| May 1 | Round robin | 2,763 / 2,763 / 2,763 | 4911.515 | 0.986417 |
| May 16 | Earliest finish | 3,140 / 3,140 / 3,140 | 1893.322 | 0.998816 |
| May 16 | Lowest VC factor | 3,140 / 3,140 / 3,140 | 1819.744 | 0.110268 |
| May 16 | Round robin | 3,140 / 3,140 / 3,140 | 1897.569 | 0.915508 |
| May 22 | Earliest finish | 3,905 / 3,905 / 3,905 | 1442.948 | 0.999773 |
| May 22 | Lowest VC factor | 3,905 / 3,905 / 3,905 | 1462.608 | 0.109392 |
| May 22 | Round robin | 3,905 / 3,905 / 3,905 | 1471.632 | 0.922374 |

All **29,424** simulated job executions are accounted for, with zero unfinished
jobs. An independent per-GPU sweep checks nonoverlap and FIFO. A second
integration implementation recomputes branch energy/carbon from stored
placements. Constant-CI tests prove shift-invariant energy/emissions for equal
VC factors; varying-CI tests cross both power and carbon boundaries.

These results show that VC choices affect both objectives. They do not prove
that an untrained or future trained ensemble beats any baseline. In particular,
the lowest-factor heuristic can reduce service quality drastically and can
even increase total carbon through queue-induced timing changes.

Detailed numerical evidence, source hashes, request/power cohorts and all May
eligibility decisions are in `results/vc-implementation-verification/evidence.json`.
That generated file is Git-ignored; this human-readable audit is source material.

## Checkpoint/storage and compatibility

The Eq. 3 state has 11 floats for eight VCs, versus 330 in the old controller.
At 100k capacity, measured replay-array allocation is **11,300,000 bytes per
learner**, 33,900,000 bytes for three, before network/optimizer/placement state.
That is not a promise that an entire checkpoint is only that size.

One atomic ensemble checkpoint contains all learners, RNGs, optimizer/replay
state and compact mutable scheduling position. It does not embed job power
arrays, carbon or predictors. Atomic replacement retains the prior complete
checkpoint if a write fails. Inference exports contain only network/config and
topology; tests verify identical Q scores and smaller file size.

Old 330-state admission models cannot be converted into 11-state VC policies by
resuming their weights: action index meanings, reward and discount clocks also
changed. New run IDs, preparation versions and protocol guards prevent mixing
them. No successful old checkpoint was deleted to make this change.

## What remains unverified

- No production ensemble has been trained on this implementation.
- No new convergence, carbon/QoS frontier advantage or published savings is claimed.
- The new full-size power-fitting/preparation path was not rerun during this
  change; its logic is covered by the raw-table fixture and unchanged power
  identification, while real scheduling tests use existing May-fitted power.
- Exact warm occupancy, per-job physical power and real gang-job feasibility
  cannot be established from the present tables alone.
- Real June evaluation is implemented but was deliberately not executed during this
  implementation audit. A future run must freeze May choices first.

The previous admission-model results are historical evidence about a different
experiment; they neither validate nor invalidate this routing model's eventual
performance.
