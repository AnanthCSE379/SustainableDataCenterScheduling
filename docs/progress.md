# What has actually happened

## October 19: virtual-cluster routing implemented, no production training

The maintained path is now arrival-driven VC routing with FIFO GPU/node
assignments, paper observations, known recorded job lengths, multiplicative
per-job rewards, reward standardization and shared-action three-agent co-training.
Gamma is .99 per job; exploration decays per daily case. Trace-based power and
Huber loss are retained. The default budget is 800 daily-case passes, not the
old 300,000 admission decisions. Existing run artifacts were preserved.

See [the paper implementation audit](paper_implementation_audit.md) for the
equation mapping, remaining non-equivalences and their justifications. The
regression suite passed 62 checks, and nine real-May simulations accounted for
29,424 job executions. These are implementation checks, not a trained-model
performance result. No new June evaluation was performed.

The records below describe earlier versions/runs and are retained as history;
their descriptions of the then-current simulator are not the current design.

## October 19 review — no new training

The separate `may-fresh-20261018-overnight` run completed all 3.6 million
decisions and June evaluation. Its results do not reproduce the paper's
benefit. The older interrupted run described below is `may-d3qn-v1`.

Requested next-run settings were changed to gamma 0.99 and multiplicative
exploration (0.4 initially, factor 0.995 per completed workload episode, floor
0.1). Episode counts are checkpointed; legacy saved configurations preserve
their original gamma and linear exploration. Existing run artifacts were not
rewritten, and no scheduling training was launched.

Q-score standardization, Huber loss and trace/estimated-power identification
remain unchanged. The paper's synthetic per-VC carbon multiplier range 1–1.2
is retained as a design requirement, but still requires the unimplemented
virtual-cluster environment. Runtime inputs remain undecided. The existing
minute-based discount clock and multi-day episodes are not equivalent to the
paper's job-transition/case-iteration clock merely because gamma now matches.

The small reported savings are not a kg-versus-g or reward-normalization
reporting artifact. Recalculation from saved raw emissions gives:

| Carbon-heavy agent, four-hour budget | Backfill kg | Agent kg | Reduction kg | Reduction % |
| --- | ---: | ---: | ---: | ---: |
| Seed 0, four June windows combined | 19,431.472 | 19,361.581 | 69.891 | 0.3597 |
| Seed 1, four June windows combined | 19,431.472 | 19,441.418 | -9.946 | -0.0512 |
| Seed 2, four June windows combined | 19,431.472 | 19,353.009 | 78.462 | 0.4038 |

These are provisional modeled kg, not verified physical emissions. The
positive carbon-heavy cases have worse service quality. This calculation sums
the four saved June windows for each seed at a fixed budget; it does not select
a different policy on each window.

Fixed historical running jobs do dilute the percentage somewhat: remaining
warm-job emissions are 1,530.956 / 1,231.533 / 0 / 1,785.831 kg on June
2 / 9 / 16 / 23. They were computed read-only from the cached original
carbon/outcome profiles by subtracting each warm job's emission integral at
window start from its integral at completion. Subtracting the same fixed
background from both sides raises seed 2's four-hour saving only to 0.5272%
of the newly scheduled cohort's emissions, not to a paper-sized improvement.

For the previously discussed June 9 seed-1 combination (0.1, 0.8, 0.1),
backfill is 4,927.477 kg and the candidate 4,926.689 kg: a difference of
0.788 kg, or 0.015995%. Removing fixed warm emissions raises the percentage
only to 0.021324%. QoS is 0.28660 versus 0.29590. This is a retrospective
evaluation example, not a policy selected before the June test.

Reward scaling could still influence which policy is learned. It does not
change the percentage computed afterward as `(baseline - agent) / baseline`.

Verification: `python3 -B -m pytest -q` passed all 36 regression tests after
correcting a missing manifest in the new fake-environment test fixture. Checks
cover per-episode exploration, its floor, checkpoint equivalence, legacy
schedule preservation and training-loop wiring without a network update.
The data, environment and evaluation source hashes still match the completed
run, confirming that power processing and Q-score combination were not changed.

## Implemented and tested

The project loads the job records and carbon series, predicts job duration and
power, simulates a node-limited cluster, and trains three versions of a D3QN
scheduler. They favor carbon savings, balance both objectives, or favor waiting
time. Evaluation compares them and their combinations with simple schedulers.

The main code is now five files under `src/`. The test suite checks the learning
equations, resource limits, carbon calculations, future-information isolation,
saved-model resume and loading checkpoints made before the folder simplification.

## Results so far

All three initial agents finished 300,000 May decisions. On the May validation
days, none demonstrated a strict carbon reduction at equal or better average
slowdown. Further training often performed worse than the earlier selected model.
The full numerical analysis is preserved in
`results/archive/notes/may_selection_complete_report.md`.

Final refits completed seeds 0 and 1, plus the carbon-heavy agent for seed 2.
Seed 2's balanced agent reached 160,000 decisions before a checkpoint write
failed. Its previous checkpoint remains available. Training is currently stopped
and the automatic follow-up is paused. The third seed and final combined report
are not complete. Do not interpret the existence of model files as success.

The saved error is in `results/may-d3qn-v1/status.json`. At simplification time,
the disk had about 5.1 GiB available and existing checkpoints occupied about
5.9 GiB. These large snapshots warrant attention, but the write error alone does
not prove disk space was the cause. No successful checkpoints were deleted.

## Limits of the experiment

- Training and tuning use May; June is evaluation only.
- Cooling and facility-power files are preserved but unused.
- Missing resource requests are represented using recorded allocations.
- Missing power profiles are estimated from training data.
- The October 18 [dataset audit](dataset_verification.md) verified raw IPMI units
  and extraction sums. Shared-node attribution, missing samples and the facility
  counter scale remain unresolved; carbon totals are still provisional rather
  than verified physical savings. July carbon data is absent.

## Folder simplification

Data and model files were preserved. `artifacts/` was renamed to `results/`.
Old diagnostic reports and smoke-run outputs are under `results/archive/`.
Empty placeholder folders were removed. Old saved objects still load through a
small compatibility mapping in `src/__init__.py`; no duplicate source tree is kept.

Training was not restarted as part of this reorganization. Before resuming, check
the checkpoint-write failure and available storage. The new command is
`python train.py --background --resume` with Python 3.12.
