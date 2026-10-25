# Current reward design

The business objective is lower provisional carbon with good job service. The
learning feedback adds reference centering and bounded congestion shaping.
These are different quantities: a larger shaped reward is not itself a carbon saving.

## Business objective

```text
QoS = runtime / (runtime + maximum GPU-branch wait)
utility = -carbon_weight × actual_carbon_kg / C0 + QoS_weight × QoS
```

`C0` is a positive constant fitted once from eligible May 1–21 jobs whose recorded
execution also finishes before May 22. It remains frozen through model selection,
final May fitting, evaluation and resume. The recorded value is
**1.0772212077572032 provisional kg/job**, using 64,314 fitting jobs.

For a complete fixed cohort, summed utility is exactly a weighted total-carbon
cost plus job count times mean QoS. Moving an identical carbon total between
jobs cannot artificially improve that sum. Checkpoint selection uses unshaped
utility and the service gates, not shaping bonuses.

The three agent preferences stay `(1.8,0.2)`, `(1,1)` and `(0.2,1.8)` for
carbon-heavy, balanced and QoS-heavy respectively. Gamma stays **0.99 per arrival**;
Huber loss and standardized ensemble Q scores are retained. Minibatch reward
normalization remains disabled.

## Learning feedback

For the same job under every route/history, compute reference carbon by executing
its unchanged power profile at submission time with the mean frozen VC factor.
The reference does not depend on the selected route or simulated reservations.

```text
centered_reward = carbon_weight × (reference_kg - actual_kg) / C0
                + QoS_weight × (QoS - 1)

pressure_v = mean positive reservation-release horizon per GPU in VC v
z = RMS(pressure_v across VCs) / 3600 seconds
Phi = -0.1 × z / (1 + z)
shaping = gamma × Phi(next_state) - Phi(current_state)

learning_reward = centered_reward + shaping
```

The potential uses only already-made reservations. Its pressure features are
visible to the policy. True terminal potential is zero; a checkpoint or budget
cutoff is not a terminal state. No extra bonus rewards switching VCs or equal
action counts. Repeatedly choosing a VC can be correct when its outcomes are good.

Reference offsets are policy-independent for a fixed arrival sequence/length.
The discounted shaping sum equals minus the initial potential. Thus complete
schedules receive the same return offset under all routes from the same initial
case. This follows the potential-difference construction in
[Ng, Harada and Russell](https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf),
and is checked empirically by the current reward regressions.

This does not prove neural learning converges or becomes faster. Gamma's horizon
remains short: its half-life is about 69 arrival decisions, not minutes. Unknown
job energy, incomplete reservation-state representation and ensemble learning
can still cause failure. Reference power/future CI settle offline rewards; they
are not exposed as policy forecasts.

## Service and accounting protection

- When an alternative exists, mask routes giving this job QoS below **0.95**.
  This is an engineering bound, not a measured M100 SLA.
- If no VC meets the bound, retain minimum-wait ties and log fallback/excess wait.
  Do not omit the job or pretend the violation was avoided.
- Validate excess wait job by job against earliest-finish. A better average or
  fewer total violations cannot hide newly worse jobs.
- Account for every admitted job and its entire execution. Missing tails cannot
  produce accepted metrics or apparent carbon savings.

No arbitrary huge penalty or fake physical degradation is added. The reservations
already create real consequences inside the simulator; shaping supplies earlier
feedback without changing the underlying discounted route ranking.

## Recorded evidence, not trained-model improvement

Two May fitting days (May 1 and May 16) contained 5,903 unique jobs. Three fixed
heuristics produced 17,709 decisions, followed by identical-action unshaped replays.
Assignments, carbon, energy, QoS, service excess and business utility matched exactly.

| Fitting day | Policy | Raw balanced reward std | Centered reward std |
|---|---|---:|---:|
| May 1 | Earliest-finish | 7.623831 | 0.616502 |
| May 1 | Lowest-carbon-factor | 7.971544 | 0.408012 |
| May 1 | Round-robin | 8.188858 | 0.351139 |
| May 16 | Earliest-finish | 4.991454 | 0.247768 |
| May 16 | Lowest-carbon-factor | 4.790138 | 0.315298 |
| May 16 | Round-robin | 5.064208 | 0.251611 |

Centering reduced cross-job reward standard deviation by **91.9–95.7%**. This is
not TD-error variance, gradient variance or demonstrated RL performance. Residual
large rewards remain; they were not clipped away.

Of 294 deterministic offline probes, 279 had equal immediate QoS across legal
routes. Agent preferences disagreed on immediate best route in only five probes.
That does not establish optimal long-horizon agreement or justify artificial variety.

Current checks live in `tests/test_rewards.py`, with pipeline gates in
`tests/test_training.py` and observation checks in `tests/test_environment.py`:

```bash
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -B -m pytest -q
```

Detailed historical numerical evidence remains in `results/reward-shaping-v4/`.
The longer reports and one-off reproduction scripts are preserved in
`results/archive/structure-cleanup-20261025.tar.gz`, not maintained as extra commands.

Production training is paused. A future bounded May comparison should isolate
raw reward, centering only, shaping only and both with identical state/budgets.
No such real-workload training was launched by this cleanup. June is previously
inspected development data. Absolute emissions remain provisional, particularly
because power attribution and synthetic VC multipliers are unresolved assumptions.
