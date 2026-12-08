"""Kubernetes-style Filter-Score scheduler baseline (spatial and spatio-temporal).

Implements the two-stage scheduling pipeline used by Kubernetes (`kube-scheduler`,
KEP-624 Scheduling Framework) and production carbon-aware cluster schedulers:

Stage 1 (Filter):
    - Hard capacity filter: exclude any VC with ``vc_capacities[v] < job.gpus``.
    - Optional immediate-fit filter (``prefer_idle_filter=True``): if at least
      one feasible VC can start the job immediately with zero wait, filter to
      those immediately free VCs; otherwise fall back to all feasible VCs so no
      job is dropped.

Stage 2 (Score):
    - Weighted normalized sum of static plugin scores in ``[0, 1]`` over all
      VCs surviving Stage 1:
        * CarbonCleanliness: ``(f_max - f_v) / max(f_max - f_min, 1e-9)``
        * NodeResourcesFit (LeastAllocated / MostAllocated):
          ``clip((idle_v - g_j) / C_v, 0, 1)`` (or ``1 - ...`` if ``bin_pack``)
        * QueueingQoS: ``runtime / (runtime + wait_v)``
    - Deterministic tie-breaking: lowest VC carbon factor (when ``w_carbon > 0``),
      then lowest VC index.

Optional Spatio-Temporal Extension (``allow_defer=True``):
    - Evaluates valid deferral horizons ``h`` from ``env.defer_horizons`` for
      eligible jobs (``runtime >= min_defer_runtime`` and
      ``gpu_hours >= defer_threshold_gh``) via a static carbon/congestion/QoS
      scoring plugin:
          ``score(h) = w_defer_ci * (-delta_win_h)
                       - w_defer_occ * occ_h^2
                       - w_defer_qos * (h / (h + runtime))``
      and defers to the highest-scoring horizon if ``score(h) > defer_min_net_gain``.

Operates directly on ``SchedulingEnv`` via ``rollout(env, policy)`` with zero
modifications to core environment or evaluation code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np

from .environment import SchedulingEnv


@dataclass(frozen=True)
class FilterScoreConfig:
    """Configuration for Kubernetes-style Filter-Score scheduling."""

    name: str
    w_carbon: float = 0.5
    w_load: float = 0.3
    w_wait: float = 0.2
    prefer_idle_filter: bool = True
    bin_pack: bool = False
    # Optional spatio-temporal deferral extension
    allow_defer: bool = False
    defer_threshold_gh: float = 16.0
    min_defer_runtime: float = 3600.0
    w_defer_ci: float = 1.0
    w_defer_occ: float = 0.20
    w_defer_qos: float = 0.15
    defer_min_net_gain: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class FilterScorePolicy:
    """Two-stage Filter-Score scheduler compatible with ``src.evaluate.rollout``."""

    def __init__(self, config: FilterScoreConfig):
        if config.w_carbon < 0 or config.w_load < 0 or config.w_wait < 0:
            raise ValueError("plugin weights must be non-negative")
        if (config.w_carbon + config.w_load + config.w_wait) <= 0.0:
            raise ValueError("at least one VC plugin weight must be positive")
        self.config = config

    def _vc_wait_seconds(
        self, env: SchedulingEnv, vc: int, earliest: float, demand: int, idle_v: float
    ) -> float:
        """Exact wait time (seconds) before `demand` GPUs can start on `vc`."""
        bookings = env.slot_bookings[vc]
        if not bookings and idle_v >= demand:
            return 0.0
        if not bookings:
            rel = env.releases[vc]
            kth = (
                float(rel.min())
                if demand == 1
                else float(np.partition(rel, demand - 1)[demand - 1])
            )
            return max(0.0, kth - earliest)
        _, starts, _ = env._preview_vc(vc, earliest)
        return max(0.0, float(starts.max()) - earliest)

    def _defer_window_deltas(
        self, env: SchedulingEnv, now: float, runtime: float
    ) -> list[float]:
        """Relative future window CI deltas ``(mean_ci(t+h) - mean_ci(t)) / mean_ci(t)``."""
        if (
            env._window_forecast is not None
            and abs(now - env.jobs[env.cursor].request.submit) <= 1e-6
        ):
            return [float(x) for x in env._window_forecast[env.cursor, 1:]]
        hours = max(runtime / 3600.0, 1e-9)
        base_mean = (
            float(
                env.carbon.integrate_hours(
                    now, now + runtime, allow_wrap=env.allow_carbon_wrap
                )
            )
            / hours
        )
        denom = max(base_mean, 1.0)
        deltas: list[float] = []
        for h in env.defer_horizons:
            fut_mean = (
                float(
                    env.carbon.integrate_hours(
                        now + h, now + h + runtime, allow_wrap=env.allow_carbon_wrap
                    )
                )
                / hours
            )
            deltas.append((fut_mean - base_mean) / denom)
        return deltas

    def _maybe_pick_defer(self, env: SchedulingEnv, mask: np.ndarray) -> int | None:
        """Evaluate temporal deferral plugins; return action index or None."""
        cfg = self.config
        if not cfg.allow_defer or not env.defer_horizons:
            return None
        job = env.jobs[env.cursor]
        if job.runtime < cfg.min_defer_runtime:
            return None
        gh = float(job.gpus) * (float(job.runtime) / 3600.0)
        if gh < cfg.defer_threshold_gh:
            return None

        num_vcs = env.num_vcs
        nh = len(env.defer_horizons)
        defer_mask = mask[num_vcs : num_vcs + nh]
        if not defer_mask.any():
            return None

        now = max(float(job.request.submit), float(env.time))
        d_wins = self._defer_window_deltas(env, now, float(job.runtime))

        if env._track_future_occ:
            occ_feats = env._future_occupancy_features(now)
            occ_vals = [0.5 * (occ_feats[i] + occ_feats[nh + i]) for i in range(nh)]
        else:
            occ_vals = [0.0] * nh

        best_action: int | None = None
        best_score = float(cfg.defer_min_net_gain)
        rt = max(float(job.runtime), 1e-9)
        for i, h in enumerate(env.defer_horizons):
            if not defer_mask[i]:
                continue
            ci_gain = -float(d_wins[i])
            occ_pen = float(occ_vals[i]) ** 2
            qos_pen = float(h) / (float(h) + rt)
            score = (
                cfg.w_defer_ci * ci_gain
                - cfg.w_defer_occ * occ_pen
                - cfg.w_defer_qos * qos_pen
            )
            if score > best_score + 1e-12:
                best_score = score
                best_action = num_vcs + i
        return best_action

    def score_vcs(self, env: SchedulingEnv) -> tuple[list[int], dict[int, float]]:
        """Run Stage 1 Filter and Stage 2 Score over VCs; return ``(survivors, scores)``."""
        cfg = self.config
        job = env.jobs[env.cursor]
        now = max(float(job.request.submit), float(env.time))
        demand = int(job.gpus)
        runtime = max(float(job.runtime), 1e-9)
        mask = env.mask()
        vc_caps = env._vc_caps_list

        feasible = [v for v in range(env.num_vcs) if mask[v]]
        if not feasible:
            raise RuntimeError(f"no feasible VC for job {job.job_id} ({demand} GPUs)")

        idle = env._idle_gpus_per_vc(now)
        waits: dict[int, float] = {}
        for v in feasible:
            waits[v] = self._vc_wait_seconds(env, v, now, demand, idle[v])

        if cfg.prefer_idle_filter:
            immediate = [v for v in feasible if waits[v] <= 1e-9]
            survivors = immediate if immediate else feasible
        else:
            survivors = feasible

        factors = env.factors
        f_min = float(factors.min())
        f_max = float(factors.max())
        f_span = max(f_max - f_min, 1e-9)

        w_sum = cfg.w_carbon + cfg.w_load + cfg.w_wait
        wc = cfg.w_carbon / w_sum
        wl = cfg.w_load / w_sum
        ww = cfg.w_wait / w_sum

        scores: dict[int, float] = {}
        for v in survivors:
            s_carbon = (f_max - float(factors[v])) / f_span
            free_after = max(0.0, min(1.0, (idle[v] - demand) / float(vc_caps[v])))
            s_load = (1.0 - free_after) if cfg.bin_pack else free_after
            s_qos = runtime / (runtime + waits[v])
            scores[v] = wc * s_carbon + wl * s_load + ww * s_qos
        return survivors, scores

    def act(self, env: SchedulingEnv) -> int:
        mask = env.mask()
        defer_act = self._maybe_pick_defer(env, mask)
        if defer_act is not None:
            return defer_act

        survivors, scores = self.score_vcs(env)
        prefer_clean_tie = self.config.w_carbon > 0.0
        best_vc = max(
            survivors,
            key=lambda v: (
                round(scores[v], 12),
                -float(env.factors[v]) if prefer_clean_tie else 0.0,
                -v,
            ),
        )
        return int(best_vc)


def standard_filter_score_suite() -> list[FilterScoreConfig]:
    """Curated K8s Filter-Score variants for June validation sweep.

    Covers:
      1. Pure Kubernetes defaults (`LeastAllocated`, `MostAllocated` bin-packing).
      2. Spatial carbon-aware Filter-Score (`k8s_carbon_balanced`, `k8s_carbon_heavy`,
         `k8s_carbon_wait_tradeoff` without immediate-fit filter).
      3. Spatio-temporal carbon-aware Filter-Score (`k8s_st_...`) with static
         deferral plugins over the same 7 horizons as Exp10 and Carbon-Aware EASY.
    """
    return [
        # Standard K8s spatial schedulers (no carbon awareness)
        FilterScoreConfig(
            name="k8s_least_allocated",
            w_carbon=0.0,
            w_load=0.7,
            w_wait=0.3,
            prefer_idle_filter=True,
            bin_pack=False,
        ),
        FilterScoreConfig(
            name="k8s_most_allocated",
            w_carbon=0.0,
            w_load=0.7,
            w_wait=0.3,
            prefer_idle_filter=True,
            bin_pack=True,
        ),
        # Spatial carbon-aware K8s Filter-Score plugins
        FilterScoreConfig(
            name="k8s_carbon_balanced",
            w_carbon=0.5,
            w_load=0.25,
            w_wait=0.25,
            prefer_idle_filter=True,
        ),
        FilterScoreConfig(
            name="k8s_carbon_heavy",
            w_carbon=0.8,
            w_load=0.1,
            w_wait=0.1,
            prefer_idle_filter=True,
        ),
        FilterScoreConfig(
            name="k8s_carbon_only_idle",
            w_carbon=1.0,
            w_load=0.0,
            w_wait=0.0,
            prefer_idle_filter=True,
        ),
        FilterScoreConfig(
            name="k8s_carbon_wait_soft",
            w_carbon=0.5,
            w_load=0.1,
            w_wait=0.4,
            prefer_idle_filter=False,
        ),
        FilterScoreConfig(
            name="k8s_carbon_wait_strong",
            w_carbon=0.7,
            w_load=0.05,
            w_wait=0.25,
            prefer_idle_filter=False,
        ),
        # Spatio-temporal carbon-aware K8s Filter-Score (static deferral plugins)
        FilterScoreConfig(
            name="k8s_st_balanced_gh16",
            w_carbon=0.8,
            w_load=0.1,
            w_wait=0.1,
            prefer_idle_filter=True,
            allow_defer=True,
            defer_threshold_gh=16.0,
            min_defer_runtime=3600.0,
            w_defer_ci=1.0,
            w_defer_occ=0.20,
            w_defer_qos=0.15,
            defer_min_net_gain=0.02,
        ),
        FilterScoreConfig(
            name="k8s_st_aggressive_gh16",
            w_carbon=0.8,
            w_load=0.1,
            w_wait=0.1,
            prefer_idle_filter=True,
            allow_defer=True,
            defer_threshold_gh=16.0,
            min_defer_runtime=3600.0,
            w_defer_ci=1.0,
            w_defer_occ=0.20,
            w_defer_qos=0.05,
            defer_min_net_gain=0.0,
        ),
        FilterScoreConfig(
            name="k8s_st_qos_guard_gh16",
            w_carbon=0.8,
            w_load=0.1,
            w_wait=0.1,
            prefer_idle_filter=True,
            allow_defer=True,
            defer_threshold_gh=16.0,
            min_defer_runtime=3600.0,
            w_defer_ci=1.0,
            w_defer_occ=0.25,
            w_defer_qos=0.25,
            defer_min_net_gain=0.05,
        ),
        FilterScoreConfig(
            name="k8s_st_carbon_only_gh16",
            w_carbon=1.0,
            w_load=0.0,
            w_wait=0.0,
            prefer_idle_filter=True,
            allow_defer=True,
            defer_threshold_gh=16.0,
            min_defer_runtime=3600.0,
            w_defer_ci=1.0,
            w_defer_occ=0.0,
            w_defer_qos=0.0,
            defer_min_net_gain=0.0,
        ),
    ]
