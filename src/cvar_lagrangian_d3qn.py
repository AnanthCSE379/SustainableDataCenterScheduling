"""CVaR-Constrained Primal-Dual Lagrangian Action-Conditioned D3QN Scheduler.

Implements a Constrained MDP (CMDP) scheduler that maximizes energy-weighted
carbon savings subject to a Conditional Value-at-Risk (CVaR_alpha) upper bound
on per-job tail latency / QoS shortfall:

    max_pi  E_pi[ sum_t r_carbon(s_t, a_t) ]
    s.t.    CVaR_alpha(C) <= d_max

Uses:
  1. Rockafellar-Uryasev (2000) variational CVaR decomposition:
         CVaR_alpha(C) = min_eta { eta + E[(C - eta)_+] / (1 - alpha) }
  2. Decoupled Dual-Critic Action-Conditioned Dueling Network (reusing
     ``BatchedActionConditionedDuelingNetwork`` with 2 heads: carbon critic Q_R
     and tail-excess cost critic Q_C) with exact joint-Lagrangian Double DQN
     bootstrapping:
         a* = argmax_{a' in A(s')} [ Q_R(s', a') - (lambda / (1 - alpha)) * Q_C(s', a') ]
  3. Dynamic replay-time re-evaluation of (c_t - eta)_+ from stored raw per-job
     costs c_t, eliminating stale-eta bias in off-policy replay.
  4. PID-damped projected dual ascent (Stooke et al., ICML 2020) on the exact
     undiscounted empirical episode CVaR_alpha.

Lives in its own standalone module with zero edits to existing core files.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .action_conditioned import BatchedActionConditionedDuelingNetwork
from .environment import SchedulingEnv
from .rewards import RunningStats


def empirical_var_cvar(costs: np.ndarray, alpha: float = 0.95) -> tuple[float, float]:
    """Compute exact empirical (VaR_alpha, CVaR_alpha) of a 1D array of costs."""
    arr = np.asarray(costs, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0, 0.0
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    sorted_c = np.sort(arr)
    n = sorted_c.size
    # Exact upper tail average using Rockafellar-Uryasev linear interpolation at alpha
    k_float = alpha * n
    k = min(n - 1, int(math.floor(k_float)))
    var = float(sorted_c[k])
    # Exact CVaR_alpha = (1 / ((1 - alpha) * n)) * [ ((k+1) - alpha*n)*c_k + sum_{i>k} c_i ]
    tail_weight = (k + 1) - k_float
    tail_sum = tail_weight * float(sorted_c[k]) + float(sorted_c[k + 1 :].sum())
    cvar = tail_sum / max((1.0 - alpha) * n, 1e-12)
    return var, float(cvar)


def extract_job_cost(info: dict, cost_mode: str = "qos_shortfall") -> float:
    """Extract per-job tail cost c_t >= 0 from SchedulingEnv step info."""
    if cost_mode == "qos_shortfall":
        return float(max(0.0, min(1.0, 1.0 - float(info["qos"]))))
    if cost_mode == "wait_hours":
        return float(max(0.0, float(info["wait_seconds"]) / 3600.0))
    raise ValueError(f"unknown cost_mode: {cost_mode!r}; expected 'qos_shortfall' or 'wait_hours'")


@dataclass
class CVaRLagrangianConfig:
    """Hyperparameters for CVaR-Constrained Lagrangian AC-D3QN."""

    # CVaR CMDP specification
    alpha: float = 0.95
    cvar_budget: float = 0.78  # d_max (e.g. 0.65 / 0.78 / 0.90 for qos_shortfall)
    cost_mode: str = "qos_shortfall"  # "qos_shortfall" or "wait_hours"
    # Primal-dual & VaR tracker
    lambda_init: float = 0.15
    lambda_max: float = 5.0
    lambda_lr: float = 0.05  # integral dual step size k_I
    pid_kp: float = 0.10  # proportional damping k_P
    pid_kd: float = 0.05  # derivative damping k_D
    eta_ema: float = 0.15  # EMA smoothing for VaR_alpha tracker eta
    dual_warmup_episodes: int = 10  # freeze lambda for first N episodes while critics warm up
    # Optional small base QoS weight (0.0 = pure textbook CVaR)
    base_cost_weight: float = 0.0
    # AC-D3QN architecture & optimizer (matching Exp10)
    hidden: tuple[int, ...] = (64, 64)
    heads: tuple[int, ...] = (64, 32)
    layer_norm: bool = True
    gamma: float = 0.99
    tau: float = 0.005
    learning_rate: float = 2e-4
    lr_min: float = 2e-5
    lr_total_episodes: int = 240
    batch_size: int = 256
    buffer_size: int = 200_000
    learning_starts: int = 2_000
    update_every: int = 16
    max_grad_norm: float = 10.0
    huber_delta: float = 1.0
    # Exploration
    epsilon_start: float = 0.35
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.985
    seed: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hidden"] = list(self.hidden)
        d["heads"] = list(self.heads)
        return d


class CVaRReplayBuffer:
    """Off-policy circular replay buffer storing raw per-job cost c_t for dynamic eta updates."""

    def __init__(self, capacity: int, state_dim: int, action_dim: int):
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.states = np.empty((self.capacity, self.state_dim), dtype=np.float32)
        self.actions = np.empty(self.capacity, dtype=np.int64)
        self.carbon_rewards = np.empty(self.capacity, dtype=np.float32)
        self.raw_costs = np.empty(self.capacity, dtype=np.float32)
        self.next_states = np.empty((self.capacity, self.state_dim), dtype=np.float32)
        self.next_masks = np.empty((self.capacity, self.action_dim), dtype=bool)
        self.terminated = np.empty(self.capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def add(
        self,
        state: np.ndarray,
        action: int,
        carbon_reward: float,
        raw_cost: float,
        next_state: np.ndarray,
        next_mask: np.ndarray,
        terminated: bool,
    ) -> None:
        i = self.pos
        self.states[i] = state
        self.actions[i] = int(action)
        self.carbon_rewards[i] = float(carbon_reward)
        self.raw_costs[i] = float(raw_cost)
        self.next_states[i] = next_state
        self.next_masks[i] = next_mask
        self.terminated[i] = 1.0 if terminated else 0.0
        self.pos = (i + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1

    def sample(
        self, batch_size: int, rng: np.random.Generator, device: torch.device
    ) -> dict[str, torch.Tensor]:
        idx = rng.integers(0, self.size, size=int(batch_size))
        return dict(
            states=torch.from_numpy(self.states[idx]).to(device),
            actions=torch.from_numpy(self.actions[idx]).to(device),
            carbon_rewards=torch.from_numpy(self.carbon_rewards[idx]).to(device),
            raw_costs=torch.from_numpy(self.raw_costs[idx]).to(device),
            next_states=torch.from_numpy(self.next_states[idx]).to(device),
            next_masks=torch.from_numpy(self.next_masks[idx]).to(device),
            terminated=torch.from_numpy(self.terminated[idx]).to(device),
        )


class CVaRLagrangianAgent:
    """Primal-dual CVaR-Constrained Action-Conditioned D3QN scheduler."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        vc_factors: Sequence[float],
        defer_horizons: Sequence[float],
        vc_capacities: Sequence[int] | None,
        config: CVaRLagrangianConfig,
        device: str | torch.device = "cpu",
    ):
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.vc_factors = tuple(float(f) for f in vc_factors)
        self.defer_horizons = tuple(float(h) for h in defer_horizons)
        self.vc_capacities = (
            tuple(int(c) for c in vc_capacities) if vc_capacities is not None else None
        )
        self.config = config
        self.device = torch.device(device)

        torch.manual_seed(config.seed)
        self.rng = np.random.default_rng(config.seed)

        # 2-head batched Action-Conditioned Dueling network:
        #   head 0 = Q_R (carbon reward critic)
        #   head 1 = Q_C (CVaR tail excess cost critic)
        self.online = BatchedActionConditionedDuelingNetwork(
            num_agents=2,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            vc_factors=self.vc_factors,
            defer_horizons=self.defer_horizons,
            vc_capacities=self.vc_capacities,
            hidden=tuple(config.hidden),
            heads=tuple(config.heads),
            layer_norm=bool(config.layer_norm),
        ).to(self.device)
        self.target = BatchedActionConditionedDuelingNetwork(
            num_agents=2,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            vc_factors=self.vc_factors,
            defer_horizons=self.defer_horizons,
            vc_capacities=self.vc_capacities,
            hidden=tuple(config.hidden),
            heads=tuple(config.heads),
            layer_norm=bool(config.layer_norm),
        ).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)

        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.learning_rate)
        self.buffer = CVaRReplayBuffer(config.buffer_size, self.state_dim, self.action_dim)
        self.carbon_stats = RunningStats()

        # Primal-dual & VaR state
        self.eta: float = 0.0  # VaR_alpha estimate
        self.eta_initialized: bool = False
        self.lam_integral: float = float(config.lambda_init)
        self.lam: float = float(config.lambda_init)
        self.prev_cvar: float | None = None
        self.episodes: int = 0
        self.updates: int = 0
        self.epsilon: float = float(config.epsilon_start)

    @property
    def lambda_eff(self) -> float:
        """Effective multiplier lambda / (1 - alpha) multiplying unscaled (C - eta)_+."""
        return float(self.lam / max(1.0 - self.config.alpha, 1e-6))

    @property
    def current_lr(self) -> float:
        lr_max = float(self.config.learning_rate)
        lr_min = float(self.config.lr_min)
        total = max(1, int(self.config.lr_total_episodes))
        progress = min(1.0, float(self.episodes) / float(total))
        return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))

    @torch.no_grad()
    def q_rc(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(Q_R(s, .), Q_C(s, .))`` arrays of shape ``(action_dim,)``."""
        s = torch.from_numpy(np.asarray(state, dtype=np.float32)).to(self.device)
        x = s.view(1, 1, self.state_dim).expand(2, 1, self.state_dim)
        out = self.online(x)[:, 0, :].cpu().numpy().astype(np.float64)
        return out[0], out[1]

    def lagrangian_scores(
        self, state: np.ndarray, mask: np.ndarray, lam_override: float | None = None
    ) -> np.ndarray:
        """Compute masked Lagrangian scores ``Q_R(s, a) - (lam / (1 - alpha)) * Q_C(s, a)``."""
        q_r, q_c = self.q_rc(state)
        lam_val = self.lam if lam_override is None else float(lam_override)
        lam_eff = lam_val / max(1.0 - self.config.alpha, 1e-6)
        scores = q_r - lam_eff * q_c
        return np.where(np.asarray(mask, dtype=bool), scores, -np.inf)

    def select_action(
        self,
        state: np.ndarray,
        mask: np.ndarray,
        *,
        explore: bool = False,
        lam_override: float | None = None,
    ) -> int:
        mask_arr = np.asarray(mask, dtype=bool)
        if explore and self.rng.random() < self.epsilon:
            legal = np.flatnonzero(mask_arr)
            return int(self.rng.choice(legal))
        return int(np.argmax(self.lagrangian_scores(state, mask_arr, lam_override=lam_override)))

    def act(self, env: SchedulingEnv) -> int:
        """Greedy evaluation interface compatible with ``src.evaluate.rollout``."""
        return self.select_action(env.observation(), env.mask(), explore=False)

    def observe_transition(
        self,
        state: np.ndarray,
        action: int,
        carbon_reward: float,
        raw_cost: float,
        next_state: np.ndarray,
        next_mask: np.ndarray,
        terminated: bool,
    ) -> None:
        self.carbon_stats.update(float(carbon_reward))
        self.buffer.add(
            state=state,
            action=action,
            carbon_reward=carbon_reward,
            raw_cost=raw_cost,
            next_state=next_state,
            next_mask=next_mask,
            terminated=terminated,
        )

    def learn(self) -> tuple[float, float] | None:
        """Run one joint-Lagrangian Double Dueling DQN primal update step."""
        cfg = self.config
        if self.buffer.size < cfg.learning_starts:
            return None

        batch = self.buffer.sample(cfg.batch_size, self.rng, self.device)
        states = batch["states"]  # (B, S)
        actions = batch["actions"]  # (B,)
        next_states = batch["next_states"]  # (B, S)
        next_masks = batch["next_masks"]  # (B, A)
        terminated = batch["terminated"]  # (B,)

        # Standardized carbon reward (matching Exp10 RunningStats z-scoring)
        c_std = max(self.carbon_stats.std, 1e-6)
        r_carbon = (batch["carbon_rewards"] - float(self.carbon_stats.mean)) / float(c_std)

        # Dynamic Rockafellar-Uryasev excess cost evaluated at CURRENT eta (zero stale-eta bias)
        raw_c = batch["raw_costs"]
        c_excess = torch.clamp(raw_c - float(self.eta), min=0.0)
        if cfg.base_cost_weight > 0.0:
            c_excess = c_excess + float(cfg.base_cost_weight) * raw_c

        # Forward online critics for current states
        B = states.shape[0]
        s_exp = states.unsqueeze(0).expand(2, B, self.state_dim)
        q_all = self.online(s_exp)  # (2, B, A)
        act_idx = actions.view(1, B, 1).expand(2, B, 1)
        pred_q = q_all.gather(2, act_idx).squeeze(2)  # (2, B)
        pred_qr, pred_qc = pred_q[0], pred_q[1]

        # Joint-Lagrangian Double DQN target: next action a* maximizes Q_R - lam_eff * Q_C
        with torch.no_grad():
            ns_exp = next_states.unsqueeze(0).expand(2, B, self.state_dim)
            next_online = self.online(ns_exp)  # (2, B, A)
            lam_eff = self.lambda_eff
            next_lag = next_online[0] - lam_eff * next_online[1]
            next_lag = next_lag.masked_fill(~next_masks, -1e9)
            a_star = next_lag.argmax(dim=1)  # (B,)

            next_tgt = self.target(ns_exp)  # (2, B, A)
            a_idx = a_star.view(1, B, 1).expand(2, B, 1)
            next_vals = next_tgt.gather(2, a_idx).squeeze(2)  # (2, B)
            not_done = 1.0 - terminated
            y_r = r_carbon + float(cfg.gamma) * not_done * next_vals[0]
            # Tail excess cost is non-negative, so clamp bootstrap target >= 0
            y_c = c_excess + float(cfg.gamma) * not_done * torch.clamp(next_vals[1], min=0.0)

        loss_r = F.smooth_l1_loss(pred_qr, y_r, beta=cfg.huber_delta)
        loss_c = F.smooth_l1_loss(pred_qc, y_c, beta=cfg.huber_delta)
        loss = loss_r + loss_c
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite loss during CVaR-Lagrangian update")

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.max_grad_norm is not None:
            nn.utils.clip_grad_norm_(self.online.parameters(), cfg.max_grad_norm)
        self.optimizer.step()

        with torch.no_grad():
            for tp, sp in zip(self.target.parameters(), self.online.parameters()):
                tp.lerp_(sp, cfg.tau)

        self.updates += 1
        return float(loss_r.item()), float(loss_c.item())

    def end_episode(self, episode_costs: Sequence[float]) -> dict[str, float]:
        """Update VaR tracker eta, PID-Lagrangian multiplier lambda, epsilon, and cosine LR."""
        cfg = self.config
        var_ep, cvar_ep = empirical_var_cvar(np.asarray(episode_costs, dtype=np.float64), cfg.alpha)

        if not self.eta_initialized:
            self.eta = float(var_ep)
            self.eta_initialized = True
        else:
            self.eta = float((1.0 - cfg.eta_ema) * self.eta + cfg.eta_ema * var_ep)

        violation = float(cvar_ep - cfg.cvar_budget)
        if self.episodes >= cfg.dual_warmup_episodes:
            self.lam_integral = float(
                max(0.0, min(cfg.lambda_max, self.lam_integral + cfg.lambda_lr * violation))
            )
            p_term = cfg.pid_kp * max(0.0, violation)
            d_term = (
                cfg.pid_kd * max(0.0, cvar_ep - self.prev_cvar)
                if self.prev_cvar is not None
                else 0.0
            )
            self.lam = float(max(0.0, min(cfg.lambda_max, self.lam_integral + p_term + d_term)))
        self.prev_cvar = float(cvar_ep)

        self.episodes += 1
        self.epsilon = float(max(cfg.epsilon_min, self.epsilon * cfg.epsilon_decay))
        new_lr = self.current_lr
        for pg in self.optimizer.param_groups:
            pg["lr"] = new_lr

        return dict(
            var_ep=float(var_ep),
            cvar_ep=float(cvar_ep),
            violation=violation,
            eta=float(self.eta),
            lam=float(self.lam),
            lam_integral=float(self.lam_integral),
            epsilon=float(self.epsilon),
            lr=float(new_lr),
        )

    def save(self, path: str | Path, topology: dict, metadata: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(
            kind="cvar_lagrangian_ac_d3qn",
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            vc_factors=list(self.vc_factors),
            defer_horizons=list(self.defer_horizons),
            vc_capacities=list(self.vc_capacities) if self.vc_capacities is not None else None,
            topology=topology,
            config=self.config.to_dict(),
            online={k: v.detach().cpu() for k, v in self.online.state_dict().items()},
            target={k: v.detach().cpu() for k, v in self.target.state_dict().items()},
            carbon_stats=dict(
                count=self.carbon_stats.count,
                mean=self.carbon_stats.mean,
                m2=self.carbon_stats.m2,
            ),
            eta=float(self.eta),
            eta_initialized=bool(self.eta_initialized),
            lam=float(self.lam),
            lam_integral=float(self.lam_integral),
            prev_cvar=self.prev_cvar,
            episodes=int(self.episodes),
            updates=int(self.updates),
            epsilon=float(self.epsilon),
            metadata=metadata or {},
        )
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

    @classmethod
    def load(
        cls, path: str | Path, device: str | torch.device = "cpu"
    ) -> tuple["CVaRLagrangianAgent", dict, dict]:
        payload = torch.load(Path(path), map_location=device, weights_only=False)
        cfg_d = dict(payload["config"])
        cfg_d["hidden"] = tuple(cfg_d["hidden"])
        cfg_d["heads"] = tuple(cfg_d["heads"])
        cfg = CVaRLagrangianConfig(**cfg_d)
        agent = cls(
            state_dim=int(payload["state_dim"]),
            action_dim=int(payload["action_dim"]),
            vc_factors=payload["vc_factors"],
            defer_horizons=payload["defer_horizons"],
            vc_capacities=payload.get("vc_capacities"),
            config=cfg,
            device=device,
        )
        agent.online.load_state_dict(payload["online"])
        agent.target.load_state_dict(payload["target"])
        cs = payload["carbon_stats"]
        agent.carbon_stats = RunningStats(count=cs["count"], mean=cs["mean"], m2=cs["m2"])
        agent.eta = float(payload["eta"])
        agent.eta_initialized = bool(payload.get("eta_initialized", True))
        agent.lam = float(payload["lam"])
        agent.lam_integral = float(payload.get("lam_integral", payload["lam"]))
        agent.prev_cvar = payload.get("prev_cvar")
        agent.episodes = int(payload.get("episodes", 0))
        agent.updates = int(payload.get("updates", 0))
        agent.epsilon = float(payload.get("epsilon", cfg.epsilon_min))
        agent.online.eval()
        return agent, payload["topology"], payload.get("metadata", {})


class CVaRLagrangianPolicy:
    """Deterministic inference wrapper (optional lambda override for sensitivity / Val selection)."""

    def __init__(self, agent: CVaRLagrangianAgent, lam_override: float | None = None):
        self.agent = agent
        self.lam_override = lam_override

    def act(self, env: SchedulingEnv) -> int:
        return self.agent.select_action(
            env.observation(), env.mask(), explore=False, lam_override=self.lam_override
        )


def train_cvar_episode(agent: CVaRLagrangianAgent, env: SchedulingEnv) -> dict:
    """Run one training episode on ``env``, updating primal critics and dual (eta, lambda)."""
    agent.online.train()
    state = env.reset()
    costs: list[float] = []
    losses_r: list[float] = []
    losses_c: list[float] = []
    step_idx = 0

    while True:
        mask = env.mask()
        action = agent.select_action(state, mask, explore=True)
        next_state, vec_rew, done, truncated, info = env.step(action)
        if truncated:
            raise RuntimeError("environment truncated unexpectedly during CVaR training")
        next_mask = env.mask()
        r_carbon = float(vec_rew[0])
        raw_cost = extract_job_cost(info, agent.config.cost_mode)
        costs.append(raw_cost)

        agent.observe_transition(
            state=state,
            action=action,
            carbon_reward=r_carbon,
            raw_cost=raw_cost,
            next_state=next_state,
            next_mask=next_mask,
            terminated=done,
        )
        step_idx += 1
        if step_idx % agent.config.update_every == 0:
            res = agent.learn()
            if res is not None:
                losses_r.append(res[0])
                losses_c.append(res[1])

        state = next_state
        if done:
            break

    dual_info = agent.end_episode(costs)
    metrics = env.metrics(verify=False)
    return dict(
        jobs=int(metrics["jobs"]),
        cohort_carbon_kg=float(metrics["cohort_carbon_kg"]),
        mean_qos=float(metrics["mean_qos"]),
        mean_wait_h=float(metrics["mean_wait_seconds"] / 3600.0),
        total_defers=int(metrics.get("total_defer_actions", 0)),
        mean_loss_r=float(np.mean(losses_r)) if losses_r else 0.0,
        mean_loss_c=float(np.mean(losses_c)) if losses_c else 0.0,
        **dual_info,
    )
