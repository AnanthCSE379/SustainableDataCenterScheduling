"""Dueling Double DQN (D3QN) agents, batched ensemble network, and replay buffer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .rewards import RunningStats, scalarize


def mps_available() -> bool:
    return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())


def resolve_device(
    requested: str = "auto",
    *,
    num_agents: int = 3,
    state_dim: int = 11,
    action_dim: int = 8,
    hidden: tuple[int, ...] = (128, 128, 128),
    heads: tuple[int, ...] = (64, 32),
    batch_size: int = 256,
) -> tuple[torch.device, str]:
    """Pick the training device ('auto', 'mps', 'cuda', or 'cpu').

    On Apple Silicon in 'auto' mode, benchmarks a short batched update on MPS vs CPU
    and uses whichever is faster for this network and batch size.
    """
    req = str(requested).lower()
    if req == "cpu":
        return torch.device("cpu"), "cpu (explicit)"
    if req == "mps":
        if not mps_available():
            return torch.device("cpu"), "cpu (mps requested but unavailable)"
        return torch.device("mps"), "mps (Apple Silicon GPU, explicit)"
    if req == "cuda":
        if not torch.cuda.is_available():
            return torch.device("cpu"), "cpu (cuda requested but unavailable)"
        return torch.device("cuda"), "cuda (explicit)"
    if req != "auto":
        raise ValueError(f"unknown device: {requested!r}; use auto, mps, cuda, or cpu")

    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda (auto)"
    if not mps_available():
        return torch.device("cpu"), "cpu (auto; MPS unavailable)"

    # Time a short batched update on MPS vs CPU
    def _bench(dev: torch.device, iters: int = 25) -> float:
        net = BatchedDuelingNetwork(num_agents, state_dim, action_dim, hidden, heads).to(dev)
        tgt = BatchedDuelingNetwork(num_agents, state_dim, action_dim, hidden, heads).to(dev)
        tgt.load_state_dict(net.state_dict())
        tgt.requires_grad_(False)
        opt = torch.optim.Adam(net.parameters(), lr=1e-4)
        s = torch.randn(num_agents, batch_size, state_dim, device=dev)
        ns = torch.randn(num_agents, batch_size, state_dim, device=dev)
        act = torch.randint(0, action_dim, (num_agents, batch_size, 1), device=dev)
        rew = torch.randn(num_agents, batch_size, device=dev)
        for _ in range(5):
            q = net(s).gather(2, act).squeeze(2)
            with torch.no_grad():
                na = net(ns).argmax(2, keepdim=True)
                y = rew + 0.99 * tgt(ns).gather(2, na).squeeze(2)
            loss = F.mse_loss(q, y) * num_agents
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if dev.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            q = net(s).gather(2, act).squeeze(2)
            with torch.no_grad():
                na = net(ns).argmax(2, keepdim=True)
                y = rew + 0.99 * tgt(ns).gather(2, na).squeeze(2)
            loss = F.mse_loss(q, y) * num_agents
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                for tp, sp in zip(tgt.parameters(), net.parameters()):
                    tp.lerp_(sp, 0.01)
        if dev.type == "mps":
            torch.mps.synchronize()
        return (time.perf_counter() - t0) * 1000.0 / iters

    cpu_ms = _bench(torch.device("cpu"))
    mps_ms = _bench(torch.device("mps"))
    if mps_ms < cpu_ms:
        return (
            torch.device("mps"),
            f"mps (auto benchmark: {mps_ms:.2f} ms vs cpu {cpu_ms:.2f} ms)",
        )
    return (
        torch.device("cpu"),
        f"cpu (auto benchmark: {cpu_ms:.2f} ms vs mps {mps_ms:.2f} ms)",
    )


@dataclass(frozen=True)
class D3QNConfig:
    """Hyperparameters for D3QN training."""

    gamma: float = 0.99
    learning_rate: float = 1e-4
    lr_schedule: str = "constant"  # constant or cosine decay over lr_total_episodes
    lr_min: float | None = None
    lr_total_episodes: int | None = None
    tau: float = 0.01  # soft target update rate
    batch_size: int = 256
    learning_starts: int = 500
    replay_capacity: int = 250_000
    epsilon_start: float = 0.4
    epsilon_min: float = 0.1
    epsilon_decay: float = 0.995
    hidden: tuple[int, ...] = (128, 128, 128)
    heads: tuple[int, ...] = (64, 32)
    max_grad_norm: float | None = 10.0
    loss_type: str = "mse"  # mse or huber
    huber_delta: float = 1.0
    layer_norm: bool = False  # add LayerNorm before hidden ReLUs
    reward_mode: str = "paper"  # paper, additive_relative, or additive_energy_weighted
    input_scale: tuple[float, ...] | None = None
    arch: str = "flat"  # flat or action_conditioned
    vc_factors: tuple[float, ...] | None = None
    vc_capacities: tuple[int, ...] | None = None
    defer_horizons: tuple[float, ...] | None = None
    seed: int = 0

    def __post_init__(self):
        if not (0.0 < self.gamma <= 1.0 and np.isfinite(self.gamma)):
            raise ValueError("gamma must be finite and in (0, 1]")
        if not (0.0 < self.learning_rate and np.isfinite(self.learning_rate)):
            raise ValueError("learning_rate must be positive and finite")
        if self.lr_schedule not in ("constant", "cosine"):
            raise ValueError(f"lr_schedule must be 'constant' or 'cosine', got {self.lr_schedule!r}")
        if self.lr_min is not None and not (
            0.0 < self.lr_min <= self.learning_rate and np.isfinite(self.lr_min)
        ):
            raise ValueError("lr_min must be finite and in (0, learning_rate]")
        if self.lr_total_episodes is not None and int(self.lr_total_episodes) < 1:
            raise ValueError("lr_total_episodes must be >= 1")
        if not (0.0 < self.tau <= 1.0 and np.isfinite(self.tau)):
            raise ValueError("tau must be finite and in (0, 1]")
        if not (1 <= self.batch_size <= self.learning_starts <= self.replay_capacity):
            raise ValueError("require 1 <= batch_size <= learning_starts <= replay_capacity")
        if not (0.0 <= self.epsilon_min <= self.epsilon_start <= 1.0):
            raise ValueError("invalid epsilon bounds")
        if not (0.0 < self.epsilon_decay <= 1.0 and np.isfinite(self.epsilon_decay)):
            raise ValueError("epsilon_decay must be in (0, 1]")
        if not self.hidden or any(w < 1 for w in (*self.hidden, *self.heads)):
            raise ValueError("network widths must be positive integers")
        if self.max_grad_norm is not None and (
            not np.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0
        ):
            raise ValueError("max_grad_norm must be None or positive")
        if self.loss_type not in ("mse", "huber"):
            raise ValueError(f"loss_type must be 'mse' or 'huber', got {self.loss_type!r}")
        if not (self.huber_delta > 0 and np.isfinite(self.huber_delta)):
            raise ValueError("huber_delta must be positive and finite")
        if self.reward_mode not in ("paper", "additive_relative", "additive_energy_weighted"):
            raise ValueError(
                f"reward_mode must be 'paper', 'additive_relative', or 'additive_energy_weighted', got {self.reward_mode!r}"
            )
        if self.input_scale is not None:
            arr = np.asarray(self.input_scale, dtype=np.float64)
            if not np.isfinite(arr).all() or (arr <= 0).any():
                raise ValueError("input_scale entries must be positive and finite")
        if self.arch not in ("flat", "action_conditioned"):
            raise ValueError(f"arch must be 'flat' or 'action_conditioned', got {self.arch!r}")
        if self.arch == "action_conditioned" and not self.vc_factors:
            raise ValueError("action_conditioned arch requires vc_factors")


def _build_mlp(
    widths: tuple[int, ...],
    activate_last: bool = False,
    layer_norm: bool = False,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    for idx, (in_w, out_w) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(in_w, out_w))
        if activate_last or idx < len(widths) - 2:
            if layer_norm:
                layers.append(nn.LayerNorm(out_w))
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class DuelingNetwork(nn.Module):
    """Dueling DQN network: shared MLP trunk split into Value and Advantage heads."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden: tuple[int, ...] = (128, 128, 128),
        heads: tuple[int, ...] = (64, 32),
        input_scale: tuple[float, ...] | None = None,
        layer_norm: bool = False,
    ):
        super().__init__()
        self.layer_norm = bool(layer_norm)
        scale = (
            torch.ones(state_dim, dtype=torch.float32)
            if input_scale is None
            else torch.as_tensor(input_scale, dtype=torch.float32)
        )
        if scale.shape != (state_dim,) or not torch.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError("input_scale must have one positive finite value per state feature")
        self.register_buffer("input_scale", scale, persistent=False)
        self.trunk = _build_mlp((state_dim, *hidden), activate_last=True, layer_norm=self.layer_norm)
        self.value = _build_mlp((hidden[-1], *heads, 1), activate_last=False, layer_norm=self.layer_norm)
        self.advantage = _build_mlp(
            (hidden[-1], *heads, action_dim), activate_last=False, layer_norm=self.layer_norm
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = state / self.input_scale
        feat = self.trunk(x)
        v = self.value(feat)
        a = self.advantage(feat)
        return v + a - a.mean(dim=-1, keepdim=True)


@torch.no_grad()
def double_target(
    online: nn.Module,
    target: nn.Module,
    next_states: torch.Tensor,
    next_masks: torch.Tensor,
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """Compute masked Double-DQN bootstrap targets."""
    safe_masks = next_masks.clone()
    safe_masks[terminated] = True
    online_next_q = online(next_states).masked_fill(~safe_masks, -torch.inf)
    next_actions = online_next_q.argmax(dim=1)
    next_q = target(next_states).gather(1, next_actions[:, None]).squeeze(1)
    next_q = torch.where(terminated, torch.zeros_like(next_q), next_q)
    return rewards + gamma * next_q


class BatchedLinear(nn.Module):
    """N independent linear layers run together via torch.bmm."""

    def __init__(self, num_agents: int, in_features: int, out_features: int):
        super().__init__()
        self.num_agents = int(num_agents)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(num_agents, out_features, in_features))
        self.bias = nn.Parameter(torch.empty(num_agents, 1, out_features))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.in_features)
        for i in range(self.num_agents):
            nn.init.kaiming_uniform_(self.weight[i], a=math.sqrt(5.0))
            nn.init.uniform_(self.bias[i], -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, B, in_features) -> (N, B, out_features)
        return torch.bmm(x, self.weight.transpose(1, 2)) + self.bias


class BatchedLayerNorm(nn.Module):
    """N independent LayerNorm layers for (N, B, F) tensors."""

    def __init__(self, num_agents: int, normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.num_agents = int(num_agents)
        self.normalized_shape = int(normalized_shape)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(num_agents, 1, normalized_shape))
        self.bias = nn.Parameter(torch.zeros(num_agents, 1, normalized_shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, (self.normalized_shape,), eps=self.eps) * self.weight + self.bias


def _build_batched_mlp(
    num_agents: int,
    widths: tuple[int, ...],
    activate_last: bool = False,
    layer_norm: bool = False,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    for idx, (in_w, out_w) in enumerate(zip(widths, widths[1:])):
        layers.append(BatchedLinear(num_agents, in_w, out_w))
        if activate_last or idx < len(widths) - 2:
            if layer_norm:
                layers.append(BatchedLayerNorm(num_agents, out_w))
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class BatchedDuelingNetwork(nn.Module):
    """N independent DuelingNetworks run in a single (N, B, F) pass."""

    def __init__(
        self,
        num_agents: int,
        state_dim: int,
        action_dim: int,
        hidden: tuple[int, ...] = (128, 128, 128),
        heads: tuple[int, ...] = (64, 32),
        input_scale: tuple[float, ...] | None = None,
        layer_norm: bool = False,
    ):
        super().__init__()
        self.num_agents = int(num_agents)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hidden = tuple(hidden)
        self.heads = tuple(heads)
        self.layer_norm = bool(layer_norm)
        scale = (
            torch.ones(state_dim, dtype=torch.float32)
            if input_scale is None
            else torch.as_tensor(input_scale, dtype=torch.float32)
        )
        if scale.shape != (state_dim,) or not torch.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError("input_scale must have one positive finite value per state feature")
        self.register_buffer("input_scale", scale.view(1, 1, state_dim), persistent=False)
        self.trunk = _build_batched_mlp(
            num_agents, (state_dim, *hidden), activate_last=True, layer_norm=self.layer_norm
        )
        self.value = _build_batched_mlp(
            num_agents, (hidden[-1], *heads, 1), activate_last=False, layer_norm=self.layer_norm
        )
        self.advantage = _build_batched_mlp(
            num_agents,
            (hidden[-1], *heads, action_dim),
            activate_last=False,
            layer_norm=self.layer_norm,
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = state / self.input_scale
        feat = self.trunk(x)
        v = self.value(feat)
        a = self.advantage(feat)
        return v + a - a.mean(dim=-1, keepdim=True)

    def to_single_state_dicts(self) -> list[dict[str, torch.Tensor]]:
        """Export per-agent CPU state_dicts matching `DuelingNetwork` exactly."""
        dicts = [{} for _ in range(self.num_agents)]
        for branch_name in ("trunk", "value", "advantage"):
            seq = getattr(self, branch_name)
            for idx, layer in enumerate(seq):
                if isinstance(layer, BatchedLinear):
                    w_cpu = layer.weight.detach().cpu()
                    b_cpu = layer.bias.detach().cpu()
                    for n in range(self.num_agents):
                        dicts[n][f"{branch_name}.{idx}.weight"] = w_cpu[n].clone()
                        dicts[n][f"{branch_name}.{idx}.bias"] = b_cpu[n, 0].clone()
                elif isinstance(layer, BatchedLayerNorm):
                    w_cpu = layer.weight.detach().cpu()
                    b_cpu = layer.bias.detach().cpu()
                    for n in range(self.num_agents):
                        dicts[n][f"{branch_name}.{idx}.weight"] = w_cpu[n, 0].clone()
                        dicts[n][f"{branch_name}.{idx}.bias"] = b_cpu[n, 0].clone()
        return dicts

    @classmethod
    def from_single_state_dicts(
        cls,
        state_dicts: list[dict[str, torch.Tensor]],
        state_dim: int,
        action_dim: int,
        hidden: tuple[int, ...],
        heads: tuple[int, ...],
        input_scale: tuple[float, ...] | None = None,
        layer_norm: bool = False,
    ) -> "BatchedDuelingNetwork":
        """Stack N single-agent `DuelingNetwork` state_dicts into one batched network."""
        n = len(state_dicts)
        net = cls(n, state_dim, action_dim, hidden, heads, input_scale, layer_norm=layer_norm)
        with torch.no_grad():
            for branch_name in ("trunk", "value", "advantage"):
                seq = getattr(net, branch_name)
                for idx, layer in enumerate(seq):
                    if isinstance(layer, BatchedLinear):
                        for i in range(n):
                            layer.weight[i].copy_(state_dicts[i][f"{branch_name}.{idx}.weight"])
                            layer.bias[i, 0].copy_(state_dicts[i][f"{branch_name}.{idx}.bias"])
                    elif isinstance(layer, BatchedLayerNorm):
                        for i in range(n):
                            layer.weight[i, 0].copy_(state_dicts[i][f"{branch_name}.{idx}.weight"])
                            layer.bias[i, 0].copy_(state_dicts[i][f"{branch_name}.{idx}.bias"])
        return net


class SharedReplayBuffer:
    """Circular replay buffer storing transitions with 2-objective vector rewards."""

    def __init__(self, capacity: int, state_dim: int, action_dim: int):
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.position = 0
        self.size = 0
        self.states = torch.zeros((capacity, state_dim), dtype=torch.float32)
        self.actions = torch.zeros(capacity, dtype=torch.int64)
        self.vector_rewards = torch.zeros((capacity, 2), dtype=torch.float32)
        self.next_states = torch.zeros((capacity, state_dim), dtype=torch.float32)
        self.terminated = torch.zeros(capacity, dtype=torch.bool)
        self.next_masks = torch.ones((capacity, action_dim), dtype=torch.bool)

    def append(
        self,
        state: np.ndarray,
        action: int,
        vector_reward: np.ndarray,
        next_state: np.ndarray,
        terminated: bool,
        next_mask: np.ndarray,
    ) -> None:
        pos = self.position
        self.states[pos] = torch.as_tensor(state, dtype=torch.float32)
        self.actions[pos] = int(action)
        self.vector_rewards[pos] = torch.as_tensor(vector_reward, dtype=torch.float32)
        self.next_states[pos] = torch.as_tensor(next_state, dtype=torch.float32)
        self.terminated[pos] = bool(terminated)
        self.next_masks[pos] = torch.as_tensor(next_mask, dtype=torch.bool)
        self.position = (pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        if batch_size > self.size:
            raise ValueError(f"cannot sample {batch_size} from buffer of size {self.size}")
        idx = torch.from_numpy(rng.integers(0, self.size, size=batch_size))
        return dict(
            states=self.states[idx].numpy(),
            actions=self.actions[idx].numpy(),
            vector_rewards=self.vector_rewards[idx].numpy(),
            next_states=self.next_states[idx].numpy(),
            terminated=self.terminated[idx].numpy(),
            next_masks=self.next_masks[idx].numpy(),
        )

    def sample_tensors(
        self, batch_size: int, rng: np.random.Generator, device: torch.device | str = "cpu"
    ) -> dict[str, torch.Tensor]:
        if batch_size > self.size:
            raise ValueError(f"cannot sample {batch_size} from buffer of size {self.size}")
        idx = torch.from_numpy(rng.integers(0, self.size, size=batch_size))
        return dict(
            states=self.states[idx].to(device),
            actions=self.actions[idx].to(device),
            vector_rewards=self.vector_rewards[idx].to(device),
            next_states=self.next_states[idx].to(device),
            terminated=self.terminated[idx].to(device),
            next_masks=self.next_masks[idx].to(device),
        )

    def sample_multi_agent_tensors(
        self,
        batch_size: int,
        rngs: list[np.random.Generator],
        device: torch.device | str = "cpu",
    ) -> dict[str, torch.Tensor]:
        """Sample N independent mini-batches and stack into (N, B, ...) tensors."""
        if batch_size > self.size:
            raise ValueError(f"cannot sample {batch_size} from buffer of size {self.size}")
        n = len(rngs)
        idx = torch.from_numpy(
            np.stack([rng.integers(0, self.size, size=batch_size) for rng in rngs], axis=0)
        )
        flat = idx.reshape(-1)
        return dict(
            states=self.states[flat].view(n, batch_size, self.state_dim).to(device),
            actions=self.actions[flat].view(n, batch_size).to(device),
            vector_rewards=self.vector_rewards[flat].view(n, batch_size, 2).to(device),
            next_states=self.next_states[flat].view(n, batch_size, self.state_dim).to(device),
            terminated=self.terminated[flat].view(n, batch_size).to(device),
            next_masks=self.next_masks[flat].view(n, batch_size, self.action_dim).to(device),
        )

    def state_dict(self) -> dict:
        n = self.size
        return dict(
            capacity=self.capacity,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            position=self.position,
            size=n,
            states=self.states[:n].numpy().copy(),
            actions=self.actions[:n].numpy().copy(),
            vector_rewards=self.vector_rewards[:n].numpy().copy(),
            next_states=self.next_states[:n].numpy().copy(),
            terminated=self.terminated[:n].numpy().copy(),
            next_masks=self.next_masks[:n].numpy().copy(),
        )

    def load_state_dict(self, data: dict) -> None:
        n = int(data["size"])
        if n > self.capacity:
            raise ValueError("saved replay exceeds buffer capacity")
        self.position = int(data["position"])
        self.size = n
        self.states[:n] = torch.as_tensor(data["states"], dtype=torch.float32)
        self.actions[:n] = torch.as_tensor(data["actions"], dtype=torch.int64)
        self.vector_rewards[:n] = torch.as_tensor(data["vector_rewards"], dtype=torch.float32)
        self.next_states[:n] = torch.as_tensor(data["next_states"], dtype=torch.float32)
        self.terminated[:n] = torch.as_tensor(data["terminated"], dtype=torch.bool)
        self.next_masks[:n] = torch.as_tensor(data["next_masks"], dtype=torch.bool)


class D3QN:
    """Single preference-weighted D3QN agent."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        preference: tuple[float, float] = (1.0, 1.0),
        config: D3QNConfig | None = None,
        device: str | torch.device = "cpu",
    ):
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.preference = (float(preference[0]), float(preference[1]))
        self.config = config or D3QNConfig()
        self.device = torch.device(device)

        torch.manual_seed(self.config.seed)
        self.sample_rng = np.random.default_rng(self.config.seed)

        self.model = DuelingNetwork(
            self.state_dim,
            self.action_dim,
            self.config.hidden,
            self.config.heads,
            self.config.input_scale,
            layer_norm=self.config.layer_norm,
        ).to(self.device)
        self.target = DuelingNetwork(
            self.state_dim,
            self.action_dim,
            self.config.hidden,
            self.config.heads,
            self.config.input_scale,
            layer_norm=self.config.layer_norm,
        ).to(self.device)
        self.target.load_state_dict(self.model.state_dict())
        self.target.requires_grad_(False)
        self._online_params = list(self.model.parameters())
        self._target_params = list(self.target.parameters())

        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.config.learning_rate
        )
        self.reward_stats = RunningStats()
        self.q_stats = RunningStats()

        self.steps = 0
        self.updates = 0
        self.episodes = 0
        self.last_diagnostics: dict[str, float] = {}

    @property
    def epsilon(self) -> float:
        return max(
            self.config.epsilon_min,
            self.config.epsilon_start * (self.config.epsilon_decay ** self.episodes),
        )

    @property
    def current_lr(self) -> float:
        lr_max = float(self.config.learning_rate)
        if self.config.lr_schedule == "constant":
            return lr_max
        lr_min = float(self.config.lr_min) if self.config.lr_min is not None else 0.1 * lr_max
        total = max(1, int(self.config.lr_total_episodes or 1))
        progress = min(1.0, float(self.episodes) / float(total))
        return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))

    def end_episode(self) -> None:
        self.episodes += 1
        if self.config.lr_schedule != "constant":
            new_lr = self.current_lr
            for pg in self.optimizer.param_groups:
                pg["lr"] = new_lr

    def observe_reward(self, vector_reward: np.ndarray) -> float:
        p = float(scalarize(vector_reward, self.preference, reward_mode=self.config.reward_mode))
        self.reward_stats.update(p)
        return p

    @torch.no_grad()
    def q_values(self, state: np.ndarray) -> np.ndarray:
        s = np.asarray(state, dtype=np.float32)
        if s.shape != (self.state_dim,) or not np.isfinite(s).all():
            raise ValueError(f"invalid state shape {s.shape}, expected ({self.state_dim},)")
        out = self.model(torch.from_numpy(s).to(self.device)[None])[0].cpu().numpy()
        return out.astype(np.float64)

    def standardized_q(self, state: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        q = self.q_values(state)
        if self.q_stats.count >= 2 and self.q_stats.std > 1e-8:
            return self.q_stats.standardize(q)
        legal = q if mask is None else q[np.asarray(mask, dtype=bool)]
        norm = float(np.linalg.norm(legal))
        if norm > 1e-8:
            return q / norm
        return np.zeros_like(q)

    def learn(self, buffer: SharedReplayBuffer) -> float | None:
        if buffer.size < self.config.learning_starts:
            return None
        batch = buffer.sample_tensors(self.config.batch_size, self.sample_rng, device=self.device)

        # Scalarize & standardize (Eq. 14/15 or additive linear) on device
        lam = torch.tensor(self.preference, dtype=torch.float32, device=self.device)
        if self.config.reward_mode in ("additive_relative", "additive_energy_weighted"):
            raw_p = torch.sum(batch["vector_rewards"] * lam[None, :], dim=1)
        else:
            raw_p = torch.prod(torch.pow(batch["vector_rewards"], lam[None, :]), dim=1)
        std_denom = max(self.reward_stats.std, 1e-6)
        rewards = (raw_p - self.reward_stats.mean) / std_denom

        q_all = self.model(batch["states"])
        predicted_q = q_all.gather(1, batch["actions"][:, None]).squeeze(1)

        targets = double_target(
            self.model,
            self.target,
            batch["next_states"],
            batch["next_masks"],
            rewards,
            batch["terminated"],
            self.config.gamma,
        )

        if self.config.loss_type == "huber":
            loss = F.smooth_l1_loss(predicted_q, targets, beta=self.config.huber_delta)
        else:
            loss = F.mse_loss(predicted_q, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite {self.config.loss_type} loss during D3QN update")

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.config.max_grad_norm is not None:
            grad_norm = float(
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            )
        else:
            grad_norm = float(
                torch.linalg.vector_norm(
                    torch.stack(
                        [
                            torch.linalg.vector_norm(p.grad)
                            for p in self.model.parameters()
                            if p.grad is not None
                        ]
                    )
                ).item()
            )
        if not np.isfinite(grad_norm):
            raise FloatingPointError("nonfinite gradient norm during D3QN update")
        self.optimizer.step()

        with torch.no_grad():
            for tgt_p, src_p in zip(self.target.parameters(), self.model.parameters()):
                tgt_p.lerp_(src_p, self.config.tau)

        self.q_stats.update(predicted_q.detach().cpu().numpy())

        self.updates += 1
        self.last_diagnostics = dict(
            loss=float(loss.item()),
            grad_norm=grad_norm,
            q_mean=float(predicted_q.mean().item()),
            q_running_mu=self.q_stats.mean,
            q_running_sigma=self.q_stats.std,
            target_mean=float(targets.mean().item()),
            reward_z_mean=float(rewards.mean().item()),
        )
        return float(loss.item())

    def checkpoint_payload(self) -> dict:
        return dict(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            preference=list(self.preference),
            config=asdict(self.config),
            online={k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            target={k: v.detach().cpu() for k, v in self.target.state_dict().items()},
            optimizer=self.optimizer.state_dict(),
            reward_stats=self.reward_stats.state_dict(),
            q_stats=self.q_stats.state_dict(),
            sample_rng=self.sample_rng.bit_generator.state,
            steps=self.steps,
            updates=self.updates,
            episodes=self.episodes,
        )

    def inference_payload(self) -> dict:
        return dict(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            preference=list(self.preference),
            config=asdict(self.config),
            online={k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            q_stats=self.q_stats.state_dict(),
        )

    @classmethod
    def from_payload(cls, data: dict, device: str | torch.device = "cpu") -> "D3QN":
        cfg_dict = dict(data["config"])
        for k in ("hidden", "heads", "input_scale", "vc_factors", "vc_capacities", "defer_horizons"):
            if cfg_dict.get(k) is not None:
                cfg_dict[k] = tuple(cfg_dict[k])
        agent = cls(
            state_dim=data["state_dim"],
            action_dim=data["action_dim"],
            preference=tuple(data["preference"]),
            config=D3QNConfig(**cfg_dict),
            device=device,
        )
        agent.model.load_state_dict(data["online"])
        agent.target.load_state_dict(data["target"])
        agent.optimizer.load_state_dict(data["optimizer"])
        agent.reward_stats.load_state_dict(data["reward_stats"])
        agent.q_stats.load_state_dict(data["q_stats"])
        agent.sample_rng.bit_generator.state = data["sample_rng"]
        agent.steps = int(data["steps"])
        agent.updates = int(data["updates"])
        agent.episodes = int(data["episodes"])
        if agent.config.lr_schedule != "constant":
            new_lr = agent.current_lr
            for pg in agent.optimizer.param_groups:
                pg["lr"] = new_lr
        return agent


class BatchedD3QNEnsemble:
    """N independent D3QN learners updated together in one batched forward/backward pass.

    Each agent keeps its own weights, replay samples, Adam moments, reward stats,
    and Q-value stats, and exports standard per-agent inference payloads.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        preferences: list[tuple[float, float]],
        config: D3QNConfig,
        device: str | torch.device = "cpu",
    ):
        self.num_agents = len(preferences)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.preferences = [(float(p[0]), float(p[1])) for p in preferences]
        self.config = config
        self.device = torch.device(device)

        torch.manual_seed(config.seed)
        self.sample_rngs = [
            np.random.default_rng(config.seed * 100 + i) for i in range(self.num_agents)
        ]

        if config.arch == "action_conditioned":
            from .action_conditioned import BatchedActionConditionedDuelingNetwork

            net_kwargs = dict(
                vc_factors=tuple(config.vc_factors or ()),
                defer_horizons=tuple(config.defer_horizons or ()),
                vc_capacities=tuple(config.vc_capacities) if config.vc_capacities is not None else None,
                hidden=config.hidden,
                heads=config.heads,
                layer_norm=config.layer_norm,
            )
            self.model = BatchedActionConditionedDuelingNetwork(
                self.num_agents, self.state_dim, self.action_dim, **net_kwargs
            ).to(self.device)
            self.target = BatchedActionConditionedDuelingNetwork(
                self.num_agents, self.state_dim, self.action_dim, **net_kwargs
            ).to(self.device)
        else:
            self.model = BatchedDuelingNetwork(
                self.num_agents,
                self.state_dim,
                self.action_dim,
                config.hidden,
                config.heads,
                config.input_scale,
                layer_norm=config.layer_norm,
            ).to(self.device)
            self.target = BatchedDuelingNetwork(
                self.num_agents,
                self.state_dim,
                self.action_dim,
                config.hidden,
                config.heads,
                config.input_scale,
                layer_norm=config.layer_norm,
            ).to(self.device)
        self.target.load_state_dict(self.model.state_dict())
        self.target.requires_grad_(False)
        self._online_params = list(self.model.parameters())
        self._target_params = list(self.target.parameters())

        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=config.learning_rate
        )
        self._pref_tensor = torch.tensor(
            self.preferences, dtype=torch.float32, device=self.device
        )  # (N, 2)

        self.reward_stats = [RunningStats() for _ in range(self.num_agents)]
        self.q_stats = [RunningStats() for _ in range(self.num_agents)]

        self.steps = 0
        self.updates = 0
        self.episodes = 0

    @property
    def epsilon(self) -> float:
        return max(
            self.config.epsilon_min,
            self.config.epsilon_start * (self.config.epsilon_decay ** self.episodes),
        )

    @property
    def current_lr(self) -> float:
        lr_max = float(self.config.learning_rate)
        if self.config.lr_schedule == "constant":
            return lr_max
        lr_min = float(self.config.lr_min) if self.config.lr_min is not None else 0.1 * lr_max
        total = max(1, int(self.config.lr_total_episodes or 1))
        progress = min(1.0, float(self.episodes) / float(total))
        return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))

    def end_episode(self) -> None:
        self.episodes += 1
        if self.config.lr_schedule != "constant":
            new_lr = self.current_lr
            for pg in self.optimizer.param_groups:
                pg["lr"] = new_lr

    def observe_reward(self, vector_reward: np.ndarray) -> list[float]:
        out = []
        for n, pref in enumerate(self.preferences):
            p = float(scalarize(vector_reward, pref, reward_mode=self.config.reward_mode))
            self.reward_stats[n].update(p)
            out.append(p)
        return out

    @torch.no_grad()
    def select_action(
        self,
        state: np.ndarray,
        weights: np.ndarray | list[float],
        mask: np.ndarray,
        diagnostics: dict | None = None,
    ) -> int:
        """Pick the greedy action from z-scored ensemble Q-values."""
        if isinstance(state, np.ndarray) and state.dtype == np.float32:
            s = torch.from_numpy(state)
            if self.device.type != "cpu":
                s = s.to(self.device)
        else:
            s = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        x = s.view(1, 1, self.state_dim).expand(self.num_agents, 1, self.state_dim)
        raw_q = self.model(x)[:, 0, :].cpu().numpy().astype(np.float64)  # (N, J)

        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        mask_arr = np.asarray(mask, dtype=bool)
        z_q = np.empty_like(raw_q)
        for n in range(self.num_agents):
            qs = self.q_stats[n]
            if qs.count >= 2 and qs.std > 1e-8:
                z_q[n] = (raw_q[n] - qs.mean) / max(qs.std, 1e-6)
            else:
                norm = float(np.linalg.norm(raw_q[n, mask_arr]))
                z_q[n] = raw_q[n] / norm if norm > 1e-8 else 0.0

        scores = w @ z_q  # (J,)
        if diagnostics is not None:
            diagnostics["agent_q_values"] = raw_q.tolist()
            diagnostics["agent_standardized_q"] = [
                [float(v) if ok else None for v, ok in zip(z_q[n], mask_arr)]
                for n in range(self.num_agents)
            ]
            diagnostics["combined_scores"] = [
                float(v) if ok else None for v, ok in zip(scores, mask_arr)
            ]
        masked_scores = np.where(mask_arr, scores, -np.inf)
        return int(masked_scores.argmax())

    def learn(self, buffer: SharedReplayBuffer) -> list[float] | None:
        """Run one TD update step for all N agents in parallel."""
        if buffer.size < self.config.learning_starts:
            return None
        batch = buffer.sample_multi_agent_tensors(
            self.config.batch_size, self.sample_rngs, device=self.device
        )

        # Scalarize 2-objective rewards into (N, B)
        if self.config.reward_mode in ("additive_relative", "additive_energy_weighted"):
            raw_p = torch.sum(batch["vector_rewards"] * self._pref_tensor[:, None, :], dim=2)
        else:
            raw_p = torch.prod(
                torch.pow(batch["vector_rewards"], self._pref_tensor[:, None, :]), dim=2
            )
        # Standardize each agent's scalar rewards with its running stats
        means = torch.tensor(
            [rs.mean for rs in self.reward_stats], dtype=torch.float32, device=self.device
        )[:, None]
        stds = torch.tensor(
            [max(rs.std, 1e-6) for rs in self.reward_stats],
            dtype=torch.float32,
            device=self.device,
        )[:, None]
        rewards = (raw_p - means) / stds

        q_all = self.model(batch["states"])
        predicted_q = q_all.gather(2, batch["actions"][:, :, None]).squeeze(2)

        # Double-DQN targets with action masking
        with torch.no_grad():
            term = batch["terminated"]
            safe_masks = batch["next_masks"].clone()
            safe_masks[term] = True
            next_online = self.model(batch["next_states"]).masked_fill(~safe_masks, -torch.inf)
            next_actions = next_online.argmax(dim=2, keepdim=True)
            next_q = self.target(batch["next_states"]).gather(2, next_actions).squeeze(2)
            next_q = torch.where(term, torch.zeros_like(next_q), next_q)
            targets = rewards + self.config.gamma * next_q

        # Sum per-agent losses; weights are disjoint across agents so gradients stay independent
        if self.config.loss_type == "huber":
            per_agent_loss = F.smooth_l1_loss(
                predicted_q, targets, beta=self.config.huber_delta, reduction="none"
            ).mean(dim=1)
        else:
            per_agent_loss = torch.mean((predicted_q - targets) ** 2, dim=1)
        total_loss = per_agent_loss.sum()
        if not torch.isfinite(total_loss):
            raise FloatingPointError(
                f"nonfinite {self.config.loss_type} loss during batched D3QN update"
            )

        self.optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        if self.config.max_grad_norm is not None:
            # Clip each agent's gradient norm separately
            max_norm = float(self.config.max_grad_norm)
            grads = [p.grad for p in self.model.parameters() if p.grad is not None]
            sq = sum((g.reshape(self.num_agents, -1) ** 2).sum(dim=1) for g in grads)
            scale = torch.clamp(max_norm / (torch.sqrt(sq) + 1e-6), max=1.0)
            for g in grads:
                g.mul_(scale.view(self.num_agents, *([1] * (g.dim() - 1))))
        self.optimizer.step()

        # Soft target update
        with torch.no_grad():
            if hasattr(torch, "_foreach_lerp_"):
                torch._foreach_lerp_(self._target_params, self._online_params, self.config.tau)
            else:
                for tgt_p, src_p in zip(self._target_params, self._online_params):
                    tgt_p.lerp_(src_p, self.config.tau)

        pq_cpu = predicted_q.detach().cpu().numpy()
        for n in range(self.num_agents):
            self.q_stats[n].update(pq_cpu[n])

        self.updates += 1
        return [float(x) for x in per_agent_loss.detach().cpu().tolist()]

    def inference_payloads(self) -> list[dict]:
        """Export per-agent inference payloads on CPU."""
        online_dicts = self.model.to_single_state_dicts()
        cfg_dict = asdict(self.config)
        return [
            dict(
                state_dim=self.state_dim,
                action_dim=self.action_dim,
                preference=list(self.preferences[n]),
                config=dict(cfg_dict, seed=self.config.seed * 100 + n),
                online=online_dicts[n],
                q_stats=self.q_stats[n].state_dict(),
            )
            for n in range(self.num_agents)
        ]

    def checkpoint_payload(self) -> dict:
        return dict(
            batched=True,
            num_agents=self.num_agents,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            preferences=[list(p) for p in self.preferences],
            config=asdict(self.config),
            online={k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            target={k: v.detach().cpu() for k, v in self.target.state_dict().items()},
            optimizer=self.optimizer.state_dict(),
            reward_stats=[rs.state_dict() for rs in self.reward_stats],
            q_stats=[qs.state_dict() for qs in self.q_stats],
            sample_rngs=[r.bit_generator.state for r in self.sample_rngs],
            steps=self.steps,
            updates=self.updates,
            episodes=self.episodes,
        )

    @classmethod
    def from_checkpoint(
        cls, data: dict, device: str | torch.device = "cpu"
    ) -> "BatchedD3QNEnsemble":
        cfg_dict = dict(data["config"])
        for k in ("hidden", "heads", "input_scale", "vc_factors", "vc_capacities", "defer_horizons"):
            if cfg_dict.get(k) is not None:
                cfg_dict[k] = tuple(cfg_dict[k])
        ens = cls(
            state_dim=data["state_dim"],
            action_dim=data["action_dim"],
            preferences=[tuple(p) for p in data["preferences"]],
            config=D3QNConfig(**cfg_dict),
            device=device,
        )
        ens.model.load_state_dict(data["online"])
        ens.target.load_state_dict(data["target"])
        ens.optimizer.load_state_dict(data["optimizer"])
        # Ensure optimizer state tensors live on target device
        for state in ens.optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(ens.device)
        for rs, saved in zip(ens.reward_stats, data["reward_stats"]):
            rs.load_state_dict(saved)
        for qs, saved in zip(ens.q_stats, data["q_stats"]):
            qs.load_state_dict(saved)
        for rng, saved in zip(ens.sample_rngs, data["sample_rngs"]):
            rng.bit_generator.state = saved
        ens.steps = int(data["steps"])
        ens.updates = int(data["updates"])
        ens.episodes = int(data["episodes"])
        if ens.config.lr_schedule != "constant":
            new_lr = ens.current_lr
            for pg in ens.optimizer.param_groups:
                pg["lr"] = new_lr
        return ens


class InferenceAgent:
    """Inference-only wrapper holding one agent's online network and Q-value stats."""

    def __init__(self, payload: dict, device: str | torch.device = "cpu"):
        self.state_dim = int(payload["state_dim"])
        self.action_dim = int(payload["action_dim"])
        self.preference = tuple(float(x) for x in payload["preference"])
        self.config = dict(payload["config"])
        self.device = torch.device(device)
        input_scale = self.config.get("input_scale")
        arch = str(self.config.get("arch", "flat"))
        if arch == "action_conditioned":
            from .action_conditioned import ActionConditionedDuelingNetwork

            vc_caps = self.config.get("vc_capacities")
            self.model = ActionConditionedDuelingNetwork(
                self.state_dim,
                self.action_dim,
                vc_factors=tuple(self.config["vc_factors"]),
                defer_horizons=tuple(self.config.get("defer_horizons") or ()),
                vc_capacities=tuple(vc_caps) if vc_caps is not None else None,
                hidden=tuple(self.config["hidden"]),
                heads=tuple(self.config["heads"]),
                layer_norm=bool(self.config.get("layer_norm", False)),
            ).to(self.device)
        else:
            self.model = DuelingNetwork(
                self.state_dim,
                self.action_dim,
                tuple(self.config["hidden"]),
                tuple(self.config["heads"]),
                tuple(input_scale) if input_scale is not None else None,
                layer_norm=bool(self.config.get("layer_norm", False)),
            ).to(self.device)
        self.model.load_state_dict(payload["online"])
        self.model.eval()
        self.model.requires_grad_(False)
        self.q_stats = RunningStats()
        if "q_stats" in payload:
            self.q_stats.load_state_dict(payload["q_stats"])

    @torch.no_grad()
    def q_values(self, state: np.ndarray) -> np.ndarray:
        s = np.asarray(state, dtype=np.float32)
        if s.shape != (self.state_dim,) or not np.isfinite(s).all():
            raise ValueError(f"invalid state shape {s.shape}, expected ({self.state_dim},)")
        return self.model(torch.from_numpy(s).to(self.device)[None])[0].cpu().numpy().astype(np.float64)

    def standardized_q(self, state: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        q = self.q_values(state)
        if self.q_stats.count >= 2 and self.q_stats.std > 1e-8:
            return self.q_stats.standardize(q)
        legal = q if mask is None else q[np.asarray(mask, dtype=bool)]
        norm = float(np.linalg.norm(legal))
        if norm > 1e-8:
            return q / norm
        return np.zeros_like(q)
