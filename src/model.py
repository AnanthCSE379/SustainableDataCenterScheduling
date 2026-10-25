"""Masked Double Dueling DQN; no work is performed on import.

Maintained replacement for the supplied, preserved models/exports/d3qn.py.
Paper architecture, optimizer, per-job discount and printed target update remain.
The v4 learner preserves fixed-scaled rewards; batch Z-scores are legacy-only.
Huber loss, indexed replay and checkpointing remain.

Vocabulary: states means FEATURE COUNT in constructors, not number of jobs.
actions means VC COUNT. A state vector is float32[F], a mask is bool[J], and a
minibatch has B rows. Parameter names and saved keys remain checkpoint-compatible.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class D3QNConfig:
    """Learning settings; see docs/code_guide.md for every field's meaning/unit.

    Replay budgets count transitions. Gamma discounts one arrival decision in
    v4; epsilon decays once per completed daily case. target_update='paper'
    weights OLD target by tau; 'standard' weights NEW online parameters by tau.
    """

    # Decision discount and Adam step size.
    gamma: float = 0.99
    learning_rate: float = 1e-4
    replay_capacity: int = 100_000
    batch_size: int = 128
    learning_starts: int = 1_000
    epsilon_start: float = 0.4
    epsilon_min: float = 0.1
    epsilon_schedule: str = "multiplicative"
    epsilon_decay: float = 0.995
    # Retained to reproduce checkpoints made with the original linear schedule.
    epsilon_steps: int = 100_000
    tau: float = 0.01
    target_update: str = "paper"
    reward_normalization: str = "none"
    discount_mode: str = "decision"
    seed: int = 0
    # Shared-trunk widths, followed by widths in EACH value/advantage branch.
    hidden: tuple[int, ...] = (128, 128, 128)
    heads: tuple[int, ...] = (64, 32)
    # One fixed positive divisor per observation feature; None means no scaling.
    input_scale: tuple[float, ...] | None = None

    def __post_init__(self):
        """Reject invalid replay budgets, schedules, discounts and input divisors."""
        if not (0 < self.gamma <= 1 and np.isfinite(self.gamma)):
            raise ValueError("invalid gamma")
        if not (0 < self.learning_rate and np.isfinite(self.learning_rate)):
            raise ValueError("invalid learning rate")
        if not (1 <= self.batch_size <= self.learning_starts <= self.replay_capacity):
            raise ValueError(
                "batch_size <= learning_starts <= replay_capacity required"
            )
        if not (0 <= self.epsilon_min <= self.epsilon_start <= 1):
            raise ValueError("invalid exploration bounds")
        if self.epsilon_schedule not in ("linear", "multiplicative"):
            raise ValueError("unknown exploration schedule")
        if not np.isfinite(self.epsilon_decay) or not 0 < self.epsilon_decay <= 1:
            raise ValueError("epsilon_decay must be finite and in (0, 1]")
        if self.epsilon_steps < 1 or not 0 < self.tau <= 1:
            raise ValueError("invalid schedule or target update")
        if self.target_update not in (
            "paper",
            "standard",
        ) or self.reward_normalization not in ("batch_zscore", "none"):
            raise ValueError("invalid target/reward convention")
        if self.discount_mode not in ("decision", "elapsed"):
            raise ValueError("invalid discount clock")
        if not self.hidden or any(n < 1 for n in (*self.hidden, *self.heads)):
            raise ValueError("invalid network widths")
        if self.input_scale is not None and (
            not np.isfinite(self.input_scale).all()
            or np.any(np.asarray(self.input_scale) <= 0)
        ):
            raise ValueError("input scales must be positive and finite")

    @classmethod
    def paper(cls, **overrides):
        """Explicit legacy factory, including the paper's minibatch Z-score mode."""
        return cls(
            **({"gamma": 0.99, "reward_normalization": "batch_zscore"} | overrides)
        )


def mlp(widths):
    """Build Linear/ReLU layers from widths, leaving the output layer linear."""
    layers = []
    for layer_index, (input_width, output_width) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(input_width, output_width))
        if layer_index < len(widths) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class DuelingNetwork(nn.Module):
    """Shared trunk plus value/advantage branches; output is float[B, J].

    Q(s,a) = V(s) + A(s,a) - mean_a A(s,a). The mean uses every action;
    legality is applied separately during action choice and target choice.
    """

    def __init__(
        self, states, actions, hidden=(128, 128, 128), heads=(64, 32), input_scale=None
    ):
        super().__init__()
        scale = (
            torch.ones(states)
            if input_scale is None
            else torch.as_tensor(input_scale, dtype=torch.float32)
        )
        if (
            scale.shape != (states,)
            or not torch.isfinite(scale).all()
            or not (scale > 0).all()
        ):
            raise ValueError(
                "one positive finite input scale per state feature required"
            )
        # Reconstructed from config, not a new key in legacy weight dictionaries.
        self.register_buffer("input_scale", scale, persistent=False)
        self.trunk = nn.Sequential(mlp((states, *hidden)), nn.ReLU())
        self.value = mlp((hidden[-1], *heads, 1))
        self.advantage = mlp((hidden[-1], *heads, actions))

    def forward(self, state):
        """Scale float[B,F] input and return one Q estimate per VC for each row."""
        shared_features = self.trunk(state / self.input_scale)
        advantages = self.advantage(shared_features)
        return (
            self.value(shared_features) + advantages - advantages.mean(-1, keepdim=True)
        )


class ReplayBuffer:
    """Indexed circular storage; no full-buffer conversion during sampling.

    Capacity C, feature count F and VC count J give these array schemas:
        states/next_states: float32[C,F]
        actions: int64[C], zero-based VC indices
        rewards: float32[C], actual shaped/centered learner reward
        terminated: bool[C], True only at complete-case termination
        masks: bool[C,J], legal actions in NEXT state, not current state
        minutes: float32[C], legacy-named discount exponent; v4 always stores 1

    position is the next write index; size counts valid entries. append copies
    into owned arrays, and fancy-indexed samples are copies, not mutable views.
    """

    def __init__(self, capacity, states, actions, seed):
        self.capacity, self.position, self.size = capacity, 0, 0
        self.rng = np.random.default_rng(seed)
        self.arrays = dict(
            states=np.zeros((capacity, states), np.float32),
            next_states=np.zeros((capacity, states), np.float32),
            actions=np.zeros(capacity, np.int64),
            rewards=np.zeros(capacity, np.float32),
            terminated=np.zeros(capacity, bool),
            minutes=np.ones(capacity, np.float32),
            masks=np.ones((capacity, actions), bool),
        )

    def append(self, **values):
        """Copy one validated transition into position and advance with wraparound."""
        for name, value in values.items():
            self.arrays[name][self.position] = value
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, count):
        """Return count independently sampled rows WITH replacement."""
        if count > self.size:
            raise ValueError("not enough replay entries")
        indices = self.rng.integers(0, self.size, size=count)
        return {name: value[indices] for name, value in self.arrays.items()}

    def state_dict(self):
        """Save valid arrays, circular position/size and replay RNG state only."""
        return dict(
            arrays={k: v[: self.size].copy() for k, v in self.arrays.items()},
            position=self.position,
            size=self.size,
            rng=self.rng.bit_generator.state,
        )

    def load_state_dict(self, state):
        """Restore arrays and sampling position/RNG into an equal-capacity buffer."""
        self.position, self.size = state["position"], state["size"]
        for key, value in state["arrays"].items():
            self.arrays[key][: self.size] = value
        self.rng.bit_generator.state = state["rng"]


@torch.no_grad()
def double_target(
    online, target, next_states, masks, rewards, terminated, minutes, gamma
):
    """Compute float[B] Double-DQN targets without target-network gradients.

    Online Q chooses the best LEGAL next action; target Q evaluates it.
    next_states is float[B,F], masks is bool[B,J], other vectors have B values.
    The legacy minutes parameter is an exponent: v4 passes ones, yielding
    reward + gamma*next_Q. True terminals receive only their immediate reward.
    """
    # Terminal transitions need no legal successor; make their placeholder safe.
    safe_masks = masks.clone()
    safe_masks[terminated] = True
    next_actions = online(next_states).masked_fill(~safe_masks, -torch.inf).argmax(1)
    next_q_values = target(next_states).gather(1, next_actions[:, None]).squeeze(1)
    next_q_values = torch.where(
        terminated, torch.zeros_like(next_q_values), next_q_values
    )
    return rewards + torch.pow(gamma, minutes) * next_q_values


class D3QN:
    """One learner: online/target networks, Adam, replay and independent RNG.

    It does not read job tables or choose days. src.train coordinates three
    learners on shared actions, supplying preference-specific rewards.
    last_diagnostics is logging only, not required optimizer/resume state.
    """

    def __init__(self, states, actions, config=None):
        self.config = config or D3QNConfig()
        self.states, self.actions = states, actions
        torch.manual_seed(self.config.seed)
        self.rng = np.random.default_rng(self.config.seed)
        self.model = DuelingNetwork(
            states,
            actions,
            self.config.hidden,
            self.config.heads,
            self.config.input_scale,
        )
        self.target = DuelingNetwork(
            states,
            actions,
            self.config.hidden,
            self.config.heads,
            self.config.input_scale,
        )
        self.target.load_state_dict(self.model.state_dict())
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.config.learning_rate
        )
        self.memory = ReplayBuffer(
            self.config.replay_capacity, states, actions, self.config.seed
        )
        self.steps = self.updates = self.episodes = 0
        self.last_diagnostics = {}

    @property
    def epsilon(self):
        """Current exploration probability; reading it does not advance a schedule."""
        if self.config.epsilon_schedule == "multiplicative":
            return max(
                self.config.epsilon_min,
                self.config.epsilon_start * self.config.epsilon_decay**self.episodes,
            )
        progress = min(1.0, self.steps / self.config.epsilon_steps)
        return self.config.epsilon_start + progress * (
            self.config.epsilon_min - self.config.epsilon_start
        )

    def end_episode(self):
        """Decay paper-style exploration once per completed workload pass.

        This is not called by act(): the paper decays after the outer job loop,
        rather than after every individual scheduling decision. The current
        routing simulator uses one day of arrivals per episode.
        """
        self.episodes += 1

    def validate_state(self, state):
        """Return finite float32[F] input or reject a shape/value mismatch."""
        value = np.asarray(state, np.float32)
        if value.shape != (self.states,) or not np.isfinite(value).all():
            raise ValueError(
                "observation must have the expected shape and finite values"
            )
        return value

    def validate_mask(self, mask, terminal=False):
        """Return bool[J]; only terminal NEXT-state masks may be entirely False."""
        value = np.asarray(mask, bool)
        if value.shape != (self.actions,) or (not terminal and not value.any()):
            raise ValueError("invalid action mask")
        return value

    @torch.no_grad()
    def q_values(self, state):
        """Return unmasked float[J] Q scores for one state, without gradients."""
        return self.model(torch.from_numpy(self.validate_state(state))[None])[0].numpy()

    def act(self, state, mask, explore=True):
        """Choose a legal VC, exploring uniformly among legal actions.

        Standalone use increments steps here. Ensemble training selects shared
        actions externally and increments each learner's counter in src.train.
        """
        state, mask = self.validate_state(state), self.validate_mask(mask)
        if explore and self.rng.random() < self.epsilon:
            action = int(self.rng.choice(np.flatnonzero(mask)))
        else:
            action = int(np.where(mask, self.q_values(state), -np.inf).argmax())
        if explore:
            self.steps += 1
        return action

    def remember(
        self, state, action, reward, next_state, terminated, next_mask, minutes=1.0
    ):
        """Validate/store one transition; next_mask belongs to next_state.

        terminated means case completion, not a checkpoint/budget cutoff.
        minutes is retained for compatibility; current routing always passes 1.
        """
        if (
            not 0 <= action < self.actions
            or not np.isfinite(reward)
            or not np.isfinite(minutes)
            or minutes <= 0
        ):
            raise ValueError("invalid transition")
        self.memory.append(
            states=self.validate_state(state),
            actions=action,
            rewards=reward,
            next_states=self.validate_state(next_state),
            terminated=terminated,
            masks=self.validate_mask(next_mask, terminal=terminated),
            minutes=minutes,
        )

    def learn(self):
        """Apply one Huber/Adam update, or return None before replay warm-up.

        Read Q for recorded actions, build masked Double-DQN targets, backpropagate
        Huber loss, verify finite loss/gradients, then update target parameters.
        V4 adds no gradient clipping or minibatch reward normalization.
        """
        if self.memory.size < self.config.learning_starts:
            return None
        batch = {
            k: torch.from_numpy(v)
            for k, v in self.memory.sample(self.config.batch_size).items()
        }
        predicted_q = (
            self.model(batch["states"]).gather(1, batch["actions"][:, None]).squeeze(1)
        )
        rewards = batch["rewards"]
        if self.config.reward_normalization == "batch_zscore":
            rewards = (rewards - rewards.mean()) / rewards.std(
                unbiased=False
            ).clamp_min(1e-8)
        discounts = (
            torch.ones_like(batch["minutes"])
            if self.config.discount_mode == "decision"
            else batch["minutes"]
        )
        targets = double_target(
            self.model,
            self.target,
            batch["next_states"],
            batch["masks"],
            rewards,
            batch["terminated"],
            discounts,
            self.config.gamma,
        )
        loss = F.smooth_l1_loss(predicted_q, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite learning loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Log/check gradients without adding clipping absent from Algorithm 1.
        gradient_norm = torch.linalg.vector_norm(
            torch.stack(
                [
                    torch.linalg.vector_norm(p.grad)
                    for p in self.model.parameters()
                    if p.grad is not None
                ]
            )
        )
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError("nonfinite gradient")
        self.optimizer.step()
        with torch.no_grad():
            for target, online in zip(
                self.target.parameters(), self.model.parameters()
            ):
                # Algorithm 1 line 15 explicitly weights OLD target by tau.
                target.lerp_(
                    online,
                    (
                        1 - self.config.tau
                        if self.config.target_update == "paper"
                        else self.config.tau
                    ),
                )
        self.updates += 1
        self.last_diagnostics = dict(
            loss=loss.item(),
            gradient_norm=gradient_norm.item(),
            q_mean=predicted_q.mean().item(),
            target_mean=targets.mean().item(),
            raw_reward_mean=batch["rewards"].mean().item(),
            normalized_reward_mean=rewards.mean().item(),
            normalized_reward_std=rewards.std(unbiased=False).item(),
        )
        return loss.item()

    def save(self, path, context=None):
        """Atomically save a SINGLE-learner training checkpoint, not an ensemble."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        torch.save(self.checkpoint_payload(context), temporary)
        temporary.replace(path)

    def checkpoint_payload(self, context=None):
        """Return weights/Adam/replay/counters/RNG plus caller-supplied context.

        Replay can be much larger than network weights. Inference exports omit
        replay/Adam/RNG; src.train wraps full learners with protocol/topology.
        """
        return dict(
            config=asdict(self.config),
            states=self.states,
            actions=self.actions,
            online=self.model.state_dict(),
            target=self.target.state_dict(),
            optimizer=self.optimizer.state_dict(),
            replay=self.memory.state_dict(),
            rng=self.rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),
            python_rng=random.getstate(),
            steps=self.steps,
            updates=self.updates,
            episodes=self.episodes,
            context=context,
        )

    @classmethod
    def load(cls, path):
        """Load a trusted LOCAL training checkpoint; pickle can execute Python."""
        # Only local checkpoints generated by this project are accepted here.
        data = torch.load(path, map_location="cpu", weights_only=False)
        return cls.from_payload(data)

    @classmethod
    def from_payload(cls, data):
        """Return (learner, context), restoring optimizer/replay/RNG exactly.

        Missing keys in old snapshots get historical conventions, not silently
        updated v4 defaults. Never accept untrusted downloaded pickle payloads.
        """
        config = dict(data["config"])
        # Old snapshots did not record a schedule name: their exploration was
        # linear. Never reinterpret a saved run using the new default.
        config.setdefault("epsilon_schedule", "linear")
        config.setdefault("target_update", "standard")
        config.setdefault("reward_normalization", "none")
        config.setdefault("discount_mode", "elapsed")
        agent = cls(data["states"], data["actions"], D3QNConfig(**config))
        agent.model.load_state_dict(data["online"])
        agent.target.load_state_dict(data["target"])
        agent.optimizer.load_state_dict(data["optimizer"])
        agent.memory.load_state_dict(data["replay"])
        agent.rng.bit_generator.state = data["rng"]
        torch.set_rng_state(data["torch_rng"])
        random.setstate(data["python_rng"])
        agent.steps, agent.updates = data["steps"], data["updates"]
        agent.episodes = data.get("episodes", 0)
        return agent, data["context"]


# Lightweight inference exports; training checkpoints remain resumable.
from pathlib import Path
import numpy as np
import torch


class InferenceAgent:
    """Online weights only: no optimizer, target learning, replay or exploration."""

    def __init__(self, payload):
        self.states, self.actions = payload["states"], payload["actions"]
        config = payload["config"]
        self.model = DuelingNetwork(
            self.states,
            self.actions,
            config["hidden"],
            config["heads"],
            config.get("input_scale"),
        )
        self.model.load_state_dict(payload["online"])
        self.model.eval()
        self.model.requires_grad_(False)

    @torch.no_grad()
    def q_values(self, state):
        """Validate float[F] observation and return unmasked float[J] Q scores."""
        state = np.asarray(state, np.float32)
        if state.shape != (self.states,) or not np.isfinite(state).all():
            raise ValueError("invalid observation")
        return self.model(torch.from_numpy(state)[None])[0].numpy()

    def act(self, state, mask, explore=False):
        """Choose the best legal VC; explicitly refuse training-time exploration."""
        if explore:
            raise ValueError("inference exports cannot train or explore")
        mask = np.asarray(mask, bool)
        if mask.shape != (self.actions,) or not mask.any():
            raise ValueError("invalid mask")
        return int(np.where(mask, self.q_values(state), -np.inf).argmax())


def load_inference(path, export_dir=None):
    """Create/reuse a compact export from a SINGLE-learner training checkpoint.

    Cache identity uses source file size and nanosecond modification time.
    This legacy convenience is distinct from train.export_ensemble(), which
    preserves all three learners and the frozen scheduling topology.
    """
    path = Path(path)
    export_dir = (
        Path(export_dir)
        if export_dir
        else path.parents[2] / "exports" / path.parent.name
    )
    export_dir.mkdir(parents=True, exist_ok=True)
    exported = export_dir / (path.stem + "_inference.pt")
    source = dict(size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns)
    payload = None
    if exported.exists():
        cached = torch.load(exported, map_location="cpu", weights_only=True)
        if cached["source"] == source:
            payload = cached
    if payload is None:
        full = torch.load(path, map_location="cpu", weights_only=False)
        payload = {key: full[key] for key in ("config", "states", "actions", "online")}
        payload["source"] = source
        temporary = exported.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(exported)
        del full
    return InferenceAgent(payload)
