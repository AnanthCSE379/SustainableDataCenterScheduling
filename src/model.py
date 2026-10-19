"""Masked Double Dueling DQN; no work is performed on import.

Maintained replacement for the supplied, preserved models/exports/d3qn.py.
Paper architecture, optimizer, per-job discount, reward Z-scores and the printed
target update are defaults. Huber loss, indexed replay and checkpointing remain.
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
    gamma: float = .99
    learning_rate: float = 1e-4
    replay_capacity: int = 100_000
    batch_size: int = 128
    learning_starts: int = 1_000
    epsilon_start: float = .4
    epsilon_min: float = .1
    epsilon_schedule: str = 'multiplicative'
    epsilon_decay: float = .995
    # Retained to reproduce checkpoints made with the original linear schedule.
    epsilon_steps: int = 100_000
    tau: float = .01
    target_update: str = 'paper'
    reward_normalization: str = 'batch_zscore'
    discount_mode: str = 'decision'
    seed: int = 0
    hidden: tuple = (128, 128, 128)
    heads: tuple = (64, 32)

    def __post_init__(self):
        if not (0 < self.gamma <= 1 and np.isfinite(self.gamma)):
            raise ValueError('invalid gamma')
        if not (0 < self.learning_rate and np.isfinite(self.learning_rate)):
            raise ValueError('invalid learning rate')
        if not (1 <= self.batch_size <= self.learning_starts <= self.replay_capacity):
            raise ValueError('batch_size <= learning_starts <= replay_capacity required')
        if not (0 <= self.epsilon_min <= self.epsilon_start <= 1):
            raise ValueError('invalid exploration bounds')
        if self.epsilon_schedule not in ('linear', 'multiplicative'):
            raise ValueError('unknown exploration schedule')
        if not np.isfinite(self.epsilon_decay) or not 0 < self.epsilon_decay <= 1:
            raise ValueError('epsilon_decay must be finite and in (0, 1]')
        if self.epsilon_steps < 1 or not 0 < self.tau <= 1:
            raise ValueError('invalid schedule or target update')
        if self.target_update not in ('paper', 'standard') or self.reward_normalization not in ('batch_zscore', 'none'):
            raise ValueError('invalid target/reward convention')
        if self.discount_mode not in ('decision', 'elapsed'):
            raise ValueError('invalid discount clock')
        if not self.hidden or any(n < 1 for n in (*self.hidden, *self.heads)):
            raise ValueError('invalid network widths')

    @classmethod
    def paper(cls, **overrides):
        return cls(**({'gamma': .99} | overrides))


def mlp(widths):
    layers = []
    for i, (a, b) in enumerate(zip(widths, widths[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(widths) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class DuelingNetwork(nn.Module):
    def __init__(self, states, actions, hidden=(128, 128, 128), heads=(64, 32)):
        super().__init__()
        self.trunk = nn.Sequential(mlp((states, *hidden)), nn.ReLU())
        self.value = mlp((hidden[-1], *heads, 1))
        self.advantage = mlp((hidden[-1], *heads, actions))

    def forward(self, state):
        features = self.trunk(state)
        advantages = self.advantage(features)
        return self.value(features) + advantages - advantages.mean(-1, keepdim=True)


class ReplayBuffer:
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
        for name, value in values.items():
            self.arrays[name][self.position] = value
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, count):
        if count > self.size:
            raise ValueError('not enough replay entries')
        indices = self.rng.integers(0, self.size, size=count)
        return {name: value[indices] for name, value in self.arrays.items()}

    def state_dict(self):
        return dict(arrays={k: v[:self.size].copy() for k, v in self.arrays.items()},
                    position=self.position, size=self.size, rng=self.rng.bit_generator.state)

    def load_state_dict(self, state):
        self.position, self.size = state['position'], state['size']
        for key, value in state['arrays'].items():
            self.arrays[key][:self.size] = value
        self.rng.bit_generator.state = state['rng']


@torch.no_grad()
def double_target(online, target, next_states, masks, rewards, terminated, minutes, gamma):
    # Terminal transitions need no legal successor; make their placeholder safe.
    safe_masks = masks.clone()
    safe_masks[terminated] = True
    actions = online(next_states).masked_fill(~safe_masks, -torch.inf).argmax(1)
    values = target(next_states).gather(1, actions[:, None]).squeeze(1)
    values = torch.where(terminated, torch.zeros_like(values), values)
    return rewards + torch.pow(gamma, minutes) * values


class D3QN:
    def __init__(self, states, actions, config=None):
        self.config = config or D3QNConfig()
        self.states, self.actions = states, actions
        torch.manual_seed(self.config.seed)
        self.rng = np.random.default_rng(self.config.seed)
        self.model = DuelingNetwork(states, actions, self.config.hidden, self.config.heads)
        self.target = DuelingNetwork(states, actions, self.config.hidden, self.config.heads)
        self.target.load_state_dict(self.model.state_dict())
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        self.memory = ReplayBuffer(self.config.replay_capacity, states, actions, self.config.seed)
        self.steps = self.updates = self.episodes = 0
        self.last_diagnostics = {}

    @property
    def epsilon(self):
        if self.config.epsilon_schedule == 'multiplicative':
            return max(self.config.epsilon_min,
                       self.config.epsilon_start * self.config.epsilon_decay ** self.episodes)
        progress = min(1., self.steps / self.config.epsilon_steps)
        return self.config.epsilon_start + progress * (self.config.epsilon_min - self.config.epsilon_start)

    def end_episode(self):
        """Decay paper-style exploration once per completed workload pass.

        This is not called by act(): the paper decays after the outer job loop,
        rather than after every individual scheduling decision. The current
        routing simulator uses one day of arrivals per episode.
        """
        self.episodes += 1

    def validate_state(self, state):
        value = np.asarray(state, np.float32)
        if value.shape != (self.states,) or not np.isfinite(value).all():
            raise ValueError('observation must have the expected shape and finite values')
        return value

    def validate_mask(self, mask, terminal=False):
        value = np.asarray(mask, bool)
        if value.shape != (self.actions,) or (not terminal and not value.any()):
            raise ValueError('invalid action mask')
        return value

    @torch.no_grad()
    def q_values(self, state):
        return self.model(torch.from_numpy(self.validate_state(state))[None])[0].numpy()

    def act(self, state, mask, explore=True):
        state, mask = self.validate_state(state), self.validate_mask(mask)
        if explore and self.rng.random() < self.epsilon:
            action = int(self.rng.choice(np.flatnonzero(mask)))
        else:
            action = int(np.where(mask, self.q_values(state), -np.inf).argmax())
        if explore:
            self.steps += 1
        return action

    def remember(self, state, action, reward, next_state, terminated, next_mask, minutes=1.):
        if not 0 <= action < self.actions or not np.isfinite(reward) or not np.isfinite(minutes) or minutes <= 0:
            raise ValueError('invalid transition')
        self.memory.append(states=self.validate_state(state), actions=action, rewards=reward,
                           next_states=self.validate_state(next_state), terminated=terminated,
                           masks=self.validate_mask(next_mask, terminal=terminated), minutes=minutes)

    def learn(self):
        if self.memory.size < self.config.learning_starts:
            return None
        batch = {k: torch.from_numpy(v) for k, v in self.memory.sample(self.config.batch_size).items()}
        q = self.model(batch['states']).gather(1, batch['actions'][:, None]).squeeze(1)
        rewards = batch['rewards']
        if self.config.reward_normalization == 'batch_zscore':
            rewards = (rewards-rewards.mean())/rewards.std(unbiased=False).clamp_min(1e-8)
        discounts = torch.ones_like(batch['minutes']) if self.config.discount_mode == 'decision' else batch['minutes']
        targets = double_target(self.model, self.target, batch['next_states'], batch['masks'],
                                rewards, batch['terminated'], discounts, self.config.gamma)
        loss = F.smooth_l1_loss(q, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite learning loss')
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Log/check gradients without adding clipping absent from Algorithm 1.
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad)
                                                     for p in self.model.parameters() if p.grad is not None]))
        if not torch.isfinite(norm):
            raise FloatingPointError('nonfinite gradient')
        self.optimizer.step()
        with torch.no_grad():
            for target, online in zip(self.target.parameters(), self.model.parameters()):
                # Algorithm 1 line 15 explicitly weights OLD target by tau.
                target.lerp_(online, 1-self.config.tau if self.config.target_update == 'paper' else self.config.tau)
        self.updates += 1
        self.last_diagnostics = dict(loss=loss.item(), gradient_norm=norm.item(),
                                     q_mean=q.mean().item(), target_mean=targets.mean().item(),
                                     raw_reward_mean=batch['rewards'].mean().item(),
                                     normalized_reward_mean=rewards.mean().item(),
                                     normalized_reward_std=rewards.std(unbiased=False).item())
        return loss.item()

    def save(self, path, context=None):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        torch.save(self.checkpoint_payload(context), temporary)
        temporary.replace(path)

    def checkpoint_payload(self, context=None):
        return dict(config=asdict(self.config), states=self.states, actions=self.actions,
                       online=self.model.state_dict(), target=self.target.state_dict(),
                       optimizer=self.optimizer.state_dict(), replay=self.memory.state_dict(),
                       rng=self.rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                       python_rng=random.getstate(), steps=self.steps, updates=self.updates,
                       episodes=self.episodes,
                       context=context)

    @classmethod
    def load(cls, path):
        # Only local checkpoints generated by this project are accepted here.
        data = torch.load(path, map_location='cpu', weights_only=False)
        return cls.from_payload(data)

    @classmethod
    def from_payload(cls, data):
        config = dict(data['config'])
        # Old snapshots did not record a schedule name: their exploration was
        # linear. Never reinterpret a saved run using the new default.
        config.setdefault('epsilon_schedule', 'linear')
        config.setdefault('target_update', 'standard')
        config.setdefault('reward_normalization', 'none')
        config.setdefault('discount_mode', 'elapsed')
        agent = cls(data['states'], data['actions'], D3QNConfig(**config))
        agent.model.load_state_dict(data['online']); agent.target.load_state_dict(data['target'])
        agent.optimizer.load_state_dict(data['optimizer']); agent.memory.load_state_dict(data['replay'])
        agent.rng.bit_generator.state = data['rng']; torch.set_rng_state(data['torch_rng'])
        random.setstate(data['python_rng']); agent.steps, agent.updates = data['steps'], data['updates']
        agent.episodes = data.get('episodes', 0)
        return agent, data['context']


# Lightweight inference exports; training checkpoints remain resumable.
from pathlib import Path
import numpy as np
import torch


class InferenceAgent:
    def __init__(self, payload):
        self.states,self.actions=payload['states'],payload['actions']
        config=payload['config']
        self.model=DuelingNetwork(self.states,self.actions,config['hidden'],config['heads'])
        self.model.load_state_dict(payload['online']);self.model.eval()
        self.model.requires_grad_(False)

    @torch.no_grad()
    def q_values(self,state):
        state=np.asarray(state,np.float32)
        if state.shape!=(self.states,) or not np.isfinite(state).all():
            raise ValueError('invalid observation')
        return self.model(torch.from_numpy(state)[None])[0].numpy()

    def act(self,state,mask,explore=False):
        if explore:raise ValueError('inference exports cannot train or explore')
        mask=np.asarray(mask,bool)
        if mask.shape!=(self.actions,) or not mask.any():raise ValueError('invalid mask')
        return int(np.where(mask,self.q_values(state),-np.inf).argmax())


def load_inference(path,export_dir=None):
    path=Path(path)
    export_dir=Path(export_dir) if export_dir else path.parents[2]/'exports'/path.parent.name
    export_dir.mkdir(parents=True,exist_ok=True)
    exported=export_dir/(path.stem+'_inference.pt')
    source=dict(size=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns)
    payload=None
    if exported.exists():
        cached=torch.load(exported,map_location='cpu',weights_only=True)
        if cached['source']==source:payload=cached
    if payload is None:
        full=torch.load(path,map_location='cpu',weights_only=False)
        payload={key:full[key] for key in ('config','states','actions','online')}
        payload['source']=source
        temporary=exported.with_suffix('.tmp')
        torch.save(payload,temporary);temporary.replace(exported)
        del full
    return InferenceAgent(payload)
