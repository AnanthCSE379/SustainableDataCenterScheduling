"""Reward functions and online standardization for QoS and carbon objectives."""

from __future__ import annotations

import math
import numpy as np


# Default (carbon, qos) preference weights for the three ensemble agents
DEFAULT_PREFERENCES: tuple[tuple[float, float], ...] = (
    (1.8, 0.2),  # carbon focused
    (1.0, 1.0),  # balanced
    (0.2, 1.8),  # qos focused
)


def actual_running_time(max_wait_seconds: float, job_length_seconds: float) -> float:
    """Total turnaround time: max per-GPU wait plus runtime."""
    if max_wait_seconds < 0 or job_length_seconds <= 0:
        raise ValueError("max_wait_seconds must be >= 0 and job_length_seconds > 0")
    return float(max_wait_seconds + job_length_seconds)


def qos_reward(job_length_seconds: float, actual_time_seconds: float) -> float:
    """QoS score: runtime / turnaround_time, bounded in (0, 1]."""
    if job_length_seconds <= 0 or actual_time_seconds < job_length_seconds:
        raise ValueError("actual_time_seconds must be >= job_length_seconds > 0")
    return float(job_length_seconds / actual_time_seconds)


def scaled_qos_reward(r_qos: float) -> float:
    """Paper QoS scaling: 1 + r_qos in [1, 2]."""
    if not (0.0 <= r_qos <= 1.0 + 1e-12):
        raise ValueError(f"R_i^QoS must be in [0, 1], got {r_qos}")
    return float(1.0 + min(1.0, max(0.0, r_qos)))


def scaled_carbon_reward(r_ce: float) -> float:
    """Paper carbon scaling: 1 / (1 + ln(e + r_ce)) in (0, 0.5]."""
    if not np.isfinite(r_ce) or r_ce < 0.0:
        raise ValueError(f"R_i^CE must be finite and >= 0, got {r_ce}")
    return float(1.0 / (1.0 + math.log(math.e + r_ce)))


def relative_carbon_reward(r_ce: float, ref_ce: float) -> float:
    """Relative carbon saving vs running immediately on an average VC, clipped to [-1, 1]."""
    if not np.isfinite(r_ce) or r_ce < 0.0:
        raise ValueError(f"R_i^CE must be finite and >= 0, got {r_ce}")
    if not np.isfinite(ref_ce) or ref_ce < 0.0:
        raise ValueError(f"ref_ce must be finite and >= 0, got {ref_ce}")
    if ref_ce <= 1e-9:
        return 0.0
    val = 1.0 - float(r_ce) / float(ref_ce)
    return float(max(-1.0, min(1.0, val)))


def additive_reward_vector(r_ce: float, ref_ce: float, r_qos: float) -> np.ndarray:
    """Two-objective reward vector [relative_carbon_saving, r_qos]."""
    if not (0.0 <= r_qos <= 1.0 + 1e-12):
        raise ValueError(f"R_i^QoS must be in [0, 1], got {r_qos}")
    return np.array(
        [relative_carbon_reward(r_ce, ref_ce), float(min(1.0, max(0.0, r_qos)))],
        dtype=np.float64,
    )


def additive_energy_weighted_reward_vector(
    r_ce: float, ref_ce: float, r_qos: float, gpu_hours: float
) -> np.ndarray:
    """Additive reward with carbon weighted by ln(1 + gpu_hours) so heavy jobs matter more."""
    if not (0.0 <= r_qos <= 1.0 + 1e-12):
        raise ValueError(f"R_i^QoS must be in [0, 1], got {r_qos}")
    if not np.isfinite(gpu_hours) or gpu_hours < 0.0:
        raise ValueError(f"gpu_hours must be finite and >= 0, got {gpu_hours}")
    weight = math.log1p(float(gpu_hours))
    return np.array(
        [relative_carbon_reward(r_ce, ref_ce) * weight, float(min(1.0, max(0.0, r_qos)))],
        dtype=np.float64,
    )


def reward_vector(r_ce: float, r_qos: float) -> np.ndarray:
    """Paper reward vector [G(r_ce), F(r_qos)]."""
    return np.array(
        [scaled_carbon_reward(r_ce), scaled_qos_reward(r_qos)], dtype=np.float64
    )


def scalarize(
    vector_rewards: np.ndarray,
    preference: tuple[float, float] | np.ndarray,
    reward_mode: str = "paper",
) -> np.ndarray | float:
    """Combine a 2-objective reward vector (or batch of shape (B, 2)) into a scalar."""
    r = np.asarray(vector_rewards, dtype=np.float64)
    lam = np.asarray(preference, dtype=np.float64)
    if lam.shape != (2,) or not np.isfinite(lam).all() or (lam < 0).any():
        raise ValueError(f"invalid preference vector: {preference}")
    if reward_mode not in ("paper", "additive_relative", "additive_energy_weighted"):
        raise ValueError(f"unknown reward_mode: {reward_mode!r}")

    if reward_mode in ("additive_relative", "additive_energy_weighted"):
        if r.ndim == 1:
            if r.shape != (2,) or not np.isfinite(r).all():
                raise ValueError(f"invalid reward vector: {vector_rewards}")
            return float(np.dot(r, lam))
        if r.ndim == 2 and r.shape[1] == 2:
            if not np.isfinite(r).all():
                raise ValueError("invalid batch reward vectors")
            return np.sum(r * lam[None, :], axis=1)
        raise ValueError(f"expected shape (2,) or (B, 2), got {r.shape}")

    if r.ndim == 1:
        if r.shape != (2,) or not np.isfinite(r).all() or (r <= 0).any():
            raise ValueError(f"invalid reward vector: {vector_rewards}")
        return float(np.prod(np.power(r, lam)))
    if r.ndim == 2 and r.shape[1] == 2:
        if not np.isfinite(r).all() or (r <= 0).any():
            raise ValueError("invalid batch reward vectors")
        return np.prod(np.power(r, lam[None, :]), axis=1)
    raise ValueError(f"expected shape (2,) or (B, 2), got {r.shape}")


class RunningStats:
    """Online mean and std tracker (Welford's algorithm) for reward and Q-value z-scoring."""

    def __init__(self, count: int = 0, mean: float = 0.0, m2: float = 0.0):
        self.count = int(count)
        self.mean = float(mean)
        self.m2 = float(m2)

    @property
    def variance(self) -> float:
        return self.m2 / self.count if self.count > 0 else 0.0

    @property
    def std(self) -> float:
        return math.sqrt(max(self.variance, 0.0))

    def update(self, values) -> None:
        """Merge a scalar or array of finite observations using parallel Welford."""
        arr = np.asarray(values, dtype=np.float64).ravel()
        if arr.size == 0:
            return
        if not np.isfinite(arr).all():
            raise ValueError("RunningStats received nonfinite values")
        batch_count = int(arr.size)
        batch_mean = float(arr.mean())
        batch_m2 = float(np.sum((arr - batch_mean) ** 2))
        if self.count == 0:
            self.count = batch_count
            self.mean = batch_mean
            self.m2 = batch_m2
            return
        total = self.count + batch_count
        delta = batch_mean - self.mean
        self.mean = self.mean + delta * (batch_count / total)
        self.m2 = self.m2 + batch_m2 + (delta**2) * (self.count * batch_count / total)
        self.count = total

    def standardize(self, values, eps: float = 1e-6):
        """Return (values - mu) / max(sigma, eps)."""
        denom = max(self.std, eps)
        if np.ndim(values) == 0:
            return float((float(values) - self.mean) / denom)
        return (np.asarray(values, dtype=np.float64) - self.mean) / denom

    def state_dict(self) -> dict:
        return {"count": self.count, "mean": self.mean, "m2": self.m2}

    def load_state_dict(self, state: dict) -> None:
        self.count = int(state["count"])
        self.mean = float(state["mean"])
        self.m2 = float(state["m2"])
