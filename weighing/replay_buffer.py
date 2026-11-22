"""Numpy replay buffer for one-environment powder SAC training."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class ReplayBatch:
    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_observations: torch.Tensor
    dones: torch.Tensor


class ReplayBuffer:
    """Fixed-capacity ring buffer with serializable used entries."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        capacity: int,
        seed: int | None = None,
    ):
        if observation_dim <= 0 or action_dim <= 0 or capacity <= 0:
            raise ValueError("replay dimensions and capacity must be positive")
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.capacity = int(capacity)
        self._observations = np.empty(
            (capacity, observation_dim), dtype=np.float32
        )
        self._actions = np.empty((capacity, action_dim), dtype=np.float32)
        self._rewards = np.empty((capacity, 1), dtype=np.float32)
        self._next_observations = np.empty(
            (capacity, observation_dim), dtype=np.float32
        )
        self._dones = np.empty((capacity, 1), dtype=np.float32)
        self._position = 0
        self._size = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        observation,
        action,
        reward: float,
        next_observation,
        done: bool,
    ) -> None:
        observation_array = np.asarray(observation, dtype=np.float32)
        action_array = np.asarray(action, dtype=np.float32)
        next_observation_array = np.asarray(
            next_observation, dtype=np.float32
        )
        if observation_array.shape != (self.observation_dim,):
            raise ValueError("observation has the wrong shape")
        if next_observation_array.shape != (self.observation_dim,):
            raise ValueError("next_observation has the wrong shape")
        if action_array.shape != (self.action_dim,):
            raise ValueError("action has the wrong shape")

        if not np.isfinite(action_array).all() or action_array[0] not in (0.,1.) or not 0 <= action_array[1] <= 1:
            raise ValueError('replay requires an executed hybrid mode and bounded angle')

        index = self._position
        self._observations[index] = observation_array
        self._actions[index] = action_array
        self._rewards[index, 0] = float(reward)
        self._next_observations[index] = next_observation_array
        self._dones[index, 0] = float(done)
        self._position = (self._position + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def add_batch(
        self,
        observations,
        actions,
        rewards,
        next_observations,
        dones,
    ) -> None:
        """Append a vector-environment transition batch."""
        observations_array = np.asarray(observations, dtype=np.float32)
        actions_array = np.asarray(actions, dtype=np.float32)
        rewards_array = np.asarray(rewards, dtype=np.float32).reshape(-1)
        next_array = np.asarray(next_observations, dtype=np.float32)
        dones_array = np.asarray(dones, dtype=np.bool_).reshape(-1)
        batch_size = observations_array.shape[0]
        expected_observations = (batch_size, self.observation_dim)
        expected_actions = (batch_size, self.action_dim)
        if observations_array.shape != expected_observations:
            raise ValueError(
                f"observations must have shape {expected_observations}"
            )
        if next_array.shape != expected_observations:
            raise ValueError(
                f"next_observations must have shape {expected_observations}"
            )
        if actions_array.shape != expected_actions:
            raise ValueError(f"actions must have shape {expected_actions}")
        if rewards_array.shape != (batch_size,):
            raise ValueError(f"rewards must have shape ({batch_size},)")
        if dones_array.shape != (batch_size,):
            raise ValueError(f"dones must have shape ({batch_size},)")
        for index in range(batch_size):
            self.add(
                observations_array[index],
                actions_array[index],
                float(rewards_array[index]),
                next_array[index],
                bool(dones_array[index]),
            )

    def sample(self, batch_size: int, device: torch.device) -> ReplayBatch:
        if batch_size <= 0 or batch_size > self._size:
            raise ValueError("batch_size must be in [1, replay size]")
        indices = self._rng.integers(0, self._size, size=batch_size)

        def tensor(values: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(values[indices], device=device)

        return ReplayBatch(
            observations=tensor(self._observations),
            actions=tensor(self._actions),
            rewards=tensor(self._rewards),
            next_observations=tensor(self._next_observations),
            dones=tensor(self._dones),
        )

    def state_dict(self) -> dict:
        size = self._size
        return {
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "capacity": self.capacity,
            "position": self._position,
            "size": size,
            "observations": self._observations[:size].copy(),
            "actions": self._actions[:size].copy(),
            "rewards": self._rewards[:size].copy(),
            "next_observations": self._next_observations[:size].copy(),
            "dones": self._dones[:size].copy(),
            "rng_state": self._rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict) -> None:
        if int(state["observation_dim"]) != self.observation_dim:
            raise ValueError("checkpoint observation dimension differs")
        if int(state["action_dim"]) != self.action_dim:
            raise ValueError("checkpoint action dimension differs")
        size = int(state["size"])
        if size < 0 or size > self.capacity:
            raise ValueError("checkpoint replay does not fit this buffer")
        self._observations[:size] = state["observations"]
        self._actions[:size] = state["actions"]
        self._rewards[:size] = state["rewards"]
        self._next_observations[:size] = state["next_observations"]
        self._dones[:size] = state["dones"]
        self._size = size
        self._position = int(state["position"]) % self.capacity
        self._rng.bit_generator.state = state["rng_state"]
