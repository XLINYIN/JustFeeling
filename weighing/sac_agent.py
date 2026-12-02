"""Continuous Soft Actor-Critic implementation for powder weighing."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from replay_buffer import ReplayBuffer
from sac_networks import (
    ObservationScaler,
    SquashedGaussianActor,
    TwinQCritic,
    soft_update,
)


@dataclass
class SACConfig:
    observation_dim: int = 23
    action_dim: int = 2
    actor_hidden_dims: tuple[int, ...] = (256, 256, 256)
    critic_hidden_dims: tuple[int, ...] = (256, 256)
    # Policy observations are already dimensionless [0, 1] values.  Keep this
    # at one so the learner applies no second, cross-field normalization.
    mass_reference_kg: float = 1.0
    gamma: float = 0.99
    tau: float = 0.005
    actor_learning_rate: float = 3.0e-4
    critic_learning_rate: float = 3.0e-4
    alpha_continuous: float = 0.2
    replay_capacity: int = 1_000_000
    batch_size: int = 256
    learning_starts: int = 1_200
    updates_per_step: int = 1
    reward_schema: str = "precision_reset_initial_mass_drop40_v1"
    training_protocol: dict = field(default_factory=dict)


class PowderSACAgent:
    """SAC learner whose actor emits the environment's ``[speed_fraction, angle_fraction]`` action."""

    def __init__(
        self,
        config: SACConfig,
        device: str | torch.device,
        seed: int | None = None,
    ):
        self.config = config
        if config.action_dim != 2 or not math.isfinite(config.alpha_continuous) or config.alpha_continuous <= 0:
            raise ValueError("Two continuous action coordinates and a positive entropy coefficient are required")
        self.device = torch.device(device)
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        self.scaler = ObservationScaler(
            config.mass_reference_kg,
            config.observation_dim,
        ).to(self.device)
        self.actor = SquashedGaussianActor(
            config.observation_dim,
            config.action_dim,
            config.actor_hidden_dims,
        ).to(self.device)
        self.critic = TwinQCritic(
            config.observation_dim,
            config.action_dim,
            config.critic_hidden_dims,
        ).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).to(self.device)
        self.target_critic.requires_grad_(False)

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=config.actor_learning_rate
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=config.critic_learning_rate
        )
        # Shared with the distributed samplers and restored with the policy.
        self.log_alpha = torch.tensor([math.log(config.alpha_continuous)], device=self.device)
        self.replay = ReplayBuffer(
            config.observation_dim,
            config.action_dim,
            config.replay_capacity,
            seed,
        )
        self.environment_steps = 0
        self.gradient_steps = 0
        self.training_state: dict = {}

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha[0].exp()

    def _scale(self, observations: torch.Tensor) -> torch.Tensor:
        return self.scaler(observations.to(self.device, dtype=torch.float32))

    @torch.no_grad()
    def act(self, observation, deterministic: bool = False) -> np.ndarray:
        """Sample one action or a batch of actions.

        A one-dimensional observation keeps the legacy ``(action_dim,)``
        result; a two-dimensional observation returns ``(N, action_dim)``.
        """
        tensor = torch.as_tensor(
            observation,
            dtype=torch.float32,
            device=self.device,
        )
        single = tensor.ndim == 1
        if single:
            tensor = tensor.reshape(1, self.config.observation_dim)
        elif tensor.ndim != 2 or tensor.shape[1] != self.config.observation_dim:
            raise ValueError(
                "observation must have shape "
                f"({self.config.observation_dim},) or "
                f"(N, {self.config.observation_dim})"
            )
        sample = self.actor.sample(
            self._scale(tensor),
            deterministic=deterministic,
            with_log_prob=False,
        )
        actions = sample.action.cpu().numpy()
        return actions[0] if single else actions

    def ready_to_update(self) -> bool:
        return (
            self.environment_steps >= self.config.learning_starts
            and len(self.replay) >= self.config.batch_size
        )

    def update(self) -> dict[str, float]:
        batch = self.replay.sample(self.config.batch_size, self.device)
        obs = self._scale(batch.observations)
        next_obs = self._scale(batch.next_observations)
        with torch.no_grad():
            next_sample = self.actor.sample(next_obs)
            q1_next, q2_next = self.target_critic(next_obs, next_sample.action)
            soft_value = torch.minimum(q1_next, q2_next) - self.alpha * next_sample.log_prob
            target = batch.rewards + self.config.gamma * (1.0 - batch.dones) * soft_value

        q1, q2 = self.critic(obs, batch.actions)
        critic_loss = F.smooth_l1_loss(q1, target) + F.smooth_l1_loss(q2, target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        self.critic.requires_grad_(False)
        try:
            sample = self.actor.sample(obs)
            policy_q1, policy_q2 = self.critic(obs, sample.action)
            actor_loss = (self.alpha * sample.log_prob - torch.minimum(policy_q1, policy_q2)).mean()
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
        finally:
            self.critic.requires_grad_(True)

        soft_update(self.target_critic, self.critic, self.config.tau)
        self.gradient_steps += 1
        return {
            "critic_loss": float(critic_loss.detach()),
            "actor_loss": float(actor_loss.detach()),
            "alpha": float(self.alpha),
            "policy_entropy": float(-sample.log_prob.detach().mean()),
            "mean_q1": float(q1.detach().mean()),
            "mean_q2": float(q2.detach().mean()),
        }

    def save(self, path: str | Path, include_replay: bool = True) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 4,
            "config": asdict(self.config),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach(),
            "environment_steps": self.environment_steps,
            "gradient_steps": self.gradient_steps,
            "training_state": self.training_state,
            "torch_rng_state": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
        if include_replay:
            payload["replay"] = self.replay.state_dict()
        # Keep the last complete checkpoint recoverable if a scheduler or
        # terminal signal interrupts a save.
        temporary_fd, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
        )
        os.close(temporary_fd)
        temporary = Path(temporary_name)
        previous_temporary: Path | None = None
        try:
            torch.save(payload, temporary)
            if destination.exists():
                previous_temporary = destination.with_name(
                    f".{destination.name}.prev.tmp-{os.getpid()}"
                )
                shutil.copyfile(destination, previous_temporary)
                os.replace(previous_temporary, destination.with_name(destination.name + ".prev"))
                previous_temporary = None
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
            if previous_temporary is not None:
                previous_temporary.unlink(missing_ok=True)

    def load(self, path: str | Path, load_replay: bool = True) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        saved_config = dict(payload.get("config", {}))
        # Validate before touching any network, optimizer, counter or RNG.
        # Matching dimensions alone cannot distinguish 2-15 from 2-12 mm,
        # theoretical-charge observations, or an old reward/target contract.
        if payload.get("format_version") != 4 or not saved_config.get("training_protocol"):
            raise ValueError("checkpoint has no precision training protocol; start this copy from zero")
        canonical = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":"))
        if canonical(saved_config) != canonical(asdict(self.config)):
            raise ValueError("checkpoint training protocol/configuration differs; refusing incompatible resume")
        if load_replay and "replay" not in payload:
            raise ValueError("training resume requires the complete replay buffer")
        expected = torch.tensor([self.config.alpha_continuous], device=self.device)
        if payload['log_alpha'].shape != (1,) or not torch.allclose(payload['log_alpha'].exp(), expected):
            raise ValueError('Checkpoint entropy coefficients differ')
        saved_observation_dim = int(saved_config.get("observation_dim", -1))
        saved_action_dim = int(saved_config.get("action_dim", -1))
        if saved_observation_dim != self.config.observation_dim or saved_action_dim != self.config.action_dim:
            raise ValueError(
                "checkpoint observation/action schema does not match this agent: "
                f"saved=({saved_observation_dim}, {saved_action_dim}), "
                f"current=({self.config.observation_dim}, {self.config.action_dim})"
            )
        self.actor.load_state_dict(payload["actor"])
        self.critic.load_state_dict(payload["critic"])
        self.target_critic.load_state_dict(payload["target_critic"])
        self.actor_optimizer.load_state_dict(payload["actor_optimizer"])
        self.critic_optimizer.load_state_dict(payload["critic_optimizer"])
        with torch.no_grad():
            self.log_alpha.copy_(payload["log_alpha"].to(self.device))
        self.environment_steps = int(payload["environment_steps"])
        self.gradient_steps = int(payload["gradient_steps"])
        self.training_state = copy.deepcopy(payload.get("training_state", {}))
        if "torch_rng_state" in payload:
            torch.set_rng_state(payload["torch_rng_state"].cpu())
        if torch.cuda.is_available() and "cuda_rng_state_all" in payload:
            # ``torch.load(..., map_location=self.device)`` places saved CUDA
            # RNG tensors on the current GPU, while set_rng_state_all expects
            # CPU ByteTensors. Convert explicitly so checkpoint recovery works
            # for CUDA workers as well as CPU smoke tests.
            cuda_rng_states = [
                state.detach().cpu().to(dtype=torch.uint8)
                for state in payload["cuda_rng_state_all"]
            ]
            torch.cuda.set_rng_state_all(cuda_rng_states)
        if load_replay and "replay" in payload:
            self.replay.load_state_dict(payload["replay"])
