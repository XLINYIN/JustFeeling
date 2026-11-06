"""Trainable standard Soft Actor-Critic implementation for powder weighing."""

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
    observation_dim: int = 8
    action_dim: int = 3
    actor_hidden_dims: tuple[int, ...] = (256, 256, 256)
    critic_hidden_dims: tuple[int, ...] = (256, 256)
    # Policy observations are already dimensionless [0, 1] values.  Keep this
    # at one so the learner applies no second, cross-field normalization.
    mass_reference_kg: float = 1.0
    gamma: float = 0.99
    tau: float = 0.005
    actor_learning_rate: float = 3.0e-4
    critic_learning_rate: float = 3.0e-4
    entropy_learning_rate: float = 3.0e-4
    target_entropy: float = -3.0
    fixed_alpha: float | None = None
    replay_capacity: int = 1_000_000
    batch_size: int = 256
    learning_starts: int = 1_200
    updates_per_step: int = 1
    reward_schema: str = "precision_reset_initial_mass_drop20_v2"
    training_protocol: dict = field(default_factory=dict)


class PowderSACAgent:
    """SAC learner whose actor emits the environment's ``[0, 1]^3`` action."""

    def __init__(
        self,
        config: SACConfig,
        device: str | torch.device,
        seed: int | None = None,
    ):
        self.config = config
        if config.fixed_alpha is not None and (not math.isfinite(config.fixed_alpha) or config.fixed_alpha <= 0):
            raise ValueError("fixed_alpha must be finite and positive")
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
        self.log_alpha = torch.zeros(
            1,
            device=self.device,
            requires_grad=True,
        )
        if config.fixed_alpha is not None:
            with torch.no_grad():
                self.log_alpha.fill_(math.log(config.fixed_alpha))
            self.log_alpha.requires_grad_(False)
        self.alpha_optimizer = torch.optim.Adam(
            (self.log_alpha,), lr=config.entropy_learning_rate
        )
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
        return self.log_alpha.exp()

    def _scale(self, observations: torch.Tensor) -> torch.Tensor:
        return self.scaler(observations.to(self.device, dtype=torch.float32))

    def update_temperature(self, log_prob: torch.Tensor) -> torch.Tensor:
        if self.config.fixed_alpha is not None:
            return torch.zeros((), device=self.device)
        loss = -(self.log_alpha * (log_prob.detach() + self.config.target_entropy)).mean()
        self.alpha_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.alpha_optimizer.step()
        return loss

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
        observations = self._scale(batch.observations)
        next_observations = self._scale(batch.next_observations)

        with torch.no_grad():
            next_policy = self.actor.sample(next_observations)
            target_q1, target_q2 = self.target_critic(
                next_observations,
                next_policy.action,
            )
            target_q = (
                torch.minimum(target_q1, target_q2)
                - self.alpha.detach() * next_policy.log_prob
            )
            q_target = batch.rewards + (
                self.config.gamma * (1.0 - batch.dones) * target_q
            )

        q1, q2 = self.critic(observations, batch.actions)
        critic_loss = F.smooth_l1_loss(q1, q_target) + F.smooth_l1_loss(
            q2, q_target
        )
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        policy = self.actor.sample(observations)
        policy_q1, policy_q2 = self.critic(observations, policy.action)
        policy_q = torch.minimum(policy_q1, policy_q2)
        actor_loss = (
            self.alpha.detach() * policy.log_prob - policy_q
        ).mean()
        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()

        alpha_loss = self.update_temperature(policy.log_prob)

        soft_update(self.target_critic, self.critic, self.config.tau)
        self.gradient_steps += 1
        return {
            "critic_loss": float(critic_loss.detach().cpu()),
            "actor_loss": float(actor_loss.detach().cpu()),
            "alpha_loss": float(alpha_loss.detach().cpu()),
            "alpha": float(self.alpha.detach().cpu()),
            "mean_q1": float(q1.detach().mean().cpu()),
            "mean_q2": float(q2.detach().mean().cpu()),
        }

    def save(self, path: str | Path, include_replay: bool = True) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 2,
            "config": asdict(self.config),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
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
        saved_config.setdefault("fixed_alpha", None)
        # Validate before touching any network, optimizer, counter or RNG.
        # Matching dimensions alone cannot distinguish 2-15 from 2-12 mm,
        # theoretical-charge observations, or an old reward/target contract.
        if payload.get("format_version") != 2 or not saved_config.get("training_protocol"):
            raise ValueError("checkpoint has no precision training protocol; start this copy from zero")
        canonical = lambda value: json.dumps(value, sort_keys=True, separators=(",", ":"))
        if canonical(saved_config) != canonical(asdict(self.config)):
            raise ValueError("checkpoint training protocol/configuration differs; refusing incompatible resume")
        if load_replay and "replay" not in payload:
            raise ValueError("training resume requires the complete replay buffer")
        if self.config.fixed_alpha is not None and not math.isclose(
            float(payload["log_alpha"].exp().item()), self.config.fixed_alpha, rel_tol=1e-6
        ):
            raise ValueError("checkpoint alpha does not match fixed_alpha; migrate explicitly")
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
        self.alpha_optimizer.load_state_dict(payload["alpha_optimizer"])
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
