"""Neural-network components for the powder-weighing SAC agent."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn
from torch.distributions import Normal


@dataclass(frozen=True)
class PolicySample:
    """One reparameterized policy sample in environment action coordinates."""

    action: torch.Tensor
    log_prob: torch.Tensor | None
    mean_action: torch.Tensor


def _mlp(
    input_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous_dim = int(input_dim)
    for hidden_dim in hidden_dims:
        layers.extend((nn.Linear(previous_dim, int(hidden_dim)), nn.ReLU()))
        previous_dim = int(hidden_dim)
    layers.append(nn.Linear(previous_dim, int(output_dim)))
    return nn.Sequential(*layers)


class ObservationScaler(nn.Module):
    """Deterministically rescale the two kg-valued observation channels."""

    def __init__(
        self,
        mass_reference_kg: float = 1.0e-4,
        observation_dim: int = 8,
    ):
        super().__init__()
        if not math.isfinite(mass_reference_kg) or mass_reference_kg <= 0.0:
            raise ValueError("mass_reference_kg must be positive and finite")
        if observation_dim < 2:
            raise ValueError("observation_dim must include the two mass channels")
        self.observation_dim = int(observation_dim)
        scale = torch.ones(self.observation_dim, dtype=torch.float32)
        scale[0:2] = 1.0 / float(mass_reference_kg)
        self.register_buffer("scale", scale)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.shape[-1] != self.observation_dim:
            raise ValueError(
                "powder observation must have final dimension "
                f"{self.observation_dim}, "
                f"received {tuple(observation.shape)}"
            )
        return observation * self.scale


class SquashedGaussianActor(nn.Module):
    """SAC actor whose external action is bounded to ``[0, 1]^4``."""

    def __init__(
        self,
        observation_dim: int = 8,
        action_dim: int = 4,
        hidden_dims: Sequence[int] = (256, 256, 256),
        log_std_min: float = -20.0,
        log_std_max: float = 2.0,
    ):
        super().__init__()
        if observation_dim <= 0 or action_dim <= 0:
            raise ValueError("observation_dim and action_dim must be positive")
        if log_std_max <= log_std_min:
            raise ValueError("log_std_max must be greater than log_std_min")
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)

        trunk_dims = tuple(int(value) for value in hidden_dims)
        if not trunk_dims or any(value <= 0 for value in trunk_dims):
            raise ValueError("hidden_dims must contain positive dimensions")
        self.trunk = nn.Sequential(
            _mlp(
                observation_dim,
                trunk_dims[:-1],
                trunk_dims[-1],
            ),
            nn.ReLU(),
        )
        self.mean = nn.Linear(trunk_dims[-1], action_dim)
        self.log_std = nn.Linear(trunk_dims[-1], action_dim)
        nn.init.uniform_(self.mean.weight, -3.0e-3, 3.0e-3)
        nn.init.uniform_(self.mean.bias, -3.0e-3, 3.0e-3)
        nn.init.uniform_(self.log_std.weight, -3.0e-3, 3.0e-3)
        nn.init.uniform_(self.log_std.bias, -3.0e-3, 3.0e-3)

    def forward(
        self,
        observation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if observation.shape[-1] != self.observation_dim:
            raise ValueError(
                f"actor expected observation dimension {self.observation_dim}"
            )
        features = self.trunk(observation)
        mean = self.mean(features)
        log_std = self.log_std(features).clamp(
            self.log_std_min,
            self.log_std_max,
        )
        return mean, log_std

    def sample(
        self,
        observation: torch.Tensor,
        *,
        deterministic: bool = False,
        with_log_prob: bool = True,
    ) -> PolicySample:
        """Sample with reparameterization and transform to ``[0, 1]``."""
        mean, log_std = self.forward(observation)
        distribution = Normal(mean, log_std.exp())
        pre_tanh = mean if deterministic else distribution.rsample()
        squashed = torch.tanh(pre_tanh)
        action = 0.5 * (squashed + 1.0)
        mean_action = 0.5 * (torch.tanh(mean) + 1.0)

        log_prob = None
        if with_log_prob:
            epsilon = torch.finfo(action.dtype).eps
            # dy/dx = 0.5 * (1 - tanh(x)^2) for y in [0, 1].
            correction = torch.log(1.0 - squashed.square() + epsilon)
            log_prob = (
                distribution.log_prob(pre_tanh)
                - correction
                + math.log(2.0)
            ).sum(dim=-1, keepdim=True)
        return PolicySample(action, log_prob, mean_action)


class QNetwork(nn.Module):
    """One state-action value network."""

    def __init__(
        self,
        observation_dim: int = 8,
        action_dim: int = 4,
        hidden_dims: Sequence[int] = (256, 256),
    ):
        super().__init__()
        if observation_dim <= 0 or action_dim <= 0:
            raise ValueError("observation_dim and action_dim must be positive")
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.network = _mlp(
            observation_dim + action_dim,
            hidden_dims,
            1,
        )

    def forward(
        self,
        observation: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        if observation.shape[-1] != self.observation_dim:
            raise ValueError(
                "critic observation must have final dimension "
                f"{self.observation_dim}"
            )
        if action.shape[-1] != self.action_dim:
            raise ValueError(
                f"critic action must have final dimension {self.action_dim}"
            )
        return self.network(torch.cat((observation, action), dim=-1))


class TwinQCritic(nn.Module):
    """Two independent Q functions used to reduce positive value bias."""

    def __init__(
        self,
        observation_dim: int = 8,
        action_dim: int = 4,
        hidden_dims: Sequence[int] = (256, 256),
    ):
        super().__init__()
        self.q1 = QNetwork(observation_dim, action_dim, hidden_dims)
        self.q2 = QNetwork(observation_dim, action_dim, hidden_dims)

    def forward(
        self,
        observation: torch.Tensor,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q1(observation, action), self.q2(observation, action)


@torch.no_grad()
def soft_update(
    target: nn.Module,
    source: nn.Module,
    tau: float,
) -> None:
    """Polyak-update ``target`` parameters from ``source`` parameters."""
    if not 0.0 < tau <= 1.0:
        raise ValueError("tau must be in (0, 1]")
    for target_parameter, source_parameter in zip(
        target.parameters(),
        source.parameters(),
        strict=True,
    ):
        target_parameter.lerp_(source_parameter, float(tau))
