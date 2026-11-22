"""Neural-network components for the powder-weighing SAC agent."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn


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
    """Identity scaler for the already-normalized observation contract."""

    def __init__(
        self,
        mass_reference_kg: float = 1.0,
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


class QNetwork(nn.Module):
    """One state-action value network."""

    def __init__(
        self,
        observation_dim: int = 8,
        action_dim: int = 3,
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
        action_dim: int = 3,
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
