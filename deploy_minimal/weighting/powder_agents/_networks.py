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
