"""Learnable incline/shake probe type and amplitude policy with Shake speed."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from endpoint_protocol import (
    INCLINE_SPEED_NORMALIZED,
    ProbeAction,
    ProbeHistory,
    ProbeType,
)
from context_encoder import EndpointContextModel


class ProbePolicy(nn.Module):
    def __init__(self, latent_dim: int = 8, hidden_dim: int = 128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(latent_dim * 2, hidden_dim), nn.SiLU(),
                                  nn.Linear(hidden_dim, hidden_dim), nn.SiLU())
        self.type_head = nn.Linear(hidden_dim, 2)
        self.amplitude_head = nn.Linear(hidden_dim, 1)
        self.speed_head = nn.Linear(hidden_dim, 1)

    def forward(self, mu: torch.Tensor, logvar: torch.Tensor):
        h = self.body(torch.cat((mu, logvar), dim=-1))
        return (
            self.type_head(h),
            torch.sigmoid(self.amplitude_head(h)).squeeze(-1),
            torch.sigmoid(self.speed_head(h)).squeeze(-1),
        )


@dataclass
class SelectedProbe:
    action: ProbeAction
    type_logits: np.ndarray
    amplitude: float
    speed: float


class PerceptionAgent:
    def __init__(self, context_model: EndpointContextModel, device: str = "cpu"):
        self.context_model = context_model.to(device)
        self.policy = ProbePolicy(context_model.encoder.latent_dim).to(device)
        self.device = torch.device(device)

    @torch.no_grad()
    def select(self, history: ProbeHistory, deterministic: bool = False) -> SelectedProbe:
        features = history.features()
        probes = torch.from_numpy(features).unsqueeze(0).to(self.device)
        mask = torch.ones((1, probes.shape[1]), dtype=torch.bool, device=self.device)
        mu, logvar = self.context_model.encoder(probes, mask)
        logits, amplitude, speed = self.policy(mu, logvar)
        if deterministic:
            action_type = int(logits.argmax(dim=-1).item())
        else:
            action_type = int(torch.distributions.Categorical(logits=logits).sample().item())
        amp = float(amplitude.item())
        # Incline has a fixed physical speed.  Only Shake explores the
        # normalized speed output of the policy.
        normalized_speed = (
            INCLINE_SPEED_NORMALIZED
            if ProbeType(action_type) == ProbeType.INCLINE
            else float(speed.item())
        )
        return SelectedProbe(ProbeAction(ProbeType(action_type), amp, normalized_speed),
                             logits.squeeze(0).cpu().numpy(), amp, normalized_speed)
