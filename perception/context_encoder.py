"""Permutation-invariant DeepSets encoder for endpoint probe histories."""

from __future__ import annotations

import torch
from torch import nn


class ContextEncoder(nn.Module):
    """Permutation-invariant encoder for independently refilled probes."""

    def __init__(
        self,
        feature_dim: int = 7,
        hidden_dim: int = 128,
        latent_dim: int = 8,
        max_history: int = 10,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.max_history = max(1, int(max_history))
        self.probe_mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.mu = nn.Linear(hidden_dim + 1, latent_dim)
        self.logvar = nn.Linear(hidden_dim + 1, latent_dim)

    def forward(self, probes: torch.Tensor, mask: torch.Tensor | None = None):
        if probes.ndim != 3:
            raise ValueError("probes must have shape [batch, history, feature]")
        encoded = self.probe_mlp(probes)
        if mask is None:
            mask = torch.ones(
                probes.shape[:2], dtype=torch.bool, device=probes.device
            )
        mask_float = mask.to(dtype=encoded.dtype).unsqueeze(-1)
        count = mask_float.sum(dim=1)
        pooled = (encoded * mask_float).sum(dim=1) / count.clamp_min(1.0)
        count_feature = (count / float(self.max_history)).clamp(0.0, 1.0)
        state = torch.cat((pooled, count_feature), dim=-1)
        return self.mu(state), self.logvar(state).clamp(-12.0, 8.0)


class ResponseDecoder(nn.Module):
    """Predict the next retention ratio for a candidate probe."""

    def __init__(self, latent_dim: int = 8, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + 4, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1),
        )

    def forward(self, latent: torch.Tensor, action_features: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((latent, action_features), dim=-1)).squeeze(-1)


class EndpointContextModel(nn.Module):
    def __init__(self, feature_dim: int = 7, hidden_dim: int = 128, latent_dim: int = 8):
        super().__init__()
        self.encoder = ContextEncoder(feature_dim, hidden_dim, latent_dim)
        self.decoder = ResponseDecoder(latent_dim, hidden_dim)

    def sample_latent(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def forward(self, probes: torch.Tensor, mask: torch.Tensor | None = None,
                future_action: torch.Tensor | None = None):
        mu, logvar = self.encoder(probes, mask)
        if future_action is None:
            return mu, logvar
        return mu, logvar, self.decoder(self.sample_latent(mu, logvar), future_action)


def kl_standard_normal(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return 0.5 * (mu.square() + logvar.exp() - logvar - 1.0).mean()
