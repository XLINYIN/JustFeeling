"""Deterministic DeepSets encoder supervised by continuous AoR."""

from __future__ import annotations

import torch
from torch import nn


class AoRLatentEncoder(nn.Module):
    """Encode an unordered endpoint set into a deterministic latent vector.

    The encoder has no execution-order input.  Padding is supplied through a
    boolean mask and mean pooling makes the representation insensitive to the
    number of padded rows.
    """

    def __init__(
        self,
        feature_dim: int = 5,
        hidden_dim: int = 128,
        latent_dim: int = 16,
        aor_min_deg: float = 15.0,
        aor_max_deg: float = 50.0,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.aor_min_deg = float(aor_min_deg)
        self.aor_max_deg = float(aor_max_deg)
        if not self.aor_max_deg > self.aor_min_deg:
            raise ValueError("aor_max_deg must be greater than aor_min_deg")
        self.item_encoder = nn.Sequential(
            nn.Linear(self.feature_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.set_encoder = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.latent_dim),
        )
        self.aor_head = nn.Sequential(
            nn.Linear(self.latent_dim, self.hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(self.hidden_dim // 2, 1),
        )

    def encode(self, context: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if context.ndim != 3 or context.shape[-1] != self.feature_dim:
            raise ValueError(
                f"context must have shape [batch, history, {self.feature_dim}]"
            )
        if mask.shape != context.shape[:2]:
            raise ValueError("mask must have shape [batch, history]")
        items = self.item_encoder(context)
        weights = mask.to(dtype=items.dtype).unsqueeze(-1)
        pooled = (items * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return self.set_encoder(pooled)

    def predict_aor(self, latent: torch.Tensor) -> torch.Tensor:
        span = self.aor_max_deg - self.aor_min_deg
        return self.aor_min_deg + span * torch.sigmoid(self.aor_head(latent)).squeeze(-1)

    def forward(
        self, context: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encode(context, mask)
        return latent, self.predict_aor(latent)
