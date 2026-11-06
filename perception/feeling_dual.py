"""Feeling-AoR DeepSet Attention V2 with AoR and spoon-friction heads.

Encoder layers and pooling are adapted from JustFeeling/perception/aor_latent.py,
SHA256 ce5c25e105928287a1304df327561b177c5f9e0b29416e4f49ffcf080e118933.
This preserves the 16-D latent interface, but uses composite four-feature inputs
and two separately supervised heads. Old single-target checkpoints are not
compatible. The six independent action results form an unordered set.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn
from .feature_normalization import MODEL_VERSION, FEATURE_NAMES, normalize_endpoint


SOURCE_ENCODER_SHA256 = "ce5c25e105928287a1304df327561b177c5f9e0b29416e4f49ffcf080e118933"
SELECTED_PAIRS = tuple((float(a), float(s)) for a in (10, 15, 20) for s in (8, 16))
TARGET_NAMES = ("aor_deg", "spoon_static_friction")


class _ResidualItemBlock(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.up = nn.Linear(hidden_dim, hidden_dim * 2)
        self.down = nn.Linear(hidden_dim * 2, hidden_dim)
        self.activation = nn.SiLU()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.down(self.activation(self.up(self.norm(value))))


def selected_features(observations: Sequence[Mapping[str, Any]]) -> list[list[float]]:
    """Encode exactly six already selected observations without sampling.

    Each action pair must occur once. Labels, IDs, masses, and source parameters
    are never model features. Optional masses are used for consistency checking.
    """
    if len(observations) != len(SELECTED_PAIRS):
        raise ValueError("inference requires exactly six observations, one per selected action")
    features, seen = [], set()
    for item in observations:
        if not isinstance(item, Mapping) or item.get("valid", True) is not True:
            raise ValueError("every observation must be a valid mapping")
        incline, shake = float(item["incline_deg"]), float(item["shake_mm"])
        pair = (incline, shake)
        if pair not in SELECTED_PAIRS or pair in seen:
            raise ValueError("inference observations contain an unknown or duplicate action")
        seen.add(pair)
        speed = float(item["shake_speed_factor"])
        incline_speed = float(item["incline_speed_factor"])
        ratio = float(item["retention_ratio"])
        if not all(math.isfinite(x) for x in (incline, shake, speed, incline_speed, ratio)):
            raise ValueError("nonfinite action/retention value")
        if not math.isclose(speed, .15, abs_tol=1e-9) or not math.isclose(incline_speed, .15, abs_tol=1e-9):
            raise ValueError("the six-action protocol requires both speeds to equal 0.15")
        if not 0 <= ratio <= 1:
            raise ValueError("retention_ratio must be in [0,1]")
        if "mass_before_kg" in item or "mass_after_kg" in item:
            before, after = float(item["mass_before_kg"]), float(item["mass_after_kg"])
            if not all(math.isfinite(x) for x in (before, after)) or before <= 0 or after < 0:
                raise ValueError("invalid before/after masses")
            if not math.isclose(ratio, after / before, rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError("retention ratio disagrees with before/after masses")
        if "physical_shake_amplitude" in item and not math.isclose(float(item["physical_shake_amplitude"]), -shake/1000, rel_tol=1e-8, abs_tol=1e-10):
            raise ValueError("this model expects negative-X Shake")
        features.append(normalize_endpoint(incline, shake, speed, ratio))
    return features


class FeelingDualEncoder(nn.Module):
    """Shared 16-D set encoding plus bounded, independently parameterized heads."""

    def __init__(self, feature_dim: int = 4, hidden_dim: int = 256, latent_dim: int = 16,
                 aor_min_deg: float = 25.0, aor_max_deg: float = 45.0,
                 friction_min: float = math.tan(math.radians(15)),
                 friction_max: float = math.tan(math.radians(40))) -> None:
        super().__init__()
        if feature_dim != 4 or latent_dim != 16:
            raise ValueError("this protocol requires feature_dim=4 and latent_dim=16")
        if not isinstance(hidden_dim, int) or hidden_dim < 4:
            raise ValueError("hidden_dim must be an integer >=4")
        bounds = (aor_min_deg, aor_max_deg, friction_min, friction_max)
        if not all(math.isfinite(float(x)) for x in bounds) or not aor_max_deg > aor_min_deg or not friction_max > friction_min >= 0:
            raise ValueError("invalid target normalization bounds")
        self.feature_dim, self.hidden_dim, self.latent_dim = feature_dim, hidden_dim, latent_dim
        self.aor_min_deg, self.aor_max_deg = float(aor_min_deg), float(aor_max_deg)
        self.friction_min, self.friction_max = float(friction_min), float(friction_max)
        self.architecture = "deep_set_attention_v2"
        self.item_encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            _ResidualItemBlock(hidden_dim), _ResidualItemBlock(hidden_dim))
        self.attention_score = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(), nn.Linear(hidden_dim // 2, 1))
        self.set_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2), nn.LayerNorm(hidden_dim * 2), nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim))
        self.aor_head = nn.Sequential(nn.Linear(latent_dim, hidden_dim // 2), nn.SiLU(), nn.Linear(hidden_dim // 2, 1))
        self.friction_head = nn.Sequential(nn.Linear(latent_dim, hidden_dim // 2), nn.SiLU(), nn.Linear(hidden_dim // 2, 1))
        self.register_buffer("target_min", torch.tensor([self.aor_min_deg, self.friction_min], dtype=torch.float32))
        self.register_buffer("target_span", torch.tensor([self.aor_max_deg-self.aor_min_deg, self.friction_max-self.friction_min], dtype=torch.float32))

    def get_config(self) -> dict[str, Any]:
        return dict(feature_dim=self.feature_dim, hidden_dim=self.hidden_dim, latent_dim=self.latent_dim,
                    aor_min_deg=self.aor_min_deg, aor_max_deg=self.aor_max_deg,
                    friction_min=self.friction_min, friction_max=self.friction_max)

    def normalize_targets(self, physical: torch.Tensor) -> torch.Tensor:
        if physical.shape[-1:] != (2,) or not torch.isfinite(physical).all():
            raise ValueError("physical targets must be finite with last dimension 2")
        return (physical - self.target_min) / self.target_span

    def denormalize_targets(self, normalized: torch.Tensor) -> torch.Tensor:
        if normalized.shape[-1:] != (2,) or not torch.isfinite(normalized).all():
            raise ValueError("normalized targets must be finite with last dimension 2")
        return self.target_min + normalized * self.target_span

    def encode(self, context: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if context.ndim != 3 or context.shape[-1] != self.feature_dim or not context.is_floating_point():
            raise ValueError("context must be a floating [batch,history,4] tensor")
        if mask.dtype != torch.bool or mask.shape != context.shape[:2] or mask.device != context.device:
            raise ValueError("mask must be bool [batch,history] on the context device")
        if context.shape[0] == 0 or context.shape[1] == 0 or not mask.any(dim=1).all():
            raise ValueError("each batch item must have at least one unmasked observation")
        if not torch.isfinite(context[mask]).all():
            raise ValueError("unmasked observations must be finite")
        # Clean before the MLP: multiplying by zero after encoding cannot remove
        # NaN padding and would corrupt the pooled value and parameter gradients.
        items = self.item_encoder(context.masked_fill(~mask.unsqueeze(-1), 0))
        weights = mask.to(items.dtype).unsqueeze(-1)
        mean_pool = (items * weights).sum(dim=1) / weights.sum(dim=1)
        max_pool = items.masked_fill(~mask.unsqueeze(-1), torch.finfo(items.dtype).min).max(dim=1).values
        logits = self.attention_score(items).squeeze(-1).masked_fill(~mask, torch.finfo(items.dtype).min)
        attention_pool = (items * torch.softmax(logits, dim=1).unsqueeze(-1)).sum(dim=1)
        return self.set_encoder(torch.cat((mean_pool, max_pool, attention_pool), dim=-1))

    def forward(self, context: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
        latent = self.encode(context, mask)
        normalized = torch.sigmoid(torch.cat((self.aor_head(latent), self.friction_head(latent)), dim=-1))
        physical = self.denormalize_targets(normalized)
        return dict(latent=latent, normalized=normalized, physical=physical,
                    aor_deg=physical[..., 0], spoon_static_friction=physical[..., 1])

    def predict_selected(self, observations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Predict from all six supplied results; never re-sample or discard rows."""
        features = selected_features(observations)
        param = next(self.parameters())
        context = torch.tensor(features, dtype=param.dtype, device=param.device).unsqueeze(0)
        mask = torch.ones(context.shape[:2], dtype=torch.bool, device=param.device)
        was_training = self.training
        try:
            self.eval()
            with torch.inference_mode():
                result = self(context, mask)
                return dict(aor_deg=float(result['aor_deg'][0].cpu()),
                            spoon_static_friction=float(result['spoon_static_friction'][0].cpu()),
                            latent=result['latent'][0].cpu().tolist(), observations_used=len(features))
        finally:
            self.train(was_training)
