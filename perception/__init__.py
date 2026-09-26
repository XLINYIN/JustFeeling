"""Perception model package: endpoint protocol, training and frozen inference."""

from .inference import FrozenPerceptionEncoder, LatentResult, load_frozen_encoder

__all__ = ["FrozenPerceptionEncoder", "LatentResult", "load_frozen_encoder"]
