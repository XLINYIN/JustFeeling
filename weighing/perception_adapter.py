"""Load the frozen deterministic 16-D perception latent for weighing."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from perception.aor_latent import AoRLatentEncoder


AOR_MIN_DEG = 15.0
AOR_MAX_DEG = 50.0


@dataclass(frozen=True)
class LatentResult:
    """Episode-fixed deterministic perception latent."""

    z: np.ndarray
    aor_deg: float
    history_count: int
    checkpoint_sha256: str


class EpisodeLatentProvider:
    """Map powder ids to a frozen 16-D latent from endpoint histories."""

    latent_dim = 16
    # The deployed perception checkpoint was trained with uniformly sampled
    # contexts of 10--15 records.  Keep the weighing interface inside that
    # supported range and pad to the same 15-record context length.
    max_history = 15
    min_history = 10

    def __init__(
        self,
        records: str | Path,
        checkpoint: str | Path,
        history_count: int = 15,
        device: str = "cpu",
    ):
        self.records_path = Path(records)
        self.history_count = int(history_count)
        if not self.min_history <= self.history_count <= self.max_history:
            raise ValueError("history_count must be in [10, 15] for the deployed perception checkpoint")
        self.checkpoint = Path(checkpoint)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"perception checkpoint not found: {self.checkpoint}")
        self.device = torch.device(device)
        payload = torch.load(
            self.checkpoint, map_location=self.device, weights_only=False
        )
        feature_dim = int(payload.get("feature_dim", 5))
        latent_dim = int(payload.get("latent_dim", self.latent_dim))
        if feature_dim != 5 or latent_dim != self.latent_dim:
            raise ValueError(
                "the latent weighing interface requires feature_dim=5 and latent_dim=16, "
                f"got feature_dim={feature_dim}, latent_dim={latent_dim}"
            )
        payload_min = payload.get("aor_min_deg")
        payload_max = payload.get("aor_max_deg")
        if payload_min is not None and not np.isclose(float(payload_min), AOR_MIN_DEG):
            raise ValueError("perception checkpoint AoR minimum must be 15 degrees")
        if payload_max is not None and not np.isclose(float(payload_max), AOR_MAX_DEG):
            raise ValueError("perception checkpoint AoR maximum must be 50 degrees")
        hidden_dim = int(payload.get("hidden_dim", 128))
        architecture = str(payload.get("architecture", "baseline"))
        self.encoder = AoRLatentEncoder(
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            aor_min_deg=AOR_MIN_DEG,
            aor_max_deg=AOR_MAX_DEG,
            architecture=architecture,
        ).to(self.device)
        self.encoder.load_state_dict(payload["model"])
        self.encoder.eval()
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        self.checkpoint_sha256 = hashlib.sha256(
            self.checkpoint.read_bytes()
        ).hexdigest()
        self.records: dict[str, dict[str, Any]] = {}
        self._results: dict[str, LatentResult] = {}
        with self.records_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    key = str(record.get("powder_id", ""))
                    if key:
                        self.records[key] = record
        if not self.records:
            raise ValueError(f"no powder records found in {self.records_path}")

    @staticmethod
    def _kind_index(value: object) -> int:
        if isinstance(value, str):
            name = value.strip().lower()
            if name in {"incline", "tilt", "0"}:
                return 0
            if name in {"shake", "1"}:
                return 1
        index = int(value)
        if index not in (0, 1):
            raise ValueError(f"unsupported endpoint action kind: {value!r}")
        return index

    @staticmethod
    def _speed(item: dict[str, Any]) -> float:
        if "speed" in item:
            value = float(item["speed"])
        elif "speed_factor" in item:
            value = (float(item["speed_factor"]) - 0.10) / 0.15
        else:
            value = (0.15 - 0.10) / 0.15
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"endpoint speed is outside [0, 1]: {value}")
        return value

    @classmethod
    def _features(cls, probes: list[dict[str, Any]]) -> np.ndarray:
        rows: list[list[float]] = []
        for item in probes:
            if item.get("valid", True) is False:
                continue
            try:
                kind = cls._kind_index(item.get("kind", item.get("probe_type", 0)))
                amplitude = float(item["amplitude"])
                before = float(item["mass_before_kg"])
                after = float(item["mass_after_kg"])
                speed = cls._speed(item)
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                continue
            if not np.isfinite(amplitude) or not 0.0 <= amplitude <= 1.0:
                continue
            if not np.isfinite(before) or not np.isfinite(after):
                continue
            if before <= 0.0 or after < 0.0:
                continue
            retention = after / before
            if not np.isfinite(retention) or not 0.0 <= retention <= 1.001:
                continue
            rows.append([
                float(kind == 0),
                float(kind == 1),
                amplitude,
                speed,
                float(np.clip(retention, 0.0, 1.0)),
            ])
        if len(rows) < cls.min_history:
            raise ValueError(f"need at least {cls.min_history} valid endpoint probes")
        return np.asarray(rows, dtype=np.float32)

    def for_powder(self, powder_id: str) -> LatentResult:
        key = str(powder_id)
        cached = self._results.get(key)
        if cached is not None:
            return cached
        if key not in self.records:
            raise KeyError(f"powder_id {key!r} is missing from {self.records_path}")
        features = self._features(self.records[key].get("probes", []))
        features = features[: self.history_count]
        if len(features) != self.history_count:
            raise ValueError(
                f"powder_id {key!r} has only {len(features)} valid endpoint probes; "
                f"the deployed weighing interface requires {self.history_count}"
            )
        padded = np.zeros((1, self.max_history, 5), dtype=np.float32)
        mask = np.zeros((1, self.max_history), dtype=bool)
        padded[0, : len(features)] = features
        mask[0, : len(features)] = True
        context = torch.from_numpy(padded).to(self.device)
        valid = torch.from_numpy(mask).to(self.device)
        with torch.inference_mode():
            latent, predicted_aor = self.encoder(context, valid)
        result = LatentResult(
            z=latent[0].cpu().numpy().astype(np.float32),
            aor_deg=float(predicted_aor[0].cpu()),
            history_count=len(features),
            checkpoint_sha256=self.checkpoint_sha256,
        )
        self._results[key] = result
        return result

    def batch(self, powder_ids: list[str]):
        results = [self.for_powder(key) for key in powder_ids]
        return (
            np.stack([item.z for item in results]).astype(np.float32),
            np.asarray([item.history_count for item in results], dtype=np.int64),
        )


def zero_latents(count: int, latent_dim: int = 16):
    """Return an explicit zero latent for a no-perception ablation."""

    return (
        np.zeros((count, latent_dim), dtype=np.float32),
        np.zeros(count, dtype=np.int64),
    )
