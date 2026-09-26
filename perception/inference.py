"""Frozen inference interface for the trained powder behavioral latent."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import hashlib
import json

import numpy as np
import torch

try:  # package import
    from .behavioral_latent import BehavioralLatent
    from .endpoint_protocol import parse_probe
except ImportError:  # direct execution from the perception directory
    from behavioral_latent import BehavioralLatent
    from endpoint_protocol import parse_probe


@dataclass(frozen=True)
class LatentResult:
    """Episode-fixed latent returned to the weighing agent."""

    mu: np.ndarray
    logvar: np.ndarray
    history_count: int
    checkpoint_sha256: str

    @property
    def std(self) -> np.ndarray:
        return np.exp(0.5 * self.logvar).astype(np.float32)


class FrozenPerceptionEncoder:
    """Load the completed behavioral latent and encode endpoint histories.

    The encoder receives only unordered endpoint action/ratio records.  It does
    not receive powder ids, AoR, absolute mass, probe indices, poses, or
    simulator parameters.  The returned latent is intended to stay fixed for
    one weighing episode.
    """

    latent_dim = 8
    max_history = 9

    def __init__(self, checkpoint: str | Path | None = None,
                 device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        if checkpoint is None:
            checkpoint = Path(__file__).resolve().parent / "checkpoints" / "behavioral_latent_seed41_best.pt"
        self.checkpoint = Path(checkpoint)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(
                f"behavioral latent checkpoint not found: {self.checkpoint}. "
                "Provide --perception-checkpoint explicitly."
            )
        digest = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        payload = torch.load(self.checkpoint, map_location=self.device, weights_only=False)
        self.model = BehavioralLatent(latent_dim=self.latent_dim).to(self.device)
        self.model.load_state_dict(payload["model"])
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.checkpoint_sha256 = digest
        self.training_step = int(payload.get("step", -1))

    @staticmethod
    def _records(value: Any) -> list[dict[str, Any]]:
        if isinstance(value, dict):
            value = value.get("probes", value.get("history", value))
        if not isinstance(value, (list, tuple)):
            raise TypeError("history must be a list of probe dictionaries or a record with probes")
        return [dict(item) for item in value]

    def _features(self, history: Any) -> np.ndarray:
        records = self._records(history)
        if not 1 <= len(records) <= self.max_history:
            raise ValueError(
                f"behavioral latent expects 1..{self.max_history} valid endpoint probes; "
                f"received {len(records)}"
            )
        rows: list[list[float]] = []
        for index, item in enumerate(records):
            probe = parse_probe(item, index)
            if not probe.valid:
                raise ValueError("invalid endpoint probe cannot be used for latent inference")
            ratio = probe.retention_ratio
            if not np.isfinite(ratio) or not 0.0 <= ratio <= 1.001:
                raise ValueError(f"endpoint retention ratio is outside [0, 1]: {ratio}")
            rows.append([
                float(probe.kind == 0), float(probe.kind == 1),
                float(probe.amplitude), float(probe.speed),
                float(np.clip(ratio, 0.0, 1.0)),
            ])
        return np.asarray(rows, dtype=np.float32)

    @torch.inference_mode()
    def encode(self, history: Any) -> LatentResult:
        features = self._features(history)
        padded = np.zeros((1, self.max_history, 5), dtype=np.float32)
        mask = np.zeros((1, self.max_history), dtype=bool)
        padded[0, :len(features)] = features
        mask[0, :len(features)] = True
        context = torch.from_numpy(padded).to(self.device)
        valid = torch.from_numpy(mask).to(self.device)
        mu, logvar = self.model.encode(context, valid)
        return LatentResult(
            mu=mu[0].cpu().numpy().astype(np.float32),
            logvar=logvar[0].cpu().numpy().astype(np.float32),
            history_count=len(features),
            checkpoint_sha256=self.checkpoint_sha256,
        )

    def encode_jsonl(self, path: str | Path, powder_id: str,
                     history_count: int | None = None) -> LatentResult:
        """Find one powder record in endpoint JSONL and encode its history."""
        path = Path(path)
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                if str(record.get("powder_id")) != str(powder_id):
                    continue
                history = record.get("probes", [])
                if history_count is not None:
                    history = history[:history_count]
                return self.encode(history)
        raise KeyError(f"powder_id {powder_id!r} not found in {path}")


def load_frozen_encoder(checkpoint: str | Path | None = None,
                        device: str | torch.device = "cpu") -> FrozenPerceptionEncoder:
    return FrozenPerceptionEncoder(checkpoint=checkpoint, device=device)
