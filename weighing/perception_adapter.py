"""Load frozen perception latents for weighing episodes."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from perception.inference import FrozenPerceptionEncoder, LatentResult


class EpisodeLatentProvider:
    """Map catalog powder ids to fixed endpoint-history latents.

    Missing records are an explicit error.  A zero latent is only available
    when the caller deliberately selects the no-perception baseline.
    """

    def __init__(self, records: str | Path, checkpoint: str | Path | None = None,
                 history_count: int = 5, device: str = "cpu"):
        self.records_path = Path(records)
        self.history_count = int(history_count)
        if not 1 <= self.history_count <= 9:
            raise ValueError("history_count must be in [1, 9]")
        self.encoder = FrozenPerceptionEncoder(checkpoint, device=device)
        self.records: dict[str, dict[str, Any]] = {}
        with self.records_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    key = str(record.get("powder_id", ""))
                    if key:
                        self.records[key] = record
        if not self.records:
            raise ValueError(f"no powder records found in {self.records_path}")

    def for_powder(self, powder_id: str) -> LatentResult:
        key = str(powder_id)
        if key not in self.records:
            raise KeyError(f"powder_id {key!r} is missing from {self.records_path}")
        probes = self.records[key].get("probes", [])
        valid = [p for p in probes if bool(p.get("valid", True))]
        if len(valid) < self.history_count:
            raise ValueError(
                f"powder {key!r} has {len(valid)} valid probes, "
                f"need {self.history_count}"
            )
        return self.encoder.encode(valid[:self.history_count])

    def batch(self, powder_ids: list[str]):
        results = [self.for_powder(key) for key in powder_ids]
        return (
            np.stack([item.mu for item in results]).astype(np.float32),
            np.stack([item.logvar for item in results]).astype(np.float32),
            np.asarray([item.history_count for item in results], dtype=np.int64),
        )


def zero_latents(count: int, latent_dim: int = 8):
    return (
        np.zeros((count, latent_dim), dtype=np.float32),
        np.zeros((count, latent_dim), dtype=np.float32),
        np.zeros(count, dtype=np.int64),
    )
