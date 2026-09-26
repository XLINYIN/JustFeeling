"""Endpoint-only probe records shared by perception and weighing training."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum
from typing import Any

import numpy as np


PROTOCOL_VERSION = 2


class ProbeType(IntEnum):
    # The active perception protocol deliberately keeps only the two probe
    # primitives that change the powder state in complementary ways.  TILT is
    # retained as an enum alias so older callers using that name still map to
    # the fixed-speed Incline primitive.
    INCLINE = 0
    TILT = 0
    SHAKE = 1


PROBE_SPEED_MIN_FACTOR = 0.10
PROBE_SPEED_MAX_FACTOR = 0.25
INCLINE_SPEED_FACTOR = 0.15
INCLINE_SPEED_NORMALIZED = (
    (INCLINE_SPEED_FACTOR - PROBE_SPEED_MIN_FACTOR)
    / (PROBE_SPEED_MAX_FACTOR - PROBE_SPEED_MIN_FACTOR)
)


@dataclass(frozen=True)
class ProbeAction:
    kind: ProbeType
    amplitude: float
    speed: float = 1.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.name.lower(),
            "amplitude": float(self.amplitude),
            "speed": float(self.speed),
        }


@dataclass(frozen=True)
class EndpointProbe:
    """One independent refill, one action, and two endpoint masses."""

    kind: ProbeType
    amplitude: float
    mass_before_kg: float
    mass_after_kg: float
    speed: float = 1.0
    probe_index: int = 0
    valid: bool = True

    @property
    def retention_ratio(self) -> float:
        if self.mass_before_kg <= 0.0:
            return float("nan")
        return self.mass_after_kg / self.mass_before_kg

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["kind"] = self.kind.name.lower()
        result["retention_ratio"] = self.retention_ratio
        return result


class ProbeHistory:
    """Validated history with ratio features and no trajectory channels."""

    # JSON still stores probe_index for traceability, but the model receives
    # no execution-order feature.  The encoder gets the history count through
    # its mask when it pools this unordered set.
    FEATURE_DIM = 7  # one-hot (2), amplitude, speed, ratio, log mass, valid

    def __init__(self, probes: list[EndpointProbe] | None = None):
        self.probes = list(probes or [])

    def append(self, probe: EndpointProbe) -> None:
        if probe.mass_before_kg <= 0.0 or probe.mass_after_kg < 0.0:
            raise ValueError("endpoint masses must be non-negative and mass_before_kg > 0")
        if not np.isfinite(probe.amplitude) or not 0.0 <= probe.amplitude <= 1.0:
            raise ValueError("amplitude must be normalized to [0, 1]")
        if not np.isfinite(probe.speed) or not 0.0 <= probe.speed <= 1.0:
            raise ValueError("speed must be normalized to [0, 1]")
        ratio = probe.retention_ratio
        if not np.isfinite(ratio) or ratio < 0.0:
            raise ValueError("endpoint ratio must be finite and non-negative")
        self.probes.append(probe)

    def features(self, max_probes: int | None = None) -> np.ndarray:
        rows: list[np.ndarray] = []
        for probe in self.probes[:max_probes]:
            one_hot = np.zeros(2, dtype=np.float32)
            one_hot[int(probe.kind)] = 1.0
            ratio = float(np.clip(probe.retention_ratio, 0.0, 1.5))
            rows.append(np.concatenate((
                one_hot,
                np.asarray((probe.amplitude, probe.speed, ratio,
                            np.log1p(probe.mass_before_kg * 1e6),
                            float(probe.valid)), dtype=np.float32),
            )))
        if not rows:
            return np.zeros((0, self.FEATURE_DIM), dtype=np.float32)
        return np.stack(rows).astype(np.float32)

    def as_dict(self) -> dict[str, Any]:
        return {"probes": [probe.as_dict() for probe in self.probes]}


def parse_probe(item: dict[str, Any], index: int | None = None) -> EndpointProbe:
    kind = item.get("kind", item.get("action_type"))
    if isinstance(kind, str):
        try:
            kind_value = ProbeType[kind.upper()]
        except KeyError as exc:
            raise ValueError(
                f"unsupported perception probe kind {kind!r}; "
                "the current protocol accepts incline and shake"
            ) from exc
    else:
        try:
            kind_value = ProbeType(int(kind))
        except ValueError as exc:
            raise ValueError(
                f"unsupported perception probe kind value {kind!r}; "
                "the current protocol accepts 0 (incline) and 1 (shake)"
            ) from exc
    if "speed" in item:
        speed = float(item["speed"])
    elif "speed_factor" in item:
        # Backward-compatible parsing for records that store physical speed.
        speed = (float(item["speed_factor"]) - 0.1) / 0.15
    else:
        # Old fixed-speed records used the maximum speed factor 0.25.
        speed = 1.0
    return EndpointProbe(
        kind=kind_value,
        amplitude=float(item["amplitude"]),
        mass_before_kg=float(item["mass_before_kg"]),
        mass_after_kg=float(item["mass_after_kg"]),
        speed=speed,
        probe_index=int(item.get("probe_index", index or 0)),
        valid=bool(item.get("valid", True)),
    )
