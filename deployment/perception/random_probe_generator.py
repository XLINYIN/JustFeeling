"""Generate random physical endpoint actions for the real perception protocol.

The generator does not move hardware. It emits action specifications for a
controller that performs one independent refill, executes one action, and then
measures m_after before the next refill.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


INCLINE_MIN_DEG = 0.0
INCLINE_MAX_DEG = 30.0
INCLINE_SPEED_FACTOR = 0.15
SHAKE_MIN_MM = 2.0
SHAKE_MAX_MM = 15.0
SHAKE_SPEED_MIN_FACTOR = 0.10
SHAKE_SPEED_MAX_FACTOR = 0.25


def _normalized_incline(degrees: float) -> float:
    return degrees / INCLINE_MAX_DEG


def _normalized_shake(millimeters: float) -> float:
    return (millimeters - SHAKE_MIN_MM) / (SHAKE_MAX_MM - SHAKE_MIN_MM)


def _normalized_speed(speed_factor: float) -> float:
    return (speed_factor - SHAKE_SPEED_MIN_FACTOR) / (
        SHAKE_SPEED_MAX_FACTOR - SHAKE_SPEED_MIN_FACTOR
    )


def generate_probe(rng: random.Random, kind: str = "auto", probe_index: int = 0) -> dict:
    """Generate one executable action specification.

    ``kind`` may be ``auto``, ``incline`` or ``shake``. All physical values
    are sampled uniformly over the ranges used to train the perception model.
    """
    selected = kind if kind != "auto" else rng.choice(("incline", "shake"))
    if selected == "incline":
        amplitude_deg = rng.uniform(INCLINE_MIN_DEG, INCLINE_MAX_DEG)
        speed_factor = INCLINE_SPEED_FACTOR
        return {
            "probe_index": int(probe_index),
            "kind": "incline",
            "amplitude": _normalized_incline(amplitude_deg),
            "amplitude_deg": amplitude_deg,
            "amplitude_mm": None,
            "speed": _normalized_speed(speed_factor),
            "speed_factor": speed_factor,
            "requires_refill": True,
            "measure_mass_after_before_reset": True,
        }
    if selected == "shake":
        amplitude_mm = rng.uniform(SHAKE_MIN_MM, SHAKE_MAX_MM)
        speed_factor = rng.uniform(
            SHAKE_SPEED_MIN_FACTOR, SHAKE_SPEED_MAX_FACTOR
        )
        return {
            "probe_index": int(probe_index),
            "kind": "shake",
            "amplitude": _normalized_shake(amplitude_mm),
            "amplitude_deg": None,
            "amplitude_mm": amplitude_mm,
            "speed": _normalized_speed(speed_factor),
            "speed_factor": speed_factor,
            "requires_refill": True,
            "measure_mass_after_before_reset": True,
        }
    raise ValueError("kind must be auto, incline or shake")


def generate_probes(count: int, seed: int | None = None, kind: str = "auto") -> list[dict]:
    if count <= 0:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    return [generate_probe(rng, kind=kind, probe_index=index) for index in range(count)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--kind", choices=("auto", "incline", "shake"), default="auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    try:
        actions = generate_probes(args.count, seed=args.seed, kind=args.kind)
    except ValueError as exc:
        parser.error(str(exc))
    encoded = json.dumps(actions, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()
