"""Frozen variable-length endpoint inference for Shake amplitudes normalized over 2--25 mm."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import torch

if __package__:
    from .aor_latent import AoRLatentEncoder
else:
    from aor_latent import AoRLatentEncoder


DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "aor_latent_2_25_current.pt"
SHAKE_MIN_MM = 2.0
SHAKE_MAX_MM = 25.0


def _number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _agree(values, name):
    if not values:
        raise ValueError(f"missing {name}")
    if any(not math.isclose(values[0], v, abs_tol=1e-6, rel_tol=1e-5) for v in values[1:]):
        raise ValueError(f"conflicting representations of {name}")
    return values[0]


def _unit(value, name):
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must normalize to [0, 1], got {value}")
    return value


def endpoint_features(item):
    """Return exactly the five features used in deterministic AoR training."""
    if not isinstance(item, dict):
        raise ValueError("each endpoint must be an object")
    if item.get("valid", True) is not True:
        raise ValueError("invalid endpoint; remove it or repeat the measurement")
    kind = item.get("kind")
    if isinstance(kind, bool) or kind not in ("incline", "shake", 0, 1):
        raise ValueError("kind must be incline/0 or shake/1")
    incline = kind in ("incline", 0)
    amplitude = []
    if "amplitude" in item:
        amplitude.append(_number(item["amplitude"], "amplitude"))
    if item.get("amplitude_deg") is not None:
        if not incline:
            raise ValueError("amplitude_deg is only for incline")
        amplitude.append(_number(item["amplitude_deg"], "amplitude_deg") / 30.0)
    if item.get("amplitude_mm") is not None:
        if incline:
            raise ValueError("amplitude_mm is only for shake")
        amplitude.append((_number(item["amplitude_mm"], "amplitude_mm") - SHAKE_MIN_MM) / (SHAKE_MAX_MM - SHAKE_MIN_MM))
    amp = _unit(_agree(amplitude, "amplitude"), "amplitude")
    speeds = []
    if "speed" in item:
        speeds.append(_number(item["speed"], "speed"))
    if "speed_factor" in item:
        speeds.append((_number(item["speed_factor"], "speed_factor") - 0.10) / 0.15)
    if not speeds and incline:
        speeds.append((0.15 - 0.10) / 0.15)
    speed = _unit(_agree(speeds, "speed (required for shake)"), "speed")
    if incline and not math.isclose(speed, (0.15 - 0.10) / 0.15, abs_tol=1e-6):
        raise ValueError("incline requires speed_factor=0.15 under the trained protocol")
    ratios = []
    if "retention_ratio" in item:
        ratios.append(_number(item["retention_ratio"], "retention_ratio"))
    for unit in ("kg", "mg"):
        before_key, after_key = f"mass_before_{unit}", f"mass_after_{unit}"
        if item.get(before_key) is not None or item.get(after_key) is not None:
            if before_key not in item or after_key not in item:
                raise ValueError(f"provide both {before_key} and {after_key}")
            before = _number(item[before_key], before_key)
            after = _number(item[after_key], after_key)
            if before <= 0 or after < 0:
                raise ValueError("mass_before must be positive and mass_after nonnegative")
            ratios.append(after / before)
    ratio = _agree(ratios, "retention_ratio or endpoint masses")
    if not 0 <= ratio <= 1.001:
        raise ValueError("retention_ratio must be in [0, 1.001], matching training filtering")
    return [float(incline), float(not incline), amp, speed, min(ratio, 1.0)]


class EndpointPerception:
    """Load once, then infer repeatedly on one powder's unordered history."""

    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, device="cpu"):
        self.device = torch.device(device)
        path = Path(checkpoint)
        # Load only a trusted checkpoint: legacy training files include optimizer state.
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("feature_dim") != 5 or payload.get("latent_dim") != 16:
            raise ValueError("requires a deterministic 5-input / 16-latent AoR checkpoint")
        self.model = AoRLatentEncoder(
            feature_dim=5, latent_dim=16,
            hidden_dim=int(payload.get("hidden_dim", 128)),
            architecture=payload.get("architecture", "baseline"),
            aor_min_deg=float(payload.get("aor_min_deg", 15)),
            aor_max_deg=float(payload.get("aor_max_deg", 35)),
        ).to(self.device)
        self.model.load_state_dict(payload["model"], strict=True)
        self.model.eval().requires_grad_(False)
        self.min_context = int(payload.get("min_context", 5))
        self.max_context = int(payload.get("max_context", 9))
        self.checkpoint_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    @torch.inference_mode()
    def predict(self, endpoints):
        """Accept a list or {probes: [...]}; use every record, without truncation."""
        if isinstance(endpoints, dict):
            endpoints = endpoints.get("probes")
        if not isinstance(endpoints, list) or not endpoints:
            raise ValueError("provide a nonempty endpoint list or an object with probes")
        rows = []
        for index, item in enumerate(endpoints):
            try:
                rows.append(endpoint_features(item))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"endpoint[{index}]: {exc}") from exc
        context = torch.tensor([rows], dtype=torch.float32, device=self.device)
        mask = torch.ones(context.shape[:2], dtype=torch.bool, device=self.device)
        latent, aor = self.model(context, mask)
        if not torch.isfinite(latent).all() or not torch.isfinite(aor).all():
            raise RuntimeError("model produced non-finite output")
        n = len(rows)
        return {
            "latent_z": latent[0].cpu().tolist(),
            "aor_deg": float(aor[0].cpu()),
            "history_count": n,
            "within_training_history_range": self.min_context <= n <= self.max_context,
            "training_history_range": [self.min_context, self.max_context],
            "aor_range_deg": [self.model.aor_min_deg, self.model.aor_max_deg],
            "checkpoint_sha256": self.checkpoint_sha256,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--input", required=True, help="JSON file, or - for stdin")
    parser.add_argument("--output", type=Path, help="optional output JSON file")
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    args = parser.parse_args()
    try:
        raw = sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8-sig")
        result = EndpointPerception(args.checkpoint, args.device).predict(json.loads(raw))
        encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
        if args.output:
            args.output.write_text(encoded + "\n", encoding="utf-8")
        print(encoded)
    except (ValueError, TypeError, OSError, RuntimeError, KeyError) as exc:
        parser.exit(2, f"inference failed: {exc}\n")


if __name__ == "__main__":
    main()
