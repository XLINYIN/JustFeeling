"""One input contract shared by training and inference for the 2--16 mm retrain."""
from __future__ import annotations

import math

MODEL_VERSION = "feeling_deepset_attention_v2_dual_aor_spoon_shake2_16_v2"
CHECKPOINT_FILENAME = "feeling_dual_shake2_16_incline0_30_retrained_20261101_best.pt"
FEATURE_NAMES = ("incline_deg/30", "(shake_mm-2)/14", "(speed_factor-0.10)/0.15", "retention_ratio")
INPUT_NORMALIZATION = {
    "incline_deg": {"min": 0.0, "max": 30.0},
    "shake_mm": {"min": 2.0, "max": 16.0},
    "speed_factor": {"min": 0.10, "max": 0.25},
    "retention_ratio": "mass_after / mass_before",
}


def normalize_endpoint(incline_deg, shake_mm, speed_factor, retention_ratio):
    """Convert physical values; range errors are never silently clipped."""
    result = []
    for key, value in (("incline_deg", incline_deg), ("shake_mm", shake_mm),
                       ("speed_factor", speed_factor)):
        value = float(value)
        bounds = INPUT_NORMALIZATION[key]
        if not math.isfinite(value) or not bounds["min"] <= value <= bounds["max"]:
            raise ValueError(f"{key} outside normalization range {bounds}")
        result.append((value - bounds["min"]) / (bounds["max"] - bounds["min"]))
    ratio = float(retention_ratio)
    if not math.isfinite(ratio) or not 0 <= ratio <= 1:
        raise ValueError("retention_ratio must be in [0, 1]")
    return result + [ratio]
