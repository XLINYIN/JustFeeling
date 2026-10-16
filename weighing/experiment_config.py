"""Single-source configuration for the AoR-observation weighing experiment."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


CONFIG_VERSION = 1
OBSERVATION_DIM = 24
AOR_MIN_DEG = 15.0
AOR_MAX_DEG = 50.0
AOR_HISTORY_MIN = 10
AOR_HISTORY_MAX = 15
PARTICLE_COUNT = 1300


class ExperimentConfigError(ValueError):
    """Raised when the experiment JSON is incomplete or inconsistent."""


def _finite(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ExperimentConfigError(f"{name} must be finite")
    return result


def resolve_path(value: str | Path, data_root: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else data_root / path


def load_experiment_config(path: str | Path) -> dict[str, Any]:
    """Load and validate the only supported trial configuration source."""

    config_path = Path(path).expanduser().resolve()
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ExperimentConfigError("the experiment config must be a JSON object")
    if int(config.get("schema_version", -1)) != CONFIG_VERSION:
        raise ExperimentConfigError(
            f"unsupported schema_version={config.get('schema_version')!r}; "
            f"expected {CONFIG_VERSION}"
        )

    data_root = resolve_path(config.get("data_root", "."), config_path.parent)
    config["data_root"] = str(data_root)
    required_paths = ("catalog", "probe_records", "perception_checkpoint")
    for key in required_paths:
        if key not in config:
            raise ExperimentConfigError(f"missing required path: {key}")
        config[key] = str(resolve_path(config[key], data_root))

    powder = config.get("powder")
    if not isinstance(powder, dict):
        raise ExperimentConfigError("missing powder configuration")
    if int(powder.get("particle_count", -1)) != PARTICLE_COUNT:
        raise ExperimentConfigError(
            f"powder.particle_count must be exactly {PARTICLE_COUNT}"
        )

    aor = config.get("aor")
    if not isinstance(aor, dict):
        raise ExperimentConfigError("missing aor configuration")
    if not math.isclose(_finite(aor.get("min_deg"), "aor.min_deg"), AOR_MIN_DEG):
        raise ExperimentConfigError("aor.min_deg must be 15")
    if not math.isclose(_finite(aor.get("max_deg"), "aor.max_deg"), AOR_MAX_DEG):
        raise ExperimentConfigError("aor.max_deg must be 50")
    history_count = int(aor.get("history_count", -1))
    if not AOR_HISTORY_MIN <= history_count <= AOR_HISTORY_MAX:
        raise ExperimentConfigError(
            f"aor.history_count must be in [{AOR_HISTORY_MIN}, {AOR_HISTORY_MAX}]"
        )

    observation = config.get("observation")
    if not isinstance(observation, dict) or int(observation.get("dimension", -1)) != OBSERVATION_DIM:
        raise ExperimentConfigError(
            f"observation.dimension must be {OBSERVATION_DIM}"
        )

    target = config.get("target")
    if not isinstance(target, dict):
        raise ExperimentConfigError("missing target configuration")
    target_low = _finite(target.get("ratio_min"), "target.ratio_min")
    target_high = _finite(target.get("ratio_max"), "target.ratio_max")
    tolerance = _finite(target.get("success_tolerance"), "target.success_tolerance")
    if not 0.0 < target_low < target_high < 1.0:
        raise ExperimentConfigError("target ratio range must satisfy 0 < min < max < 1")
    if not math.isclose(target_low, 0.30) or not math.isclose(target_high, 0.70):
        raise ExperimentConfigError("target ratio range must be exactly [0.30, 0.70]")
    if not math.isclose(tolerance, 0.05):
        raise ExperimentConfigError("target.success_tolerance must be exactly 0.05")

    reward = config.get("reward")
    if not isinstance(reward, dict):
        raise ExperimentConfigError("missing reward configuration")
    for key, expected in (("error_scale", 1.0), ("success_bonus", 1.0), ("overshoot_penalty", 1.0)):
        if not math.isclose(_finite(reward.get(key), f"reward.{key}"), expected):
            raise ExperimentConfigError(f"reward.{key} must be exactly {expected}")

    training = config.get("training")
    if not isinstance(training, dict):
        raise ExperimentConfigError("missing training configuration")
    for key in ("checkpoint", "log_dir"):
        if key not in training:
            raise ExperimentConfigError(f"missing training.{key}")
        training[key] = str(resolve_path(training[key], data_root))

    curriculum = config.get("curriculum")
    if not isinstance(curriculum, dict):
        raise ExperimentConfigError("missing curriculum configuration")
    if not math.isclose(_finite(curriculum.get("bin_width_deg"), "curriculum.bin_width_deg"), 5.0):
        raise ExperimentConfigError("curriculum.bin_width_deg must be 5")
    config["config_path"] = str(config_path)
    return config


def observation_schema() -> tuple[str, ...]:
    return (
        "current_mass_ratio",
        "target_mass_ratio",
        "last_action_mass_change_ratio",
        "last_shake_amplitude",
        "last_shake_speed",
        "last_shake_incline",
        "last_roll_amplitude",
        "latent_z_16",
        "history_count_ratio_15",
    )
