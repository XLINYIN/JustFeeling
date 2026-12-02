"""Single-source configuration for the AoR-observation weighing experiment."""

from __future__ import annotations

import json
import math
import hashlib
from pathlib import Path
from typing import Any


CONFIG_VERSION = 14
REWARD_SCHEMA = "precision_reset_initial_mass_drop40_v1"
ERROR_BASIS = "reset_initial_mass"
REWARD_KEYS = (
    "progress_weight", "step_cost", "success_bonus", "precision_bonus",
    "overshoot_penalty", "overshoot_error_weight", "timeout_penalty",
    "timeout_error_weight", "step_drop_limit", "step_drop_weight",
)
OBSERVATION_DIM = 23
AOR_MIN_DEG = 20.0
AOR_MAX_DEG = 45.0
AOR_HISTORY_MIN = 6
AOR_HISTORY_MAX = 6
PARTICLE_COUNT = 1300


class ExperimentConfigError(ValueError):
    """Raised when the experiment JSON is incomplete or inconsistent."""


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ExperimentConfigError(f"{name} must be a finite number") from error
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

    if config.get("physics") != {
        "action_timing": "per_env_contiguous_ruckig_v1",
        "contact_model": "independent-powder-spoon-friction-v1",
        "reset_restore_settle_s": 0.0,
        "stage_settle_s": 0.5,
        "incline_settle_s": 0.0,
        "shake_settle_s": 0.0,
    }:
        raise ExperimentConfigError("unsupported contact/timing protocol")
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
        raise ExperimentConfigError("aor.min_deg must be 20")
    if not math.isclose(_finite(aor.get("max_deg"), "aor.max_deg"), AOR_MAX_DEG):
        raise ExperimentConfigError("aor.max_deg must be 45")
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

    if observation.get('history_encoding') != ['(shake_mm-2)/14','speed_fraction','incline_deg/15']:
        raise ExperimentConfigError('continuous history encoding mismatch')

    target = config.get("target")
    if not isinstance(target, dict):
        raise ExperimentConfigError("missing target configuration")
    target_low = _finite(target.get("ratio_min"), "target.ratio_min")
    target_high = _finite(target.get("ratio_max"), "target.ratio_max")
    tolerance = _finite(target.get("success_tolerance"), "target.success_tolerance")
    if not 0.0 < target_low < target_high < 1.0:
        raise ExperimentConfigError("target ratio range must satisfy 0 < min < max < 1")
    if not math.isclose(target_low, 0.20) or not math.isclose(target_high, 0.70):
        raise ExperimentConfigError("target ratio range must be exactly [0.20, 0.70]")
    if not math.isclose(tolerance, 0.03):
        raise ExperimentConfigError("target.success_tolerance must equal 0.03")
    for section in ("observation", "target", "reward", "curriculum"):
        if config.get(section, {}).get("error_basis") != ERROR_BASIS:
            raise ExperimentConfigError(f"{section}.error_basis must be {ERROR_BASIS}")
    if target.get("quantity") != "mass_remaining_on_spoon":
        raise ExperimentConfigError("target.quantity must be mass_remaining_on_spoon")
    action = config.get("action", {})
    expected_action = {'dimension': 2, 'shake_distance_mm': 8.0, 'speed_factor': [0.1, 0.2], 'roll_executed': True, 'gating': 'none', 'fixed_end_roll_degrees': 5.0, 'fixed_end_roll_speed_factor': 0.15, 'fixed_incline_speed_factor': 0.15, 'fixed_restore_speed_factor': 0.15, 'type': 'continuous_speed_incline_v1', 'encoding': ['speed_fraction', 'angle_fraction'], 'incline_degrees': [0.0, 15.0]}
    if action != expected_action:
        raise ExperimentConfigError("continuous action contract mismatch")

    reward = config.get("reward")
    if not isinstance(reward, dict):
        raise ExperimentConfigError("missing reward configuration")
    if reward.get("schema") != REWARD_SCHEMA:
        raise ExperimentConfigError(f"reward.schema must be {REWARD_SCHEMA}")
    for key in REWARD_KEYS:
        if _finite(reward.get(key), f"reward.{key}") < 0:
            raise ExperimentConfigError(f"reward.{key} must be nonnegative")
    if not math.isclose(_finite(reward["step_drop_limit"], "reward.step_drop_limit"), 0.4):
        raise ExperimentConfigError("reward.step_drop_limit must equal 0.4")

    if config.get("termination") != {"type": "action_budget", "max_actions": 10}:
        raise ExperimentConfigError("task must use a ten-action budget")
    if observation.get("fields") != list(observation_schema()):
        raise ExperimentConfigError("observation fields do not match the 23-D protocol")

    training = config.get("training")
    if not isinstance(training, dict):
        raise ExperimentConfigError("missing training configuration")
    if _finite(training.get("alpha_continuous"), "alpha_continuous") <= 0:
        raise ExperimentConfigError("Continuous SAC temperature must be positive")
    for key in ("checkpoint", "log_dir"):
        if key not in training:
            raise ExperimentConfigError(f"missing training.{key}")
        training[key] = str(resolve_path(training[key], data_root))
    if "best_checkpoint" in training:
        training["best_checkpoint"] = str(resolve_path(training["best_checkpoint"], data_root))

    curriculum = config.get("curriculum")
    if not isinstance(curriculum, dict):
        raise ExperimentConfigError("missing curriculum configuration")
    if not math.isclose(_finite(curriculum.get("bin_width_deg"), "curriculum.bin_width_deg"), 5.0):
        raise ExperimentConfigError("curriculum.bin_width_deg must be 5")
    if _finite(curriculum.get("threshold"), "curriculum.threshold") not in (0.03, 0.04):
        raise ExperimentConfigError("curriculum.threshold must equal 0.03 or 0.04")
    if curriculum.get("advancement_basis") != "complete_batch_mean":
        raise ExperimentConfigError("curriculum advancement requires complete_batch_mean")
    if int(curriculum.get("window", -1)) != 200:
        raise ExperimentConfigError("checkpoint selection uses exactly 200 completed tasks")
    config["config_path"] = str(config_path)
    return config


def training_protocol(config: dict[str, Any]) -> dict[str, Any]:
    """Path-independent contract: moved copies can resume, changed tasks cannot."""
    protocol = {key: config[key] for key in (
        "observation", "action", "target", "reward", "curriculum", "powder", "aor", "seed", "physics", "termination",
    )}
    protocol["schema_version"] = CONFIG_VERSION
    protocol["episode_length_s"] = float(config["training"]["episode_length_s"])
    protocol["updates_per_transition"] = int(config["training"]["updates_per_transition"])
    protocol["source_sha256"] = {
        key: hashlib.sha256(Path(config[key]).read_bytes()).hexdigest()
        for key in ("catalog", "probe_records", "perception_checkpoint")
    }
    return json.loads(json.dumps(protocol, sort_keys=True))


def make_sac_config(config: dict[str, Any]):
    """Share the same checkpoint contract between training and visualization."""
    from sac_agent import SACConfig
    return SACConfig(
        observation_dim=int(config["observation"]["dimension"]), action_dim=2,
        alpha_continuous=config["training"]["alpha_continuous"],
        mass_reference_kg=1.0, reward_schema=REWARD_SCHEMA,
        training_protocol=training_protocol(config),
        learning_starts=int(config["training"]["learning_starts"]),
        batch_size=int(config["training"]["batch_size"]),
        updates_per_step=int(config["training"]["updates_per_transition"]),
    )


def apply_task_config(env_config, config: dict[str, Any]) -> None:
    """Apply the agreed task objective to either runtime entry point."""
    target, reward = config["target"], config["reward"]
    env_config.macro_settle_time_s = float(config["physics"]["stage_settle_s"])
    env_config.policy_end_roll_degrees = float(config["action"]["fixed_end_roll_degrees"])
    env_config.roll_speed_factor = float(config["action"]["fixed_end_roll_speed_factor"])
    env_config.policy_incline_speed_factor = float(config["action"]["fixed_incline_speed_factor"])
    env_config.restore_speed_factor = float(config["action"]["fixed_restore_speed_factor"])
    env_config.max_policy_actions = int(config["termination"]["max_actions"])
    env_config.use_target_ratio = True
    env_config.target_ratio_range = (float(target["ratio_min"]), float(target["ratio_max"]))
    env_config.success_tolerance_ratio = float(target["success_tolerance"])
    env_config.reward_flatness_weight = 0.0
    for key in REWARD_KEYS:
        setattr(env_config, f"reward_{key}", float(reward[key]))


def observation_schema() -> tuple[str, ...]:
    return (
        "current_mass_ratio",
        "target_mass_ratio",
        "last_action_mass_drop_ratio",
        "last_shake_amplitude",
        "last_shake_speed",
        "last_shake_incline",
        "latent_z_16",
        "requested_action_index_ratio_10",
    )
