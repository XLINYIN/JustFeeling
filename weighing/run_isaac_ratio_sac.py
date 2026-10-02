"""Run one or more latent-observation weighing episodes from one JSON config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "weighing"))
from experiment_config import load_experiment_config
from perception_adapter import EpisodeLatentProvider
from powder_catalog import load_catalog
from ratio_observation import (
    RatioObservationBuilder,
    ratio_observation_dim,
    validate_observation,
)
from sac_agent import PowderSACAgent, SACConfig


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


def _selected_rows(catalog, selection: dict) -> list:
    mode = str(selection.get("mode", "index")).lower()
    if mode == "all":
        return list(catalog)
    if mode == "index":
        index = int(selection.get("index", 0))
        if index < 0 or index >= len(catalog):
            raise IndexError(f"powder selection index {index} is outside catalog")
        return [catalog[index]]
    if mode == "indices":
        indices = [int(value) for value in selection.get("indices", [])]
        if not indices or any(index < 0 or index >= len(catalog) for index in indices):
            raise ValueError("powder selection indices must refer to catalog rows")
        return [catalog[index] for index in indices]
    raise ValueError(f"unsupported powder selection mode: {mode!r}")


def main() -> None:
    import numpy as np
    import torch
    from weighing.task_environment import PowderWeighingTaskEnv as Env
    from weighing.task_environment import PowderWeighingTaskEnvCfg as EnvCfg

    config = load_experiment_config(args.config)
    aor_cfg = config["aor"]
    target_cfg = config["target"]
    reward_cfg = config["reward"]
    training_cfg = config["training"]
    run_cfg = config.get("run", {})
    observation_dim = ratio_observation_dim(
        latent_dim=16, include_logvar=False, include_history_count=True
    )
    configured_observation_dim = int(config["observation"]["dimension"])
    if configured_observation_dim != observation_dim:
        raise ValueError(
            f"latent observation dimension mismatch: config={configured_observation_dim}, "
            f"implementation={observation_dim}"
        )
    data_root = Path(config["data_root"])
    catalog = load_catalog(
        Path(config["catalog"]),
        min_aor_deg=float(aor_cfg["min_deg"]),
        max_aor_deg=float(aor_cfg["max_deg"]),
    )
    rows = _selected_rows(catalog, run_cfg.get("powder_selection", {"mode": "index", "index": 0}))
    provider = EpisodeLatentProvider(
        config["probe_records"],
        config["perception_checkpoint"],
        history_count=int(aor_cfg["history_count"]),
        device="cpu",
    )
    episodes_per_powder = int(run_cfg.get("episodes_per_powder", 1))
    if episodes_per_powder <= 0:
        raise ValueError("run.episodes_per_powder must be positive")
    checkpoint = Path(training_cfg["checkpoint"])
    agent = PowderSACAgent(
        SACConfig(
            observation_dim=observation_dim,
            action_dim=4,
            mass_reference_kg=1.0,
            learning_starts=int(training_cfg["learning_starts"]),
            batch_size=int(training_cfg["batch_size"]),
        ),
        device=args.device,
        seed=int(config["seed"]),
    )
    if checkpoint.is_file():
        agent.load(checkpoint, load_replay=not bool(run_cfg.get("eval_only", True)))
    print(json.dumps({
        "event": "eval_start",
        "config": config["config_path"],
        "selected_powders": len(rows),
        "episodes_per_powder": episodes_per_powder,
        "observation_dim": observation_dim,
        "aor_normalization": "(AoR-15)/35",
        "particle_count": int(config["powder"]["particle_count"]),
    }), flush=True)
    records = []
    for row in rows:
        latent_result = provider.for_powder(row.candidate_key)
        cfg = EnvCfg()
        cfg.scene.num_envs = 1
        cfg.enable_ground_plane = False
        cfg.seed = int(config["seed"])
        cfg.episode_length_s = float(training_cfg["episode_length_s"])
        cfg.target_ratio_range = (
            float(target_cfg["ratio_min"]), float(target_cfg["ratio_max"])
        )
        cfg.success_tolerance_ratio = float(target_cfg["success_tolerance"])
        cfg.reward_mass_error_weight = float(reward_cfg["error_scale"])
        cfg.reward_flatness_weight = 0.0
        cfg.reward_success_bonus = float(reward_cfg["success_bonus"])
        cfg.reward_overshoot_penalty = float(reward_cfg["overshoot_penalty"])
        overrides = row.to_env_overrides()
        overrides["particle_count"] = int(config["powder"]["particle_count"])
        cfg.powder_parameter_overrides_by_env = (overrides,)
        env = Env(cfg)
        env.set_angle_of_repose_degrees(latent_result.aor_deg)
        builder = RatioObservationBuilder(
            history_count=latent_result.history_count,
            latent_dim=16,
            include_logvar=False,
            include_history_count=True,
        )
        try:
            for episode in range(episodes_per_powder):
                raw, _ = env.reset()
                observation = validate_observation(
                    builder(
                        raw["policy"][0].detach().cpu().numpy(),
                        latent_result.z,
                        history_count=latent_result.history_count,
                    )
                )
                done = False
                last_outcome = None
                while not done:
                    action = agent.act(
                        observation,
                        deterministic=bool(run_cfg.get("eval_only", True)),
                    )
                    action_tensor = torch.as_tensor(
                        action, dtype=torch.float32, device=env.device
                    ).reshape(1, 4)
                    next_raw, rewards, terminated, truncated, extras = env.step(action_tensor)
                    next_observation = validate_observation(
                        builder(
                            next_raw["policy"][0].detach().cpu().numpy(),
                            latent_result.z,
                            history_count=latent_result.history_count,
                        )
                    )
                    done = bool(terminated[0].item() or truncated[0].item())
                    last_outcome = extras.get("task_outcome")
                    if not bool(run_cfg.get("eval_only", True)):
                        agent.replay.add(
                            observation, action, float(rewards[0].item()),
                            next_observation, done
                        )
                        agent.environment_steps += 1
                        if agent.ready_to_update():
                            agent.update()
                    observation = next_observation
                outcome = None if last_outcome is None else {
                    key: value[0] for key, value in last_outcome.items()
                }
                record = {
                    "powder_id": row.candidate_key,
                    "aor_deg": latent_result.aor_deg,
                    "latent_history_count": latent_result.history_count,
                    "episode": episode + 1,
                    "outcome": outcome,
                    "environment_steps": agent.environment_steps,
                }
                records.append(record)
                print(json.dumps(record), flush=True)
        finally:
            env.close()
    if not bool(run_cfg.get("eval_only", True)):
        agent.save(checkpoint, include_replay=True)
    print(json.dumps({"event": "eval_complete", "records": records}), flush=True)


try:
    main()
finally:
    simulation_app.close()
