"""Run --case single first, then mixed or mixed12 using the same --output-dir."""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from isaaclab.app import AppLauncher


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def check_step(env, actions):
    """Observe commanded targets at the physics boundary, and the final grain state."""
    import torch

    poses = [[] for _ in actions]
    end_states = {}
    end_masses = {}
    state_errors = {}
    active = ~np.asarray(env._pending_initial_preparation, dtype=bool).copy()
    original_write = env._write_spoon_pose
    original_restore = env._restore_policy_end_states

    def capture_end(row):
        cloud = env._rigid_powder_clouds[row]
        end_states[row] = (cloud.poses(), cloud.velocities())
        end_masses[row] = float(env.get_powder_metrics(force_refresh=True).mass_on_spoon_kg[row])

    def record_target(row, **kwargs):
        if env._policy_plans is not None and not kwargs.get("teleport", False):
            tick = env._policy_tick
            length = len(env._policy_plans[row].poses)
            if tick < length:
                poses[row].append(np.r_[env._spoon_positions[row] - env._env_origins[row],
                                        env._spoon_rpys[row]])
            elif tick == length:
                capture_end(row)
        return original_write(row, **kwargs)

    def check_restoration():
        for row in range(env.num_envs):
            if row not in end_states:
                capture_end(row)
        original_restore()
        for row, (p, v) in end_states.items():
            cloud = env._rigid_powder_clouds[row]
            p_after, v_after = cloud.poses(), cloud.velocities()
            qdot = np.einsum("ij,ij->i", p[:, 3:], p_after[:, 3:])
            p_after[:, 3:] *= np.where(qdot >= 0, 1., -1.)[:, None]
            dp, dv = float(np.max(abs(p_after - p))), float(np.max(abs(v_after - v)))
            assert dp < 2e-6 and dv < 2e-5, (row, dp, dv)
            state_errors[row] = [dp, dv]

    env._write_spoon_pose = record_target
    env._restore_policy_end_states = check_restoration
    try:
        _, _, terminated, truncated, extras = env.step(torch.tensor(
            actions, dtype=torch.float32, device=env.device))
    finally:
        env._write_spoon_pose = original_write
        env._restore_policy_end_states = original_restore
    composite = extras["composite_action"]
    outcome = extras["task_outcome"]
    summaries = []
    settle = math.ceil(env.cfg.macro_settle_time_s / env.cfg.sim.dt)
    for row, target in enumerate(composite["per_env"]):
        trajectory = np.asarray(poses[row])
        stages = target["stages"]
        incline, shake, restore, roll = stages
        assert [item["name"] for item in stages] == ["incline", "shake", "restore", "roll"]
        assert incline["motion_end_tick"] == shake["start_tick"]
        assert shake["motion_end_tick"] == restore["start_tick"]
        assert restore["end_tick"] == roll["start_tick"]
        assert roll["end_tick"] == len(trajectory)
        for stage in (restore, roll):
            assert stage["end_tick"] - stage["motion_end_tick"] == settle
        shake_tick, restore_tick = shake["start_tick"], restore["start_tick"]
        assert trajectory[shake_tick, 0] < trajectory[shake_tick-1, 0] - 1e-12
        assert trajectory[restore_tick, 4] < trajectory[restore_tick-1, 4] - 1e-12
        excursion = trajectory[shake_tick:restore_tick, 0] - trajectory[shake_tick-1, 0]
        np.testing.assert_allclose([excursion.min(), excursion[-1]], [-.008, 0], atol=1e-9)
        if not active[row]:
            # A worker still submits a complete action tensor while a row is
            # awaiting a new powder. Its physical timing can still be checked.
            summaries.append(dict(stages=stages, pending=True))
            continue
        m = outcome["mass_on_spoon_kg"][row]
        m0 = outcome["initial_mass_kg"][row]
        assert m == end_masses[row] and m0 > 0 and math.isfinite(m), (m, end_masses[row], m0)
        done = bool(terminated[row] or truncated[row])
        if not done:
            assert m == float(env.get_powder_metrics(force_refresh=True).mass_on_spoon_kg[row])
        summaries.append(dict(stages=stages, mass_mg=m*1e6, m0_mg=m0*1e6, retention=m/m0,
                              mass_before_mg=outcome["mass_before_kg"][row]*1e6,
                              done=done, max_pose_velocity_delta=state_errors[row]))
    return summaries, np.asarray(poses[0])


def run(args):
    from powder_catalog import load_catalog
    from weighing.experiment_config import apply_task_config, load_experiment_config
    from weighing.task_environment import PowderWeighingTaskEnv, PowderWeighingTaskEnvCfg

    base = args.output_dir
    base.mkdir(parents=True, exist_ok=True)
    config = load_experiment_config(ROOT / "configs/continuous_4x16.json")
    powder = load_catalog(config["catalog"], min_aor_deg=30, max_aor_deg=35)[0]
    actions = [[1., 0.]]
    if args.case != "single":
        actions.extend([[0., 1.], [.5, .5]])
    if args.case == "mixed12":
        actions.extend([[0., 0.], [1., 1.], [.2, .85], [.85, .2], [.25, .25],
                        [.75, .75], [.5, 0.], [.5, 1.], [1., .5]])
    cfg = PowderWeighingTaskEnvCfg()
    cfg.scene.num_envs = len(actions)
    cfg.sim.device = args.device
    cfg.seed = int(config["seed"])
    cfg.target_seed = cfg.seed
    cfg.auto_prepare_resets = False
    cfg.enable_ground_plane = False
    cfg.episode_length_s = float(config["training"]["episode_length_s"])
    apply_task_config(cfg, config)
    overrides = powder.to_env_overrides()
    overrides["particle_count"] = int(config["powder"]["particle_count"])
    cfg.powder_parameter_overrides_by_env = tuple(overrides.copy() for _ in actions)
    env = PowderWeighingTaskEnv(cfg)
    try:
        env.set_angle_of_repose_degrees([powder.angle_deg] * len(actions))
        env.reset()
        template = base / "initial_grains.npz"
        if args.case == "single":
            np.savez(template, **env.capture_post_probe_state_template(0))
        with np.load(template, allow_pickle=False) as saved:
            env.restore_post_probe_state_template(0, dict(saved))
        initial = env.get_powder_metrics(force_refresh=True).mass_on_spoon_kg.cpu().numpy()
        assert not np.any(env._pending_initial_preparation) and np.all(initial > 0)
        env.set_target_masses_kg(.20 * initial)
        rows, trajectory = check_step(env, actions)
        np.save(base / f"{args.case}_spoon_targets.npy", trajectory)
        result = dict(powder_key=powder.candidate_key, dt_s=cfg.sim.dt, rows=rows)
        if not rows[0]["done"]:
            following, _ = check_step(env, actions)
            assert following[0]["mass_before_mg"] == rows[0]["mass_mg"]
            result["next_action_mass_before_mg"] = following[0]["mass_before_mg"]
        if args.case != "single":
            assert rows[0]["stages"][0]["end_tick"] < rows[1]["stages"][0]["end_tick"]
            assert rows[0]["stages"][1]["end_tick"] < rows[1]["stages"][1]["end_tick"]
            single = json.loads((base / "single.json").read_text())["rows"][0]
            assert rows[0]["stages"] == single["stages"]
            assert rows[0]["m0_mg"] == single["m0_mg"]
            np.testing.assert_allclose(trajectory, np.load(base / "single_spoon_targets.npy"),
                                       rtol=0, atol=2e-12)
            result["retention_difference_percentage_points"] = (
                100 * (rows[0]["retention"] - single["retention"]))
        (base / f"{args.case}.json").write_text(json.dumps(result, indent=2))
        print("POLICY_TIMING_OK", args.case, json.dumps(result), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("single", "mixed", "mixed12"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    AppLauncher.add_app_launcher_args(parser)
    options = parser.parse_args()
    app = AppLauncher(options).app
    try:
        run(options)
    finally:
        app.close()
