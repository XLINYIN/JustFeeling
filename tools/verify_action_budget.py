"""Run ten complete low-release actions on a reference powder in Isaac."""
import argparse
import json
import math
from pathlib import Path
import sys

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def verify(device):
    import torch
    from powder_catalog import load_catalog
    from weighing.experiment_config import apply_task_config, load_experiment_config
    from weighing.task_environment import PowderWeighingTaskEnv, PowderWeighingTaskEnvCfg

    config = load_experiment_config(ROOT / 'configs/continuous_4x16.json')
    powders = load_catalog(config['catalog'], min_aor_deg=30, max_aor_deg=35)
    powder = next(p for p in powders if p.candidate_key == '32c36763cbb8e339_f0')
    cfg = PowderWeighingTaskEnvCfg()
    apply_task_config(cfg, config)
    cfg.scene.num_envs = 1
    cfg.sim.device = device
    cfg.seed = cfg.target_seed = config['seed']
    cfg.enable_ground_plane = cfg.auto_prepare_resets = False
    cfg.powder_parameter_overrides_by_env = (powder.to_env_overrides(),)
    cfg.episode_length_s = config['training']['episode_length_s']
    env = PowderWeighingTaskEnv(cfg)
    try:
        env.set_angle_of_repose_degrees([powder.angle_deg])
        env.reset()
        mass = env.get_powder_metrics(force_refresh=True).mass_on_spoon_kg.item()
        env.set_target_masses_kg(.20 * mass)
        observation = env.get_task_observation()
        action = torch.zeros((1, 2), device=device)
        for i in range(1, 11):
            index = observation[0, -1].item()
            assert math.isclose(index, i / 10, abs_tol=1e-6), (i, index)
            raw, _, terminated, truncated, extras = env.step(action)
            observation = raw['policy']
            outcome = extras['task_outcome']
            assert outcome['action_count'] == [i]
            assert bool(terminated.item()) == (i == 10) and not truncated.item()
            assert outcome['timeout'] == [i == 10]
            print(json.dumps(dict(step=i, observation_index=index, timeout=outcome['timeout'][0])), flush=True)
        print("TEN_STEP_BUDGET_OK", flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app
    try:
        verify(args.device)
    finally:
        app.close()
