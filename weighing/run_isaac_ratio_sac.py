"""Run ratio-observation SAC against the clean Isaac powder environment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from powder_catalog import load_catalog
from perception_adapter import EpisodeLatentProvider
from ratio_observation import RatioObservationBuilder, ratio_observation_dim
from sac_agent import PowderSACAgent, SACConfig


parser = argparse.ArgumentParser(description=__doc__)
DEFAULT_DATA_ROOT = Path("/data/260010243")
DEFAULT_CATALOG = DEFAULT_DATA_ROOT / "endpoint_probes_15_50_500x7_30_deduplicated" / "endpoint_powder_manifest_15_50_500_each.jsonl"
DEFAULT_PROBE_RECORDS = DEFAULT_DATA_ROOT / "endpoint_probes_15_50_500x7_30_deduplicated" / "endpoint_probes_15_50_500x7_30_deduplicated.jsonl"
parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
parser.add_argument("--powder-index", type=int, default=0)
parser.add_argument("--min-aor", type=float, default=None)
parser.add_argument("--max-aor", type=float, default=None)
parser.add_argument("--powder-count", type=int, default=1)
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--episodes-per-powder", type=int, default=None)
parser.add_argument("--eval-only", action="store_true")
parser.add_argument("--episode-length-s", type=float, default=50.0)
parser.add_argument("--macro-settle-time-s", type=float, default=1.0)
parser.add_argument("--learning-starts", type=int, default=1200)
parser.add_argument("--batch-size", type=int, default=256)
parser.add_argument("--checkpoint", type=Path, default=Path("data/260010243/ratio_sac.pt"))
parser.add_argument("--probe-records", type=Path, default=DEFAULT_PROBE_RECORDS)
parser.add_argument("--perception-checkpoint", type=Path,
                    default=ROOT / "data" / "260010243" / "perception_aor_latent_15_50_5views_v2_h100_20260930" / "aor_latent_best.pt")
parser.add_argument("--history-count", type=int, default=12)
parser.add_argument("--no-perception", action="store_true",
                    help="explicit ablation using zero latent and no history count")
parser.add_argument("--latent-dim", type=int, default=16)
parser.add_argument("--seed", type=int, default=20260921)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


def main() -> None:
    import numpy as np
    import torch
    from weighing.task_environment import PowderWeighingTaskEnv as PowderWeighingDirectEnv
    from weighing.task_environment import PowderWeighingTaskEnvCfg as PowderWeighingEnvCfg

    print(f"[RatioSAC] episodes={args.episodes} device={args.device} checkpoint={args.checkpoint}", flush=True)
    if args.min_aor is None and args.max_aor is None:
        catalog = load_catalog(args.catalog)
        rows = [catalog[args.powder_index]]
    else:
        low = 15.0 if args.min_aor is None else args.min_aor
        high = 35.0 if args.max_aor is None else args.max_aor
        rows = load_catalog(args.catalog, min_aor_deg=low, max_aor_deg=high)
        rows = rows[:args.powder_count]
    episodes_per_powder = args.episodes if args.episodes_per_powder is None else max(1, args.episodes_per_powder)
    print(f"[RatioSAC] selected_powders={len(rows)} episodes_per_powder={episodes_per_powder}", flush=True)
    if args.no_perception:
        provider = None
        observation_dim = 7
    else:
        if args.probe_records is None:
            raise ValueError("--probe-records is required unless --no-perception is set")
        provider = EpisodeLatentProvider(
            args.probe_records, args.perception_checkpoint,
            history_count=args.history_count, device="cpu"
        )
        if args.latent_dim != 16:
            raise ValueError("the current frozen perception interface requires latent_dim=16")
        observation_dim = ratio_observation_dim(args.latent_dim, False, True)
    agent = PowderSACAgent(SACConfig(observation_dim=observation_dim, action_dim=4,
                                     mass_reference_kg=1.0,
                                     learning_starts=args.learning_starts,
                                     batch_size=args.batch_size),
                           device=args.device, seed=args.seed)
    if args.checkpoint.exists():
        agent.load(args.checkpoint, load_replay=True)
    records = []
    try:
        for powder_no, row in enumerate(rows):
            cfg = PowderWeighingEnvCfg()
            cfg.scene.num_envs = 1
            cfg.enable_ground_plane = False
            cfg.episode_length_s = args.episode_length_s
            cfg.macro_settle_time_s = args.macro_settle_time_s
            cfg.powder_parameter_overrides_by_env = (row.to_env_overrides(),)
            env = PowderWeighingDirectEnv(cfg)
            if provider is None:
                latent_z = history_counts = None
            else:
                latent_z, history_counts = provider.batch([row.candidate_key])
            try:
                for episode in range(episodes_per_powder):
                    raw, _ = env.reset()
                    legacy = raw["policy"][0].detach().cpu().numpy()
                    if provider is None:
                        builder = RatioObservationBuilder(float(legacy[0]), 0, False, False)
                        obs = builder(legacy, np.zeros(0, dtype=np.float32))
                    else:
                        builder = RatioObservationBuilder(
                            float(legacy[0]), args.latent_dim, False, True,
                            history_count=int(history_counts[0])
                        )
                        obs = builder(legacy, latent_z[0], history_count=int(history_counts[0]))
                    done = False
                    last_outcome = None
                    while not done:
                        action = agent.act(obs, deterministic=args.eval_only)
                        action_tensor = torch.as_tensor(action, dtype=torch.float32, device=env.device).reshape(1, 4)
                        next_raw, rewards, terminated, truncated, extras = env.step(action_tensor)
                        next_legacy = next_raw["policy"][0].detach().cpu().numpy()
                        if provider is None:
                            next_obs = builder(next_legacy, np.zeros(0, dtype=np.float32))
                        else:
                            next_obs = builder(next_legacy, latent_z[0], history_count=int(history_counts[0]))
                        done = bool(terminated[0].item() or truncated[0].item())
                        last_outcome = extras.get("task_outcome")
                        if not args.eval_only:
                            agent.replay.add(obs, action, float(rewards[0].item()), next_obs, done)
                            agent.environment_steps += 1
                            if agent.ready_to_update():
                                agent.update()
                        obs = next_obs
                    outcome = None if last_outcome is None else {
                        key: value[0] for key, value in last_outcome.items()
                    }
                    record = {"powder_id": row.candidate_key, "aor_deg": row.angle_deg,
                              "episode": episode + 1, "outcome": outcome,
                              "environment_steps": agent.environment_steps}
                    records.append(record)
                    print(json.dumps(record), flush=True)
            finally:
                env.close()
            if not args.eval_only:
                agent.save(args.checkpoint, include_replay=True)
    finally:
        if not args.eval_only:
            agent.save(args.checkpoint, include_replay=True)
        print(json.dumps({"completed": len(records), "checkpoint": str(args.checkpoint),
                          "records": records}), flush=True)


try:
    main()
finally:
    simulation_app.close()
