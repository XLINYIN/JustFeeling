"""Learner-only smoke for the 23-D, three-action, five-step weighing task."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "weighing"))
sys.path.insert(0, str(ROOT))
from sac_agent import PowderSACAgent, SACConfig
from ratio_observation import RatioObservationBuilder, ratio_observation_dim


def smoke(args) -> None:
    latent_dim = args.latent_dim
    obs_dim = ratio_observation_dim(latent_dim, args.include_logvar,
                                    args.include_history_count)
    config = SACConfig(observation_dim=obs_dim, action_dim=3,
                       mass_reference_kg=1.0, fixed_alpha=0.2,
                       learning_starts=32, batch_size=32, replay_capacity=2048)
    agent = PowderSACAgent(config, device=args.device, seed=args.seed)
    builder = RatioObservationBuilder(1.0e-3, latent_dim, args.include_logvar,
                                      args.include_history_count, history_count=6)
    obs = builder(np.asarray([1.0, .5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2]),
                  np.zeros(latent_dim), None,
                  history_count=6)
    for step in range(80):
        action = agent.act(obs)
        action_number = step % 5 + 1
        done = action_number == 5
        # Terminal observations keep index 1.0; a new task starts at index .2.
        next_legacy = np.asarray([1.0 - action_number * .1, .5, .1, 0.0,
                                  *action, min(action_number + 1, 5) / 5.], dtype=np.float32)
        next_obs = builder(next_legacy, np.zeros(latent_dim),
                           None,
                           history_count=6)
        reward = float(-abs(next_legacy[0] - next_legacy[1]))
        agent.replay.add(obs, action, reward, next_obs, done)
        agent.environment_steps += 1
        if agent.ready_to_update():
            agent.update()
        obs = (builder(np.asarray([1., .5, 0., 0., 0., 0., 0., .2]), np.zeros(latent_dim))
               if done else next_obs)
    output = Path(args.output)
    agent.save(output, include_replay=False)
    print(json.dumps({"mode": "smoke", "observation_dim": obs_dim, "checkpoint": str(output)}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="run a learner-only smoke test")
    parser.add_argument("--manifest", type=Path, default=Path("data/260010243/powder_manifest.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("data/260010243/ratio_sac_smoke.pt"))
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--include-logvar", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include-history-count", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260921)
    args = parser.parse_args()
    if args.smoke:
        smoke(args)
        return
    raise RuntimeError(
        "A real Isaac run must be launched from the Isaac Lab Python environment "
        "after AppLauncher initialization. Use --smoke for a local check, then "
        "call run_isaac_ratio_sac.py from the deployment runtime."
    )


if __name__ == "__main__":
    main()
