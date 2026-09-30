"""Train the ratio-observation weighing SAC agent.

``--smoke`` performs a dependency-free learner check.  A real Isaac run is
started by importing the clean environment after AppLauncher has been created;
the ``--manifest`` selects the 0.6 mm parameter groups.  The environment's
macro action remains ``roll -> tilt -> shake -> restore``.  This trainer only
changes the observation representation and adds the episode-fixed latent.
"""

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
    config = SACConfig(observation_dim=obs_dim, action_dim=4,
                       mass_reference_kg=1.0,
                       learning_starts=32, batch_size=32, replay_capacity=2048)
    agent = PowderSACAgent(config, device=args.device, seed=args.seed)
    builder = RatioObservationBuilder(1.0e-3, latent_dim, args.include_logvar,
                                      args.include_history_count, history_count=5)
    rng = np.random.default_rng(args.seed)
    obs = builder(np.asarray([8e-4, 3e-4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                  np.zeros(latent_dim), np.zeros(latent_dim) if args.include_logvar else None,
                  history_count=5)
    for _ in range(80):
        action = agent.act(obs)
        # Legacy layout is [current_mass, target_mass, mass_change/target,
        # AoR, last_shake_amplitude, last_shake_speed, last_shake_incline,
        # last_roll_amplitude].  The adapter drops AoR.
        next_legacy = np.asarray([7.5e-4, 3e-4, 0.0, 0.0, *rng.random(4)], dtype=np.float32)
        next_obs = builder(next_legacy, np.zeros(latent_dim),
                           np.zeros(latent_dim) if args.include_logvar else None,
                           history_count=5)
        reward = float(-abs(next_legacy[0] - next_legacy[1]) / 1e-3)
        agent.replay.add(obs, action, reward, next_obs, False)
        agent.environment_steps += 1
        if agent.ready_to_update():
            agent.update()
        obs = next_obs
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
