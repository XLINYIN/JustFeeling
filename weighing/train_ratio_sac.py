"""Dependency-free learner smoke test for the eight-dimensional observation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ratio_observation import OBSERVATION_DIM, validate_observation
from sac_agent import PowderSACAgent, SACConfig


def smoke(args) -> None:
    config = SACConfig(
        observation_dim=OBSERVATION_DIM,
        action_dim=4,
        mass_reference_kg=1.0,
        learning_starts=32,
        batch_size=32,
        replay_capacity=2048,
    )
    agent = PowderSACAgent(config, device=args.device, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    observation = validate_observation(
        np.asarray([1.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    )
    for _ in range(80):
        action = agent.act(observation)
        next_observation = validate_observation(
            np.asarray(
                [
                    0.75,
                    0.5,
                    float(rng.uniform(0.0, 0.2)),
                    0.5,
                    *rng.random(4),
                ],
                dtype=np.float32,
            )
        )
        reward = float(-abs(next_observation[0] - next_observation[1]))
        agent.replay.add(observation, action, reward, next_observation, False)
        agent.environment_steps += 1
        if agent.ready_to_update():
            agent.update()
        observation = next_observation
    output = Path(args.output)
    agent.save(output, include_replay=False)
    print(json.dumps({"mode": "smoke", "observation_dim": OBSERVATION_DIM,
                      "checkpoint": str(output)}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("/tmp/aor_observation_smoke.pt"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260922)
    args = parser.parse_args()
    if not args.smoke:
        raise RuntimeError("use the single-source JSON launcher for Isaac training")
    smoke(args)


if __name__ == "__main__":
    main()
