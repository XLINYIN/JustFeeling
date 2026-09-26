"""Collect independent endpoint probes in the Isaac Lab clean environment."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "clean_env"))
from powder_catalog import load_catalog
from PowderAgentAction import (
    SHAKE_MAX_DISTANCE_M,
    SHAKE_MAX_DOWNWARD_INCLINE_DEGREES,
    SHAKE_MAX_SPEED_FACTOR,
    SHAKE_MIN_DISTANCE_M,
    SHAKE_MIN_SPEED_FACTOR,
)
from endpoint_protocol import (
    INCLINE_SPEED_FACTOR,
    INCLINE_SPEED_NORMALIZED,
    PROTOCOL_VERSION,
    ProbeType,
)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--catalog", type=Path, default=ROOT / "aor_training_d0p6mm_15_35deg.xlsx")
parser.add_argument("--output", type=Path, default=Path("data/260010243/endpoint_probes.jsonl"))
parser.add_argument("--powder-count", type=int, default=2000)
parser.add_argument("--rank", type=int, default=0)
parser.add_argument("--world-size", type=int, default=1)
parser.add_argument("--envs-per-rank", type=int, default=4)
parser.add_argument("--min-aor", type=float, default=15.0)
parser.add_argument("--max-aor", type=float, default=35.0)
parser.add_argument("--probes-per-powder", type=int, default=10)
parser.add_argument("--seed", type=int, default=20260921)
parser.add_argument("--settle-time", type=float, default=0.5)
parser.add_argument("--max-env-steps", type=int, default=6000)
parser.add_argument("--context-checkpoint", type=Path, default=None)
parser.add_argument("--policy-checkpoint", type=Path, default=None)
parser.add_argument("--deterministic-policy", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


_AOR_EDGES = (15.0, 20.0, 25.0, 30.0, 35.0)


def _aor_stratum(angle: float) -> int:
    """Return the 5-degree AoR stratum for the configured catalog."""
    for index in range(len(_AOR_EDGES) - 1):
        lower, upper = _AOR_EDGES[index:index + 2]
        if lower <= angle < upper or (index == len(_AOR_EDGES) - 2 and angle <= upper):
            return index
    raise ValueError(f"AoR {angle} is outside the supported 15-35 degree bins")


def _sample_catalog_uniform_aor(catalog, count: int, rng: random.Random):
    """Sample equal numbers from the four 5-degree AoR bins."""
    if count < len(_AOR_EDGES) - 1:
        raise ValueError("--powder-count must be at least 4 for uniform AoR sampling")
    buckets = [[] for _ in range(len(_AOR_EDGES) - 1)]
    for row in catalog:
        buckets[_aor_stratum(float(row.angle_deg))].append(row)
    base, remainder = divmod(count, len(buckets))
    quotas = [base + (index < remainder) for index in range(len(buckets))]
    selected = []
    for index, (bucket, quota) in enumerate(zip(buckets, quotas)):
        if len(bucket) < quota:
            raise ValueError(
                f"AoR bin {int(_AOR_EDGES[index])}-{int(_AOR_EDGES[index + 1])} "
                f"has only {len(bucket)} candidates, needs {quota}"
            )
        selected.extend(rng.sample(bucket, quota))
    rng.shuffle(selected)
    return selected


def _normal_to_physical(kind: int, value: float) -> float:
    if kind == int(ProbeType.INCLINE):
        return value * SHAKE_MAX_DOWNWARD_INCLINE_DEGREES
    return -(
        SHAKE_MIN_DISTANCE_M
        + value * (SHAKE_MAX_DISTANCE_M - SHAKE_MIN_DISTANCE_M)
    )


def main() -> None:
    import torch
    from PowderMotionController import MotionKind
    from PowderWeighingDirectEnv import PowderWeighingDirectEnv, PowderWeighingEnvCfg
    from endpoint_protocol import EndpointProbe, ProbeHistory
    policy_agent = None
    if args.context_checkpoint is not None and args.policy_checkpoint is not None:
        import torch
        from context_encoder import EndpointContextModel
        from perception_agent import PerceptionAgent
        context_payload = torch.load(args.context_checkpoint, map_location=args.device, weights_only=False)
        context_model = EndpointContextModel(latent_dim=int(context_payload["latent_dim"])).to(args.device)
        context_model.load_state_dict(context_payload["model"])
        context_model.eval()
        policy_agent = PerceptionAgent(context_model, device=args.device)
        policy_payload = torch.load(args.policy_checkpoint, map_location=args.device, weights_only=False)
        policy_agent.policy.load_state_dict(policy_payload["policy"])
        policy_agent.policy.eval()

    if not 1 <= args.world_size <= 4:
        raise ValueError("--world-size must be between 1 and 4")
    if not 0 <= args.rank < args.world_size:
        raise ValueError("--rank must be in [0, world-size)")
    if not 1 <= args.envs_per_rank <= 4:
        raise ValueError("--envs-per-rank must be between 1 and 4")
    if args.max_env_steps <= 0:
        raise ValueError("--max-env-steps must be positive")
    catalog_rng = random.Random(args.seed)
    catalog = load_catalog(args.catalog, min_aor_deg=args.min_aor,
                           max_aor_deg=args.max_aor)
    catalog = _sample_catalog_uniform_aor(catalog, args.powder_count, catalog_rng)
    catalog = catalog[args.rank::args.world_size]
    rng = random.Random(args.seed + 1000003 * args.rank)
    print(
        json.dumps(
            {
                "event": "endpoint_collection_start",
                "rank": args.rank,
                "world_size": args.world_size,
                "envs_per_rank": args.envs_per_rank,
                "powders": len(catalog),
                "probes_per_powder": args.probes_per_powder,
                "protocol_version": PROTOCOL_VERSION,
            }
        ),
        flush=True,
    )
    env = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.output.open("w", encoding="utf-8") as handle:
            for batch_start in range(0, len(catalog), args.envs_per_rank):
                batch_rows = catalog[batch_start:batch_start + args.envs_per_rank]
                # Candidate rows differ in trimer fraction and material
                # parameters. Construct one vector environment per batch so
                # four powder candidates advance in the same PhysX step.
                cfg = PowderWeighingEnvCfg()
                cfg.scene.num_envs = len(batch_rows)
                cfg.auto_prepare_resets = True
                cfg.enable_ground_plane = False
                cfg.macro_settle_time_s = args.settle_time
                cfg.macro_max_env_steps = args.max_env_steps
                cfg.powder_parameter_overrides_by_env = tuple(
                    row.to_env_overrides() for row in batch_rows
                )
                env = PowderWeighingDirectEnv(cfg)
                probes_by_env = [[] for _ in batch_rows]
                histories = [ProbeHistory() for _ in batch_rows]
                try:
                    # One explicit preparation per independent probe. The
                    # reset after m_after refills the same powder candidate.
                    env.reset()
                    for probe_index in range(args.probes_per_powder):
                        metrics = env.get_powder_metrics(force_refresh=True)
                        before_values = (
                            metrics.mass_on_spoon_kg.detach().cpu().tolist()
                        )
                        kinds: list[int] = []
                        amplitudes: list[float] = []
                        speeds: list[float] = []
                        motions = []
                        for history in histories:
                            if policy_agent is None:
                                kind = rng.randrange(2)
                                amplitude = rng.random()
                                speed = (
                                    INCLINE_SPEED_NORMALIZED
                                    if kind == int(ProbeType.INCLINE)
                                    else rng.random()
                                )
                            else:
                                selected = policy_agent.select(
                                    history,
                                    deterministic=args.deterministic_policy,
                                )
                                kind = int(selected.action.kind)
                                amplitude = float(selected.action.amplitude)
                                speed = float(selected.action.speed)
                            kinds.append(kind)
                            amplitudes.append(amplitude)
                            speeds.append(speed)
                            if kind == ProbeType.INCLINE:
                                motions.append(MotionKind.INCLINE)
                            else:
                                motions.append(MotionKind.SHAKE)

                        _, _, terminated, truncated, extras = env.step_macro(
                            motions,
                            [
                                _normal_to_physical(kind, amplitude)
                                for kind, amplitude in zip(kinds, amplitudes)
                            ],
                            speed_factor=[
                                INCLINE_SPEED_FACTOR
                                if kind == int(ProbeType.INCLINE)
                                else (
                                    SHAKE_MIN_SPEED_FACTOR
                                    + speed * (SHAKE_MAX_SPEED_FACTOR - SHAKE_MIN_SPEED_FACTOR)
                                )
                                for kind, speed in zip(kinds, speeds)
                            ],
                            settle_time_s=args.settle_time,
                            max_env_steps=args.max_env_steps,
                            evaluate=False,
                        )
                        metrics = env.get_powder_metrics(force_refresh=True)
                        after_values = (
                            metrics.mass_on_spoon_kg.detach().cpu().tolist()
                        )
                        completed = bool(
                            extras.get("macro_action", {}).get("completed", False)
                        )
                        for env_id, (kind, amplitude, speed) in enumerate(
                            zip(kinds, amplitudes, speeds)
                        ):
                            before = float(before_values[env_id])
                            after = float(after_values[env_id])
                            finite = (
                                before > 0.0
                                and after >= 0.0
                                and math.isfinite(before)
                                and math.isfinite(after)
                            )
                            # An increase cannot be caused by a probe; flag it
                            # for exclusion from training while retaining the
                            # raw record for diagnosing the spoon mask.
                            mass_nonincreasing = after <= before * 1.001
                            valid = bool(
                                completed
                                and finite
                                and mass_nonincreasing
                                and not bool(terminated[env_id].item())
                                and not bool(truncated[env_id].item())
                            )
                            probe_record = {
                                "kind": ProbeType(kind).name.lower(),
                                "amplitude": amplitude,
                                "speed": speed,
                                "speed_factor": (
                                    INCLINE_SPEED_FACTOR
                                    if kind == int(ProbeType.INCLINE)
                                    else (
                                        SHAKE_MIN_SPEED_FACTOR
                                        + speed * (SHAKE_MAX_SPEED_FACTOR - SHAKE_MIN_SPEED_FACTOR)
                                    )
                                ),
                                "mass_before_kg": before,
                                "mass_after_kg": after,
                                "probe_index": probe_index,
                                "valid": valid,
                                "macro_completed": completed,
                            }
                            probes_by_env[env_id].append(probe_record)
                            if valid:
                                histories[env_id].append(EndpointProbe(
                                    kind=ProbeType(kind),
                                    amplitude=amplitude,
                                    mass_before_kg=before,
                                    mass_after_kg=after,
                                    speed=speed,
                                    probe_index=probe_index,
                                    valid=True,
                                ))
                        # Measure m_after first, then refill before the next
                        # independent probe. evaluate=False prevents task
                        # termination from resetting this state early.
                        if probe_index + 1 < args.probes_per_powder:
                            env.reset()

                    for row, probes in zip(batch_rows, probes_by_env):
                        handle.write(json.dumps(
                            {
                                "protocol_version": PROTOCOL_VERSION,
                                "powder_id": row.candidate_key,
                                "aor_deg": row.angle_deg,
                                "probes": probes,
                            },
                            ensure_ascii=False,
                        ) + "\n")
                    handle.flush()
                finally:
                    env.close()
                    env = None
    finally:
        if env is not None:
            env.close()


try:
    main()
finally:
    simulation_app.close()
