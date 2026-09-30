"""Four Isaac Lab samplers feeding one rank-0 SAC learner.

Each process owns one CUDA/PhysX context and ``--num-envs`` environments.
Every simulation step sends its local transitions to rank 0. Rank 0 appends
all transitions to one global replay buffer, performs the SAC update, and
broadcasts the updated policy back to all samplers.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import deque
import math
from pathlib import Path
import signal
import sys
import time

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "weighing"))
from powder_catalog import load_catalog
from perception_adapter import EpisodeLatentProvider, zero_latents
from ratio_observation import RatioObservationBuilder, ratio_observation_dim
from sac_agent import PowderSACAgent, SACConfig


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--rank", type=int, required=True)
parser.add_argument("--world-size", type=int, default=4)
parser.add_argument("--num-envs", type=int, default=4)
DEFAULT_DATA_ROOT = Path("/data/260010243")
DEFAULT_CATALOG = DEFAULT_DATA_ROOT / "endpoint_probes_15_50_500x7_30_deduplicated" / "endpoint_powder_manifest_15_50_500_each.jsonl"
DEFAULT_PROBE_RECORDS = DEFAULT_DATA_ROOT / "endpoint_probes_15_50_500x7_30_deduplicated" / "endpoint_probes_15_50_500x7_30_deduplicated.jsonl"
DEFAULT_PERCEPTION_CHECKPOINT = ROOT / "data" / "260010243" / "perception_aor_latent_15_50_5views_v2_h100_20260930" / "aor_latent_best.pt"
parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
parser.add_argument("--min-aor", type=float, default=15.0)
parser.add_argument("--max-aor", type=float, default=50.0)
parser.add_argument("--powder-count", type=int, default=3500,
                    help="must equal the endpoint-backed catalog size")
parser.add_argument("--powder-batch-size", type=int, default=4,
                    help="new powder rows loaded per environment batch")
parser.add_argument("--duration-hours", type=float, default=48.0)
parser.add_argument("--episode-length-s", type=float, default=50.0,
                    help="maximum simulated time for one weighing episode")
parser.add_argument("--checkpoint", type=Path, default=Path("data/260010243/weighing_central_latent_4gpu_all3500_15_50_50s/checkpoints/sac_shared.pt"))
parser.add_argument("--log-dir", type=Path, default=Path("data/260010243/weighing_central_latent_4gpu_all3500_15_50_50s/logs"))
parser.add_argument("--probe-records", type=Path, default=DEFAULT_PROBE_RECORDS)
parser.add_argument("--perception-checkpoint", type=Path, default=DEFAULT_PERCEPTION_CHECKPOINT)
parser.add_argument("--history-count", type=int, default=9)
parser.add_argument("--no-perception", action="store_true",
                    help="explicit no-latent ablation")
parser.add_argument("--latent-dim", type=int, default=16)
parser.add_argument("--checkpoint-minutes", type=float, default=10.0)
parser.add_argument("--metrics-interval", type=int, default=100,
                    help="gradient updates between metrics records")
parser.add_argument("--curriculum-threshold", type=float, default=0.05,
                    help="relative mass error required to unlock the next AoR bin")
parser.add_argument("--curriculum-window", type=int, default=200,
                    help="recent completed episodes used for curriculum decisions")
parser.add_argument("--curriculum-min-episodes", type=int, default=200,
                    help="minimum global episodes before an AoR bin can unlock")
parser.add_argument("--learning-starts", type=int, default=400)
parser.add_argument("--batch-size", type=int, default=256)
parser.add_argument("--updates-per-transition", type=int, default=1,
                    help="central SAC updates for each newly gathered transition")
parser.add_argument("--seed", type=int, default=20260922)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


def _broadcast_module(module, dist) -> None:
    for value in module.state_dict().values():
        dist.broadcast(value, src=0)


def _broadcast_optimizer(optimizer, dist, rank: int) -> None:
    payload = [optimizer.state_dict() if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    if rank != 0:
        optimizer.load_state_dict(payload[0])


def _central_update(agent) -> dict[str, float]:
    """Perform one SAC update on the central rank's global replay buffer."""
    import torch
    import torch.nn.functional as F
    from sac_networks import soft_update

    batch = agent.replay.sample(agent.config.batch_size, agent.device)
    observations = agent._scale(batch.observations)
    next_observations = agent._scale(batch.next_observations)

    with torch.no_grad():
        next_policy = agent.actor.sample(next_observations)
        target_q1, target_q2 = agent.target_critic(next_observations, next_policy.action)
        target_q = torch.minimum(target_q1, target_q2) - agent.alpha.detach() * next_policy.log_prob
        q_target = batch.rewards + agent.config.gamma * (1.0 - batch.dones) * target_q

    q1, q2 = agent.critic(observations, batch.actions)
    critic_loss = F.smooth_l1_loss(q1, q_target) + F.smooth_l1_loss(q2, q_target)
    agent.critic_optimizer.zero_grad(set_to_none=True)
    critic_loss.backward()
    agent.critic_optimizer.step()

    policy = agent.actor.sample(observations)
    policy_q1, policy_q2 = agent.critic(observations, policy.action)
    policy_q = torch.minimum(policy_q1, policy_q2)
    actor_loss = (agent.alpha.detach() * policy.log_prob - policy_q).mean()
    agent.actor_optimizer.zero_grad(set_to_none=True)
    actor_loss.backward()
    agent.actor_optimizer.step()

    alpha_loss = -(agent.log_alpha * (policy.log_prob.detach() + agent.config.target_entropy)).mean()
    agent.alpha_optimizer.zero_grad(set_to_none=True)
    alpha_loss.backward()
    agent.alpha_optimizer.step()

    soft_update(agent.target_critic, agent.critic, agent.config.tau)
    agent.gradient_steps += 1
    return {
        "critic_loss": float(critic_loss.detach().cpu()),
        "actor_loss": float(actor_loss.detach().cpu()),
        "alpha_loss": float(alpha_loss.detach().cpu()),
        "alpha": float(agent.alpha.detach().cpu()),
        "mean_q1": float(q1.detach().mean().cpu()),
        "mean_q2": float(q2.detach().mean().cpu()),
    }


def _gather_transitions(dist, rank: int, world_size: int, payload):
    """Gather one rank's local transition batch on rank 0."""
    gathered = [None] * world_size if rank == 0 else None
    dist.gather_object(payload, gathered, dst=0)
    return gathered


def main() -> None:
    import numpy as np
    import torch
    import torch.distributed as dist
    from weighing.task_environment import PowderWeighingTaskEnv as PowderWeighingDirectEnv
    from weighing.task_environment import PowderWeighingTaskEnvCfg as PowderWeighingEnvCfg

    if args.rank < 0 or args.rank >= args.world_size:
        raise ValueError("rank must be in [0, world_size)")
    if args.curriculum_window <= 0 or not 0 < args.curriculum_min_episodes <= args.curriculum_window:
        raise ValueError("curriculum minimum episodes must fit the positive error window")
    if args.num_envs <= 0:
        raise ValueError("--num-envs must be positive")
    if args.updates_per_transition <= 0:
        raise ValueError("--updates-per-transition must be positive")
    if not math.isfinite(args.episode_length_s) or args.episode_length_s <= 0:
        raise ValueError("--episode-length-s must be positive and finite")

    device = torch.device(args.device)
    if device.type != "cuda":
        raise RuntimeError("the parallel launcher requires a CUDA device")
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method="env://",
        rank=args.rank,
        world_size=args.world_size,
        timeout=dt.timedelta(minutes=10),
    )
    print(
        json.dumps({
            "event": "distributed_worker_ready",
            "rank": args.rank,
            "world_size": args.world_size,
            "num_envs": args.num_envs,
            "device": str(device),
            "learning_starts": args.learning_starts,
            "batch_size": args.batch_size,
        }),
        flush=True,
    )

    if args.no_perception:
        provider = None
    else:
        if args.probe_records is None:
            raise ValueError("--probe-records is required unless --no-perception is set")
        provider = EpisodeLatentProvider(
            args.probe_records, args.perception_checkpoint,
            history_count=args.history_count, device="cpu"
        )
    catalog = load_catalog(args.catalog, min_aor_deg=args.min_aor, max_aor_deg=args.max_aor)
    if provider is not None:
        catalog = [row for row in catalog if row.candidate_key in provider.records]
        if not catalog:
            raise ValueError("the selected AoR range has no endpoint-backed powder rows")
    endpoint_backed_catalog_rows = len(catalog)
    if args.powder_count != endpoint_backed_catalog_rows:
        raise ValueError(
            f"--powder-count must equal endpoint-backed catalog size {endpoint_backed_catalog_rows}"
        )
    bin_width = 5.0
    bin_count = int(round((args.max_aor - args.min_aor) / bin_width))
    if bin_count <= 0 or not math.isclose(
        args.min_aor + bin_count * bin_width, args.max_aor, rel_tol=0.0, abs_tol=1.0e-6
    ):
        raise ValueError("the AoR range must contain complete 5-degree bins")
    aor_edges = tuple(args.min_aor + index * bin_width for index in range(bin_count + 1))
    aor_bins = [
        [row for row in catalog
         if aor_edges[i] <= row.angle_deg < aor_edges[i + 1]
         or (i == bin_count - 1 and aor_edges[i] <= row.angle_deg <= aor_edges[i + 1])]
        for i in range(bin_count)
    ]
    if any(not group for group in aor_bins):
        raise ValueError("every 5-degree AoR curriculum bin must contain endpoint-backed rows")
    anchor_low_deg = 30.0
    anchor_bin = int(round((anchor_low_deg - args.min_aor) / bin_width))
    if (
        anchor_bin < 0
        or anchor_bin >= len(aor_bins)
        or not math.isclose(aor_edges[anchor_bin], anchor_low_deg, abs_tol=1.0e-6)
        or not math.isclose(aor_edges[anchor_bin + 1], 35.0, abs_tol=1.0e-6)
    ):
        raise ValueError("the curriculum requires a complete 30-35 degree anchor bin")
    max_curriculum_stage = max(anchor_bin, len(aor_bins) - 1 - anchor_bin)

    def unlocked_bin_indices(stage: int) -> list[int]:
        """Expand symmetrically from the 30--35 degree anchor bin."""
        radius = max(0, min(int(stage), max_curriculum_stage))
        return list(range(
            max(0, anchor_bin - radius),
            min(len(aor_bins) - 1, anchor_bin + radius) + 1,
        ))
    if args.powder_batch_size != args.num_envs:
        raise ValueError("--powder-batch-size must equal --num-envs")
    shard = catalog[args.rank :: args.world_size]
    if len(shard) < args.num_envs:
        raise ValueError("each rank needs at least --num-envs endpoint-backed rows")
    args.log_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.log_dir / f"progress_rank{args.rank}.json"
    curriculum_stage = 0
    curriculum_batch_index = 0
    if progress_path.exists():
        try:
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            curriculum_stage = int(progress.get("curriculum_stage", 0))
            curriculum_batch_index = int(progress.get("curriculum_batch_index", 0))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            curriculum_stage = 0
            curriculum_batch_index = 0
    curriculum_stage = max(0, min(max_curriculum_stage, curriculum_stage))

    permutation_cache: dict[tuple[int, int, int], np.ndarray] = {}

    def shuffled_bin_row(bin_index: int, occurrence: int, stage: int):
        """Return a reproducible shuffled row from one AoR bin.

        Rows are sampled without replacement within each deterministic
        permutation cycle. The stage and cycle are part of the seed, so a
        resumed run reproduces the same catalog sequence.
        """
        group = aor_bins[bin_index]
        cycle, offset = divmod(int(occurrence), len(group))
        key = (stage, bin_index, cycle)
        permutation = permutation_cache.get(key)
        if permutation is None:
            seed_sequence = np.random.SeedSequence(
                [int(args.seed), int(stage), int(bin_index), int(cycle)]
            )
            permutation = np.random.default_rng(seed_sequence).permutation(len(group))
            permutation_cache[key] = permutation
        return group[int(permutation[offset])]

    def curriculum_batch_rows(stage: int, batch_index: int):
        """Return a globally balanced, shuffled batch for the current stage."""
        unlocked = unlocked_bin_indices(stage)
        total_slots = args.world_size * args.num_envs
        # Rotate the remainder so every unlocked bin receives the same count
        # over a complete cycle instead of biasing the first bin.
        rotation = batch_index % len(unlocked)
        slot_bins = [unlocked[(i + rotation) % len(unlocked)] for i in range(total_slots)]
        local_rows = []
        for local_index in range(args.num_envs):
            global_index = args.rank * args.num_envs + local_index
            bin_index = slot_bins[global_index]
            offset = sum(
                1 for item in slot_bins[:global_index]
                if item == bin_index
            )
            cycles, remaining_batches = divmod(batch_index, len(unlocked))
            prior_slots = cycles * total_slots + sum(
                sum(unlocked[(i + rotation_index) % len(unlocked)] == bin_index
                    for i in range(total_slots))
                for rotation_index in range(remaining_batches)
            )
            local_rows.append(
                shuffled_bin_row(bin_index, prior_slots + offset, stage)
            )
        return local_rows

    resume_cursor = torch.tensor([curriculum_stage, curriculum_batch_index], device=device)
    dist.broadcast(resume_cursor, src=0)
    curriculum_stage, curriculum_batch_index = map(int, resume_cursor.tolist())
    rows = curriculum_batch_rows(curriculum_stage, curriculum_batch_index)
    estimated_loaded_masses_mg = []
    for row in catalog:
        overrides = row.to_env_overrides()
        radius_m = float(overrides["particle_radius"])
        particle_mass_kg = (
            (4.0 / 3.0) * math.pi * radius_m ** 3
            * float(overrides["density"])
            * float(overrides["numerical_mass_scale"])
        )
        estimated_loaded_masses_mg.append(
            particle_mass_kg * float(overrides["particle_count"]) * 1.0e6
        )
    print(json.dumps({
        "event": "catalog_selection",
        "rank": args.rank,
        "endpoint_backed_catalog_rows": endpoint_backed_catalog_rows,
        "selected_rows": len(catalog),
        "curriculum_stage": curriculum_stage,
        "unlocked_aor_bins": [
            [aor_edges[i], aor_edges[i + 1]]
            for i in unlocked_bin_indices(curriculum_stage)
        ],
        "worker_aor_deg": [round(row.angle_deg, 6) for row in rows],
        "worker_powder_ids": [row.candidate_key for row in rows],
        "episode_length_s": args.episode_length_s,
        "sampling": "balanced_without_replacement_per_bin_permutation",
        "sampling_seed": args.seed,
        "catalog_particle_count": sorted({int(row.particle_count) for row in catalog}),
        "catalog_particle_diameter_mm": sorted({float(row.nominal_diameter_mm) for row in catalog}),
        "catalog_density_kg_m3": sorted({float(row.density_kg_m3) for row in catalog}),
        "estimated_loaded_mass_mg_range": [
            min(estimated_loaded_masses_mg), max(estimated_loaded_masses_mg)
        ],
    }), flush=True)

    if provider is not None and args.latent_dim != 16:
        raise ValueError("the current frozen perception interface requires latent_dim=16")
    observation_dim = 7 if provider is None else ratio_observation_dim(args.latent_dim, False, True)
    agent = PowderSACAgent(
        SACConfig(
            observation_dim=observation_dim,
            action_dim=4,
            mass_reference_kg=1.0,
            learning_starts=args.learning_starts,
            batch_size=args.batch_size,
        ),
        device=device,
        seed=args.seed + args.rank,
    )
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"event": "checkpoint_load_started", "rank": args.rank}), flush=True)
    if args.checkpoint.exists():
        # Only rank 0 owns the global replay buffer. Other ranks load the
        # network state and receive the authoritative counters below.
        agent.load(args.checkpoint, load_replay=(args.rank == 0))

    print(json.dumps({"event": "checkpoint_load_complete", "rank": args.rank,
                      "local_environment_steps": agent.environment_steps,
                      "gradient_steps": agent.gradient_steps}), flush=True)
    if args.rank != 0:
        agent.environment_steps = 0
        agent.gradient_steps = 0
    _broadcast_module(agent.scaler, dist)
    _broadcast_module(agent.actor, dist)
    _broadcast_module(agent.critic, dist)
    _broadcast_module(agent.target_critic, dist)
    dist.broadcast(agent.log_alpha.data, src=0)
    _broadcast_optimizer(agent.actor_optimizer, dist, args.rank)
    _broadcast_optimizer(agent.critic_optimizer, dist, args.rank)
    _broadcast_optimizer(agent.alpha_optimizer, dist, args.rank)
    gradient_counter = torch.tensor(agent.gradient_steps, device=device)
    dist.broadcast(gradient_counter, src=0)
    agent.gradient_steps = int(gradient_counter.item())
    dist.barrier()
    print(json.dumps({"event": "learner_synchronized", "rank": args.rank}), flush=True)

    stop_requested = False

    def _stop(_signal, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    def build_batch(batch_rows):
        cfg = PowderWeighingEnvCfg()
        cfg.scene.num_envs = args.num_envs
        cfg.enable_ground_plane = False
        cfg.auto_prepare_resets = True
        cfg.episode_length_s = args.episode_length_s
        cfg.powder_parameter_overrides_by_env = tuple(row.to_env_overrides() for row in batch_rows)
        batch_env = PowderWeighingDirectEnv(cfg)
        if provider is None:
            batch_z, batch_counts = zero_latents(args.num_envs, 0)
        else:
            batch_z, batch_counts = provider.batch(
                [row.candidate_key for row in batch_rows]
            )
        raw, _ = batch_env.reset()
        batch_legacy = raw["policy"].detach().cpu().numpy()
        if provider is None:
            batch_builders = [RatioObservationBuilder(float(batch_legacy[i, 0]), 0, False, False)
                              for i in range(args.num_envs)]
        else:
            batch_builders = [RatioObservationBuilder(
                float(batch_legacy[i, 0]), args.latent_dim, False, True,
                history_count=int(batch_counts[i])) for i in range(args.num_envs)]
        batch_observations = np.stack([
            batch_builders[i](batch_legacy[i], batch_z[i], history_count=int(batch_counts[i]))
            if provider is not None else batch_builders[i](batch_legacy[i], batch_z[i])
            for i in range(args.num_envs)
        ])
        return batch_env, batch_z, batch_counts, batch_builders, batch_observations

    print(json.dumps({"event": "environment_build_started", "rank": args.rank}), flush=True)
    env, latent_z, history_counts, builders, observations = build_batch(rows)
    print(json.dumps({"event": "environment_build_complete", "rank": args.rank}), flush=True)

    log_path = args.log_dir / f"episodes_rank{args.rank}.jsonl"
    metrics_path = args.log_dir / f"metrics_rank{args.rank}.jsonl"
    # Use one wall-clock deadline for all ranks so one process cannot leave the
    # next collective while another rank is still stepping its environment.
    start_clock = torch.zeros(1, dtype=torch.float64, device=device)
    if args.rank == 0:
        start_clock[0] = time.monotonic()
    dist.broadcast(start_clock, src=0)
    deadline = float(start_clock.item()) + max(0.01, args.duration_hours * 3600.0)
    global_counter = torch.tensor(
        agent.environment_steps if args.rank == 0 else 0,
        device=device,
    )
    dist.broadcast(global_counter, src=0)
    global_environment_steps = int(global_counter.item())
    next_checkpoint = time.monotonic() + max(1.0, args.checkpoint_minutes * 60.0)
    batch_finished = np.zeros(args.num_envs, dtype=bool)
    # Each rank keeps only its share so the all-reduced window is globally
    # bounded by --curriculum-window rather than world_size times larger.
    local_curriculum_window = max(
        1, math.ceil(args.curriculum_window / args.world_size)
    )
    curriculum_errors = deque(maxlen=local_curriculum_window)
    last_metrics_step = agent.gradient_steps
    reward_window: list[float] = []
    success_window = 0
    overshoot_window = 0
    timeout_window = 0
    with log_path.open("a", encoding="utf-8") as log, metrics_path.open("a", encoding="utf-8") as metrics_log:
        try:
            while True:
                stop_flag = torch.tensor(int(stop_requested), device=device)
                dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
                deadline_flag = torch.tensor(
                    int(time.monotonic() >= deadline), device=device
                )
                dist.all_reduce(deadline_flag, op=dist.ReduceOp.MAX)
                if bool(stop_flag.item()) or bool(deadline_flag.item()):
                    break

                # Keep the globally balanced curriculum batches aligned. A
                # rank whose four episodes finish early waits here while the
                # other ranks finish their current batch; all ranks then
                # rebuild their environments together.
                local_batch_done = bool(np.all(batch_finished))
                batch_done_flag = torch.tensor(int(local_batch_done), device=device)
                dist.all_reduce(batch_done_flag, op=dist.ReduceOp.MIN)
                if bool(batch_done_flag.item()):
                    local_stats = torch.tensor([
                        float(sum(curriculum_errors)), float(len(curriculum_errors))
                    ], dtype=torch.float64, device=device)
                    dist.all_reduce(local_stats, op=dist.ReduceOp.SUM)
                    proposed_stage = torch.tensor(curriculum_stage, dtype=torch.int64, device=device)
                    global_error = float(local_stats[0].item() / max(local_stats[1].item(), 1.0))
                    if (
                        args.rank == 0
                        and curriculum_stage < max_curriculum_stage
                        and local_stats[1].item() >= args.curriculum_min_episodes
                        and global_error <= args.curriculum_threshold
                    ):
                        proposed_stage += 1
                    dist.broadcast(proposed_stage, src=0)
                    if int(proposed_stage.item()) != curriculum_stage:
                        old_stage = curriculum_stage
                        curriculum_stage = int(proposed_stage.item())
                        curriculum_errors.clear()
                        metrics_log.write(json.dumps({
                            "event": "curriculum_update",
                            "rank": args.rank,
                            "old_stage": old_stage,
                            "new_stage": curriculum_stage,
                            "global_relative_error": global_error,
                            "global_window_episodes": int(local_stats[1].item()),
                        }) + "\n")
                        metrics_log.flush()
                    if args.rank == 0:
                        agent.save(args.checkpoint, include_replay=True)
                    env.close()
                    curriculum_batch_index += 1
                    progress_path.write_text(json.dumps({
                        "curriculum_stage": curriculum_stage,
                        "curriculum_batch_index": curriculum_batch_index,
                    }), encoding="utf-8")
                    rows = curriculum_batch_rows(curriculum_stage, curriculum_batch_index)
                    env, latent_z, history_counts, builders, observations = build_batch(rows)
                    batch_finished.fill(False)
                    metrics_log.write(json.dumps({
                        "event": "powder_batch_loaded",
                        "rank": args.rank,
                        "curriculum_stage": curriculum_stage,
                        "curriculum_batch_index": curriculum_batch_index,
                        "relative_error_window_mean": float(np.mean(curriculum_errors)) if curriculum_errors else None,
                        "powder_ids": [row.candidate_key for row in rows],
                        "aor_deg": [row.angle_deg for row in rows],
                        "local_environment_steps": agent.environment_steps,
                        "global_environment_steps": global_environment_steps,
                        "success_count": success_window,
                        "overshoot_count": overshoot_window,
                        "timeout_count": timeout_window,
                    }) + "\n")
                    metrics_log.flush()
                    success_window = overshoot_window = timeout_window = 0
                    continue
                # A finished rank skips only physics/data collection. It MUST
                # still join every readiness, gradient and checkpoint collective.
                if not local_batch_done:
                    finished_before_step = batch_finished.copy()
                    actions = agent.act(observations)
                    action_tensor = torch.as_tensor(actions, dtype=torch.float32, device=env.device)
                    next_raw, rewards, terminated, truncated, extras = env.step(action_tensor)
                    next_legacy = next_raw["policy"].detach().cpu().numpy()
                    done = (terminated | truncated).detach().cpu().numpy().astype(bool)

                    outcome = extras.get("task_outcome")
                    if outcome is not None:
                        for env_id in range(args.num_envs):
                            if not done[env_id] or batch_finished[env_id]:
                                continue
                            record = {
                                "rank": args.rank,
                                "env_id": env_id,
                                "powder_id": rows[env_id].candidate_key,
                                "aor_deg": rows[env_id].angle_deg,
                                "mass_on_spoon_kg": outcome["mass_on_spoon_kg"][env_id],
                                "target_mass_kg": outcome["target_mass_kg"][env_id],
                                "success": outcome["success"][env_id],
                                "overshoot": outcome["overshoot"][env_id],
                                "timeout": outcome["timeout"][env_id],
                                "local_environment_steps": agent.environment_steps,
                                "global_environment_steps": global_environment_steps,
                                "gradient_steps": agent.gradient_steps,
                            }
                            success_window += int(record["success"])
                            overshoot_window += int(record["overshoot"])
                            timeout_window += int(record["timeout"])
                            relative_error = abs(
                                float(record["mass_on_spoon_kg"])
                                - float(record["target_mass_kg"])
                            ) / max(float(record["target_mass_kg"]), 1.0e-12)
                            record["relative_error"] = relative_error
                            curriculum_errors.append(relative_error)
                            batch_finished[env_id] = True
                            log.write(json.dumps(record) + "\n")
                            log.flush()

                    for i in np.flatnonzero(done):
                        if provider is None:
                            builders[i] = RatioObservationBuilder(float(next_legacy[i, 0]), 0, False, False)
                        else:
                            builders[i] = RatioObservationBuilder(
                                float(next_legacy[i, 0]), args.latent_dim, False, True,
                                history_count=int(history_counts[i])
                            )
                    # A reset changes the initial-mass denominator. Rebuild the
                    # observation after replacing the builder so the first action
                    # of the new episode uses the new mass reference.
                    next_observations = np.stack([
                        builders[i](next_legacy[i], latent_z[i], history_count=int(history_counts[i]))
                        if provider is not None else builders[i](next_legacy[i], latent_z[i])
                        for i in range(args.num_envs)
                    ])
                    active = ~finished_before_step
                    reward_values = rewards.detach().cpu().numpy()
                    # Save the transition before replacing the current state
                    # with next_observations. Only rank 0 will append the
                    # gathered transitions to the global replay buffer.
                    transition_observations = observations[active].copy()
                    transition_actions = actions[active].copy()
                    transition_rewards = reward_values[active].copy()
                    transition_next_observations = next_observations[active].copy()
                    transition_done = done[active].copy()
                    observations = next_observations

                transition_payload = (
                    transition_observations,
                    transition_actions,
                    transition_rewards,
                    transition_next_observations,
                    transition_done,
                ) if not local_batch_done else (
                    np.empty((0, observation_dim), dtype=np.float32),
                    np.empty((0, 4), dtype=np.float32),
                    np.empty((0,), dtype=np.float32),
                    np.empty((0, observation_dim), dtype=np.float32),
                    np.empty((0,), dtype=bool),
                )
                gathered = _gather_transitions(
                    dist, args.rank, args.world_size, transition_payload
                )
                new_transition_count = 0
                if args.rank == 0:
                    for local_obs, local_actions, local_rewards, local_next, local_done in gathered:
                        if len(local_obs) == 0:
                            continue
                        agent.replay.add_batch(
                            local_obs, local_actions, local_rewards, local_next, local_done
                        )
                        agent.environment_steps += int(len(local_obs))
                        new_transition_count += int(len(local_obs))
                        reward_window.extend(float(value) for value in local_rewards)
                global_counter = torch.tensor(
                    agent.environment_steps if args.rank == 0 else 0,
                    device=device,
                )
                dist.broadcast(global_counter, src=0)
                global_environment_steps = int(global_counter.item())
                updated = False
                update_metrics = None
                if args.rank == 0 and agent.ready_to_update() and new_transition_count > 0:
                    for _ in range(new_transition_count * args.updates_per_transition):
                        update_metrics = _central_update(agent)
                    updated = True
                    if agent.gradient_steps - last_metrics_step >= args.metrics_interval:
                        metrics_log.write(json.dumps({
                            "event": "training_metrics",
                            "rank": args.rank,
                            "local_environment_steps": agent.environment_steps,
                            "global_environment_steps": global_environment_steps,
                            "gradient_steps": agent.gradient_steps,
                            "replay_size": len(agent.replay),
                            "mean_reward_window": float(np.mean(reward_window[-100:])) if reward_window else 0.0,
                            **update_metrics,
                        }) + "\n")
                        metrics_log.flush()
                        last_metrics_step = agent.gradient_steps

                update_flag = torch.tensor(int(updated), device=device)
                dist.broadcast(update_flag, src=0)
                if bool(update_flag.item()):
                    _broadcast_module(agent.actor, dist)
                    _broadcast_module(agent.critic, dist)
                    _broadcast_module(agent.target_critic, dist)
                    dist.broadcast(agent.log_alpha.data, src=0)
                    gradient_counter = torch.tensor(
                        agent.gradient_steps if args.rank == 0 else 0,
                        device=device,
                    )
                    dist.broadcast(gradient_counter, src=0)
                    agent.gradient_steps = int(gradient_counter.item())

                checkpoint_flag = torch.tensor(int(time.monotonic() >= next_checkpoint), device=device)
                dist.all_reduce(checkpoint_flag, op=dist.ReduceOp.MAX)
                checkpoint_due = bool(checkpoint_flag.item())
                if checkpoint_due:
                    if args.rank == 0:
                        agent.save(args.checkpoint, include_replay=True)
                        progress_path.write_text(json.dumps({
                            "curriculum_stage": curriculum_stage,
                            "curriculum_batch_index": curriculum_batch_index,
                        }), encoding="utf-8")
                    next_checkpoint = time.monotonic() + max(1.0, args.checkpoint_minutes * 60.0)
        finally:
            if args.rank == 0:
                # The central learner checkpoint includes the single global
                # replay buffer so a resumed run can continue learning.
                agent.save(args.checkpoint, include_replay=True)
            progress_path.write_text(json.dumps({
                "curriculum_stage": curriculum_stage,
                "curriculum_batch_index": curriculum_batch_index,
            }), encoding="utf-8")
            print(json.dumps({
                "rank": args.rank,
                "world_size": args.world_size,
                "num_envs": args.num_envs,
                "checkpoint": str(args.checkpoint),
                "local_environment_steps": agent.environment_steps,
                "global_environment_steps": global_environment_steps,
                "gradient_steps": agent.gradient_steps,
                "stop_requested": stop_requested,
            }), flush=True)
            env.close()
            dist.destroy_process_group()


try:
    main()
finally:
    simulation_app.close()
