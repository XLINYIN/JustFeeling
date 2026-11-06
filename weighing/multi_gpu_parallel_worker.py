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
import os
from pathlib import Path
import signal
import sys
import time
import traceback

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "weighing"))
from powder_catalog import load_catalog
from experiment_config import (load_experiment_config, make_sac_config, apply_task_config, ERROR_BASIS, REWARD_SCHEMA)
from perception_adapter import EpisodeLatentProvider
from ratio_observation import RatioObservationBuilder, ratio_observation_dim, validate_observation
from sac_agent import PowderSACAgent, SACConfig
from stage_best import StageBest


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--rank", type=int, required=True)
parser.add_argument("--world-size", type=int, required=True)
parser.add_argument("--config", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


def _atomic_write_text(path: Path, text: str) -> None:
    """Replace a small resume marker without exposing a partial JSON file."""
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _load_checkpoint_with_fallback(agent, checkpoint: Path, rank: int) -> Path | None:
    """Load the newest complete checkpoint, falling back to the previous save."""
    candidates = [checkpoint, checkpoint.with_name(checkpoint.name + ".prev")]
    found = False
    last_error: Exception | None = None
    for candidate in candidates:
        if not candidate.exists():
            continue
        found = True
        try:
            agent.load(candidate, load_replay=(rank == 0))
            if candidate != checkpoint:
                print(json.dumps({
                    "event": "checkpoint_fallback_loaded",
                    "rank": rank,
                    "checkpoint": str(candidate),
                }), flush=True)
            return candidate
        except Exception as error:
            last_error = error
            print(json.dumps({
                "event": "checkpoint_load_failed",
                "rank": rank,
                "checkpoint": str(candidate),
                "error": repr(error),
            }), flush=True)
    if found and last_error is not None:
        raise RuntimeError(f"all checkpoints for {checkpoint} failed to load") from last_error
    return None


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

    alpha_loss = agent.update_temperature(policy.log_prob)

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

    config = load_experiment_config(args.config)
    aor_config = config["aor"]
    target_config = config["target"]
    reward_config = config["reward"]
    curriculum_config = config["curriculum"]
    training_config = config["training"]
    args.catalog = Path(config["catalog"])
    args.min_aor = float(aor_config["min_deg"])
    args.max_aor = float(aor_config["max_deg"])
    args.num_envs = int(config["distributed"]["num_envs_per_gpu"])
    args.powder_batch_size = args.num_envs
    args.powder_count = int(config["powder"]["particle_count"])
    args.duration_hours = float(training_config["duration_hours"])
    args.episode_length_s = float(training_config["episode_length_s"])
    args.checkpoint = Path(training_config["checkpoint"])
    args.best_checkpoint = Path(training_config.get(
        "best_checkpoint",
        args.checkpoint.with_name(args.checkpoint.stem + "_best" + args.checkpoint.suffix),
    ))
    args.log_dir = Path(training_config["log_dir"])
    args.checkpoint_minutes = float(training_config["checkpoint_minutes"])
    args.metrics_interval = int(training_config.get("metrics_interval", 100))
    args.curriculum_threshold = float(curriculum_config["threshold"])
    args.curriculum_window = int(curriculum_config["window"])
    args.curriculum_min_episodes = int(curriculum_config["min_episodes"])
    args.learning_starts = int(training_config["learning_starts"])
    args.batch_size = int(training_config["batch_size"])
    args.updates_per_transition = int(training_config["updates_per_transition"])
    args.seed = int(config["seed"])
    args.history_count = int(aor_config["history_count"])
    args.probe_records = Path(config["probe_records"])
    args.perception_checkpoint = Path(config["perception_checkpoint"])
    args.particle_count_override = int(config["powder"]["particle_count"])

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
    anchor_low_deg = float(curriculum_config["anchor_min_deg"])
    anchor_high_deg = float(curriculum_config["anchor_max_deg"])
    anchor_bin = int(round((anchor_low_deg - args.min_aor) / bin_width))
    if (
        anchor_bin < 0
        or anchor_bin >= len(aor_bins)
        or not math.isclose(aor_edges[anchor_bin], anchor_low_deg, abs_tol=1.0e-6)
        or not math.isclose(aor_edges[anchor_bin + 1], anchor_high_deg, abs_tol=1.0e-6)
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
    final_stage_tasks_since_check = 0
    final_stage_check_count = 0
    best_final_stage_error = float("inf")
    resume_error_history: list[float] = []
    # Checkpoint.training_state is authoritative; standalone progress files are reports.
    curriculum_stage = max(0, min(max_curriculum_stage, curriculum_stage))
    if not math.isfinite(best_final_stage_error) or best_final_stage_error < 0.0:
        best_final_stage_error = float("inf")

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
        # over a complete cycle instead of biasing one side of the range.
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

    def target_seed_for_batch(stage: int, batch_index: int) -> int:
        """Return a reproducible, rank- and batch-specific target RNG seed.

        The environment is rebuilt at every curriculum batch.  Keeping the
        physical seed stable while changing this independent seed prevents
        target ratios from replaying the first batch's samples.
        """
        seed_sequence = np.random.SeedSequence(
            [int(args.seed), int(args.rank), int(stage), int(batch_index), 0x54415247]
        )
        return int(seed_sequence.generate_state(1, dtype=np.uint32)[0])

    resume_cursor = torch.tensor([
        curriculum_stage,
        curriculum_batch_index,
        final_stage_tasks_since_check,
        final_stage_check_count,
    ], dtype=torch.int64, device=device)
    dist.broadcast(resume_cursor, src=0)
    curriculum_stage, curriculum_batch_index, final_stage_tasks_since_check, final_stage_check_count = map(
        int, resume_cursor.tolist()
    )
    best_error_cursor = torch.tensor([best_final_stage_error], dtype=torch.float64, device=device)
    dist.broadcast(best_error_cursor, src=0)
    best_final_stage_error = float(best_error_cursor.item())
    rows = curriculum_batch_rows(curriculum_stage, curriculum_batch_index)
    estimated_loaded_masses_mg = []
    for row in catalog:
        overrides = row.to_env_overrides()
        overrides["particle_count"] = args.particle_count_override
        radius_m = float(overrides["particle_radius"])
        particle_mass_kg = (
            (4.0 / 3.0) * math.pi * radius_m ** 3
            * float(overrides["density"])
            * float(overrides["numerical_mass_scale"])
        )
        estimated_loaded_masses_mg.append(
            particle_mass_kg * float(args.particle_count_override) * 1.0e6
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
        "simulator_particle_count": args.particle_count_override,
        "catalog_particle_count_metadata": sorted({int(row.particle_count) for row in catalog}),
        "catalog_particle_diameter_mm": sorted({float(row.nominal_diameter_mm) for row in catalog}),
        "catalog_density_kg_m3": sorted({float(row.density_kg_m3) for row in catalog}),
        "estimated_loaded_mass_mg_range": [
            min(estimated_loaded_masses_mg), max(estimated_loaded_masses_mg)
        ],
    }), flush=True)

    observation_dim = ratio_observation_dim(
        latent_dim=16, include_logvar=False, include_history_count=True
    )
    if observation_dim != int(config["observation"]["dimension"]):
        raise ValueError(
            "latent observation schema mismatch: "
            f"builder={observation_dim}, config={config['observation']['dimension']}"
        )
    agent = PowderSACAgent(
        make_sac_config(config),
        device=device,
        seed=args.seed,
    )
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"event": "checkpoint_load_started", "rank": args.rank}), flush=True)
    # Only rank 0 owns the global replay buffer. Other ranks load the network
    # state and receive authoritative counters below. A failed/incomplete
    # primary save falls back to the previous atomic checkpoint.
    loaded_checkpoint = _load_checkpoint_with_fallback(agent, args.checkpoint, args.rank)
    if loaded_checkpoint is None and progress_path.exists():
        raise ValueError("run has progress but no resumable checkpoint; use an empty run directory")
    resume_payload = [agent.training_state if args.rank == 0 else None]
    dist.broadcast_object_list(resume_payload, src=0)
    saved_state = resume_payload[0] or {}
    stage_best = StageBest(saved_state.get("stage_best_records"))
    if loaded_checkpoint is not None and not saved_state:
        raise ValueError("training checkpoint has no curriculum state; refusing ambiguous resume")
    if saved_state:
        if saved_state.get("error_basis") != ERROR_BASIS:
            raise ValueError("checkpoint curriculum uses a different error basis")
        curriculum_stage = int(saved_state["curriculum_stage"])
        curriculum_batch_index = int(saved_state["curriculum_batch_index"])
        final_stage_tasks_since_check = int(saved_state["final_stage_tasks_since_check"])
        final_stage_check_count = int(saved_state["final_stage_check_count"])
        best_final_stage_error = float(saved_state["best_final_stage_error"])
        resume_error_history = [float(value) for value in saved_state["curriculum_error_history"]]
        if not 0 <= curriculum_stage <= max_curriculum_stage or curriculum_batch_index < 0:
            raise ValueError("invalid curriculum cursor in checkpoint")
        if len(resume_error_history) > args.curriculum_window or any(
            not math.isfinite(value) or value < 0 for value in resume_error_history
        ):
            raise ValueError("invalid curriculum history in checkpoint")
    rows = curriculum_batch_rows(curriculum_stage, curriculum_batch_index)

    print(json.dumps({"event": "checkpoint_load_complete", "rank": args.rank,
                      "local_environment_steps": agent.environment_steps,
                      "gradient_steps": agent.gradient_steps,
                      "curriculum_stage": curriculum_stage,
                      "curriculum_batch_index": curriculum_batch_index,
                      "error_basis": ERROR_BASIS}), flush=True)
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
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _stop)

    def build_batch(batch_rows):
        cfg = PowderWeighingEnvCfg()
        cfg.scene.num_envs = args.num_envs
        cfg.enable_ground_plane = False
        cfg.auto_prepare_resets = False
        cfg.episode_length_s = args.episode_length_s
        cfg.seed = args.seed
        cfg.target_seed = target_seed_for_batch(
            curriculum_stage, curriculum_batch_index
        )
        apply_task_config(cfg, config)
        overrides = []
        for row in batch_rows:
            item = row.to_env_overrides()
            item["particle_count"] = args.particle_count_override
            overrides.append(item)
        cfg.powder_parameter_overrides_by_env = tuple(overrides)
        batch_env = PowderWeighingDirectEnv(cfg)
        latent_results = [provider.for_powder(row.candidate_key) for row in batch_rows]
        batch_env.set_angle_of_repose_degrees(
            [result.aor_deg for result in latent_results]
        )
        raw, _ = batch_env.reset()
        raw_observations = raw["policy"].detach().cpu().numpy()
        latent_z = np.stack([result.z for result in latent_results]).astype(np.float32)
        history_counts = np.asarray(
            [result.history_count for result in latent_results], dtype=np.int64
        )
        builders = [
            RatioObservationBuilder(history_count=int(count))
            for count in history_counts
        ]
        try:
            batch_observations = validate_observation(np.stack([
                builders[index](
                    raw_observations[index],
                    latent_z[index],
                    history_count=int(history_counts[index]),
                )
                for index in range(args.num_envs)
            ]))
        except ValueError:
            print(json.dumps({
                "event": "reset_observation_validation_failed",
                "rank": args.rank,
                "curriculum_stage": curriculum_stage,
                "curriculum_batch_index": curriculum_batch_index,
                "powder_ids": [row.candidate_key for row in batch_rows],
                "raw_observations": raw_observations.tolist(),
                "target_masses_kg": batch_env.get_target_masses_kg().tolist(),
                "initial_masses_kg": batch_env._reward_initial_mass_kg.detach().cpu().tolist(),
            }), flush=True)
            raise
        return batch_env, latent_z, history_counts, builders, batch_observations

    print(json.dumps({"event": "environment_build_started", "rank": args.rank}), flush=True)
    env, latent_z, history_counts, builders, observations = build_batch(rows)
    print(json.dumps({"event": "environment_build_complete", "rank": args.rank}), flush=True)

    log_path = args.log_dir / f"episodes_rank{args.rank}.jsonl"
    metrics_path = args.log_dir / f"metrics_rank{args.rank}.jsonl"
    transitions_path = args.log_dir / f"transitions_rank{args.rank}.jsonl"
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
    episode_action_counts = np.zeros(args.num_envs, dtype=np.int64)
    session_started_at = dt.datetime.now(dt.timezone.utc).isoformat()
    # Rank 0 keeps the exact latest 200 completions in deterministic gather
    # order, rather than an approximate per-rank quota that fails for 3/6 GPUs.
    curriculum_errors = deque(resume_error_history if args.rank == 0 else [], maxlen=args.curriculum_window)

    def training_state(next_batch_index=None):
        return {
            "error_basis": ERROR_BASIS, "reward_schema": REWARD_SCHEMA,
            "curriculum_stage": curriculum_stage,
            "curriculum_batch_index": curriculum_batch_index if next_batch_index is None else next_batch_index,
            "final_stage_tasks_since_check": final_stage_tasks_since_check,
            "final_stage_check_count": final_stage_check_count,
            "best_final_stage_error": best_final_stage_error,
            "curriculum_error_history": list(curriculum_errors),
            "stage_best_records": stage_best.records,
            "continuation_origin": saved_state.get("continuation_origin"),
            "resume_physics": "restart_incomplete_batch",
        }

    def save_training_checkpoint(path, next_batch_index=None, selection=None):
        agent.training_state = training_state(next_batch_index)
        if selection is not None:
            agent.training_state["best_checkpoint_selection"] = selection
        agent.save(path, include_replay=True)
        if selection is not None:
            import hashlib
            _atomic_write_text(path.with_suffix(".json"), json.dumps({
                "checkpoint": str(path), "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "saved_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "gradient_steps": agent.gradient_steps, "environment_steps": agent.environment_steps,
                "replay_size": len(agent.replay), "alpha": float(agent.alpha.detach().cpu()),
                "selection": selection, "training_state": agent.training_state,
            }, indent=2))

    last_metrics_step = agent.gradient_steps
    reward_window: list[float] = []
    success_window = 0
    overshoot_window = 0
    timeout_window = 0
    with (
        log_path.open("a", encoding="utf-8") as log,
        metrics_path.open("a", encoding="utf-8") as metrics_log,
        transitions_path.open("a", encoding="utf-8") as transition_log,
    ):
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
                # rank whose environments finish early waits here while the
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
                    global_task_count = int(local_stats[1].item())
                    batch_task_count = args.world_size * args.num_envs
                    if (
                        args.rank == 0
                        and curriculum_stage < max_curriculum_stage
                        and local_stats[1].item() >= args.curriculum_min_episodes
                        and global_error < args.curriculum_threshold
                    ):
                        # Save while the progress marker still names the
                        # current stage. A restart between this save and the
                        # stage transition therefore repeats the last batch
                        # instead of skipping an unlocked curriculum stage.
                        save_training_checkpoint(args.checkpoint)
                        stage_checkpoint = args.checkpoint.with_name(
                            f"{args.checkpoint.stem}_stage{curriculum_stage}_completed{args.checkpoint.suffix}"
                        )
                        save_training_checkpoint(stage_checkpoint)
                        metrics_log.write(json.dumps({
                            "event": "curriculum_transition_checkpoint",
                            "rank": args.rank,
                            "curriculum_stage": curriculum_stage,
                            "next_stage": curriculum_stage + 1,
                            "global_relative_error": global_error,
                            "error_basis": ERROR_BASIS,
                            "global_window_tasks": global_task_count,
                            "checkpoint": str(args.checkpoint),
                            "stage_checkpoint": str(stage_checkpoint),
                        }) + "\n")
                        metrics_log.flush()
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
                            "error_basis": ERROR_BASIS,
                            "global_window_tasks": global_task_count,
                        }) + "\n")
                        metrics_log.flush()
                        if curriculum_stage == max_curriculum_stage:
                            final_stage_tasks_since_check = 0
                            final_stage_check_count = 0
                            best_final_stage_error = float("inf")
                    final_state = torch.tensor([
                        float(final_stage_tasks_since_check),
                        float(final_stage_check_count),
                        best_final_stage_error,
                    ], dtype=torch.float64, device=device)
                    dist.broadcast(final_state, src=0)
                    final_stage_tasks_since_check = int(final_state[0].item())
                    final_stage_check_count = int(final_state[1].item())
                    best_final_stage_error = float(final_state[2].item())
                    if args.rank == 0:
                        save_training_checkpoint(args.checkpoint, next_batch_index=curriculum_batch_index + 1)
                    env.close()
                    curriculum_batch_index += 1
                    _atomic_write_text(progress_path, json.dumps(training_state()))
                    rows = curriculum_batch_rows(curriculum_stage, curriculum_batch_index)
                    env, latent_z, history_counts, builders, observations = build_batch(rows)
                    batch_finished.fill(False)
                    episode_action_counts.fill(0)
                    metrics_log.write(json.dumps({
                        "event": "powder_batch_loaded",
                        "rank": args.rank,
                        "curriculum_stage": curriculum_stage,
                        "curriculum_batch_index": curriculum_batch_index,
                        "relative_error_window_mean": global_error,
                        "error_basis": ERROR_BASIS,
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
                    next_raw_observations = next_raw["policy"].detach().cpu().numpy().copy()
                    done = (terminated | truncated).detach().cpu().numpy().astype(bool)
                    terminal_raw = extras.get("terminal_observation")
                    if terminal_raw is None and np.any(done & ~finished_before_step):
                        raise RuntimeError("precision environment omitted terminal observation")
                    if terminal_raw is not None:
                        terminal_values = terminal_raw.detach().cpu().numpy()
                        next_raw_observations[done] = terminal_values[done]
                    next_observations = validate_observation(np.stack([
                        builders[index](
                            next_raw_observations[index], latent_z[index],
                            history_count=int(history_counts[index]),
                        )
                        for index in range(args.num_envs)
                    ]))
                    outcome = extras.get("task_outcome")
                    if outcome is None:
                        raise RuntimeError("precision environment omitted task outcome")
                    active = ~finished_before_step
                    reward_values = rewards.detach().cpu().numpy()
                    episode_action_counts[active] += 1
                    completed_at = dt.datetime.now(dt.timezone.utc).isoformat()
                    for env_id in np.flatnonzero(active):
                        env_id = int(env_id)
                        initial = float(outcome["initial_mass_kg"][env_id])
                        target = float(outcome["target_mass_kg"][env_id])
                        mass_before = float(outcome["mass_before_kg"][env_id])
                        mass_after = float(outcome["mass_on_spoon_kg"][env_id])
                        if not math.isfinite(initial) or initial <= 0:
                            raise RuntimeError("completed action has no valid reset mass")
                        relative_error = float(outcome["error_initial_ratio"][env_id])
                        record = {
                            "session_started_at": session_started_at, "completed_at": completed_at,
                            "rank": args.rank, "env_id": env_id,
                            "curriculum_stage": curriculum_stage,
                            "curriculum_batch_index": curriculum_batch_index,
                            "episode_actions": int(episode_action_counts[env_id]),
                            "powder_id": rows[env_id].candidate_key, "aor_deg": rows[env_id].angle_deg,
                            "initial_mass_kg": initial, "mass_before_kg": mass_before,
                            "mass_on_spoon_kg": mass_after, "target_mass_kg": target,
                            "target_ratio_initial": float(outcome["target_ratio_initial"][env_id]),
                            "mass_change_kg": float(outcome["mass_change_kg"][env_id]),
                            "mass_drop_kg": float(outcome["mass_drop_kg"][env_id]),
                            "mass_increase_anomaly": bool(outcome["mass_increase_anomaly"][env_id]),
                            "action_limit_reached": bool(outcome["action_limit_reached"][env_id]),
                            "requested_action_index_ratio": float(observations[env_id, -1]),
                            "next_requested_action_index_ratio": float(next_observations[env_id, -1]),
                            "relative_error": relative_error, "error_basis": ERROR_BASIS,
                            "error_before": abs(mass_before - target) / initial,
                            "error_after": relative_error,
                            "relative_error_target": abs(mass_after - target) / max(target, 1.0e-12),
                            "success": bool(outcome["success"][env_id]),
                            "overshoot": bool(outcome["overshoot"][env_id]),
                            "timeout": bool(outcome["timeout"][env_id]),
                            "done": bool(done[env_id]),
                            "reward_progress": float(outcome["reward_progress"][env_id]),
                            "reward_terminal": float(outcome["reward_terminal"][env_id]),
                            "reward_step_drop_penalty": float(outcome["reward_step_drop_penalty"][env_id]),
                            "step_drop_ratio": float(outcome["step_drop_ratio"][env_id]),
                            "step_drop_excess_ratio": float(outcome["step_drop_excess_ratio"][env_id]),
                            "reward": float(reward_values[env_id]),
                            "observation_mass_channels": observations[env_id, :3].tolist(),
                            "next_observation_mass_channels": next_observations[env_id, :3].tolist(),
                            "action": actions[env_id].tolist(),
                            "local_environment_steps": agent.environment_steps,
                            "global_environment_steps": global_environment_steps,
                            "gradient_steps": agent.gradient_steps,
                        }
                        if not math.isclose(record["reward"], float(outcome["reward_total"][env_id]), rel_tol=1e-5, abs_tol=1e-6):
                            raise RuntimeError("reward and action outcome snapshots disagree")
                        if record["episode_actions"] != int(outcome["action_count"][env_id]) or record["episode_actions"] > int(config["termination"]["max_actions"]):
                            raise RuntimeError("worker/environment action budget mismatch")
                        if record["mass_increase_anomaly"]:
                            print(json.dumps({"event": "mass_increase_anomaly", "rank": args.rank,
                                              "env_id": env_id, "mass_drop_kg": record["mass_drop_kg"]}), flush=True)
                        transition_log.write(json.dumps(record) + "\n")
                        if done[env_id]:
                            success_window += int(record["success"])
                            overshoot_window += int(record["overshoot"])
                            timeout_window += int(record["timeout"])
                            batch_finished[env_id] = True
                            log.write(json.dumps(record) + "\n")
                    transition_log.flush()
                    log.flush()
                    transition_observations = observations[active].copy()
                    transition_actions = actions[active].copy()
                    transition_rewards = reward_values[active].copy()
                    transition_next_observations = next_observations[active].copy()
                    transition_done = done[active].copy()
                    transition_errors = np.asarray(outcome["error_initial_ratio"], dtype=np.float64)[active].copy()
                    observations = next_observations

                transition_payload = (
                    transition_observations,
                    transition_actions,
                    transition_rewards,
                    transition_next_observations,
                    transition_done,
                    transition_errors,
                ) if not local_batch_done else (
                    np.empty((0, observation_dim), dtype=np.float32),
                    np.empty((0, 3), dtype=np.float32),
                    np.empty((0,), dtype=np.float32),
                    np.empty((0, observation_dim), dtype=np.float32),
                    np.empty((0,), dtype=bool),
                    np.empty((0,), dtype=np.float64),
                )
                gathered = _gather_transitions(
                    dist, args.rank, args.world_size, transition_payload
                )
                new_transition_count = 0
                pending_stage_best = None
                if args.rank == 0:
                    for local_obs, local_actions, local_rewards, local_next, local_done, local_errors in gathered:
                        if len(local_obs) == 0:
                            continue
                        agent.replay.add_batch(
                            local_obs, local_actions, local_rewards, local_next, local_done
                        )
                        agent.environment_steps += int(len(local_obs))
                        new_transition_count += int(len(local_obs))
                        reward_window.extend(float(value) for value in local_rewards)
                        # Use the frozen physical outcome, identical to the
                        # per-episode logs, rather than a rounded observation difference.
                        for episode_error in local_errors[local_done]:
                            curriculum_errors.append(float(episode_error))
                            selected = stage_best.observe(
                                curriculum_stage, curriculum_errors, args.curriculum_window,
                                float(config["target"]["success_tolerance"]),
                            )
                            if selected is not None:
                                pending_stage_best = selected
                            if curriculum_stage != max_curriculum_stage:
                                continue
                            final_stage_tasks_since_check += 1
                            if final_stage_tasks_since_check < args.curriculum_window:
                                continue
                            final_stage_tasks_since_check -= args.curriculum_window
                            final_stage_check_count += 1
                            window_error = float(sum(curriculum_errors) / len(curriculum_errors))
                            is_new_best = window_error < best_final_stage_error
                            if is_new_best:
                                best_final_stage_error = window_error
                                save_training_checkpoint(args.best_checkpoint)
                            metrics_log.write(json.dumps({
                                "event": "final_stage_error_check", "rank": args.rank,
                                "curriculum_stage": curriculum_stage, "error_basis": ERROR_BASIS,
                                "global_relative_error": window_error,
                                "global_window_tasks": len(curriculum_errors),
                                "tasks_since_previous_check": args.curriculum_window,
                                "best_final_stage_error": best_final_stage_error,
                                "best_checkpoint_saved": is_new_best,
                                "best_checkpoint": str(args.best_checkpoint),
                                "final_stage_check_count": final_stage_check_count,
                                "global_environment_steps": agent.environment_steps,
                            }) + "\n")
                            metrics_log.flush()
                # Save only after all ranks' transitions have entered replay,
                # and before gradient updates change the policy being selected.
                if args.rank == 0 and pending_stage_best is not None:
                    best_path = args.checkpoint.with_name(
                        f"{args.checkpoint.stem}_stage{curriculum_stage}_best.pt"
                    )
                    save_training_checkpoint(best_path, selection=pending_stage_best)
                    metrics_log.write(json.dumps({
                        "event": "stage_best_checkpoint_saved", "rank": 0,
                        "curriculum_stage": curriculum_stage, "checkpoint": str(best_path),
                        "gradient_steps": agent.gradient_steps, "global_environment_steps": agent.environment_steps,
                        "mean_error": pending_stage_best["mean_error"],
                        "window_tasks": pending_stage_best["window_tasks"],
                    }) + "\n")
                    metrics_log.flush()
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
                        save_training_checkpoint(args.checkpoint)
                        _atomic_write_text(progress_path, json.dumps(training_state()))
                    next_checkpoint = time.monotonic() + max(1.0, args.checkpoint_minutes * 60.0)
        except BaseException as error:
            print(json.dumps({
                "event": "worker_exception",
                "rank": args.rank,
                "exception_type": type(error).__name__,
                "exception": repr(error),
            }), flush=True)
            traceback.print_exc()
            raise
        finally:
            if args.rank == 0:
                # The central learner checkpoint includes the single global
                # replay buffer so a resumed run can continue learning.
                save_training_checkpoint(args.checkpoint)
            _atomic_write_text(progress_path, json.dumps(training_state()))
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


_main_exception: Exception | None = None
try:
    main()
except Exception as error:
    # Isaac Kit shutdown can otherwise replace a Python exception with a
    # successful process exit.  Preserve a non-zero worker status so the
    # launcher and the other distributed ranks do not mistake a failed worker
    # for a clean completion.
    _main_exception = error
    print(json.dumps({
        "event": "worker_fatal_exception", "rank": args.rank,
        "exception_type": type(error).__name__, "exception": repr(error),
    }), flush=True)
    traceback.print_exc()
finally:
    simulation_app.close()
if _main_exception is not None:
    raise SystemExit(1) from _main_exception
