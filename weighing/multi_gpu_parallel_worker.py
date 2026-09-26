"""One shared SAC learner with four Isaac Lab data-parallel workers.

Each process owns one CUDA/PhysX context and ``--num-envs`` environments.
After every local replay update, actor, critic and entropy gradients are
averaged with ``torch.distributed``.  The result is one synchronized policy,
while replay storage remains local to each GPU.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path
import signal
import sys
import time

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "weighing"))
from powder_catalog import load_catalog, stratified_select_catalog
from perception_adapter import EpisodeLatentProvider, zero_latents
from ratio_observation import RatioObservationBuilder, ratio_observation_dim
from sac_agent import PowderSACAgent, SACConfig


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--rank", type=int, required=True)
parser.add_argument("--world-size", type=int, default=4)
parser.add_argument("--num-envs", type=int, default=4)
parser.add_argument("--catalog", type=Path, default=ROOT / "aor_training_d0p6mm_15_35deg.xlsx")
parser.add_argument("--min-aor", type=float, default=15.0)
parser.add_argument("--max-aor", type=float, default=35.0)
parser.add_argument("--powder-count", type=int, default=16,
                    help="representative rows across the AoR range")
parser.add_argument("--duration-hours", type=float, default=48.0)
parser.add_argument("--checkpoint", type=Path, default=Path("data/260010243/4gpu_parallel_shake15_ls400/checkpoints/sac_shared.pt"))
parser.add_argument("--log-dir", type=Path, default=Path("data/260010243/4gpu_parallel_shake15_ls400/logs"))
parser.add_argument("--probe-records", type=Path, default=None)
parser.add_argument("--perception-checkpoint", type=Path,
                    default=ROOT / "perception" / "checkpoints" / "behavioral_latent_seed41_best.pt")
parser.add_argument("--history-count", type=int, default=5)
parser.add_argument("--no-perception", action="store_true",
                    help="explicit no-latent ablation")
parser.add_argument("--latent-dim", type=int, default=8)
parser.add_argument("--checkpoint-minutes", type=float, default=10.0)
parser.add_argument("--learning-starts", type=int, default=400)
parser.add_argument("--batch-size", type=int, default=256)
parser.add_argument("--seed", type=int, default=20260922)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


def _broadcast_module(module, dist) -> None:
    for value in module.state_dict().values():
        dist.broadcast(value, src=0)


def _average_gradients(module, dist, world_size: int) -> None:
    for parameter in module.parameters():
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
            parameter.grad.div_(float(world_size))


def _distributed_update(agent, dist, world_size: int) -> dict[str, float]:
    """Perform one SAC update with data-parallel gradient averaging."""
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
    _average_gradients(agent.critic, dist, world_size)
    agent.critic_optimizer.step()

    policy = agent.actor.sample(observations)
    policy_q1, policy_q2 = agent.critic(observations, policy.action)
    policy_q = torch.minimum(policy_q1, policy_q2)
    actor_loss = (agent.alpha.detach() * policy.log_prob - policy_q).mean()
    agent.actor_optimizer.zero_grad(set_to_none=True)
    actor_loss.backward()
    _average_gradients(agent.actor, dist, world_size)
    agent.actor_optimizer.step()

    alpha_loss = -(agent.log_alpha * (policy.log_prob.detach() + agent.config.target_entropy)).mean()
    agent.alpha_optimizer.zero_grad(set_to_none=True)
    alpha_loss.backward()
    dist.all_reduce(agent.log_alpha.grad, op=dist.ReduceOp.SUM)
    agent.log_alpha.grad.div_(float(world_size))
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


def main() -> None:
    import numpy as np
    import torch
    import torch.distributed as dist
    from weighing.task_environment import PowderWeighingTaskEnv as PowderWeighingDirectEnv
    from weighing.task_environment import PowderWeighingTaskEnvCfg as PowderWeighingEnvCfg

    if args.rank < 0 or args.rank >= args.world_size:
        raise ValueError("rank must be in [0, world_size)")
    if args.num_envs <= 0:
        raise ValueError("--num-envs must be positive")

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
    catalog = stratified_select_catalog(
        catalog, args.powder_count, min_aor_deg=args.min_aor,
        max_aor_deg=args.max_aor, seed=args.seed,
    )
    shard = catalog[args.rank :: args.world_size]
    if not shard:
        shard = [catalog[args.rank % len(catalog)]]
    rows = [shard[i % len(shard)] for i in range(args.num_envs)]
    print(json.dumps({
        "event": "catalog_selection",
        "rank": args.rank,
        "endpoint_backed_catalog_rows": endpoint_backed_catalog_rows,
        "selected_rows": len(catalog),
        "worker_aor_deg": [round(row.angle_deg, 6) for row in rows],
        "worker_powder_ids": [row.candidate_key for row in rows],
    }), flush=True)

    cfg = PowderWeighingEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.enable_ground_plane = False
    cfg.auto_prepare_resets = True
    cfg.powder_parameter_overrides_by_env = tuple(row.to_env_overrides() for row in rows)
    env = PowderWeighingDirectEnv(cfg)
    observation_dim = 7 if provider is None else ratio_observation_dim(args.latent_dim, True, True)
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
    if args.checkpoint.exists():
        agent.load(args.checkpoint, load_replay=False)

    _broadcast_module(agent.scaler, dist)
    _broadcast_module(agent.actor, dist)
    _broadcast_module(agent.critic, dist)
    _broadcast_module(agent.target_critic, dist)
    dist.broadcast(agent.log_alpha.data, src=0)
    dist.barrier()

    stop_requested = False

    def _stop(_signal, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    if provider is None:
        latent_mu, latent_logvar, history_counts = zero_latents(args.num_envs, 0)
    else:
        latent_mu, latent_logvar, history_counts = provider.batch(
            [row.candidate_key for row in rows]
        )
    raw, _ = env.reset()
    legacy = raw["policy"].detach().cpu().numpy()
    if provider is None:
        builders = [RatioObservationBuilder(float(legacy[i, 0]), 0, False, False)
                    for i in range(args.num_envs)]
    else:
        builders = [RatioObservationBuilder(float(legacy[i, 0]), args.latent_dim, True, True,
                                             history_count=int(history_counts[i]))
                    for i in range(args.num_envs)]
    observations = np.stack([
        builders[i](legacy[i], latent_mu[i], latent_logvar[i], int(history_counts[i]))
        if provider is not None else builders[i](legacy[i], latent_mu[i])
        for i in range(args.num_envs)
    ])

    log_path = args.log_dir / f"episodes_rank{args.rank}.jsonl"
    # Use one wall-clock deadline for all ranks so one process cannot leave the
    # next collective while another rank is still stepping its environment.
    start_clock = torch.zeros(1, dtype=torch.float64, device=device)
    if args.rank == 0:
        start_clock[0] = time.monotonic()
    dist.broadcast(start_clock, src=0)
    deadline = float(start_clock.item()) + max(0.01, args.duration_hours * 3600.0)
    next_checkpoint = time.monotonic() + max(1.0, args.checkpoint_minutes * 60.0)
    with log_path.open("a", encoding="utf-8") as log:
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

                actions = agent.act(observations)
                action_tensor = torch.as_tensor(actions, dtype=torch.float32, device=env.device)
                next_raw, rewards, terminated, truncated, extras = env.step(action_tensor)
                next_legacy = next_raw["policy"].detach().cpu().numpy()
                done = (terminated | truncated).detach().cpu().numpy().astype(bool)
                next_observations = np.stack([
                    builders[i](next_legacy[i], latent_mu[i], latent_logvar[i], int(history_counts[i]))
                    if provider is not None else builders[i](next_legacy[i], latent_mu[i])
                    for i in range(args.num_envs)
                ])
                agent.replay.add_batch(observations, actions, rewards.detach().cpu().numpy(), next_observations, done)
                agent.environment_steps += args.num_envs

                ready_flag = torch.tensor(int(agent.ready_to_update()), device=device)
                dist.all_reduce(ready_flag, op=dist.ReduceOp.MIN)
                if bool(ready_flag.item()):
                    _distributed_update(agent, dist, args.world_size)

                outcome = extras.get("task_outcome")
                if outcome is not None:
                    for env_id in range(args.num_envs):
                        if not done[env_id]:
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
                            "global_environment_steps": agent.environment_steps * args.world_size,
                            "gradient_steps": agent.gradient_steps,
                        }
                        log.write(json.dumps(record) + "\n")
                        log.flush()

                for i in np.flatnonzero(done):
                    if provider is None:
                        builders[i] = RatioObservationBuilder(float(next_legacy[i, 0]), 0, False, False)
                    else:
                        builders[i] = RatioObservationBuilder(
                            float(next_legacy[i, 0]), args.latent_dim, True, True,
                            history_count=int(history_counts[i])
                        )
                observations = next_observations

                if args.rank == 0 and time.monotonic() >= next_checkpoint:
                    agent.save(args.checkpoint, include_replay=False)
                    next_checkpoint = time.monotonic() + max(1.0, args.checkpoint_minutes * 60.0)
        finally:
            if args.rank == 0:
                agent.save(args.checkpoint, include_replay=False)
            print(json.dumps({
                "rank": args.rank,
                "world_size": args.world_size,
                "num_envs": args.num_envs,
                "checkpoint": str(args.checkpoint),
                "local_environment_steps": agent.environment_steps,
                "global_environment_steps": agent.environment_steps * args.world_size,
                "gradient_steps": agent.gradient_steps,
                "stop_requested": stop_requested,
            }), flush=True)
            env.close()
            dist.destroy_process_group()


try:
    main()
finally:
    simulation_app.close()
