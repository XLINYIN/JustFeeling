"""One synchronized four-GPU trainer for the perception models.

The response model is trained first with data-parallel gradient averaging.
After that stage, ContextEncoder and ResponseDecoder are frozen and the
active ProbePolicy is trained against the response-variance information gain
objective.  This script does not launch Isaac; it consumes endpoint JSONL
records produced by ``run_endpoint_probes.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from context_encoder import EndpointContextModel, kl_standard_normal
from endpoint_protocol import (
    INCLINE_SPEED_NORMALIZED,
    ProbeHistory,
    parse_probe,
)
from perception_agent import ProbePolicy


_AOR_EDGES = (15.0, 20.0, 25.0, 30.0, 35.0)


def _load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise ValueError(f"no endpoint records found in {path}")
    return rows


def _aor_stratum(angle: float) -> int:
    for index in range(len(_AOR_EDGES) - 1):
        lower, upper = _AOR_EDGES[index:index + 2]
        if lower <= angle < upper or (index == len(_AOR_EDGES) - 2 and angle <= upper):
            return index
    raise ValueError(f"AoR {angle} is outside the supported 15-35 degree bins")


def _split_rows_stratified(
    rows: list[dict], test_fraction: float, seed: int
) -> tuple[list[dict], list[dict], dict[str, dict[str, int]]]:
    """Split complete powder candidates into balanced 5-degree AoR strata."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("--test-fraction must be between 0 and 1")
    groups: dict[str, list[dict]] = {}
    for index, row in enumerate(rows):
        powder_id = str(row.get("powder_id", f"row_{index}"))
        groups.setdefault(powder_id, []).append(row)
    strata: list[list[list[dict]]] = [[] for _ in range(len(_AOR_EDGES) - 1)]
    for powder_id, group in groups.items():
        if "aor_deg" not in group[0]:
            raise ValueError(f"missing aor_deg for powder candidate {powder_id}")
        strata[_aor_stratum(float(group[0]["aor_deg"]))].append(group)

    rng = random.Random(seed)
    train_rows: list[dict] = []
    test_rows: list[dict] = []
    summary: dict[str, dict[str, int]] = {}
    for index, bucket in enumerate(strata):
        if len(bucket) < 2:
            raise ValueError(
                f"AoR bin {int(_AOR_EDGES[index])}-{int(_AOR_EDGES[index + 1])} "
                "needs at least two powder candidates for train/test split"
            )
        rng.shuffle(bucket)
        test_count = min(len(bucket) - 1, max(1, int(round(len(bucket) * test_fraction))))
        test_groups = bucket[:test_count]
        train_groups = bucket[test_count:]
        test_rows.extend(row for group in test_groups for row in group)
        train_rows.extend(row for group in train_groups for row in group)
        label = f"{int(_AOR_EDGES[index])}-{int(_AOR_EDGES[index + 1])}"
        summary[label] = {
            "train_powders": len(train_groups),
            "test_powders": len(test_groups),
            "train_records": sum(len(group) for group in train_groups),
            "test_records": sum(len(group) for group in test_groups),
        }
    rng.shuffle(train_rows)
    rng.shuffle(test_rows)
    return train_rows, test_rows, summary


def _action_features(probe) -> np.ndarray:
    one_hot = np.zeros(2, dtype=np.float32)
    one_hot[int(probe.kind)] = 1.0
    return np.concatenate((
        one_hot,
        np.asarray([probe.amplitude, probe.speed], dtype=np.float32),
    ))


def _valid_row_probes(row: dict) -> list:
    """Parse only endpoint measurements approved by the collector.

    Invalid probes are retained in the JSONL for diagnostics, but they must
    not become response-model targets or context history entries.
    """
    probes = []
    for index, item in enumerate(row.get("probes", [])):
        probe = parse_probe(item, index)
        if not probe.valid:
            continue
        ratio = probe.retention_ratio
        if (
            not np.isfinite(ratio)
            or ratio < 0.0
            or ratio > 1.001
            or not np.isfinite(probe.speed)
            or not 0.0 <= probe.speed <= 1.0
        ):
            continue
        probes.append(probe)
    return probes


def _parse_histories(rows: list[dict]) -> list[ProbeHistory]:
    histories = []
    for row in rows:
        probes = _valid_row_probes(row)
        if probes:
            histories.append(ProbeHistory(probes))
    if not histories:
        raise ValueError("endpoint records contain no valid probe histories")
    return histories


def _response_batch(
    rows: list[dict], batch_size: int, rng: random.Random
):
    examples = []
    for row in rows:
        probes = _valid_row_probes(row)
        if len(probes) < 2:
            continue
        target_index = rng.randrange(len(probes))
        context_indices = [
            index for index in range(len(probes)) if index != target_index
        ]
        context_size = rng.randint(1, len(context_indices))
        context_indices = rng.sample(context_indices, context_size)
        rng.shuffle(context_indices)
        context = ProbeHistory(
            [probes[index] for index in context_indices]
        ).features()
        mask = np.ones(len(context), dtype=np.float32)
        examples.append(
            (
                context,
                mask,
                _action_features(probes[target_index]),
                probes[target_index].retention_ratio,
            )
        )
    if not examples:
        raise ValueError("no response-model examples could be built")

    examples = [examples[rng.randrange(len(examples))] for _ in range(batch_size)]
    max_len = max(len(item[0]) for item in examples)
    probes = np.zeros(
        (batch_size, max_len, ProbeHistory.FEATURE_DIM), dtype=np.float32
    )
    masks = np.zeros((batch_size, max_len), dtype=np.bool_)
    actions = np.zeros((batch_size, 4), dtype=np.float32)
    targets = np.zeros(batch_size, dtype=np.float32)
    for i, (prefix, mask, action, target) in enumerate(examples):
        probes[i, : len(prefix)] = prefix
        masks[i, : len(mask)] = mask.astype(bool)
        actions[i] = action
        targets[i] = target
    return tuple(torch.from_numpy(value) for value in (probes, masks, actions, targets))


def _history_batch(
    histories: list[ProbeHistory], batch_size: int, rng: random.Random
):
    selected = [histories[rng.randrange(len(histories))] for _ in range(batch_size)]
    context_rows = []
    for history in selected:
        features = history.features()
        context_size = rng.randint(1, len(features))
        indices = rng.sample(range(len(features)), context_size)
        rng.shuffle(indices)
        context_rows.append(features[indices])
    max_len = max(len(rows) for rows in context_rows)
    features = np.zeros(
        (batch_size, max_len, ProbeHistory.FEATURE_DIM), dtype=np.float32
    )
    masks = np.zeros((batch_size, max_len), dtype=np.bool_)
    for i, rows in enumerate(context_rows):
        features[i, : len(rows)] = rows
        masks[i, : len(rows)] = True
    return torch.from_numpy(features), torch.from_numpy(masks)


def _evaluate_response_loss(
    model: EndpointContextModel,
    rows: list[dict],
    batch_size: int,
    device: torch.device,
    rng: random.Random,
    latent_samples: int,
) -> float:
    """Estimate held-out response loss without updating the model."""
    if not rows:
        return float("nan")
    batches = max(1, min(10, math.ceil(len(rows) / max(1, batch_size))))
    losses = []
    with torch.no_grad():
        for _ in range(batches):
            probes, masks, actions, targets = _response_batch(
                rows, min(batch_size, len(rows)), rng
            )
            probes = probes.to(device)
            masks = masks.to(device)
            actions = actions.to(device)
            targets = targets.to(device)
            mu, logvar = model.encoder(probes, masks)
            sampled_losses = []
            for _ in range(latent_samples):
                latent = model.sample_latent(mu, logvar)
                prediction = model.decoder(latent, actions)
                sampled_losses.append(F.smooth_l1_loss(prediction, targets))
            losses.append(float(torch.stack(sampled_losses).mean().cpu()))
    return float(np.mean(losses))


def _average_gradients(module: torch.nn.Module) -> None:
    for parameter in module.parameters():
        if parameter.grad is not None:
            dist.all_reduce(parameter.grad, op=dist.ReduceOp.SUM)
            parameter.grad.div_(float(dist.get_world_size()))


def _broadcast_module(module: torch.nn.Module) -> None:
    for value in module.state_dict().values():
        dist.broadcast(value, src=0)


def _cpu_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


def _cpu_nested(value):
    """Move optimizer/checkpoint containers to CPU before serialization."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu_nested(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_nested(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_nested(item) for item in value)
    return value


def _save_rank0_checkpoint(
    path: Path,
    payload: dict | None,
    rank: int,
    world_size: int,
) -> None:
    """Atomically save one shared checkpoint, then release all ranks."""
    if rank == 0:
        temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
        torch.save(payload, temporary)
        os.replace(temporary, path)
    if world_size > 1:
        dist.barrier()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs-response", type=int, default=80)
    parser.add_argument("--epochs-policy", type=int, default=60)
    parser.add_argument("--steps-per-epoch", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=8)
    parser.add_argument(
        "--response-latent-samples",
        type=int,
        default=4,
        help="number of reparameterized z samples per response batch",
    )
    parser.add_argument("--beta-kl", type=float, default=1.0e-3)
    parser.add_argument("--probe-cost", type=float, default=0.02)
    parser.add_argument("--latent-samples", type=int, default=16)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260923)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume from response_latest.pt or policy_latest.pt in output-dir",
    )
    parser.add_argument(
        "--checkpoint-every-epochs",
        type=int,
        default=1,
        help="save the active stage checkpoint every N epochs",
    )
    args = parser.parse_args()

    if not 1 <= args.world_size <= 4:
        raise ValueError("--world-size must be between 1 and 4")
    if not 0 <= args.rank < args.world_size:
        raise ValueError("--rank must be in [0, world_size)")
    if args.world_size > 1 and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for multi-GPU perception training")
    if not args.input.is_file():
        raise FileNotFoundError(f"endpoint record file not found: {args.input}")
    if args.response_latent_samples < 1:
        raise ValueError("--response-latent-samples must be positive")
    if args.checkpoint_every_epochs < 1:
        raise ValueError("--checkpoint-every-epochs must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    response_latest = args.output_dir / "response_latest.pt"
    policy_latest = args.output_dir / "policy_latest.pt"
    context_checkpoint = args.output_dir / "context_encoder.pt"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.manual_seed(args.seed + args.rank)
    np.random.seed(args.seed + args.rank)
    rng = random.Random(args.seed + args.rank)

    rows = _load_rows(args.input)
    train_rows, test_rows, split_summary = _split_rows_stratified(
        rows, args.test_fraction, args.seed
    )
    histories = _parse_histories(train_rows)
    model = EndpointContextModel(latent_dim=args.latent_dim).to(device)
    response_optimizer = torch.optim.AdamW(
        model.parameters(), lr=3.0e-4, weight_decay=1.0e-5
    )

    response_start_epoch = 0
    response_loss = float("nan")
    policy_resume_payload = None
    if args.resume:
        if policy_latest.is_file():
            policy_resume_payload = torch.load(
                policy_latest, map_location=device, weights_only=False
            )
            if policy_resume_payload.get("stage") != "policy":
                raise ValueError(f"invalid policy checkpoint: {policy_latest}")
            model.load_state_dict(policy_resume_payload["context_model"])
            response_start_epoch = args.epochs_response
            response_loss = float(policy_resume_payload.get("response_loss", "nan"))
        elif response_latest.is_file():
            response_payload = torch.load(
                response_latest, map_location=device, weights_only=False
            )
            if response_payload.get("stage") != "response":
                raise ValueError(f"invalid response checkpoint: {response_latest}")
            model.load_state_dict(response_payload["model"])
            response_optimizer.load_state_dict(response_payload["optimizer"])
            response_start_epoch = int(response_payload["completed_epoch"])
            response_loss = float(response_payload.get("loss", "nan"))
        elif context_checkpoint.is_file():
            context_payload = torch.load(
                context_checkpoint, map_location=device, weights_only=False
            )
            model.load_state_dict(context_payload["model"])
            response_start_epoch = args.epochs_response
            response_loss = float(context_payload.get("loss", "nan"))
        if args.rank == 0:
            print(
                json.dumps(
                    {
                        "event": "perception_resume",
                        "response_start_epoch": response_start_epoch,
                        "policy_checkpoint": bool(policy_resume_payload),
                    }
                ),
                flush=True,
            )

    if args.world_size > 1:
        dist.init_process_group(
            backend="nccl", init_method="env://", rank=args.rank,
            world_size=args.world_size,
        )
        _broadcast_module(model)

    if args.rank == 0:
        print(
            json.dumps(
                {
                    "event": "perception_response_stage_start",
                    "world_size": args.world_size,
                    "device": str(device),
                    "records": len(rows),
                    "train_records": len(train_rows),
                    "test_records": len(test_rows),
                    "aor_split": split_summary,
                    "histories": len(histories),
                    "latent_dim": args.latent_dim,
                    "epochs": args.epochs_response,
                    "steps_per_epoch": args.steps_per_epoch,
                    "response_latent_samples": args.response_latent_samples,
                }
            ),
            flush=True,
        )

    model.train()
    for epoch in range(response_start_epoch, args.epochs_response):
        losses = []
        for _ in range(args.steps_per_epoch):
            probes, masks, actions, targets = _response_batch(
                train_rows, args.batch_size, rng
            )
            probes = probes.to(device)
            masks = masks.to(device)
            actions = actions.to(device)
            targets = targets.to(device)
            mu, logvar = model.encoder(probes, masks)
            sampled_losses = []
            for _ in range(args.response_latent_samples):
                latent = model.sample_latent(mu, logvar)
                prediction = model.decoder(latent, actions)
                sampled_losses.append(F.smooth_l1_loss(prediction, targets))
            loss_response = torch.stack(sampled_losses).mean()
            loss = loss_response + args.beta_kl * kl_standard_normal(mu, logvar)
            response_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.world_size > 1:
                _average_gradients(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            response_optimizer.step()
            losses.append(float(loss.detach().cpu()))
        response_loss = float(np.mean(losses))
        if args.rank == 0 and ((epoch + 1) % 10 == 0 or epoch == 0):
            print(
                json.dumps(
                    {
                        "stage": "response",
                        "epoch": epoch + 1,
                        "loss": response_loss,
                    }
                ),
                flush=True,
            )
        if (
            (epoch + 1) % args.checkpoint_every_epochs == 0
            or epoch + 1 == args.epochs_response
        ):
            response_payload = None
            if args.rank == 0:
                response_payload = {
                    "stage": "response",
                    "completed_epoch": epoch + 1,
                    "model": _cpu_state_dict(model),
                    "optimizer": _cpu_nested(response_optimizer.state_dict()),
                    "latent_dim": args.latent_dim,
                    "feature_dim": ProbeHistory.FEATURE_DIM,
                    "encoder_type": "deepsets_masked_mean",
                    "loss": response_loss,
                    "response_latent_samples": args.response_latent_samples,
                }
            _save_rank0_checkpoint(
                response_latest, response_payload, args.rank, args.world_size
            )

    if args.world_size > 1:
        dist.barrier()
        _broadcast_module(model)

    model.eval()
    test_loss = _evaluate_response_loss(
        model,
        test_rows,
        args.batch_size,
        device,
        random.Random(args.seed + 100003 + args.rank),
        args.response_latent_samples,
    )
    if args.world_size > 1:
        metric = torch.tensor(
            0.0 if math.isnan(test_loss) else test_loss,
            device=device,
            dtype=torch.float32,
        )
        dist.all_reduce(metric, op=dist.ReduceOp.SUM)
        test_loss = float((metric / float(dist.get_world_size())).cpu())
    if args.rank == 0:
        print(json.dumps({"stage": "response_test", "loss": test_loss}), flush=True)

    if args.rank == 0:
        with (args.output_dir / "split.json").open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "test_fraction": args.test_fraction,
                    "train_records": len(train_rows),
                    "test_records": len(test_rows),
                    "aor_split": split_summary,
                },
                handle,
                ensure_ascii=False,
                indent=2,
            )
        torch.save(
            {
                "model": _cpu_state_dict(model),
                "latent_dim": args.latent_dim,
                "feature_dim": ProbeHistory.FEATURE_DIM,
                "encoder_type": "deepsets_masked_mean",
                "loss": response_loss,
                "test_loss": test_loss,
                "test_fraction": args.test_fraction,
                "response_latent_samples": args.response_latent_samples,
            },
            args.output_dir / "context_encoder.pt",
        )
    if args.world_size > 1:
        dist.barrier()

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    policy = ProbePolicy(args.latent_dim).to(device)
    policy_optimizer = torch.optim.Adam(policy.parameters(), lr=3.0e-4)
    policy_start_epoch = 0
    if policy_resume_payload is not None:
        policy.load_state_dict(policy_resume_payload["policy"])
        policy_optimizer.load_state_dict(policy_resume_payload["optimizer"])
        policy_start_epoch = int(policy_resume_payload["completed_epoch"])
    if args.world_size > 1:
        _broadcast_module(policy)

    if args.rank == 0:
        print(
            json.dumps(
                {
                    "event": "perception_policy_stage_start",
                    "probe_cost": args.probe_cost,
                    "latent_samples": args.latent_samples,
                    "epochs": args.epochs_policy,
                }
            ),
            flush=True,
        )

    for epoch in range(policy_start_epoch, args.epochs_policy):
        utilities = []
        for _ in range(args.steps_per_epoch):
            probes, masks = _history_batch(histories, args.batch_size, rng)
            probes = probes.to(device)
            masks = masks.to(device)
            with torch.no_grad():
                mu, logvar = model.encoder(probes, masks)
            logits, amplitude, speed = policy(mu, logvar)
            action_type = F.gumbel_softmax(logits, tau=0.5, hard=False)
            effective_speed = (
                action_type[:, 0] * INCLINE_SPEED_NORMALIZED
                + action_type[:, 1] * speed
            )
            action = torch.cat(
                (action_type, amplitude.unsqueeze(-1), effective_speed.unsqueeze(-1)),
                dim=-1,
            )
            sample_shape = (args.latent_samples, -1, -1)
            latent_samples = model.sample_latent(
                mu.unsqueeze(0).expand(*sample_shape),
                logvar.unsqueeze(0).expand(*sample_shape),
            )
            predicted = model.decoder(
                latent_samples,
                action.unsqueeze(0).expand(args.latent_samples, -1, -1),
            )
            utility = predicted.var(dim=0, unbiased=False) - args.probe_cost
            loss = -utility.mean()
            policy_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if args.world_size > 1:
                _average_gradients(policy)
            policy_optimizer.step()
            utilities.append(float(utility.detach().mean().cpu()))
        utility_mean = float(np.mean(utilities))
        if args.rank == 0 and ((epoch + 1) % 10 == 0 or epoch == 0):
            print(
                json.dumps(
                    {
                        "stage": "policy",
                        "epoch": epoch + 1,
                        "utility": utility_mean,
                    }
                ),
                flush=True,
            )
        if (
            (epoch + 1) % args.checkpoint_every_epochs == 0
            or epoch + 1 == args.epochs_policy
        ):
            policy_payload = None
            if args.rank == 0:
                policy_payload = {
                    "stage": "policy",
                    "completed_epoch": epoch + 1,
                    "context_model": _cpu_state_dict(model),
                    "policy": _cpu_state_dict(policy),
                    "optimizer": _cpu_nested(policy_optimizer.state_dict()),
                    "latent_dim": args.latent_dim,
                    "feature_dim": ProbeHistory.FEATURE_DIM,
                    "encoder_type": "deepsets_masked_mean",
                    "response_loss": response_loss,
                    "utility": utility_mean,
                    "latent_samples": args.latent_samples,
                }
            _save_rank0_checkpoint(
                policy_latest, policy_payload, args.rank, args.world_size
            )

    if args.world_size > 1:
        dist.barrier()
        _broadcast_module(policy)
    if args.rank == 0:
        torch.save(
            {
                "policy": _cpu_state_dict(policy),
                "latent_dim": args.latent_dim,
                "feature_dim": ProbeHistory.FEATURE_DIM,
                "encoder_type": "deepsets_masked_mean",
                "completed_epoch": args.epochs_policy,
            },
            args.output_dir / "perception_policy.pt",
        )
        print(
            json.dumps(
                {
                    "event": "perception_training_complete",
                    "output_dir": str(args.output_dir),
                    "context_checkpoint": str(args.output_dir / "context_encoder.pt"),
                    "policy_checkpoint": str(args.output_dir / "perception_policy.pt"),
                }
            ),
            flush=True,
        )

    if args.world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
