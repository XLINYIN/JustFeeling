"""Train a deterministic 16-D powder latent from endpoint histories.

Each powder contributes five independently sampled unordered context sets. Each
set contains a uniformly sampled integer number of valid endpoint records in
the inclusive range 6--12. All views share the continuous AoR target and are
tied with a pairwise latent consistency loss.
The split is by powder ID, so no endpoint from a test powder can enter
training.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Iterable

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aor_latent import AoRLatentEncoder


FEATURE_DIM = 5
MIN_AOR = 15.0
MAX_AOR = 50.0
# Five independently sampled unordered context subsets are used for each
# powder. Each subset samples without replacement within that subset; overlap
# between different subsets is allowed and is useful for consistency training.
NUM_VIEWS = 5
MIN_CONTEXT = 6
MAX_CONTEXT = 12
SPEED_MIN = 0.10
SPEED_MAX = 0.25
INCLINE_SPEED = 0.15


@dataclass(frozen=True)
class PowderRow:
    powder_id: str
    aor_deg: float
    features: np.ndarray


def _kind_index(value: object) -> int:
    if isinstance(value, str):
        name = value.strip().lower()
        if name in {"incline", "tilt", "0"}:
            return 0
        if name in {"shake", "1"}:
            return 1
    index = int(value)
    if index not in (0, 1):
        raise ValueError(f"unsupported endpoint action kind: {value!r}")
    return index


def _normalized_speed(item: dict, kind: int) -> float:
    if "speed" in item:
        speed = float(item["speed"])
    elif "speed_factor" in item:
        speed = (float(item["speed_factor"]) - SPEED_MIN) / (SPEED_MAX - SPEED_MIN)
    else:
        speed = (INCLINE_SPEED - SPEED_MIN) / (SPEED_MAX - SPEED_MIN)
    if not math.isfinite(speed) or not 0.0 <= speed <= 1.0:
        raise ValueError(f"endpoint speed is outside [0, 1]: {speed}")
    return speed


def _probe_feature(item: dict) -> np.ndarray | None:
    if item.get("valid", True) is False:
        return None
    try:
        kind = _kind_index(item.get("kind", item.get("probe_type", 0)))
        amplitude = float(item["amplitude"])
        if not math.isfinite(amplitude) or not 0.0 <= amplitude <= 1.0:
            return None
        speed = _normalized_speed(item, kind)
        before = float(item["mass_before_kg"])
        after = float(item["mass_after_kg"])
        if not math.isfinite(before) or not math.isfinite(after) or before <= 0.0 or after < 0.0:
            return None
        retention = after / before
        if not math.isfinite(retention) or retention < 0.0 or retention > 1.001:
            return None
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    one_hot = np.zeros(2, dtype=np.float32)
    one_hot[kind] = 1.0
    return np.asarray(
        (one_hot[0], one_hot[1], amplitude, speed, min(retention, 1.0)),
        dtype=np.float32,
    )


def _iter_jsonl(paths: Iterable[Path]) -> Iterable[dict]:
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def load_powders(paths: list[Path]) -> list[PowderRow]:
    rows: list[PowderRow] = []
    seen: set[str] = set()
    for raw in _iter_jsonl(paths):
        powder_id = str(raw.get("powder_id", ""))
        if not powder_id or powder_id in seen:
            continue
        try:
            aor = float(raw["aor_deg"])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(aor) or not MIN_AOR <= aor <= MAX_AOR:
            continue
        features = [_probe_feature(item) for item in raw.get("probes", [])]
        features = [item for item in features if item is not None]
        if len(features) < MAX_CONTEXT:
            continue
        rows.append(PowderRow(powder_id, aor, np.stack(features).astype(np.float32)))
        seen.add(powder_id)
    if not rows:
        raise ValueError("no powder rows with at least four valid endpoint records")
    return rows


def split_powders(rows: list[PowderRow], test_fraction: float, seed: int):
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between zero and one")
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    test_count = max(1, int(round(len(shuffled) * test_fraction)))
    return shuffled[test_count:], shuffled[:test_count]


def _sample_indices(n: int, size: int, rng: random.Random) -> list[int]:
    if n < size:
        raise ValueError(f"a powder needs at least {size} valid probes, got {n}")
    return rng.sample(range(n), size)


def make_batch(rows: list[PowderRow], batch_size: int, rng: random.Random):
    batch = [rows[rng.randrange(len(rows))] for _ in range(batch_size)]
    contexts = np.zeros(
        (batch_size, NUM_VIEWS, MAX_CONTEXT, FEATURE_DIM), dtype=np.float32
    )
    masks = np.zeros((batch_size, NUM_VIEWS, MAX_CONTEXT), dtype=np.bool_)
    targets = np.zeros(batch_size, dtype=np.float32)
    for index, row in enumerate(batch):
        previous: set[tuple[int, ...]] = set()
        for view_index in range(NUM_VIEWS):
            view_size = rng.randint(MIN_CONTEXT, MAX_CONTEXT)
            # Avoid identical subsets when possible. Samples may overlap
            # across views, but each view remains a distinct history subset.
            indices = None
            for _ in range(16):
                candidate = tuple(sorted(_sample_indices(len(row.features), view_size, rng)))
                if candidate not in previous or len(previous) >= 4:
                    indices = candidate
                    break
            if indices is None:
                indices = candidate
            previous.add(indices)
            view = row.features[list(indices)]
            contexts[index, view_index, : len(view)] = view
            masks[index, view_index, : len(view)] = True
        targets[index] = row.aor_deg
    return contexts, masks, targets


def _device_from_args(args: argparse.Namespace, local_rank: int) -> torch.device:
    if torch.cuda.is_available() and args.device.startswith("cuda"):
        return torch.device(f"cuda:{local_rank}")
    return torch.device(args.device)


def _init_distributed(args: argparse.Namespace):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        if not torch.cuda.is_available():
            raise RuntimeError("multi-GPU training requires CUDA")
        dist.init_process_group("nccl")
    return rank, world_size, local_rank


def _evaluate(model, rows: list[PowderRow], device: torch.device, seed: int, batch_size: int):
    model.eval()
    rng = random.Random(seed)
    predictions: list[float] = []
    targets: list[float] = []
    consistency: list[float] = []
    view_mae: list[float] = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            arrays = make_batch(chunk, len(chunk), rng)
            contexts, masks, y = arrays
            contexts = torch.from_numpy(contexts).to(device)
            masks = torch.from_numpy(masks).to(device)
            view_latents = []
            view_predictions = []
            for view_index in range(NUM_VIEWS):
                z, pred = model(contexts[:, view_index], masks[:, view_index])
                view_latents.append(z)
                view_predictions.append(pred)
            latent_stack = torch.stack(view_latents, dim=1)
            prediction_stack = torch.stack(view_predictions, dim=1)
            predictions.extend(prediction_stack.mean(dim=1).cpu().tolist())
            targets.extend(y.tolist())
            target_tensor = torch.from_numpy(y).to(device).unsqueeze(1)
            view_mae.extend(
                (prediction_stack - target_tensor).abs().mean(dim=1).cpu().tolist()
            )
            pairwise = latent_stack.unsqueeze(2) - latent_stack.unsqueeze(1)
            pair_mask = torch.triu(
                torch.ones(NUM_VIEWS, NUM_VIEWS, dtype=torch.bool, device=device),
                diagonal=1,
            )
            consistency.extend(
                pairwise.square().mean(dim=-1)[:, pair_mask].mean(dim=1).cpu().tolist()
            )
    p = np.asarray(predictions, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    return {
        "test_powders": len(rows),
        "test_aor_mae_deg": float(np.mean(np.abs(p - y))),
        "test_aor_view_mae_deg": float(np.mean(view_mae)),
        "test_aor_rmse_deg": float(np.sqrt(np.mean((p - y) ** 2))),
        "test_latent_consistency_mse": float(np.mean(consistency)),
    }


def _save_checkpoint(path: Path, model, optimizer, epoch: int, args, train_rows, test_rows, metrics):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if isinstance(model, DistributedDataParallel) else model
    torch.save({
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "feature_dim": FEATURE_DIM,
        "latent_dim": args.latent_dim,
        "hidden_dim": args.hidden_dim,
        "architecture": args.architecture,
        "min_context": MIN_CONTEXT,
        "max_context": MAX_CONTEXT,
        "view_context_sampling": {
            "num_views": NUM_VIEWS,
            "min_context": MIN_CONTEXT,
            "max_context": MAX_CONTEXT,
            "distribution": "uniform_integer",
            "within_subset": "without_replacement",
            "across_subsets": "overlap_allowed",
        },
        "num_views": NUM_VIEWS,
        "aor_min_deg": MIN_AOR,
        "aor_max_deg": MAX_AOR,
        "target": "continuous_aor_deg",
        "normalization": {
            "amplitude": "[0,1]",
            "speed": "physical_factor_[0.10,0.25]_to_[0,1]",
            "mass": "mass_after / mass_before",
        },
        "train_powder_ids": [row.powder_id for row in train_rows],
        "test_powder_ids": [row.powder_id for row in test_rows],
        "metrics": metrics,
    }, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/260010243/perception_aor_latent"))
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument(
        "--architecture",
        choices=("baseline", "deep_set_attention_v2"),
        default="baseline",
    )
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--consistency-weight", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()
    if args.latent_dim != 16:
        raise ValueError("the current agreed perception interface requires latent_dim=16")
    if args.epochs <= 0 or args.batch_size <= 0 or args.checkpoint_every <= 0:
        raise ValueError("epochs, batch-size and checkpoint-every must be positive")

    rank, world_size, local_rank = _init_distributed(args)
    device = _device_from_args(args, local_rank)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    rows = load_powders(args.input)
    train_rows, test_rows = split_powders(rows, args.test_fraction, args.seed)
    local_rows = train_rows[rank::world_size]
    if len(local_rows) < 1:
        raise ValueError("each rank needs at least one training powder")
    model = AoRLatentEncoder(
        FEATURE_DIM,
        args.hidden_dim,
        args.latent_dim,
        aor_min_deg=MIN_AOR,
        aor_max_deg=MAX_AOR,
        architecture=args.architecture,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    start_epoch = 0
    if args.resume is not None:
        payload = torch.load(args.resume, map_location=device, weights_only=False)
        if (
            payload.get("feature_dim") != FEATURE_DIM
            or payload.get("latent_dim") != args.latent_dim
            or payload.get("architecture", "baseline") != args.architecture
            or int(payload.get("hidden_dim", args.hidden_dim)) != args.hidden_dim
        ):
            raise ValueError("resume checkpoint does not match the deterministic AoR interface")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        start_epoch = int(payload.get("epoch", 0))
    if world_size > 1:
        model = DistributedDataParallel(model, device_ids=[local_rank])
    if rank == 0:
        print(json.dumps({
            "event": "aor_latent_training_start",
            "powders": len(rows),
            "train_powders": len(train_rows),
            "test_powders": len(test_rows),
            "feature_dim": FEATURE_DIM,
            "latent_dim": args.latent_dim,
            "hidden_dim": args.hidden_dim,
            "architecture": args.architecture,
            "aor_range_deg": [MIN_AOR, MAX_AOR],
            "context_range": [MIN_CONTEXT, MAX_CONTEXT],
            "num_views": NUM_VIEWS,
            "world_size": world_size,
            "device": str(device),
        }), flush=True)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        rng = random.Random(args.seed + 1009 * (epoch + 1) + rank)
        # Every rank must execute the same number of optimizer steps so that
        # DDP collectives remain aligned even when the powder split is uneven.
        steps = max(1, math.ceil(len(train_rows) / (args.batch_size * world_size)))
        running = []
        for _ in range(steps):
            arrays = make_batch(local_rows, args.batch_size, rng)
            contexts, masks, y = arrays
            contexts = torch.from_numpy(contexts).to(device)
            masks = torch.from_numpy(masks).to(device)
            ty = torch.from_numpy(y).to(device)
            view_latents = []
            view_predictions = []
            for view_index in range(NUM_VIEWS):
                z, pred = model(contexts[:, view_index], masks[:, view_index])
                view_latents.append(z)
                view_predictions.append(pred)
            latent_stack = torch.stack(view_latents, dim=1)
            prediction_stack = torch.stack(view_predictions, dim=1)
            expanded_targets = ty.unsqueeze(1).expand_as(prediction_stack)
            aor_loss = F.smooth_l1_loss(prediction_stack, expanded_targets)
            pairwise = latent_stack.unsqueeze(2) - latent_stack.unsqueeze(1)
            pair_mask = torch.triu(
                torch.ones(NUM_VIEWS, NUM_VIEWS, dtype=torch.bool, device=device),
                diagonal=1,
            )
            consistency_loss = pairwise.square().mean(dim=-1)[:, pair_mask].mean()
            loss = aor_loss + args.consistency_weight * consistency_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running.append((float(loss.detach().cpu()), float(aor_loss.detach().cpu()), float(consistency_loss.detach().cpu())))
        if world_size > 1:
            dist.barrier()
        metrics = None
        if rank == 0:
            metrics = _evaluate(model.module if isinstance(model, DistributedDataParallel) else model, test_rows, device, args.seed + epoch, args.batch_size)
            metrics.update({
                "epoch": epoch + 1,
                "train_loss": float(np.mean([x[0] for x in running])),
                "train_aor_loss": float(np.mean([x[1] for x in running])),
                "train_consistency_loss": float(np.mean([x[2] for x in running])),
            })
            print(json.dumps(metrics), flush=True)
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "metrics.jsonl").open("a", encoding="utf-8").write(json.dumps(metrics) + "\n")
            _save_checkpoint(args.output_dir / "aor_latent_latest.pt", model, optimizer, epoch + 1, args, train_rows, test_rows, metrics)
            if (epoch + 1) % args.checkpoint_every == 0:
                _save_checkpoint(args.output_dir / f"aor_latent_epoch{epoch + 1:04d}.pt", model, optimizer, epoch + 1, args, train_rows, test_rows, metrics)
        if world_size > 1:
            dist.barrier()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
