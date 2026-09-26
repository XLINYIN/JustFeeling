"""Train an endpoint-response latent model from JSONL probe histories.

Each JSONL row has ``powder_id`` and ``probes``.  Probe entries contain the
    action type, normalized amplitude and speed, and endpoint masses in kilograms.  The
trainer uses a random prefix and predicts the held-out probe's retention ratio.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from context_encoder import EndpointContextModel, kl_standard_normal
from endpoint_protocol import ProbeHistory, parse_probe


def _load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _action_features(probe) -> np.ndarray:
    one_hot = np.zeros(2, dtype=np.float32)
    one_hot[int(probe.kind)] = 1.0
    return np.concatenate((
        one_hot,
        np.asarray([probe.amplitude, probe.speed], dtype=np.float32),
    ))


def _valid_probes(row: dict):
    probes = []
    for index, item in enumerate(row["probes"]):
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


def _batch(rows: list[dict], batch_size: int, rng: random.Random):
    examples = []
    for row in rows:
        probes = _valid_probes(row)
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
        examples.append((context, mask, _action_features(probes[target_index]), probes[target_index].retention_ratio))
    if not examples:
        return None
    examples = [examples[rng.randrange(len(examples))] for _ in range(batch_size)]
    max_len = max(len(item[0]) for item in examples)
    probes = np.zeros((batch_size, max_len, ProbeHistory.FEATURE_DIM), dtype=np.float32)
    masks = np.zeros((batch_size, max_len), dtype=np.bool_)
    actions = np.zeros((batch_size, 4), dtype=np.float32)
    targets = np.zeros(batch_size, dtype=np.float32)
    for i, (prefix, mask, action, target) in enumerate(examples):
        probes[i, :len(prefix)] = prefix
        masks[i, :len(mask)] = mask.astype(bool)
        actions[i] = action
        targets[i] = target
    return map(torch.from_numpy, (probes, masks, actions, targets))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/260010243/context_encoder.pt"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--steps-per-epoch", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=8)
    parser.add_argument(
        "--response-latent-samples",
        type=int,
        default=4,
        help="number of reparameterized z samples per response batch",
    )
    parser.add_argument("--beta-kl", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260921)
    args = parser.parse_args()
    if args.response_latent_samples < 1:
        raise ValueError("--response-latent-samples must be positive")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    rows = _load_rows(args.input)
    if not rows:
        raise ValueError("No endpoint histories were found")
    model = EndpointContextModel(latent_dim=args.latent_dim).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-5)
    model.train()
    history = []
    for epoch in range(args.epochs):
        losses = []
        for _ in range(args.steps_per_epoch):
            packed = _batch(rows, args.batch_size, rng)
            if packed is None:
                continue
            probes, masks, actions, targets = [item.to(args.device) for item in packed]
            mu, logvar = model.encoder(probes, masks)
            sampled_losses = []
            for _ in range(args.response_latent_samples):
                latent = model.sample_latent(mu, logvar)
                prediction = model.decoder(latent, actions)
                sampled_losses.append(F.smooth_l1_loss(prediction, targets))
            loss_response = torch.stack(sampled_losses).mean()
            loss = loss_response + args.beta_kl * kl_standard_normal(mu, logvar)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        mean_loss = float(np.mean(losses)) if losses else float("nan")
        history.append(mean_loss)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"epoch={epoch + 1} loss={mean_loss:.6f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "latent_dim": args.latent_dim,
                "feature_dim": ProbeHistory.FEATURE_DIM,
                "encoder_type": "deepsets_masked_mean",
                "response_latent_samples": args.response_latent_samples,
                "loss": history[-1]}, args.output)
    print(json.dumps({"output": str(args.output), "rows": len(rows), "final_loss": history[-1]}))


if __name__ == "__main__":
    main()
