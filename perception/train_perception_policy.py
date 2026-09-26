"""Train the active probe policy after the endpoint response model is fitted.

This is an information-seeking warm start: the policy maximizes the decoder's
latent response variance for the next probe and subtracts a probe cost.  The
downstream SAC improvement term can replace this utility once weighing
episodes are available.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from context_encoder import EndpointContextModel
from endpoint_protocol import INCLINE_SPEED_NORMALIZED, ProbeHistory, parse_probe
from perception_agent import ProbePolicy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--context-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/260010243/perception_policy.pt"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--probe-cost", type=float, default=0.02)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260923)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    payload = torch.load(args.context_checkpoint, map_location=args.device, weights_only=False)
    model = EndpointContextModel(latent_dim=int(payload["latent_dim"])).to(args.device)
    model.load_state_dict(payload["model"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    policy = ProbePolicy(model.encoder.latent_dim).to(args.device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    histories = []
    with args.input.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            probes = []
            for i, item in enumerate(row.get("probes", [])):
                probe = parse_probe(item, i)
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
            if probes:
                histories.append(ProbeHistory(probes).features())
    if not histories:
        raise ValueError("No probe histories found")
    for epoch in range(args.epochs):
        utilities = []
        for _ in histories:
            history = histories[rng.randrange(len(histories))]
            context_size = rng.randint(1, len(history))
            indices = rng.sample(range(len(history)), context_size)
            rng.shuffle(indices)
            context = history[indices]
            features = torch.from_numpy(context).unsqueeze(0).to(args.device)
            mask = torch.ones(features.shape[:2], dtype=torch.bool, device=args.device)
            mu, logvar = model.encoder(features, mask)
            logits, amplitude, speed = policy(mu, logvar)
            action_type = torch.nn.functional.gumbel_softmax(logits, tau=0.5, hard=False)
            effective_speed = (
                action_type[:, 0] * INCLINE_SPEED_NORMALIZED
                + action_type[:, 1] * speed
            )
            action = torch.cat(
                (action_type, amplitude.unsqueeze(-1), effective_speed.unsqueeze(-1)),
                dim=-1,
            )
            latent_samples = model.sample_latent(mu.expand(16, -1), logvar.expand(16, -1))
            predicted = model.decoder(latent_samples, action.expand(16, -1))
            utility = predicted.var(unbiased=False) - args.probe_cost
            loss = -utility.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            utilities.append(float(utility.detach().mean().cpu()))
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"epoch={epoch + 1} utility={float(np.mean(utilities)):.6f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"policy": policy.state_dict(), "latent_dim": model.encoder.latent_dim}, args.output)
    print(json.dumps({"output": str(args.output), "histories": len(histories)}))


if __name__ == "__main__":
    main()
