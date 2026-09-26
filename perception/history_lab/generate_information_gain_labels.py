"""Generate model-based information-gain action labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

try:
    from ..behavioral_latent import BehavioralLatent
    from . import experiment as ex
except ImportError:
    from behavioral_latent import BehavioralLatent
    import experiment as ex


def candidate_actions(device):
    actions = []
    # Incline amplitude is normalized to 0..1 for 0..30 degrees; speed is .15.
    for amp in np.linspace(0.0, 1.0, 9):
        actions.append(("incline", float(amp), 1.0 / 3.0))
    # Shake amplitude is normalized to 2..15 mm; speed is normalized .10..25.
    for amp in np.linspace(0.0, 1.0, 8):
        for speed in np.linspace(0.0, 1.0, 4):
            actions.append(("shake", float(amp), float(speed)))
    kind = torch.tensor([[1.0, 0.0] if name == "incline" else [0.0, 1.0]
                         for name, _, _ in actions], device=device)
    values = torch.tensor([[amp, speed] for _, amp, speed in actions], device=device)
    return actions, torch.cat((kind, values), -1)


def make_context(data, powder, target_index, k, rng):
    available = [i for i in range(len(data[powder])) if i != target_index]
    selected = rng.sample(available, min(k, len(available)))
    context = np.zeros((9, 5), np.float32)
    mask = np.zeros(9, bool)
    context[:len(selected)] = data[powder, selected]
    mask[:len(selected)] = True
    return context, mask


@torch.no_grad()
def uncertainty_surface(model, context, mask, actions):
    tc = torch.as_tensor(context, device=actions.device).unsqueeze(0)
    tm = torch.as_tensor(mask, device=actions.device).unsqueeze(0)
    mu, logvar = model.encode(tc, tm)
    z = model.sample(mu, logvar, 32)
    # Keep a singleton batch dimension: response_params expands this to
    # [z_samples, batch=1, candidates, 4].
    mean, logstd = model.response_params(z, actions.unsqueeze(0))
    ratio = torch.sigmoid(mean)
    # Epistemic plus aleatoric variance in the bounded ratio space.
    total = ratio.var(0, unbiased=False) + (logstd.exp() * ratio * (1 - ratio)).square().mean(0)
    return total.mean(), mu, logvar


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--contexts", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260926)
    parser.add_argument("--probe-cost", type=float, default=0.01)
    args = parser.parse_args()
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    device = torch.device(args.device)
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = BehavioralLatent(latent_dim=int(payload.get("latent_dim", 8))).to(device)
    model.load_state_dict(payload["model"]); model.eval()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    _, test_rows = ex.stratified(rows, 0.2, 20260923)
    data, _ = ex.arrays(test_rows)
    action_names, action_tensor = candidate_actions(device)
    rng = random.Random(args.seed)
    labels = []
    for _ in range(args.contexts):
        powder = rng.randrange(len(data)); target = rng.randrange(10)
        k = rng.choice((1, 3, 5, 7))
        context, mask = make_context(data, powder, target, k, rng)
        before, _, _ = uncertainty_surface(model, context, mask, action_tensor)
        scores = []
        # Use response samples from each candidate to estimate posterior update.
        for ai, action in enumerate(action_tensor):
            tc = torch.as_tensor(context, device=device).unsqueeze(0)
            tm = torch.as_tensor(mask, device=device).unsqueeze(0)
            mu, logvar = model.encode(tc, tm)
            z = model.sample(mu, logvar, 16)
            mean, logstd = model.response_params(z, action.unsqueeze(0))
            obs = torch.sigmoid(mean + torch.randn_like(mean) * logstd.exp())
            after = []
            for value in obs[:, 0].tolist():
                next_context = context.copy(); next_mask = mask.copy()
                pos = int(next_mask.sum())
                if pos >= 9: pos = 8
                next_context[pos] = np.asarray(action.cpu().numpy().tolist() + [value], np.float32)
                next_mask[pos] = True
                utility, _, _ = uncertainty_surface(model, next_context, next_mask, action_tensor)
                after.append(float(utility))
            scores.append(float(before.cpu()) - float(np.mean(after)) - args.probe_cost)
        selected = int(np.argmax(scores))
        labels.append({"powder_id": test_rows[powder]["powder_id"], "context_size": int(k),
                       "target_index": int(target), "action": action_names[selected],
                       "information_gain_score": float(scores[selected]),
                       "candidate_count": len(action_names), "all_scores": scores})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(x) for x in labels) + "\n", encoding="utf-8")
    print(json.dumps({"event": "information_gain_labels_complete", "labels": len(labels),
                      "output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
