"""Train a multi-target behavioral latent and calibrated response uncertainty."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn

try:  # package invocation: python -m perception.history_lab.train_behavioral_latent
    from ..behavioral_latent import BehavioralLatent, gaussian_logit_nll, kl_standard_normal
    from . import experiment as ex
except ImportError:  # direct invocation from this directory
    from behavioral_latent import BehavioralLatent, gaussian_logit_nll, kl_standard_normal
    import experiment as ex


def make_batch(data: np.ndarray, batch_size: int, targets_per_context: int,
               rng: torch.Generator, device: torch.device):
    """Sample one set context and several held-out target actions per powder."""
    n, probes, feature = data.shape
    rows = torch.randint(n, (batch_size,), generator=rng, device=device)
    selected = torch.as_tensor(data, device=device)[rows]
    # Random scores provide a permutation of the ten independent probes.
    scores = torch.rand((batch_size, probes), generator=rng, device=device)
    order = scores.argsort(-1)
    k = torch.randint(1, probes - targets_per_context + 1, (batch_size, 1),
                      generator=rng, device=device)
    context_order = order[:, :probes - targets_per_context]
    target_order = order[:, probes - targets_per_context:]
    context = selected.gather(1, context_order.unsqueeze(-1).expand(-1, -1, feature))
    targets = selected.gather(1, target_order.unsqueeze(-1).expand(-1, -1, feature))
    positions = torch.arange(probes - targets_per_context, device=device)[None, :]
    mask = positions < k
    # Context is padded after k; target actions are always held out.
    return context, mask, targets[:, :, :4], targets[:, :, 4]


@torch.no_grad()
def evaluate(model, data, before, device, k, seed=17):
    packed = ex.evaluate_examples(data, before, k, seed=seed)
    context = torch.as_tensor(packed[0], device=device)
    mask = torch.as_tensor(packed[1], device=device)
    actions = torch.as_tensor(packed[2], device=device)
    preds, stds = [], []
    for start in range(0, len(actions), 1024):
        p, s, _, _ = model.deterministic_response(
            context[start:start + 1024], mask[start:start + 1024],
            actions[start:start + 1024],
        )
        preds.append(p.cpu().numpy())
        # Delta method converts logit std to an approximate ratio std.
        stds.append((s.exp() * p * (1.0 - p)).cpu().numpy())
    pred = np.concatenate(preds)
    pred_std = np.concatenate(stds)
    target = packed[3]
    error = pred - target
    return {
        "k": k, "n": int(len(target)),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "bias": float(np.mean(error)),
        "mass_mae_mg": float(np.mean(np.abs(error) * packed[4])),
        "mean_pred_std": float(np.mean(pred_std)),
        "coverage_2std": float(np.mean(np.abs(error) <= 2.0 * pred_std)),
    }


def train(args, seed, train_data, val_data, val_before, signature):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    device = torch.device(args.device)
    run = args.output / f"seed{seed}"
    run.mkdir(parents=True, exist_ok=True)
    model = BehavioralLatent(latent_dim=args.latent_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    generator = torch.Generator(device=device).manual_seed(seed + 1000)
    start, best = 0, float("inf")
    latest = run / "latest.pt"
    if args.resume and latest.is_file():
        payload = torch.load(latest, map_location=device, weights_only=False)
        if payload["signature"] != signature:
            raise ValueError("resume signature mismatch")
        model.load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        generator.set_state(payload["generator"].cpu())
        start, best = int(payload["step"]), float(payload["best"])
    tic = time.monotonic()
    for step in range(start + 1, args.steps + 1):
        model.train()
        context, mask, actions, targets = make_batch(
            train_data, args.batch_size, args.targets_per_context, generator, device
        )
        mu, logvar, mean, logstd = model(context, mask, actions, args.z_samples)
        target = targets.unsqueeze(0).expand(args.z_samples, -1, -1)
        response_loss = gaussian_logit_nll(mean, logstd, target).mean()
        beta = args.beta_kl * min(1.0, step / float(max(1, args.kl_warmup)))
        loss = response_loss + beta * kl_standard_normal(mu, logvar)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            val = [evaluate(model, val_data, val_before, device, k) for k in (1, 3, 5, 9)]
            score = float(np.mean([item["mae"] for item in val]))
            record = {"seed": seed, "step": step, "loss": float(loss.detach()),
                      "response_loss": float(response_loss.detach()),
                      "kl": float(kl_standard_normal(mu, logvar).detach()),
                      "beta": beta, "val": val, "elapsed_s": time.monotonic() - tic}
            print(json.dumps(record), flush=True)
            with (run / "training.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            if score < best:
                best = score
                torch.save({"model": model.state_dict(), "step": step,
                            "best_val_mae": best, "signature": signature}, run / "best.pt")
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "step": step, "best": best, "signature": signature,
                        "generator": generator.get_state()}, latest)
    payload = torch.load(run / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, {"seed": seed, "best_step": payload["step"], "val_mae": payload["best_val_mae"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--targets-per-context", type=int, default=3)
    parser.add_argument("--z-samples", type=int, default=4)
    parser.add_argument("--latent-dim", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--beta-kl", type=float, default=1e-3)
    parser.add_argument("--kl-warmup", type=int, default=3000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 43])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    original_train, test_rows = ex.stratified(rows, 0.2, 20260923)
    train_rows, val_rows = ex.stratified(original_train, 0.2, 20260925)
    train_data, _ = ex.arrays(train_rows)
    val_data, val_before = ex.arrays(val_rows)
    test_data, test_before = ex.arrays(test_rows)
    signature = {"input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
                 "split_seed": 20260923, "validation_seed": 20260925,
                 "targets_per_context": args.targets_per_context,
                 "latent_dim": args.latent_dim, "z_samples": args.z_samples,
                 "batch_size": args.batch_size, "lr": args.lr}
    (args.output / "config.json").write_text(json.dumps(signature, indent=2), encoding="utf-8")
    reports, models = [], []
    for seed in args.seeds:
        model, report = train(args, seed, train_data, val_data, val_before, signature)
        report["test"] = [evaluate(model, test_data, test_before, torch.device(args.device), k)
                           for k in (0, 1, 3, 5, 9)]
        reports.append(report); models.append((model, seed))
        (args.output / "summary.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(json.dumps({"event": "complete", "reports": reports}), flush=True)


if __name__ == "__main__":
    main()
