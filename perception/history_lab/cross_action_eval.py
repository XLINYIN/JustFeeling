"""Controlled cross-action history evaluation for completed H100 checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

try:
    from . import experiment as ex
    from .models import ActionOnly, SetLatent, RidgeLatent, GroupedResidualSet
except ImportError:
    import experiment as ex
    from models import ActionOnly, SetLatent, RidgeLatent, GroupedResidualSet


def pack_control(data, before, mode, seed=20260926, max_k=4):
    rng = random.Random(seed)
    rows, masks, actions, targets, masses = [], [], [], [], []
    n, p, _ = data.shape
    for i in range(n):
        for j in range(p):
            target = data[i, j]
            if mode == "cross_action":
                if target[0] > .5:  # target incline, context shake
                    allowed = [q for q in range(p) if q != j and data[i,q,1] > .5]
                else:  # target shake, context incline
                    allowed = [q for q in range(p) if q != j and data[i,q,0] > .5]
            elif mode == "low_to_high":
                if target[2] < .75:
                    continue
                allowed = [q for q in range(p) if q != j and data[i,q,2] <= .50]
            else:
                raise ValueError(mode)
            if not allowed:
                continue
            rng.shuffle(allowed)
            allowed = allowed[:min(max_k, len(allowed))]
            row = np.zeros((max_k, data.shape[-1]), np.float32)
            mask = np.zeros(max_k, bool)
            row[:len(allowed)] = data[i, allowed]
            mask[:len(allowed)] = True
            rows.append(row); masks.append(mask); actions.append(target[:4])
            targets.append(target[4]); masses.append(before[i,j])
    return np.asarray(rows), np.asarray(masks), np.asarray(actions), np.asarray(targets), np.asarray(masses)


def load_model(name, seed, root, device):
    path = root / f"{name}_seed{seed}" / "best.pt"
    ck = torch.load(path, map_location=device, weights_only=False)
    if name == "action_only":
        model = ActionOnly()
    elif name == "residual_set":
        base = ActionOnly(); base.load_state_dict(ck["model"]) if False else None
        # The checkpoint contains the complete residual model including base.
        model = SetLatent(ActionOnly())
    elif name == "ridge_latent":
        model = RidgeLatent(ActionOnly())
    elif name == "grouped_residual_set":
        model = GroupedResidualSet(ActionOnly())
    else:
        raise ValueError(name)
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--checkpoint-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--models", nargs="+", default=["action_only", "residual_set", "ridge_latent", "grouped_residual_set"])
    args = ap.parse_args()
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
    rows = [json.loads(x) for x in args.input.read_text(encoding="utf-8").splitlines() if x.strip()]
    original_train, test_rows = ex.stratified(rows, .2, 20260923)
    _, _ = ex.stratified(original_train, .2, 20260925)
    data, before = ex.arrays(test_rows)
    output = []
    for name in args.models:
        for seed in (41, 43):
            model = load_model(name, seed, args.checkpoint_dir, args.device)
            for mode in ("cross_action", "low_to_high"):
                packed = pack_control(data, before, mode)
                pred = ex.predict(model, packed, args.device)
                report = ex.metrics(pred, packed)
                output.append({"model":name,"seed":seed,"mode":mode,
                               "n":int(len(packed[3])),"metrics":report})
                print(json.dumps(output[-1]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
