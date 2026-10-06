"""Batch prediction for the 2--25 mm endpoint catalog.

The frozen network was trained with unordered contexts of 6--12 probes.
For each powder this script samples several such contexts and reports the
mean/std AoR prediction and the mean 16-D latent.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from predict_endpoint_2_25 import EndpointPerception, endpoint_features


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _std(values: list[float], mean: float) -> float:
    return (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5


def _predict_row(agent: EndpointPerception, row: dict, rng: random.Random, views: int, min_context: int, max_context: int) -> dict:
    probes = row.get("probes", [])
    valid_probes = []
    for probe in probes:
        try:
            endpoint_features(probe)
        except (TypeError, ValueError):
            continue
        valid_probes.append(probe)
    if len(valid_probes) < min_context:
        raise ValueError(f"only {len(valid_probes)} valid probes, need at least {min_context}")

    predictions = []
    latents = []
    history_counts = []
    for _ in range(views):
        count = rng.randint(min_context, min(max_context, len(valid_probes)))
        context = rng.sample(valid_probes, count)
        result = agent.predict(context)
        predictions.append(float(result["aor_deg"]))
        latents.append(result["latent_z"])
        history_counts.append(count)

    aor_pred = _mean(predictions)
    latent_mean = [
        _mean([latent[index] for latent in latents])
        for index in range(len(latents[0]))
    ]
    output = {
        "powder_id": str(row.get("powder_id", "")),
        "aor_true_deg": float(row["aor_deg"]) if row.get("aor_deg") is not None else None,
        "aor_pred_deg": aor_pred,
        "aor_pred_std_deg": _std(predictions, aor_pred),
        "latent_z_mean": latent_mean,
        "views": views,
        "history_counts": history_counts,
        "valid_probe_count": len(valid_probes),
    }
    if output["aor_true_deg"] is not None:
        output["aor_abs_error_deg"] = abs(aor_pred - output["aor_true_deg"])
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="source JSONL")
    parser.add_argument("--output", type=Path, required=True, help="prediction JSONL")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--views", type=int, default=5)
    parser.add_argument("--min-context", type=int, default=6)
    parser.add_argument("--max-context", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261006)
    parser.add_argument("--limit", type=int, help="optional maximum number of powders")
    args = parser.parse_args()
    if args.views < 1 or args.min_context < 1 or args.max_context < args.min_context:
        parser.error("views/min-context/max-context are invalid")

    agent = EndpointPerception(args.checkpoint, args.device) if args.checkpoint else EndpointPerception(device=args.device)
    rng = random.Random(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    failed = 0
    absolute_errors = []
    with args.input.open(encoding="utf-8") as source, args.output.open("w", encoding="utf-8") as target:
        for line_number, line in enumerate(source, start=1):
            if args.limit is not None and total >= args.limit:
                break
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                prediction = _predict_row(agent, row, rng, args.views, args.min_context, args.max_context)
            except (KeyError, TypeError, ValueError, RuntimeError) as exc:
                failed += 1
                print(f"skip line {line_number}: {exc}")
                continue
            target.write(json.dumps(prediction, ensure_ascii=False, allow_nan=False) + "\n")
            total += 1
            if "aor_abs_error_deg" in prediction:
                absolute_errors.append(prediction["aor_abs_error_deg"])

    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "predicted_powders": total,
        "skipped_powders": failed,
        "views_per_powder": args.views,
        "context_range": [args.min_context, args.max_context],
        "mean_aor_abs_error_deg": _mean(absolute_errors) if absolute_errors else None,
        "seed": args.seed,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
