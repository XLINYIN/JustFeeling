"""Read-only audit of endpoint probe identifiability.

Run from the New_True_Powder_Weighting directory.  It reads endpoint_probes.jsonl
and powder_manifest.jsonl, then writes audit_endpoint_identifiability.json in
the same directory.  No source data are modified.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "perception_history_lab" / "data"
ENDPOINT = DATA / "endpoint_probes.jsonl"
MANIFEST = ROOT / "data" / "260010243" / "powder_manifest.jsonl"
OUT = ROOT / "perception_history_lab" / "audit_endpoint_identifiability.json"


def corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def finite(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None


def main() -> None:
    rows = [json.loads(line) for line in ENDPOINT.read_text(encoding="utf-8").splitlines() if line.strip()]
    manifest = {
        item["candidate_key"]: item
        for item in (json.loads(line) for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line.strip())
    }
    probes = []
    for row in rows:
        for probe in row["probes"]:
            item = dict(probe)
            item["powder_id"] = row["powder_id"]
            item["aor_deg"] = row["aor_deg"]
            item["retention_ratio"] = item["mass_after_kg"] / max(item["mass_before_kg"], 1e-12)
            probes.append(item)

    powder_ids = np.array([item["powder_id"] for item in probes])
    unique_powders, group_index = np.unique(powder_ids, return_inverse=True)
    n_probe = len(probes)
    n_powder = len(unique_powders)
    kind = np.array([item["kind"] for item in probes])
    is_shake = (kind == "shake").astype(float)
    amplitude = np.array([item["amplitude"] for item in probes], dtype=float)
    speed_factor = np.array([item["speed_factor"] for item in probes], dtype=float)
    mass_before = np.array([item["mass_before_kg"] for item in probes], dtype=float)
    mass_after = np.array([item["mass_after_kg"] for item in probes], dtype=float)
    ratio = np.array([item["retention_ratio"] for item in probes], dtype=float)
    aor = np.array([item["aor_deg"] for item in probes], dtype=float)

    # Separate low-degree action response.  This is only a diagnostic baseline,
    # not the production perception model.
    features = []
    for k, amp, speed in zip(is_shake, amplitude, speed_factor):
        row = [1.0]
        for degree in range(1, 5):
            for speed_power in range(degree + 1):
                action_mask = k if speed_power else (1.0 - k)
                row.append(action_mask * (amp ** (degree - speed_power)) * (speed ** speed_power))
        features.append(row)
    action_features = np.asarray(features, dtype=float)
    coefficients = np.linalg.lstsq(action_features, ratio, rcond=None)[0]
    baseline = action_features @ coefficients
    residual = ratio - baseline
    group_count = np.bincount(group_index)
    group_residual_mean = np.bincount(group_index, weights=residual) / group_count
    group_residual_var = (
        np.bincount(group_index, weights=residual * residual) / group_count
        - group_residual_mean * group_residual_mean
    )

    # Leave-one-out same-powder context diagnostic.  The baseline is fixed for
    # this audit; only the context residual mean is changed.
    context_metrics = {}
    rng = np.random.default_rng(20260925)
    for context_size in (0, 1, 2, 3, 5, 9):
        target_error = []
        context_error = []
        for group in range(n_powder):
            indices = np.flatnonzero(group_index == group)
            for target in indices:
                others = indices[indices != target]
                if context_size == 0:
                    context_mean = 0.0
                else:
                    selected = rng.choice(others, size=min(context_size, len(others)), replace=False)
                    context_mean = float(np.mean(residual[selected]))
                target_error.append(float(residual[target]))
                context_error.append(context_mean)
        target_error = np.asarray(target_error)
        context_error = np.asarray(context_error)
        denom = float(np.dot(context_error, context_error))
        context_weight = float(np.dot(context_error, target_error) / denom) if denom > 0 else 0.0
        context_metrics[str(context_size)] = {
            "context_target_corr": finite(corr(context_error, target_error)),
            "optimal_linear_weight": context_weight,
            "baseline_rmse": finite(np.sqrt(np.mean(target_error * target_error))),
            "context_rmse": finite(np.sqrt(np.mean((target_error - context_weight * context_error) ** 2))),
            "baseline_mae": finite(np.mean(np.abs(target_error))),
            "context_mae": finite(np.mean(np.abs(target_error - context_weight * context_error))),
        }

    # Context benefit by action type at K=9.
    action_context = {}
    for action_name, action_value in (("incline", 0.0), ("shake", 1.0)):
        target_error = []
        context_error = []
        for group in range(n_powder):
            indices = np.flatnonzero(group_index == group)
            for target in indices:
                if is_shake[target] != action_value:
                    continue
                others = indices[indices != target]
                target_error.append(float(residual[target]))
                context_error.append(float(np.mean(residual[others])))
        target_error = np.asarray(target_error)
        context_error = np.asarray(context_error)
        weight = float(np.dot(context_error, target_error) / np.dot(context_error, context_error))
        action_context[action_name] = {
            "n": int(len(target_error)),
            "context_target_corr": finite(corr(context_error, target_error)),
            "baseline_rmse": finite(np.sqrt(np.mean(target_error * target_error))),
            "context_rmse": finite(np.sqrt(np.mean((target_error - weight * context_error) ** 2))),
            "optimal_linear_weight": weight,
            "baseline_mae": finite(np.mean(np.abs(target_error))),
            "context_mae": finite(np.mean(np.abs(target_error - weight * context_error))),
        }

    # Powder-level simulator parameter correlations with residual means.
    group_rows = []
    for group, powder_id in enumerate(unique_powders):
        item = manifest.get(str(powder_id), {})
        simulator = item.get("simulator", {})
        mask = group_index == group
        row = {
            "powder_id": str(powder_id),
            "aor_deg": float(item.get("aor_deg", np.mean(aor[mask]))),
            "residual_mean": float(group_residual_mean[group]),
            "incline_residual_mean": finite(np.mean(residual[mask & (is_shake == 0)]))
            if np.any(mask & (is_shake == 0)) else None,
            "shake_residual_mean": finite(np.mean(residual[mask & (is_shake == 1)]))
            if np.any(mask & (is_shake == 1)) else None,
        }
        row.update({key: value for key, value in simulator.items() if isinstance(value, (int, float))})
        group_rows.append(row)

    parameter_correlations = {}
    for target_name in ("residual_mean", "incline_residual_mean", "shake_residual_mean"):
        target = np.array([row[target_name] for row in group_rows], dtype=float)
        parameter_correlations[target_name] = {}
        for parameter in group_rows[0]:
            if parameter in {"powder_id", target_name} or parameter.endswith("residual_mean"):
                continue
            values = np.array([row.get(parameter, np.nan) for row in group_rows], dtype=float)
            valid = np.isfinite(values) & np.isfinite(target)
            if np.sum(valid) > 2:
                parameter_correlations[target_name][parameter] = finite(corr(values[valid], target[valid]))

    # Mass-before concentration within powder is a possible shortcut.  It is
    # valid input in the protocol, but its near-constant value per powder must
    # be reported separately from a genuine history effect.
    group_mass_before_mean = np.bincount(group_index, weights=mass_before) / group_count
    group_mass_before_std = np.sqrt(
        np.bincount(group_index, weights=(mass_before - group_mass_before_mean[group_index]) ** 2) / group_count
    )

    amplitude_bins = {}
    for action_name, action_value in (("incline", 0.0), ("shake", 1.0)):
        values = []
        mask = is_shake == action_value
        for lower in np.linspace(0.0, 0.9, 10):
            upper = lower + 0.1
            selected = mask & (amplitude >= lower) & (amplitude < upper)
            if np.any(selected):
                values.append({
                    "lo": float(lower),
                    "hi": float(upper),
                    "n": int(np.sum(selected)),
                    "ratio_mean": float(np.mean(ratio[selected])),
                    "ratio_std": float(np.std(ratio[selected])),
                })
        amplitude_bins[action_name] = values

    result = {
        "data": {
            "endpoint_path": str(ENDPOINT),
            "manifest_path": str(MANIFEST),
            "powder_rows": len(rows),
            "unique_powder_ids": n_powder,
            "probes": n_probe,
            "valid_probes": int(sum(bool(item.get("valid", False)) for item in probes)),
            "manifest_rows": len(manifest),
            "endpoint_manifest_id_overlap": int(sum(powder_id in manifest for powder_id in unique_powders)),
            "duplicate_powder_ids": int(len(rows) - len({row["powder_id"] for row in rows})),
        },
        "action_randomization": {
            "kind_counts": dict(Counter(kind.tolist())),
            "shake_fraction": float(np.mean(is_shake)),
            "amplitude_mean": float(np.mean(amplitude)),
            "amplitude_std": float(np.std(amplitude)),
            "speed_factor_mean": float(np.mean(speed_factor)),
            "speed_factor_std": float(np.std(speed_factor)),
            "kind_shake_fraction_by_probe_index": {
                str(index): float(np.mean([item["kind"] == "shake" for item in probes if item["probe_index"] == index]))
                for index in range(10)
            },
            "shake_count_per_powder": dict(Counter(
                int(np.sum(is_shake[group_index == group])) for group in range(n_powder)
            )),
        },
        "outcome": {
            "retention_ratio_mean": float(np.mean(ratio)),
            "retention_ratio_std": float(np.std(ratio)),
            "zero_after_count": int(np.sum(mass_after == 0.0)),
            "incline_ratio_mean": float(np.mean(ratio[is_shake == 0])),
            "incline_ratio_std": float(np.std(ratio[is_shake == 0])),
            "shake_ratio_mean": float(np.mean(ratio[is_shake == 1])),
            "shake_ratio_std": float(np.std(ratio[is_shake == 1])),
            "amplitude_bins": amplitude_bins,
        },
        "identifiability": {
            "action_polynomial_degree": 4,
            "action_only_r2": float(1.0 - np.var(residual) / np.var(ratio)),
            "action_only_mae": float(np.mean(np.abs(residual))),
            "action_only_rmse": float(np.sqrt(np.mean(residual * residual))),
            "residual_between_powder_variance": float(np.var(group_residual_mean)),
            "residual_within_powder_variance_mean": float(np.mean(group_residual_var)),
            "residual_powder_icc": float(np.var(group_residual_mean) / np.var(residual)),
            "same_powder_mass_before_mean_std_kg": float(np.std(group_mass_before_mean)),
            "same_powder_mass_before_within_std_mean_kg": float(np.mean(group_mass_before_std)),
            "mass_before_between_total_variance_fraction": float(np.var(group_mass_before_mean) / np.var(mass_before)),
            "mass_before_aor_corr": float(corr(group_mass_before_mean, np.array([row["aor_deg"] for row in group_rows]))),
            "context_leave_one_out": context_metrics,
            "context_leave_one_out_by_action_k9": action_context,
            "parameter_correlations": parameter_correlations,
        },
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["identifiability"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
