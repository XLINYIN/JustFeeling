"""Expand the AoR workbook into reproducible Isaac powder configurations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from powder_catalog import load_catalog


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path("aor_training_d0p6mm_15_35deg.xlsx"))
    parser.add_argument("--output", type=Path, default=Path("data/260010243/powder_manifest.jsonl"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    rows = load_catalog(args.catalog)
    if args.limit is not None:
        rows = rows[:args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            record = {
                "candidate_key": row.candidate_key,
                "aor_deg": row.angle_deg,
                "simulator": {
                    "nominal_diameter_mm": row.nominal_diameter_mm,
                    "particle_radius_m": row.particle_radius_m,
                    "particle_count": row.particle_count,
                    "density_kg_m3": row.density_kg_m3,
                    "trimer_fraction": row.trimer_fraction,
                    "static_friction": row.static_friction,
                    "dynamic_static_ratio": row.dynamic_static_ratio,
                    "dynamic_friction": row.dynamic_friction,
                    "linear_damping": row.linear_damping,
                    "angular_damping": row.angular_damping,
                    "cohesion_bond_number": row.cohesion_bond_number,
                    "rolling_resistance_coefficient": row.rolling_resistance_coefficient,
                    "seed": row.seed,
                    "source_shard": row.source_shard,
                },
                "agent_observation_policy": {
                    "use_aor": False,
                    "endpoint_fields": ["action_type", "amplitude", "mass_before_kg", "mass_after_kg", "retention_ratio"],
                },
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(rows), "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
