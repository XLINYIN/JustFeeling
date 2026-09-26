"""Validate endpoint probe IDs and coverage against the powder catalog."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from powder_catalog import load_catalog


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--min-aor", type=float, default=15.0)
    parser.add_argument("--max-aor", type=float, default=35.0)
    args = parser.parse_args()

    catalog = load_catalog(args.catalog, min_aor_deg=args.min_aor, max_aor_deg=args.max_aor)
    by_id = {row.candidate_key: row for row in catalog}
    groups: dict[str, list[dict]] = {}
    parse_errors = 0
    with args.probes.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                key = str(record.get("powder_id", record.get("candidate_key", "")))
                nested = record.get("probes")
                if isinstance(nested, list):
                    groups.setdefault(key, []).extend(item for item in nested if isinstance(item, dict))
                else:
                    groups.setdefault(key, []).append(record)
            except Exception:
                parse_errors += 1

    missing = sorted(key for key in groups if key not in by_id)
    present = [key for key in groups if key in by_id]
    probe_counts = {key: len(rows) for key, rows in groups.items() if key in by_id}
    valid_counts = {
        key: sum(bool(item.get("valid", True)) and bool(item.get("macro_completed", True)) for item in rows)
        for key, rows in groups.items() if key in by_id
    }
    valid5 = [key for key, count in valid_counts.items() if count >= 5]
    angle_diffs = []
    for key in present:
        catalog_angle = by_id[key].angle_deg
        # The AoR is stored on the enclosing JSONL record, so compare it by
        # reading the source records once more below.
        pass
    with args.probes.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            key = str(record.get("powder_id", record.get("candidate_key", "")))
            if key in by_id and record.get("aor_deg") is not None:
                angle_diffs.append(abs(float(record["aor_deg"]) - by_id[key].angle_deg))

    result = {
        "catalog_rows_15_35": len(catalog),
        "endpoint_unique_ids": len(groups),
        "endpoint_records": sum(len(rows) for rows in groups.values()),
        "catalog_ids_with_endpoint_data": len(present),
        "catalog_coverage_fraction": len(present) / len(catalog),
        "missing_catalog_ids": len(missing),
        "parse_errors": parse_errors,
        "probe_count_histogram": dict(sorted(Counter(probe_counts.values()).items())),
        "valid_probe_count_histogram": dict(sorted(Counter(valid_counts.values()).items())),
        "ids_with_at_least_5_valid_probes": len(valid5),
        "angle_max_abs_diff_deg": max(angle_diffs, default=0.0),
        "sample_ids": valid5[:5],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
