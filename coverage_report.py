"""Report AoR coverage across the whole range and on matched 0.3 mm candidates."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path
from prepare_search import ROOT, read


def group(angles):
    if not angles:
        return {"n": 0}
    bins = Counter(5 * math.floor(x / 5) for x in angles)
    return {"n": len(angles), "range_deg": [min(angles), max(angles)],
            "bins_deg": {f"{lo}-{lo+5}": bins[lo] for lo in sorted(bins)}}


def coverage(folder, min_r2):
    reference = read(ROOT / "reference/plate4_03_angles.json")
    with (folder / "plan.jsonl").open() as stream:
        plan = {r["candidate_key"]: r["paired_0p3mm_key"] for r in map(json.loads, stream)}
    seen = set()
    raw, accepted, old_matched, new_matched = [], [], [], []
    for path in (folder / "results").glob("shard_*/candidates/*.json"):
        if path.name.endswith(".error.json"):
            continue
        result = read(path)
        key = result["candidate_key"]
        if key in seen or key not in plan or key != path.stem or result["status"] != "ok":
            raise ValueError(f"Unexpected candidate: {path}")
        seen.add(key)
        fit = result["angle_of_repose"]
        angle = fit.get("angle_deg")
        if angle is None or not math.isfinite(angle) or fit.get("fit_bin_count", 0) < 4:
            continue
        raw.append(angle)
        if not fit["quality_ok"] or fit["r_squared"] < min_r2:
            continue
        accepted.append(angle)
        old = reference[plan[key]]
        if old["quality_ok"] and old["angle_deg"] is not None and old["r_squared"] >= min_r2:
            old_matched.append(old["angle_deg"])
            new_matched.append(angle)
    return {"planned": len(plan), "measured": len(seen), "extra_r2_min": min_r2,
            "all_computed_06": group(raw), "quality_pass_06": group(accepted),
            "both_pass_03": group(old_matched), "both_pass_06": group(new_matched)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=ROOT / "outputs/paired20k/forward")
    parser.add_argument("--min-r2", type=float, default=0., help="post hoc cut in addition to measurement quality checks")
    args = parser.parse_args()
    print(json.dumps(coverage(args.folder, args.min_r2), indent=2))
