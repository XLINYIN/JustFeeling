"""Count completed candidate records and strict Plate4 powder selections."""
import argparse
import json
from collections import Counter
from pathlib import Path

from prepare_search import POWDER_NAMES, ROOT, output_path, read


def summarize(folder):
    plan = {row["candidate_key"] for row in
            (json.loads(line) for line in (folder / "plan.jsonl").read_text().splitlines())}
    finished = set()
    unique_parameters = set()
    bins = Counter({"25-30": 0, "30-35": 0, "35-40": 0})
    valid_fits = 0
    errors = 0
    for file in sorted((folder / "results").glob("shard_*/candidates/*.json")):
        if file.name.endswith(".error.json"):
            errors += 1
            continue
        result = read(file)
        key = result["candidate_key"]
        if key not in plan or key in finished or key != file.stem or result["status"] != "ok":
            raise ValueError(f"Unexpected or duplicate result: {file}")
        finished.add(key)
        fit = result["angle_of_repose"]
        valid_fits += bool(fit["quality_ok"])
        angle = fit.get("angle_deg")
        if not (fit["quality_ok"] and result["settled"] and angle is not None
                and 25 <= angle < 40 and result["stationary_fraction"] >= .95
                and fit["released_fraction"] >= .99 and fit["edge_coverage_fraction"] >= 1
                and fit["fit_bin_count"] >= 4 and fit["r_squared"] >= .98):
            continue
        params = result["parameters"]
        signature = tuple(params[k] for k in sorted(POWDER_NAMES | {"trimer_fraction"}))
        if signature not in unique_parameters:
            lower = int(angle // 5) * 5
            bins[f"{lower}-{lower+5}"] += 1
            unique_parameters.add(signature)
    return dict(planned=len(plan), measured=len(finished), remaining=len(plan)-len(finished),
                error_files=errors, quality_ok=valid_fits, strict_unique_by_aor_deg=dict(bins))


if __name__ == "__main__":
    settings = read(ROOT / "search_config.json")["paired_search"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=output_path(settings, "forward"))
    print(json.dumps(summarize(parser.parse_args().folder), indent=2))
