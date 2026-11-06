#!/usr/bin/env python3
"""Read-only monitor for the 0.3 mm weighing training logs.

The monitor never inspects processes and never writes to the training run.
Use ``--watch`` in a second terminal to print a new snapshot periodically.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any


def _stamp(path: Path) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(path.stat().st_mtime))
    except FileNotFoundError:
        return "missing"


def _read_rows(log_dir: Path) -> list[tuple[int, int, int, dict[str, Any]]]:
    rows: list[tuple[int, int, int, dict[str, Any]]] = []
    for path in sorted(log_dir.glob("episodes_rank*.jsonl")):
        try:
            rank = int(path.stem.split("rank", 1)[1])
        except (IndexError, ValueError):
            continue
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle):
                    try:
                        record = json.loads(line)
                        if record.get("error_basis") != "reset_initial_mass":
                            continue
                        if float(record.get("initial_mass_kg", 0)) <= 0:
                            continue
                        error = float(record["relative_error"])
                        step = int(record.get("global_environment_steps", -1))
                        if not math.isfinite(error):
                            continue
                        rows.append((step, rank, line_number, record))
                    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                        # A line can be temporarily incomplete while a worker
                        # is appending it.  Ignore it until the next snapshot.
                        continue
        except FileNotFoundError:
            continue
    rows.sort(key=lambda item: (item[0], item[1], item[2]))
    return rows


def _percent(value: float) -> str:
    return f"{value * 100.0:.2f}%"


def _print_progress(log_dir: Path) -> None:
    paths = sorted(log_dir.glob("progress_rank*.json"))
    if not paths:
        print("progress: no progress snapshots yet")
        return
    for path in paths:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            history = record.get("curriculum_error_history", [])
            print(
                f"progress {path.name}: stage={record.get('curriculum_stage')} "
                f"batch={record.get('curriculum_batch_index')} "
                f"history={len(history)} mtime={_stamp(path)}"
            )
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            print(f"progress {path.name}: unreadable")


def _print_window(rows: list[tuple[int, int, int, dict[str, Any]]], window: int) -> None:
    if not rows:
        print("episodes: no valid episode records yet")
        return
    sample = rows[-min(window, len(rows)) :]
    errors = [float(item[3]["relative_error"]) for item in sample]
    targets = [float(item[3]["target_mass_kg"]) * 1.0e6 for item in sample]
    final_masses = [float(item[3]["mass_on_spoon_kg"]) * 1.0e6 for item in sample]
    initial_masses = [float(item[3]["initial_mass_kg"]) * 1.0e6 for item in sample]
    successful = sum(bool(item[3].get("success")) for item in sample)
    overshoots = sum(bool(item[3].get("overshoot")) for item in sample)
    timeouts = sum(bool(item[3].get("timeout")) for item in sample)
    print(
        f"recent {len(sample)} tasks: steps={sample[0][0]}..{sample[-1][0]} "
        f"mean_error/M0={_percent(statistics.mean(errors))} "
        f"median={_percent(statistics.median(errors))} "
        f"success(recorded)={successful}/{len(sample)} "
        f"overshoot={overshoots} timeout={timeouts}"
    )
    print(
        f"  reset_M0_mg: mean={statistics.mean(initial_masses):.2f} "
        f"range={min(initial_masses):.2f}..{max(initial_masses):.2f}; "
        f"  target_mg: mean={statistics.mean(targets):.2f} "
        f"range={min(targets):.2f}..{max(targets):.2f} "
        f"unique={len(set(round(value, 6) for value in targets))}; "
        f"final_mg: mean={statistics.mean(final_masses):.2f} "
        f"range={min(final_masses):.2f}..{max(final_masses):.2f}"
    )
    print("  remaining target / measured reset M0 bins:")
    for low in range(20, 80, 10):
        high = low + 10
        selected = [
            item
            for item in sample
            if low / 100.0 <= float(item[3]["target_mass_kg"]) / float(item[3]["initial_mass_kg"]) < high / 100.0 + (1e-7 if high == 80 else 0)
        ]
        if not selected:
            print(f"    {low:02d}-{high:02d}%: n=0")
            continue
        values = [float(item[3]["relative_error"]) for item in selected]
        print(
            f"    {low:02d}-{high:02d}%: n={len(values)} "
            f"mean={_percent(statistics.mean(values))} "
            f"success(recorded)={sum(bool(item[3].get('success')) for item in selected)}/{len(values)}"
        )
    print("  final error / M0 bins:")
    for low, high in ((0, .005), (.005, .01), (.01, .02), (.02, .05), (.05, float("inf"))):
        count = sum(low <= error < high for error in errors)
        print(f"    {_percent(low)}..{_percent(high)}: {count}")


def _print_rank_summary(rows: list[tuple[int, int, int, dict[str, Any]]]) -> None:
    if not rows:
        return
    by_rank: dict[int, list[tuple[int, int, int, dict[str, Any]]]] = {}
    for row in rows:
        by_rank.setdefault(row[1], []).append(row)
    for rank in sorted(by_rank):
        row = by_rank[rank][-1]
        record = row[3]
        print(
            f"rank {rank}: records={len(by_rank[rank])} "
            f"global_step={row[0]} gradient_step={record.get('gradient_steps')} "
            f"last_error={_percent(float(record['relative_error']))} "
            f"success={bool(record.get('success'))}"
        )


def _print_latest(rows: list[tuple[int, int, int, dict[str, Any]]], count: int) -> None:
    if not rows:
        return
    print(f"last {min(count, len(rows))} completed tasks:")
    for step, rank, _, record in rows[-count:]:
        print(
            f"  step={step:>6} rank={rank} env={record.get('env_id')} "
            f"M0={float(record['initial_mass_kg']) * 1.0e6:>8.2f}mg "
            f"target={float(record['target_mass_kg']) * 1.0e6:>8.2f}mg "
            f"final={float(record['mass_on_spoon_kg']) * 1.0e6:>8.2f}mg "
            f"error/M0={_percent(float(record['relative_error'])):>8} "
            f"success={bool(record.get('success'))} "
            f"timeout={bool(record.get('timeout'))}"
        )


def snapshot(run_dir: Path, window: int, latest: int) -> None:
    log_dir = run_dir / "logs"
    print("=" * 88)
    print(time.strftime("0.3 mm weighing log monitor | %Y-%m-%d %H:%M:%S %Z"))
    print(f"run_dir={run_dir}")
    _print_progress(log_dir)
    rows = _read_rows(log_dir)
    print(f"episode records total={len(rows)}")
    _print_window(rows, window)
    _print_rank_summary(rows)
    _print_latest(rows, latest)
    for path in sorted((run_dir / "checkpoints").glob("*")):
        if path.is_file():
            print(f"checkpoint {path.name}: mtime={_stamp(path)} size={path.stat().st_size}")
    for path in sorted((run_dir / "launcher_logs").glob("*.log")):
        print(f"log {path.name}: mtime={_stamp(path)} size={path.stat().st_size}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data/0p3mm/weighing_precision_v1",
        help="training output directory (default: this repository's 0.3 mm run)",
    )
    parser.add_argument("--window", type=int, default=200, help="number of recent tasks")
    parser.add_argument("--latest", type=int, default=8, help="number of task rows to print")
    parser.add_argument("--watch", action="store_true", help="repeat until Ctrl+C")
    parser.add_argument("--interval", type=float, default=30.0, help="watch interval in seconds")
    args = parser.parse_args()
    if args.window <= 0 or args.latest < 0 or args.interval <= 0:
        parser.error("window and interval must be positive; latest cannot be negative")
    while True:
        snapshot(args.run_dir.resolve(), args.window, args.latest)
        if not args.watch:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
