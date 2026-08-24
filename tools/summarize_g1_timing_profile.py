#!/usr/bin/env python3
"""Summarize per-keyframe timing logs from live_g1_dream_mapping.py."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "timing_profile",
        help="Path to timing_profile.jsonl, or a live mapping output directory containing it.",
    )
    parser.add_argument("--top", type=int, default=12)
    return parser.parse_args()


def resolve_timing_path(path_text: str) -> Path:
    path = Path(path_text).expanduser().resolve()
    if path.is_dir():
        path = path / "timing_profile.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing timing profile: {path}")
    return path


def read_records(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def main() -> None:
    args = parse_args()
    path = resolve_timing_path(args.timing_profile)
    records = read_records(path)
    if not records:
        raise RuntimeError(f"No timing records in {path}")

    values: dict[str, list[float]] = defaultdict(list)
    bottlenecks: Counter[str] = Counter()
    for record in records:
        timings = record.get("timings", {})
        per_stage = {
            key: float(value)
            for key, value in timings.items()
            if key.endswith("_sec")
            and key not in {"total_sec", "total_with_status_sec"}
            and value is not None
        }
        if per_stage:
            bottlenecks[max(per_stage.items(), key=lambda item: item[1])[0].replace("_sec", "")] += 1
        for key, value in timings.items():
            if key.endswith("_sec") and value is not None:
                values[key].append(float(value))

    print(f"[timing profile] {path}")
    print(f"frames: {len(records)}")
    print("\n[bottleneck count]")
    for name, count in bottlenecks.most_common():
        print(f"  {name:24s} {count:5d}")

    print("\n[stage seconds]")
    rows = []
    for key, series in values.items():
        arr = np.asarray(series, dtype=np.float64)
        rows.append(
            (
                float(np.mean(arr)),
                key,
                float(np.median(arr)),
                float(np.percentile(arr, 95)),
                float(np.max(arr)),
            )
        )
    for mean, key, p50, p95, max_value in sorted(rows, reverse=True)[: max(1, args.top)]:
        print(f"  {key:28s} mean={mean:7.3f} p50={p50:7.3f} p95={p95:7.3f} max={max_value:7.3f}")

    latest = records[-1]
    timings = latest.get("timings", {})
    print("\n[latest]")
    print(f"  obs_id: {latest.get('obs_id')}")
    print(f"  semantic_points: {latest.get('semantic_points')}")
    for key in ["total_with_status_sec", "dream_process_rgbd_sec", "spin_once_sec", "rerun_sec", "frame_dump_sec"]:
        if key in timings:
            print(f"  {key}: {timings[key]}")


if __name__ == "__main__":
    main()
