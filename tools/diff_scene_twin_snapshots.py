#!/usr/bin/env python3
"""Diff two validated scene snapshots into TwinEvent JSONL."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.scene_diff import diff_scene_snapshots, write_events_jsonl  # noqa: E402
from dream.twin.scene_snapshot import SceneTwinSnapshot  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--previous", required=True, type=Path)
    parser.add_argument("--current", required=True, type=Path)
    parser.add_argument("--start-event-seq", type=int, default=0)
    parser.add_argument("--translation-threshold-m", type=float, default=0.05)
    parser.add_argument("--rotation-threshold-deg", type=float, default=5.0)
    parser.add_argument("--size-threshold-m", type=float, default=0.05)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    previous = SceneTwinSnapshot.load(args.previous)
    current = SceneTwinSnapshot.load(args.current)
    events = diff_scene_snapshots(
        previous,
        current,
        start_event_seq=args.start_event_seq,
        translation_threshold_m=args.translation_threshold_m,
        rotation_threshold_rad=math.radians(args.rotation_threshold_deg),
        size_threshold_m=args.size_threshold_m,
    )
    output = write_events_jsonl(events, args.output)
    report = {
        "schema_version": "dream/scene-twin-diff-report/v1",
        "status": "PASS",
        "previous_snapshot_id": previous.snapshot_id,
        "current_snapshot_id": current.snapshot_id,
        "previous_object_count": len(previous.objects),
        "current_object_count": len(current.objects),
        "events": len(events),
        "event_types": dict(sorted(Counter(e.type.value for e in events).items())),
        "output": str(output.resolve()),
        "interpretation": "scene_graph_delta_not_physical_ground_truth",
        "performance_claim": False,
    }
    if args.report is not None:
        if args.report.exists():
            raise FileExistsError(f"refusing to overwrite report: {args.report}")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
