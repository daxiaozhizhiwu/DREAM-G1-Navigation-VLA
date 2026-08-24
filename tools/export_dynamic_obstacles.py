#!/usr/bin/env python3
"""Export map-frame movable-object tracks from a DREAM scene graph."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.integration.dynamic_obstacles import build_dynamic_obstacle_snapshot  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-graph", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--stamp-sec", type=float, default=None)
    parser.add_argument("--map-frame-validated", action="store_true")
    parser.add_argument("--movable-classes", default="chair,office chair,cart,trolley,trash bin,person")
    parser.add_argument("--stale-after-sec", type=float, default=1.0)
    parser.add_argument("--expire-after-sec", type=float, default=3.0)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite: {args.output}")
    graph = json.loads(args.scene_graph.expanduser().resolve().read_text(encoding="utf-8"))
    previous = (
        json.loads(args.previous.expanduser().resolve().read_text(encoding="utf-8"))
        if args.previous is not None
        else None
    )
    snapshot = build_dynamic_obstacle_snapshot(
        graph,
        previous=previous,
        stamp_sec=time.time() if args.stamp_sec is None else args.stamp_sec,
        map_frame_validated=args.map_frame_validated,
        movable_classes=[value.strip() for value in args.movable_classes.split(",") if value.strip()],
        stale_after_sec=args.stale_after_sec,
        expire_after_sec=args.expire_after_sec,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(snapshot, indent=2, ensure_ascii=False))
    return 0 if snapshot["ready_for_navigation"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
