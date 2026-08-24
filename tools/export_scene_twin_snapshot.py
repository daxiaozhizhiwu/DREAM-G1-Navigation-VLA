#!/usr/bin/env python3
"""Export a non-scripted PBD scene graph as metric simulator proxies."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.scene_snapshot import (  # noqa: E402
    scene_graph_to_snapshot,
    write_scene_snapshot,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-graph", required=True, type=Path)
    parser.add_argument("--seq", required=True, type=int)
    parser.add_argument("--stamp-ns", type=int)
    parser.add_argument("--frame-id", default="map")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    snapshot = scene_graph_to_snapshot(
        args.scene_graph,
        seq=args.seq,
        stamp_ns=args.stamp_ns,
        frame_id=args.frame_id,
    )
    output = write_scene_snapshot(snapshot, args.output)
    report = {
        "schema_version": "dream/scene-twin-export-report/v1",
        "snapshot_id": snapshot.snapshot_id,
        "objects": len(snapshot.objects),
        "exclusions": len(snapshot.exclusions),
        "identity_sources": sorted({item.identity_source for item in snapshot.objects}),
        "output": str(output.resolve()),
        "scripted_demo": snapshot.scripted_demo,
        "asset_readiness": "proxy_only_no_registered_mesh_usd",
        "performance_claim": False,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
