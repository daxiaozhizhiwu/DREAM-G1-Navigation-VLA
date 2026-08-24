#!/usr/bin/env python3
"""Write proxy scene snapshots to a Rerun timeline without starting Kit."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.scene_snapshot import SceneTwinSnapshot  # noqa: E402


def stable_color(name: str) -> list[int]:
    digest = hashlib.sha1(name.encode("utf-8")).digest()
    return [70 + int(component * 185 / 255) for component in digest[:3]]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True, type=Path, action="append")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--show-labels", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite Rerun recording: {args.output}")
    snapshots = [SceneTwinSnapshot.load(path) for path in args.snapshot]
    if any(right.seq <= left.seq for left, right in zip(snapshots, snapshots[1:])):
        raise ValueError("snapshot arguments must be in strictly increasing seq order")

    import rerun as rr

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rr.init("DREAM_object_level_scene_twin")
    rr.save(args.output)
    summary_lines = [
        "# DREAM object-level scene twin proxy timeline",
        "",
        "- Geometry is observed OBB/AABB proxy data, not registered Mesh/USD assets.",
        "- Timeline values are saved scene-graph sequence IDs, not a measured live update rate.",
    ]
    for snapshot in snapshots:
        rr.set_time("scene_graph_seq", sequence=snapshot.seq)
        objects = list(snapshot.objects)
        rr.log(
            "/world/twin_proxy_boxes",
            rr.Boxes3D(
                centers=[item.position_m for item in objects],
                sizes=[item.proxy.size_m for item in objects],
                quaternions=[item.quaternion_xyzw for item in objects],
                colors=[stable_color(item.semantic_class) for item in objects],
                labels=[f"{item.object_id}\n{item.semantic_class}" for item in objects],
                show_labels=args.show_labels,
                fill_mode="solid",
            ),
        )
        rr.log(
            "/world/twin_proxy_centers",
            rr.Points3D(
                positions=[item.position_m for item in objects],
                colors=[stable_color(item.semantic_class) for item in objects],
                radii=0.04,
                labels=[item.object_id for item in objects],
                show_labels=args.show_labels,
            ),
        )
        classes = Counter(item.semantic_class for item in objects)
        summary_lines.append(
            f"- seq {snapshot.seq}: {len(objects)} objects; classes={dict(sorted(classes.items()))}"
        )
    rr.log(
        "/summary",
        rr.TextDocument("\n".join(summary_lines), media_type=rr.MediaType.MARKDOWN),
        static=True,
    )
    report = {
        "schema_version": "dream/scene-twin-rerun-report/v1",
        "output": str(args.output.resolve()),
        "snapshots": len(snapshots),
        "snapshot_seqs": [snapshot.seq for snapshot in snapshots],
        "object_counts": [len(snapshot.objects) for snapshot in snapshots],
        "geometry": "observed_proxy_not_asset",
        "performance_claim": False,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
