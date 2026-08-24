#!/usr/bin/env python3
"""Build one immutable DREAM baseline package for repeatable demo runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dream.baseline import build_baseline_package  # noqa: E402


def optional_asset(assets: dict[str, Path], role: str, raw: str) -> None:
    if raw:
        assets[role] = Path(raw).expanduser().resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--package-id", required=True)
    parser.add_argument("--semantic-map", required=True)
    parser.add_argument("--scene-graph", required=True)
    parser.add_argument("--nav-map-yaml", required=True)
    parser.add_argument("--nav-map-pgm", required=True)
    parser.add_argument("--object-registry", default="")
    parser.add_argument("--lidar-map", default="")
    parser.add_argument("--lidar-trajectory", default="")
    parser.add_argument("--alignment", default="")
    parser.add_argument("--camera-extrinsics", default="")
    parser.add_argument("--qa-report", default="")
    parser.add_argument("--colmap-frames", default="")
    parser.add_argument("--map-frame", default="map")
    parser.add_argument("--source-note", default="")
    parser.add_argument("--keep-writable", action="store_true")
    args = parser.parse_args()

    assets: dict[str, Path] = {
        "semantic_map": Path(args.semantic_map).expanduser().resolve(),
        "scene_graph": Path(args.scene_graph).expanduser().resolve(),
        "nav_map_yaml": Path(args.nav_map_yaml).expanduser().resolve(),
        "nav_map_pgm": Path(args.nav_map_pgm).expanduser().resolve(),
    }
    for role, raw in (
        ("object_registry", args.object_registry),
        ("lidar_map", args.lidar_map),
        ("lidar_trajectory", args.lidar_trajectory),
        ("alignment", args.alignment),
        ("camera_extrinsics", args.camera_extrinsics),
        ("qa_report", args.qa_report),
        ("colmap_frames", args.colmap_frames),
    ):
        optional_asset(assets, role, raw)

    destination = Path(args.output_root).expanduser().resolve() / args.package_id
    manifest = build_baseline_package(
        destination,
        assets=assets,
        map_frame=args.map_frame,
        source_metadata={
            "note": args.source_note,
            "alignment_supplied": bool(args.alignment),
            "lidar_3d_map_supplied": bool(args.lidar_map),
            "demo_ready": bool(args.alignment and args.lidar_map),
        },
        make_read_only=not args.keep_writable,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[baseline] created immutable package: {destination}")


if __name__ == "__main__":
    main()

