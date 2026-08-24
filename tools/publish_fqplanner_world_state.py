#!/usr/bin/env python3
"""Publish one validated DREAM world-state snapshot for FQPlanner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.integration.fqplanner import FQPlannerPublisher  # noqa: E402


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--run-dir", required=True, help="DREAM live mapping output directory.")
    result.add_argument("--export-dir", default="", help="Defaults to RUN/fqplanner_export.")
    result.add_argument("--scene-graph", default="", help="Defaults to RUN/total_scene_graph_latest.json.")
    result.add_argument("--map-yaml", default="", help="Optional external navigation map YAML, for example a lidar map.")
    result.add_argument("--map-pgm", default="", help="Optional external navigation map PGM.")
    result.add_argument("--pose-json", default="", help="Optional robot pose JSON in the external map frame.")
    result.add_argument("--map-session-id", default="", help="Defaults to the run directory name.")
    result.add_argument("--support-classes", default="table,fridge")
    result.add_argument("--validation-spacing-m", type=float, default=0.20)
    result.add_argument("--validation-clearance-m", type=float, default=0.25)
    result.add_argument("--validation-min-distance-m", type=float, default=0.10)
    result.add_argument("--validation-max-reach-m", type=float, default=0.90)
    result.add_argument("--map-crop-padding-m", type=float, default=2.0)
    result.add_argument("--pose-stale-sec", type=float, default=2.0)
    result.add_argument(
        "--map-frame-validated",
        action="store_true",
        help="Explicitly certify that scene graph and navigation map share frame=map.",
    )
    result.add_argument(
        "--movable-classes",
        default="chair,office chair,cart,trolley,trash bin,person",
    )
    result.add_argument("--base-url", default="http://<DREAM_HOST_IP>:8000")
    result.add_argument("--nav-url", default="http://<NAVIGATION_HOST_IP>:5102")
    return result


def make_publisher(args: argparse.Namespace) -> FQPlannerPublisher:
    run_dir = Path(args.run_dir).expanduser().resolve()
    export_dir = Path(args.export_dir).expanduser().resolve() if args.export_dir else run_dir / "fqplanner_export"
    graph = Path(args.scene_graph).expanduser().resolve() if args.scene_graph else None
    support_classes = tuple(item.strip() for item in args.support_classes.split(",") if item.strip())
    return FQPlannerPublisher(
        run_dir=run_dir,
        export_dir=export_dir,
        scene_graph_path=graph,
        map_yaml_path=Path(args.map_yaml).expanduser().resolve() if args.map_yaml else None,
        map_pgm_path=Path(args.map_pgm).expanduser().resolve() if args.map_pgm else None,
        pose_json_path=Path(args.pose_json).expanduser().resolve() if args.pose_json else None,
        map_session_id=args.map_session_id,
        support_classes=support_classes,
        validation_spacing_m=args.validation_spacing_m,
        validation_clearance_m=args.validation_clearance_m,
        validation_min_distance_m=args.validation_min_distance_m,
        validation_max_reach_m=args.validation_max_reach_m,
        map_crop_padding_m=args.map_crop_padding_m,
        pose_stale_after_sec=args.pose_stale_sec,
        advertised_base_url=args.base_url,
        advertised_nav_url=args.nav_url,
        map_frame_validated=True if args.map_frame_validated else None,
        movable_classes=tuple(
            value.strip() for value in args.movable_classes.split(",") if value.strip()
        ),
    )


def main() -> None:
    args = parser().parse_args()
    publisher = make_publisher(args)
    manifest = publisher.publish()
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[fqplanner] export ready: {publisher.export_dir}")


if __name__ == "__main__":
    main()
