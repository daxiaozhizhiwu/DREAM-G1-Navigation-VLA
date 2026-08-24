#!/usr/bin/env python3
"""Plan one or more map-safe camera viewpoints that cover a fixture top surface."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dream.navigation.viewpoint import (  # noqa: E402
    camera_from_config,
    fixture_from_graph,
    load_occupancy_map,
    plan_fixture_viewpoints,
)


def parse_xyt(raw: str) -> tuple[float, float, float] | None:
    if not raw:
        return None
    values = [float(value.strip()) for value in raw.split(",")]
    if len(values) != 3:
        raise ValueError("--robot-xyt must be x,y,yaw_rad")
    return values[0], values[1], values[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-graph", required=True)
    parser.add_argument("--fixture-id", required=True)
    parser.add_argument("--map-yaml", required=True)
    parser.add_argument("--camera-config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--robot-xyt", default="")
    parser.add_argument("--standoff-m", type=float, default=0.75)
    parser.add_argument("--angle-samples", type=int, default=48)
    parser.add_argument("--robot-radius-m", type=float, default=0.46)
    parser.add_argument("--safety-margin-m", type=float, default=0.10)
    parser.add_argument("--required-coverage", type=float, default=0.90)
    parser.add_argument("--max-views", type=int, default=3)
    parser.add_argument("--allow-partial-views", action="store_true")
    parser.add_argument("--minimum-view-coverage", type=float, default=0.08)
    args = parser.parse_args()

    fixture = fixture_from_graph(args.scene_graph, args.fixture_id)
    occupancy = load_occupancy_map(args.map_yaml)
    camera = camera_from_config(args.camera_config)
    result = plan_fixture_viewpoints(
        fixture,
        occupancy,
        camera,
        robot_xyt=parse_xyt(args.robot_xyt),
        standoff_m=args.standoff_m,
        angle_samples=args.angle_samples,
        robot_radius_m=args.robot_radius_m,
        safety_margin_m=args.safety_margin_m,
        required_coverage=args.required_coverage,
        max_views=args.max_views,
        allow_partial_views=args.allow_partial_views,
        minimum_view_coverage=args.minimum_view_coverage,
        support_focus_classes="table",
    )
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("ok", "fixture_id", "combined_surface_coverage", "selected_viewpoints")}, indent=2, ensure_ascii=False))
    if not result["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
