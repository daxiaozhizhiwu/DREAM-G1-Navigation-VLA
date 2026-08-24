#!/usr/bin/env python3
"""Create a bounded FoundationPose recovery surface from a table scene node.

The default output is a perception-derived candidate.  ``--surveyed`` is only
accepted with explicit measured overrides, so an inferred bounding box cannot
silently become formal calibration evidence.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def parse_pair(value: str) -> list[float]:
    items = [float(item.strip()) for item in value.split(",") if item.strip()]
    if len(items) != 2 or not all(math.isfinite(item) for item in items):
        raise argparse.ArgumentTypeError("expected two finite comma-separated values")
    return items


def load_node(path: Path, object_id: str) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    nodes = payload.get("nodes") if isinstance(payload, dict) else None
    if isinstance(nodes, dict):
        node = nodes.get(object_id)
    elif isinstance(nodes, list):
        node = next(
            (
                value
                for value in nodes
                if isinstance(value, dict)
                and str(value.get("object_id") or value.get("node_id")) == object_id
            ),
            None,
        )
    else:
        node = None
    if not isinstance(node, dict):
        raise KeyError(f"table object not found: {object_id}")
    if str(node.get("class_name") or "").lower() != "table":
        raise ValueError(f"support object must be table, got {node.get('class_name')!r}")
    return node


def finite_vector(node: dict[str, Any], key: str, length: int) -> list[float]:
    raw = node.get(key)
    if not isinstance(raw, list) or len(raw) != length:
        raise ValueError(f"table node has no {length}-value {key}")
    value = [float(item) for item in raw]
    if not all(math.isfinite(item) for item in value):
        raise ValueError(f"table {key} contains non-finite values")
    return value


def inferred_support_z(node: dict[str, Any]) -> float:
    candidates = [
        node.get("support_surface_z"),
        (node.get("evidence") or {}).get("support_surface_z")
        if isinstance(node.get("evidence"), dict)
        else None,
        ((node.get("evidence") or {}).get("geometry_stats") or {}).get(
            "support_surface_z"
        )
        if isinstance((node.get("evidence") or {}).get("geometry_stats"), dict)
        else None,
    ]
    for raw in candidates:
        if raw is None:
            continue
        value = float(raw)
        if math.isfinite(value):
            return value
    raise ValueError("table node has no finite support_surface_z estimate")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-graph", required=True, type=Path)
    parser.add_argument("--object-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--shape",
        choices=("rectangle", "circle"),
        default="rectangle",
        help="Measured tabletop footprint; circle uses --override-radius-m.",
    )
    parser.add_argument("--padding-m", type=float, default=0.08)
    parser.add_argument("--maximum-height-above-support-m", type=float, default=0.50)
    parser.add_argument("--surveyed", action="store_true")
    parser.add_argument("--override-center-xy", type=parse_pair)
    parser.add_argument("--override-size-xy", type=parse_pair)
    parser.add_argument("--override-radius-m", type=float)
    parser.add_argument("--override-surface-z", type=float)
    parser.add_argument("--confirmation-note")
    args = parser.parse_args()
    source = args.scene_graph.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing existing output: {output}")
    if not math.isfinite(args.padding_m) or args.padding_m < 0.0:
        parser.error("--padding-m must be finite and non-negative")
    if (
        not math.isfinite(args.maximum_height_above_support_m)
        or args.maximum_height_above_support_m <= 0.0
    ):
        parser.error("--maximum-height-above-support-m must be positive")

    node = load_node(source, args.object_id)
    bbox_min = finite_vector(node, "bbox_min", 3)
    bbox_max = finite_vector(node, "bbox_max", 3)
    if any(upper <= lower for lower, upper in zip(bbox_min, bbox_max)):
        raise ValueError("table bounding box is empty")
    inferred_center = [
        (bbox_min[0] + bbox_max[0]) * 0.5,
        (bbox_min[1] + bbox_max[1]) * 0.5,
    ]
    inferred_size = [
        bbox_max[0] - bbox_min[0] + 2.0 * args.padding_m,
        bbox_max[1] - bbox_min[1] + 2.0 * args.padding_m,
    ]
    inferred_z = inferred_support_z(node)

    required_footprint = (
        args.override_radius_m
        if args.shape == "circle"
        else args.override_size_xy
    )
    overrides = (args.override_center_xy, required_footprint, args.override_surface_z)
    if args.surveyed and (
        any(value is None for value in overrides)
        or not str(args.confirmation_note or "").strip()
    ):
        parser.error(
            "--surveyed requires measured center, footprint, surface Z and --confirmation-note"
        )
    center = list(args.override_center_xy or inferred_center)
    inferred_radius = 0.25 * (inferred_size[0] + inferred_size[1])
    if args.shape == "circle":
        radius = float(
            inferred_radius
            if args.override_radius_m is None
            else args.override_radius_m
        )
        size = [2.0 * radius, 2.0 * radius]
    else:
        radius = None
        size = list(args.override_size_xy or inferred_size)
    surface_z = float(
        inferred_z if args.override_surface_z is None else args.override_surface_z
    )
    if not all(math.isfinite(value) for value in center + size + [surface_z]):
        raise ValueError("support geometry contains non-finite values")
    if any(value <= 0.0 for value in size):
        raise ValueError("support size must be positive")
    if any(value < 0.25 or value > 6.0 for value in size):
        raise ValueError(
            f"table XY size {size} is outside [0.25, 6.0] m; select the correct node"
        )

    report = {
        "schema_version": "dream/support-surface/v1",
        "surface_id": args.object_id,
        "frame_id": "map",
        "readiness": "surveyed" if args.surveyed else "perception_candidate",
        "center_xy_m": center,
        "footprint_shape": args.shape,
        "size_xy_m": size,
        "surface_z_m": surface_z,
        "maximum_height_above_support_m": args.maximum_height_above_support_m,
        "source": "scene_graph_table_plus_explicit_measurement"
        if args.surveyed
        else "scene_graph_table_candidate",
        "source_scene_graph": str(source),
        "source_object_id": args.object_id,
        "inferred_geometry": {
            "center_xy_m": inferred_center,
            "size_xy_m": inferred_size,
            "radius_m": inferred_radius,
            "surface_z_m": inferred_z,
            "padding_m": args.padding_m,
        },
        "explicit_measurement_overrides": args.surveyed,
        "confirmation_note": args.confirmation_note,
        "real_world_calibration_claim": bool(args.surveyed),
    }
    if radius is not None:
        report["radius_m"] = radius
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
