#!/usr/bin/env python3
"""Validate that an online simulated RGB-D nvblox mesh matches its source scene."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.nvblox_geometry_quality import audit_mesh_ground_geometry  # noqa: E402
from dream.twin.pose_validation_demo import TABLE_SIZE_M, TABLE_SURFACE_Z_M  # noqa: E402


def load_report(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"report is not a JSON object: {path}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh-ply", required=True, type=Path)
    parser.add_argument("--rgbd-bridge-report", required=True, type=Path)
    parser.add_argument("--mesh-stream-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--scene-profile",
        choices=("tabletop", "room_scan"),
        default="tabletop",
    )
    parser.add_argument("--maximum-ground-height-error-m", type=float, default=0.03)
    parser.add_argument("--maximum-table-height-error-m", type=float, default=0.03)
    parser.add_argument("--minimum-table-top-vertices", type=int, default=200)
    parser.add_argument("--maximum-static-mesh-height-m", type=float, default=0.80)
    args = parser.parse_args()
    paths = [
        args.mesh_ply.expanduser().resolve(),
        args.rgbd_bridge_report.expanduser().resolve(),
        args.mesh_stream_report.expanduser().resolve(),
    ]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite report: {output}")

    mesh = trimesh.load(paths[0], force="mesh", process=False)
    vertices = np.asarray(mesh.vertices, dtype=np.float64).reshape((-1, 3))
    faces = np.asarray(mesh.faces, dtype=np.int64).reshape((-1, 3))
    ground = audit_mesh_ground_geometry(vertices, faces)
    plane = ground.get("plane") or {}
    normal = np.asarray(plane.get("normal") or [0.0, 0.0, 0.0], dtype=np.float64)
    offset = float(plane.get("offset_m") or 0.0)
    ground_z_at_origin = (
        None if abs(float(normal[2])) < 1.0e-9 else -offset / float(normal[2])
    )

    half_x = float(TABLE_SIZE_M[0]) / 2.0
    half_y = float(TABLE_SIZE_M[1]) / 2.0
    table_region = (
        (np.abs(vertices[:, 0]) <= half_x + 0.04)
        & (np.abs(vertices[:, 1] - 0.04) <= half_y + 0.04)
        & (np.abs(vertices[:, 2] - TABLE_SURFACE_Z_M) <= 0.04)
    )
    table_heights = vertices[table_region, 2]
    table_height_median = (
        None if not len(table_heights) else float(np.median(table_heights))
    )
    bridge = load_report(paths[1])
    stream = load_report(paths[2])
    extent = np.ptp(vertices, axis=0) if len(vertices) else np.zeros(3)
    maximum_z = None if not len(vertices) else float(np.max(vertices[:, 2]))
    central_dynamic_region = (
        (np.abs(vertices[:, 0]) <= 0.48)
        & (np.abs(vertices[:, 1] - 0.04) <= 0.38)
        & (vertices[:, 2] > args.maximum_static_mesh_height_m)
    )
    central_dynamic_vertices = int(np.count_nonzero(central_dynamic_region))
    checks = {
        "online_rgbd_bridge_passed": bridge.get("status") == "PASS",
        "rgbd_source_is_omnigibson_sensor": bridge.get("source")
        == "omnigibson_synthetic_rgbd",
        "rgbd_ground_truth_not_consumed": bridge.get("ground_truth_consumed") is False,
        "rgbd_frames_published": int(bridge.get("published_frames", 0)) > 0,
        "online_mesh_stream_passed": stream.get("status") == "PASS",
        "mesh_source_is_online_simulated_rgbd": stream.get("source")
        == "simulated_rgbd",
        "mesh_updates_received": int(stream.get("received_updates", 0)) > 0,
        "mesh_has_triangles": len(vertices) > 0 and len(faces) > 0,
        "coherent_horizontal_ground": ground.get("status") == "PASS",
        "ground_height_matches_source": ground_z_at_origin is not None
        and abs(ground_z_at_origin) <= args.maximum_ground_height_error_m,
        "floor_has_source_scene_coverage": (
            float(extent[0]) >= (5.4 if args.scene_profile == "room_scan" else 3.0)
            and float(extent[1]) >= (4.4 if args.scene_profile == "room_scan" else 1.5)
        ),
        "table_top_reconstructed": len(table_heights) >= args.minimum_table_top_vertices,
        "table_height_matches_source": table_height_median is not None
        and abs(table_height_median - TABLE_SURFACE_Z_M)
        <= args.maximum_table_height_error_m,
        "dynamic_cans_excluded_from_static_mesh": (
            central_dynamic_vertices <= 100
            if args.scene_profile == "room_scan"
            else maximum_z is not None
            and maximum_z <= args.maximum_static_mesh_height_m
        ),
    }
    if args.scene_profile == "room_scan":
        checks.update(
            {
                "room_wall_height_reconstructed": maximum_z is not None
                and maximum_z >= 2.20,
                "full_room_xy_extent_reconstructed": float(extent[0]) >= 5.4
                and float(extent[1]) >= 4.4,
            }
        )
    report = {
        "schema_version": "dream/sim-nvblox-scene-quality/v1",
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "mesh_ply": str(paths[0]),
        "vertices": int(len(vertices)),
        "triangles": int(len(faces)),
        "bounds_m": [vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
        "extent_m": extent.astype(float).tolist(),
        "ground_z_at_origin_m": ground_z_at_origin,
        "table_surface_expected_z_m": TABLE_SURFACE_Z_M,
        "table_surface_median_z_m": table_height_median,
        "table_top_vertices": int(len(table_heights)),
        "maximum_mesh_z_m": maximum_z,
        "scene_profile": args.scene_profile,
        "central_dynamic_region_vertices": central_dynamic_vertices,
        "dynamic_geometry_policy": (
            "depth-only tabletop proposals removed before static nvblox integration"
        ),
        "ground_quality": ground,
        "rgbd_bridge": bridge,
        "mesh_stream": stream,
        "scope": (
            "measured offline-simulator validation of the online nvblox path; "
            "not a live G1 performance claim"
        ),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
