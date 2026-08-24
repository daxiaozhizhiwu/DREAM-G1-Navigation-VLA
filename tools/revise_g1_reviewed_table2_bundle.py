#!/usr/bin/env python3
"""Create an immutable reviewed bundle with an operator-corrected table2."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import time

import numpy as np


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_pickle(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)


def corrected_geometry(
    source: dict, center_xy: tuple[float, float], diameter_m: float
) -> dict:
    result = copy.deepcopy(source)
    z_min = float(result.get("z_min_m", 0.037179))
    z_max = float(result.get("z_max_m", 0.811901))
    result["oriented_bbox_xy"] = {
        "schema_version": "dream/oriented_bbox_xy/v1",
        "mode": "operator_screenshot_registered_round_table",
        "center_xy": [float(center_xy[0]), float(center_xy[1])],
        "major_axis_xy": [1.0, 0.0],
        "minor_axis_xy": [0.0, 1.0],
        "major_extent_m": float(diameter_m),
        "minor_extent_m": float(diameter_m),
        "z_min_m": z_min,
        "z_max_m": z_max,
        "height_m": z_max - z_min,
        "yaw_rad": 0.0,
        "operator_reviewed": True,
    }
    result["manual_review"] = {
        "schema_version": "dream/manual-oriented-bbox/v1",
        "center": [
            float(center_xy[0]),
            float(center_xy[1]),
            (z_min + z_max) * 0.5,
        ],
        "size": [float(diameter_m), float(diameter_m), z_max - z_min],
        "yaw_deg": 0.0,
        "review_status": "accepted",
        "notes": (
            "table2 center registered from operator red annotation; round "
            "diameter follows reviewed semantic extent"
        ),
    }
    result["operator_geometry_correction"] = {
        "schema_version": "dream/operator-table-geometry-correction/v1",
        "source_annotation": (
            "/home/dream/.codex/attachments/705c3667-939f-4432-a770-fa0efa379f42/"
            "codex-clipboard-59d54048-28b7-484a-a78e-55c9ced1f75e.png"
        ),
        "center_xy_m": [float(center_xy[0]), float(center_xy[1])],
        "diameter_m": float(diameter_m),
        "evidence": "operator screenshot registration plus live Coke-can/table observation",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bundle", required=True, type=Path)
    parser.add_argument("--output-bundle", required=True, type=Path)
    parser.add_argument("--output-asset-root", required=True, type=Path)
    parser.add_argument("--bundle-id", required=True)
    parser.add_argument("--center-xy", nargs=2, type=float, required=True)
    parser.add_argument("--diameter-m", type=float, required=True)
    args = parser.parse_args()
    if args.diameter_m <= 0.0:
        raise ValueError("diameter-m must be positive")

    source_bundle_path = args.source_bundle.expanduser().resolve()
    output_bundle_path = args.output_bundle.expanduser().resolve()
    output_root = args.output_asset_root.expanduser().resolve()
    if output_bundle_path.exists() or output_root.exists():
        raise FileExistsError("refusing to overwrite output bundle/assets")
    source_bundle = json.loads(source_bundle_path.read_text(encoding="utf-8"))
    source_root = Path(
        source_bundle["artifacts"]["scene_graph_json"]["path"]
    ).resolve().parents[1]
    staging = output_root.with_name(f".{output_root.name}.incomplete")
    if staging.exists():
        raise FileExistsError(staging)
    try:
        shutil.copytree(source_root, staging, copy_function=os.link)
        coarse = staging / "coarse"
        center_xy = tuple(float(value) for value in args.center_xy)
        diameter = float(args.diameter_m)
        radius = diameter * 0.5

        objects_pkl_path = coarse / "scene_objects.pkl"
        objects = pickle.loads(objects_pkl_path.read_bytes())
        table = next(item for item in objects if item.object_id == "table_2")
        z_min, z_max = float(table.bbox_min[2]), float(table.bbox_max[2])
        table.center = np.asarray(
            [center_xy[0], center_xy[1], (z_min + z_max) * 0.5],
            dtype=np.float32,
        )
        table.bbox_min = np.asarray(
            [center_xy[0] - radius, center_xy[1] - radius, z_min],
            dtype=np.float32,
        )
        table.bbox_max = np.asarray(
            [center_xy[0] + radius, center_xy[1] + radius, z_max],
            dtype=np.float32,
        )
        table.geometry_stats = corrected_geometry(
            table.geometry_stats, center_xy, diameter
        )
        table.version = int(table.version) + 1
        table.updated_at = time.time()
        atomic_pickle(objects_pkl_path, objects)
        atomic_json(
            coarse / "scene_objects.json",
            {"objects": [item.to_dict() for item in objects]},
        )

        graph_pkl_path = coarse / "scene_graph.pkl"
        graph = pickle.loads(graph_pkl_path.read_bytes())
        node = graph.nodes["table_2"]
        node.center = table.center.copy()
        node.bbox_min = table.bbox_min.copy()
        node.bbox_max = table.bbox_max.copy()
        node.evidence = copy.deepcopy(node.evidence)
        node.evidence["geometry_stats"] = copy.deepcopy(table.geometry_stats)
        node.evidence["human_reviewed"] = True
        graph.map_version = int(graph.map_version) + 1
        graph.updated_at = time.time()
        atomic_pickle(graph_pkl_path, graph)
        atomic_json(coarse / "scene_graph.json", graph.to_dict())

        review_path = coarse / "review_bundle.json"
        review = json.loads(review_path.read_text(encoding="utf-8"))
        review["revision"] = 4
        review["created_at"] = datetime.now().astimezone().isoformat(
            timespec="seconds"
        )
        review["operator_table2_correction"] = copy.deepcopy(
            table.geometry_stats["operator_geometry_correction"]
        )
        review.setdefault("paths", {})["scene_objects_pkl"] = str(
            output_root / "coarse/scene_objects.pkl"
        )
        review["paths"]["scene_objects_json"] = str(
            output_root / "coarse/scene_objects.json"
        )
        review["paths"]["scene_graph_pkl"] = str(
            output_root / "coarse/scene_graph.pkl"
        )
        review["paths"]["scene_graph_json"] = str(
            output_root / "coarse/scene_graph.json"
        )
        atomic_json(review_path, review)

        os.replace(staging, output_root)
        artifacts = {}
        for name, spec in source_bundle["artifacts"].items():
            old_path = Path(spec["path"]).resolve()
            target = output_root / old_path.relative_to(source_root)
            artifacts[name] = {"path": str(target), "sha256": digest(target)}
        result = copy.deepcopy(source_bundle)
        result["bundle_id"] = args.bundle_id
        result["created_at"] = datetime.now().astimezone().isoformat(
            timespec="seconds"
        )
        result["created_from_review_revision"] = 4
        result["artifacts"] = artifacts
        result["reviewed_inventory"]["tables"] = [
            {
                "object_id": item.object_id,
                "center_xyz_m": item.center.astype(float).tolist(),
                "size_lwh_m": item.extent.astype(float).tolist(),
                "support_surface_z_m": item.geometry_stats.get(
                    "support_surface_z"
                ),
            }
            for item in objects
            if item.class_name == "table"
        ]
        result["operator_table2_correction"] = copy.deepcopy(
            table.geometry_stats["operator_geometry_correction"]
        )
        result["reviewed_scene_mesh"]["extraction_report"] = str(
            output_root / "scene_mesh/nvblox_mesh_reviewed.json"
        )
        result["reviewed_semantic_occupancy_map"]["yaml"] = artifacts[
            "reviewed_nav_map_yaml"
        ]["path"]
        result["reviewed_semantic_occupancy_map"]["pgm"] = artifacts[
            "reviewed_nav_map_pgm"
        ]["path"]
        atomic_json(output_bundle_path, result)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        if output_root.exists() and not output_bundle_path.exists():
            shutil.rmtree(output_root)
        raise
    print(
        json.dumps(
            {
                "status": "PASS",
                "bundle": str(output_bundle_path),
                "asset_root": str(output_root),
                "center_xy_m": list(center_xy),
                "diameter_m": diameter,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
