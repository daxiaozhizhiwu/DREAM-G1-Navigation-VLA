#!/usr/bin/env python3
"""Materialize an immutable coarse bundle from one committed manual review."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--revision", required=True, type=int)
    parser.add_argument("--bundle-id", required=True)
    parser.add_argument(
        "--asset-root",
        type=Path,
        default=ROOT / "demo_assets",
    )
    parser.add_argument(
        "--bundle-output",
        type=Path,
        default=ROOT / "configs/demo/g1_reviewed_coarse_next.json",
    )
    args = parser.parse_args()
    if not args.bundle_id or any(character.isspace() for character in args.bundle_id):
        raise ValueError("bundle-id must be a non-empty token without whitespace")
    run = args.run_dir.expanduser().resolve()
    revision = run / "manual_review/revisions" / f"rev_{args.revision:04d}"
    review_path = revision / "review_bundle.json"
    review = load(review_path)
    if review.get("review_complete") is not True:
        raise ValueError("manual review is not complete")
    semantic = Path(str((review.get("semantic_map") or {}).get("path") or "")).resolve()
    required = {
        "semantic_map": semantic,
        "scene_graph_json": revision / "scene_graph.json",
        "scene_graph_pkl": revision / "scene_graph.pkl",
        "scene_objects_json": revision / "scene_objects.json",
        "scene_objects_pkl": revision / "scene_objects.pkl",
        "review_bundle": review_path,
        "reviewed_nav_map_yaml": revision / "nav_map_reviewed.yaml",
        "reviewed_nav_map_pgm": revision / "nav_map_reviewed.pgm",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing reviewed artifacts: " + ", ".join(missing))
    destination = args.asset_root.expanduser().resolve() / args.bundle_id
    incomplete = destination.with_name(f".{destination.name}.incomplete")
    bundle_output = args.bundle_output.expanduser().resolve()
    if destination.exists() or incomplete.exists() or bundle_output.exists():
        raise FileExistsError("refusing to overwrite a bundle, incomplete staging dir, or contract")
    coarse = incomplete / "coarse"
    mesh_dir = incomplete / "scene_mesh"
    coarse.mkdir(parents=True)
    mesh_dir.mkdir(parents=True)
    copied: dict[str, Path] = {}
    try:
        for name, source in required.items():
            suffix = ".pkl" if name == "semantic_map" else source.suffix
            filename = "semantic_map_reviewed.pkl" if name == "semantic_map" else source.name
            target = coarse / filename
            shutil.copy2(source, target)
            copied[name] = target
        recording = run / "twin/active_object/twin/live/rerun/g1_live_fk.rrd"
        if not recording.is_file():
            raise FileNotFoundError(f"nvblox Rerun recording is missing: {recording}")
        mesh = mesh_dir / "nvblox_mesh_reviewed.npz"
        mesh_report = mesh_dir / "nvblox_mesh_reviewed.json"
        completed = subprocess.run(
            [
                "/home/dream/miniforge3/envs/dream/bin/python",
                str(ROOT / "tools/extract_nvblox_mesh_from_rerun.py"),
                "--recording", str(recording),
                "--output", str(mesh),
                "--report", str(mesh_report),
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        if completed.returncode != 0 or not mesh.is_file():
            raise RuntimeError("nvblox mesh extraction failed: " + completed.stdout[-2000:])
        copied["reviewed_nvblox_mesh"] = mesh
        objects_payload = load(copied["scene_objects_json"])
        objects = objects_payload.get("objects") or []
        counts = Counter(str(item.get("class_name") or "") for item in objects)
        tables = [item for item in objects if str(item.get("class_name") or "") == "table"]
        table_ids = sorted(str(item.get("object_id") or "") for item in tables)
        if table_ids != ["table_1", "table_2"]:
            raise ValueError(f"reviewed table IDs must be table_1/table_2, got {table_ids}")
        os.replace(incomplete, destination)
        final_artifacts = {
            name: {
                "path": str(destination / path.relative_to(incomplete)),
                "sha256": digest(destination / path.relative_to(incomplete)),
            }
            for name, path in copied.items()
        }
        bundle = {
            "schema_version": "dream/g1-demo-frozen-coarse-bundle/v1",
            "bundle_id": args.bundle_id,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "created_from_review_revision": int(args.revision),
            "source_run_dir": str(run),
            "coarse_mapping_policy": "frozen_read_only_no_online_coarse_rebuild",
            "frame_id": "map",
            "artifacts": final_artifacts,
            "reviewed_scene_mesh": {
                "frame_id": "map",
                "source": str(recording),
                "rendering_contract": "triangle_mesh_visual_only_no_collision",
                "extraction_report": str(destination / mesh_report.relative_to(incomplete)),
            },
            "reviewed_inventory": {
                "active_object_count": len(objects),
                "class_counts": dict(sorted(counts.items())),
                "table_ids": table_ids,
                "tables": [
                    {
                        "object_id": item.get("object_id"),
                        "center_xyz_m": item.get("center"),
                        "size_lwh_m": item.get("bbox_extent"),
                        "support_surface_z_m": (item.get("geometry_stats") or {}).get("support_surface_z"),
                    }
                    for item in tables
                ],
            },
            "operator_demo_intent": {
                "expected_table_count": 2,
                "actual_reviewed_table_count": 2,
                "gate_passed": True,
            },
            "reviewed_semantic_occupancy_map": {
                "yaml": final_artifacts["reviewed_nav_map_yaml"]["path"],
                "pgm": final_artifacts["reviewed_nav_map_pgm"]["path"],
                "frame_id": "map",
                "is_lidar_map": False,
                "purpose": "immutable reviewed semantic context; never used as the fixed LiDAR navigation map",
            },
            "navigation_map": {
                "status": "pending_separate_operator_saved_lidar_map_and_landmark_alignment",
                "reasons": [
                    "navigation OccupancyGrid is a separate authority and must not be synthesized from semantic voxels"
                ],
            },
        }
        bundle_output.parent.mkdir(parents=True, exist_ok=True)
        temporary = bundle_output.with_name(f".{bundle_output.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, bundle_output)
    except Exception:
        # If the asset directory was already atomically promoted but writing
        # the small contract failed, move it back to staging so the next run
        # cannot mistake an uncontracted directory for a valid frozen bundle.
        if destination.exists() and not incomplete.exists() and not bundle_output.exists():
            os.replace(destination, incomplete)
        if incomplete.exists():
            shutil.rmtree(incomplete)
        raise
    print(json.dumps({"status": "PASS", "bundle": str(bundle_output), "asset_root": str(destination)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
