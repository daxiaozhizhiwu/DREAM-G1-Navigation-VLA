#!/usr/bin/env python3
"""Export compact, robot-free assets from a reviewed G1 coarse bundle."""

from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from verify_g1_frozen_coarse_bundle import verify_bundle


def as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--maximum-points", type=int, default=350_000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    bundle_path = args.bundle.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    verification = verify_bundle(bundle_path)
    if not verification["coarse_artifacts_integrity_ok"]:
        raise RuntimeError("reviewed coarse bundle integrity verification failed")
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    artifacts = bundle["artifacts"]
    semantic_map = Path(artifacts["semantic_map"]["path"]).expanduser().resolve()
    scene_graph = Path(artifacts["scene_graph_json"]["path"]).expanduser().resolve()
    scene_objects = Path(artifacts["scene_objects_json"]["path"]).expanduser().resolve()

    with semantic_map.open("rb") as handle:
        payload = pickle.load(handle)
    points = as_numpy(payload["combined_xyz"]).astype(np.float32, copy=False)
    colors = as_numpy(payload["combined_rgb"])
    if colors.size and float(np.nanmax(colors)) <= 1.0:
        colors = colors * 255.0
    colors = np.clip(colors, 0, 255).astype(np.uint8)
    finite = np.isfinite(points).all(axis=1)
    points, colors = points[finite], colors[finite]
    source_count = int(points.shape[0])
    if args.maximum_points > 0 and source_count > args.maximum_points:
        rng = np.random.default_rng(args.seed)
        indices = np.sort(
            rng.choice(source_count, size=args.maximum_points, replace=False)
        )
        points, colors = points[indices], colors[indices]

    # Keep the historical review keys and the live-twin scene-evidence keys in
    # one immutable preview.  Rerun review tools consume points/colors, while
    # the OmniGibson/Rerun live twin contract consumes points_m/colors_rgb.
    np.savez_compressed(
        output_dir / "reviewed_semantic_preview.npz",
        points=points,
        colors=colors,
        points_m=points,
        colors_rgb=colors,
        source_point_count=np.asarray(source_count, dtype=np.int64),
    )
    (output_dir / "scene_graph.json").symlink_to(scene_graph)
    (output_dir / "scene_objects.json").symlink_to(scene_objects)
    report = {
        "schema_version": "dream/g1-reviewed-scene-preview/v1",
        "mode": "offline_scene_review_without_robot",
        "bundle": str(bundle_path),
        "bundle_id": bundle.get("bundle_id"),
        "map_frame_id": bundle.get("frame_id", "map"),
        "source_semantic_points": source_count,
        "preview_semantic_points": int(points.shape[0]),
        "semantic_preview": str(output_dir / "reviewed_semantic_preview.npz"),
        "scene_graph": str(output_dir / "scene_graph.json"),
        "scene_objects": str(output_dir / "scene_objects.json"),
        "robot_pose_known": False,
        "robot_in_rerun": False,
        "robot_in_omnigibson": False,
        "g1_contacted": False,
        "relocalization_started": False,
        "foundationpose_live_updates": False,
        "external_connections": [],
        "reviewed_table_ids": verification.get("table_ids", []),
    }
    atomic_json(output_dir / "preview_manifest.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
