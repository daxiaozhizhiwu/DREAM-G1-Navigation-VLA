#!/usr/bin/env python3
"""Estimate COLMAP-world to LiDAR-map alignment from paired 3D control points."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dream.baseline.alignment import (  # noqa: E402
    SimilarityAlignment,
    apply_similarity,
    estimate_similarity_transform,
)


def refine_with_icp(
    source_cloud_path: Path,
    target_cloud_path: Path,
    initial: SimilarityAlignment,
    voxel_size: float,
    max_distance: float,
) -> tuple[SimilarityAlignment, dict]:
    import open3d as o3d

    source = o3d.io.read_point_cloud(str(source_cloud_path))
    target = o3d.io.read_point_cloud(str(target_cloud_path))
    if source.is_empty() or target.is_empty():
        raise RuntimeError("source or target point cloud is empty")
    source.transform(initial.matrix)
    source = source.voxel_down_sample(voxel_size)
    target = target.voxel_down_sample(voxel_size)
    source.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 3.0, max_nn=50)
    )
    target.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 3.0, max_nn=50)
    )
    result = o3d.pipelines.registration.registration_icp(
        source,
        target,
        max_distance,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100),
    )
    matrix = np.asarray(result.transformation) @ initial.matrix
    rotation = np.asarray(result.transformation[:3, :3]) @ initial.rotation
    translation = np.asarray(result.transformation[:3, :3]) @ initial.translation + np.asarray(
        result.transformation[:3, 3]
    )
    refined = SimilarityAlignment(
        matrix=matrix,
        scale=initial.scale,
        rotation=rotation,
        translation=translation,
        rmse_m=initial.rmse_m,
        max_error_m=initial.max_error_m,
        source_frame=initial.source_frame,
        target_frame=initial.target_frame,
    )
    return refined, {
        "enabled": True,
        "source_cloud": str(source_cloud_path),
        "target_cloud": str(target_cloud_path),
        "voxel_size_m": voxel_size,
        "max_correspondence_distance_m": max_distance,
        "fitness": float(result.fitness),
        "inlier_rmse_m": float(result.inlier_rmse),
        "rigid_refinement": np.asarray(result.transformation).astype(float).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correspondences", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--without-scale", action="store_true")
    parser.add_argument("--source-cloud", default="")
    parser.add_argument("--target-cloud", default="")
    parser.add_argument("--refine-icp", action="store_true")
    parser.add_argument("--voxel-size", type=float, default=0.08)
    parser.add_argument("--icp-max-distance", type=float, default=0.20)
    parser.add_argument("--max-accepted-rmse", type=float, default=0.08)
    args = parser.parse_args()

    source_path = Path(args.correspondences).expanduser().resolve()
    pairs = json.loads(source_path.read_text(encoding="utf-8"))
    source_points = np.asarray(pairs["source_points"], dtype=np.float64)
    target_points = np.asarray(pairs["target_points"], dtype=np.float64)
    alignment = estimate_similarity_transform(
        source_points,
        target_points,
        with_scale=not args.without_scale,
        source_frame=str(pairs.get("source_frame") or "colmap_world"),
        target_frame=str(pairs.get("target_frame") or "map"),
    )
    icp = {"enabled": False}
    if args.refine_icp:
        if not args.source_cloud or not args.target_cloud:
            raise ValueError("--refine-icp requires --source-cloud and --target-cloud")
        alignment, icp = refine_with_icp(
            Path(args.source_cloud).expanduser().resolve(),
            Path(args.target_cloud).expanduser().resolve(),
            alignment,
            float(args.voxel_size),
            float(args.icp_max_distance),
        )

    transformed = apply_similarity(source_points, alignment.matrix)
    errors = np.linalg.norm(transformed - target_points, axis=1)
    payload = alignment.to_dict()
    payload.update(
        {
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "correspondence_file": str(source_path),
            "num_correspondences": int(source_points.shape[0]),
            "control_point_errors_m": errors.astype(float).tolist(),
            "final_control_point_rmse_m": float(np.sqrt(np.mean(errors**2))),
            "final_control_point_max_error_m": float(errors.max(initial=0.0)),
            "icp": icp,
            "accepted": bool(
                np.sqrt(np.mean(errors**2)) <= float(args.max_accepted_rmse)
                and (not args.refine_icp or float(icp.get("fitness", 0.0)) > 0.0)
            ),
            "max_accepted_rmse_m": float(args.max_accepted_rmse),
        }
    )
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if not payload["accepted"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

