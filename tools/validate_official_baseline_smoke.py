#!/usr/bin/env python3
"""Validate a shared 20-frame protocol and official baseline smoke outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def resolve(episode: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else episode / path


def check(name: str, passed: bool, detail: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-manifest", type=Path, required=True)
    parser.add_argument("--conceptgraphs", type=Path)
    parser.add_argument("--dynamem", type=Path)
    parser.add_argument("--dynamem-manifest", type=Path)
    parser.add_argument("--vlfm", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    protocol = json.loads(args.frame_manifest.expanduser().read_text(encoding="utf-8"))
    episode = Path(protocol["episode_dir"])
    frames = protocol.get("frames", [])
    checks: list[dict[str, Any]] = []
    checks.append(check("exactly_20_shared_frames", len(frames) == 20, len(frames)))
    checks.append(
        check(
            "ground_truth_isolated",
            protocol.get("ground_truth_exposed_to_algorithm") is False
            and all(not any("ground_truth" in str(v).lower() for v in frame.values()) for frame in frames),
            protocol.get("ground_truth_exposed_to_algorithm"),
        )
    )

    rgb_shapes: set[tuple[int, ...]] = set()
    depth_shapes: set[tuple[int, ...]] = set()
    depth_medians = []
    pose_determinants = []
    missing = []
    for frame in frames:
        paths = {key: resolve(episode, frame[key]) for key in (
            "rgb_path", "depth_path", "intrinsics_path", "camera_pose_path"
        )}
        missing.extend(str(path) for path in paths.values() if not path.is_file())
        if any(not path.is_file() for path in paths.values()):
            continue
        rgb = cv2.imread(str(paths["rgb_path"]), cv2.IMREAD_COLOR)
        depth = cv2.imread(str(paths["depth_path"]), cv2.IMREAD_UNCHANGED)
        intrinsics = np.load(paths["intrinsics_path"])
        pose = np.load(paths["camera_pose_path"])
        rgb_shapes.add(tuple(rgb.shape))
        depth_shapes.add(tuple(depth.shape))
        valid = depth[np.asarray(depth) > 0]
        if valid.size:
            depth_medians.append(float(np.median(valid)))
        pose_determinants.append(float(np.linalg.det(np.asarray(pose)[:3, :3])))
        if np.asarray(intrinsics).shape != (3, 3) or np.asarray(pose).shape != (4, 4):
            missing.append(f"invalid matrix shape at frame {frame['frame_index']}")
    checks.append(check("all_inputs_readable", not missing, missing[:10]))
    checks.append(check("consistent_rgb_shape", len(rgb_shapes) == 1, sorted(rgb_shapes)))
    checks.append(check("consistent_depth_shape", len(depth_shapes) == 1, sorted(depth_shapes)))
    depth_ok = bool(depth_medians) and 100.0 < float(np.median(depth_medians)) < 10000.0
    checks.append(check("depth_is_uint16_millimeters", depth_ok, {
        "median_nonzero_depth_mm": float(np.median(depth_medians)) if depth_medians else None
    }))
    pose_ok = len(pose_determinants) == len(frames) and all(abs(v - 1.0) < 1e-3 for v in pose_determinants)
    checks.append(check("camera_poses_are_rigid", pose_ok, {
        "rotation_determinant_min": min(pose_determinants) if pose_determinants else None,
        "rotation_determinant_max": max(pose_determinants) if pose_determinants else None,
    }))

    if args.conceptgraphs:
        graph = json.loads(args.conceptgraphs.expanduser().read_text(encoding="utf-8"))
        nodes = graph.get("nodes", {})
        checks.append(check("conceptgraphs_nonempty", len(nodes) > 1, {"nodes": len(nodes), "edges": len(graph.get("edges", []))}))
        checks.append(check("conceptgraphs_gt_isolated", graph.get("ground_truth_used") is False, graph.get("ground_truth_used")))
    if args.dynamem:
        memory = np.load(args.dynamem.expanduser())
        points = np.asarray(memory["points"])
        features = np.asarray(memory["features"])
        finite = points.size > 0 and features.size > 0 and np.isfinite(points).all() and np.isfinite(features).all()
        checks.append(check("dynamem_nonempty_finite", finite, {"points": list(points.shape), "features": list(features.shape)}))
    if args.dynamem_manifest:
        manifest = json.loads(args.dynamem_manifest.expanduser().read_text(encoding="utf-8"))
        checks.append(check("dynamem_processed_20", manifest.get("processed_frames") == 20, manifest.get("processed_frames")))
        checks.append(check("dynamem_gt_isolated", manifest.get("ground_truth_used") is False, manifest.get("ground_truth_used")))
    if args.vlfm:
        result = json.loads(args.vlfm.expanduser().read_text(encoding="utf-8"))
        scores = [float(item["score"]) for item in result.get("scores", [])]
        checks.append(check("vlfm_processed_20", result.get("processed_frames") == 20 and len(scores) == 20, len(scores)))
        checks.append(check("vlfm_scores_finite", bool(scores) and np.isfinite(scores).all(), result.get("score_summary")))
        checks.append(check("vlfm_gt_isolated", result.get("ground_truth_used") is False, result.get("ground_truth_used")))

    report = {
        "schema_version": 1,
        "frame_manifest": str(args.frame_manifest.expanduser().resolve()),
        "overall_passed": all(item["passed"] for item in checks),
        "checks": checks,
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["overall_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
