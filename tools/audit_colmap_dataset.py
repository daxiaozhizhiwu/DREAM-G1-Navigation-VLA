#!/usr/bin/env python3
"""Audit COLMAP-registered RGB/depth frames before expensive semantic mapping."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def resolve_dataset_path(root: Path, raw: str) -> Path:
    path = Path(raw).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def camera_center(root: Path, frame: dict) -> np.ndarray | None:
    path = frame.get("camera_pose_path")
    if not path:
        return None
    resolved = resolve_dataset_path(root, path)
    if not resolved.is_file():
        return None
    pose = np.load(resolved).reshape((4, 4))
    return pose[:3, 3].astype(np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--depth-dir", default="")
    parser.add_argument("--blur-threshold", type=float, default=80.0)
    parser.add_argument("--min-registered-frames", type=int, default=30)
    parser.add_argument("--min-sharp-ratio", type=float, default=0.85)
    parser.add_argument("--max-missing-depth-ratio", type=float, default=0.10)
    args = parser.parse_args()

    dataset = Path(args.dataset_dir).expanduser().resolve()
    payload = json.loads((dataset / "frames.json").read_text(encoding="utf-8"))
    frames = payload["frames"] if isinstance(payload, dict) else payload
    depth_dir = Path(args.depth_dir).expanduser().resolve() if args.depth_dir else dataset / "depth_pro_results"
    records = []
    centers = []
    missing_rgb = 0
    missing_depth = 0
    sharp = 0
    for frame in frames:
        rgb_raw = frame.get("rgb_link") or frame.get("rgb_path") or ""
        rgb_path = resolve_dataset_path(dataset, rgb_raw) if rgb_raw else Path()
        image = cv2.imread(str(rgb_path), cv2.IMREAD_GRAYSCALE) if rgb_path.is_file() else None
        if image is None:
            missing_rgb += 1
            blur_score = None
            dark_ratio = None
            bright_ratio = None
        else:
            blur_score = float(cv2.Laplacian(image, cv2.CV_64F).var())
            dark_ratio = float(np.mean(image <= 5))
            bright_ratio = float(np.mean(image >= 250))
            sharp += int(blur_score >= float(args.blur_threshold))
        stem = Path(str(frame.get("image_name") or rgb_path.name)).stem
        depth_raw = frame.get("depth_path")
        depth_path = resolve_dataset_path(dataset, depth_raw) if depth_raw else depth_dir / f"{stem}_depth.png"
        has_depth = depth_path.is_file()
        missing_depth += int(not has_depth)
        center = camera_center(dataset, frame)
        if center is not None:
            centers.append(center)
        records.append(
            {
                "image_name": frame.get("image_name"),
                "rgb_path": str(rgb_path),
                "depth_path": str(depth_path),
                "has_depth": has_depth,
                "blur_score": blur_score,
                "sharp": blur_score is not None and blur_score >= float(args.blur_threshold),
                "dark_pixel_ratio": dark_ratio,
                "bright_pixel_ratio": bright_ratio,
            }
        )

    frame_count = len(frames)
    valid_rgb_count = frame_count - missing_rgb
    sharp_ratio = sharp / max(1, valid_rgb_count)
    missing_depth_ratio = missing_depth / max(1, frame_count)
    steps = [
        float(np.linalg.norm(second - first))
        for first, second in zip(centers, centers[1:], strict=False)
    ]
    criteria = {
        "enough_registered_frames": frame_count >= int(args.min_registered_frames),
        "all_rgb_present": missing_rgb == 0,
        "sharp_ratio_ok": sharp_ratio >= float(args.min_sharp_ratio),
        "depth_coverage_ok": missing_depth_ratio <= float(args.max_missing_depth_ratio),
        "camera_poses_present": len(centers) == frame_count,
    }
    report = {
        "schema_version": "dream_colmap_dataset_audit/v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset_dir": str(dataset),
        "accepted": all(criteria.values()),
        "criteria": criteria,
        "thresholds": {
            "blur_score": float(args.blur_threshold),
            "min_registered_frames": int(args.min_registered_frames),
            "min_sharp_ratio": float(args.min_sharp_ratio),
            "max_missing_depth_ratio": float(args.max_missing_depth_ratio),
        },
        "summary": {
            "registered_frames": frame_count,
            "missing_rgb": missing_rgb,
            "missing_depth": missing_depth,
            "sharp_ratio": sharp_ratio,
            "missing_depth_ratio": missing_depth_ratio,
            "trajectory_length_m_in_current_scale": float(sum(steps)),
            "median_camera_step_in_current_scale": float(np.median(steps)) if steps else None,
            "max_camera_step_in_current_scale": float(max(steps)) if steps else None,
        },
        "frames": records,
        "note": "Trajectory distances are metric only after COLMAP scale has been recovered and alignment applied.",
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"accepted": report["accepted"], "criteria": criteria, "summary": report["summary"]}, indent=2, ensure_ascii=False))
    if not report["accepted"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
