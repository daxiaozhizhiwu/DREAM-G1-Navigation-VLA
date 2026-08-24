#!/usr/bin/env python3
"""Create a new COLMAP-DREAM dataset whose camera poses are in LiDAR map frame."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dream.baseline import load_alignment  # noqa: E402


def symlink_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    relative = os.path.relpath(source, destination.parent)
    destination.symlink_to(relative)


def resolve_dataset_path(root: Path, raw: str) -> Path:
    path = Path(raw).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--alignment", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    source_root = Path(args.dataset_dir).expanduser().resolve()
    destination = Path(args.output_dir).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"aligned dataset already exists and will not be overwritten: {destination}")
    frames_payload = json.loads((source_root / "frames.json").read_text(encoding="utf-8"))
    frames = frames_payload["frames"] if isinstance(frames_payload, dict) else frames_payload
    alignment = load_alignment(args.alignment)
    destination.mkdir(parents=True)
    for name in ("rgb", "depth", "intrinsics", "camera_pose", "world_to_camera"):
        (destination / name).mkdir()

    aligned_frames = []
    for index, frame in enumerate(frames):
        source_pose = resolve_dataset_path(source_root, frame["camera_pose_path"])
        pose = np.load(source_pose).astype(np.float64).reshape((4, 4))
        aligned_pose = np.eye(4, dtype=np.float64)
        aligned_pose[:3, :3] = alignment.rotation @ pose[:3, :3]
        aligned_pose[:3, 3] = (
            alignment.scale * alignment.rotation @ pose[:3, 3] + alignment.translation
        )
        inverse = np.linalg.inv(aligned_pose)
        stem = f"{index:06d}_{Path(frame['image_name']).stem}"
        pose_path = destination / "camera_pose" / f"{stem}.npy"
        inverse_path = destination / "world_to_camera" / f"{stem}.npy"
        intrinsics_path = destination / "intrinsics" / f"{stem}.npy"
        np.save(pose_path, aligned_pose.astype(np.float32))
        np.save(inverse_path, inverse.astype(np.float32))
        shutil.copy2(resolve_dataset_path(source_root, frame["intrinsics_path"]), intrinsics_path)

        rgb_source = resolve_dataset_path(source_root, frame.get("rgb_link") or frame["rgb_path"])
        rgb_link = destination / "rgb" / f"{stem}{rgb_source.suffix.lower()}"
        symlink_file(rgb_source, rgb_link)
        next_frame = dict(frame)
        next_frame.update(
            {
                "rgb_link": str(rgb_link),
                "intrinsics_path": str(intrinsics_path),
                "camera_pose_path": str(pose_path),
                "world_to_camera_path": str(inverse_path),
                "pose_frame": alignment.target_frame,
                "source_camera_pose_path": str(source_pose),
            }
        )
        depth_raw = frame.get("depth_path")
        if depth_raw:
            depth_source = resolve_dataset_path(source_root, depth_raw)
            if depth_source.is_file():
                depth_link = destination / "depth" / f"{stem}{depth_source.suffix.lower()}"
                symlink_file(depth_source, depth_link)
                next_frame["depth_path"] = str(depth_link)
        aligned_frames.append(next_frame)

    summary = dict(frames_payload.get("summary", {}) if isinstance(frames_payload, dict) else {})
    summary.update(
        {
            "aligned_from_dataset": str(source_root),
            "alignment_file": str(Path(args.alignment).expanduser().resolve()),
            "pose_frame": alignment.target_frame,
            "num_aligned_frames": len(aligned_frames),
            "immutable_source_preserved": True,
        }
    )
    (destination / "frames.json").write_text(
        json.dumps({"summary": summary, "frames": aligned_frames}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (destination / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if (source_root / "cameras.json").is_file():
        shutil.copy2(source_root / "cameras.json", destination / "cameras.json")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[colmap-align] wrote new dataset without modifying source: {destination}")


if __name__ == "__main__":
    main()
