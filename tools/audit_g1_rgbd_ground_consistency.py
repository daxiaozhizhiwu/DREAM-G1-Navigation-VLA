#!/usr/bin/env python3
"""Audit one saved G1 RGB-D frame against its recorded map-frame camera pose."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.g1_ground_consistency import (  # noqa: E402
    GroundConsistencyConfig,
    audit_rgbd_ground_consistency,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", required=True, type=Path)
    parser.add_argument("--poses-jsonl", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--maximum-tilt-deg", type=float, default=3.0)
    parser.add_argument("--maximum-rms-m", type=float, default=0.03)
    parser.add_argument("--expected-ground-z-m", type=float, default=0.0)
    parser.add_argument("--maximum-height-error-m", type=float, default=0.15)
    args = parser.parse_args()
    frames = args.frames_dir.expanduser().resolve()
    poses_path = args.poses_jsonl.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite report: {output}")
    relay = json.loads((frames / "relay_latest.json").read_text(encoding="utf-8"))
    seq = int(relay["seq"])
    pose_records = [
        json.loads(line)
        for line in poses_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    matches = [item for item in pose_records if int(item.get("seq", -1)) == seq]
    if len(matches) != 1:
        raise ValueError(f"expected one pose for seq={seq}, found {len(matches)}")
    pose = matches[0]
    world_T_camera = np.eye(4, dtype=np.float64)
    world_T_camera[:3, :3] = Rotation.from_quat(
        np.asarray(pose["quaternion_xyzw"], dtype=np.float64)
    ).as_matrix()
    world_T_camera[:3, 3] = np.asarray(pose["position_m"], dtype=np.float64)
    depth = cv2.imread(str(frames / "depth_latest.png"), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(frames / "depth_latest.png")
    intrinsics = np.load(frames / "intrinsics_latest.npy", allow_pickle=False)
    report = audit_rgbd_ground_consistency(
        depth,
        intrinsics,
        world_T_camera,
        config=GroundConsistencyConfig(
            maximum_world_tilt_deg=args.maximum_tilt_deg,
            maximum_plane_rms_m=args.maximum_rms_m,
            expected_ground_z_m=args.expected_ground_z_m,
            maximum_ground_height_error_m=args.maximum_height_error_m,
        ),
    )
    report.update(
        {
            "seq": seq,
            "frame_id": pose.get("frame_id"),
            "frames_dir": str(frames),
            "poses_jsonl": str(poses_path),
            "scope": "saved-frame diagnostic; no calibration or mesh mutation",
        }
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
