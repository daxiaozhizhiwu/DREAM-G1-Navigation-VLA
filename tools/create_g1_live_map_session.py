#!/usr/bin/env python3
"""Create an auditable map-authoritative, sim==map runtime contract."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dream.twin.live_map_session import LiveMapSessionContract  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--map-frame", default="map")
    parser.add_argument("--base-frame", default="base_footprint")
    parser.add_argument("--articulation-root-frame", default="")
    parser.add_argument(
        "--base-to-articulation-root-matrix",
        type=float,
        nargs=16,
        default=np.eye(4, dtype=float).reshape(-1).tolist(),
    )
    parser.add_argument("--navigation-pose-topic", default="/lidar_odometry/pose_fixed")
    parser.add_argument("--maximum-rgb-pose-delta-ms", type=float, default=120.0)
    parser.add_argument(
        "--timestamp-policy",
        choices=(
            "nearest_header_stamp_fail_closed",
            "nearest_host_receive_time_fail_closed",
        ),
        default="nearest_header_stamp_fail_closed",
    )
    parser.add_argument("--source", default="g1_navigation_domain50_and_live_nvblox")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing existing output: {output}")
    contract = LiveMapSessionContract(
        session_id=args.session_id,
        map_frame_id=args.map_frame,
        base_frame_id=args.base_frame,
        articulation_root_frame_id=(
            args.articulation_root_frame or args.base_frame
        ),
        base_T_articulation_root=np.asarray(
            args.base_to_articulation_root_matrix, dtype=np.float64
        ).reshape(4, 4),
        navigation_pose_topic=args.navigation_pose_topic,
        maximum_rgb_pose_delta_ms=args.maximum_rgb_pose_delta_ms,
        created_at_ns=time.time_ns(),
        source=args.source,
        timestamp_policy=args.timestamp_policy,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(contract.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(contract.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
