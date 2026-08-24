#!/usr/bin/env python3
"""Publish static PCD or live registered ROS PointCloud2 as map evidence.

This bridge never creates collision geometry.  Live scans are accumulated into
a bounded voxel map and published as one conflatable ZMQ snapshot for both
OmniGibson and Rerun.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.scene_evidence import (  # noqa: E402
    encode_scene_evidence,
    height_colors,
    load_point_cloud_evidence,
    voxel_downsample_indices,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pcd", type=Path, help="Optional static PCD/NPZ bootstrap source.")
    parser.add_argument("--ros-pointcloud-topic", help="Optional registered PointCloud2 topic already expressed in map axes.")
    parser.add_argument("--bind-endpoint", default="tcp://0.0.0.0:56040")
    parser.add_argument("--voxel-size-m", type=float, default=0.08)
    parser.add_argument("--maximum-points", type=int, default=250_000)
    parser.add_argument("--minimum-xyz-m", type=float, nargs=3)
    parser.add_argument("--maximum-xyz-m", type=float, nargs=3)
    parser.add_argument("--publish-hz", type=float, default=2.0)
    parser.add_argument(
        "--progressive-reveal-sec",
        type=float,
        default=0.0,
        help="Diagnostic PCD replay: reveal the static scan progressively over this duration.",
    )
    parser.add_argument("--duration-sec", type=float, default=0.0)
    parser.add_argument("--report", type=Path)
    parser.add_argument(
        "--accepted-frame-id",
        action="append",
        default=[],
        help="ROS input frame known to be the map frame; repeat for aliases. Defaults: map, camera_init.",
    )
    args = parser.parse_args()
    if args.pcd is None and not args.ros_pointcloud_topic:
        parser.error("provide --pcd, --ros-pointcloud-topic, or both")
    if args.voxel_size_m <= 0.0 or args.maximum_points < 1 or args.publish_hz <= 0.0:
        parser.error("voxel size, maximum points, and publish rate must be positive")
    return args


def pointcloud2_xyz(message: Any) -> np.ndarray:
    """Decode finite XYZ from PointCloud2 without requiring sensor_msgs_py."""

    fields = {field.name: field for field in message.fields}
    if not {"x", "y", "z"}.issubset(fields):
        raise ValueError("PointCloud2 is missing x/y/z fields")
    if any(fields[axis].datatype != 7 for axis in ("x", "y", "z")):
        raise ValueError("PointCloud2 x/y/z must be FLOAT32")
    endian = ">" if message.is_bigendian else "<"
    offsets = [int(fields[axis].offset) for axis in ("x", "y", "z")]
    names = ["x", "y", "z"]
    dtype = np.dtype(
        {
            "names": names,
            "formats": [f"{endian}f4"] * 3,
            "offsets": offsets,
            "itemsize": int(message.point_step),
        }
    )
    expected_bytes = int(message.row_step) * int(message.height)
    raw = memoryview(message.data)
    if len(raw) < expected_bytes:
        raise ValueError("PointCloud2 data is shorter than row_step*height")
    if int(message.row_step) == int(message.point_step) * int(message.width):
        records = np.frombuffer(raw[:expected_bytes], dtype=dtype, count=int(message.width) * int(message.height))
    else:
        rows = [
            np.frombuffer(
                raw[row * int(message.row_step) : row * int(message.row_step) + int(message.width) * int(message.point_step)],
                dtype=dtype,
                count=int(message.width),
            )
            for row in range(int(message.height))
        ]
        records = np.concatenate(rows)
    points = np.column_stack([records[axis] for axis in names]).astype(np.float32)
    return np.ascontiguousarray(points[np.all(np.isfinite(points), axis=1)])


def crop_points(points: np.ndarray, minimum: Any, maximum: Any) -> np.ndarray:
    mask = np.all(np.isfinite(points), axis=1)
    if minimum is not None:
        mask &= np.all(points >= np.asarray(minimum, dtype=np.float32), axis=1)
    if maximum is not None:
        mask &= np.all(points <= np.asarray(maximum, dtype=np.float32), axis=1)
    return points[mask]


def bounded_voxel_merge(existing: np.ndarray, incoming: np.ndarray, voxel_size_m: float, maximum_points: int) -> np.ndarray:
    combined = incoming if len(existing) == 0 else np.concatenate((existing, incoming), axis=0)
    indices = voxel_downsample_indices(combined, voxel_size_m)
    merged = combined[indices]
    if len(merged) > maximum_points:
        selected = np.linspace(0, len(merged) - 1, maximum_points, dtype=np.int64)
        merged = merged[selected]
    return np.ascontiguousarray(merged, dtype=np.float32)


def main() -> int:
    args = parse_args()
    context = zmq.Context()
    socket = context.socket(zmq.PUB)
    socket.setsockopt(zmq.SNDHWM, 2)
    socket.setsockopt(zmq.LINGER, 0)
    socket.bind(args.bind_endpoint)
    stopped = {"value": False}

    def stop(_signum: int, _frame: Any) -> None:
        stopped["value"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    started = time.monotonic()
    seq = 0
    sent = 0
    input_messages = 0
    rejected_messages = 0
    accumulated = np.empty((0, 3), dtype=np.float32)
    last_source_frame = None
    static_evidence = None
    ros_node = None
    ros_executor = None
    latest_ros = {"message": None}
    accepted_frames = set(args.accepted_frame_id or ["map", "camera_init"])
    if args.pcd is not None:
        static_evidence = load_point_cloud_evidence(
            args.pcd,
            voxel_size_m=args.voxel_size_m,
            maximum_points=args.maximum_points,
            minimum_xyz_m=args.minimum_xyz_m,
            maximum_xyz_m=args.maximum_xyz_m,
        )
        accumulated = static_evidence.points_m
    if args.ros_pointcloud_topic:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import PointCloud2

        rclpy.init()
        ros_node = rclpy.create_node("dream_scene_evidence_bridge")
        qos = QoSProfile(
            depth=2,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )

        def on_cloud(message: Any) -> None:
            latest_ros["message"] = message

        ros_node.create_subscription(PointCloud2, args.ros_pointcloud_topic, on_cloud, qos)
        ros_executor = SingleThreadedExecutor()
        ros_executor.add_node(ros_node)

    print(
        json.dumps(
            {
                "event": "scene_evidence_bridge_ready",
                "bind_endpoint": args.bind_endpoint,
                "source_pcd": None if args.pcd is None else str(args.pcd),
                "ros_pointcloud_topic": args.ros_pointcloud_topic,
                "collision_enabled": False,
            }
        ),
        flush=True,
    )
    # Give SUB sockets time to connect before the first static snapshot.
    time.sleep(0.5)
    next_publish = time.monotonic()
    try:
        while not stopped["value"]:
            now = time.monotonic()
            if args.duration_sec > 0.0 and now - started >= args.duration_sec:
                break
            if ros_executor is not None:
                ros_executor.spin_once(timeout_sec=0.02)
                message = latest_ros.pop("message", None)
                latest_ros["message"] = None
                if message is not None:
                    input_messages += 1
                    source_frame = str(message.header.frame_id).lstrip("/")
                    if source_frame not in accepted_frames:
                        rejected_messages += 1
                    else:
                        try:
                            incoming = crop_points(
                                pointcloud2_xyz(message), args.minimum_xyz_m, args.maximum_xyz_m
                            )
                            accumulated = bounded_voxel_merge(
                                accumulated, incoming, args.voxel_size_m, args.maximum_points
                            )
                            last_source_frame = source_frame
                        except Exception:
                            rejected_messages += 1
            if now >= next_publish and len(accumulated):
                reveal_ratio = (
                    1.0
                    if args.progressive_reveal_sec <= 0.0 or args.ros_pointcloud_topic
                    else min(1.0, max(0.0, (now - started) / args.progressive_reveal_sec))
                )
                reveal_count = max(1, int(round(len(accumulated) * reveal_ratio)))
                published_points = accumulated[:reveal_count]
                published_colors = (
                    static_evidence.colors_rgb[:reveal_count]
                    if static_evidence is not None and len(static_evidence.colors_rgb) == len(accumulated)
                    else height_colors(published_points)
                )
                seq += 1
                payload = encode_scene_evidence(
                    published_points,
                    published_colors,
                    {
                        "message_type": "SCENE_EVIDENCE_SNAPSHOT",
                        "seq": seq,
                        "frame_id": "map",
                        "source_frame_id": last_source_frame or "map",
                        "source": (
                            "static_pcd_plus_ros_registered_pointcloud"
                            if static_evidence is not None and args.ros_pointcloud_topic
                            else "static_pcd"
                            if static_evidence is not None
                            else "ros_registered_pointcloud"
                        ),
                        "sent_wall_ns": time.time_ns(),
                        "voxel_size_m": args.voxel_size_m,
                        "progressive_reveal_ratio": reveal_ratio,
                        "collision_enabled": False,
                    },
                )
                socket.send(payload)
                sent += 1
                next_publish = now + 1.0 / args.publish_hz
            elif ros_executor is None:
                time.sleep(min(0.02, max(0.0, next_publish - now)))
    finally:
        if ros_executor is not None:
            ros_executor.shutdown()
        if ros_node is not None:
            ros_node.destroy_node()
            import rclpy

            rclpy.shutdown()
        socket.close(linger=0)
        context.term()
    report = {
        "schema_version": "dream/scene-evidence-bridge-report/v1",
        "source_pcd": None if args.pcd is None else str(args.pcd),
        "ros_pointcloud_topic": args.ros_pointcloud_topic,
        "bind_endpoint": args.bind_endpoint,
        "input_messages": input_messages,
        "rejected_messages": rejected_messages,
        "snapshots_sent": sent,
        "final_point_count": int(len(accumulated)),
        "voxel_size_m": args.voxel_size_m,
        "progressive_reveal_sec": args.progressive_reveal_sec,
        "collision_enabled": False,
        "elapsed_wall_sec": time.monotonic() - started,
    }
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        if args.report.exists():
            raise FileExistsError(f"refusing to overwrite report: {args.report}")
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if sent > 0 and rejected_messages == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
