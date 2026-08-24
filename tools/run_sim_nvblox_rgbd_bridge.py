#!/usr/bin/env python3
"""Publish one OmniGibson synthetic RGB-D stream and camera TF to ROS nvblox."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import sys
import time
from typing import Any

import cv2
import numpy as np
import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.identical_pose_validation_demo import (  # noqa: E402
    decode_identity_free_rgbd,
    depth_instance_proposals,
)


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "median": None, "p95": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(len(array)),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
    }


def make_image(message_type: Any, array: np.ndarray, stamp: Any, frame_id: str, encoding: str) -> Any:
    value = np.ascontiguousarray(array)
    message = message_type()
    message.header.stamp = stamp
    message.header.frame_id = frame_id
    message.height = int(value.shape[0])
    message.width = int(value.shape[1])
    message.encoding = encoding
    message.is_bigendian = False
    message.step = int(value.strides[0])
    message.data = value.tobytes()
    return message


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-subscribe-endpoint", required=True)
    parser.add_argument("--publish-prefix", default="/sim_nvblox")
    parser.add_argument("--camera-frame-id", default="sim_rgbd_color_optical_frame")
    parser.add_argument("--global-frame-id", default="map")
    parser.add_argument("--dynamic-mask-dilation-px", type=int, default=7)
    parser.add_argument("--disable-dynamic-depth-filter", action="store_true")
    parser.add_argument("--idle-timeout-sec", type=float, default=30.0)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {args.output_dir}")
    if args.dynamic_mask_dilation_px < 0:
        parser.error("--dynamic-mask-dilation-px cannot be negative")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import rclpy
    from builtin_interfaces.msg import Time
    from geometry_msgs.msg import TransformStamped
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from scipy.spatial.transform import Rotation
    from sensor_msgs.msg import CameraInfo, Image
    from tf2_ros import TransformBroadcaster

    rclpy.init()
    node = Node("dream_sim_nvblox_rgbd_bridge")
    qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=5,
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
    )
    root = args.publish_prefix.rstrip("/")
    rgb_pub = node.create_publisher(Image, f"{root}/color/image_raw", qos)
    depth_pub = node.create_publisher(Image, f"{root}/depth/image_rect_raw", qos)
    color_info_pub = node.create_publisher(CameraInfo, f"{root}/color/camera_info", qos)
    depth_info_pub = node.create_publisher(CameraInfo, f"{root}/depth/camera_info", qos)
    tf_broadcaster = TransformBroadcaster(node)

    context = zmq.Context()
    frames = context.socket(zmq.SUB)
    frames.setsockopt(zmq.SUBSCRIBE, b"")
    frames.setsockopt(zmq.RCVHWM, 4)
    frames.setsockopt(zmq.LINGER, 0)
    frames.connect(args.frame_subscribe_endpoint)
    poller = zmq.Poller()
    poller.register(frames, zmq.POLLIN)
    stopped = {"value": False}

    def stop(_signum: int, _frame: Any) -> None:
        stopped["value"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    received = 0
    published = 0
    rejected = 0
    eos_received = False
    dynamic_proposals = 0
    removed_depth_pixels: list[float] = []
    publish_ms: list[float] = []
    last_frame_wall = time.monotonic()
    events = (args.output_dir / "frames.jsonl").open("x", encoding="utf-8")
    started = time.monotonic()
    try:
        while rclpy.ok() and not stopped["value"]:
            rclpy.spin_once(node, timeout_sec=0.0)
            ready = dict(poller.poll(50))
            if frames not in ready:
                if published and time.monotonic() - last_frame_wall > args.idle_timeout_sec:
                    break
                continue
            parts = frames.recv_multipart()
            last_frame_wall = time.monotonic()
            if parts:
                try:
                    envelope = json.loads(parts[0].decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    envelope = {}
                if envelope.get("message_type") == "EOS":
                    eos_received = True
                    break
            received += 1
            publish_started = time.perf_counter_ns()
            try:
                header, rgb, depth_m = decode_identity_free_rgbd(parts)
                k = np.asarray(header["camera_K"], dtype=np.float64).reshape((3, 3))
                world_T_camera = np.asarray(
                    header["world_T_camera"], dtype=np.float64
                ).reshape((4, 4))
                filtered_depth = depth_m.copy()
                proposals = []
                if not args.disable_dynamic_depth_filter:
                    proposals = depth_instance_proposals(depth_m, k, world_T_camera)
                    union = np.zeros(depth_m.shape, dtype=np.uint8)
                    for proposal in proposals:
                        union[proposal.mask] = 1
                    if args.dynamic_mask_dilation_px and np.any(union):
                        size = 2 * args.dynamic_mask_dilation_px + 1
                        union = cv2.dilate(union, np.ones((size, size), np.uint8))
                    filtered_depth[union.astype(bool)] = 0.0
                    dynamic_proposals += len(proposals)
                    removed_depth_pixels.append(float(np.count_nonzero(union)))
                stamp_ns = int(header["stamp_ns"])
                stamp = Time(sec=stamp_ns // 1_000_000_000, nanosec=stamp_ns % 1_000_000_000)
                transform = TransformStamped()
                transform.header.stamp = stamp
                transform.header.frame_id = args.global_frame_id
                transform.child_frame_id = args.camera_frame_id
                transform.transform.translation.x = float(world_T_camera[0, 3])
                transform.transform.translation.y = float(world_T_camera[1, 3])
                transform.transform.translation.z = float(world_T_camera[2, 3])
                quaternion = Rotation.from_matrix(world_T_camera[:3, :3]).as_quat()
                transform.transform.rotation.x = float(quaternion[0])
                transform.transform.rotation.y = float(quaternion[1])
                transform.transform.rotation.z = float(quaternion[2])
                transform.transform.rotation.w = float(quaternion[3])
                info = CameraInfo()
                info.header.stamp = stamp
                info.header.frame_id = args.camera_frame_id
                info.height, info.width = depth_m.shape
                info.distortion_model = "plumb_bob"
                info.d = [0.0] * 5
                info.k = k.reshape(-1).astype(float).tolist()
                info.r = np.eye(3).reshape(-1).astype(float).tolist()
                projection = np.zeros((3, 4), dtype=np.float64)
                projection[:3, :3] = k
                info.p = projection.reshape(-1).astype(float).tolist()
                tf_broadcaster.sendTransform(transform)
                color_info_pub.publish(info)
                depth_info_pub.publish(info)
                rgb_pub.publish(make_image(Image, rgb, stamp, args.camera_frame_id, "rgb8"))
                depth_pub.publish(
                    make_image(
                        Image,
                        filtered_depth.astype(np.float32),
                        stamp,
                        args.camera_frame_id,
                        "32FC1",
                    )
                )
                published += 1
                events.write(
                    json.dumps(
                        {
                            "seq": int(header["seq"]),
                            "stamp_ns": stamp_ns,
                            "dynamic_proposals": len(proposals),
                            "removed_depth_pixels": int(removed_depth_pixels[-1])
                            if removed_depth_pixels
                            else 0,
                            "world_T_camera": world_T_camera.astype(float).tolist(),
                            "source": "omnigibson_synthetic_rgbd",
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                events.flush()
            except Exception as exc:
                rejected += 1
                events.write(
                    json.dumps(
                        {
                            "received_index": received,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                events.flush()
            publish_ms.append((time.perf_counter_ns() - publish_started) * 1.0e-6)
    finally:
        elapsed = time.monotonic() - started
        events.close()
        frames.close(linger=0)
        context.term()
        node.destroy_node()
        rclpy.shutdown()
    report = {
        "schema_version": "dream/sim-nvblox-rgbd-bridge-report/v1",
        "status": "PASS" if published > 0 and rejected == 0 else "FAIL",
        "source": "omnigibson_synthetic_rgbd",
        "frame_payload_contains_object_pose": False,
        "frame_payload_contains_object_id": False,
        "ground_truth_consumed": False,
        "camera_pose_source": "simulator_sensor_pose_required_for_mapping",
        "frame_subscribe_endpoint": args.frame_subscribe_endpoint,
        "publish_prefix": root,
        "camera_frame_id": args.camera_frame_id,
        "global_frame_id": args.global_frame_id,
        "received_frames": received,
        "published_frames": published,
        "rejected_frames": rejected,
        "eos_received": eos_received,
        "dynamic_depth_filter_enabled": not args.disable_dynamic_depth_filter,
        "dynamic_proposals": dynamic_proposals,
        "removed_depth_pixels": distribution(removed_depth_pixels),
        "publish_ms": distribution(publish_ms),
        "elapsed_wall_sec": elapsed,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
