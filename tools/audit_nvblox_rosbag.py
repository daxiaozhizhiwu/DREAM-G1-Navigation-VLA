#!/usr/bin/env python3
"""Audit a ROS 2 bag for the inputs required by a DREAM nvblox profile."""

from __future__ import annotations

import argparse
from collections import Counter, deque
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any

import yaml


RGBD_TOPICS = (
    "/g1_operation/color/image_raw",
    "/g1_operation/depth/image_rect_raw",
    "/g1_operation/color/camera_info",
    "/g1_operation/depth/camera_info",
    "/g1_nvblox/camera_pose",
    "/tf",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def header_stamp_ns(message: Any) -> int:
    return int(message.header.stamp.sec) * 1_000_000_000 + int(
        message.header.stamp.nanosec
    )


def audit_exact_sync(bag: Path, storage_id: str) -> dict[str, Any]:
    """Measure exact image/CameraInfo stamp matches from serialized messages."""

    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id=storage_id),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    types = {
        value.name: get_message(value.type)
        for value in reader.get_all_topics_and_types()
    }
    selected = {
        "/g1_operation/color/image_raw",
        "/g1_operation/depth/image_rect_raw",
        "/g1_operation/color/camera_info",
        "/g1_operation/depth/camera_info",
    }
    stamps: dict[str, list[int]] = {name: [] for name in selected}
    while reader.has_next():
        topic, serialized, _record_stamp = reader.read_next()
        if topic in selected:
            stamps[topic].append(
                header_stamp_ns(deserialize_message(serialized, types[topic]))
            )
    color_images = stamps["/g1_operation/color/image_raw"]
    depth_images = stamps["/g1_operation/depth/image_rect_raw"]
    color_info = set(stamps["/g1_operation/color/camera_info"])
    depth_info = set(stamps["/g1_operation/depth/camera_info"])
    color_matches = sum(value in color_info for value in color_images)
    depth_matches = sum(value in depth_info for value in depth_images)
    return {
        "color_image_count": len(color_images),
        "color_exact_camera_info_matches": color_matches,
        "color_exact_match_ratio": (
            None if not color_images else color_matches / len(color_images)
        ),
        "depth_image_count": len(depth_images),
        "depth_exact_camera_info_matches": depth_matches,
        "depth_exact_match_ratio": (
            None if not depth_images else depth_matches / len(depth_images)
        ),
    }


def audit_lidar_geometry(
    bag: Path, storage_id: str, lidar_topic: str, global_frame: str
) -> dict[str, Any]:
    """Inspect PointCloud2 frames and accumulated TF connectivity."""

    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id=storage_id),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    types = {
        value.name: get_message(value.type)
        for value in reader.get_all_topics_and_types()
    }
    frame_counts: Counter[str] = Counter()
    point_counts: list[int] = []
    edges: Counter[tuple[str, str]] = Counter()
    while reader.has_next():
        topic, serialized, _record_stamp = reader.read_next()
        if topic == lidar_topic:
            message = deserialize_message(serialized, types[topic])
            frame_counts[str(message.header.frame_id)] += 1
            point_counts.append(int(message.width) * int(message.height))
        elif topic in {"/tf", "/tf_static"} and topic in types:
            message = deserialize_message(serialized, types[topic])
            for transform in message.transforms:
                edges[(str(transform.header.frame_id), str(transform.child_frame_id))] += 1

    graph: dict[str, set[str]] = {}
    for parent, child in edges:
        graph.setdefault(parent, set()).add(child)
        graph.setdefault(child, set()).add(parent)

    def reachable(target: str) -> bool:
        if target == global_frame:
            return True
        queue = deque([global_frame])
        visited = {global_frame}
        while queue:
            node = queue.popleft()
            for neighbor in graph.get(node, ()):
                if neighbor == target:
                    return True
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        return False

    frame_connectivity = {
        frame: reachable(frame) for frame in sorted(frame_counts) if frame
    }
    return {
        "lidar_topic": lidar_topic,
        "global_frame": global_frame,
        "message_count": sum(frame_counts.values()),
        "frame_id_counts": dict(sorted(frame_counts.items())),
        "empty_frame_id_messages": frame_counts.get("", 0),
        "point_count": {
            "minimum": min(point_counts) if point_counts else None,
            "median": statistics.median(point_counts) if point_counts else None,
            "maximum": max(point_counts) if point_counts else None,
            "empty_messages": sum(value <= 0 for value in point_counts),
        },
        "tf_edge_counts": {
            f"{parent}->{child}": count
            for (parent, child), count in sorted(edges.items())
        },
        "global_frame_reaches_lidar_frame": frame_connectivity,
        "all_lidar_frames_reachable": bool(frame_connectivity)
        and all(frame_connectivity.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("--mode", choices=("rgbd", "lidar", "fused"), required=True)
    parser.add_argument(
        "--lidar-topic", default="/fast_lio2/cloud_registered_body"
    )
    parser.add_argument("--global-frame", default="map")
    parser.add_argument("--required-topic", action="append", default=[])
    parser.add_argument("--source-label", required=True)
    parser.add_argument("--minimum-color-hz", type=float, default=4.0)
    parser.add_argument("--minimum-depth-hz", type=float, default=8.0)
    parser.add_argument("--minimum-pose-hz", type=float, default=8.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata_path = args.bag / "metadata.yaml"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"rosbag metadata not found: {metadata_path}")
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    info = metadata.get("rosbag2_bagfile_information") or {}
    duration_ns = int((info.get("duration") or {}).get("nanoseconds", 0))
    duration_sec = duration_ns * 1.0e-9
    topics: dict[str, dict[str, Any]] = {}
    for entry in info.get("topics_with_message_count") or []:
        topic = entry.get("topic_metadata") or {}
        name = str(topic.get("name") or "")
        count = int(entry.get("message_count", 0))
        topics[name] = {
            "type": str(topic.get("type") or ""),
            "serialization_format": str(topic.get("serialization_format") or ""),
            "offered_qos_profiles": topic.get("offered_qos_profiles"),
            "message_count": count,
            "average_hz_over_bag_duration": (
                None if duration_sec <= 0.0 else count / duration_sec
            ),
        }
    required = []
    if args.mode in {"rgbd", "fused"}:
        required.extend(RGBD_TOPICS)
    if args.mode in {"lidar", "fused"}:
        required.append(args.lidar_topic)
    required.extend(args.required_topic)
    required = list(dict.fromkeys(required))
    missing = [name for name in required if topics.get(name, {}).get("message_count", 0) <= 0]
    exact_sync = (
        audit_exact_sync(args.bag, str(info.get("storage_identifier") or ""))
        if args.mode in {"rgbd", "fused"} and not missing
        else None
    )
    lidar_geometry = (
        audit_lidar_geometry(
            args.bag,
            str(info.get("storage_identifier") or ""),
            args.lidar_topic,
            args.global_frame,
        )
        if args.mode in {"lidar", "fused"} and not missing
        else None
    )
    threshold_failures: list[str] = []
    if args.mode in {"rgbd", "fused"} and duration_sec > 0.0:
        measured_rates = {
            "color": float(
                topics.get("/g1_operation/color/image_raw", {}).get(
                    "average_hz_over_bag_duration", 0.0
                )
                or 0.0
            ),
            "depth": float(
                topics.get("/g1_operation/depth/image_rect_raw", {}).get(
                    "average_hz_over_bag_duration", 0.0
                )
                or 0.0
            ),
            "pose": float(
                topics.get("/g1_nvblox/camera_pose", {}).get(
                    "average_hz_over_bag_duration", 0.0
                )
                or 0.0
            ),
        }
        minimum_rates = {
            "color": args.minimum_color_hz,
            "depth": args.minimum_depth_hz,
            "pose": args.minimum_pose_hz,
        }
        threshold_failures = [
            f"{name}_hz={measured_rates[name]:.3f} < {minimum_rates[name]:.3f}"
            for name in measured_rates
            if measured_rates[name] < minimum_rates[name]
        ]
        assert exact_sync is not None
        for name in ("color", "depth"):
            ratio = exact_sync[f"{name}_exact_match_ratio"]
            if ratio is None or float(ratio) < 0.99:
                threshold_failures.append(
                    f"{name}_image_camera_info_exact_match_ratio={ratio} < 0.99"
                )
    if lidar_geometry is not None:
        if lidar_geometry["empty_frame_id_messages"]:
            threshold_failures.append("lidar_messages_have_empty_frame_id")
        if lidar_geometry["point_count"]["empty_messages"]:
            threshold_failures.append("lidar_messages_have_zero_points")
        if not lidar_geometry["all_lidar_frames_reachable"]:
            threshold_failures.append(
                f"{args.global_frame}_does_not_reach_all_lidar_frames_in_recorded_tf"
            )
    files = []
    for relative in info.get("relative_file_paths") or []:
        path = args.bag / str(relative)
        files.append(
            {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        )
    report = {
        "schema_version": "dream/nvblox-input-rosbag-audit/v1",
        "status": (
            "PASS"
            if not missing and not threshold_failures and duration_sec > 0.0
            else "FAIL"
        ),
        "mode": args.mode,
        "source_label": args.source_label,
        "bag": str(args.bag.resolve()),
        "storage_identifier": info.get("storage_identifier"),
        "duration_sec": duration_sec,
        "message_count": int(info.get("message_count", 0)),
        "required_topics": required,
        "missing_or_empty_topics": missing,
        "rate_threshold_failures": threshold_failures,
        "minimum_rate_hz": (
            None
            if args.mode == "lidar"
            else {
                "color": args.minimum_color_hz,
                "depth": args.minimum_depth_hz,
                "pose": args.minimum_pose_hz,
            }
        ),
        "topics": topics,
        "exact_image_camera_info_sync": exact_sync,
        "lidar_geometry_and_tf": lidar_geometry,
        "bag_files": files,
        "claims": {
            "sensor_input_captured": not missing and not threshold_failures,
            "nvblox_reconstruction_executed": False,
            "mesh_quality_verified": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite audit: {args.output}")
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
