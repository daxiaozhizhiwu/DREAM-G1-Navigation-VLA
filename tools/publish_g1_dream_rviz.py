#!/usr/bin/env python3
"""Publish DREAM semantic-map artifacts to RViz2.

This is a visualization bridge, not part of the mapping algorithm. It reads a
semantic_map.pkl/semantic_map_live.pkl plus optional frame/object JSON files and
publishes PointCloud2, Path, and MarkerArray topics.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", required=True, help="semantic_map.pkl or semantic_map_live.pkl.")
    parser.add_argument("--frames-jsonl", default="", help="Optional frames.jsonl for trajectory.")
    parser.add_argument("--scene-objects-json", default="", help="Optional scene_objects.json or persistent_scene_objects.json.")
    parser.add_argument("--frontier-json", default="", help="Optional frontier_latest.json.")
    parser.add_argument("--rgb-image", default="", help="Optional rgb_latest.png for RViz Image display.")
    parser.add_argument("--frame-id", default="map")
    parser.add_argument("--rate", type=float, default=1.0)
    parser.add_argument("--watch", action="store_true", help="Reload files every publish tick.")
    parser.add_argument("--max-points", type=int, default=250000)
    parser.add_argument("--load-retries", type=int, default=5)
    parser.add_argument("--load-retry-sleep", type=float, default=0.5)
    parser.add_argument("--semantic-topic", default="/dream/semantic_cloud")
    parser.add_argument("--rgb-topic", default="/dream/rgb_image")
    parser.add_argument("--trajectory-topic", default="/dream/trajectory")
    parser.add_argument("--markers-topic", default="/dream/object_markers")
    parser.add_argument("--frontier-topic", default="/dream/frontier_goal")
    parser.add_argument("--marker-scale", type=float, default=0.08)
    parser.add_argument("--no-publish-tf", action="store_true")
    return parser.parse_args()


def to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def normalize_rgb(value: Any) -> np.ndarray:
    colors = to_numpy(value)
    if colors.size == 0:
        return colors.astype(np.uint8)
    if colors.max() <= 1.0:
        colors = colors * 255.0
    return np.clip(colors, 0, 255).astype(np.uint8)


def load_semantic_map(path: Path, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(path)
    if path.stat().st_size <= 0:
        raise EOFError(f"{path} is empty")
    with path.open("rb") as handle:
        data = pickle.load(handle)
    points = to_numpy(data["combined_xyz"]).astype(np.float32, copy=False).reshape((-1, 3))
    colors = normalize_rgb(data["combined_rgb"]).reshape((-1, 3))
    if max_points > 0 and points.shape[0] > max_points:
        rng = np.random.default_rng(7)
        idx = np.sort(rng.choice(np.arange(points.shape[0]), size=max_points, replace=False))
        points = points[idx]
        colors = colors[idx]
    return points, colors


def load_frames(path: Path) -> list[np.ndarray]:
    if not path.exists():
        return []
    poses: list[np.ndarray] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            pose = item.get("base_pose")
            if pose is None:
                continue
            arr = np.asarray(pose, dtype=np.float64).reshape((4, 4))
            poses.append(arr)
    return poses


def load_objects(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        return list(data.get("objects", []))
    return list(data)


def load_frontier(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_rgb_image(path: Path) -> np.ndarray | None:
    if not path.exists() or path.stat().st_size <= 0:
        return None
    import cv2

    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def make_image_msg(image: np.ndarray, frame_id: str, stamp: Any) -> Any:
    from sensor_msgs.msg import Image

    msg = Image()
    msg.header.frame_id = frame_id
    msg.header.stamp = stamp
    msg.height = int(image.shape[0])
    msg.width = int(image.shape[1])
    msg.encoding = "rgb8"
    msg.is_bigendian = False
    msg.step = int(image.shape[1] * 3)
    msg.data = image.astype(np.uint8, copy=False).tobytes()
    return msg


def make_cloud_msg(points: np.ndarray, colors: np.ndarray, frame_id: str, stamp: Any) -> Any:
    from sensor_msgs_py import point_cloud2
    from sensor_msgs.msg import PointField
    from std_msgs.msg import Header

    header = Header()
    header.frame_id = frame_id
    header.stamp = stamp
    rgb_uint32 = (
        (colors[:, 0].astype(np.uint32) << 16)
        | (colors[:, 1].astype(np.uint32) << 8)
        | colors[:, 2].astype(np.uint32)
    )
    rgb_float32 = rgb_uint32.view(np.float32)
    cloud = np.column_stack([points.astype(np.float32), rgb_float32])
    fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1),
    ]
    return point_cloud2.create_cloud(header, fields, cloud.tolist())


def make_path_msg(poses: list[np.ndarray], frame_id: str, stamp: Any) -> Any:
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Path

    path = Path()
    path.header.frame_id = frame_id
    path.header.stamp = stamp
    for pose in poses:
        ps = PoseStamped()
        ps.header.frame_id = frame_id
        ps.header.stamp = stamp
        ps.pose.position.x = float(pose[0, 3])
        ps.pose.position.y = float(pose[1, 3])
        ps.pose.position.z = float(pose[2, 3])
        ps.pose.orientation.w = 1.0
        path.poses.append(ps)
    return path


def make_marker_array(objects: list[dict[str, Any]], frame_id: str, stamp: Any, marker_scale: float) -> Any:
    from visualization_msgs.msg import Marker, MarkerArray

    markers = MarkerArray()
    for idx, obj in enumerate(objects):
        center = np.asarray(obj.get("center", [0, 0, 0]), dtype=float)
        extent = np.asarray(obj.get("bbox_extent", [marker_scale, marker_scale, marker_scale]), dtype=float)
        marker = Marker()
        marker.header.frame_id = frame_id
        marker.header.stamp = stamp
        marker.ns = obj.get("class_name", "object")
        marker.id = idx
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        marker.pose.position.x = float(center[0])
        marker.pose.position.y = float(center[1])
        marker.pose.position.z = float(center[2])
        marker.pose.orientation.w = 1.0
        marker.scale.x = max(float(extent[0]), marker_scale)
        marker.scale.y = max(float(extent[1]), marker_scale)
        marker.scale.z = max(float(extent[2]), marker_scale)
        state = obj.get("state", "active")
        marker.color.a = 0.22 if state == "stale" else 0.35
        marker.color.r = 1.0 if state == "removed" else 0.1
        marker.color.g = 0.7 if state != "removed" else 0.1
        marker.color.b = 0.1 if state == "active" else 1.0
        markers.markers.append(marker)

        text = Marker()
        text.header.frame_id = frame_id
        text.header.stamp = stamp
        text.ns = "object_labels"
        text.id = idx + 100000
        text.type = Marker.TEXT_VIEW_FACING
        text.action = Marker.ADD
        text.pose.position.x = float(center[0])
        text.pose.position.y = float(center[1])
        text.pose.position.z = float(center[2] + extent[2] / 2.0 + 0.12)
        text.pose.orientation.w = 1.0
        text.scale.z = 0.16
        text.color.a = 0.85
        text.color.r = 1.0
        text.color.g = 1.0
        text.color.b = 1.0
        text.text = f"{obj.get('persistent_id', obj.get('object_id', '?'))}\\n{obj.get('class_name', '?')}:{state}"
        markers.markers.append(text)
    return markers


def make_frontier_markers(frontier: dict[str, Any] | None, frame_id: str, stamp: Any) -> Any:
    from visualization_msgs.msg import Marker, MarkerArray

    markers = MarkerArray()
    if not frontier or not frontier.get("ok"):
        return markers
    goal = frontier.get("goal_xyt")
    point = frontier.get("frontier_point_xy")
    if not goal:
        return markers
    goal_marker = Marker()
    goal_marker.header.frame_id = frame_id
    goal_marker.header.stamp = stamp
    goal_marker.ns = "frontier"
    goal_marker.id = 1
    goal_marker.type = Marker.SPHERE
    goal_marker.action = Marker.ADD
    goal_marker.pose.position.x = float(goal[0])
    goal_marker.pose.position.y = float(goal[1])
    goal_marker.pose.position.z = 0.12
    goal_marker.pose.orientation.w = 1.0
    goal_marker.scale.x = 0.22
    goal_marker.scale.y = 0.22
    goal_marker.scale.z = 0.22
    goal_marker.color.a = 0.9
    goal_marker.color.r = 1.0
    goal_marker.color.g = 0.9
    goal_marker.color.b = 0.0
    markers.markers.append(goal_marker)
    if point:
        point_marker = Marker()
        point_marker.header.frame_id = frame_id
        point_marker.header.stamp = stamp
        point_marker.ns = "frontier"
        point_marker.id = 2
        point_marker.type = Marker.SPHERE
        point_marker.action = Marker.ADD
        point_marker.pose.position.x = float(point[0])
        point_marker.pose.position.y = float(point[1])
        point_marker.pose.position.z = 0.12
        point_marker.pose.orientation.w = 1.0
        point_marker.scale.x = 0.16
        point_marker.scale.y = 0.16
        point_marker.scale.z = 0.16
        point_marker.color.a = 0.9
        point_marker.color.r = 0.0
        point_marker.color.g = 0.8
        point_marker.color.b = 1.0
        markers.markers.append(point_marker)
    return markers


def main() -> None:
    args = parse_args()
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs.msg import Image
    from nav_msgs.msg import Path as RosPath
    from visualization_msgs.msg import MarkerArray

    rclpy.init(args=None)
    node = Node("dream_rviz_publisher")
    cloud_pub = node.create_publisher(PointCloud2, args.semantic_topic, 1)
    image_pub = node.create_publisher(Image, args.rgb_topic, 1)
    path_pub = node.create_publisher(RosPath, args.trajectory_topic, 1)
    marker_pub = node.create_publisher(MarkerArray, args.markers_topic, 1)
    frontier_pub = node.create_publisher(MarkerArray, args.frontier_topic, 1)
    if not args.no_publish_tf:
        from geometry_msgs.msg import TransformStamped
        from tf2_ros import StaticTransformBroadcaster

        tf_broadcaster = StaticTransformBroadcaster(node)
        tf_msg = TransformStamped()
        tf_msg.header.stamp = node.get_clock().now().to_msg()
        tf_msg.header.frame_id = args.frame_id
        tf_msg.child_frame_id = f"{args.frame_id}_identity"
        tf_msg.transform.rotation.w = 1.0
        tf_broadcaster.sendTransform(tf_msg)
    map_path = Path(args.map).expanduser()
    frames_path = Path(args.frames_jsonl).expanduser() if args.frames_jsonl else None
    objects_path = Path(args.scene_objects_json).expanduser() if args.scene_objects_json else None
    frontier_path = Path(args.frontier_json).expanduser() if args.frontier_json else None
    rgb_path = Path(args.rgb_image).expanduser() if args.rgb_image else None
    cached: tuple[Any, Any, Any, Any, Any, Any] | None = None

    def load_all() -> tuple[Any, Any, Any, Any, Any, Any]:
        last_exc: Exception | None = None
        for attempt in range(max(1, int(args.load_retries))):
            try:
                points, colors = load_semantic_map(map_path, args.max_points)
                poses = load_frames(frames_path) if frames_path else []
                objects = load_objects(objects_path) if objects_path else []
                frontier = load_frontier(frontier_path) if frontier_path else None
                image = load_rgb_image(rgb_path) if rgb_path else None
                return points, colors, poses, objects, frontier, image
            except (EOFError, pickle.UnpicklingError, FileNotFoundError, json.JSONDecodeError) as exc:
                last_exc = exc
                if attempt + 1 < max(1, int(args.load_retries)):
                    time.sleep(max(0.05, float(args.load_retry_sleep)))
        raise RuntimeError(f"Failed to load DREAM visualization files after retries: {last_exc!r}") from last_exc

    print("[rviz] publishing:")
    print(f"  semantic:   {args.semantic_topic}")
    print(f"  rgb:        {args.rgb_topic}")
    print(f"  trajectory: {args.trajectory_topic}")
    print(f"  markers:    {args.markers_topic}")
    print(f"  frontier:   {args.frontier_topic}")
    print(f"  map:        {map_path}")
    try:
        while rclpy.ok():
            if cached is None or args.watch:
                try:
                    cached = load_all()
                except RuntimeError as exc:
                    if cached is None:
                        print(f"[rviz] waiting for readable map: {exc}")
                        rclpy.spin_once(node, timeout_sec=0.05)
                        time.sleep(max(0.2, float(args.load_retry_sleep)))
                        continue
                    print(f"[rviz] warning: reload failed; reusing previous frame: {exc}")
            points, colors, poses, objects, frontier, image = cached
            stamp = node.get_clock().now().to_msg()
            cloud_pub.publish(make_cloud_msg(points, colors, args.frame_id, stamp))
            if image is not None:
                image_pub.publish(make_image_msg(image, args.frame_id, stamp))
            if poses:
                path_pub.publish(make_path_msg(poses, args.frame_id, stamp))
            if objects:
                marker_pub.publish(make_marker_array(objects, args.frame_id, stamp, args.marker_scale))
            if frontier:
                frontier_pub.publish(make_frontier_markers(frontier, args.frame_id, stamp))
            rclpy.spin_once(node, timeout_sec=0.01)
            time.sleep(max(0.05, 1.0 / max(args.rate, 0.1)))
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
