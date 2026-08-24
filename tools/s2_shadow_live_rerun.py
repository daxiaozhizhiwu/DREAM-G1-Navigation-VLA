#!/usr/bin/env python3
"""Visualize the complete S2 perception/nav chain without controlling S2.

Inputs are the GPU-local, session-bound ``/s2_relay/*`` topics.  This process
creates ROS subscriptions only.  It has no publisher, client, action client,
TF broadcaster, or command transport.  An optional navigation JSON artifact is
read and displayed as a dry-run proposal; it is never sent anywhere.

Until the S2 coarse semantic adapter is started, the relation panel explicitly
shows an empty authoritative graph.  If an S2 Stage-1 world-model output
directory is supplied, only its ``ground_truth_used=false``,
``authoritative_only=true`` graph and advisory-only queue are displayed.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.s2_camera_tcp_config import load_s2_camera_tcp_config  # noqa: E402
from dream.s2_relay_protocol import decode_session_state  # noqa: E402
from dream.s2_shadow_rerun import (  # noqa: E402
    VoxelColorAccumulator,
    depth_colormap,
    empty_relation_graph,
    load_display_extrinsic,
    load_semantic_display_state,
    load_shadow_navigation_state,
    navigation_queue_markdown,
    occupancy_grid_to_rgb,
    occupancy_world_layers,
    pose_matrix,
    project_sparse_rgbd_to_map,
    render_relation_hierarchy,
)


DEFAULT_CONFIG = ROOT / "configs" / "robots" / "s2_real_stage1.yaml"
DEFAULT_EXTRINSIC = (
    ROOT / "configs" / "robots" / "s2_base_camera_extrinsic.yaml"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--extrinsic", default=str(DEFAULT_EXTRINSIC))
    parser.add_argument(
        "--allow-unvalidated-display-extrinsic",
        action="store_true",
        help=(
            "Permit the controller-service candidate transform for a clearly "
            "labelled, no-motion visualization. It remains inadmissible as "
            "formal metric evidence."
        ),
    )
    parser.add_argument(
        "--world-model-dir",
        default="",
        help=(
            "Optional S2 Stage-1 world-model output directory. If omitted, "
            "the semantic graph is explicitly shown as not_run/empty."
        ),
    )
    parser.add_argument(
        "--shadow-navigation-json",
        default="",
        help=(
            "Optional local dry-run navigation state. The file must explicitly "
            "disable motion and dispatch."
        ),
    )
    parser.add_argument("--viewer", choices=("browser", "native"), default="browser")
    parser.add_argument("--grpc-port", type=int, default=0)
    parser.add_argument("--web-port", type=int, default=0)
    parser.add_argument("--save-rrd", default="")
    parser.add_argument("--voxel-resolution-m", type=float, default=0.04)
    parser.add_argument("--max-accumulated-points", type=int, default=120_000)
    parser.add_argument("--max-current-points", type=int, default=8_000)
    parser.add_argument("--point-radius", type=float, default=0.018)
    parser.add_argument("--min-depth-m", type=float, default=0.10)
    parser.add_argument("--max-depth-m", type=float, default=5.50)
    parser.add_argument("--max-pending-captures", type=int, default=12)
    parser.add_argument("--status-every-sec", type=float, default=5.0)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Exit after N synchronized frames; zero runs until Ctrl-C.",
    )
    parser.add_argument(
        "--audit-jsonl",
        default="",
        help="Optional per-frame display audit (no images or control commands).",
    )
    return parser.parse_args()


def choose_port(requested: int, used: set[int] | None = None) -> int:
    used = set(used or set())
    if int(requested) > 0:
        if not 1 <= int(requested) <= 65535:
            raise ValueError("port must be in [1,65535]")
        if int(requested) in used:
            raise ValueError("requested port is already reserved")
        return int(requested)
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as candidate:
            candidate.bind(("127.0.0.1", 0))
            port = int(candidate.getsockname()[1])
        if port not in used:
            return port


def setup_rerun(args: argparse.Namespace) -> Any:
    import rerun as rr
    import rerun.blueprint as rrb

    blueprint = rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial3DView(name="DREAM S2 3D map", origin="/world"),
                rrb.Vertical(
                    rrb.Spatial2DView(name="RGB", origin="/camera/rgb"),
                    rrb.Spatial2DView(
                        name="Sparse RGB-D depth (raw; not semantic)",
                        origin="/camera/depth",
                    ),
                    rrb.Spatial2DView(
                        name="LiDAR navigation occupancy",
                        origin="/map2d/lidar",
                    ),
                ),
                rrb.Vertical(
                    rrb.Spatial2DView(
                        name="hierarchical relation graph",
                        origin="/online_world_model/relation_hierarchy",
                        background=[24, 28, 36],
                    ),
                    rrb.TextDocumentView(
                        name="navigation queue (shadow)",
                        origin="/online_world_model/navigation_queue",
                    ),
                    rrb.TextDocumentView(name="status", origin="/status"),
                    row_shares=[3, 2, 1],
                ),
                column_shares=[2, 1, 1.5],
            ),
            rrb.TimePanel(state=True),
        ),
        collapse_panels=False,
    )
    rr.init(
        "DREAM_S2_shadow_live_pipeline",
        spawn=False,
        default_blueprint=blueprint,
    )
    if str(args.save_rrd).strip():
        destination = Path(args.save_rrd).expanduser().resolve()
        destination.parent.mkdir(parents=True, exist_ok=True)
        rr.save(destination)
        print(f"[s2-shadow] recording sink: {destination}")
    grpc_port = choose_port(int(args.grpc_port))
    if args.viewer == "native":
        rr.spawn(
            port=grpc_port,
            connect=True,
            detach_process=True,
            default_blueprint=blueprint,
        )
        print(f"[s2-shadow] Rerun native viewer port: {grpc_port}")
    else:
        web_port = choose_port(int(args.web_port), used={grpc_port})
        server_uri = rr.serve_grpc(
            grpc_port=grpc_port,
            server_memory_limit="4GB",
        )
        rr.serve_web_viewer(
            web_port=web_port,
            open_browser=True,
            connect_to=server_uri,
        )
        print(f"[s2-shadow] Rerun web viewer: http://127.0.0.1:{web_port}")
        print(f"[s2-shadow] Rerun gRPC URI: {server_uri}")
    rr.send_blueprint(blueprint)
    return rr


def image_message_to_rgb(message: Any) -> np.ndarray:
    if (
        str(message.encoding).lower() != "rgb8"
        or bool(message.is_bigendian)
        or int(message.step) != int(message.width) * 3
    ):
        raise ValueError("RGB relay message differs from frozen rgb8 contract")
    array = np.frombuffer(bytes(message.data), dtype=np.uint8)
    expected = int(message.height) * int(message.width) * 3
    if array.size != expected:
        raise ValueError("RGB byte count differs from height*width*3")
    return array.reshape(int(message.height), int(message.width), 3).copy()


def image_message_to_depth(message: Any) -> np.ndarray:
    if (
        str(message.encoding).lower() != "32fc1"
        or bool(message.is_bigendian)
        or int(message.step) != int(message.width) * 4
    ):
        raise ValueError("depth relay message differs from frozen 32FC1 contract")
    array = np.frombuffer(bytes(message.data), dtype="<f4")
    expected = int(message.height) * int(message.width)
    if array.size != expected:
        raise ValueError("depth byte count differs from height*width")
    result = array.reshape(int(message.height), int(message.width)).copy()
    result[~np.isfinite(result) | (result <= 0.0)] = np.nan
    return result


def camera_info_matrix(message: Any) -> np.ndarray:
    matrix = np.asarray(message.k, dtype=np.float64).reshape(3, 3)
    if (
        int(message.width) < 1
        or int(message.height) < 1
        or not np.all(np.isfinite(matrix))
        or float(matrix[0, 0]) <= 0.0
        or float(matrix[1, 1]) <= 0.0
    ):
        raise ValueError("CameraInfo is invalid")
    return matrix


def validate_capture_frame_ids(messages: dict[str, Any], expected: str) -> None:
    observed = {
        kind: str(message.header.frame_id)
        for kind, message in messages.items()
        if kind in {"rgb", "depth", "info"}
    }
    if set(observed.values()) != {str(expected)}:
        raise ValueError(
            f"camera frame_ids differ from {expected!r}: {observed}"
        )


def odom_matrix(message: Any) -> np.ndarray:
    if str(message.header.frame_id) != "map":
        raise ValueError("capture odom must use frame_id=map")
    if str(message.child_frame_id) != "base_link":
        raise ValueError("capture odom must use child_frame_id=base_link")
    position = message.pose.pose.position
    orientation = message.pose.pose.orientation
    return pose_matrix(
        (position.x, position.y, position.z),
        (orientation.x, orientation.y, orientation.z, orientation.w),
    )


def stamp_ns(message: Any) -> int:
    return (
        int(message.header.stamp.sec) * 1_000_000_000
        + int(message.header.stamp.nanosec)
    )


class ExactCaptureAssembler:
    """Bounded exact-stamp join for RGB, depth, intrinsics, and capture pose."""

    KINDS = ("rgb", "depth", "info", "odom")

    def __init__(self, max_pending: int) -> None:
        if int(max_pending) < 2:
            raise ValueError("max_pending must be at least 2")
        self.max_pending = int(max_pending)
        self.queues = {
            kind: collections.OrderedDict() for kind in self.KINDS
        }
        self.dropped = 0

    def add(self, kind: str, message: Any) -> None:
        if kind not in self.queues:
            raise ValueError(f"unknown capture kind {kind!r}")
        key = stamp_ns(message)
        queue = self.queues[kind]
        queue[key] = message
        while len(queue) > self.max_pending:
            queue.popitem(last=False)
            self.dropped += 1

    def latest_ready(self) -> tuple[int, dict[str, Any]] | None:
        common: set[int] | None = None
        for queue in self.queues.values():
            keys = set(queue)
            common = keys if common is None else common & keys
        if not common:
            return None
        key = max(common)
        bundle = {kind: queue.pop(key) for kind, queue in self.queues.items()}
        for queue in self.queues.values():
            stale = [candidate for candidate in queue if candidate <= key]
            for candidate in stale:
                queue.pop(candidate, None)
                self.dropped += 1
        return key, bundle


def map_snapshot(message: Any) -> dict[str, Any]:
    if str(message.header.frame_id) != "map":
        raise ValueError("OccupancyGrid must use frame_id=map")
    width, height = int(message.info.width), int(message.info.height)
    cells = np.asarray(message.data, dtype=np.int16)
    if width < 1 or height < 1 or cells.size != width * height:
        raise ValueError("OccupancyGrid dimensions/data are invalid")
    grid = cells.reshape(height, width)
    origin = message.info.origin
    quaternion = (
        float(origin.orientation.x),
        float(origin.orientation.y),
        float(origin.orientation.z),
        float(origin.orientation.w),
    )
    free, occupied = occupancy_world_layers(
        grid,
        resolution_m=float(message.info.resolution),
        origin_xy=(float(origin.position.x), float(origin.position.y)),
        origin_quaternion_xyzw=quaternion,
    )
    return {
        "grid": grid,
        "image": occupancy_grid_to_rgb(grid),
        "free_points": free,
        "occupied_points": occupied,
        "resolution_m": float(message.info.resolution),
        "origin_xy": (
            float(origin.position.x),
            float(origin.position.y),
        ),
        "origin_rotation": np.asarray(
            [
                [
                    1.0 - 2.0 * (
                        float(origin.orientation.y) ** 2
                        + float(origin.orientation.z) ** 2
                    ),
                    2.0 * (
                        float(origin.orientation.x)
                        * float(origin.orientation.y)
                        - float(origin.orientation.z)
                        * float(origin.orientation.w)
                    ),
                ],
                [
                    2.0 * (
                        float(origin.orientation.x)
                        * float(origin.orientation.y)
                        + float(origin.orientation.z)
                        * float(origin.orientation.w)
                    ),
                    1.0 - 2.0 * (
                        float(origin.orientation.x) ** 2
                        + float(origin.orientation.z) ** 2
                    ),
                ],
            ],
            dtype=np.float64,
        ),
    }


def overlay_pose_and_goal(
    map_state: dict[str, Any],
    map_from_base: np.ndarray,
    navigation: dict[str, Any],
) -> np.ndarray:
    image = np.asarray(map_state["image"]).copy()
    origin = np.asarray(map_state["origin_xy"], dtype=np.float64)
    rotation = np.asarray(map_state["origin_rotation"], dtype=np.float64)
    resolution = float(map_state["resolution_m"])
    height = int(map_state["grid"].shape[0])

    def pixel(world_xy: Any) -> tuple[int, int] | None:
        value = np.asarray(world_xy, dtype=np.float64)
        if value.shape != (2,) or not np.all(np.isfinite(value)):
            return None
        local = rotation.T @ (value - origin)
        col = int(np.floor(local[0] / resolution))
        row = int(np.floor(local[1] / resolution))
        if not (
            0 <= col < int(map_state["grid"].shape[1])
            and 0 <= row < height
        ):
            return None
        return col, height - 1 - row

    robot = pixel(map_from_base[:2, 3])
    if robot is not None:
        cv2.circle(image, robot, 5, (0, 220, 255), -1, cv2.LINE_AA)
    goal = navigation.get("goal_xyt") or navigation.get("goal")
    if isinstance(goal, (list, tuple)) and len(goal) >= 2:
        target = pixel((goal[0], goal[1]))
        if target is not None:
            cv2.circle(image, target, 6, (176, 95, 235), -1, cv2.LINE_AA)
            if robot is not None:
                cv2.line(image, robot, target, (176, 95, 235), 2, cv2.LINE_AA)
    return image


def main() -> None:
    args = parse_args()
    if int(args.max_pending_captures) < 2:
        raise SystemExit("--max-pending-captures must be at least 2")
    if int(args.max_accumulated_points) < 1:
        raise SystemExit("--max-accumulated-points must be positive")
    if float(args.status_every_sec) <= 0.0:
        raise SystemExit("--status-every-sec must be positive")
    if int(args.max_frames) < 0:
        raise SystemExit("--max-frames cannot be negative")

    camera_config = load_s2_camera_tcp_config(Path(args.config))
    extrinsic = load_display_extrinsic(
        args.extrinsic,
        allow_unvalidated=bool(args.allow_unvalidated_display_extrinsic),
    )
    world_model_dir = (
        Path(args.world_model_dir).expanduser().resolve()
        if str(args.world_model_dir).strip()
        else None
    )
    shadow_navigation_path = (
        Path(args.shadow_navigation_json).expanduser().resolve()
        if str(args.shadow_navigation_json).strip()
        else None
    )
    audit_path = (
        Path(args.audit_jsonl).expanduser().resolve()
        if str(args.audit_jsonl).strip()
        else None
    )
    if audit_path is not None:
        audit_path.parent.mkdir(parents=True, exist_ok=True)

    rr = setup_rerun(args)

    import rclpy
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy.callback_groups import (
        MutuallyExclusiveCallbackGroup,
        ReentrantCallbackGroup,
    )
    from rclpy.executors import ExternalShutdownException
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
    )
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import String

    sensor_qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=12,
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
    )
    latched_qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )

    class S2ShadowRerunNode(Node):
        """Subscriptions-only dashboard node."""

        def __init__(self) -> None:
            super().__init__("s2_shadow_live_rerun")
            self.assembler = ExactCaptureAssembler(
                int(args.max_pending_captures)
            )
            self.assembler_lock = threading.Lock()
            # Rerun compression/logging may take longer than one 2-Hz capture
            # interval.  Acquisition uses a separate reentrant group so DDS
            # callbacks keep draining while one mutually-exclusive display
            # update is in progress.  The bounded exact-stamp assembler then
            # selects the newest complete capture.
            self.acquisition_callbacks = ReentrantCallbackGroup()
            self.display_callbacks = MutuallyExclusiveCallbackGroup()
            self.accumulator = VoxelColorAccumulator(
                float(args.voxel_resolution_m),
                int(args.max_accumulated_points),
            )
            self.map_state: dict[str, Any] | None = None
            self.map_generation = 0
            self.logged_map_generation = -1
            self.relation_signature = ""
            self.navigation_signature = ""
            self.session_state: dict[str, Any] | None = None
            self.trajectory: list[list[float]] = []
            self.frames = 0
            self.rejected = 0
            self.last_error = ""
            self.last_status_wall = 0.0
            self.stop_requested = False
            self.create_subscription(
                Image,
                camera_config.output_topics["rgb"],
                lambda message: self.on_capture("rgb", message),
                sensor_qos,
                callback_group=self.acquisition_callbacks,
            )
            self.create_subscription(
                Image,
                camera_config.output_topics["depth"],
                lambda message: self.on_capture("depth", message),
                sensor_qos,
                callback_group=self.acquisition_callbacks,
            )
            self.create_subscription(
                CameraInfo,
                camera_config.output_topics["camera_info"],
                lambda message: self.on_capture("info", message),
                sensor_qos,
                callback_group=self.acquisition_callbacks,
            )
            self.create_subscription(
                Odometry,
                camera_config.output_topics["capture_odom"],
                lambda message: self.on_capture("odom", message),
                sensor_qos,
                callback_group=self.acquisition_callbacks,
            )
            self.create_subscription(
                OccupancyGrid,
                "/s2_relay/map",
                self.on_map,
                latched_qos,
                callback_group=self.acquisition_callbacks,
            )
            self.create_subscription(
                String,
                camera_config.nav_receiver_session_state_topic,
                self.on_session,
                latched_qos,
                callback_group=self.acquisition_callbacks,
            )
            self.create_timer(
                0.05,
                self.process_latest,
                callback_group=self.display_callbacks,
            )
            self.get_logger().warning(
                "SHADOW MODE: subscriptions and local Rerun logging only; "
                "this node has no publisher/client/action/TF/control surface"
            )
            self.get_logger().warning(extrinsic.warning)

        def on_capture(self, kind: str, message: Any) -> None:
            with self.assembler_lock:
                self.assembler.add(kind, message)

        def on_map(self, message: OccupancyGrid) -> None:
            try:
                self.map_state = map_snapshot(message)
                self.map_generation += 1
            except Exception as error:
                self.last_error = f"map rejected: {type(error).__name__}: {error}"
                self.get_logger().error(self.last_error)

        def on_session(self, message: String) -> None:
            try:
                state = decode_session_state(message.data)
                if int(state["map_revision"]) < 1:
                    raise ValueError("session has no materialized map")
                previous = self.session_state
                if previous is not None:
                    if int(state["map_revision"]) < int(
                        previous["map_revision"]
                    ):
                        raise ValueError("map revision rollback")
                    if str(state["session_id"]) != str(previous["session_id"]):
                        self.accumulator.clear()
                        self.trajectory.clear()
                        self.map_state = None
                        self.get_logger().warning(
                            "nav session changed; cleared display-only point "
                            "accumulator and trajectory"
                        )
                self.session_state = state
            except Exception as error:
                self.session_state = None
                self.last_error = (
                    f"session rejected: {type(error).__name__}: {error}"
                )
                self.get_logger().error(self.last_error)

        def append_audit(self, payload: dict[str, Any]) -> None:
            if audit_path is None:
                return
            with audit_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(payload, ensure_ascii=False, allow_nan=False)
                    + "\n"
                )

        def process_latest(self) -> None:
            if self.stop_requested:
                if rclpy.ok():
                    rclpy.shutdown()
                return
            with self.assembler_lock:
                ready = self.assembler.latest_ready()
            if ready is None:
                return
            capture_key, messages = ready
            if self.map_state is None or self.session_state is None:
                self.rejected += 1
                self.last_error = (
                    "capture withheld: /s2_relay/map or session_state unavailable"
                )
                return
            try:
                rgb = image_message_to_rgb(messages["rgb"])
                depth = image_message_to_depth(messages["depth"])
                intrinsics = camera_info_matrix(messages["info"])
                map_from_base = odom_matrix(messages["odom"])
                validate_capture_frame_ids(
                    messages,
                    camera_config.frame_id,
                )
                if (
                    rgb.shape[:2] != depth.shape
                    or int(messages["info"].width) != rgb.shape[1]
                    or int(messages["info"].height) != rgb.shape[0]
                ):
                    raise ValueError("RGB/depth/CameraInfo dimensions differ")
                map_from_camera = map_from_base @ extrinsic.matrix
                points, colors, projection = project_sparse_rgbd_to_map(
                    rgb,
                    depth,
                    intrinsics,
                    map_from_camera,
                    min_depth_m=float(args.min_depth_m),
                    max_depth_m=float(args.max_depth_m),
                    max_points=int(args.max_current_points),
                )
                self.accumulator.update(points, colors)
                position = map_from_base[:3, 3].astype(float).tolist()
                if (
                    not self.trajectory
                    or np.linalg.norm(
                        np.asarray(position) - np.asarray(self.trajectory[-1])
                    )
                    >= 0.01
                ):
                    self.trajectory.append(position)
                    self.trajectory = self.trajectory[-10_000:]
                semantic = load_semantic_display_state(world_model_dir)
                navigation = load_shadow_navigation_state(
                    shadow_navigation_path
                )
                graph = semantic.get("graph") or {}
                graph_session = str(graph.get("map_session_id") or "")
                if (
                    graph_session
                    and graph_session != str(self.session_state["session_id"])
                ):
                    semantic = {
                        "status": "withheld",
                        "reason": "world_model_session_mismatch",
                        "graph": empty_relation_graph(
                            semantic_reason="world_model_session_mismatch"
                        ),
                        "queue": [],
                    }
                else:
                    graph_revision = graph.get("map_revision")
                    if (
                        graph_revision is not None
                        and int(graph_revision)
                        > int(self.session_state["map_revision"])
                    ):
                        semantic = {
                            "status": "withheld",
                            "reason": "world_model_revision_ahead_of_relay",
                            "graph": empty_relation_graph(
                                semantic_reason=(
                                    "world_model_revision_ahead_of_relay"
                                )
                            ),
                            "queue": [],
                        }
                nav_session = str(navigation.get("nav_session_id") or "")
                if (
                    navigation.get("binding_status")
                    == "map_bound_shadow_protocol"
                    and nav_session != str(self.session_state["session_id"])
                ):
                    navigation = {
                        **navigation,
                        "available": False,
                        "goal_xyt": None,
                        "reason": "shadow_queue_session_mismatch",
                    }
                elif (
                    navigation.get("binding_status")
                    == "map_bound_shadow_protocol"
                    and int(navigation.get("map_revision", -1))
                    != int(self.session_state["map_revision"])
                ):
                    navigation = {
                        **navigation,
                        "available": False,
                        "goal_xyt": None,
                        "reason": "shadow_queue_map_revision_stale",
                    }
                frame_index = self.frames
                rr.set_time("capture", sequence=frame_index)
                self.frames += 1
                accumulated_points, accumulated_colors = (
                    self.accumulator.arrays()
                )
                if accumulated_points.size:
                    rr.log(
                        "/world/rgbd_points",
                        rr.Points3D(
                            positions=accumulated_points,
                            colors=accumulated_colors,
                            radii=float(args.point_radius),
                        ),
                    )
                rr.log("/camera/rgb", rr.Image(rgb).compress(jpeg_quality=88))
                rr.log("/camera/depth", rr.Image(depth_colormap(depth)))
                map_image = overlay_pose_and_goal(
                    self.map_state,
                    map_from_base,
                    navigation,
                )
                rr.log("/map2d/lidar", rr.Image(map_image))
                relation_signature = json.dumps(
                    {
                        "status": semantic.get("status"),
                        "reason": semantic.get("reason"),
                        "graph": semantic.get("graph"),
                        "queue": semantic.get("queue"),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                    default=str,
                )
                if relation_signature != self.relation_signature:
                    rr.log(
                        "/online_world_model/relation_hierarchy",
                        rr.Image(
                            render_relation_hierarchy(semantic)[:, :, ::-1]
                        ).compress(jpeg_quality=92),
                    )
                    self.relation_signature = relation_signature
                navigation_markdown = navigation_queue_markdown(
                    semantic,
                    navigation,
                )
                if navigation_markdown != self.navigation_signature:
                    rr.log(
                        "/online_world_model/navigation_queue",
                        rr.TextDocument(
                            navigation_markdown,
                            media_type=rr.MediaType.MARKDOWN,
                        ),
                    )
                    self.navigation_signature = navigation_markdown
                if self.logged_map_generation != self.map_generation:
                    if self.map_state["free_points"].size:
                        rr.log(
                            "/world/lidar/free",
                            rr.Points3D(
                                self.map_state["free_points"],
                                colors=[170, 170, 170],
                                radii=0.018,
                            ),
                        )
                    if self.map_state["occupied_points"].size:
                        rr.log(
                            "/world/lidar/obstacles",
                            rr.Points3D(
                                self.map_state["occupied_points"],
                                colors=[235, 55, 55],
                                radii=0.028,
                            ),
                        )
                    self.logged_map_generation = self.map_generation
                rr.log(
                    "/world/robot",
                    rr.Transform3D(
                        translation=map_from_base[:3, 3],
                        mat3x3=map_from_base[:3, :3],
                        axis_length=0.35,
                    ),
                )
                rr.log(
                    "/world/robot/blob",
                    rr.Points3D(
                        [map_from_base[:3, 3]],
                        colors=[255, 255, 0],
                        radii=0.12,
                    ),
                )
                if len(self.trajectory) >= 2:
                    rr.log(
                        "/world/trajectory",
                        rr.LineStrips3D(
                            [self.trajectory],
                            colors=[0, 220, 255],
                            radii=0.02,
                        ),
                    )
                goal = navigation.get("goal_xyt") or navigation.get("goal")
                if (
                    navigation.get("available")
                    and isinstance(goal, (list, tuple))
                    and len(goal) >= 2
                ):
                    rr.log(
                        "/world/shadow_navigation_goal",
                        rr.Points3D(
                            [[float(goal[0]), float(goal[1]), 0.10]],
                            colors=[176, 95, 235],
                            radii=0.17,
                            labels=["SHADOW ONLY / NOT DISPATCHED"],
                        ),
                    )
                    rr.log(
                        "/world/shadow_navigation_line",
                        rr.LineStrips3D(
                            [
                                [
                                    map_from_base[:3, 3].astype(float).tolist(),
                                    [float(goal[0]), float(goal[1]), 0.10],
                                ]
                            ],
                            colors=[176, 95, 235],
                            radii=0.022,
                        ),
                    )
                else:
                    rr.log(
                        "/world/shadow_navigation_goal",
                        rr.Clear(recursive=True),
                    )
                    rr.log(
                        "/world/shadow_navigation_line",
                        rr.Clear(recursive=True),
                    )
                session = self.session_state
                rr.log(
                    "/status",
                    rr.TextDocument(
                        "# DREAM S2 shadow live pipeline\n"
                        f"- synchronized frame: {frame_index}\n"
                        f"- relay session: `{session['session_id']}`\n"
                        f"- map revision: {session['map_revision']}\n"
                        f"- sparse depth: {projection['valid_pixels']} pixels "
                        f"({100.0 * projection['coverage']:.3f}%)\n"
                        f"- accumulated display points: {len(self.accumulator)}\n"
                        f"- semantic graph: **{semantic['status']}** "
                        f"({semantic['reason']})\n"
                        f"- shadow nav: "
                        f"{'available, NOT DISPATCHED' if navigation.get('available') else 'waiting'}\n"
                        f"- camera alignment: **{extrinsic.warning}**\n"
                        "- camera mount: fixed and low; no virtual pan/tilt is assumed\n"
                        "- safety: **no ROS publishers, no action/service clients, "
                        "no TF broadcaster, no chassis command**\n",
                        media_type=rr.MediaType.MARKDOWN,
                    ),
                )
                audit = {
                    "schema_version": "dream/s2-shadow-rerun-frame/v1",
                    "frame": frame_index,
                    "synchronized_frames": self.frames,
                    "capture_stamp_ns": int(capture_key),
                    "map_session_id": str(session["session_id"]),
                    "map_revision": int(session["map_revision"]),
                    "valid_sparse_depth_pixels": int(
                        projection["valid_pixels"]
                    ),
                    "depth_coverage": float(projection["coverage"]),
                    "accumulated_display_points": len(self.accumulator),
                    "join_dropped_total": int(self.assembler.dropped),
                    "rejected_capture_total": int(self.rejected),
                    "semantic_status": str(semantic["status"]),
                    "shadow_navigation_available": bool(
                        navigation.get("available")
                    ),
                    "motion_authorized": False,
                    "dispatch_enabled": False,
                    "published_ros_topics": [],
                    "ground_truth_used": False,
                }
                self.append_audit(audit)
                self.last_error = ""
                now = time.monotonic()
                if now - self.last_status_wall >= float(args.status_every_sec):
                    self.last_status_wall = now
                    self.get_logger().info(
                        "frames=%d depth=%d(%.3f%%) display_points=%d "
                        "semantic=%s shadow_nav=%s dropped_join=%d rejected=%d"
                        % (
                            self.frames,
                            projection["valid_pixels"],
                            100.0 * projection["coverage"],
                            len(self.accumulator),
                            semantic["status"],
                            bool(navigation.get("available")),
                            self.assembler.dropped,
                            self.rejected,
                        )
                    )
                if int(args.max_frames) > 0 and self.frames >= int(
                    args.max_frames
                ):
                    self.stop_requested = True
            except Exception as error:
                self.rejected += 1
                self.last_error = (
                    f"capture rejected: {type(error).__name__}: {error}"
                )
                self.get_logger().error(self.last_error)

    rclpy.init()
    node = S2ShadowRerunNode()

    def request_stop(_signum: int, _frame: Any) -> None:
        node.stop_requested = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown(timeout_sec=2.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    print(
        json.dumps(
            {
                "frames": node.frames,
                "rejected": node.rejected,
                "join_dropped": node.assembler.dropped,
                "accumulated_display_points": len(node.accumulator),
                "last_error": node.last_error,
                "read_only": True,
                "motion_authorized": False,
                "dispatch_enabled": False,
                "published_ros_topics": [],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
