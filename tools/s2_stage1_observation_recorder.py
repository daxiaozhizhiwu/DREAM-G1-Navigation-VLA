#!/usr/bin/env python3
"""Record strictly synchronized S2 Stage-1 observations for offline replay.

This GPU-side ROS 2 node is read-only.  It subscribes to the standardized
camera relay, capture-time odometry, nav session state, and materialized map,
then writes a replay-compatible JSONL manifest and immutable assets.  It has no
publisher, action/service client, TF interface, navigation request, or chassis
command surface.  Semantic detection is intentionally outside this recorder;
every emitted record explicitly marks the semantic adapter as ``not_run``.
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.s2_camera_tcp_config import load_s2_camera_tcp_config  # noqa: E402
from dream.s2_relay_protocol import decode_session_state  # noqa: E402
from dream.s2_stage1_observation_recording import (  # noqa: E402
    ObservationManifestWriter,
    OccupancyGridSnapshot,
    SynchronizedS2Capture,
    load_validated_base_camera_extrinsic,
    normalize_audit_capture_stamp,
    normalize_stamp,
    stamp_ns,
)


DEFAULT_CONFIG = ROOT / "configs" / "robots" / "s2_real_stage1.yaml"
DEFAULT_EXTRINSIC = (
    ROOT / "configs" / "robots" / "s2_base_camera_extrinsic.yaml"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--extrinsic", default=str(DEFAULT_EXTRINSIC))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-pending", type=int, default=32)
    parser.add_argument("--status-every-sec", type=float, default=5.0)
    return parser.parse_args()


def ros_stamp_dict(stamp: Any) -> dict[str, int]:
    return normalize_stamp(
        {
            "sec": int(stamp.sec),
            "nanosec": int(stamp.nanosec),
        }
    )


def _header_stamp_and_frame(message: Any) -> tuple[dict[str, int], str]:
    return ros_stamp_dict(message.header.stamp), str(message.header.frame_id)


def rgb_image_array(message: Any, *, width: int, height: int, frame_id: str) -> np.ndarray:
    stamp, observed_frame = _header_stamp_and_frame(message)
    del stamp
    if observed_frame != frame_id:
        raise ValueError(f"RGB frame_id differs: {observed_frame!r}")
    if (
        int(message.width) != int(width)
        or int(message.height) != int(height)
        or str(message.encoding).lower() != "rgb8"
        or bool(message.is_bigendian)
        or int(message.step) != int(width) * 3
    ):
        raise ValueError("RGB Image fields differ from the frozen rgb8 contract")
    raw = bytes(message.data)
    expected = int(width) * int(height) * 3
    if len(raw) != expected:
        raise ValueError("RGB Image byte count differs from width*height*3")
    return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).copy()


def depth_image_array(
    message: Any,
    *,
    width: int,
    height: int,
    frame_id: str,
) -> np.ndarray:
    stamp, observed_frame = _header_stamp_and_frame(message)
    del stamp
    if observed_frame != frame_id:
        raise ValueError(f"depth frame_id differs: {observed_frame!r}")
    if (
        int(message.width) != int(width)
        or int(message.height) != int(height)
        or str(message.encoding).lower() != "32fc1"
        or bool(message.is_bigendian)
        or int(message.step) != int(width) * 4
    ):
        raise ValueError("depth Image fields differ from the frozen 32FC1 contract")
    raw = bytes(message.data)
    expected = int(width) * int(height) * 4
    if len(raw) != expected:
        raise ValueError("depth Image byte count differs from width*height*4")
    return (
        np.frombuffer(raw, dtype="<f4")
        .reshape(height, width)
        .astype(np.float32, copy=True)
    )


def camera_info_dict(message: Any, *, frame_id: str) -> dict[str, Any]:
    _stamp, observed_frame = _header_stamp_and_frame(message)
    if observed_frame != frame_id:
        raise ValueError(f"CameraInfo frame_id differs: {observed_frame!r}")
    return {
        "width": int(message.width),
        "height": int(message.height),
        "distortion_model": str(message.distortion_model),
        "d": [float(value) for value in message.d],
        "k": [float(value) for value in message.k],
        "r": [float(value) for value in message.r],
        "p": [float(value) for value in message.p],
    }


def capture_odom_dict(message: Any) -> dict[str, Any]:
    stamp, frame = _header_stamp_and_frame(message)
    pose = message.pose.pose
    return {
        "stamp": stamp,
        "frame_id": frame,
        "child_frame_id": str(message.child_frame_id),
        "pose": {
            "position": {
                "x": float(pose.position.x),
                "y": float(pose.position.y),
                "z": float(pose.position.z),
            },
            "orientation": {
                "x": float(pose.orientation.x),
                "y": float(pose.orientation.y),
                "z": float(pose.orientation.z),
                "w": float(pose.orientation.w),
            },
        },
        # Unknown covariance (-1 in element zero) is preserved.  It is never
        # interpreted as motion or as a zero-noise estimate.
        "pose_covariance": [float(value) for value in message.pose.covariance],
    }


def occupancy_grid_snapshot(message: Any) -> OccupancyGridSnapshot:
    stamp, frame = _header_stamp_and_frame(message)
    origin = message.info.origin
    return OccupancyGridSnapshot(
        frame_id=frame,
        source_stamp=stamp,
        map_load_time=ros_stamp_dict(message.info.map_load_time),
        width=int(message.info.width),
        height=int(message.info.height),
        resolution=float(message.info.resolution),
        origin={
            "position": {
                "x": float(origin.position.x),
                "y": float(origin.position.y),
                "z": float(origin.position.z),
            },
            "orientation": {
                "x": float(origin.orientation.x),
                "y": float(origin.orientation.y),
                "z": float(origin.orientation.z),
                "w": float(origin.orientation.w),
            },
        },
        occupancy=np.asarray(message.data, dtype=np.int16),
    )


class ExactStampAssembler:
    """Bounded exact-stamp join for the five volatile capture topics."""

    KINDS = ("rgb", "depth", "camera_info", "camera_audit", "capture_odom")

    def __init__(self, max_pending: int) -> None:
        if int(max_pending) < 2:
            raise ValueError("max_pending must be at least 2")
        self.max_pending = int(max_pending)
        self.queues: dict[str, collections.OrderedDict[int, Any]] = {
            name: collections.OrderedDict() for name in self.KINDS
        }
        self.dropped_stale = 0

    def add(self, kind: str, key: int, value: Any) -> None:
        if kind not in self.queues:
            raise ValueError(f"unknown capture component: {kind}")
        queue = self.queues[kind]
        if int(key) in queue:
            raise ValueError(f"duplicate {kind} at capture stamp {key}")
        queue[int(key)] = value
        while len(queue) > self.max_pending:
            queue.popitem(last=False)
            self.dropped_stale += 1

    def ready(self, key: int) -> bool:
        return all(int(key) in queue for queue in self.queues.values())

    def pop(self, key: int) -> dict[str, Any]:
        if not self.ready(key):
            raise KeyError(key)
        return {
            name: queue.pop(int(key))
            for name, queue in self.queues.items()
        }

    def discard(self, key: int) -> None:
        for queue in self.queues.values():
            queue.pop(int(key), None)

    def pending_keys(self) -> tuple[int, ...]:
        keys: set[int] = set()
        for queue in self.queues.values():
            keys.update(queue)
        return tuple(sorted(keys))


def _audit_capture_key(text: str) -> int:
    try:
        audit = json.loads(
            str(text),
            parse_constant=lambda token: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON constant {token}")
            ),
        )
    except (json.JSONDecodeError, TypeError, ValueError, RecursionError) as error:
        raise ValueError("camera audit is not strict JSON") from error
    if not isinstance(audit, dict):
        raise ValueError("camera audit must be a JSON object")
    return stamp_ns(
        normalize_audit_capture_stamp(audit.get("capture_stamp")),
        "camera_audit.capture_stamp",
    )


def main() -> None:
    args = parse_args()
    if int(args.max_pending) < 2:
        raise SystemExit("--max-pending must be at least 2")
    if float(args.status_every_sec) <= 0.0:
        raise SystemExit("--status-every-sec must be positive")
    camera_config = load_s2_camera_tcp_config(Path(args.config))
    extrinsic = load_validated_base_camera_extrinsic(Path(args.extrinsic))
    writer = ObservationManifestWriter(
        Path(args.output_dir),
        camera_config=camera_config,
        extrinsic=extrinsic,
    )

    import rclpy
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy._rclpy_pybind11 import RCLError
    from rclpy.executors import ExternalShutdownException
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
        depth=min(64, max(10, int(args.max_pending))),
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
    )
    latched_qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )

    class S2Stage1ObservationRecorderNode(Node):
        def __init__(self) -> None:
            super().__init__("s2_stage1_observation_recorder")
            self.assembler = ExactStampAssembler(int(args.max_pending))
            self.relay_session_state_text: str | None = None
            self.map_snapshot: OccupancyGridSnapshot | None = None
            self.received = collections.Counter()
            self.rejected = collections.Counter()
            self.recorded = 0
            topics = camera_config.output_topics
            self.create_subscription(
                Image,
                topics["rgb"],
                self.on_rgb,
                sensor_qos,
            )
            self.create_subscription(
                Image,
                topics["depth"],
                self.on_depth,
                sensor_qos,
            )
            self.create_subscription(
                CameraInfo,
                topics["camera_info"],
                self.on_camera_info,
                sensor_qos,
            )
            self.create_subscription(
                String,
                topics["pair_audit"],
                self.on_camera_audit,
                sensor_qos,
            )
            self.create_subscription(
                Odometry,
                topics["capture_odom"],
                self.on_capture_odom,
                sensor_qos,
            )
            self.create_subscription(
                String,
                camera_config.nav_receiver_session_state_topic,
                self.on_session_state,
                latched_qos,
            )
            self.create_subscription(
                OccupancyGrid,
                "/s2_relay/map",
                self.on_map,
                latched_qos,
            )
            self.create_timer(float(args.status_every_sec), self.log_status)
            self.get_logger().info(
                "S2 Stage-1 read-only recorder active; exact-stamp camera/pose "
                f"join -> {writer.manifest_path}; no semantic detector, ROS "
                "publisher, TF, navigation, service, action, or command surface"
            )

        def _accept_component(self, kind: str, key: int, value: Any) -> None:
            self.received[kind] += 1
            try:
                self.assembler.add(kind, key, value)
            except ValueError as error:
                self.rejected[kind] += 1
                self.get_logger().warning(f"rejected {kind}: {error}")
                return
            self._try_record(key)

        def on_rgb(self, message: Image) -> None:
            try:
                stamp, _frame = _header_stamp_and_frame(message)
                array = rgb_image_array(
                    message,
                    width=camera_config.width,
                    height=camera_config.height,
                    frame_id=camera_config.frame_id,
                )
                self._accept_component("rgb", stamp_ns(stamp), array)
            except Exception as error:
                self.rejected["rgb"] += 1
                self.get_logger().warning(f"rejected RGB: {error}")

        def on_depth(self, message: Image) -> None:
            try:
                stamp, _frame = _header_stamp_and_frame(message)
                array = depth_image_array(
                    message,
                    width=camera_config.width,
                    height=camera_config.height,
                    frame_id=camera_config.frame_id,
                )
                self._accept_component("depth", stamp_ns(stamp), array)
            except Exception as error:
                self.rejected["depth"] += 1
                self.get_logger().warning(f"rejected depth: {error}")

        def on_camera_info(self, message: CameraInfo) -> None:
            try:
                stamp, _frame = _header_stamp_and_frame(message)
                value = camera_info_dict(
                    message,
                    frame_id=camera_config.frame_id,
                )
                self._accept_component("camera_info", stamp_ns(stamp), value)
            except Exception as error:
                self.rejected["camera_info"] += 1
                self.get_logger().warning(f"rejected CameraInfo: {error}")

        def on_camera_audit(self, message: String) -> None:
            try:
                key = _audit_capture_key(message.data)
                self._accept_component("camera_audit", key, str(message.data))
            except Exception as error:
                self.rejected["camera_audit"] += 1
                self.get_logger().warning(f"rejected camera audit: {error}")

        def on_capture_odom(self, message: Odometry) -> None:
            try:
                value = capture_odom_dict(message)
                self._accept_component(
                    "capture_odom",
                    stamp_ns(value["stamp"]),
                    value,
                )
            except Exception as error:
                self.rejected["capture_odom"] += 1
                self.get_logger().warning(f"rejected capture odom: {error}")

        def on_session_state(self, message: String) -> None:
            try:
                state = decode_session_state(message.data)
                if int(state["map_revision"]) < 1:
                    raise ValueError("nav session has no materialized map")
                self.relay_session_state_text = str(message.data)
                self.received["session_state"] += 1
                self._try_all_ready()
            except Exception as error:
                self.relay_session_state_text = None
                self.rejected["session_state"] += 1
                self.get_logger().warning(f"rejected nav session state: {error}")

        def on_map(self, message: OccupancyGrid) -> None:
            try:
                self.map_snapshot = occupancy_grid_snapshot(message)
                self.received["map"] += 1
                self._try_all_ready()
            except Exception as error:
                self.map_snapshot = None
                self.rejected["map"] += 1
                self.get_logger().warning(f"rejected OccupancyGrid: {error}")

        def _try_all_ready(self) -> None:
            for key in self.assembler.pending_keys():
                if self.assembler.ready(key):
                    self._try_record(key)

        def _try_record(self, key: int) -> None:
            if (
                not self.assembler.ready(key)
                or self.relay_session_state_text is None
                or self.map_snapshot is None
            ):
                return
            components = self.assembler.pop(key)
            try:
                record = writer.record(
                    SynchronizedS2Capture(
                        capture_stamp={
                            "sec": key // 1_000_000_000,
                            "nanosec": key % 1_000_000_000,
                        },
                        rgb=components["rgb"],
                        rgb_encoding="rgb8",
                        depth_m=components["depth"],
                        depth_encoding="32FC1",
                        camera_info=components["camera_info"],
                        camera_audit=components["camera_audit"],
                        capture_odom=components["capture_odom"],
                        relay_session_state=self.relay_session_state_text,
                        map_snapshot=self.map_snapshot,
                    )
                )
                self.recorded += 1
                self.get_logger().info(
                    "committed Stage-1 observation "
                    f"frame={record['frame']} stamp={key} "
                    f"map={record['map_session_id']}:r{record['map_revision']}"
                )
            except Exception as error:
                self.rejected["bundle"] += 1
                self.get_logger().error(
                    f"rejected synchronized capture stamp={key}: {error}"
                )

        def log_status(self) -> None:
            self.get_logger().info(
                "Stage-1 recorder status "
                f"recorded={self.recorded} "
                f"pending={len(self.assembler.pending_keys())} "
                f"stale_dropped={self.assembler.dropped_stale} "
                f"received={dict(self.received)} "
                f"rejected={dict(self.rejected)}"
            )

    rclpy.init()
    node = S2Stage1ObservationRecorderNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RCLError:
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
