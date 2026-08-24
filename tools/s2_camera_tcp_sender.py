#!/usr/bin/env python3
"""Read-only S2 raw-camera subscriber and bounded TCP sender.

Run on the bridge laptop in controller ROS domain 0.  The process subscribes
directly to raw RGB and sparse camera PointCloud2, pairs in controller time,
projects sparse depth, and sends at most the frozen 2 Hz camera budget to the
GPU.  It exposes no server, action, service, command publisher, or odometry
subscription.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import secrets
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.s2_camera_standardization import (  # noqa: E402
    SourceStampMatcher,
    TimedSample,
    build_pair_audit,
    project_sparse_depth,
    split_nanoseconds,
)
from dream.s2_camera_tcp_config import (  # noqa: E402
    S2CameraTcpConfig,
    frozen_camera_info,
    load_s2_camera_tcp_config,
)
from dream.s2_camera_tcp_protocol import (  # noqa: E402
    EncodedCameraPacket,
    configure_tcp_keepalive,
    encode_bgr_jpeg,
    encode_camera_packet,
    encode_depth_png,
    validate_session_id,
)
from dream.s2_relay_protocol import (  # noqa: E402
    RelayProtocolError,
    decode_session_state,
)


DEFAULT_CONFIG = ROOT / "configs" / "robots" / "s2_real_stage1.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--session-id",
        default="",
        help="Optional fixed camera transport session; otherwise a unique boot session is used.",
    )
    parser.add_argument(
        "--audit-jsonl",
        default="",
        help="Optional sender-side append-only capture audit.",
    )
    parser.add_argument(
        "--subscription-mode",
        choices=["on_demand", "continuous"],
        default="",
        help=(
            "Override the frozen on-demand mode. Continuous subscription is "
            "diagnostic only and saturates the measured 100-Mbit path."
        ),
    )
    return parser.parse_args()


def new_session_id() -> str:
    return (
        f"s2cam-{time.strftime('%Y%m%dT%H%M%S', time.localtime())}-"
        f"{secrets.token_hex(4)}"
    )


def ros_stamp_ns(message: Any) -> int:
    sec = int(message.header.stamp.sec)
    nanosec = int(message.header.stamp.nanosec)
    if sec < 0 or not 0 <= nanosec < 1_000_000_000:
        raise ValueError("invalid controller ROS timestamp")
    return sec * 1_000_000_000 + nanosec


def stamp_dict(timestamp_ns: int) -> dict[str, int]:
    sec, nanosec = split_nanoseconds(timestamp_ns)
    return {"sec": sec, "nanosec": nanosec}


def capture_reference_ns(pair: Any) -> int:
    """Select the host-clock RGB receipt time for TF lookup and publication."""

    reference = int(pair.image.received_host_ns)
    if reference < 0:
        raise ValueError("capture host reference must be non-negative")
    return reference


def load_acknowledged_nav_state(path: Path) -> dict[str, Any]:
    """Read the map manifest written only after the GPU has ACKed that map."""

    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as error:
        raise ValueError(f"acknowledged nav manifest unavailable: {error}") from error
    try:
        state = decode_session_state(text)
    except RelayProtocolError as error:
        raise ValueError(f"invalid acknowledged nav manifest: {error}") from error
    if int(state["map_revision"]) < 1 or not state["map_content_sha256"]:
        raise ValueError("acknowledged nav manifest has no materialized map")
    return state


def build_capture_nav_context(
    *,
    nav_state: dict[str, Any],
    capture_reference_stamp: dict[str, int],
    pose_source_stamp: dict[str, int],
    position: dict[str, float],
    orientation: dict[str, float],
) -> dict[str, Any]:
    capture_ns = (
        int(capture_reference_stamp["sec"]) * 1_000_000_000
        + int(capture_reference_stamp["nanosec"])
    )
    pose_ns = (
        int(pose_source_stamp["sec"]) * 1_000_000_000
        + int(pose_source_stamp["nanosec"])
    )
    return {
        "schema_version": "dream_s2_camera_nav_context/v1",
        "nav_session_id": str(nav_state["session_id"]),
        "map_revision": int(nav_state["map_revision"]),
        "map_content_sha256": str(nav_state["map_content_sha256"]),
        "global_frame": str(nav_state["global_frame"]),
        "base_frame": str(nav_state["base_frame"]),
        "pose_source": "tf_map_to_base_link",
        "capture_reference_stamp": dict(capture_reference_stamp),
        "pose_source_stamp": dict(pose_source_stamp),
        "pose_capture_delta_sec": abs(pose_ns - capture_ns) / 1_000_000_000.0,
        "pose": {
            "position": {
                axis: float(position[axis]) for axis in ("x", "y", "z")
            },
            "orientation": {
                axis: float(orientation[axis])
                for axis in ("x", "y", "z", "w")
            },
        },
    }


class CaptureWindowGate:
    """ROS-free scheduler for one bounded on-demand subscription window."""

    def __init__(self, *, period_sec: float, timeout_sec: float) -> None:
        self.period_ns = int(round(float(period_sec) * 1_000_000_000))
        self.timeout_ns = int(round(float(timeout_sec) * 1_000_000_000))
        if self.period_ns < 1 or not 0 < self.timeout_ns < self.period_ns:
            raise ValueError("capture window requires 0 < timeout < period")
        self.active = False
        self.next_start_ns = 0
        self.deadline_ns = 0

    def should_start(self, now_ns: int) -> bool:
        return not self.active and int(now_ns) >= self.next_start_ns

    def start(self, now_ns: int) -> None:
        if self.active:
            raise RuntimeError("capture window is already active")
        now = int(now_ns)
        self.active = True
        self.deadline_ns = now + self.timeout_ns
        self.next_start_ns = now + self.period_ns

    def timed_out(self, now_ns: int) -> bool:
        return self.active and int(now_ns) >= self.deadline_ns

    def finish(self) -> None:
        self.active = False
        self.deadline_ns = 0

    def defer(self, now_ns: int) -> None:
        """Schedule the next decision without opening a subscription window."""

        if self.active:
            raise RuntimeError("cannot defer an active capture window")
        self.next_start_ns = int(now_ns) + self.period_ns
        self.deadline_ns = 0


def quaternion_yaw(
    x: float,
    y: float,
    z: float,
    w: float,
) -> float:
    """Return normalized mobile-base yaw from a finite quaternion."""

    quaternion = np.asarray([x, y, z, w], dtype=np.float64)
    if not np.isfinite(quaternion).all():
        raise ValueError("keyframe pose quaternion must be finite")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1.0e-12:
        raise ValueError("keyframe pose quaternion must be non-zero")
    x_n, y_n, z_n, w_n = (quaternion / norm).tolist()
    sin_yaw = 2.0 * (w_n * z_n + x_n * y_n)
    cos_yaw = 1.0 - 2.0 * (y_n * y_n + z_n * z_n)
    return float(math.atan2(sin_yaw, cos_yaw))


def planar_keyframe_pose(
    *,
    position: dict[str, float],
    orientation: dict[str, float],
) -> tuple[float, float, float]:
    """Return ``(map_x, map_y, yaw)`` for source-side keyframe gating."""

    x = float(position["x"])
    y = float(position["y"])
    if not np.isfinite([x, y]).all():
        raise ValueError("keyframe pose position must be finite")
    yaw = quaternion_yaw(
        float(orientation["x"]),
        float(orientation["y"]),
        float(orientation["z"]),
        float(orientation["w"]),
    )
    return x, y, yaw


class SourceKeyframeGate:
    """ROS-free motion/refresh gate for on-demand camera source windows.

    A decision does not mutate the accepted-keyframe reference.  ``commit``
    must be called only after a source RGB/cloud pair has passed pose and
    projection validation.  This prevents a timed-out or invalid window from
    suppressing its own retry.
    """

    def __init__(
        self,
        *,
        min_translation_m: float,
        min_yaw_deg: float,
        force_interval_sec: float,
    ) -> None:
        self.min_translation_m = float(min_translation_m)
        self.min_yaw_rad = math.radians(float(min_yaw_deg))
        self.force_interval_ns = int(
            round(float(force_interval_sec) * 1_000_000_000)
        )
        if (
            not np.isfinite(self.min_translation_m)
            or self.min_translation_m <= 0.0
            or not np.isfinite(self.min_yaw_rad)
            or not 0.0 < self.min_yaw_rad <= math.pi
            or self.force_interval_ns < 1
        ):
            raise ValueError("invalid source keyframe gate thresholds")
        self.last_pose: tuple[float, float, float] | None = None
        self.last_commit_ns: int | None = None

    @staticmethod
    def _yaw_delta(a: float, b: float) -> float:
        return abs(math.atan2(math.sin(a - b), math.cos(a - b)))

    def decide(
        self,
        *,
        now_ns: int,
        pose: tuple[float, float, float] | None,
    ) -> dict[str, Any]:
        now = int(now_ns)
        if self.last_commit_ns is None or self.last_pose is None:
            return {
                "open_window": True,
                "reason": "first",
                "elapsed_sec": None,
                "translation_m": None,
                "yaw_delta_deg": None,
            }
        elapsed_ns = max(0, now - self.last_commit_ns)
        if elapsed_ns >= self.force_interval_ns:
            return {
                "open_window": True,
                "reason": "forced_interval",
                "elapsed_sec": elapsed_ns / 1_000_000_000.0,
                "translation_m": None,
                "yaw_delta_deg": None,
            }
        if pose is None:
            return {
                "open_window": False,
                "reason": "latest_tf_unavailable",
                "elapsed_sec": elapsed_ns / 1_000_000_000.0,
                "translation_m": None,
                "yaw_delta_deg": None,
            }
        translation_m = float(
            math.hypot(
                float(pose[0]) - self.last_pose[0],
                float(pose[1]) - self.last_pose[1],
            )
        )
        yaw_delta_rad = self._yaw_delta(float(pose[2]), self.last_pose[2])
        open_window = (
            translation_m >= self.min_translation_m
            or yaw_delta_rad >= self.min_yaw_rad
        )
        return {
            "open_window": open_window,
            "reason": "motion" if open_window else "below_motion_threshold",
            "elapsed_sec": elapsed_ns / 1_000_000_000.0,
            "translation_m": translation_m,
            "yaw_delta_deg": math.degrees(yaw_delta_rad),
        }

    def commit(
        self,
        *,
        now_ns: int,
        pose: tuple[float, float, float],
    ) -> None:
        values = np.asarray(pose, dtype=np.float64)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise ValueError("committed keyframe pose must be finite x/y/yaw")
        self.last_pose = tuple(float(value) for value in values)
        self.last_commit_ns = int(now_ns)


def image_to_bgr(message: Any) -> np.ndarray:
    encoding = str(message.encoding).lower()
    channels = {"bgr8": 3, "rgb8": 3}.get(encoding)
    if channels is None:
        raise ValueError(f"unsupported RGB encoding: {message.encoding}")
    row = np.frombuffer(message.data, dtype=np.uint8).reshape(
        int(message.height),
        int(message.step),
    )
    pixels = row[:, : int(message.width) * channels].reshape(
        int(message.height),
        int(message.width),
        channels,
    )
    if encoding == "rgb8":
        pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
    return np.ascontiguousarray(pixels)


def pointcloud_xyz(message: Any) -> np.ndarray:
    from sensor_msgs_py import point_cloud2

    rows = point_cloud2.read_points(
        message,
        field_names=("x", "y", "z"),
        skip_nans=False,
    )
    if isinstance(rows, np.ndarray):
        if rows.dtype.names:
            xyz = np.column_stack([rows[name] for name in ("x", "y", "z")])
        else:
            xyz = np.asarray(rows)[..., :3]
    else:
        xyz = np.asarray(list(rows), dtype=np.float32)
    return np.ascontiguousarray(xyz, dtype=np.float32).reshape(-1, 3)


class LatestPacketTcpSender:
    """Background client with a size-one queue and fail-closed reconnects."""

    def __init__(self, config: S2CameraTcpConfig, log: Any) -> None:
        self.config = config
        self.log = log
        self.pending: queue.Queue[EncodedCameraPacket] = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.socket: socket.socket | None = None
        self.thread = threading.Thread(
            target=self._run,
            name="s2_camera_tcp_sender",
            daemon=True,
        )
        self.submitted = 0
        self.sent = 0
        self.replaced = 0
        self.failed = 0
        self.bytes_sent = 0

    def start(self) -> None:
        self.thread.start()

    def submit(self, packet: EncodedCameraPacket) -> None:
        self.submitted += 1
        while True:
            try:
                self.pending.put_nowait(packet)
                return
            except queue.Full:
                try:
                    self.pending.get_nowait()
                    self.replaced += 1
                except queue.Empty:
                    pass

    def close_socket(self) -> None:
        sock, self.socket = self.socket, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def stop(self) -> None:
        self.stop_event.set()
        self.close_socket()
        self.thread.join(timeout=2.0)

    def _connect(self) -> socket.socket:
        sock = socket.create_connection(
            (self.config.target_host, self.config.port),
            timeout=self.config.connect_timeout_sec,
        )
        sock.settimeout(self.config.send_timeout_sec)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        configure_tcp_keepalive(
            sock,
            idle_sec=self.config.keepalive_idle_sec,
            interval_sec=self.config.keepalive_interval_sec,
            count=self.config.keepalive_count,
        )
        self.socket = sock
        self.log.info(
            f"camera TCP connected to {self.config.target_host}:{self.config.port}"
        )
        return sock

    def _run(self) -> None:
        while not self.stop_event.is_set():
            try:
                packet = self.pending.get(timeout=0.2)
            except queue.Empty:
                continue
            if self.stop_event.is_set():
                return
            try:
                sock = self.socket if self.socket is not None else self._connect()
                sock.sendall(packet.frame)
                self.sent += 1
                self.bytes_sent += len(packet.frame)
            except OSError as error:
                self.failed += 1
                self.log.warning(
                    f"camera TCP send failed; connection discarded: {error}"
                )
                self.close_socket()
                self.stop_event.wait(self.config.reconnect_delay_sec)


def main() -> None:
    args = parse_args()
    config = load_s2_camera_tcp_config(Path(args.config))
    session_id = validate_session_id(str(args.session_id).strip() or new_session_id())
    audit_jsonl = (
        Path(args.audit_jsonl).expanduser().resolve()
        if args.audit_jsonl
        else None
    )
    if audit_jsonl is not None:
        audit_jsonl.parent.mkdir(parents=True, exist_ok=True)

    import rclpy
    from rclpy.duration import Duration
    from rclpy._rclpy_pybind11 import RCLError
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
    )
    from sensor_msgs.msg import Image, PointCloud2
    from tf2_ros import Buffer, TransformException, TransformListener

    input_qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=10,
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
    )

    class S2CameraTcpSenderNode(Node):
        def __init__(self) -> None:
            super().__init__("s2_camera_tcp_sender")
            self.subscription_mode = (
                str(args.subscription_mode).strip() or config.subscription_mode
            )
            self.matcher = self.new_matcher()
            self.transport = LatestPacketTcpSender(config, self.get_logger())
            self.transport.start()
            self.sequence = 0
            self.last_capture_monotonic_ns: int | None = None
            self.minimum_period_ns = int(round(1_000_000_000 / config.send_fps))
            self.dropped_invalid = 0
            self.dropped_budget = 0
            self.dropped_nav_binding = 0
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(
                self.tf_buffer,
                self,
                spin_thread=False,
            )
            self.rgb_subscription: Any | None = None
            self.cloud_subscription: Any | None = None
            self.capture_windows_started = 0
            self.capture_window_timeouts = 0
            self.capture_window_pairs = 0
            self.window_skipped_no_keyframe = 0
            self.window_skipped_no_tf = 0
            self.keyframe_windows_committed = 0
            self.window_trigger_counts = {
                "first": 0,
                "motion": 0,
                "forced_interval": 0,
            }
            self.current_window_decision: dict[str, Any] = {
                "open_window": True,
                "reason": "continuous",
                "elapsed_sec": None,
                "translation_m": None,
                "yaw_delta_deg": None,
            }
            self.source_keyframe_gate = SourceKeyframeGate(
                min_translation_m=config.keyframe_min_translation_m,
                min_yaw_deg=config.keyframe_min_yaw_deg,
                force_interval_sec=config.keyframe_force_interval_sec,
            )
            self.last_pair_matcher_drops = {"rgb": 0, "points": 0}
            self.window_gate = CaptureWindowGate(
                period_sec=config.subscription_period_sec,
                timeout_sec=config.subscription_timeout_sec,
            )
            if self.subscription_mode == "continuous":
                self.create_camera_subscriptions()
            else:
                self.consider_capture_window(time.monotonic_ns())
                self.create_timer(0.01, self.manage_capture_window)
            self.create_timer(5.0, self.log_status)
            self.get_logger().info(
                f"read-only camera sender session={session_id}; "
                f"{config.send_fps:g}Hz -> {config.target_host}:{config.port}; "
                f"subscription_mode={self.subscription_mode}; "
                "no control server, odometry, service, action, or command interface"
            )

        @staticmethod
        def new_matcher() -> SourceStampMatcher:
            return SourceStampMatcher(
                max_delta_ns=config.max_pair_delta_ns,
                queue_size=config.queue_size,
            )

        def create_camera_subscriptions(self) -> None:
            if (
                self.rgb_subscription is not None
                or self.cloud_subscription is not None
            ):
                raise RuntimeError("camera subscriptions already exist")
            self.matcher = self.new_matcher()
            self.rgb_subscription = self.create_subscription(
                Image,
                config.raw_rgb_topic,
                self.on_rgb,
                input_qos,
            )
            self.cloud_subscription = self.create_subscription(
                PointCloud2,
                config.raw_cloud_topic,
                self.on_cloud,
                input_qos,
            )

        def destroy_camera_subscriptions(self) -> None:
            rgb, self.rgb_subscription = self.rgb_subscription, None
            cloud, self.cloud_subscription = self.cloud_subscription, None
            for subscription in (rgb, cloud):
                if subscription is not None:
                    try:
                        self.destroy_subscription(subscription)
                    except (ExternalShutdownException, RCLError):
                        pass
            # Never allow a message from an expired capture window to pair with
            # a message from the next window.
            self.matcher = self.new_matcher()

        def latest_keyframe_pose(
            self,
        ) -> tuple[float, float, float] | None:
            """Read the latest TF already present without waiting in a timer."""

            try:
                transform = self.tf_buffer.lookup_transform(
                    config.nav_global_frame,
                    config.nav_base_frame,
                    rclpy.time.Time(),
                )
                return planar_keyframe_pose(
                    position={
                        "x": float(transform.transform.translation.x),
                        "y": float(transform.transform.translation.y),
                    },
                    orientation={
                        "x": float(transform.transform.rotation.x),
                        "y": float(transform.transform.rotation.y),
                        "z": float(transform.transform.rotation.z),
                        "w": float(transform.transform.rotation.w),
                    },
                )
            except (TransformException, ValueError):
                return None

        def subscription_counters(self) -> dict[str, Any]:
            return {
                "windows_started": int(self.capture_windows_started),
                "window_pairs": int(self.capture_window_pairs),
                "window_timeouts": int(self.capture_window_timeouts),
                "window_skipped_no_keyframe": int(
                    self.window_skipped_no_keyframe
                ),
                "window_skipped_no_tf": int(self.window_skipped_no_tf),
                "keyframe_windows_committed": int(
                    self.keyframe_windows_committed
                ),
                "window_triggers": {
                    key: int(value)
                    for key, value in self.window_trigger_counts.items()
                },
            }

        def consider_capture_window(self, now_ns: int) -> None:
            pose = None
            if self.source_keyframe_gate.last_commit_ns is not None:
                pose = self.latest_keyframe_pose()
            decision = self.source_keyframe_gate.decide(
                now_ns=now_ns,
                pose=pose,
            )
            if not bool(decision["open_window"]):
                self.window_skipped_no_keyframe += 1
                if decision["reason"] == "latest_tf_unavailable":
                    self.window_skipped_no_tf += 1
                self.window_gate.defer(now_ns)
                return
            self.start_capture_window(now_ns=now_ns, decision=decision)

        def start_capture_window(
            self,
            *,
            now_ns: int,
            decision: dict[str, Any],
        ) -> None:
            self.window_gate.start(now_ns)
            try:
                self.create_camera_subscriptions()
            except Exception:
                self.window_gate.finish()
                self.destroy_camera_subscriptions()
                raise
            self.capture_windows_started += 1
            self.current_window_decision = dict(decision)
            reason = str(decision["reason"])
            if reason not in self.window_trigger_counts:
                raise RuntimeError(f"unsupported keyframe trigger: {reason}")
            self.window_trigger_counts[reason] += 1

        def manage_capture_window(self) -> None:
            if self.subscription_mode != "on_demand":
                return
            now_ns = time.monotonic_ns()
            if self.window_gate.timed_out(now_ns):
                self.capture_window_timeouts += 1
                self.destroy_camera_subscriptions()
                self.window_gate.finish()
            if self.window_gate.should_start(now_ns):
                self.consider_capture_window(now_ns)

        def finish_paired_capture_window(self) -> None:
            if self.subscription_mode != "on_demand":
                return
            # This runs before projection/JPEG/TCP work, so the controller DDS
            # writer stops the high-bandwidth stream immediately after pairing.
            self.capture_window_pairs += 1
            self.destroy_camera_subscriptions()
            self.window_gate.finish()

        def on_rgb(self, message: Image) -> None:
            if (
                self.subscription_mode == "on_demand"
                and not self.window_gate.active
            ):
                return
            try:
                pair = self.matcher.add_image(
                    TimedSample(
                        source_stamp_ns=ros_stamp_ns(message),
                        received_host_ns=time.time_ns(),
                        payload=message,
                    )
                )
                if pair is not None:
                    self.last_pair_matcher_drops = {
                        "rgb": int(self.matcher.dropped_images),
                        "points": int(self.matcher.dropped_clouds),
                    }
                    self.finish_paired_capture_window()
                    self.process_pair(pair)
            except Exception as error:
                self.dropped_invalid += 1
                self.get_logger().warning(f"camera RGB rejected: {error}")

        def on_cloud(self, message: PointCloud2) -> None:
            if (
                self.subscription_mode == "on_demand"
                and not self.window_gate.active
            ):
                return
            try:
                pair = self.matcher.add_cloud(
                    TimedSample(
                        source_stamp_ns=ros_stamp_ns(message),
                        received_host_ns=time.time_ns(),
                        payload=message,
                    )
                )
                if pair is not None:
                    self.last_pair_matcher_drops = {
                        "rgb": int(self.matcher.dropped_images),
                        "points": int(self.matcher.dropped_clouds),
                    }
                    self.finish_paired_capture_window()
                    self.process_pair(pair)
            except Exception as error:
                self.dropped_invalid += 1
                self.get_logger().warning(f"camera cloud rejected: {error}")

        def process_pair(self, pair: Any) -> None:
            now_monotonic_ns = time.monotonic_ns()
            if (
                self.last_capture_monotonic_ns is not None
                and now_monotonic_ns - self.last_capture_monotonic_ns
                < self.minimum_period_ns
            ):
                return
            image = pair.image.payload
            cloud = pair.cloud.payload
            if (
                int(image.width) != config.width
                or int(image.height) != config.height
                or str(image.encoding).lower() != config.rgb_encoding.lower()
            ):
                raise ValueError("raw RGB shape or encoding differs from frozen contract")
            if image.header.frame_id and image.header.frame_id != config.source_frame_id:
                raise ValueError(f"unexpected RGB frame: {image.header.frame_id}")
            if cloud.header.frame_id and cloud.header.frame_id != config.source_frame_id:
                raise ValueError(f"unexpected cloud frame: {cloud.header.frame_id}")

            nav_state = load_acknowledged_nav_state(
                config.nav_source_session_state_file
            )
            if (
                str(nav_state["global_frame"]) != config.nav_global_frame
                or str(nav_state["base_frame"]) != config.nav_base_frame
            ):
                raise ValueError("acknowledged nav manifest frame contract differs")
            reference_ns = capture_reference_ns(pair)
            capture_reference_stamp = stamp_dict(reference_ns)
            try:
                # Use the most recent transform already received by this
                # single-threaded node, then enforce the frozen temporal bound
                # below from its actual source stamp.  Waiting for a future TF
                # sample from inside this callback would deadlock the callback
                # executor; a multi-threaded executor is also unsafe here
                # because on-demand capture intentionally destroys its DDS
                # subscriptions after each pair.
                transform = self.tf_buffer.lookup_transform(
                    config.nav_global_frame,
                    config.nav_base_frame,
                    rclpy.time.Time(),
                    timeout=Duration(
                        seconds=min(config.max_pose_capture_delta_sec, 0.1)
                    ),
                )
            except TransformException as error:
                self.dropped_nav_binding += 1
                raise ValueError(
                    "capture-time map<-base_link TF unavailable"
                ) from error
            nav_context = build_capture_nav_context(
                nav_state=nav_state,
                capture_reference_stamp=capture_reference_stamp,
                pose_source_stamp={
                    "sec": int(transform.header.stamp.sec),
                    "nanosec": int(transform.header.stamp.nanosec),
                },
                position={
                    "x": float(transform.transform.translation.x),
                    "y": float(transform.transform.translation.y),
                    "z": float(transform.transform.translation.z),
                },
                orientation={
                    "x": float(transform.transform.rotation.x),
                    "y": float(transform.transform.rotation.y),
                    "z": float(transform.transform.rotation.z),
                    "w": float(transform.transform.rotation.w),
                },
            )
            if (
                float(nav_context["pose_capture_delta_sec"])
                > config.max_pose_capture_delta_sec
            ):
                self.dropped_nav_binding += 1
                raise ValueError("capture-time TF exceeds frozen time delta")

            bgr = image_to_bgr(image)
            xyz = pointcloud_xyz(cloud)
            projection = project_sparse_depth(
                xyz,
                width=config.width,
                height=config.height,
                K=config.K,
                point_axes=config.point_axes,
                min_depth_m=config.min_depth_m,
                max_depth_m=config.max_depth_m,
            )
            if projection.observed_pixels < 1:
                raise ValueError("sparse cloud produced no valid depth pixel")
            if self.subscription_mode == "on_demand":
                committed_pose = planar_keyframe_pose(
                    position={
                        "x": float(transform.transform.translation.x),
                        "y": float(transform.transform.translation.y),
                    },
                    orientation={
                        "x": float(transform.transform.rotation.x),
                        "y": float(transform.transform.rotation.y),
                        "z": float(transform.transform.rotation.z),
                        "w": float(transform.transform.rotation.w),
                    },
                )
                self.source_keyframe_gate.commit(
                    now_ns=now_monotonic_ns,
                    pose=committed_pose,
                )
                self.keyframe_windows_committed += 1

            # Publish and bind pose in the laptop host clock domain.  The
            # controller source clock is ~120.74 days behind and is used only
            # to pair RGB/cloud, never to query the host TF buffer.
            capture_host_ns = reference_ns
            audit = build_pair_audit(
                sequence=self.sequence,
                pair=pair,
                capture_host_ns=capture_host_ns,
                standardized_frame_id=config.frame_id,
                rgb_topic=config.raw_rgb_topic,
                cloud_topic=config.raw_cloud_topic,
                output_topics=config.output_topics,
                calibration_sha256=config.calibration_sha256,
                projection=projection,
            )
            audit["config_path"] = str(config.source_path)
            audit["source_frames"] = {
                "rgb": str(image.header.frame_id),
                "points": str(cloud.header.frame_id),
            }
            audit["matcher_drops"] = dict(self.last_pair_matcher_drops)
            audit["subscription"] = {
                "mode": self.subscription_mode,
                "period_sec": config.subscription_period_sec,
                "window_timeout_sec": config.subscription_timeout_sec,
                "keyframe_gate": {
                    "applied": self.subscription_mode == "on_demand",
                    "min_translation_m": config.keyframe_min_translation_m,
                    "min_yaw_deg": config.keyframe_min_yaw_deg,
                    "force_interval_sec": config.keyframe_force_interval_sec,
                    "trigger": dict(self.current_window_decision),
                },
                "counters": self.subscription_counters(),
            }
            depth_png = encode_depth_png(
                projection.depth_m,
                compression=config.depth_png_compression,
            )
            capture_stamp = stamp_dict(capture_host_ns)
            quality_candidates = []
            for quality in (
                config.jpeg_quality,
                config.jpeg_quality - 10,
                config.jpeg_quality - 20,
                config.jpeg_quality - 30,
                40,
            ):
                quality = min(100, max(40, int(quality)))
                if quality not in quality_candidates:
                    quality_candidates.append(quality)

            packet: EncodedCameraPacket | None = None
            used_quality = quality_candidates[-1]
            for quality in quality_candidates:
                rgb_jpeg = encode_bgr_jpeg(bgr, quality=quality)
                audit["transport"] = {
                    "rgb_encoding": "jpeg_srgb",
                    "depth_encoding": "png_16UC1_mm_zero_invalid",
                    "jpeg_quality": quality,
                    "depth_png_compression": config.depth_png_compression,
                    "max_packet_bytes": config.max_packet_bytes,
                }
                candidate = encode_camera_packet(
                    session_id=session_id,
                    sequence=self.sequence,
                    capture_stamp=capture_stamp,
                    rgb_source_stamp=stamp_dict(pair.image.source_stamp_ns),
                    cloud_source_stamp=stamp_dict(pair.cloud.source_stamp_ns),
                    frame_id=config.frame_id,
                    width=config.width,
                    height=config.height,
                    calibration_sha256=config.calibration_sha256,
                    camera_info=frozen_camera_info(config),
                    audit=audit,
                    rgb_jpeg=rgb_jpeg,
                    depth_png=depth_png,
                    sent_wall_time=time.time(),
                    jpeg_quality=quality,
                    nav_context=nav_context,
                    max_header_bytes=config.max_header_bytes,
                    max_payload_bytes=config.max_payload_bytes,
                )
                if len(candidate.frame) <= config.max_packet_bytes:
                    packet = candidate
                    used_quality = quality
                    break
            if packet is None:
                self.dropped_budget += 1
                self.get_logger().warning(
                    "camera capture exceeds frozen packet/bandwidth budget; dropped"
                )
                self.last_capture_monotonic_ns = now_monotonic_ns
                return

            self.transport.submit(packet)
            if audit_jsonl is not None:
                record = dict(audit)
                record["transport"]["wire_bytes"] = len(packet.frame)
                record["transport"]["jpeg_quality"] = used_quality
                with audit_jsonl.open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(
                            record,
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
            self.sequence += 1
            self.last_capture_monotonic_ns = now_monotonic_ns

        def log_status(self) -> None:
            self.get_logger().info(
                "camera sender "
                f"generated={self.sequence} submitted={self.transport.submitted} "
                f"sent={self.transport.sent} queue_replaced={self.transport.replaced} "
                f"send_failed={self.transport.failed} invalid={self.dropped_invalid} "
                f"nav_binding_failed={self.dropped_nav_binding} "
                f"over_budget={self.dropped_budget} bytes={self.transport.bytes_sent} "
                f"windows={self.capture_windows_started} "
                f"window_pairs={self.capture_window_pairs} "
                f"window_timeouts={self.capture_window_timeouts} "
                f"window_skipped_no_keyframe={self.window_skipped_no_keyframe} "
                f"window_skipped_no_tf={self.window_skipped_no_tf} "
                f"keyframes_committed={self.keyframe_windows_committed} "
                f"window_triggers={self.window_trigger_counts}"
            )

        def close(self) -> None:
            self.destroy_camera_subscriptions()
            self.transport.stop()

    rclpy.init()
    node = S2CameraTcpSenderNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RCLError:
        if rclpy.ok():
            raise
    finally:
        try:
            node.close()
        except (ExternalShutdownException, RCLError):
            pass
        try:
            node.destroy_node()
        except (ExternalShutdownException, RCLError):
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except (ExternalShutdownException, RCLError):
            pass


if __name__ == "__main__":
    main()
