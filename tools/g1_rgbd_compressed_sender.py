#!/usr/bin/env python3
"""Send locally subscribed G1 RGB-D frames to a host as compressed TCP packets.

This runs on the G1 side. It keeps ROS2 image traffic local to the robot,
compresses synchronized RGB-D snapshots, then forwards only the compressed
payload over WiFi.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import struct
import threading
import time
from collections import deque
from typing import Any

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image


def make_qos(reliability: str, depth: int) -> QoSProfile:
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=int(depth),
        reliability=ReliabilityPolicy.RELIABLE if reliability == "reliable" else ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
    )


def stamp_to_sec(stamp: Any) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def stamp_to_dict(stamp: Any) -> dict[str, int]:
    return {"sec": int(stamp.sec), "nanosec": int(stamp.nanosec)}


def image_msg_to_numpy(msg: Image, depth_unit: float) -> np.ndarray:
    enc = msg.encoding.lower()
    if enc in {"rgb8", "bgr8"}:
        channels, dtype = 3, np.uint8
    elif enc in {"rgba8", "bgra8"}:
        channels, dtype = 4, np.uint8
    elif enc in {"mono8", "8uc1"}:
        channels, dtype = 1, np.uint8
    elif enc in {"16uc1", "mono16", "z16"}:
        channels, dtype = 1, np.uint16
    elif enc == "32fc1":
        channels, dtype = 1, np.float32
    else:
        raise ValueError(f"unsupported image encoding: {msg.encoding}")

    itemsize = np.dtype(dtype).itemsize
    row_items = int(msg.step) // itemsize
    raw = np.frombuffer(msg.data, dtype=dtype).reshape(int(msg.height), row_items)
    valid_items = int(msg.width) * channels
    arr = raw[:, :valid_items]
    if channels > 1:
        arr = arr.reshape(int(msg.height), int(msg.width), channels)
    else:
        arr = arr.reshape(int(msg.height), int(msg.width))
    arr = arr.copy()

    if enc == "bgr8":
        return arr[:, :, ::-1]
    if enc == "bgra8":
        return arr[:, :, [2, 1, 0]]
    if enc == "rgba8":
        return arr[:, :, :3]
    if enc in {"mono8", "8uc1"}:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    if enc == "32fc1":
        depth_mm = arr.astype(np.float32) * 1000.0
        # Sparse metric depth legitimately uses NaN for unobserved pixels.
        # Preserve that distinction over the PNG transport as the conventional
        # uint16 value 0 without emitting invalid-cast warnings.
        depth_mm = np.nan_to_num(
            depth_mm,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        return np.clip(depth_mm, 0, 65535).astype(np.uint16)
    if enc in {"16uc1", "mono16", "z16"}:
        return np.clip(arr.astype(np.float32) * (1000.0 * float(depth_unit)), 0, 65535).astype(np.uint16)
    return arr


def find_nearest(queue: deque, stamp_sec: float, max_delta_sec: float) -> tuple[Any | None, float | None]:
    best = None
    best_delta = None
    for item in reversed(queue):
        delta = abs(float(item["stamp_sec"]) - float(stamp_sec))
        if best_delta is None or delta < best_delta:
            best = item
            best_delta = delta
        if item["stamp_sec"] < stamp_sec and best_delta is not None and delta > best_delta:
            break
    if best is None or best_delta is None or best_delta > float(max_delta_sec):
        return None, best_delta
    return best, best_delta


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def pose_matrix_from_translation_quaternion(
    tx: float,
    ty: float,
    tz: float,
    qx: float,
    qy: float,
    qz: float,
    qw: float,
) -> list[list[float]]:
    """Preserve the full odometry pose for metric RGB-D back-projection."""

    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm <= 1.0e-9:
        qx = qy = qz = 0.0
        qw = 1.0
    else:
        qx, qy, qz, qw = (
            qx / norm,
            qy / norm,
            qz / norm,
            qw / norm,
        )
    return [
        [
            1.0 - 2.0 * (qy * qy + qz * qz),
            2.0 * (qx * qy - qz * qw),
            2.0 * (qx * qz + qy * qw),
            tx,
        ],
        [
            2.0 * (qx * qy + qz * qw),
            1.0 - 2.0 * (qx * qx + qz * qz),
            2.0 * (qy * qz - qx * qw),
            ty,
        ],
        [
            2.0 * (qx * qz - qy * qw),
            2.0 * (qy * qz + qx * qw),
            1.0 - 2.0 * (qx * qx + qy * qy),
            tz,
        ],
        [0.0, 0.0, 0.0, 1.0],
    ]


def angle_delta(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def resized_camera_info(
    camera_info: dict[str, Any],
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
) -> dict[str, Any]:
    """Scale color intrinsics with an RGB resize while preserving calibration metadata."""
    result = dict(camera_info)
    source_width = max(1, int(source_width))
    source_height = max(1, int(source_height))
    sx = float(target_width) / float(source_width)
    sy = float(target_height) / float(source_height)
    k = np.asarray(result.get("k") or [0.0] * 9, dtype=np.float64).reshape((3, 3))
    p = np.asarray(result.get("p") or [0.0] * 12, dtype=np.float64).reshape((3, 4))
    k[0, :] *= sx
    k[1, :] *= sy
    p[0, :] *= sx
    p[1, :] *= sy
    result["width"] = int(target_width)
    result["height"] = int(target_height)
    result["k"] = k.reshape(-1).astype(float).tolist()
    result["p"] = p.reshape(-1).astype(float).tolist()
    return result


def resize_rgbd_for_transport(
    rgb: np.ndarray,
    depth_mm: np.ndarray,
    camera_info: dict[str, Any],
    target_width: int,
    target_height: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Resize synchronized aligned RGB-D and camera intrinsics without upsampling."""
    source_height, source_width = rgb.shape[:2]
    width = int(target_width) if int(target_width) > 0 else int(source_width)
    height = int(target_height) if int(target_height) > 0 else int(source_height)
    if width > source_width or height > source_height:
        width, height = int(source_width), int(source_height)
    if depth_mm.shape[:2] != (source_height, source_width):
        depth_mm = cv2.resize(depth_mm, (source_width, source_height), interpolation=cv2.INTER_NEAREST)
    if (width, height) == (source_width, source_height):
        return rgb, depth_mm, resized_camera_info(
            camera_info,
            source_width,
            source_height,
            source_width,
            source_height,
        )
    rgb_resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    depth_resized = cv2.resize(depth_mm, (width, height), interpolation=cv2.INTER_NEAREST)
    info_resized = resized_camera_info(
        camera_info,
        source_width,
        source_height,
        width,
        height,
    )
    return rgb_resized, depth_resized, info_resized


class RgbdCompressedSender(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("g1_rgbd_compressed_sender")
        self.args = args
        self._lock = threading.Lock()
        self._rgb_queue: deque[dict[str, Any]] = deque(maxlen=args.queue_size)
        self._depth_queue: deque[dict[str, Any]] = deque(maxlen=args.queue_size)
        self._camera_info_queue: deque[dict[str, Any]] = deque(maxlen=max(10, args.queue_size // 2))
        self._odom_queue: deque[dict[str, Any]] = deque(maxlen=max(10, args.odom_queue_size))
        self._counts = {"rgb": 0, "depth": 0, "camera_info": 0, "odom": 0, "sent": 0, "dropped": 0}
        self._seq = 0
        self._last_rgb_stamp_sent: float | None = None
        self._last_log = time.time()
        self._sent_since_log = 0
        self._bytes_since_log = 0
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._shutdown_requested = threading.Event()
        self._latest_odom_pose: tuple[float, float, float] | None = None
        self._last_regular_pose: tuple[float, float, float] | None = None
        self._last_regular_send_wall: float | None = None
        self._next_fixed_send_wall = time.time()
        self._burst: dict[str, Any] = {
            "remaining": 0,
            "next_send_wall": 0.0,
            "interval_sec": float(args.burst_interval_sec),
            "jpeg_quality": int(args.burst_jpeg_quality),
            "width": int(args.burst_width),
            "height": int(args.burst_height),
            "request_id": "",
        }
        self._operation: dict[str, Any] = {
            "active": False,
            "fps": float(args.operation_fps),
            "jpeg_quality": int(args.operation_jpeg_quality),
            "width": int(args.operation_width),
            "height": int(args.operation_height),
            "request_id": "",
            "expires_wall": 0.0,
            "next_send_wall": time.time(),
        }

        qos = make_qos(args.qos_reliability, args.qos_depth)
        self.create_subscription(Image, args.rgb_topic, self._on_rgb, qos)
        self.create_subscription(Image, args.depth_topic, self._on_depth, qos)
        self.create_subscription(CameraInfo, args.camera_info_topic, self._on_camera_info, qos)
        if args.keyframe_mode == "motion":
            self.create_subscription(Odometry, args.odom_topic, self._on_odom, make_qos(args.odom_qos_reliability, 20))
        self.create_timer(1.0 / max(float(args.poll_fps), 1.0), self._send_timer)
        self._control_thread = threading.Thread(target=self._control_server_loop, daemon=True)
        self._control_thread.start()
        self.get_logger().info(
            "compressing RGB-D from "
            f"rgb={args.rgb_topic} depth={args.depth_topic} camera_info={args.camera_info_topic}; "
            f"target=tcp://{args.host}:{args.port} mode={args.keyframe_mode} fps={args.send_fps}; "
            f"capture_control=tcp://{args.control_bind}:{args.control_port}"
        )

    def _on_rgb(self, msg: Image) -> None:
        try:
            image = image_msg_to_numpy(msg, self.args.depth_unit)
        except Exception as exc:
            self.get_logger().warning(f"failed to decode RGB: {exc!r}")
            return
        item = {
            "stamp_sec": stamp_to_sec(msg.header.stamp),
            "stamp": stamp_to_dict(msg.header.stamp),
            "frame_id": msg.header.frame_id,
            "image": image,
            "encoding": msg.encoding,
        }
        with self._lock:
            self._rgb_queue.append(item)
            self._counts["rgb"] += 1

    def _on_depth(self, msg: Image) -> None:
        try:
            depth_mm = image_msg_to_numpy(msg, self.args.depth_unit)
            if depth_mm.ndim != 2:
                raise ValueError(f"expected single-channel depth, got shape={depth_mm.shape}")
        except Exception as exc:
            self.get_logger().warning(f"failed to decode depth: {exc!r}")
            return
        max_mm = int(max(float(self.args.max_depth_m), 0.0) * 1000.0)
        if max_mm > 0:
            depth_mm = depth_mm.copy()
            depth_mm[depth_mm > max_mm] = 0
        item = {
            "stamp_sec": stamp_to_sec(msg.header.stamp),
            "stamp": stamp_to_dict(msg.header.stamp),
            "frame_id": msg.header.frame_id,
            "depth_mm": depth_mm,
            "encoding": msg.encoding,
        }
        with self._lock:
            self._depth_queue.append(item)
            self._counts["depth"] += 1

    def _on_camera_info(self, msg: CameraInfo) -> None:
        item = {
            "stamp_sec": stamp_to_sec(msg.header.stamp),
            "stamp": stamp_to_dict(msg.header.stamp),
            "frame_id": msg.header.frame_id,
            "height": int(msg.height),
            "width": int(msg.width),
            "k": [float(v) for v in msg.k],
            "d": [float(v) for v in msg.d],
            "distortion_model": msg.distortion_model,
            "r": [float(v) for v in msg.r],
            "p": [float(v) for v in msg.p],
        }
        with self._lock:
            self._camera_info_queue.append(item)
            self._counts["camera_info"] += 1

    def _on_odom(self, msg: Odometry) -> None:
        position = msg.pose.pose.position
        orientation = msg.pose.pose.orientation
        qx = float(orientation.x)
        qy = float(orientation.y)
        qz = float(orientation.z)
        qw = float(orientation.w)
        pose = (
            float(position.x),
            float(position.y),
            yaw_from_quaternion(
                qx,
                qy,
                qz,
                qw,
            ),
        )
        pose_matrix = pose_matrix_from_translation_quaternion(
            float(position.x),
            float(position.y),
            float(position.z),
            qx,
            qy,
            qz,
            qw,
        )
        with self._lock:
            self._odom_queue.append(
                {
                    "stamp_sec": stamp_to_sec(msg.header.stamp),
                    "pose": pose,
                    "pose_matrix": pose_matrix,
                    "frame_id": str(msg.header.frame_id) or None,
                    "child_frame_id": str(msg.child_frame_id) or None,
                }
            )
            self._latest_odom_pose = pose
            self._counts["odom"] += 1

    def _snapshot(self) -> tuple[dict[str, Any] | None, str]:
        with self._lock:
            if not self._rgb_queue:
                return None, "no_rgb"
            if not self._depth_queue:
                return None, "no_depth"
            if not self._camera_info_queue:
                return None, "no_camera_info"
            rgb = self._rgb_queue[-1]
            if self._last_rgb_stamp_sent is not None and rgb["stamp_sec"] <= self._last_rgb_stamp_sent:
                return None, "duplicate_rgb"
            depth, depth_delta = find_nearest(self._depth_queue, rgb["stamp_sec"], self.args.max_sync_delta_sec)
            if depth is None:
                return None, f"no_depth_within_{self.args.max_sync_delta_sec}s"
            camera_info, camera_delta = find_nearest(
                self._camera_info_queue,
                rgb["stamp_sec"],
                self.args.max_camera_info_delta_sec,
            )
            if camera_info is None:
                camera_info = self._camera_info_queue[-1]
                camera_delta = abs(float(camera_info["stamp_sec"]) - float(rgb["stamp_sec"]))
            return {
                "rgb": rgb,
                "depth": depth,
                "camera_info": camera_info,
                "rgb_depth_delta_sec": float(depth_delta or 0.0),
                "rgb_camera_info_delta_sec": float(camera_delta or 0.0),
                "counts": dict(self._counts),
            }, "ok"

    def _connect(self) -> socket.socket | None:
        if self._sock is not None:
            return self._sock
        try:
            sock = socket.create_connection((self.args.host, int(self.args.port)), timeout=self.args.connect_timeout)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError as exc:
            self.get_logger().warning(f"connect to {self.args.host}:{self.args.port} failed: {exc}")
            return None
        self._sock = sock
        self.get_logger().info(f"connected to tcp://{self.args.host}:{self.args.port}")
        return sock

    def _close_socket(self) -> None:
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def _control_server_loop(self) -> None:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            server.bind((self.args.control_bind, int(self.args.control_port)))
            server.listen(4)
            server.settimeout(0.5)
            while not self._stop.is_set():
                try:
                    conn, _addr = server.accept()
                except socket.timeout:
                    continue
                with conn:
                    conn.settimeout(2.0)
                    try:
                        raw = conn.recv(65536)
                        request = json.loads(raw.decode("utf-8").strip())
                        response = self._handle_control_request(request)
                        conn.sendall((json.dumps(response) + "\n").encode("utf-8"))
                        self.get_logger().info(f"accepted RGB-D control request: {response}")
                    except Exception as exc:
                        try:
                            conn.sendall((json.dumps({"ok": False, "error": repr(exc)}) + "\n").encode("utf-8"))
                        except OSError:
                            pass
        finally:
            server.close()

    def _source_resolution_locked(self) -> tuple[int, int]:
        if not self._rgb_queue:
            raise RuntimeError("no RGB frame is available yet")
        source_height, source_width = self._rgb_queue[-1]["image"].shape[:2]
        return int(source_width), int(source_height)

    @staticmethod
    def _validate_output_resolution(
        width: int,
        height: int,
        source_width: int,
        source_height: int,
    ) -> tuple[int, int]:
        requested_width = int(width) or int(source_width)
        requested_height = int(height) or int(source_height)
        if requested_width > source_width or requested_height > source_height:
            raise ValueError(
                "requested output resolution exceeds the real source frame: "
                f"requested={requested_width}x{requested_height}, source={source_width}x{source_height}"
            )
        if requested_width <= 0 or requested_height <= 0:
            raise ValueError("output resolution must be positive")
        return requested_width, requested_height

    def _handle_control_request(self, request: dict[str, Any]) -> dict[str, Any]:
        command = str(request.get("command") or "")
        if command == "shutdown_relay":
            with self._lock:
                self._operation.update({"active": False, "request_id": "", "expires_wall": 0.0})
            self._shutdown_requested.set()
            return {"ok": True, "command": command, "robot_command_published": False}
        if command == "status":
            with self._lock:
                operation = dict(self._operation)
                burst = dict(self._burst)
                counts = dict(self._counts)
                source_resolution = None
                if self._rgb_queue:
                    source_height, source_width = self._rgb_queue[-1]["image"].shape[:2]
                    source_resolution = [int(source_width), int(source_height)]
            return {
                "ok": True,
                "command": command,
                "operation": operation,
                "burst_remaining": int(burst["remaining"]),
                "source_resolution": source_resolution,
                "counts": counts,
            }
        if command == "stop_manipulation_stream":
            with self._lock:
                previous_request_id = str(self._operation["request_id"])
                self._operation.update({"active": False, "request_id": "", "expires_wall": 0.0})
            return {"ok": True, "command": command, "stopped_request_id": previous_request_id}
        if command == "start_manipulation_stream":
            fps = min(30.0, max(1.0, float(request.get("fps", self.args.operation_fps))))
            quality = min(100, max(1, int(request.get("jpeg_quality", self.args.operation_jpeg_quality))))
            width = max(0, int(request.get("width", self.args.operation_width)))
            height = max(0, int(request.get("height", self.args.operation_height)))
            timeout_sec = min(600.0, max(1.0, float(request.get("timeout_sec", self.args.operation_timeout_sec))))
            request_id = str(request.get("request_id") or f"operation-{time.time_ns()}")
            with self._lock:
                source_width, source_height = self._source_resolution_locked()
                requested_width, requested_height = self._validate_output_resolution(
                    width, height, source_width, source_height
                )
                self._operation.update(
                    {
                        "active": True,
                        "fps": fps,
                        "jpeg_quality": quality,
                        "width": requested_width,
                        "height": requested_height,
                        "request_id": request_id,
                        "expires_wall": time.time() + timeout_sec,
                        "next_send_wall": time.time(),
                    }
                )
            return {
                "ok": True,
                "command": command,
                "request_id": request_id,
                "fps": fps,
                "timeout_sec": timeout_sec,
                "source_resolution": [source_width, source_height],
                "output_resolution": [requested_width, requested_height],
                "mapping_keyframes_preserved": True,
            }
        if command != "capture_burst":
            raise ValueError(f"unsupported command: {command!r}")
        count = min(12, max(1, int(request.get("count", self.args.burst_count))))
        interval = max(0.08, float(request.get("interval_sec", self.args.burst_interval_sec)))
        quality = min(100, max(1, int(request.get("jpeg_quality", self.args.burst_jpeg_quality))))
        width = max(0, int(request.get("width", self.args.burst_width)))
        height = max(0, int(request.get("height", self.args.burst_height)))
        request_id = str(request.get("request_id") or f"burst-{time.time_ns()}")
        with self._lock:
            source_width, source_height = self._source_resolution_locked()
            requested_width, requested_height = self._validate_output_resolution(
                width, height, source_width, source_height
            )
            self._burst.update(
                {
                    "remaining": count,
                    "next_send_wall": time.time(),
                    "interval_sec": interval,
                    "jpeg_quality": quality,
                    "width": requested_width,
                    "height": requested_height,
                    "request_id": request_id,
                }
            )
        return {
            "ok": True,
            "command": command,
            "request_id": request_id,
            "count": count,
            "interval_sec": interval,
            "source_resolution": [source_width, source_height],
            "output_resolution": [requested_width, requested_height],
        }

    def _regular_send_due(self, now: float) -> bool:
        if self.args.keyframe_mode == "fixed_rate":
            if now < self._next_fixed_send_wall:
                return False
            period = 1.0 / max(float(self.args.send_fps), 0.1)
            while self._next_fixed_send_wall <= now:
                self._next_fixed_send_wall += period
            return True

        with self._lock:
            pose = self._latest_odom_pose
        if self._last_regular_send_wall is None:
            return True
        elapsed = now - self._last_regular_send_wall
        if elapsed >= float(self.args.keyframe_force_every_sec):
            return True
        if elapsed < float(self.args.keyframe_min_period_sec) or pose is None or self._last_regular_pose is None:
            return False
        translation = math.hypot(pose[0] - self._last_regular_pose[0], pose[1] - self._last_regular_pose[1])
        yaw = angle_delta(pose[2], self._last_regular_pose[2])
        return translation >= float(self.args.keyframe_min_translation_m) or yaw >= math.radians(float(self.args.keyframe_min_yaw_deg))

    def _send_timer(self) -> None:
        now = time.time()
        with self._lock:
            forced = int(self._burst["remaining"]) > 0 and now >= float(self._burst["next_send_wall"])
            burst_quality = int(self._burst["jpeg_quality"])
            burst_width = int(self._burst["width"])
            burst_height = int(self._burst["height"])
            burst_request_id = str(self._burst["request_id"])
            if bool(self._operation["active"]) and now >= float(self._operation["expires_wall"]):
                self._operation.update({"active": False, "request_id": "", "expires_wall": 0.0})
            operation = (
                not forced
                and bool(self._operation["active"])
                and now >= float(self._operation["next_send_wall"])
            )
            operation_fps = float(self._operation["fps"])
            operation_quality = int(self._operation["jpeg_quality"])
            operation_width = int(self._operation["width"])
            operation_height = int(self._operation["height"])
            operation_request_id = str(self._operation["request_id"])
        regular = False if forced else self._regular_send_due(now)
        if not forced and not operation and not regular:
            return

        snapshot, reason = self._snapshot()
        if snapshot is None:
            if reason not in {"duplicate_rgb"}:
                self._counts["dropped"] += 1
            self._log_status()
            return

        source_rgb = snapshot["rgb"]["image"]
        source_depth_mm = snapshot["depth"]["depth_mm"]
        with self._lock:
            synchronized_odom, synchronized_odom_delta_sec = find_nearest(
                self._odom_queue,
                float(snapshot["rgb"]["stamp_sec"]),
                float(self.args.max_odom_sync_delta_sec),
            )
        synchronized_odom_pose = None if synchronized_odom is None else synchronized_odom["pose"]
        synchronized_odom_pose_matrix = None if synchronized_odom is None else synchronized_odom["pose_matrix"]
        synchronized_odom_stamp_sec = None if synchronized_odom is None else synchronized_odom["stamp_sec"]
        synchronized_odom_frame_id = None if synchronized_odom is None else synchronized_odom["frame_id"]
        synchronized_odom_child_frame_id = None if synchronized_odom is None else synchronized_odom["child_frame_id"]
        target_width = burst_width if forced else operation_width if operation else int(self.args.regular_width)
        target_height = burst_height if forced else operation_height if operation else int(self.args.regular_height)
        rgb, depth_mm, camera_info = resize_rgbd_for_transport(
            source_rgb,
            source_depth_mm,
            snapshot["camera_info"],
            target_width,
            target_height,
        )
        ok_rgb, rgb_jpg = cv2.imencode(
            ".jpg",
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            [
                int(cv2.IMWRITE_JPEG_QUALITY),
                burst_quality if forced else operation_quality if operation else int(self.args.jpeg_quality),
            ],
        )
        ok_depth, depth_png = cv2.imencode(
            ".png",
            depth_mm,
            [int(cv2.IMWRITE_PNG_COMPRESSION), int(self.args.depth_png_compression)],
        )
        if not ok_rgb or not ok_depth:
            self._counts["dropped"] += 1
            self.get_logger().warning("failed to encode RGB or depth")
            return

        header = {
            "magic": "G1RGBD_COMPRESSED_V1",
            "seq": int(self._seq),
            "sent_time": time.time(),
            "rgb_stamp": snapshot["rgb"]["stamp"],
            "depth_stamp": snapshot["depth"]["stamp"],
            "rgb_frame_id": snapshot["rgb"]["frame_id"],
            "depth_frame_id": snapshot["depth"]["frame_id"],
            "rgb_shape": list(rgb.shape),
            "depth_shape": list(depth_mm.shape),
            "rgb_encoding": "jpeg_rgb8",
            "depth_encoding": "png_16UC1_mm",
            "rgb_bytes": int(rgb_jpg.nbytes),
            "depth_bytes": int(depth_png.nbytes),
            "camera_info": camera_info,
            "rgb_depth_delta_sec": snapshot["rgb_depth_delta_sec"],
            "rgb_camera_info_delta_sec": snapshot["rgb_camera_info_delta_sec"],
            "capture_mode": "forced_burst" if forced else "manipulation_stream" if operation else self.args.keyframe_mode,
            "capture_request_id": burst_request_id if forced else operation_request_id if operation else "",
            "jpeg_quality": burst_quality if forced else operation_quality if operation else int(self.args.jpeg_quality),
            "is_mapping_keyframe": bool(regular),
            "operation_stream_active": bool(operation),
            "source_rgb_shape": list(source_rgb.shape),
            "source_depth_shape": list(source_depth_mm.shape),
            "requested_output_resolution": [int(target_width), int(target_height)],
            "base_pose_xyt": None if synchronized_odom_pose is None else [float(value) for value in synchronized_odom_pose],
            "base_pose_matrix": synchronized_odom_pose_matrix,
            "base_pose_stamp_sec": synchronized_odom_stamp_sec,
            "base_pose_frame_id": synchronized_odom_frame_id,
            "base_pose_child_frame_id": synchronized_odom_child_frame_id,
            "rgb_odom_delta_sec": synchronized_odom_delta_sec,
            "source_topics": {
                "rgb": self.args.rgb_topic,
                "depth": self.args.depth_topic,
                "camera_info": self.args.camera_info_topic,
            },
        }
        header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        packet = struct.pack(">I", len(header_bytes)) + header_bytes + rgb_jpg.tobytes() + depth_png.tobytes()
        sock = self._connect()
        if sock is None:
            self._counts["dropped"] += 1
            self._log_status()
            return
        try:
            sock.sendall(packet)
        except OSError as exc:
            self.get_logger().warning(f"send failed, reconnecting next frame: {exc}")
            self._close_socket()
            self._counts["dropped"] += 1
            return

        self._seq += 1
        self._last_rgb_stamp_sent = float(snapshot["rgb"]["stamp_sec"])
        self._counts["sent"] += 1
        if forced:
            with self._lock:
                self._burst["remaining"] = max(0, int(self._burst["remaining"]) - 1)
                self._burst["next_send_wall"] = time.time() + float(self._burst["interval_sec"])
        if operation:
            with self._lock:
                period = 1.0 / max(operation_fps, 1.0)
                next_send_wall = float(self._operation["next_send_wall"])
                completed_wall = time.time()
                while next_send_wall <= completed_wall:
                    next_send_wall += period
                self._operation["next_send_wall"] = next_send_wall
        if regular:
            with self._lock:
                self._last_regular_pose = self._latest_odom_pose
            self._last_regular_send_wall = time.time()
        self._sent_since_log += 1
        self._bytes_since_log += len(packet)
        self._log_status()

    def _log_status(self) -> None:
        now = time.time()
        if now - self._last_log < float(self.args.log_every_sec):
            return
        elapsed = max(now - self._last_log, 1e-6)
        fps = self._sent_since_log / elapsed
        mbps = self._bytes_since_log * 8.0 / elapsed / 1e6
        self.get_logger().info(
            f"sent={self._counts['sent']} recent={fps:.2f}Hz {mbps:.2f}Mbps "
            f"counts={{rgb:{self._counts['rgb']},depth:{self._counts['depth']},info:{self._counts['camera_info']},odom:{self._counts['odom']}}} "
            f"dropped={self._counts['dropped']}"
        )
        self._last_log = now
        self._sent_since_log = 0
        self._bytes_since_log = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True, help="Host WiFi IP running g1_rgbd_compressed_receiver.py.")
    parser.add_argument("--port", type=int, default=56020)
    parser.add_argument("--rgb-topic", default="/g1_camera/g1_d435i/color/image_raw")
    parser.add_argument("--depth-topic", default="/g1_camera/g1_d435i/aligned_depth_to_color/image_raw")
    parser.add_argument("--camera-info-topic", default="/g1_camera/g1_d435i/color/camera_info")
    parser.add_argument("--send-fps", type=float, default=2.0)
    parser.add_argument("--keyframe-mode", choices=["fixed_rate", "motion"], default="fixed_rate")
    parser.add_argument("--odom-topic", default="/dog_odom")
    parser.add_argument("--odom-qos-reliability", choices=["best_effort", "reliable"], default="best_effort")
    parser.add_argument("--odom-queue-size", type=int, default=300)
    parser.add_argument("--max-odom-sync-delta-sec", type=float, default=0.25)
    parser.add_argument("--keyframe-min-period-sec", type=float, default=0.30)
    parser.add_argument("--keyframe-min-translation-m", type=float, default=0.06)
    parser.add_argument("--keyframe-min-yaw-deg", type=float, default=8.0)
    parser.add_argument("--keyframe-force-every-sec", type=float, default=2.0)
    parser.add_argument("--poll-fps", type=float, default=30.0)
    parser.add_argument("--jpeg-quality", type=int, default=80)
    parser.add_argument("--regular-width", type=int, default=640, help="Regular mapping RGB-D width. 0 preserves source.")
    parser.add_argument("--regular-height", type=int, default=360, help="Regular mapping RGB-D height. 0 preserves source.")
    parser.add_argument("--depth-png-compression", type=int, default=3)
    parser.add_argument("--max-depth-m", type=float, default=4.0, help="Set depth farther than this to 0 before PNG encoding. 0 disables.")
    parser.add_argument("--depth-unit", type=float, default=0.001, help="Meters per uint16 depth unit in the source ROS image.")
    parser.add_argument("--max-sync-delta-sec", type=float, default=0.20)
    parser.add_argument("--max-camera-info-delta-sec", type=float, default=10.0)
    parser.add_argument("--queue-size", type=int, default=90)
    parser.add_argument("--qos-reliability", choices=["best_effort", "reliable"], default="best_effort")
    parser.add_argument("--qos-depth", type=int, default=10)
    parser.add_argument("--connect-timeout", type=float, default=3.0)
    parser.add_argument("--control-bind", default="0.0.0.0")
    parser.add_argument("--control-port", type=int, default=56021)
    parser.add_argument("--burst-count", type=int, default=5)
    parser.add_argument("--burst-interval-sec", type=float, default=0.20)
    parser.add_argument("--burst-jpeg-quality", type=int, default=95)
    parser.add_argument("--burst-width", type=int, default=1920, help="Default forced-capture width. 0 preserves source.")
    parser.add_argument("--burst-height", type=int, default=1080, help="Default forced-capture height. 0 preserves source.")
    parser.add_argument("--operation-fps", type=float, default=10.0)
    parser.add_argument("--operation-jpeg-quality", type=int, default=80)
    parser.add_argument("--operation-width", type=int, default=640)
    parser.add_argument("--operation-height", type=int, default=360)
    parser.add_argument("--operation-timeout-sec", type=float, default=120.0)
    parser.add_argument("--log-every-sec", type=float, default=5.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rclpy.init()
    node = RgbdCompressedSender(args)
    try:
        while rclpy.ok() and not node._shutdown_requested.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node._stop.set()
        node._close_socket()
        if node._control_thread.is_alive():
            node._control_thread.join(timeout=1.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
