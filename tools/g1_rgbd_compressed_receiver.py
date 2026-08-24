#!/usr/bin/env python3
"""Receive compressed G1 RGB-D TCP packets and republish local ROS2 image topics.

Run this on the host. It avoids transporting raw ROS2 Image messages across
WiFi DDS; only compressed packets cross the network.
"""

from __future__ import annotations

import argparse
import json
import shutil
import socket
import struct
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rclpy
import zmq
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


def recv_exact(sock: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = int(size)
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("socket closed while receiving packet")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def stamp_from_dict(msg: Any, stamp: dict[str, Any]) -> None:
    msg.header.stamp.sec = int(stamp.get("sec", 0))
    msg.header.stamp.nanosec = int(stamp.get("nanosec", 0))


def make_image_msg(rgb: np.ndarray, header: dict[str, Any]) -> Image:
    msg = Image()
    stamp_from_dict(msg, header.get("rgb_stamp", {}))
    msg.header.frame_id = str(header.get("rgb_frame_id") or "g1_color_optical_frame")
    msg.height = int(rgb.shape[0])
    msg.width = int(rgb.shape[1])
    msg.encoding = "rgb8"
    msg.is_bigendian = False
    msg.step = int(msg.width) * 3
    msg.data = np.ascontiguousarray(rgb).tobytes()
    return msg


def make_depth_msg(depth_mm: np.ndarray, header: dict[str, Any]) -> Image:
    msg = Image()
    stamp_from_dict(msg, header.get("depth_stamp", header.get("rgb_stamp", {})))
    msg.header.frame_id = str(header.get("depth_frame_id") or "g1_depth_optical_frame")
    msg.height = int(depth_mm.shape[0])
    msg.width = int(depth_mm.shape[1])
    msg.encoding = "16UC1"
    msg.is_bigendian = False
    msg.step = int(msg.width) * 2
    msg.data = np.ascontiguousarray(depth_mm.astype(np.uint16)).tobytes()
    return msg


def make_camera_info_msg(
    header: dict[str, Any],
    *,
    stamp_key: str = "rgb_stamp",
    frame_id_key: str = "rgb_frame_id",
) -> CameraInfo:
    info = header.get("camera_info") or {}
    msg = CameraInfo()
    # nvblox release-3.2 exact-synchronizes each image with its CameraInfo.
    # Re-stamp the copied aligned-color intrinsics to the corresponding image;
    # this does not alter K/P and avoids relying on a stale source-info stamp.
    stamp_from_dict(msg, header.get(stamp_key, info.get("stamp", {})))
    msg.header.frame_id = str(
        header.get(frame_id_key)
        or info.get("frame_id")
        or "g1_color_optical_frame"
    )
    msg.height = int(info.get("height") or (header.get("rgb_shape") or [0, 0])[0])
    msg.width = int(info.get("width") or (header.get("rgb_shape") or [0, 0])[1])
    k = info.get("k") or [0.0] * 9
    d = info.get("d") or []
    r = info.get("r") or [0.0] * 9
    p = info.get("p") or [0.0] * 12
    msg.k = [float(v) for v in k[:9]]
    msg.d = [float(v) for v in d]
    msg.r = [float(v) for v in r[:9]]
    msg.p = [float(v) for v in p[:12]]
    msg.distortion_model = str(info.get("distortion_model") or "plumb_bob")
    return msg


class RgbdCompressedReceiver(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("g1_rgbd_compressed_receiver")
        self.args = args
        qos = make_qos(args.qos_reliability, args.qos_depth)
        prefix = args.publish_prefix.rstrip("/")
        self._rgb_pub = self.create_publisher(Image, f"{prefix}/color/image_raw", qos)
        self._depth_pub = self.create_publisher(Image, f"{prefix}/depth/image_rect_raw", qos)
        self._info_pub = self.create_publisher(CameraInfo, f"{prefix}/color/camera_info", qos)
        self._depth_info_pub = self.create_publisher(
            CameraInfo, f"{prefix}/depth/camera_info", qos
        )
        operation_prefix = args.operation_publish_prefix.rstrip("/")
        self._operation_rgb_pub = self.create_publisher(Image, f"{operation_prefix}/color/image_raw", qos)
        self._operation_depth_pub = self.create_publisher(Image, f"{operation_prefix}/depth/image_rect_raw", qos)
        self._operation_info_pub = self.create_publisher(CameraInfo, f"{operation_prefix}/color/camera_info", qos)
        self._operation_depth_info_pub = self.create_publisher(
            CameraInfo, f"{operation_prefix}/depth/camera_info", qos
        )
        self._queue: deque[tuple[dict[str, Any], np.ndarray, np.ndarray, bytes]] = deque(maxlen=max(1, args.queue_size))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._received = 0
        self._published = 0
        self._bytes_since_log = 0
        self._received_since_log = 0
        self._mapping_published = 0
        self._operation_published = 0
        self._fanout_sent = 0
        self._fanout_dropped = 0
        self._last_log = time.time()
        self._save_dir = Path(args.save_latest_dir).expanduser().resolve() if args.save_latest_dir else None
        if self._save_dir is not None:
            self._save_dir.mkdir(parents=True, exist_ok=True)
        self._recent_dir = self._save_dir / "relay_recent" if self._save_dir is not None and args.save_recent_count > 0 else None
        if self._recent_dir is not None:
            self._recent_dir.mkdir(parents=True, exist_ok=True)
        self.create_timer(0.01, self._publish_pending)
        self._thread = threading.Thread(target=self._server_loop, daemon=True)
        self._thread.start()
        self.get_logger().info(
            f"listening tcp://{args.bind}:{args.port}; publishing {prefix}/color/image_raw "
            f"and {prefix}/depth/image_rect_raw; operation={operation_prefix}; "
            f"compressed_fanout={args.compressed_zmq_bind_endpoint or 'disabled'}"
        )

    def _server_loop(self) -> None:
        fanout_context: zmq.Context | None = None
        fanout: zmq.Socket | None = None
        if self.args.compressed_zmq_bind_endpoint:
            fanout_context = zmq.Context()
            fanout = fanout_context.socket(zmq.PUB)
            fanout.setsockopt(zmq.SNDHWM, int(self.args.compressed_zmq_hwm))
            fanout.setsockopt(zmq.LINGER, 0)
            fanout.bind(self.args.compressed_zmq_bind_endpoint)
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self.args.bind, int(self.args.port)))
        server.listen(1)
        server.settimeout(0.5)
        try:
            while not self._stop.is_set():
                try:
                    conn, addr = server.accept()
                except socket.timeout:
                    continue
                conn.settimeout(float(self.args.socket_timeout))
                self.get_logger().info(f"accepted RGB-D relay connection from {addr[0]}:{addr[1]}")
                try:
                    self._connection_loop(conn, fanout)
                except Exception as exc:
                    if not self._stop.is_set():
                        self.get_logger().warning(f"connection ended: {exc!r}")
                finally:
                    try:
                        conn.close()
                    except OSError:
                        pass
        finally:
            server.close()
            if fanout is not None:
                fanout.close(linger=0)
            if fanout_context is not None:
                fanout_context.term()

    def _connection_loop(self, conn: socket.socket, fanout: zmq.Socket | None) -> None:
        while not self._stop.is_set():
            header_len = struct.unpack(">I", recv_exact(conn, 4))[0]
            if header_len <= 0 or header_len > int(self.args.max_header_bytes):
                raise ValueError(f"invalid header length: {header_len}")
            header = json.loads(recv_exact(conn, header_len).decode("utf-8"))
            if header.get("magic") != "G1RGBD_COMPRESSED_V1":
                raise ValueError(f"unexpected packet magic: {header.get('magic')!r}")
            rgb_len = int(header.get("rgb_bytes", 0))
            depth_len = int(header.get("depth_bytes", 0))
            if rgb_len <= 0 or depth_len <= 0:
                raise ValueError(f"invalid payload sizes rgb={rgb_len} depth={depth_len}")
            if rgb_len + depth_len > int(self.args.max_payload_bytes):
                raise ValueError(f"payload too large: {rgb_len + depth_len}")
            rgb_payload = recv_exact(conn, rgb_len)
            depth_payload = recv_exact(conn, depth_len)
            host_tcp_received_ns = time.time_ns()
            header["host_tcp_received_ns"] = host_tcp_received_ns
            if fanout is not None:
                try:
                    fanout.send_multipart(
                        [
                            json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
                            rgb_payload,
                            depth_payload,
                        ],
                        flags=zmq.NOBLOCK,
                    )
                    self._fanout_sent += 1
                except zmq.Again:
                    self._fanout_dropped += 1
            decode_started_ns = time.time_ns()
            rgb_bgr = cv2.imdecode(np.frombuffer(rgb_payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            depth_mm = cv2.imdecode(np.frombuffer(depth_payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if rgb_bgr is None or depth_mm is None:
                raise ValueError("failed to decode RGB or depth payload")
            if depth_mm.dtype != np.uint16:
                depth_mm = depth_mm.astype(np.uint16)
            rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
            header["host_receiver_decode_started_ns"] = decode_started_ns
            header["host_receiver_decode_finished_ns"] = time.time_ns()
            with self._lock:
                self._queue.append((header, rgb, depth_mm, rgb_payload + depth_payload))
            self._received += 1
            self._received_since_log += 1
            self._bytes_since_log += 4 + header_len + rgb_len + depth_len
            self._log_status()

    def _publish_pending(self) -> None:
        if self._stop.is_set() or not rclpy.ok():
            return
        items: list[tuple[dict[str, Any], np.ndarray, np.ndarray, bytes]] = []
        with self._lock:
            while self._queue:
                items.append(self._queue.popleft())
        try:
            for header, rgb, depth_mm, _payload in items:
                capture_mode = str(header.get("capture_mode") or "")
                operation_frame = capture_mode == "manipulation_stream"
                mapping_frame = bool(header.get("is_mapping_keyframe", not operation_frame))
                if mapping_frame:
                    self._rgb_pub.publish(make_image_msg(rgb, header))
                    self._depth_pub.publish(make_depth_msg(depth_mm, header))
                    self._info_pub.publish(make_camera_info_msg(header))
                    self._depth_info_pub.publish(
                        make_camera_info_msg(
                            header,
                            stamp_key="depth_stamp",
                            frame_id_key="depth_frame_id",
                        )
                    )
                    self._mapping_published += 1
                if operation_frame:
                    self._operation_rgb_pub.publish(make_image_msg(rgb, header))
                    self._operation_depth_pub.publish(make_depth_msg(depth_mm, header))
                    self._operation_info_pub.publish(make_camera_info_msg(header))
                    self._operation_depth_info_pub.publish(
                        make_camera_info_msg(
                            header,
                            stamp_key="depth_stamp",
                            frame_id_key="depth_frame_id",
                        )
                    )
                    self._operation_published += 1
                self._published += 1
                if self._save_dir is not None:
                    self._save_latest(header, rgb, depth_mm)
                if self._recent_dir is not None:
                    self._save_recent(header, rgb, depth_mm)
        except Exception:
            # rclpy invalidates publisher handles before the final timer callback
            # returns on SIGTERM. Treat only that known shutdown race as clean;
            # real publication errors while the context is live still surface.
            if self._stop.is_set() or not rclpy.ok():
                return
            raise

    def _save_latest(self, header: dict[str, Any], rgb: np.ndarray, depth_mm: np.ndarray) -> None:
        assert self._save_dir is not None
        cv2.imwrite(str(self._save_dir / "rgb_latest.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(self._save_dir / "depth_latest.png"), depth_mm.astype(np.uint16))
        info = header.get("camera_info") or {}
        k = np.asarray(info.get("k") or [0.0] * 9, dtype=np.float32).reshape(3, 3)
        np.save(self._save_dir / "intrinsics_latest.npy", k)
        meta = {
            "received_at": time.time(),
            "seq": header.get("seq"),
            "rgb_stamp": header.get("rgb_stamp"),
            "depth_stamp": header.get("depth_stamp"),
            "rgb_shape": list(rgb.shape),
            "depth_shape": list(depth_mm.shape),
            "source_topics": header.get("source_topics"),
            "rgb_depth_delta_sec": header.get("rgb_depth_delta_sec"),
            "capture_mode": header.get("capture_mode"),
            "capture_request_id": header.get("capture_request_id"),
            "jpeg_quality": header.get("jpeg_quality"),
            "is_mapping_keyframe": header.get("is_mapping_keyframe"),
            "host_tcp_received_ns": header.get("host_tcp_received_ns"),
            "host_receiver_decode_started_ns": header.get("host_receiver_decode_started_ns"),
            "host_receiver_decode_finished_ns": header.get("host_receiver_decode_finished_ns"),
        }
        (self._save_dir / "relay_latest.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _save_recent(self, header: dict[str, Any], rgb: np.ndarray, depth_mm: np.ndarray) -> None:
        assert self._recent_dir is not None
        seq = int(header.get("seq", self._received))
        final_dir = self._recent_dir / f"frame_{seq:09d}"
        partial_dir = self._recent_dir / f".partial_{seq:09d}_{time.time_ns()}"
        partial_dir.mkdir(parents=True, exist_ok=False)
        try:
            cv2.imwrite(str(partial_dir / "rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(partial_dir / "depth.png"), depth_mm.astype(np.uint16))
            info = header.get("camera_info") or {}
            k = np.asarray(info.get("k") or [0.0] * 9, dtype=np.float32).reshape(3, 3)
            np.save(partial_dir / "intrinsics.npy", k)
            meta = dict(header)
            meta["received_at"] = time.time()
            meta["frame_dir"] = str(final_dir)
            (partial_dir / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            if final_dir.exists():
                shutil.rmtree(final_dir)
            partial_dir.rename(final_dir)
            (self._recent_dir / "latest.json").write_text(
                json.dumps({"seq": seq, "frame_dir": str(final_dir), "received_at": meta["received_at"]}, indent=2),
                encoding="utf-8",
            )
        finally:
            if partial_dir.exists():
                shutil.rmtree(partial_dir, ignore_errors=True)

        frame_dirs = sorted(
            (path for path in self._recent_dir.glob("frame_*") if path.is_dir()),
            key=lambda path: path.name,
        )
        for stale in frame_dirs[: max(0, len(frame_dirs) - int(self.args.save_recent_count))]:
            shutil.rmtree(stale, ignore_errors=True)

    def _log_status(self) -> None:
        now = time.time()
        if now - self._last_log < float(self.args.log_every_sec):
            return
        elapsed = max(now - self._last_log, 1e-6)
        fps = self._received_since_log / elapsed
        mbps = self._bytes_since_log * 8.0 / elapsed / 1e6
        self.get_logger().info(
            f"received={self._received} published={self._published} recent={fps:.2f}Hz {mbps:.2f}Mbps "
            f"mapping={self._mapping_published} operation={self._operation_published} "
            f"fanout_sent={self._fanout_sent} fanout_dropped={self._fanout_dropped} queue={len(self._queue)}"
        )
        self._last_log = now
        self._received_since_log = 0
        self._bytes_since_log = 0

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=56020)
    parser.add_argument("--publish-prefix", default="/g1_relay")
    parser.add_argument("--operation-publish-prefix", default="/g1_operation")
    parser.add_argument(
        "--compressed-zmq-bind-endpoint",
        default="tcp://127.0.0.1:56022",
        help="Local compressed RGB-D PUB for FoundationPose. Empty disables it.",
    )
    parser.add_argument("--compressed-zmq-hwm", type=int, default=2)
    parser.add_argument("--save-latest-dir", default="", help="Optional directory for rgb_latest.png/depth_latest.png.")
    parser.add_argument("--save-recent-count", type=int, default=30, help="Keep this many complete RGB-D frames under <save-latest-dir>/relay_recent. 0 disables.")
    parser.add_argument("--qos-reliability", choices=["best_effort", "reliable"], default="best_effort")
    parser.add_argument("--qos-depth", type=int, default=10)
    parser.add_argument("--queue-size", type=int, default=30)
    parser.add_argument("--socket-timeout", type=float, default=10.0)
    parser.add_argument("--max-header-bytes", type=int, default=1048576)
    parser.add_argument("--max-payload-bytes", type=int, default=32 * 1024 * 1024)
    parser.add_argument("--log-every-sec", type=float, default=5.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rclpy.init()
    node = RgbdCompressedReceiver(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
