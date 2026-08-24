#!/usr/bin/env python3
"""Read-only S2 Nav2 state sender.

Run this process on the laptop attached to the S2 controller. It subscribes to
one authoritative OccupancyGrid and one adapted Odometry pacing topic. The
global pose is either already present in that Odometry (strict topic mode) or
looked up from the laptop-local Nav TF tree (explicit TF mode). It sends only:

* changed maps over a checksummed TCP stream;
* throttled global poses over UDP JSON.

The node intentionally creates no ROS publisher, service client, action client,
or robot command.  It is never started automatically.
"""

from __future__ import annotations

import argparse
import ipaddress
import os
import queue
import socket
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.s2_relay_protocol import (  # noqa: E402
    EncodedMapPacket,
    RelayProtocolError,
    encode_map_packet,
    encode_pose_datagram,
    encode_session_state,
    read_framed_packet,
    validate_map_ack,
    validate_session_id,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu-host",
        required=True,
        help="GPU Wi-Fi IP. Use a literal private address in the real deployment.",
    )
    parser.add_argument("--map-port", type=int, default=56012)
    parser.add_argument("--pose-port", type=int, default=56010)
    parser.add_argument(
        "--session-id",
        default="",
        help=(
            "Optional frozen boot/session id. If omitted, one UUID-based id is "
            "generated once and shared by both map and pose channels."
        ),
    )
    parser.add_argument("--map-topic", default="/s2_lidar_slam/map")
    parser.add_argument(
        "--global-odom-topic",
        default="/s2_lidar_slam/odom",
        help=(
            "Adapted nav_msgs/Odometry source. In topic mode its pose must be "
            "map->base_link; in tf mode it supplies pacing, twist and covariance "
            "while tf2 supplies map<-base_link. Never use vendor /controller/odom."
        ),
    )
    parser.add_argument(
        "--pose-source",
        choices=["topic", "tf"],
        default="topic",
        help=(
            "topic: require the Odometry pose itself to be map->base_link. "
            "tf: use the Odometry only as the paced source of twist/covariance "
            "and read the authoritative map<-base_link pose from tf2."
        ),
    )
    parser.add_argument(
        "--expected-global-frame",
        default="map",
        help="Reject maps/poses whose header.frame_id differs from this frame.",
    )
    parser.add_argument("--expected-base-frame", default="base_link")
    parser.add_argument("--pose-max-hz", type=float, default=10.0)
    parser.add_argument(
        "--map-qos",
        choices=["reliable", "best_effort"],
        default="reliable",
    )
    parser.add_argument(
        "--map-durability",
        choices=["transient_local", "volatile"],
        default="transient_local",
        help="Match the actual durability offered by the authoritative map publisher.",
    )
    parser.add_argument(
        "--pose-qos",
        choices=["reliable", "best_effort"],
        default="best_effort",
    )
    parser.add_argument("--connect-timeout-sec", type=float, default=3.0)
    parser.add_argument("--socket-timeout-sec", type=float, default=5.0)
    parser.add_argument("--retry-sec", type=float, default=1.0)
    parser.add_argument("--compression-level", type=int, default=3)
    parser.add_argument("--initial-map-revision", type=int, default=0)
    parser.add_argument("--log-every-sec", type=float, default=5.0)
    parser.add_argument(
        "--source-session-state-file",
        default="/tmp/dream_s2_nav_source_session_state.json",
        help=(
            "Laptop-local atomic manifest of the latest GPU-acknowledged map. "
            "The read-only camera sender uses it to bind captures to exactly "
            "the same nav session/revision/checksum."
        ),
    )
    return parser.parse_args()


def _stamp_dict(stamp: Any) -> dict[str, int]:
    return {"sec": int(stamp.sec), "nanosec": int(stamp.nanosec)}


def _point_dict(point: Any) -> dict[str, float]:
    return {
        "x": float(point.x),
        "y": float(point.y),
        "z": float(point.z),
    }


def _quaternion_dict(quaternion: Any) -> dict[str, float]:
    return {
        "x": float(quaternion.x),
        "y": float(quaternion.y),
        "z": float(quaternion.z),
        "w": float(quaternion.w),
    }


def _new_boot_session_id() -> str:
    timestamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return f"s2_{timestamp}_{uuid.uuid4().hex[:16]}"


def _select_global_pose(
    *,
    pose_source: str,
    expected_global_frame: str,
    expected_base_frame: str,
    odom_parent_frame: str,
    odom_child_frame: str,
    odom_position: dict[str, float],
    odom_orientation: dict[str, float],
    odom_stamp: dict[str, int],
    tf_parent_frame: str | None = None,
    tf_child_frame: str | None = None,
    tf_position: dict[str, float] | None = None,
    tf_orientation: dict[str, float] | None = None,
    tf_stamp: dict[str, int] | None = None,
) -> tuple[dict[str, float], dict[str, float], dict[str, int]]:
    """Pure frame-contract helper used by both runtime code and offline tests."""

    if odom_child_frame != expected_base_frame:
        raise RelayProtocolError(
            f"odom child_frame={odom_child_frame!r}; expected {expected_base_frame!r}"
        )
    if pose_source == "topic":
        if odom_parent_frame != expected_global_frame:
            raise RelayProtocolError(
                f"odom frame={odom_parent_frame!r}; expected global frame "
                f"{expected_global_frame!r}"
            )
        return odom_position, odom_orientation, odom_stamp
    if pose_source != "tf":
        raise RelayProtocolError(f"unsupported pose_source={pose_source!r}")
    if tf_parent_frame != expected_global_frame:
        raise RelayProtocolError(
            f"TF parent={tf_parent_frame!r}; expected {expected_global_frame!r}"
        )
    if tf_child_frame != expected_base_frame:
        raise RelayProtocolError(
            f"TF child={tf_child_frame!r}; expected {expected_base_frame!r}"
        )
    if tf_position is None or tf_orientation is None or tf_stamp is None:
        raise RelayProtocolError("TF global pose is incomplete")
    return tf_position, tf_orientation, tf_stamp


class MapTcpWorker:
    """Reconnectable one-item-latest TCP worker with application acknowledgements."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        connect_timeout_sec: float,
        socket_timeout_sec: float,
        retry_sec: float,
        log: Any,
        on_ack: Any | None = None,
    ) -> None:
        self.target = (str(host), int(port))
        self.connect_timeout_sec = max(0.1, float(connect_timeout_sec))
        self.socket_timeout_sec = max(0.1, float(socket_timeout_sec))
        self.retry_sec = max(0.1, float(retry_sec))
        self.log = log
        self.on_ack = on_ack
        self.pending: queue.Queue[EncodedMapPacket] = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self._socket: socket.socket | None = None
        self._thread = threading.Thread(
            target=self._run,
            name="s2_nav_map_tcp_sender",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def submit(self, packet: EncodedMapPacket) -> None:
        while True:
            try:
                self.pending.put_nowait(packet)
                return
            except queue.Full:
                try:
                    self.pending.get_nowait()
                except queue.Empty:
                    pass

    def _connect(self) -> socket.socket:
        if self._socket is not None:
            return self._socket
        sock = socket.create_connection(
            self.target,
            timeout=self.connect_timeout_sec,
        )
        sock.settimeout(self.socket_timeout_sec)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        self._socket = sock
        self.log.info(f"map TCP connected to {self.target[0]}:{self.target[1]}")
        return sock

    def _close_socket(self) -> None:
        sock, self._socket = self._socket, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def _newest_pending_or(self, current: EncodedMapPacket) -> EncodedMapPacket:
        newest = current
        while True:
            try:
                newest = self.pending.get_nowait()
            except queue.Empty:
                return newest

    def _run(self) -> None:
        current: EncodedMapPacket | None = None
        while not self.stop_event.is_set():
            if current is None:
                try:
                    current = self.pending.get(timeout=0.25)
                except queue.Empty:
                    continue
            try:
                sock = self._connect()
                sock.sendall(current.frame)
                ack_header, ack_payload = read_framed_packet(
                    sock,
                    max_payload_bytes=4096,
                )
                status = validate_map_ack(
                    ack_header,
                    ack_payload,
                    session_id=str(current.header["session_id"]),
                    revision=int(current.header["revision"]),
                    content_sha256=current.content_sha256,
                )
                self.log.info(
                    "map acknowledged "
                    f"revision={current.header['revision']} status={status} "
                    f"checksum={current.content_sha256[:12]}"
                )
                if self.on_ack is not None:
                    self.on_ack(current)
                current = None
            except (ConnectionError, OSError, RelayProtocolError) as exc:
                self.log.warning(f"map TCP send failed: {exc!r}")
                self._close_socket()
                current = self._newest_pending_or(current)
                self.stop_event.wait(self.retry_sec)
        self._close_socket()

    def close(self) -> None:
        self.stop_event.set()
        self._close_socket()
        if self._thread.is_alive():
            self._thread.join(timeout=max(2.0, self.socket_timeout_sec + 0.5))


def run(args: argparse.Namespace) -> None:
    try:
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
        from rclpy.time import Time
        from tf2_ros import Buffer, TransformException, TransformListener
    except ImportError as exc:
        raise SystemExit(
            "ROS 2 Humble Python packages are required. Source /opt/ros/humble/"
            "setup.bash and /home/dream/nav2 workspaces before starting this sender."
        ) from exc

    session_id = validate_session_id(args.session_id or _new_boot_session_id())
    try:
        gpu_host = str(ipaddress.IPv4Address(str(args.gpu_host)))
    except ipaddress.AddressValueError as exc:
        raise SystemExit("--gpu-host must be a literal IPv4 address") from exc
    if not 1 <= int(args.map_port) <= 65535 or not 1 <= int(args.pose_port) <= 65535:
        raise SystemExit("map and pose ports must be in [1, 65535]")
    expected_global_frame = str(args.expected_global_frame).strip()
    expected_base_frame = str(args.expected_base_frame).strip()
    if not expected_global_frame or not expected_base_frame:
        raise SystemExit("expected frame names must not be empty")
    if args.initial_map_revision < 0:
        raise SystemExit("--initial-map-revision must be non-negative")
    if args.pose_max_hz <= 0:
        raise SystemExit("--pose-max-hz must be positive")
    source_session_state_file = Path(
        str(args.source_session_state_file)
    ).expanduser()
    if not source_session_state_file.is_absolute():
        raise SystemExit("--source-session-state-file must be absolute")
    try:
        source_session_state_file.unlink(missing_ok=True)
    except OSError as exc:
        raise SystemExit(
            f"cannot clear stale source-session manifest: {exc}"
        ) from exc

    def qos(reliability: str, *, transient: bool, depth: int) -> QoSProfile:
        return QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=int(depth),
            reliability=(
                ReliabilityPolicy.RELIABLE
                if reliability == "reliable"
                else ReliabilityPolicy.BEST_EFFORT
            ),
            durability=(
                DurabilityPolicy.TRANSIENT_LOCAL
                if transient
                else DurabilityPolicy.VOLATILE
            ),
        )

    class Sender(Node):
        def __init__(self) -> None:
            super().__init__("s2_nav_state_relay_sender")
            self.map_revision = int(args.initial_map_revision)
            self.map_sequence = 0
            self.pose_sequence = 0
            self.last_map_checksum = ""
            self.last_pose_send_monotonic = 0.0
            self.last_frame_warning: dict[str, float] = {}
            self.pose_min_period = 1.0 / float(args.pose_max_hz)
            self.pose_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.pose_target = (gpu_host, int(args.pose_port))
            self.map_worker = MapTcpWorker(
                host=gpu_host,
                port=args.map_port,
                connect_timeout_sec=args.connect_timeout_sec,
                socket_timeout_sec=args.socket_timeout_sec,
                retry_sec=args.retry_sec,
                log=self.get_logger(),
                on_ack=self.on_map_acknowledged,
            )
            self.map_worker.start()
            self.map_received = 0
            self.map_queued = 0
            self.pose_received = 0
            self.pose_sent = 0
            self.last_log_wall = time.time()
            self.tf_buffer = Buffer() if args.pose_source == "tf" else None
            self.tf_listener = (
                TransformListener(self.tf_buffer, self, spin_thread=False)
                if self.tf_buffer is not None
                else None
            )

            # This node is intentionally subscription-only on ROS.
            self.create_subscription(
                OccupancyGrid,
                args.map_topic,
                self.on_map,
                qos(
                    args.map_qos,
                    transient=args.map_durability == "transient_local",
                    depth=1,
                ),
            )
            self.create_subscription(
                Odometry,
                args.global_odom_topic,
                self.on_pose,
                qos(args.pose_qos, transient=False, depth=20),
            )
            self.create_timer(max(0.5, float(args.log_every_sec)), self.log_status)
            self.get_logger().info(
                "READ-ONLY relay active: "
                f"map={args.map_topic} -> tcp://{gpu_host}:{args.map_port}; "
                f"global_odom={args.global_odom_topic} -> "
                f"udp://{gpu_host}:{args.pose_port}; session={session_id}"
                f"; pose_source={args.pose_source}"
                f"; acknowledged_manifest={source_session_state_file}"
            )

        def on_map_acknowledged(self, packet: EncodedMapPacket) -> None:
            """Atomically expose only a map revision already ACKed by the GPU."""

            try:
                text = encode_session_state(
                    session_id=session_id,
                    status_sequence=int(packet.header["revision"]),
                    map_revision=int(packet.header["revision"]),
                    map_content_sha256=packet.content_sha256,
                    last_pose_sequence=(
                        self.pose_sequence - 1 if self.pose_sequence > 0 else None
                    ),
                    map_source_topic=args.map_topic,
                    global_odom_source_topic=args.global_odom_topic,
                    global_frame=expected_global_frame,
                    base_frame=expected_base_frame,
                )
                source_session_state_file.parent.mkdir(parents=True, exist_ok=True)
                temporary = source_session_state_file.with_name(
                    f".{source_session_state_file.name}.{os.getpid()}.tmp"
                )
                temporary.write_text(text + "\n", encoding="utf-8")
                os.replace(temporary, source_session_state_file)
            except (OSError, RelayProtocolError) as exc:
                self.get_logger().error(
                    f"failed to write acknowledged nav manifest: {exc}"
                )

        def _warn_frame(self, key: str, message: str) -> None:
            now = time.time()
            if now - self.last_frame_warning.get(key, 0.0) >= 5.0:
                self.get_logger().error(message)
                self.last_frame_warning[key] = now

        def on_map(self, msg: OccupancyGrid) -> None:
            self.map_received += 1
            if str(msg.header.frame_id) != expected_global_frame:
                self._warn_frame(
                    "map",
                    f"rejected map frame={msg.header.frame_id!r}; "
                    f"expected {expected_global_frame!r}",
                )
                return
            candidate_revision = self.map_revision + 1
            try:
                packet = encode_map_packet(
                    session_id=session_id,
                    revision=candidate_revision,
                    sequence=self.map_sequence,
                    source_topic=args.map_topic,
                    source_stamp=_stamp_dict(msg.header.stamp),
                    frame_id=msg.header.frame_id,
                    width=msg.info.width,
                    height=msg.info.height,
                    resolution=msg.info.resolution,
                    origin={
                        "position": _point_dict(msg.info.origin.position),
                        "orientation": _quaternion_dict(msg.info.origin.orientation),
                    },
                    occupancy=msg.data,
                    map_load_time=_stamp_dict(msg.info.map_load_time),
                    compression_level=args.compression_level,
                )
            except RelayProtocolError as exc:
                self.get_logger().error(f"rejected invalid OccupancyGrid: {exc}")
                return
            if packet.content_sha256 == self.last_map_checksum:
                return
            self.map_revision = candidate_revision
            self.map_sequence += 1
            self.last_map_checksum = packet.content_sha256
            self.map_worker.submit(packet)
            self.map_queued += 1
            self.get_logger().info(
                f"queued map revision={self.map_revision} "
                f"size={msg.info.width}x{msg.info.height} "
                f"checksum={packet.content_sha256[:12]}"
            )

        def on_pose(self, msg: Odometry) -> None:
            self.pose_received += 1
            now_monotonic = time.monotonic()
            if (
                self.pose_min_period > 0
                and now_monotonic - self.last_pose_send_monotonic < self.pose_min_period
            ):
                return
            tf_parent_frame = None
            tf_child_frame = None
            tf_position = None
            tf_orientation = None
            tf_stamp = None
            if args.pose_source == "tf":
                assert self.tf_buffer is not None
                try:
                    transform = self.tf_buffer.lookup_transform(
                        expected_global_frame,
                        expected_base_frame,
                        Time(),
                    )
                except TransformException as exc:
                    self._warn_frame(
                        "pose_tf",
                        "global pose unavailable: cannot look up "
                        f"{expected_global_frame}<-{expected_base_frame}: {exc}",
                    )
                    return
                tf_parent_frame = str(transform.header.frame_id)
                tf_child_frame = str(transform.child_frame_id)
                tf_position = _point_dict(transform.transform.translation)
                tf_orientation = _quaternion_dict(transform.transform.rotation)
                tf_stamp = _stamp_dict(transform.header.stamp)
            try:
                global_position, global_orientation, global_stamp = (
                    _select_global_pose(
                        pose_source=args.pose_source,
                        expected_global_frame=expected_global_frame,
                        expected_base_frame=expected_base_frame,
                        odom_parent_frame=str(msg.header.frame_id),
                        odom_child_frame=str(msg.child_frame_id),
                        odom_position=_point_dict(msg.pose.pose.position),
                        odom_orientation=_quaternion_dict(msg.pose.pose.orientation),
                        odom_stamp=_stamp_dict(msg.header.stamp),
                        tf_parent_frame=tf_parent_frame,
                        tf_child_frame=tf_child_frame,
                        tf_position=tf_position,
                        tf_orientation=tf_orientation,
                        tf_stamp=tf_stamp,
                    )
                )
            except RelayProtocolError as exc:
                self._warn_frame("pose_contract", f"rejected global pose: {exc}")
                return
            try:
                packet = encode_pose_datagram(
                    session_id=session_id,
                    sequence=self.pose_sequence,
                    source_topic=args.global_odom_topic,
                    source_stamp=global_stamp,
                    frame_id=expected_global_frame,
                    child_frame_id=expected_base_frame,
                    pose={
                        "position": global_position,
                        "orientation": global_orientation,
                        "covariance": list(msg.pose.covariance),
                    },
                    twist={
                        "linear": _point_dict(msg.twist.twist.linear),
                        "angular": _point_dict(msg.twist.twist.angular),
                        "covariance": list(msg.twist.covariance),
                    },
                )
                self.pose_socket.sendto(packet, self.pose_target)
            except (OSError, RelayProtocolError) as exc:
                self.get_logger().warning(f"pose UDP send failed: {exc!r}")
                return
            self.last_pose_send_monotonic = now_monotonic
            self.pose_sequence += 1
            self.pose_sent += 1

        def log_status(self) -> None:
            now = time.time()
            elapsed = max(now - self.last_log_wall, 1.0e-6)
            self.get_logger().info(
                "status "
                f"map_received={self.map_received} map_queued={self.map_queued} "
                f"pose_received={self.pose_received} pose_sent={self.pose_sent} "
                f"recent_pose_send_hz={self.pose_sent / elapsed:.2f}"
            )
            self.pose_sent = 0
            self.last_log_wall = now

        def close(self) -> None:
            self.map_worker.close()
            self.pose_socket.close()

    rclpy.init(args=None)
    node = Sender()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RCLError:
        if rclpy.ok():
            raise
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
