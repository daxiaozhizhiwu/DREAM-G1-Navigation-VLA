#!/usr/bin/env python3
"""Validate and republish the S2 read-only nav-state relay on the GPU.

The receiver belongs in an isolated GPU-side ROS domain.  It accepts packets
only from explicitly allowed peer IPs, locks to one map session, validates map
revision/checksums and UDP pose ordering, and publishes two read-only mirror
topics:

* ``/s2_relay/map``
* ``/s2_relay/global_odom``
* ``/s2_relay/session_state``

It does not publish TF, velocity, navigation goals, or vendor commands.
"""

from __future__ import annotations

import argparse
import collections
import ipaddress
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.s2_relay_protocol import (  # noqa: E402
    DEFAULT_MAX_HEADER_BYTES,
    DEFAULT_MAX_MAP_PAYLOAD_BYTES,
    MapRevisionGuard,
    PoseSequenceGuard,
    RelayProtocolError,
    decode_map_parts,
    decode_pose_datagram,
    encode_map_ack,
    encode_session_state,
    read_framed_packet,
    validate_session_id,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bind",
        default="127.0.0.1",
        help="GPU address to bind. The safe default accepts local tests only.",
    )
    parser.add_argument("--map-port", type=int, default=56012)
    parser.add_argument("--pose-port", type=int, default=56010)
    parser.add_argument(
        "--allowed-peer",
        action="append",
        default=[],
        help=(
            "Allowed laptop IPv4 address. Repeat if needed. "
            "Defaults to 127.0.0.1 and never accepts arbitrary peers."
        ),
    )
    parser.add_argument(
        "--expected-session-id",
        default="",
        help="Optional frozen session id. If omitted, lock to the first valid packet.",
    )
    parser.add_argument("--expected-global-frame", default="map")
    parser.add_argument("--expected-base-frame", default="base_link")
    parser.add_argument("--expected-map-source-topic", default="/s2_lidar_slam/map")
    parser.add_argument(
        "--expected-global-odom-source-topic",
        default="/s2_lidar_slam/odom",
    )
    parser.add_argument("--map-publish-topic", default="/s2_relay/map")
    parser.add_argument(
        "--odom-publish-topic",
        default="/s2_relay/global_odom",
    )
    parser.add_argument(
        "--session-state-publish-topic",
        default="/s2_relay/session_state",
        help="Bounded transient-local JSON manifest for session/revision consumers.",
    )
    parser.add_argument(
        "--timestamp-mode",
        choices=["receipt", "source"],
        default="receipt",
        help=(
            "receipt is robust to the currently incorrect S2 controller clock. "
            "source is allowed only after clock validation."
        ),
    )
    parser.add_argument(
        "--tcp-idle-timeout-sec",
        type=float,
        default=5.0,
        help=(
            "Close and fully resynchronize a map TCP connection after this many "
            "seconds without the next bytes. Partial frames are never resumed."
        ),
    )
    parser.add_argument(
        "--odom-publish-qos",
        choices=["reliable", "best_effort"],
        default="reliable",
        help="RELIABLE is the safe default and also matches best-effort subscribers.",
    )
    parser.add_argument("--max-header-bytes", type=int, default=DEFAULT_MAX_HEADER_BYTES)
    parser.add_argument(
        "--max-map-payload-bytes",
        type=int,
        default=DEFAULT_MAX_MAP_PAYLOAD_BYTES,
    )
    parser.add_argument("--log-every-sec", type=float, default=5.0)
    return parser.parse_args()


def _set_stamp(target: Any, stamp: dict[str, Any]) -> None:
    target.sec = int(stamp.get("sec", 0))
    target.nanosec = int(stamp.get("nanosec", 0))


class SessionLock:
    """Thread-safe first-session lock shared by the TCP and UDP paths."""

    def __init__(self, expected: str | None):
        self._lock = threading.Lock()
        self._session_id = validate_session_id(expected) if expected else None

    @property
    def value(self) -> str | None:
        with self._lock:
            return self._session_id

    def accept(self, session_id: str) -> None:
        normalized = validate_session_id(session_id)
        with self._lock:
            if self._session_id is None:
                self._session_id = normalized
            elif normalized != self._session_id:
                raise RelayProtocolError(
                    f"session mismatch: locked={self._session_id!r}, "
                    f"received={normalized!r}"
                )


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
        from std_msgs.msg import String
    except ImportError as exc:
        raise SystemExit(
            "ROS 2 Humble Python packages are required. Source "
            "/opt/ros/humble/setup.bash before starting the receiver."
        ) from exc

    try:
        bind_address = str(ipaddress.IPv4Address(str(args.bind)))
        allowed_peers = {
            str(ipaddress.IPv4Address(str(peer)))
            for peer in (args.allowed_peer or ["127.0.0.1"])
        }
    except ipaddress.AddressValueError as exc:
        raise SystemExit(
            "--bind and --allowed-peer accept literal IPv4 addresses only"
        ) from exc
    expected_session = (
        validate_session_id(args.expected_session_id)
        if args.expected_session_id
        else None
    )
    expected_global_frame = str(args.expected_global_frame).strip()
    expected_base_frame = str(args.expected_base_frame).strip()
    if not expected_global_frame or not expected_base_frame:
        raise SystemExit("expected frame names must not be empty")
    if args.max_header_bytes < 256 or args.max_map_payload_bytes < 1:
        raise SystemExit("packet size limits are invalid")
    if args.tcp_idle_timeout_sec <= 0:
        raise SystemExit("--tcp-idle-timeout-sec must be positive")
    if not 1 <= int(args.map_port) <= 65535 or not 1 <= int(args.pose_port) <= 65535:
        raise SystemExit("map and pose ports must be in [1, 65535]")

    map_qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    pose_qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=20,
        reliability=(
            ReliabilityPolicy.RELIABLE
            if args.odom_publish_qos == "reliable"
            else ReliabilityPolicy.BEST_EFFORT
        ),
        durability=DurabilityPolicy.VOLATILE,
    )
    state_qos = QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )

    class Receiver(Node):
        def __init__(self) -> None:
            super().__init__("s2_nav_state_relay_receiver")
            self.map_publisher = self.create_publisher(
                OccupancyGrid,
                args.map_publish_topic,
                map_qos,
            )
            self.pose_publisher = self.create_publisher(
                Odometry,
                args.odom_publish_topic,
                pose_qos,
            )
            self.session_state_publisher = self.create_publisher(
                String,
                args.session_state_publish_topic,
                state_qos,
            )
            self.session_lock = SessionLock(expected_session)
            self.map_guard = MapRevisionGuard(expected_session)
            self.pose_guard = PoseSequenceGuard(expected_session)
            self.guard_lock = threading.Lock()
            self.map_queue: collections.deque[Any] = collections.deque(maxlen=1)
            self.map_queue_lock = threading.Lock()
            self.stop_event = threading.Event()
            self.counts = {
                "map_accepted": 0,
                "map_duplicate": 0,
                "map_rejected": 0,
                "map_published": 0,
                "pose_accepted": 0,
                "pose_stale": 0,
                "pose_rejected": 0,
                "pose_published": 0,
                "peer_rejected": 0,
            }
            self.count_lock = threading.Lock()
            self.tcp_server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.tcp_server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.tcp_server.bind((bind_address, int(args.map_port)))
            self.tcp_server.listen(2)
            self.tcp_server.settimeout(0.5)
            self.udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.udp_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.udp_socket.bind((bind_address, int(args.pose_port)))
            self.udp_socket.setblocking(False)
            self.map_thread = threading.Thread(
                target=self._map_server_loop,
                name="s2_nav_map_tcp_receiver",
                daemon=True,
            )
            self.map_thread.start()
            self.last_log_wall = time.time()
            self.last_pose_sequence: int | None = None
            self.last_pose_latency_sec: float | None = None
            self.status_sequence = 0
            self.last_published_map_revision = 0
            self.last_published_map_checksum = ""
            self.create_timer(0.01, self._poll_udp)
            self.create_timer(0.02, self._publish_maps)
            self.create_timer(max(0.5, float(args.log_every_sec)), self._log_status)
            self.get_logger().info(
                "read-only receiver active: "
                f"tcp://{bind_address}:{args.map_port} -> {args.map_publish_topic}; "
                f"udp://{bind_address}:{args.pose_port} -> {args.odom_publish_topic}; "
                f"manifest={args.session_state_publish_topic}; "
                f"allowed_peers={sorted(allowed_peers)} "
                f"session={expected_session or 'lock-on-first-valid-packet'}"
            )

        def _increment(self, name: str) -> None:
            with self.count_lock:
                self.counts[name] += 1

        def _peer_allowed(self, address: str) -> bool:
            allowed = address in allowed_peers
            if not allowed:
                self._increment("peer_rejected")
            return allowed

        def _map_server_loop(self) -> None:
            server = self.tcp_server
            try:
                while not self.stop_event.is_set():
                    try:
                        connection, peer = server.accept()
                    except socket.timeout:
                        continue
                    except OSError:
                        if self.stop_event.is_set():
                            break
                        raise
                    if not self._peer_allowed(str(peer[0])):
                        self.get_logger().warning(
                            f"rejected map TCP peer {peer[0]}:{peer[1]}"
                        )
                        connection.close()
                        continue
                    connection.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                    for option_name, option_value in (
                        ("TCP_KEEPIDLE", 10),
                        ("TCP_KEEPINTVL", 3),
                        ("TCP_KEEPCNT", 3),
                    ):
                        option = getattr(socket, option_name, None)
                        if option is not None:
                            connection.setsockopt(
                                socket.IPPROTO_TCP,
                                option,
                                option_value,
                            )
                    connection.settimeout(
                        max(0.1, float(args.tcp_idle_timeout_sec))
                    )
                    self.get_logger().info(
                        f"accepted map TCP peer {peer[0]}:{peer[1]}"
                    )
                    try:
                        self._map_connection_loop(connection)
                    except (
                        ConnectionError,
                        OSError,
                        RelayProtocolError,
                    ) as exc:
                        if not self.stop_event.is_set():
                            if isinstance(exc, (socket.timeout, ConnectionError)):
                                self.get_logger().info(
                                    "map TCP peer disconnected or reached the "
                                    f"idle deadline; next map will reconnect: {exc!r}"
                                )
                            else:
                                self.get_logger().warning(
                                    f"map TCP connection ended: {exc!r}"
                                )
                    finally:
                        try:
                            connection.close()
                        except OSError:
                            pass
            finally:
                try:
                    server.close()
                except OSError:
                    pass

        def _map_connection_loop(self, connection: socket.socket) -> None:
            while not self.stop_event.is_set():
                # A timeout may occur after _recv_exact has consumed only part
                # of a prefix/header/payload. Never reuse that byte stream:
                # let the timeout escape, close this connection, and require
                # the sender to reconnect and retransmit the complete frame.
                header, payload = read_framed_packet(
                    connection,
                    max_header_bytes=int(args.max_header_bytes),
                    max_payload_bytes=int(args.max_map_payload_bytes),
                )
                packet = decode_map_parts(header, payload)
                ack_status = "rejected"
                ack_message = ""
                try:
                    if packet.header.get("source_topic") != args.expected_map_source_topic:
                        raise RelayProtocolError(
                            "map source topic mismatch: "
                            f"{packet.header.get('source_topic')!r}"
                        )
                    if packet.header.get("frame_id") != expected_global_frame:
                        raise RelayProtocolError(
                            f"map frame mismatch: {packet.header.get('frame_id')!r}"
                        )
                    self.session_lock.accept(packet.session_id)
                    with self.guard_lock:
                        ack_status = self.map_guard.accept(packet)
                    if ack_status == "accepted":
                        with self.map_queue_lock:
                            self.map_queue.append(packet)
                        self._increment("map_accepted")
                    else:
                        self._increment("map_duplicate")
                except RelayProtocolError as exc:
                    ack_message = str(exc)
                    self._increment("map_rejected")
                    connection.sendall(
                        encode_map_ack(
                            session_id=packet.session_id,
                            revision=packet.revision,
                            content_sha256=packet.content_sha256,
                            status="rejected",
                            message=ack_message,
                        )
                    )
                    raise
                connection.sendall(
                    encode_map_ack(
                        session_id=packet.session_id,
                        revision=packet.revision,
                        content_sha256=packet.content_sha256,
                        status=ack_status,
                    )
                )

        def _poll_udp(self) -> None:
            for _ in range(100):
                try:
                    data, peer = self.udp_socket.recvfrom(65535)
                except BlockingIOError:
                    break
                except OSError:
                    if self.stop_event.is_set():
                        return
                    raise
                if not self._peer_allowed(str(peer[0])):
                    continue
                try:
                    packet = decode_pose_datagram(data)
                    if (
                        packet.get("source_topic")
                        != args.expected_global_odom_source_topic
                    ):
                        raise RelayProtocolError(
                            "pose source topic mismatch: "
                            f"{packet.get('source_topic')!r}"
                        )
                    if packet.get("frame_id") != expected_global_frame:
                        raise RelayProtocolError(
                            f"pose frame mismatch: {packet.get('frame_id')!r}"
                        )
                    if packet.get("child_frame_id") != expected_base_frame:
                        raise RelayProtocolError(
                            "pose child frame mismatch: "
                            f"{packet.get('child_frame_id')!r}"
                        )
                    self.session_lock.accept(str(packet["session_id"]))
                    with self.guard_lock:
                        status = self.pose_guard.accept(packet)
                    if status != "accepted":
                        self._increment("pose_stale")
                        continue
                except RelayProtocolError as exc:
                    self._increment("pose_rejected")
                    self.get_logger().warning(f"rejected pose datagram: {exc}")
                    continue
                self._publish_pose(packet)
                self._increment("pose_accepted")

        def _message_stamp(self, source: dict[str, Any]) -> Any:
            if args.timestamp_mode == "source":
                stamp = type(self.get_clock().now().to_msg())()
                _set_stamp(stamp, source)
                return stamp
            return self.get_clock().now().to_msg()

        def _publish_pose(self, packet: dict[str, Any]) -> None:
            msg = Odometry()
            msg.header.stamp = self._message_stamp(packet["source_stamp"])
            msg.header.frame_id = str(packet["frame_id"])
            msg.child_frame_id = str(packet["child_frame_id"])
            position = packet["pose"]["position"]
            orientation = packet["pose"]["orientation"]
            msg.pose.pose.position.x = float(position["x"])
            msg.pose.pose.position.y = float(position["y"])
            msg.pose.pose.position.z = float(position["z"])
            msg.pose.pose.orientation.x = float(orientation["x"])
            msg.pose.pose.orientation.y = float(orientation["y"])
            msg.pose.pose.orientation.z = float(orientation["z"])
            msg.pose.pose.orientation.w = float(orientation["w"])
            msg.pose.covariance = [
                float(value) for value in packet["pose"]["covariance"]
            ]
            linear = packet["twist"]["linear"]
            angular = packet["twist"]["angular"]
            msg.twist.twist.linear.x = float(linear["x"])
            msg.twist.twist.linear.y = float(linear["y"])
            msg.twist.twist.linear.z = float(linear["z"])
            msg.twist.twist.angular.x = float(angular["x"])
            msg.twist.twist.angular.y = float(angular["y"])
            msg.twist.twist.angular.z = float(angular["z"])
            msg.twist.covariance = [
                float(value) for value in packet["twist"]["covariance"]
            ]
            self.pose_publisher.publish(msg)
            self._increment("pose_published")
            self.last_pose_sequence = int(packet["sequence"])
            self.last_pose_latency_sec = (
                time.time() - float(packet["sent_wall_time"])
            )
            self._publish_session_state()

        def _publish_maps(self) -> None:
            packet = None
            with self.map_queue_lock:
                if self.map_queue:
                    packet = self.map_queue.pop()
                    self.map_queue.clear()
            if packet is None:
                return
            msg = OccupancyGrid()
            msg.header.stamp = self._message_stamp(packet.header["source_stamp"])
            msg.header.frame_id = str(packet.header["frame_id"])
            map_load_time = (
                packet.header["map_load_time"]
                if args.timestamp_mode == "source"
                else {
                    "sec": int(msg.header.stamp.sec),
                    "nanosec": int(msg.header.stamp.nanosec),
                }
            )
            _set_stamp(msg.info.map_load_time, map_load_time)
            msg.info.resolution = float(packet.header["resolution"])
            msg.info.width = int(packet.header["width"])
            msg.info.height = int(packet.header["height"])
            origin = packet.header["origin"]
            msg.info.origin.position.x = float(origin["position"]["x"])
            msg.info.origin.position.y = float(origin["position"]["y"])
            msg.info.origin.position.z = float(origin["position"]["z"])
            msg.info.origin.orientation.x = float(origin["orientation"]["x"])
            msg.info.origin.orientation.y = float(origin["orientation"]["y"])
            msg.info.origin.orientation.z = float(origin["orientation"]["z"])
            msg.info.origin.orientation.w = float(origin["orientation"]["w"])
            msg.data = list(packet.occupancy)
            self.map_publisher.publish(msg)
            self._increment("map_published")
            self.last_published_map_revision = int(packet.revision)
            self.last_published_map_checksum = str(packet.content_sha256)
            self._publish_session_state()
            self.get_logger().info(
                f"published map session={packet.session_id} "
                f"revision={packet.revision} "
                f"checksum={packet.content_sha256[:12]}"
            )

        def _publish_session_state(self) -> None:
            session_id = self.session_lock.value
            if session_id is None:
                return
            try:
                encoded = encode_session_state(
                    session_id=session_id,
                    status_sequence=self.status_sequence,
                    map_revision=self.last_published_map_revision,
                    map_content_sha256=self.last_published_map_checksum,
                    last_pose_sequence=self.last_pose_sequence,
                    map_source_topic=args.expected_map_source_topic,
                    global_odom_source_topic=(
                        args.expected_global_odom_source_topic
                    ),
                    global_frame=expected_global_frame,
                    base_frame=expected_base_frame,
                )
            except RelayProtocolError as exc:
                self.get_logger().error(
                    f"internal session-state encoding failure: {exc}"
                )
                return
            msg = String()
            msg.data = encoded
            self.session_state_publisher.publish(msg)
            self.status_sequence += 1

        def _log_status(self) -> None:
            with self.count_lock:
                counts = dict(self.counts)
            self.get_logger().info(
                "status "
                f"session={self.session_lock.value} counts={counts} "
                f"last_pose_sequence={self.last_pose_sequence} "
                f"last_pose_latency_sec={self.last_pose_latency_sec}"
            )

        def close(self) -> None:
            self.stop_event.set()
            try:
                self.udp_socket.close()
            except OSError:
                pass
            try:
                self.tcp_server.close()
            except OSError:
                pass
            if self.map_thread.is_alive():
                self.map_thread.join(
                    timeout=max(2.0, float(args.tcp_idle_timeout_sec) + 0.5)
                )

    rclpy.init(args=None)
    node = Receiver()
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
