#!/usr/bin/env python3
"""Strict S2 camera TCP receiver and isolated ROS-domain publisher.

Run on the DREAM GPU host in ROS domain 44.  Only the configured laptop Wi-Fi
address may connect.  The receiver validates framing, checksums, session,
sequence, shape, calibration, audit provenance, and decoded sparse-depth
statistics before publishing the frozen ``/s2_relay`` camera topics.

There is no control server and no action, service, command, odometry, map, or
TF interface in this process.
"""

from __future__ import annotations

import argparse
import json
import queue
import socket
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.s2_camera_tcp_config import (  # noqa: E402
    S2CameraTcpConfig,
    frozen_camera_info,
    load_s2_camera_tcp_config,
)
from dream.s2_camera_tcp_protocol import (  # noqa: E402
    CameraProtocolError,
    CameraSequenceGuard,
    DecodedCameraPacket,
    configure_tcp_keepalive,
    decode_depth_png_m,
    decode_jpeg_rgb,
    normalize_nav_context,
    read_camera_packet,
    validate_nav_context_against_session_state,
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
        "--expected-session-id",
        default="",
        help="Optional camera session pin. Without it, the first valid session is pinned.",
    )
    parser.add_argument(
        "--audit-jsonl",
        default="",
        help="Optional receiver-side append-only audit of accepted packets.",
    )
    parser.add_argument(
        "--nav-state-history-size",
        type=int,
        default=32,
        help=(
            "Retain this many acknowledged map revisions from one navigation "
            "session so an in-flight camera packet can bind to its exact "
            "historical revision. Must be in [2, 256]."
        ),
    )
    return parser.parse_args()


class NavSessionStateHistory:
    """Bounded exact map-binding history for one navigation session.

    The history addresses only transport reordering: a camera packet may be
    captured against revision N while revision N+1 reaches the GPU first.  It
    never permits cross-session matching, revision/checksum substitution,
    frame aliases, or a relaxed capture/pose time delta.
    """

    def __init__(self, max_entries: int = 32) -> None:
        if isinstance(max_entries, bool) or not 2 <= int(max_entries) <= 256:
            raise ValueError("nav state history size must be in [2, 256]")
        self.max_entries = int(max_entries)
        self._session_id: str | None = None
        self._states: dict[int, dict[str, Any]] = {}

    @staticmethod
    def _state_binding(state: dict[str, Any]) -> tuple[str, int, str, str, str]:
        return (
            str(state["session_id"]),
            int(state["map_revision"]),
            str(state["map_content_sha256"]).lower(),
            str(state["global_frame"]),
            str(state["base_frame"]),
        )

    @staticmethod
    def _context_binding(
        context: dict[str, Any],
    ) -> tuple[str, int, str, str, str]:
        return (
            str(context["nav_session_id"]),
            int(context["map_revision"]),
            str(context["map_content_sha256"]).lower(),
            str(context["global_frame"]),
            str(context["base_frame"]),
        )

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def revisions(self) -> tuple[int, ...]:
        return tuple(sorted(self._states))

    @property
    def latest_revision(self) -> int | None:
        return max(self._states) if self._states else None

    def __len__(self) -> int:
        return len(self._states)

    def add(self, state: dict[str, Any]) -> bool:
        """Retain a decoded session state; return whether the session changed."""

        binding = self._state_binding(state)
        session_id, revision, checksum, global_frame, base_frame = binding
        if revision < 1 or not checksum or not global_frame or not base_frame:
            raise RelayProtocolError("nav session has no materialized map")

        session_changed = self._session_id not in (None, session_id)
        if self._session_id is None or session_changed:
            self._session_id = session_id
            self._states.clear()

        existing = self._states.get(revision)
        if existing is not None:
            if self._state_binding(existing) != binding:
                raise RelayProtocolError(
                    "same nav session/revision changed checksum or frame binding"
                )
            self._states[revision] = dict(state)
            return session_changed

        latest = self.latest_revision
        if latest is not None and revision < latest:
            raise RelayProtocolError(
                "nav session state revision is stale and no longer retained"
            )
        self._states[revision] = dict(state)
        while len(self._states) > self.max_entries:
            self._states.pop(min(self._states))
        return session_changed

    def validate_capture(
        self,
        nav_context: Any,
        *,
        max_pose_capture_delta_sec: float,
    ) -> tuple[dict[str, Any], dict[str, Any], bool]:
        """Return exact state, normalized context, and historical-match flag."""

        context = normalize_nav_context(nav_context)
        if self._session_id is None or not self._states:
            raise CameraProtocolError("nav session state history is unavailable")
        if context["nav_session_id"] != self._session_id:
            raise CameraProtocolError(
                "camera nav session does not match retained nav session"
            )
        revision = int(context["map_revision"])
        state = self._states.get(revision)
        if state is None:
            raise CameraProtocolError(
                "camera map revision is not retained in nav state history"
            )
        if self._context_binding(context) != self._state_binding(state):
            raise CameraProtocolError(
                "camera checksum or frame binding does not match retained map revision"
            )
        validated = validate_nav_context_against_session_state(
            context,
            state,
            max_pose_capture_delta_sec=max_pose_capture_delta_sec,
        )
        latest = self.latest_revision
        return state, validated, bool(latest is not None and revision < latest)


@dataclass(frozen=True)
class AcceptedCapture:
    packet: DecodedCameraPacket
    rgb: np.ndarray
    depth_m: np.ndarray
    peer_ip: str
    received_wall_time: float


def validate_camera_info_against_config(
    header_info: dict[str, Any],
    config: S2CameraTcpConfig,
) -> None:
    expected = frozen_camera_info(config)
    if (
        int(header_info["width"]) != expected["width"]
        or int(header_info["height"]) != expected["height"]
        or str(header_info["distortion_model"]) != expected["distortion_model"]
    ):
        raise CameraProtocolError("CameraInfo identity differs from local contract")
    for field in ("d", "k", "r", "p"):
        received = np.asarray(header_info[field], dtype=np.float64)
        reference = np.asarray(expected[field], dtype=np.float64)
        if received.shape != reference.shape or not np.allclose(
            received,
            reference,
            rtol=0.0,
            atol=1.0e-12,
        ):
            raise CameraProtocolError(
                f"CameraInfo {field} differs from local calibration"
            )


def decode_and_validate_capture(
    packet: DecodedCameraPacket,
    *,
    config: S2CameraTcpConfig,
    peer_ip: str,
    received_wall_time: float,
) -> AcceptedCapture:
    header = packet.header
    validate_camera_info_against_config(header["camera_info"], config)
    rgb = decode_jpeg_rgb(
        packet.rgb_jpeg,
        expected_shape=(config.height, config.width),
    )
    depth_m = decode_depth_png_m(
        packet.depth_png,
        expected_shape=(config.height, config.width),
    )
    if np.isinf(depth_m).any():
        raise CameraProtocolError("decoded depth contains infinity")
    finite = np.isfinite(depth_m)
    observed = int(np.count_nonzero(finite))
    expected_observed = int(header["audit"]["depth"]["observed_pixels"])
    if observed != expected_observed:
        raise CameraProtocolError(
            "decoded nonzero depth count differs from source projection audit"
        )
    if observed < 1:
        raise CameraProtocolError("camera packet has no observed sparse depth")
    observed_depth = depth_m[finite]
    tolerance = 0.00051
    if (
        float(observed_depth.min()) < config.min_depth_m - tolerance
        or float(observed_depth.max()) > config.max_depth_m + tolerance
    ):
        raise CameraProtocolError("decoded depth lies outside frozen metric range")
    if not np.isnan(depth_m[~finite]).all():
        raise CameraProtocolError("invalid sparse depth was not restored to NaN")
    return AcceptedCapture(
        packet=packet,
        rgb=rgb,
        depth_m=depth_m,
        peer_ip=str(peer_ip),
        received_wall_time=float(received_wall_time),
    )


class CameraTcpServer:
    """Allowed-peer server; every framing timeout terminates that connection."""

    def __init__(
        self,
        config: S2CameraTcpConfig,
        *,
        expected_session_id: str | None,
        log: Any,
    ) -> None:
        self.config = config
        self.log = log
        self.guard = CameraSequenceGuard(expected_session_id)
        self.accepted: queue.Queue[AcceptedCapture] = queue.Queue(maxsize=8)
        self.stop_event = threading.Event()
        self.server: socket.socket | None = None
        self.connection: socket.socket | None = None
        self.thread = threading.Thread(
            target=self._run,
            name="s2_camera_tcp_receiver",
            daemon=True,
        )
        self.accepted_count = 0
        self.rejected_count = 0
        self.peer_rejected_count = 0
        self.queue_replaced_count = 0

    def start(self) -> None:
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((self.config.bind_host, self.config.port))
        server.listen(2)
        server.settimeout(0.5)
        self.server = server
        self.log.info(
            f"camera TCP listening on {self.config.bind_host}:{self.config.port}; "
            f"allowed peer={self.config.allowed_peer_ip}"
        )
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        for sock in (self.connection, self.server):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        self.thread.join(timeout=2.0)

    def _submit(self, capture: AcceptedCapture) -> None:
        while True:
            try:
                self.accepted.put_nowait(capture)
                return
            except queue.Full:
                try:
                    self.accepted.get_nowait()
                    self.queue_replaced_count += 1
                except queue.Empty:
                    pass

    def _serve_connection(self, connection: socket.socket, peer_ip: str) -> None:
        self.connection = connection
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        configure_tcp_keepalive(
            connection,
            idle_sec=self.config.keepalive_idle_sec,
            interval_sec=self.config.keepalive_interval_sec,
            count=self.config.keepalive_count,
        )
        while not self.stop_event.is_set():
            packet = read_camera_packet(
                connection,
                idle_timeout_sec=self.config.idle_timeout_sec,
                partial_timeout_sec=self.config.partial_frame_timeout_sec,
                expected_calibration_sha256=self.config.calibration_sha256,
                expected_width=self.config.width,
                expected_height=self.config.height,
                max_header_bytes=self.config.max_header_bytes,
                max_payload_bytes=self.config.max_payload_bytes,
            )
            capture = decode_and_validate_capture(
                packet,
                config=self.config,
                peer_ip=peer_ip,
                received_wall_time=time.time(),
            )
            self.guard.accept(packet)
            self._submit(capture)
            self.accepted_count += 1

    def _run(self) -> None:
        server = self.server
        if server is None:
            return
        try:
            while not self.stop_event.is_set():
                try:
                    connection, address = server.accept()
                except socket.timeout:
                    continue
                except OSError:
                    if self.stop_event.is_set():
                        return
                    raise
                peer_ip = str(address[0])
                if peer_ip != self.config.allowed_peer_ip:
                    self.peer_rejected_count += 1
                    self.log.warning(f"rejected camera TCP peer {peer_ip}")
                    connection.close()
                    continue
                self.log.info(f"accepted camera TCP peer {peer_ip}")
                try:
                    self._serve_connection(connection, peer_ip)
                except (
                    CameraProtocolError,
                    ConnectionError,
                    OSError,
                ) as error:
                    if not self.stop_event.is_set():
                        self.rejected_count += 1
                        self.log.warning(
                            "camera TCP connection discarded after invalid, "
                            f"partial, idle, or closed frame: {error}"
                        )
                finally:
                    self.connection = None
                    connection.close()
        finally:
            self.server = None
            server.close()


def main() -> None:
    args = parse_args()
    if not 2 <= int(args.nav_state_history_size) <= 256:
        raise SystemExit("--nav-state-history-size must be in [2, 256]")
    config = load_s2_camera_tcp_config(Path(args.config))
    audit_jsonl = (
        Path(args.audit_jsonl).expanduser().resolve()
        if args.audit_jsonl
        else None
    )
    if audit_jsonl is not None:
        audit_jsonl.parent.mkdir(parents=True, exist_ok=True)

    import rclpy
    from builtin_interfaces.msg import Time
    from nav_msgs.msg import Odometry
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
        depth=10,
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
    )

    class S2CameraTcpReceiverNode(Node):
        def __init__(self) -> None:
            super().__init__("s2_camera_tcp_receiver")
            expected_session = str(args.expected_session_id).strip() or None
            self.server = CameraTcpServer(
                config,
                expected_session_id=expected_session,
                log=self.get_logger(),
            )
            self.rgb_publisher = self.create_publisher(
                Image,
                config.output_topics["rgb"],
                sensor_qos,
            )
            self.depth_publisher = self.create_publisher(
                Image,
                config.output_topics["depth"],
                sensor_qos,
            )
            self.info_publisher = self.create_publisher(
                CameraInfo,
                config.output_topics["camera_info"],
                sensor_qos,
            )
            self.audit_publisher = self.create_publisher(
                String,
                config.output_topics["pair_audit"],
                sensor_qos,
            )
            self.capture_odom_publisher = self.create_publisher(
                Odometry,
                config.output_topics["capture_odom"],
                sensor_qos,
            )
            session_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            self.nav_session_history = NavSessionStateHistory(
                int(args.nav_state_history_size)
            )
            self.create_subscription(
                String,
                config.nav_receiver_session_state_topic,
                self.on_nav_session_state,
                session_qos,
            )
            self.published = 0
            self.binding_rejected = 0
            self.historical_binding_matches = 0
            self.server.start()
            self.create_timer(0.01, self.publish_pending)
            self.create_timer(5.0, self.log_status)

        @staticmethod
        def stamp_from_header(header: dict[str, Any]) -> Time:
            stamp = header["capture_stamp"]
            return Time(sec=int(stamp["sec"]), nanosec=int(stamp["nanosec"]))

        @staticmethod
        def image_message(
            array: np.ndarray,
            *,
            stamp: Time,
            encoding: str,
        ) -> Image:
            image = np.ascontiguousarray(array)
            output = Image()
            output.header.stamp = stamp
            output.header.frame_id = config.frame_id
            output.height = int(image.shape[0])
            output.width = int(image.shape[1])
            output.encoding = str(encoding)
            output.is_bigendian = False
            output.step = int(image.strides[0])
            output.data = image.tobytes()
            return output

        @staticmethod
        def camera_info_message(header: dict[str, Any], stamp: Time) -> CameraInfo:
            source = header["camera_info"]
            output = CameraInfo()
            output.header.stamp = stamp
            output.header.frame_id = config.frame_id
            output.height = int(source["height"])
            output.width = int(source["width"])
            output.distortion_model = str(source["distortion_model"])
            output.d = [float(value) for value in source["d"]]
            output.k = [float(value) for value in source["k"]]
            output.r = [float(value) for value in source["r"]]
            output.p = [float(value) for value in source["p"]]
            return output

        @staticmethod
        def capture_odom_message(
            nav_context: dict[str, Any],
            stamp: Time,
        ) -> Odometry:
            pose = nav_context["pose"]
            output = Odometry()
            output.header.stamp = stamp
            output.header.frame_id = str(nav_context["global_frame"])
            output.child_frame_id = str(nav_context["base_frame"])
            output.pose.pose.position.x = float(pose["position"]["x"])
            output.pose.pose.position.y = float(pose["position"]["y"])
            output.pose.pose.position.z = float(pose["position"]["z"])
            output.pose.pose.orientation.x = float(pose["orientation"]["x"])
            output.pose.pose.orientation.y = float(pose["orientation"]["y"])
            output.pose.pose.orientation.z = float(pose["orientation"]["z"])
            output.pose.pose.orientation.w = float(pose["orientation"]["w"])
            # TF provides no covariance or twist.  ROS convention: first
            # covariance entry -1 marks the corresponding estimate unknown.
            output.pose.covariance[0] = -1.0
            output.twist.covariance[0] = -1.0
            return output

        def on_nav_session_state(self, message: String) -> None:
            try:
                state = decode_session_state(message.data)
                if int(state["map_revision"]) < 1:
                    raise RelayProtocolError("nav session has no materialized map")
                session_changed = self.nav_session_history.add(state)
                if session_changed:
                    self.get_logger().warning(
                        "nav session changed; cleared retained map revision history"
                    )
            except (KeyError, TypeError, ValueError, RelayProtocolError) as error:
                self.get_logger().error(
                    f"rejected invalid nav session state: {error}"
                )

        def publish_pending(self) -> None:
            for _ in range(4):
                try:
                    capture = self.server.accepted.get_nowait()
                except queue.Empty:
                    return
                header = capture.packet.header
                if not self.nav_session_history:
                    self.binding_rejected += 1
                    self.get_logger().warning(
                        "camera capture withheld: nav session state history unavailable"
                    )
                    continue
                try:
                    matched_state, nav_context, historical_match = (
                        self.nav_session_history.validate_capture(
                            header.get("nav_context"),
                            max_pose_capture_delta_sec=(
                                config.max_pose_capture_delta_sec
                            ),
                        )
                    )
                except CameraProtocolError as error:
                    self.binding_rejected += 1
                    self.get_logger().warning(
                        f"camera capture withheld by nav binding: {error}"
                    )
                    continue
                if historical_match:
                    self.historical_binding_matches += 1
                stamp = self.stamp_from_header(header)
                self.rgb_publisher.publish(
                    self.image_message(
                        capture.rgb,
                        stamp=stamp,
                        encoding="rgb8",
                    )
                )
                self.depth_publisher.publish(
                    self.image_message(
                        capture.depth_m.astype("<f4", copy=False),
                        stamp=stamp,
                        encoding="32FC1",
                    )
                )
                self.info_publisher.publish(
                    self.camera_info_message(header, stamp)
                )
                self.capture_odom_publisher.publish(
                    self.capture_odom_message(nav_context, stamp)
                )
                audit = dict(header["audit"])
                audit["nav_context"] = nav_context
                audit["transport_receiver"] = {
                    "session_id": str(header["session_id"]),
                    "sequence": int(header["sequence"]),
                    "peer_ip": capture.peer_ip,
                    "received_wall_time": capture.received_wall_time,
                    "wire_rgb_encoding": str(header["rgb_encoding"]),
                    "wire_depth_encoding": str(header["depth_encoding"]),
                    "published_rgb_encoding": "rgb8",
                    "published_depth_encoding": "32FC1",
                    "published_invalid_depth": "nan",
                    "matched_nav_session_id": str(
                        matched_state["session_id"]
                    ),
                    "matched_map_revision": int(
                        matched_state["map_revision"]
                    ),
                    "latest_retained_map_revision": int(
                        self.nav_session_history.latest_revision
                    ),
                    "historical_map_binding_used": bool(historical_match),
                }
                serialized = json.dumps(
                    audit,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                self.audit_publisher.publish(String(data=serialized))
                if audit_jsonl is not None:
                    with audit_jsonl.open("a", encoding="utf-8") as handle:
                        handle.write(serialized + "\n")
                self.published += 1

        def log_status(self) -> None:
            self.get_logger().info(
                "camera receiver "
                f"accepted={self.server.accepted_count} published={self.published} "
                f"connection_drops={self.server.rejected_count} "
                f"peer_rejected={self.server.peer_rejected_count} "
                f"nav_binding_rejected={self.binding_rejected} "
                f"historical_binding_matches={self.historical_binding_matches} "
                f"nav_history_entries={len(self.nav_session_history)} "
                f"nav_history_revisions={self.nav_session_history.revisions} "
                f"queue_replaced={self.server.queue_replaced_count} "
                f"session={self.server.guard.active_session_id or 'unbound'}"
            )

        def close(self) -> None:
            self.server.stop()

    rclpy.init()
    node = S2CameraTcpReceiverNode()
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
