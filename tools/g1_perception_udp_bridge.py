#!/usr/bin/env python3
"""Latest-only ROS 2 perception transport for Wi-Fi networks without DDS multicast.

The NX sender subscribes to the already validated compact navigation topics and
sends four independent compressed UDP streams.  The DREAM receiver accepts only
the configured NX address, rejects corrupt/out-of-order packets, and republishes
the original topic names locally.  It never publishes commands or robot actions.
"""

from __future__ import annotations

import argparse
import ipaddress
import socket
import struct
import threading
import time
import zlib
from dataclasses import dataclass
from typing import Any


MAGIC = b"G1PB"
VERSION = 1
HEADER = struct.Struct("!4sBBQII")
MAX_DATAGRAM = 65_000


@dataclass(frozen=True)
class Channel:
    channel_id: int
    name: str
    topic: str
    port_offset: int
    type_name: str
    reliable: bool
    transient_local: bool = False


CHANNELS = (
    Channel(1, "odom", "/localization/odom_nav", 0, "nav_msgs/msg/Odometry", True),
    Channel(2, "body", "/cloud_registered_body_nav", 1, "sensor_msgs/msg/PointCloud2", False),
    Channel(3, "world", "/cloud_registered_world_nav", 2, "sensor_msgs/msg/PointCloud2", False),
    Channel(4, "map", "/g1_lidar_slam/map_nav", 3, "nav_msgs/msg/OccupancyGrid", True, True),
)
CHANNEL_BY_ID = {channel.channel_id: channel for channel in CHANNELS}


def encode_packet(channel_id: int, sequence: int, serialized: bytes) -> bytes:
    if channel_id not in CHANNEL_BY_ID:
        raise ValueError("unknown channel")
    raw = bytes(serialized)
    compressed = zlib.compress(raw, level=1)
    header = HEADER.pack(
        MAGIC,
        VERSION,
        int(channel_id),
        int(sequence),
        len(raw),
        zlib.crc32(compressed) & 0xFFFFFFFF,
    )
    packet = header + compressed
    if len(packet) > MAX_DATAGRAM:
        raise ValueError(f"compressed packet is too large: {len(packet)} bytes")
    return packet


def decode_packet(packet: bytes, *, expected_channel: int | None = None) -> tuple[int, int, bytes]:
    if len(packet) < HEADER.size:
        raise ValueError("truncated packet")
    magic, version, channel_id, sequence, raw_size, checksum = HEADER.unpack_from(packet)
    if magic != MAGIC or version != VERSION or channel_id not in CHANNEL_BY_ID:
        raise ValueError("invalid bridge header")
    if expected_channel is not None and channel_id != expected_channel:
        raise ValueError("packet arrived on the wrong channel port")
    compressed = packet[HEADER.size:]
    if (zlib.crc32(compressed) & 0xFFFFFFFF) != checksum:
        raise ValueError("compressed payload checksum mismatch")
    raw = zlib.decompress(compressed)
    if len(raw) != raw_size:
        raise ValueError("uncompressed payload size mismatch")
    return channel_id, sequence, raw


def _message_types() -> dict[int, type[Any]]:
    from nav_msgs.msg import OccupancyGrid, Odometry
    from sensor_msgs.msg import PointCloud2

    return {1: Odometry, 2: PointCloud2, 3: PointCloud2, 4: OccupancyGrid}


def _qos(channel: Channel, *, publisher: bool):
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    # A BEST_EFFORT subscriber accepts both reliable and best-effort upstream
    # writers.  Local receiver publishers restore the reviewed topic QoS.
    reliable = channel.reliable if publisher else False
    transient = channel.transient_local if publisher else False
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=1,
        reliability=(ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT),
        durability=(DurabilityPolicy.TRANSIENT_LOCAL if transient else DurabilityPolicy.VOLATILE),
    )


class LatestDatagramWorker:
    def __init__(self, channel: Channel, target: tuple[str, int], log: Any) -> None:
        self.channel = channel
        self.target = target
        self.log = log
        self.condition = threading.Condition()
        self.latest: tuple[int, bytes, float] | None = None
        self.stopped = False
        self.sent = 0
        self.dropped = 0
        self.thread = threading.Thread(target=self._run, name=f"g1_udp_{channel.name}", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def submit(self, sequence: int, serialized: bytes) -> None:
        with self.condition:
            if self.latest is not None:
                self.dropped += 1
            self.latest = (sequence, serialized, time.monotonic())
            self.condition.notify()

    def _run(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 262_144)
        # Put safety-critical odometry in the Wi-Fi voice queue.  Large cloud
        # datagrams remain background traffic so they cannot sit in front of
        # the 10 Hz odometry stream on the NX mac80211 queues.
        traffic_class = {
            "odom": (0xB8, 6),   # DSCP EF / highest unprivileged socket priority
            "map": (0x48, 4),    # AF21
            "body": (0x20, 1),   # CS1 / background
            "world": (0x20, 1),
        }
        tos, priority = traffic_class[self.channel.name]
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, tos)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_PRIORITY, priority)
        sock.settimeout(0.10)
        try:
            while True:
                with self.condition:
                    while self.latest is None and not self.stopped:
                        self.condition.wait(timeout=0.25)
                    if self.stopped:
                        return
                    current = self.latest
                    self.latest = None
                assert current is not None
                try:
                    sequence, serialized, queued = current
                    if self.channel.name != "map" and time.monotonic() - queued > .15:
                        self.dropped += 1
                        continue
                    packet = encode_packet(self.channel.channel_id, sequence, serialized)
                    if self.channel.name != "map" and time.monotonic() - queued > .15:
                        self.dropped += 1
                        continue
                    sock.sendto(packet, self.target)
                    self.sent += 1
                except (OSError, ValueError) as exc:
                    self.dropped += 1
                    self.log.warning(f"{self.channel.name} UDP sample dropped: {exc}")
        finally:
            sock.close()

    def close(self) -> None:
        with self.condition:
            self.stopped = True
            self.condition.notify_all()
        self.thread.join(timeout=1.0)


def run_sender(args: argparse.Namespace) -> None:
    import rclpy
    from rclpy._rclpy_pybind11 import RCLError
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.serialization import serialize_message

    destination = str(ipaddress.IPv4Address(args.destination_host))
    message_types = _message_types()

    class Sender(Node):
        def __init__(self) -> None:
            super().__init__("g1_perception_udp_sender")
            self.sequences = {channel.channel_id: 0 for channel in CHANNELS}
            self.received = {channel.name: 0 for channel in CHANNELS}
            self.workers = {
                channel.channel_id: LatestDatagramWorker(
                    channel,
                    (destination, args.base_port + channel.port_offset),
                    self.get_logger(),
                )
                for channel in CHANNELS
            }
            for worker in self.workers.values():
                worker.start()
            self._bridge_subscriptions = []
            for channel in CHANNELS:
                self._bridge_subscriptions.append(self.create_subscription(
                    message_types[channel.channel_id],
                    channel.topic,
                    lambda message, c=channel: self._on_message(c, message),
                    _qos(channel, publisher=False),
                ))
            self.create_timer(5.0, self._log_status)
            self.get_logger().info(
                f"PERCEPTION_UDP_SENDER_READY destination={destination} base_port={args.base_port}"
            )

        def _on_message(self, channel: Channel, message: Any) -> None:
            if channel.name != "map":
                stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
                age = self.get_clock().now().nanoseconds * 1e-9 - stamp
                if not -.10 <= age <= .50:
                    self.workers[channel.channel_id].dropped += 1
                    return
            sequence = self.sequences[channel.channel_id]
            self.sequences[channel.channel_id] = sequence + 1
            self.received[channel.name] += 1
            self.workers[channel.channel_id].submit(sequence, serialize_message(message))

        def _log_status(self) -> None:
            sent = {w.channel.name: w.sent for w in self.workers.values()}
            dropped = {w.channel.name: w.dropped for w in self.workers.values()}
            self.get_logger().info(f"perception UDP received={self.received} sent={sent} dropped={dropped}")

        def close(self) -> None:
            for worker in self.workers.values():
                worker.close()

    rclpy.init()
    node = Sender()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException, RCLError):
        pass
    except Exception:
        if rclpy.ok():
            raise
    finally:
        node.close()
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


def run_receiver(args: argparse.Namespace) -> None:
    import rclpy
    from rclpy._rclpy_pybind11 import RCLError
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.serialization import deserialize_message

    bind_host = str(ipaddress.IPv4Address(args.bind_host))
    allowed_peer = str(ipaddress.IPv4Address(args.allowed_peer))
    message_types = _message_types()

    class Receiver(Node):
        def __init__(self) -> None:
            super().__init__("g1_perception_udp_receiver")
            self._bridge_publishers = {
                channel.channel_id: self.create_publisher(
                    message_types[channel.channel_id], channel.topic, _qos(channel, publisher=True)
                )
                for channel in CHANNELS
            }
            self.locks = {channel.channel_id: threading.Lock() for channel in CHANNELS}
            self.latest: dict[int, tuple[int, bytes] | None] = {channel.channel_id: None for channel in CHANNELS}
            self.last_sequences = {channel.channel_id: -1 for channel in CHANNELS}
            self.received = {channel.name: 0 for channel in CHANNELS}
            self.rejected = {channel.name: 0 for channel in CHANNELS}
            self.stop_event = threading.Event()
            self.sockets: list[socket.socket] = []
            self.threads: list[threading.Thread] = []
            for channel in CHANNELS:
                sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1_048_576)
                sock.bind((bind_host, args.base_port + channel.port_offset))
                sock.settimeout(0.25)
                self.sockets.append(sock)
                thread = threading.Thread(
                    target=self._receive_loop, args=(channel, sock),
                    name=f"g1_udp_receive_{channel.name}", daemon=True,
                )
                self.threads.append(thread)
                thread.start()
            self.create_timer(0.005, self._publish_latest)
            self.create_timer(5.0, self._log_status)
            self.get_logger().info(
                f"PERCEPTION_UDP_RECEIVER_READY bind={bind_host} allowed_peer={allowed_peer} "
                f"base_port={args.base_port}"
            )

        def _receive_loop(self, channel: Channel, sock: socket.socket) -> None:
            while not self.stop_event.is_set():
                try:
                    packet, peer = sock.recvfrom(MAX_DATAGRAM)
                except socket.timeout:
                    continue
                except OSError:
                    return
                if peer[0] != allowed_peer:
                    self.rejected[channel.name] += 1
                    continue
                try:
                    _, sequence, raw = decode_packet(packet, expected_channel=channel.channel_id)
                except (ValueError, zlib.error):
                    self.rejected[channel.name] += 1
                    continue
                with self.locks[channel.channel_id]:
                    if sequence <= self.last_sequences[channel.channel_id]:
                        self.rejected[channel.name] += 1
                        continue
                    self.last_sequences[channel.channel_id] = sequence
                    self.latest[channel.channel_id] = (sequence, raw)
                self.received[channel.name] += 1

        def _publish_latest(self) -> None:
            for channel in CHANNELS:
                with self.locks[channel.channel_id]:
                    current = self.latest[channel.channel_id]
                    self.latest[channel.channel_id] = None
                if current is None:
                    continue
                _, raw = current
                try:
                    message = deserialize_message(raw, message_types[channel.channel_id])
                except Exception as exc:  # ROS type support raises implementation-specific errors.
                    self.rejected[channel.name] += 1
                    self.get_logger().warning(f"{channel.name} deserialize failed: {exc}")
                    continue
                self._bridge_publishers[channel.channel_id].publish(message)

        def _log_status(self) -> None:
            self.get_logger().info(f"perception UDP received={self.received} rejected={self.rejected}")

        def close(self) -> None:
            self.stop_event.set()
            for sock in self.sockets:
                sock.close()
            for thread in self.threads:
                thread.join(timeout=1.0)

    rclpy.init()
    node = Receiver()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException, RCLError):
        pass
    except Exception:
        if rclpy.ok():
            raise
    finally:
        node.close()
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    sender = subparsers.add_parser("send")
    sender.add_argument("--destination-host", required=True)
    sender.add_argument("--base-port", type=int, default=26060)
    receiver = subparsers.add_parser("receive")
    receiver.add_argument("--bind-host", required=True)
    receiver.add_argument("--allowed-peer", required=True)
    receiver.add_argument("--base-port", type=int, default=26060)
    args = parser.parse_args()
    if not 1024 <= args.base_port <= 65531:
        parser.error("base port must leave four valid non-privileged UDP ports")
    return args


def main() -> None:
    args = parse_args()
    if args.mode == "send":
        run_sender(args)
    else:
        run_receiver(args)


if __name__ == "__main__":
    main()
