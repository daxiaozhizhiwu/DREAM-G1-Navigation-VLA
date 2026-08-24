from __future__ import annotations

import ast
import importlib.util
import json
import socket
import struct
import sys
import unittest
import zlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.s2_relay_protocol import (  # noqa: E402
    MapRevisionGuard,
    PoseSequenceGuard,
    RelayProtocolError,
    decode_map_packet,
    decode_map_parts,
    decode_pose_datagram,
    decode_session_state,
    encode_framed_packet,
    encode_map_ack,
    encode_map_packet,
    encode_pose_datagram,
    encode_session_state,
    read_framed_packet,
    split_framed_packet,
    validate_map_ack,
    validate_session_id,
)


def complete_origin():
    return {
        "position": {"x": 0.0, "y": 0.0, "z": 0.0},
        "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
    }


def sample_map(*, session_id: str = "s2_test_001", revision: int = 1):
    return encode_map_packet(
        session_id=session_id,
        revision=revision,
        sequence=revision - 1,
        source_topic="/s2_lidar_slam/map",
        source_stamp={"sec": 100, "nanosec": 20},
        map_load_time={"sec": 90, "nanosec": 0},
        frame_id="map",
        width=4,
        height=3,
        resolution=0.05,
        origin={
            "position": {"x": -1.0, "y": -2.0, "z": 0.0},
            "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        },
        occupancy=[-1, 0, 1, 100, 0, 0, 50, 100, -1, 0, 0, 0],
        sent_wall_time=200.0,
    )


def sample_pose(*, session_id: str = "s2_test_001", sequence: int = 7) -> bytes:
    return encode_pose_datagram(
        session_id=session_id,
        sequence=sequence,
        source_topic="/s2_lidar_slam/odom",
        source_stamp={"sec": 100, "nanosec": 30},
        frame_id="map",
        child_frame_id="base_link",
        pose={
            "position": {"x": 1.2, "y": -0.4, "z": 0.0},
            "orientation": {"x": 0.0, "y": 0.0, "z": 0.2, "w": 0.98},
            "covariance": [0.0] * 36,
        },
        twist={
            "linear": {"x": 0.1, "y": 0.0, "z": 0.0},
            "angular": {"x": 0.0, "y": 0.0, "z": 0.05},
            "covariance": [0.0] * 36,
        },
        sent_wall_time=200.0,
    )


class S2MapProtocolTest(unittest.TestCase):
    def test_map_roundtrip_preserves_signed_occupancy_and_metadata(self) -> None:
        encoded = sample_map()
        decoded = decode_map_packet(encoded.frame)
        self.assertEqual("s2_test_001", decoded.session_id)
        self.assertEqual(1, decoded.revision)
        self.assertEqual((4, 3), (decoded.header["width"], decoded.header["height"]))
        self.assertEqual(
            (-1, 0, 1, 100, 0, 0, 50, 100, -1, 0, 0, 0),
            decoded.occupancy,
        )
        self.assertEqual(encoded.content_sha256, decoded.content_sha256)

    def test_map_rejects_compressed_payload_tampering(self) -> None:
        encoded = sample_map()
        header, payload = split_framed_packet(encoded.frame)
        tampered = bytearray(payload)
        tampered[-1] ^= 0x01
        with self.assertRaisesRegex(RelayProtocolError, "CRC32"):
            decode_map_parts(header, bytes(tampered))

    def test_map_rejects_metadata_tampering(self) -> None:
        encoded = sample_map()
        header, payload = split_framed_packet(encoded.frame)
        header["resolution"] = 0.10
        tampered_frame = encode_framed_packet(header, payload)
        with self.assertRaisesRegex(RelayProtocolError, "wire SHA-256"):
            decode_map_packet(tampered_frame)

    def test_map_rejects_wrong_cell_count_at_encode(self) -> None:
        with self.assertRaisesRegex(RelayProtocolError, "width\\*height"):
            encode_map_packet(
                session_id="s2_test_001",
                revision=1,
                sequence=0,
                source_topic="/s2_lidar_slam/map",
                source_stamp={"sec": 1, "nanosec": 0},
                frame_id="map",
                width=2,
                height=2,
                resolution=0.1,
                origin=complete_origin(),
                occupancy=[0, 0, 0],
            )

    def test_revision_guard_accepts_duplicate_but_rejects_conflict_and_rollback(self) -> None:
        guard = MapRevisionGuard("s2_test_001")
        first = decode_map_packet(sample_map(revision=1).frame)
        second = decode_map_packet(sample_map(revision=2).frame)
        self.assertEqual("accepted", guard.accept(first))
        self.assertEqual("duplicate", guard.accept(first))
        self.assertEqual("accepted", guard.accept(second))
        with self.assertRaisesRegex(RelayProtocolError, "rollback"):
            guard.accept(first)

        conflict_encoded = sample_map(revision=2)
        header, payload = split_framed_packet(conflict_encoded.frame)
        # Re-encode a genuinely different map at the same revision.
        conflict = encode_map_packet(
            session_id="s2_test_001",
            revision=2,
            sequence=9,
            source_topic="/s2_lidar_slam/map",
            source_stamp={"sec": 101, "nanosec": 0},
            frame_id="map",
            width=1,
            height=1,
            resolution=0.05,
            origin=complete_origin(),
            occupancy=[100],
        )
        self.assertNotEqual(header["content_sha256"], conflict.content_sha256)
        with self.assertRaisesRegex(RelayProtocolError, "content conflict"):
            guard.accept(decode_map_packet(conflict.frame))

    def test_tcp_framing_and_ack_roundtrip(self) -> None:
        left, right = socket.socketpair()
        try:
            encoded = sample_map()
            left.sendall(encoded.frame)
            header, payload = read_framed_packet(right)
            decoded = decode_map_parts(header, payload)
            right.sendall(
                encode_map_ack(
                    session_id=decoded.session_id,
                    revision=decoded.revision,
                    content_sha256=decoded.content_sha256,
                    status="accepted",
                )
            )
            ack_header, ack_payload = read_framed_packet(
                left,
                max_payload_bytes=4096,
            )
            self.assertEqual(
                "accepted",
                validate_map_ack(
                    ack_header,
                    ack_payload,
                    session_id=decoded.session_id,
                    revision=decoded.revision,
                    content_sha256=decoded.content_sha256,
                ),
            )
        finally:
            left.close()
            right.close()

    def test_truncated_header_is_rejected(self) -> None:
        with self.assertRaisesRegex(RelayProtocolError, "truncated"):
            split_framed_packet(struct.pack(">I", 20) + b"{}")

    def test_map_rejects_wrong_nested_type_as_protocol_error(self) -> None:
        encoded = sample_map()
        header, payload = split_framed_packet(encoded.frame)
        header["origin"] = []
        with self.assertRaisesRegex(RelayProtocolError, "origin"):
            decode_map_parts(header, payload)

    def test_partial_prefix_timeout_requires_a_fresh_connection(self) -> None:
        class PartialThenTimeout:
            def __init__(self) -> None:
                self.calls = 0

            def recv(self, _size: int) -> bytes:
                self.calls += 1
                if self.calls == 1:
                    return b"\x00\x00"
                raise socket.timeout("simulated partial-prefix timeout")

        with self.assertRaises(socket.timeout):
            read_framed_packet(PartialThenTimeout())

        left, right = socket.socketpair()
        try:
            left.sendall(sample_map().frame)
            header, payload = read_framed_packet(right)
            self.assertEqual(1, decode_map_parts(header, payload).revision)
        finally:
            left.close()
            right.close()


class S2PoseProtocolTest(unittest.TestCase):
    def test_pose_roundtrip(self) -> None:
        packet = decode_pose_datagram(sample_pose())
        self.assertEqual("s2_test_001", packet["session_id"])
        self.assertEqual(7, packet["sequence"])
        self.assertEqual("map", packet["frame_id"])
        self.assertEqual("base_link", packet["child_frame_id"])
        self.assertAlmostEqual(1.2, packet["pose"]["position"]["x"])
        self.assertEqual(36, len(packet["pose"]["covariance"]))
        quaternion = packet["pose"]["orientation"]
        norm = sum(float(value) ** 2 for value in quaternion.values()) ** 0.5
        self.assertAlmostEqual(1.0, norm, places=12)

    def test_pose_crc_detects_tampering(self) -> None:
        data = bytearray(sample_pose())
        index = data.find(b"1.2")
        self.assertGreater(index, 0)
        data[index : index + 3] = b"9.2"
        with self.assertRaisesRegex(RelayProtocolError, "CRC32"):
            decode_pose_datagram(bytes(data))

    def test_pose_guard_drops_duplicate_and_reordered_datagrams(self) -> None:
        guard = PoseSequenceGuard("s2_test_001")
        packet7 = decode_pose_datagram(sample_pose(sequence=7))
        packet8 = decode_pose_datagram(sample_pose(sequence=8))
        self.assertEqual("accepted", guard.accept(packet7))
        self.assertEqual("stale", guard.accept(packet7))
        self.assertEqual("accepted", guard.accept(packet8))
        self.assertEqual("stale", guard.accept(packet7))

    def test_pose_guard_rejects_session_change(self) -> None:
        guard = PoseSequenceGuard("s2_test_001")
        guard.accept(decode_pose_datagram(sample_pose()))
        with self.assertRaisesRegex(RelayProtocolError, "session changed"):
            guard.accept(
                decode_pose_datagram(
                    sample_pose(session_id="s2_other_001", sequence=8)
                )
            )

    def test_pose_rejects_non_finite_json_constant(self) -> None:
        with self.assertRaisesRegex(RelayProtocolError, "non-finite"):
            decode_pose_datagram(b'{"sequence":Infinity}')
        with self.assertRaisesRegex(RelayProtocolError, "must be bytes"):
            decode_pose_datagram("not-bytes")

    def test_pose_rejects_wrong_nested_type_with_valid_crc(self) -> None:
        packet = json.loads(sample_pose().decode("utf-8"))
        packet.pop("datagram_crc32")
        packet["pose"] = []
        canonical = json.dumps(
            packet,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        packet["datagram_crc32"] = f"{zlib.crc32(canonical) & 0xFFFFFFFF:08x}"
        data = json.dumps(
            packet,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        with self.assertRaisesRegex(RelayProtocolError, "pose"):
            decode_pose_datagram(data)


class S2SessionStateTest(unittest.TestCase):
    def test_session_state_roundtrip_is_bounded_and_strict(self) -> None:
        encoded = encode_session_state(
            session_id="s2_test_001",
            status_sequence=4,
            map_revision=2,
            map_content_sha256="a" * 64,
            last_pose_sequence=18,
            map_source_topic="/s2_lidar_slam/map",
            global_odom_source_topic="/s2_lidar_slam/odom",
            global_frame="map",
            base_frame="base_link",
            published_wall_time=200.0,
        )
        self.assertLess(len(encoded.encode("utf-8")), 4096)
        decoded = decode_session_state(encoded)
        self.assertEqual("s2_test_001", decoded["session_id"])
        self.assertEqual(2, decoded["map_revision"])
        self.assertEqual(18, decoded["last_pose_sequence"])

    def test_session_state_rejects_extra_fields_and_inconsistent_map(self) -> None:
        encoded = encode_session_state(
            session_id="s2_test_001",
            status_sequence=0,
            map_revision=0,
            map_content_sha256="",
            last_pose_sequence=None,
            map_source_topic="/map",
            global_odom_source_topic="/odom",
            global_frame="map",
            base_frame="base_link",
            published_wall_time=200.0,
        )
        packet = json.loads(encoded)
        packet["unexpected"] = True
        with self.assertRaisesRegex(RelayProtocolError, "frozen schema"):
            decode_session_state(json.dumps(packet))
        with self.assertRaisesRegex(RelayProtocolError, "str or bytes"):
            decode_session_state(100)
        with self.assertRaisesRegex(RelayProtocolError, "requires a content checksum"):
            encode_session_state(
                session_id="s2_test_001",
                status_sequence=0,
                map_revision=1,
                map_content_sha256="",
                last_pose_sequence=None,
                map_source_topic="/map",
                global_odom_source_topic="/odom",
                global_frame="map",
                base_frame="base_link",
            )


class S2RelaySafetySurfaceTest(unittest.TestCase):
    def test_sender_has_no_ros_publish_or_command_client_calls(self) -> None:
        sender_path = ROOT / "tools" / "s2_nav_state_relay_sender.py"
        tree = ast.parse(sender_path.read_text(encoding="utf-8"))
        called_attributes = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        self.assertNotIn("create_publisher", called_attributes)
        self.assertNotIn("create_client", called_attributes)
        self.assertNotIn("create_service", called_attributes)
        identifiers = {
            node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
        }
        self.assertNotIn("ActionClient", identifiers)

    def test_receiver_defaults_publish_only_isolated_topics(self) -> None:
        receiver_source = (
            ROOT / "tools" / "s2_nav_state_relay_receiver.py"
        ).read_text(encoding="utf-8")
        self.assertIn('default="/s2_relay/map"', receiver_source)
        self.assertIn('default="/s2_relay/global_odom"', receiver_source)
        self.assertIn('default="/s2_relay/session_state"', receiver_source)
        for forbidden in (
            'default="/cmd_vel"',
            'default="/move/ManualMoveCmd"',
            'default="/move/AutoMoveCmd"',
        ):
            self.assertNotIn(forbidden, receiver_source)
        self.assertIn('default="reliable"', receiver_source)
        self.assertNotIn("except socket.timeout:\n                    continue", receiver_source)
        receiver_tree = ast.parse(receiver_source)
        receiver_calls = {
            node.func.attr
            for node in ast.walk(receiver_tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        self.assertNotIn("create_subscription", receiver_calls)

    def test_sender_generates_unique_boot_sessions_and_tf_contract_is_strict(self) -> None:
        sender_path = ROOT / "tools" / "s2_nav_state_relay_sender.py"
        spec = importlib.util.spec_from_file_location("s2_relay_sender_test", sender_path)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        session_a = module._new_boot_session_id()
        session_b = module._new_boot_session_id()
        self.assertNotEqual(session_a, session_b)
        self.assertEqual(session_a, validate_session_id(session_a))

        common = {
            "expected_global_frame": "map",
            "expected_base_frame": "base_link",
            "odom_parent_frame": "odom",
            "odom_child_frame": "base_link",
            "odom_position": {"x": 1.0, "y": 2.0, "z": 0.0},
            "odom_orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
            "odom_stamp": {"sec": 1, "nanosec": 0},
        }
        with self.assertRaisesRegex(RelayProtocolError, "expected global frame"):
            module._select_global_pose(pose_source="topic", **common)

        position, orientation, stamp = module._select_global_pose(
            pose_source="tf",
            tf_parent_frame="map",
            tf_child_frame="base_link",
            tf_position={"x": 4.0, "y": 5.0, "z": 0.0},
            tf_orientation={"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
            tf_stamp={"sec": 2, "nanosec": 0},
            **common,
        )
        self.assertEqual(4.0, position["x"])
        self.assertEqual(1.0, orientation["w"])
        self.assertEqual(2, stamp["sec"])


if __name__ == "__main__":
    unittest.main()
