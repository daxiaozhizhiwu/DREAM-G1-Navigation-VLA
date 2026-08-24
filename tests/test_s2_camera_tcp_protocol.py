from __future__ import annotations

import socket
import struct
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.s2_camera_standardization import (  # noqa: E402
    MatchedSourcePair,
    TimedSample,
    build_pair_audit,
    project_sparse_depth,
)
from dream.s2_camera_tcp_protocol import (  # noqa: E402
    CameraProtocolError,
    CameraSequenceGuard,
    decode_depth_png_m,
    decode_jpeg_rgb,
    encode_bgr_jpeg,
    encode_camera_packet,
    encode_depth_png,
    read_camera_packet,
    split_camera_frame,
    validate_nav_context_against_session_state,
)


CALIBRATION = "a" * 64
FRAME_ID = "camera_front_optical"


def make_capture(
    sequence: int = 0,
    session_id: str = "s2cam-test",
    *,
    include_nav_context: bool = True,
) -> tuple:
    width, height = 5, 4
    K = np.asarray(
        [[4.0, 0.0, 2.0], [0.0, 4.0, 1.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    points = np.asarray([[0.0, 0.0, 1.0], [0.2, 0.0, 2.0]], dtype=np.float32)
    projection = project_sparse_depth(
        points,
        width=width,
        height=height,
        K=K,
        min_depth_m=0.1,
        max_depth_m=5.0,
    )
    pair = MatchedSourcePair(
        image=TimedSample(
            source_stamp_ns=1_000_000_010,
            received_host_ns=2_000_000_010,
            payload=None,
        ),
        cloud=TimedSample(
            source_stamp_ns=1_000_000_012,
            received_host_ns=2_000_000_020,
            payload=None,
        ),
    )
    capture_host_ns = 3_000_000_040
    audit = build_pair_audit(
        sequence=sequence,
        pair=pair,
        capture_host_ns=capture_host_ns,
        standardized_frame_id=FRAME_ID,
        rgb_topic="/raw/rgb",
        cloud_topic="/raw/points",
        output_topics={
            "rgb": "/s2_relay/color/image_raw",
            "depth": "/s2_relay/depth/image_rect_raw",
            "camera_info": "/s2_relay/color/camera_info",
            "pair_audit": "/s2_relay/camera_audit",
        },
        calibration_sha256=CALIBRATION,
        projection=projection,
    )
    bgr = np.zeros((height, width, 3), dtype=np.uint8)
    bgr[:, :, 0] = 20
    bgr[:, :, 1] = np.arange(width, dtype=np.uint8)[None, :] * 20
    bgr[:, :, 2] = 180
    rgb_jpeg = encode_bgr_jpeg(bgr, quality=90)
    depth_png = encode_depth_png(projection.depth_m, compression=1)
    camera_info = {
        "width": width,
        "height": height,
        "distortion_model": "plumb_bob",
        "d": [0.0] * 5,
        "k": K.reshape(-1).tolist(),
        "r": np.eye(3).reshape(-1).tolist(),
        "p": [
            4.0,
            0.0,
            2.0,
            0.0,
            0.0,
            4.0,
            1.5,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
        ],
    }
    encoded = encode_camera_packet(
        session_id=session_id,
        sequence=sequence,
        capture_stamp={"sec": 3, "nanosec": 40},
        rgb_source_stamp={"sec": 1, "nanosec": 10},
        cloud_source_stamp={"sec": 1, "nanosec": 12},
        frame_id=FRAME_ID,
        width=width,
        height=height,
        calibration_sha256=CALIBRATION,
        camera_info=camera_info,
        audit=audit,
        rgb_jpeg=rgb_jpeg,
        depth_png=depth_png,
        sent_wall_time=4.0,
        jpeg_quality=90,
        nav_context=(
            {
                "schema_version": "dream_s2_camera_nav_context/v1",
                "nav_session_id": "s2-nav-test",
                "map_revision": 2,
                "map_content_sha256": "b" * 64,
                "global_frame": "map",
                "base_frame": "base_link",
                "pose_source": "tf_map_to_base_link",
                "capture_reference_stamp": {"sec": 3, "nanosec": 40},
                "pose_source_stamp": {"sec": 3, "nanosec": 40},
                "pose_capture_delta_sec": 0.0,
                "pose": {
                    "position": {"x": 1.0, "y": 2.0, "z": 0.0},
                    "orientation": {
                        "x": 0.0,
                        "y": 0.0,
                        "z": 0.0,
                        "w": 1.0,
                    },
                },
            }
            if include_nav_context
            else None
        ),
    )
    return encoded, projection


class S2CameraCodecTest(unittest.TestCase):
    def test_jpeg_png_roundtrip_restores_sparse_unknown_to_nan(self) -> None:
        encoded, projection = make_capture()
        decoded = split_camera_frame(
            encoded.frame,
            expected_calibration_sha256=CALIBRATION,
            expected_width=5,
            expected_height=4,
        )
        rgb = decode_jpeg_rgb(decoded.rgb_jpeg, expected_shape=(4, 5))
        depth_m = decode_depth_png_m(decoded.depth_png, expected_shape=(4, 5))
        self.assertEqual((4, 5, 3), rgb.shape)
        self.assertEqual(np.uint8, rgb.dtype)
        self.assertEqual(np.float32, depth_m.dtype)
        self.assertEqual(
            projection.observed_pixels,
            int(np.count_nonzero(np.isfinite(depth_m))),
        )
        self.assertEqual(
            depth_m.size - projection.observed_pixels,
            int(np.count_nonzero(np.isnan(depth_m))),
        )
        np.testing.assert_allclose(
            depth_m[np.isfinite(depth_m)],
            projection.depth_m[np.isfinite(projection.depth_m)],
            atol=0.00051,
        )

    def test_calibration_mismatch_and_payload_tampering_fail_closed(self) -> None:
        encoded, _ = make_capture()
        with self.assertRaisesRegex(CameraProtocolError, "calibration"):
            split_camera_frame(
                encoded.frame,
                expected_calibration_sha256="b" * 64,
            )
        tampered = bytearray(encoded.frame)
        tampered[-8] ^= 0x01
        with self.assertRaises(CameraProtocolError):
            split_camera_frame(
                bytes(tampered),
                expected_calibration_sha256=CALIBRATION,
            )

    def test_nav_context_is_strict_but_legacy_v1_remains_decodable(self) -> None:
        packet = split_camera_frame(make_capture()[0].frame)
        state = {
            "session_id": "s2-nav-test",
            "map_revision": 2,
            "map_content_sha256": "b" * 64,
            "global_frame": "map",
            "base_frame": "base_link",
        }
        context = validate_nav_context_against_session_state(
            packet.header["nav_context"],
            state,
            max_pose_capture_delta_sec=0.1,
        )
        self.assertEqual(2, context["map_revision"])
        mismatched = dict(state)
        mismatched["map_content_sha256"] = "c" * 64
        with self.assertRaisesRegex(CameraProtocolError, "checksum"):
            validate_nav_context_against_session_state(
                packet.header["nav_context"],
                mismatched,
                max_pose_capture_delta_sec=0.1,
            )
        legacy = split_camera_frame(
            make_capture(include_nav_context=False)[0].frame
        )
        self.assertNotIn("nav_context", legacy.header)


class S2CameraStreamTest(unittest.TestCase):
    def test_socketpair_reads_one_complete_frame(self) -> None:
        encoded, _ = make_capture(sequence=4)
        left, right = socket.socketpair()
        try:
            left.sendall(encoded.frame)
            packet = read_camera_packet(
                right,
                idle_timeout_sec=0.2,
                partial_timeout_sec=0.2,
                expected_calibration_sha256=CALIBRATION,
                expected_width=5,
                expected_height=4,
            )
            self.assertEqual(4, packet.sequence)
            self.assertEqual("s2cam-test", packet.session_id)
        finally:
            left.close()
            right.close()

    def test_partial_header_timeout_is_fatal_to_current_frame(self) -> None:
        left, right = socket.socketpair()
        try:
            left.sendall(struct.pack(">I", 100) + b"{}")
            with self.assertRaisesRegex(CameraProtocolError, "timeout"):
                read_camera_packet(
                    right,
                    idle_timeout_sec=0.05,
                    partial_timeout_sec=0.05,
                )
        finally:
            left.close()
            right.close()

    def test_source_silence_shorter_than_idle_budget_keeps_connection(self) -> None:
        encoded, _ = make_capture(sequence=7)
        left, right = socket.socketpair()
        try:
            import threading
            import time

            writer = threading.Thread(
                target=lambda: (time.sleep(0.08), left.sendall(encoded.frame)),
                daemon=True,
            )
            writer.start()
            packet = read_camera_packet(
                right,
                idle_timeout_sec=0.2,
                partial_timeout_sec=0.05,
            )
            writer.join(timeout=0.2)
            self.assertEqual(7, packet.sequence)
        finally:
            left.close()
            right.close()

    def test_partial_payload_timeout_is_fatal_to_current_frame(self) -> None:
        encoded, _ = make_capture()
        header_length = struct.unpack(">I", encoded.frame[:4])[0]
        payload_start = 4 + header_length
        partial_frame = encoded.frame[: payload_start + 7]
        left, right = socket.socketpair()
        try:
            left.sendall(partial_frame)
            with self.assertRaisesRegex(CameraProtocolError, "payload"):
                read_camera_packet(
                    right,
                    idle_timeout_sec=0.05,
                    partial_timeout_sec=0.05,
                )
        finally:
            left.close()
            right.close()

    def test_sequence_guard_pins_session_and_rejects_reorder(self) -> None:
        packet0 = split_camera_frame(make_capture(sequence=0)[0].frame)
        packet2 = split_camera_frame(make_capture(sequence=2)[0].frame)
        other = split_camera_frame(
            make_capture(sequence=3, session_id="s2cam-other")[0].frame
        )
        guard = CameraSequenceGuard()
        guard.accept(packet0)
        guard.accept(packet2)
        with self.assertRaisesRegex(CameraProtocolError, "reordered"):
            guard.accept(packet0)
        with self.assertRaisesRegex(CameraProtocolError, "session changed"):
            guard.accept(other)


if __name__ == "__main__":
    unittest.main()
