from __future__ import annotations

import ast
import copy
import dataclasses
import socket
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TOOLS = ROOT / "tools"
for path in (SRC, TOOLS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from dream.s2_camera_tcp_config import load_s2_camera_tcp_config  # noqa: E402
from dream.s2_camera_tcp_protocol import (  # noqa: E402
    CameraProtocolError,
    split_camera_frame,
)
from dream.s2_relay_protocol import (  # noqa: E402
    RelayProtocolError,
    decode_session_state,
    encode_session_state,
)
from s2_camera_tcp_receiver import (  # noqa: E402
    CameraTcpServer,
    NavSessionStateHistory,
    decode_and_validate_capture,
)
from s2_camera_tcp_sender import (  # noqa: E402
    CaptureWindowGate,
    SourceKeyframeGate,
    build_capture_nav_context,
    capture_reference_ns,
    load_acknowledged_nav_state,
    planar_keyframe_pose,
)
from s2_camera_standardizer import load_runtime_settings  # noqa: E402
from tests.test_s2_camera_tcp_protocol import (  # noqa: E402
    CALIBRATION,
    make_capture,
)


CONFIG = ROOT / "configs" / "robots" / "s2_real_stage1.yaml"


class LogStub:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def info(self, message: str) -> None:
        self.messages.append(str(message))

    def warning(self, message: str) -> None:
        self.messages.append(str(message))


def miniature_config(*, port: int):
    config = load_s2_camera_tcp_config(CONFIG)
    encoded, _ = make_capture()
    info = encoded.header["camera_info"]
    return dataclasses.replace(
        config,
        width=5,
        height=4,
        K=np.asarray(info["k"], dtype=np.float64).reshape(3, 3),
        distortion_model=str(info["distortion_model"]),
        distortion=tuple(float(value) for value in info["d"]),
        min_depth_m=0.1,
        max_depth_m=5.0,
        calibration_sha256=CALIBRATION,
        bind_host="127.0.0.1",
        allowed_peer_ip="127.0.0.1",
        target_host="127.0.0.1",
        port=int(port),
        idle_timeout_sec=0.2,
        partial_frame_timeout_sec=0.05,
    )


def nav_session_state(
    revision: int,
    checksum_character: str,
    *,
    session_id: str = "s2-nav-test",
    global_frame: str = "map",
    base_frame: str = "base_link",
) -> dict:
    return decode_session_state(
        encode_session_state(
            session_id=session_id,
            status_sequence=int(revision),
            map_revision=int(revision),
            map_content_sha256=str(checksum_character) * 64,
            last_pose_sequence=int(revision),
            map_source_topic="/map",
            global_odom_source_topic="/odom",
            global_frame=global_frame,
            base_frame=base_frame,
        )
    )


class S2CameraTcpConfigTest(unittest.TestCase):
    def test_frozen_config_matches_stage1_world_model_topics(self) -> None:
        config = load_s2_camera_tcp_config(CONFIG)
        standardizer = load_runtime_settings(CONFIG)
        self.assertEqual("10.11.32.63", config.target_host)
        self.assertEqual("10.11.32.179", config.allowed_peer_ip)
        self.assertEqual(56020, config.port)
        self.assertEqual(2.0, config.send_fps)
        self.assertEqual("on_demand", config.subscription_mode)
        self.assertEqual(0.5, config.subscription_period_sec)
        self.assertEqual(0.4, config.subscription_timeout_sec)
        self.assertTrue(config.keyframe_gate_enabled)
        self.assertEqual(0.10, config.keyframe_min_translation_m)
        self.assertEqual(8.0, config.keyframe_min_yaw_deg)
        self.assertEqual(2.0, config.keyframe_force_interval_sec)
        self.assertEqual(
            standardizer.calibration_sha256,
            config.calibration_sha256,
        )
        self.assertLessEqual(config.max_packet_bytes * config.send_fps * 8, 5_000_000)
        self.assertEqual(
            {
                "rgb": "/s2_relay/color/image_raw",
                "depth": "/s2_relay/depth/image_rect_raw",
                "camera_info": "/s2_relay/color/camera_info",
                "pair_audit": "/s2_relay/camera_audit",
                "capture_odom": "/s2_relay/capture_odom",
            },
            config.output_topics,
        )
        self.assertEqual(60.0, config.idle_timeout_sec)
        self.assertTrue(config.require_nav_context)

    def test_config_strictly_validates_camera_mount_and_keyframe_gate(self) -> None:
        base = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        mutations = (
            (
                "missing keyframe field",
                lambda payload: payload["relay"]["camera_tcp"][
                    "keyframe_gate"
                ].pop("min_yaw_deg"),
                "keys differ",
            ),
            (
                "unknown keyframe field",
                lambda payload: payload["relay"]["camera_tcp"][
                    "keyframe_gate"
                ].update({"min_yaw_radians": 0.1}),
                "keys differ",
            ),
            (
                "disabled keyframe gate",
                lambda payload: payload["relay"]["camera_tcp"][
                    "keyframe_gate"
                ].update({"enabled": False}),
                "must be enabled",
            ),
            (
                "invalid yaw",
                lambda payload: payload["relay"]["camera_tcp"][
                    "keyframe_gate"
                ].update({"min_yaw_deg": 181.0}),
                "at most 180",
            ),
            (
                "invalid force interval",
                lambda payload: payload["relay"]["camera_tcp"][
                    "keyframe_gate"
                ].update({"force_interval_sec": 0.49}),
                "must not be shorter",
            ),
            (
                "pan tilt falsely available",
                lambda payload: payload["camera"].update(
                    {"pan_tilt_available": True}
                ),
                "pan_tilt_available",
            ),
        )
        for name, mutate, pattern in mutations:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                payload = yaml.safe_load(yaml.safe_dump(base, sort_keys=False))
                mutate(payload)
                path = Path(directory) / "invalid.yaml"
                path.write_text(
                    yaml.safe_dump(payload, sort_keys=False),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, pattern):
                    load_s2_camera_tcp_config(path)

    def test_config_refuses_motion_authorization(self) -> None:
        payload = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        payload["motion_authorized"] = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unsafe.yaml"
            path.write_text(
                yaml.safe_dump(payload, sort_keys=False),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "motion_authorized"):
                load_s2_camera_tcp_config(path)

    def test_sender_has_no_server_control_or_motion_surface(self) -> None:
        source = (TOOLS / "s2_camera_tcp_sender.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        called_attributes = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        self.assertFalse(
            {
                "create_publisher",
                "create_client",
                "create_service",
                "send_goal_async",
                "bind",
                "listen",
                "accept",
            }
            & called_attributes
        )
        for forbidden in (
            "/cmd_vel",
            "ManualMoveCmd",
            "AutoMoveCmd",
            "Odometry",
            "ActionClient",
        ):
            self.assertNotIn(forbidden, source)

    def test_receiver_only_consumes_session_metadata_and_has_no_robot_control(self) -> None:
        source = (TOOLS / "s2_camera_tcp_receiver.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        called_attributes = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        self.assertIn("create_subscription", called_attributes)
        self.assertFalse(
            {
                "create_client",
                "create_service",
                "send_goal_async",
            }
            & called_attributes
        )
        for forbidden in (
            "/cmd_vel",
            "ManualMoveCmd",
            "AutoMoveCmd",
            "ActionClient",
        ):
            self.assertNotIn(forbidden, source)

    def test_acknowledged_manifest_and_capture_context_are_exact(self) -> None:
        from dream.s2_relay_protocol import encode_session_state

        encoded = encode_session_state(
            session_id="s2-nav-test",
            status_sequence=4,
            map_revision=4,
            map_content_sha256="d" * 64,
            last_pose_sequence=9,
            map_source_topic="/map",
            global_odom_source_topic="/odom",
            global_frame="map",
            base_frame="base_link",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            path.write_text(encoded, encoding="utf-8")
            state = load_acknowledged_nav_state(path)
        context = build_capture_nav_context(
            nav_state=state,
            capture_reference_stamp={"sec": 10, "nanosec": 100},
            pose_source_stamp={"sec": 10, "nanosec": 200},
            position={"x": 1.0, "y": 2.0, "z": 0.0},
            orientation={"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        )
        self.assertEqual("s2-nav-test", context["nav_session_id"])
        self.assertEqual(4, context["map_revision"])
        self.assertAlmostEqual(1.0e-7, context["pose_capture_delta_sec"])

    def test_capture_window_gate_and_host_clock_reference(self) -> None:
        gate = CaptureWindowGate(period_sec=0.5, timeout_sec=0.4)
        self.assertTrue(gate.should_start(1_000_000_000))
        gate.start(1_000_000_000)
        self.assertFalse(gate.timed_out(1_399_999_999))
        self.assertTrue(gate.timed_out(1_400_000_000))
        gate.finish()
        self.assertFalse(gate.should_start(1_499_999_999))
        self.assertTrue(gate.should_start(1_500_000_000))
        gate.defer(1_500_000_000)
        self.assertFalse(gate.should_start(1_999_999_999))
        self.assertTrue(gate.should_start(2_000_000_000))

        # Controller source clock is intentionally ~120.74 days behind the
        # laptop.  Pose binding must select host receipt, not source stamp.
        pair = type(
            "Pair",
            (),
            {
                "image": type(
                    "Sample",
                    (),
                    {
                        "source_stamp_ns": 1_000_000_000,
                        "received_host_ns": 10_431_948_730_000_000,
                    },
                )()
            },
        )()
        self.assertEqual(
            10_431_948_730_000_000,
            capture_reference_ns(pair),
        )

    def test_source_keyframe_gate_is_first_motion_or_forced(self) -> None:
        gate = SourceKeyframeGate(
            min_translation_m=0.10,
            min_yaw_deg=8.0,
            force_interval_sec=2.0,
        )
        first = gate.decide(now_ns=1_000_000_000, pose=None)
        self.assertTrue(first["open_window"])
        self.assertEqual("first", first["reason"])

        gate.commit(
            now_ns=1_000_000_000,
            pose=(1.0, 2.0, np.deg2rad(179.0)),
        )
        still = gate.decide(
            now_ns=1_500_000_000,
            pose=(1.05, 2.0, np.deg2rad(-179.0)),
        )
        self.assertFalse(still["open_window"])
        self.assertEqual("below_motion_threshold", still["reason"])
        self.assertAlmostEqual(2.0, still["yaw_delta_deg"], places=6)

        moved = gate.decide(
            now_ns=1_500_000_000,
            pose=(1.10, 2.0, np.deg2rad(179.0)),
        )
        self.assertTrue(moved["open_window"])
        self.assertEqual("motion", moved["reason"])
        # A decision alone does not move the accepted-keyframe reference.
        self.assertEqual(1_000_000_000, gate.last_commit_ns)

        missing_tf = gate.decide(now_ns=2_000_000_000, pose=None)
        self.assertFalse(missing_tf["open_window"])
        self.assertEqual("latest_tf_unavailable", missing_tf["reason"])

        forced = gate.decide(now_ns=3_000_000_000, pose=None)
        self.assertTrue(forced["open_window"])
        self.assertEqual("forced_interval", forced["reason"])

    def test_planar_keyframe_pose_normalizes_quaternion(self) -> None:
        pose = planar_keyframe_pose(
            position={"x": 1.0, "y": -2.0},
            orientation={
                "x": 0.0,
                "y": 0.0,
                "z": 2.0**0.5,
                "w": 2.0**0.5,
            },
        )
        self.assertEqual((1.0, -2.0), pose[:2])
        self.assertAlmostEqual(np.pi / 2.0, pose[2])


class S2CameraTcpReceiverTest(unittest.TestCase):
    def test_nav_history_accepts_exact_delayed_revision(self) -> None:
        history = NavSessionStateHistory(max_entries=3)
        history.add(nav_session_state(2, "b"))
        history.add(nav_session_state(3, "c"))
        history.add(nav_session_state(4, "d"))
        packet = split_camera_frame(make_capture()[0].frame)

        matched, context, historical = history.validate_capture(
            packet.header["nav_context"],
            max_pose_capture_delta_sec=0.1,
        )

        self.assertEqual(2, matched["map_revision"])
        self.assertEqual(2, context["map_revision"])
        self.assertTrue(historical)
        self.assertEqual((2, 3, 4), history.revisions)

    def test_nav_history_is_bounded_and_rejects_evicted_revision(self) -> None:
        history = NavSessionStateHistory(max_entries=2)
        history.add(nav_session_state(2, "b"))
        history.add(nav_session_state(3, "c"))
        history.add(nav_session_state(4, "d"))
        self.assertEqual((3, 4), history.revisions)

        packet = split_camera_frame(make_capture()[0].frame)
        with self.assertRaisesRegex(CameraProtocolError, "not retained"):
            history.validate_capture(
                packet.header["nav_context"],
                max_pose_capture_delta_sec=0.1,
            )

    def test_nav_history_rejects_same_revision_content_conflict(self) -> None:
        history = NavSessionStateHistory(max_entries=4)
        history.add(nav_session_state(2, "b"))
        with self.assertRaisesRegex(
            RelayProtocolError,
            "same nav session/revision changed",
        ):
            history.add(nav_session_state(2, "c"))
        self.assertEqual((2,), history.revisions)

    def test_nav_history_keeps_exact_session_checksum_frames_and_pose_delta(self) -> None:
        history = NavSessionStateHistory(max_entries=4)
        history.add(nav_session_state(2, "b"))
        packet = split_camera_frame(make_capture()[0].frame)
        valid_context = packet.header["nav_context"]

        mutations = []
        wrong_session = copy.deepcopy(valid_context)
        wrong_session["nav_session_id"] = "other-nav-session"
        mutations.append(("nav session", wrong_session))
        wrong_checksum = copy.deepcopy(valid_context)
        wrong_checksum["map_content_sha256"] = "c" * 64
        mutations.append(("checksum or frame", wrong_checksum))
        wrong_frame = copy.deepcopy(valid_context)
        wrong_frame["global_frame"] = "odom"
        mutations.append(("checksum or frame", wrong_frame))
        stale_pose = copy.deepcopy(valid_context)
        stale_pose["pose_source_stamp"] = {"sec": 3, "nanosec": 200_000_040}
        stale_pose["pose_capture_delta_sec"] = 0.2
        mutations.append(("too far", stale_pose))

        for expected_error, context in mutations:
            with self.subTest(expected_error=expected_error):
                with self.assertRaisesRegex(CameraProtocolError, expected_error):
                    history.validate_capture(
                        context,
                        max_pose_capture_delta_sec=0.1,
                    )

    def test_nav_history_clears_on_session_change_without_cross_matching(self) -> None:
        history = NavSessionStateHistory(max_entries=4)
        self.assertFalse(history.add(nav_session_state(2, "b")))
        self.assertTrue(
            history.add(
                nav_session_state(
                    1,
                    "e",
                    session_id="s2-nav-restarted",
                )
            )
        )
        self.assertEqual("s2-nav-restarted", history.session_id)
        self.assertEqual((1,), history.revisions)

        packet = split_camera_frame(make_capture()[0].frame)
        with self.assertRaisesRegex(CameraProtocolError, "nav session"):
            history.validate_capture(
                packet.header["nav_context"],
                max_pose_capture_delta_sec=0.1,
            )

    def test_receiver_decode_restores_nan_and_validates_camera_info(self) -> None:
        encoded, projection = make_capture()
        packet = split_camera_frame(
            encoded.frame,
            expected_calibration_sha256=CALIBRATION,
            expected_width=5,
            expected_height=4,
        )
        config = miniature_config(port=56020)
        capture = decode_and_validate_capture(
            packet,
            config=config,
            peer_ip="127.0.0.1",
            received_wall_time=10.0,
        )
        self.assertEqual((4, 5, 3), capture.rgb.shape)
        self.assertEqual(
            projection.observed_pixels,
            int(np.count_nonzero(np.isfinite(capture.depth_m))),
        )
        self.assertTrue(np.isnan(capture.depth_m[~np.isfinite(capture.depth_m)]).all())

    def test_partial_frame_connection_is_dropped_then_new_connection_works(self) -> None:
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
        probe.close()
        config = miniature_config(port=port)
        log = LogStub()
        server = CameraTcpServer(config, expected_session_id=None, log=log)
        server.start()
        try:
            partial = socket.create_connection(("127.0.0.1", port), timeout=0.2)
            partial.sendall(struct.pack(">I", 100) + b"{}")
            time.sleep(0.12)
            partial.close()

            encoded, _ = make_capture()
            complete = socket.create_connection(("127.0.0.1", port), timeout=0.2)
            complete.sendall(encoded.frame)
            capture = server.accepted.get(timeout=1.0)
            complete.close()
            self.assertEqual(0, capture.packet.sequence)
            self.assertGreaterEqual(server.rejected_count, 1)
            self.assertEqual(1, server.accepted_count)
        finally:
            server.stop()


if __name__ == "__main__":
    unittest.main()
