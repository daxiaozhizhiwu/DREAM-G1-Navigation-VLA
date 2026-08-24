from __future__ import annotations

import ast
import dataclasses
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TOOLS = ROOT / "tools"
for path in (SRC, TOOLS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from dream.s2_camera_tcp_config import (  # noqa: E402
    frozen_camera_info,
    load_s2_camera_tcp_config,
)
from dream.s2_camera_tcp_protocol import (  # noqa: E402
    decode_depth_png_m,
    decode_jpeg_rgb,
    split_camera_frame,
)
from dream.s2_relay_protocol import encode_session_state  # noqa: E402
from dream.s2_stage1_observation_recording import (  # noqa: E402
    EXTRINSIC_SCHEMA_VERSION,
    MANIFEST_SCHEMA_VERSION,
    ObservationManifestWriter,
    OccupancyGridSnapshot,
    SynchronizedS2Capture,
    load_validated_base_camera_extrinsic,
    validate_synchronized_capture,
)
from s2_stage1_observation_recorder import (  # noqa: E402
    ExactStampAssembler,
    _audit_capture_key,
    depth_image_array,
    rgb_image_array,
)
from tests.test_s2_camera_tcp_protocol import (  # noqa: E402
    CALIBRATION,
    make_capture,
)


CONFIG = ROOT / "configs" / "robots" / "s2_real_stage1.yaml"
EXTRINSIC_TEMPLATE = (
    ROOT / "configs" / "robots" / "s2_base_camera_extrinsic.yaml"
)


def write_valid_extrinsic(directory: Path) -> Path:
    path = directory / "extrinsic.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": EXTRINSIC_SCHEMA_VERSION,
                "parent_frame": "base_link",
                "child_frame": "camera_front_optical",
                "translation_m": [0.3, 0.0, 0.2],
                "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                "physically_validated": True,
                "calibration_id": "unit-test-rigid-transform",
                "validated_at_utc": "2026-07-30T12:00:00Z",
                "validation_method": "unit-test fixture",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def test_map() -> OccupancyGridSnapshot:
    return OccupancyGridSnapshot(
        frame_id="map",
        source_stamp={"sec": 2, "nanosec": 0},
        map_load_time={"sec": 1, "nanosec": 0},
        width=3,
        height=2,
        resolution=0.05,
        origin={
            "position": {"x": -1.0, "y": -2.0, "z": 0.0},
            "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        },
        occupancy=np.asarray([[-1, 0, 100], [0, 0, 100]], dtype=np.int8),
    )


def miniature_config():
    config = load_s2_camera_tcp_config(CONFIG)
    packet = split_camera_frame(make_capture()[0].frame)
    info = packet.header["camera_info"]
    return dataclasses.replace(
        config,
        width=5,
        height=4,
        K=np.asarray(info["k"], dtype=np.float64).reshape(3, 3),
        distortion_model=str(info["distortion_model"]),
        distortion=tuple(float(value) for value in info["d"]),
        calibration_sha256=CALIBRATION,
        min_depth_m=0.1,
        max_depth_m=5.0,
    )


def synchronized_capture(
    *,
    map_checksum_override: str | None = None,
    odom_stamp: dict[str, int] | None = None,
    odom_x: float = 1.0,
    nav_reference_stamp: dict[str, int] | None = None,
) -> SynchronizedS2Capture:
    encoded, _projection = make_capture(sequence=4)
    packet = split_camera_frame(encoded.frame)
    config = miniature_config()
    rgb = decode_jpeg_rgb(packet.rgb_jpeg, expected_shape=(4, 5))
    depth = decode_depth_png_m(packet.depth_png, expected_shape=(4, 5))
    snapshot = test_map()
    checksum = snapshot.content_sha256
    session_checksum = map_checksum_override or checksum
    session_state = encode_session_state(
        session_id="s2-nav-test",
        status_sequence=8,
        map_revision=2,
        map_content_sha256=session_checksum,
        last_pose_sequence=7,
        map_source_topic="/s2_lidar_slam/map",
        global_odom_source_topic="/s2_lidar_slam/odom",
        global_frame="map",
        base_frame="base_link",
        published_wall_time=4.0,
    )
    nav_context = {
        "schema_version": "dream_s2_camera_nav_context/v1",
        "nav_session_id": "s2-nav-test",
        "map_revision": 2,
        "map_content_sha256": session_checksum,
        "global_frame": "map",
        "base_frame": "base_link",
        "pose_source": "tf_map_to_base_link",
        "capture_reference_stamp": (
            nav_reference_stamp or {"sec": 2, "nanosec": 10}
        ),
        "pose_source_stamp": (
            nav_reference_stamp or {"sec": 2, "nanosec": 10}
        ),
        "pose_capture_delta_sec": 0.0,
        "pose": {
            "position": {"x": 1.0, "y": 2.0, "z": 0.0},
            "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        },
    }
    runtime_capture_stamp = {"sec": 2, "nanosec": 10}
    audit = dict(packet.header["audit"])
    audit["capture_stamp"] = {
        "clock_domain": "host_wall_clock",
        **runtime_capture_stamp,
    }
    audit["nav_context"] = nav_context
    audit["transport_receiver"] = {
        "session_id": "s2cam-test",
        "sequence": 4,
        "peer_ip": "10.11.32.179",
        "received_wall_time": 4.1,
        "wire_rgb_encoding": "jpeg_srgb",
        "wire_depth_encoding": "png_16UC1_mm_zero_invalid",
        "published_rgb_encoding": "rgb8",
        "published_depth_encoding": "32FC1",
        "published_invalid_depth": "nan",
    }
    covariance = [0.0] * 36
    covariance[0] = -1.0
    return SynchronizedS2Capture(
        capture_stamp=runtime_capture_stamp,
        rgb=rgb,
        rgb_encoding="rgb8",
        depth_m=depth,
        depth_encoding="32FC1",
        camera_info=frozen_camera_info(config),
        camera_audit=audit,
        capture_odom={
            "stamp": odom_stamp or runtime_capture_stamp,
            "frame_id": "map",
            "child_frame_id": "base_link",
            "pose": {
                "position": {"x": odom_x, "y": 2.0, "z": 0.0},
                "orientation": {
                    "x": 0.0,
                    "y": 0.0,
                    "z": 0.0,
                    "w": 1.0,
                },
            },
            "pose_covariance": covariance,
        },
        relay_session_state=session_state,
        map_snapshot=snapshot,
    )


class S2Stage1RecordingCoreTest(unittest.TestCase):
    def test_shipped_extrinsic_fails_closed_until_physically_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "not physically validated"):
            load_validated_base_camera_extrinsic(EXTRINSIC_TEMPLATE)

        with tempfile.TemporaryDirectory() as temporary:
            extrinsic = load_validated_base_camera_extrinsic(
                write_valid_extrinsic(Path(temporary))
            )
            self.assertEqual("base_link", extrinsic.parent_frame)
            self.assertEqual("camera_front_optical", extrinsic.child_frame)
            self.assertEqual((4, 4), extrinsic.matrix.shape)
            self.assertRegex(extrinsic.sha256, r"^[0-9a-f]{64}$")

    def test_map_content_checksum_is_stable_and_geometry_sensitive(self) -> None:
        first = test_map()
        second = dataclasses.replace(
            first,
            occupancy=np.asarray([[-1, 0, 100], [0, 1, 100]], dtype=np.int8),
        )
        self.assertEqual(first.content_sha256, first.content_sha256)
        self.assertNotEqual(first.content_sha256, second.content_sha256)

    def test_exact_bundle_builds_pose_without_semantic_fabrication(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            extrinsic = load_validated_base_camera_extrinsic(
                write_valid_extrinsic(Path(temporary))
            )
            validated = validate_synchronized_capture(
                synchronized_capture(),
                camera_config=miniature_config(),
                extrinsic=extrinsic,
            )
        self.assertEqual("s2-nav-test", validated.observation.map_session_id)
        self.assertEqual(2, validated.observation.map_revision)
        self.assertEqual([], validated.observation.proposals)
        self.assertFalse(
            validated.observation.source["semantic_proposals_generated"]
        )
        self.assertEqual(
            "not_run",
            validated.observation.source["semantic_adapter_status"],
        )
        self.assertAlmostEqual(
            1.3,
            float(validated.observation.camera_pose[0, 3]),
            places=6,
        )
        self.assertAlmostEqual(
            0.2,
            float(validated.observation.camera_pose[2, 3]),
            places=6,
        )

    def test_bundle_rejects_map_checksum_pose_stamp_and_pose_value_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            extrinsic = load_validated_base_camera_extrinsic(
                write_valid_extrinsic(Path(temporary))
            )
            with self.assertRaisesRegex(ValueError, "OccupancyGrid content checksum"):
                validate_synchronized_capture(
                    synchronized_capture(map_checksum_override="f" * 64),
                    camera_config=miniature_config(),
                    extrinsic=extrinsic,
                )
            with self.assertRaisesRegex(ValueError, "exact-stamp"):
                validate_synchronized_capture(
                    synchronized_capture(
                        odom_stamp={"sec": 2, "nanosec": 11}
                    ),
                    camera_config=miniature_config(),
                    extrinsic=extrinsic,
                )
            with self.assertRaisesRegex(ValueError, "translation differs"):
                validate_synchronized_capture(
                    synchronized_capture(odom_x=1.1),
                    camera_config=miniature_config(),
                    extrinsic=extrinsic,
                )
            with self.assertRaisesRegex(ValueError, "receiver capture stamp"):
                validate_synchronized_capture(
                    synchronized_capture(
                        nav_reference_stamp={"sec": 1, "nanosec": 10}
                    ),
                    camera_config=miniature_config(),
                    extrinsic=extrinsic,
                )

    def test_writer_outputs_replay_compatible_manifest_and_atomic_assets(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            extrinsic = load_validated_base_camera_extrinsic(
                write_valid_extrinsic(root)
            )
            output = root / "recording"
            writer = ObservationManifestWriter(
                output,
                camera_config=miniature_config(),
                extrinsic=extrinsic,
            )
            record = writer.record(synchronized_capture())
            self.assertEqual(MANIFEST_SCHEMA_VERSION, record["schema_version"])
            self.assertEqual([], record["proposals"])
            self.assertTrue(record["integrity"]["validated_before_commit"])
            self.assertTrue((output / record["rgb_path"]).is_file())
            self.assertTrue((output / record["sparse_depth_path"]).is_file())
            self.assertTrue(
                (
                    output
                    / record["map_metadata"]["occupancy_grid_snapshot_path"]
                ).is_file()
            )
            lines = (output / "observations.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            self.assertEqual(1, len(lines))
            self.assertEqual(record, json.loads(lines[0]))
            with self.assertRaisesRegex(ValueError, "duplicate or reordered"):
                writer.record(synchronized_capture())

            replay_output = root / "replay"
            completed = subprocess.run(
                [
                    sys.executable,
                    str(TOOLS / "s2_stage1_world_model.py"),
                    "--input-jsonl",
                    str(output / "observations.jsonl"),
                    "--output-dir",
                    str(replay_output),
                    "--fixture-classes",
                    "table,bed,shelf",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(0, completed.returncode, completed.stderr)
            summary = json.loads(
                (replay_output / "run_summary.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(1, summary["processed_observations"])
            self.assertEqual(0, summary["authoritative_fixture_count"])


class S2Stage1RecorderSurfaceTest(unittest.TestCase):
    def test_exact_stamp_assembler_never_nearest_neighbor_pairs(self) -> None:
        assembler = ExactStampAssembler(max_pending=3)
        for kind in assembler.KINDS:
            assembler.add(kind, 100, f"{kind}-100")
        self.assertTrue(assembler.ready(100))
        bundle = assembler.pop(100)
        self.assertEqual("rgb-100", bundle["rgb"])

        assembler.add("rgb", 200, "rgb-200")
        assembler.add("depth", 201, "depth-201")
        self.assertFalse(assembler.ready(200))
        self.assertFalse(assembler.ready(201))

    def test_ros_image_decoders_and_audit_key_are_exact(self) -> None:
        header = SimpleNamespace(
            stamp=SimpleNamespace(sec=7, nanosec=11),
            frame_id="camera_front_optical",
        )
        rgb_values = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        rgb_message = SimpleNamespace(
            header=header,
            width=2,
            height=2,
            encoding="rgb8",
            is_bigendian=False,
            step=6,
            data=rgb_values.tobytes(),
        )
        np.testing.assert_array_equal(
            rgb_values,
            rgb_image_array(
                rgb_message,
                width=2,
                height=2,
                frame_id="camera_front_optical",
            ),
        )
        depth_values = np.asarray([[1.0, np.nan], [2.0, 3.0]], dtype="<f4")
        depth_message = SimpleNamespace(
            header=header,
            width=2,
            height=2,
            encoding="32FC1",
            is_bigendian=False,
            step=8,
            data=depth_values.tobytes(),
        )
        np.testing.assert_equal(
            depth_values,
            depth_image_array(
                depth_message,
                width=2,
                height=2,
                frame_id="camera_front_optical",
            ),
        )
        audit = json.dumps(
            {
                "capture_stamp": {
                    "clock_domain": "host_wall_clock",
                    "sec": 7,
                    "nanosec": 11,
                }
            }
        )
        self.assertEqual(7_000_000_011, _audit_capture_key(audit))
        rgb_message.step = 7
        with self.assertRaisesRegex(ValueError, "rgb8 contract"):
            rgb_image_array(
                rgb_message,
                width=2,
                height=2,
                frame_id="camera_front_optical",
            )

    def test_ros_tool_has_subscription_only_surface(self) -> None:
        source = (
            TOOLS / "s2_stage1_observation_recorder.py"
        ).read_text(encoding="utf-8")
        tree = ast.parse(source)
        calls = {
            node.func.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        }
        self.assertIn("create_subscription", calls)
        self.assertFalse(
            {
                "create_publisher",
                "create_client",
                "create_service",
                "send_goal_async",
                "lookup_transform",
            }
            & calls
        )
        for forbidden in (
            "/cmd_vel",
            "ManualMoveCmd",
            "AutoMoveCmd",
            "NavigateToPose",
            "ActionClient",
            "TransformBroadcaster",
        ):
            self.assertNotIn(forbidden, source)
        self.assertIn("semantic adapter as ``not_run``", source)


if __name__ == "__main__":
    unittest.main()
