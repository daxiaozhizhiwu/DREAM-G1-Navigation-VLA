from __future__ import annotations

import json
import sys
import tempfile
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

from dream.s2_camera_standardization import (  # noqa: E402
    MatchedSourcePair,
    SourceStampMatcher,
    TimedSample,
    build_pair_audit,
    project_sparse_depth,
)
from s2_camera_standardizer import (  # noqa: E402
    copy_cloud_message,
    copy_image_message,
    load_runtime_settings,
    make_camera_info_message,
    make_depth_message,
    make_ros_stamp,
)


CONFIG = ROOT / "configs" / "robots" / "s2_real_stage1.yaml"
AUDIT_SAMPLE = ROOT / "audits" / "s2_live_20260730" / "rgb_cloud_pair_a"


class SourceStampMatcherTest(unittest.TestCase):
    def test_pairing_uses_source_clock_not_host_arrival_order(self) -> None:
        matcher = SourceStampMatcher(max_delta_ns=20_000_000, queue_size=8)
        image = TimedSample(
            source_stamp_ns=10_000_000_000,
            received_host_ns=200_000_000_000,
            payload="rgb",
        )
        cloud = TimedSample(
            source_stamp_ns=10_005_000_000,
            received_host_ns=100_000_000_000,
            payload="cloud",
        )
        self.assertIsNone(matcher.add_image(image))
        pair = matcher.add_cloud(cloud)
        self.assertIsNotNone(pair)
        assert pair is not None
        self.assertEqual("rgb", pair.image.payload)
        self.assertEqual("cloud", pair.cloud.payload)
        self.assertEqual(5_000_000, pair.source_delta_ns)
        self.assertEqual(100_000_000_000, pair.host_receive_delta_ns)
        self.assertEqual(0, matcher.pending_images)
        self.assertEqual(0, matcher.pending_clouds)

    def test_messages_are_one_to_one_and_old_unmatchable_samples_drop(self) -> None:
        matcher = SourceStampMatcher(max_delta_ns=2, queue_size=4)
        self.assertIsNone(
            matcher.add_image(TimedSample(10, 100, payload="too-old-image"))
        )
        self.assertIsNone(matcher.add_cloud(TimedSample(20, 101, payload="cloud")))
        self.assertEqual(1, matcher.dropped_images)
        pair = matcher.add_image(TimedSample(21, 102, payload="matched-image"))
        self.assertIsNotNone(pair)
        assert pair is not None
        self.assertEqual("matched-image", pair.image.payload)
        self.assertEqual("cloud", pair.cloud.payload)
        self.assertIsNone(
            matcher.add_image(TimedSample(21, 103, payload="cannot-reuse-cloud"))
        )


class SparseDepthProjectionTest(unittest.TestCase):
    def test_z_buffer_keeps_nearest_and_unobserved_pixels_are_nan(self) -> None:
        K = np.asarray([[10.0, 0.0, 2.0], [0.0, 10.0, 1.0], [0.0, 0.0, 1.0]])
        xyz = np.asarray(
            [
                [0.0, 0.0, 2.0],
                [0.0, 0.0, 1.0],
                [0.1, 0.0, 1.0],
                [np.nan, 0.0, 1.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=np.float32,
        )
        result = project_sparse_depth(
            xyz,
            width=5,
            height=3,
            K=K,
            min_depth_m=0.1,
            max_depth_m=3.0,
        )
        self.assertEqual(np.float32, result.depth_m.dtype)
        self.assertEqual((3, 5), result.depth_m.shape)
        self.assertAlmostEqual(1.0, float(result.depth_m[1, 2]))
        self.assertAlmostEqual(1.0, float(result.depth_m[1, 3]))
        self.assertTrue(np.isnan(result.depth_m[0, 0]))
        self.assertEqual(5, result.input_points)
        self.assertEqual(4, result.finite_points)
        self.assertEqual(3, result.range_valid_points)
        self.assertEqual(3, result.projected_in_bounds)
        self.assertEqual(2, result.observed_pixels)
        self.assertEqual(1, result.z_buffer_collisions)

    def test_frozen_s2_audit_sample_projects_without_depth_completion(self) -> None:
        settings = load_runtime_settings(CONFIG)
        xyz = np.load(AUDIT_SAMPLE / "camera_points.npz")["xyz"]
        result = project_sparse_depth(
            xyz,
            width=settings.width,
            height=settings.height,
            K=settings.K,
            point_axes=settings.point_axes,
            min_depth_m=settings.min_depth_m,
            max_depth_m=settings.max_depth_m,
        )
        metadata = json.loads(
            (AUDIT_SAMPLE / "metadata.json").read_text(encoding="utf-8")
        )
        self.assertEqual(metadata["cloud"]["point_count"], result.input_points)
        self.assertEqual(2114, result.projected_in_bounds)
        self.assertEqual(2114, result.observed_pixels)
        self.assertEqual(2114, int(np.count_nonzero(np.isfinite(result.depth_m))))
        self.assertGreater(int(np.count_nonzero(np.isnan(result.depth_m))), 250_000)


class CameraContractTest(unittest.TestCase):
    def test_frozen_stage1_config_is_read_only_and_standardized(self) -> None:
        settings = load_runtime_settings(CONFIG)
        self.assertEqual("32FC1", yaml.safe_load(CONFIG.read_text())["camera"]["standardization"]["depth_encoding"])
        self.assertEqual("camera_front_optical", settings.standardized_frame_id)
        self.assertEqual(2.0, settings.max_publish_hz)
        self.assertEqual(
            "/driver/camera/camera_front/image/Data", settings.rgb_topic
        )
        self.assertEqual(5, len(settings.distortion))
        self.assertEqual(64, len(settings.calibration_sha256))

    def test_loader_refuses_motion_authorization(self) -> None:
        payload = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        payload["motion_authorized"] = True
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unsafe.yaml"
            path.write_text(
                yaml.safe_dump(payload, sort_keys=False),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "motion_authorized"):
                load_runtime_settings(path)

    def test_audit_preserves_both_source_stamps_and_one_host_stamp(self) -> None:
        projection = project_sparse_depth(
            np.asarray([[0.0, 0.0, 1.0]], dtype=np.float32),
            width=3,
            height=3,
            K=np.asarray([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]),
        )
        pair = MatchedSourcePair(
            image=TimedSample(1_000_000_010, 2_000_000_020, payload=None),
            cloud=TimedSample(1_000_000_012, 2_000_000_030, payload=None),
        )
        audit = build_pair_audit(
            sequence=7,
            pair=pair,
            capture_host_ns=3_000_000_040,
            standardized_frame_id="camera_front_optical",
            rgb_topic="/raw/rgb",
            cloud_topic="/raw/points",
            output_topics={"rgb": "/standard/rgb"},
            calibration_sha256="a" * 64,
            projection=projection,
        )
        self.assertEqual(7, audit["sequence"])
        self.assertEqual(
            {"sec": 1, "nanosec": 10},
            audit["pairing"]["rgb_source_stamp"],
        )
        self.assertEqual(
            {"sec": 1, "nanosec": 12},
            audit["pairing"]["cloud_source_stamp"],
        )
        self.assertEqual(2.0e-9, audit["pairing"]["source_delta_sec"])
        self.assertEqual(3, audit["capture_stamp"]["sec"])
        self.assertEqual(40, audit["capture_stamp"]["nanosec"])
        self.assertFalse(audit["depth"]["completion_applied"])
        self.assertEqual("nan", audit["depth"]["invalid_value"])

    def test_standard_ros_messages_share_capture_stamp_and_optical_frame(self) -> None:
        from sensor_msgs.msg import Image, PointCloud2, PointField

        settings = load_runtime_settings(CONFIG)
        stamp = make_ros_stamp(3_000_000_040)

        source_image = Image()
        source_image.height = 1
        source_image.width = 2
        source_image.encoding = "bgr8"
        source_image.step = 6
        source_image.data = bytes(range(6))
        rgb = copy_image_message(
            source_image,
            stamp,
            settings.standardized_frame_id,
        )

        depth_array = np.asarray([[1.25, np.nan]], dtype=np.float32)
        depth = make_depth_message(
            depth_array,
            stamp,
            settings.standardized_frame_id,
        )
        decoded_depth = np.frombuffer(depth.data, dtype="<f4").reshape(1, 2)

        info = make_camera_info_message(
            stamp=stamp,
            frame_id=settings.standardized_frame_id,
            width=settings.width,
            height=settings.height,
            K=settings.K,
            distortion_model=settings.distortion_model,
            distortion=settings.distortion,
        )

        source_cloud = PointCloud2()
        source_cloud.height = 1
        source_cloud.width = 1
        source_cloud.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        source_cloud.point_step = 12
        source_cloud.row_step = 12
        source_cloud.data = np.asarray([[0.0, 0.0, 1.0]], dtype="<f4").tobytes()
        cloud = copy_cloud_message(
            source_cloud,
            stamp,
            settings.standardized_frame_id,
        )

        for message in (rgb, depth, info, cloud):
            self.assertEqual(3, message.header.stamp.sec)
            self.assertEqual(40, message.header.stamp.nanosec)
            self.assertEqual(
                "camera_front_optical",
                message.header.frame_id,
            )
        self.assertEqual("32FC1", depth.encoding)
        self.assertAlmostEqual(1.25, float(decoded_depth[0, 0]))
        self.assertTrue(np.isnan(decoded_depth[0, 1]))
        self.assertEqual(settings.K.reshape(-1).tolist(), list(info.k))
        self.assertEqual(source_cloud.data, cloud.data)


if __name__ == "__main__":
    unittest.main()
