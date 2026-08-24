from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from dream.simulation.rgbd_frame_guard import (  # noqa: E402
    camera_pose_delta,
    compare_depth_frames,
    evaluate_stale_rgbd_frame,
)
from live_simulated_dream_mapping import (  # noqa: E402
    GracefulStopRequested,
    wait_for_frame_marker,
)


def camera_pose(*, x: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
    yaw = math.radians(yaw_deg)
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = np.asarray(
        [
            [math.cos(yaw), -math.sin(yaw), 0.0],
            [math.sin(yaw), math.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    pose[0, 3] = x
    return pose


class RgbdFrameGuardTest(unittest.TestCase):
    def setUp(self) -> None:
        y, x = np.mgrid[0:48, 0:64]
        self.depth = (1.0 + x * 0.002 + y * 0.003).astype(np.float32)

    def test_pose_delta_reports_translation_and_geodesic_rotation(self) -> None:
        delta = camera_pose_delta(camera_pose(), camera_pose(x=0.20, yaw_deg=90.0))
        self.assertAlmostEqual(0.20, delta["translation_m"], places=5)
        self.assertAlmostEqual(90.0, delta["rotation_deg"], places=4)

    def test_identical_depth_after_pure_translation_is_rejected(self) -> None:
        result = evaluate_stale_rgbd_frame(
            self.depth,
            self.depth.copy(),
            camera_pose(),
            camera_pose(x=0.20),
        )
        self.assertTrue(result["reject"])
        self.assertTrue(result["pose_changed_significantly"])
        self.assertTrue(result["depth_duplicate"])
        self.assertEqual("significant_pose_change_with_repeated_depth", result["reason"])
        self.assertFalse(result["ground_truth_used"])

    def test_identical_depth_after_rotation_is_rejected(self) -> None:
        result = evaluate_stale_rgbd_frame(
            self.depth,
            self.depth.copy(),
            camera_pose(),
            camera_pose(yaw_deg=15.0),
        )
        self.assertTrue(result["reject"])
        self.assertGreaterEqual(result["pose_delta"]["rotation_deg"], 14.99)

    def test_stationary_repeated_frame_is_not_rejected(self) -> None:
        result = evaluate_stale_rgbd_frame(
            self.depth,
            self.depth.copy(),
            camera_pose(),
            camera_pose(x=0.01, yaw_deg=1.0),
        )
        self.assertFalse(result["reject"])
        self.assertTrue(result["depth_duplicate"])
        self.assertEqual("pose_change_below_guard_threshold", result["reason"])

    def test_updated_depth_after_large_motion_is_accepted(self) -> None:
        current = self.depth + 0.02
        result = evaluate_stale_rgbd_frame(
            self.depth,
            current,
            camera_pose(),
            camera_pose(x=0.20, yaw_deg=20.0),
        )
        self.assertFalse(result["reject"])
        self.assertFalse(result["depth_duplicate"])
        self.assertEqual("depth_updated_after_pose_change", result["reason"])

    def test_submillimeter_render_noise_remains_near_duplicate(self) -> None:
        rng = np.random.default_rng(7)
        current = self.depth + rng.normal(0.0, 0.0002, self.depth.shape).astype(np.float32)
        comparison = compare_depth_frames(self.depth, current)
        self.assertTrue(comparison["depth_duplicate"])
        self.assertGreaterEqual(comparison["close_pixel_ratio"], 0.995)
        self.assertLess(comparison["depth_mae_m"], 0.001)

    def test_invalid_background_cannot_create_duplicate_evidence(self) -> None:
        previous = np.zeros((100, 100), dtype=np.float32)
        current = previous.copy()
        previous[:2, :2] = 1.0
        current[:2, :2] = 1.0
        comparison = compare_depth_frames(previous, current)
        self.assertFalse(comparison["depth_duplicate"])
        self.assertLess(comparison["compared_pixel_ratio"], 0.05)

    def test_first_frame_is_always_accepted(self) -> None:
        result = evaluate_stale_rgbd_frame(
            None,
            self.depth,
            None,
            camera_pose(),
        )
        self.assertFalse(result["reject"])
        self.assertEqual("no_previous_frame", result["reason"])

    def test_mapper_wait_stops_immediately_when_adapter_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            capture_dir = Path(tmp)
            (capture_dir / "stale_rgbd_capture_failure.json").write_text(
                "{}\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(
                GracefulStopRequested, "refused to publish an unresolved stale RGB-D"
            ):
                wait_for_frame_marker(
                    capture_dir=capture_dir,
                    frame_idx=24,
                    timeout_s=5.0,
                    require_marker=True,
                )


if __name__ == "__main__":
    unittest.main()
