from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "g1_occupancy_grid_exporter",
    ROOT / "tools" / "g1_occupancy_grid_exporter.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class OccupancyGridExporterTest(unittest.TestCase):
    def test_auto_yaw_accepts_vendor_orientation_w(self) -> None:
        class Orientation:
            x = 0.0
            y = 0.0
            z = 0.0
            w = 0.42

        self.assertAlmostEqual(MODULE.odometry_yaw(Orientation(), "auto"), 0.42)

    def test_ros_grid_is_thresholded_and_vertically_flipped(self) -> None:
        # ROS rows begin at the map's bottom; PGM rows begin at the top.
        values = [0, 100, -1, 50]
        image = MODULE.occupancy_grid_to_image(values, 2, 2)
        np.testing.assert_array_equal(
            image,
            np.asarray([[205, 205], [254, 0]], dtype=np.uint8),
        )
        self.assertTrue(MODULE.pgm_bytes(image).startswith(b"P5\n2 2\n255\n"))

    def test_pose_plausibility_rejects_large_position_and_jump(self) -> None:
        self.assertEqual(
            MODULE.pose_plausibility_reason(
                [0.2, -0.1, 0.0],
                10.0,
                None,
                max_abs_position_m=100.0,
                max_pose_speed_mps=5.0,
            ),
            "ok",
        )
        self.assertEqual(
            MODULE.pose_plausibility_reason(
                [38.0, -2016.0, 0.0],
                11.0,
                (10.0, [0.2, -0.1, 0.0]),
                max_abs_position_m=100.0,
                max_pose_speed_mps=5.0,
            ),
            "pose_outside_absolute_limit",
        )
        self.assertEqual(
            MODULE.pose_plausibility_reason(
                [8.0, 0.0, 0.0],
                11.0,
                (10.0, [0.0, 0.0, 0.0]),
                max_abs_position_m=100.0,
                max_pose_speed_mps=5.0,
            ),
            "pose_jump_too_fast",
        )

    def test_fresh_odometry_wins_over_stale_but_available_tf(self) -> None:
        selected = MODULE.freshest_pose_candidate(
            ([1.0, 2.0, 0.1], "tf", 10.0),
            ([1.1, 2.1, 0.2], "odom_same_map_frame", 12.5),
        )
        self.assertEqual(selected, ([1.1, 2.1, 0.2], "odom_same_map_frame", 12.5))

    def test_freshest_pose_candidate_handles_missing_sources(self) -> None:
        self.assertEqual(
            MODULE.freshest_pose_candidate(None, ([0.0, 0.0, 0.0], "odom", 4.0)),
            ([0.0, 0.0, 0.0], "odom", 4.0),
        )
        self.assertEqual(
            MODULE.freshest_pose_candidate(None, None),
            (None, "unavailable", None),
        )

    def test_outlier_filter_removes_free_space_speckle_but_preserves_wall(self) -> None:
        image = np.full((9, 12), 254, dtype=np.uint8)
        image[4, 1] = 0
        image[2:7, 7] = 0
        filtered, stats = MODULE.filter_occupied_outliers(
            image,
            radius_cells=2,
            min_support_cells=3,
            max_component_cells=2,
        )
        self.assertEqual(int(filtered[4, 1]), 254)
        np.testing.assert_array_equal(filtered[2:7, 7], np.zeros(5, dtype=np.uint8))
        self.assertEqual(stats["occupied_cells_raw"], 6)
        self.assertEqual(stats["occupied_cells_filtered"], 5)

    def test_outlier_filter_keeps_uncertain_obstacle_at_unknown_boundary(self) -> None:
        image = np.full((7, 7), 254, dtype=np.uint8)
        image[:, 0] = 205
        image[3, 1] = 0
        filtered, _ = MODULE.filter_occupied_outliers(
            image,
            radius_cells=2,
            min_support_cells=3,
            max_component_cells=2,
        )
        self.assertEqual(int(filtered[3, 1]), 0)


if __name__ == "__main__":
    unittest.main()
