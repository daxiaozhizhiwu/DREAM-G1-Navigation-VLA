from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools" / "g1_semantic_lidar_alignment.py"
SPEC = importlib.util.spec_from_file_location("g1_semantic_lidar_alignment", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def transformed_pair(
    lidar_xyt: list[float],
    theta: float,
    translation: tuple[float, float],
    *,
    xy_noise: tuple[float, float] = (0.0, 0.0),
    yaw_noise: float = 0.0,
    stamp: float = 0.0,
) -> object:
    cosine, sine = math.cos(theta), math.sin(theta)
    x_value = cosine * lidar_xyt[0] - sine * lidar_xyt[1] + translation[0] + xy_noise[0]
    y_value = sine * lidar_xyt[0] + cosine * lidar_xyt[1] + translation[1] + xy_noise[1]
    return MODULE.PosePair(
        semantic_xyt=[x_value, y_value, lidar_xyt[2] + theta + yaw_noise],
        lidar_xyt=list(lidar_xyt),
        semantic_stamp=stamp,
        lidar_stamp=stamp + 0.03,
        time_skew_sec=0.03,
    )


class G1SemanticLidarAlignmentTest(unittest.TestCase):
    def test_recovers_semantic_from_lidar_on_synthetic_trajectory(self) -> None:
        rng = np.random.default_rng(11)
        theta = 0.41
        translation = (1.25, -0.72)
        samples = []
        for index in range(18):
            lidar = [
                0.16 * index,
                0.42 * math.sin(index * 0.31),
                -0.65 + 0.075 * index,
            ]
            noise = tuple(rng.normal(0.0, 0.006, size=2))
            samples.append(
                transformed_pair(
                    lidar,
                    theta,
                    translation,
                    xy_noise=noise,
                    yaw_noise=float(rng.normal(0.0, 0.006)),
                    stamp=1000.0 + index,
                )
            )

        report = MODULE.fit_semantic_from_lidar(samples, MODULE.AlignmentConfig())

        self.assertTrue(report["valid"])
        self.assertTrue(report["physically_validated"])
        matrix = np.asarray(report["semantic_from_lidar_se2"], dtype=np.float64)
        recovered_theta = math.atan2(matrix[1, 0], matrix[0, 0])
        self.assertAlmostEqual(recovered_theta, theta, delta=0.02)
        np.testing.assert_allclose(matrix[:2, 2], translation, atol=0.03)
        self.assertLess(report["residual"]["position_rmse_m"], 0.03)

    def test_stationary_sequence_is_rejected(self) -> None:
        estimator = MODULE.TrajectoryAlignmentEstimator(MODULE.AlignmentConfig())
        for index in range(20):
            # New timestamps cannot turn repeated stationary readings into a
            # physical frame validation.
            estimator.add_pair(
                [1.0, -0.5, 0.3],
                [0.1, 0.2, -2.7],
                1000.0 + index,
                1000.0 + index + 0.02,
            )

        report = estimator.report()

        self.assertFalse(report["valid"])
        self.assertFalse(report["physically_validated"])
        self.assertEqual(len(estimator.samples), 1)
        self.assertEqual(report["reason"], "insufficient_synchronized_pose_pairs")
        self.assertIsNone(report["semantic_from_lidar"])

    def test_short_translation_without_turn_is_not_physical_validation(self) -> None:
        theta = 0.25
        samples = [
            transformed_pair(
                [0.03 * index, 0.0, 0.1],
                theta,
                (0.7, -0.2),
                stamp=500.0 + index,
            )
            for index in range(10)
        ]

        report = MODULE.fit_semantic_from_lidar(samples, MODULE.AlignmentConfig())

        self.assertFalse(report["valid"])
        self.assertEqual(report["reason"], "insufficient_motion_baseline")
        self.assertIsNone(report["semantic_from_lidar"])

    def test_robust_fit_rejects_pose_outliers(self) -> None:
        rng = np.random.default_rng(27)
        theta = -0.53
        translation = (-0.8, 1.45)
        samples = []
        for index in range(24):
            lidar = [
                0.13 * index,
                0.55 * math.sin(index * 0.24),
                -1.1 + 0.065 * index,
            ]
            samples.append(
                transformed_pair(
                    lidar,
                    theta,
                    translation,
                    xy_noise=tuple(rng.normal(0.0, 0.008, size=2)),
                    yaw_noise=float(rng.normal(0.0, 0.007)),
                    stamp=2000.0 + index,
                )
            )
        for index in (2, 7, 15, 21):
            samples[index].semantic_xyt[0] += 1.5 + 0.1 * index
            samples[index].semantic_xyt[1] -= 1.0
            samples[index].semantic_xyt[2] += 0.8

        report = MODULE.fit_semantic_from_lidar(samples, MODULE.AlignmentConfig())

        self.assertTrue(report["valid"])
        self.assertEqual(report["outlier_count"], 4)
        matrix = np.asarray(report["semantic_from_lidar_se2"], dtype=np.float64)
        self.assertAlmostEqual(math.atan2(matrix[1, 0], matrix[0, 0]), theta, delta=0.025)
        np.testing.assert_allclose(matrix[:2, 2], translation, atol=0.04)

    def test_in_place_turn_is_a_valid_independent_motion_baseline(self) -> None:
        rng = np.random.default_rng(31)
        theta = 0.72
        translation = (0.45, -1.1)
        samples = []
        for index in range(12):
            # Only millimetric position jitter, but a 77-degree turn.
            lidar = [
                float(rng.normal(0.0, 0.002)),
                float(rng.normal(0.0, 0.002)),
                -0.7 + 0.12 * index,
            ]
            samples.append(
                transformed_pair(
                    lidar,
                    theta,
                    translation,
                    xy_noise=tuple(rng.normal(0.0, 0.003, size=2)),
                    yaw_noise=float(rng.normal(0.0, 0.004)),
                    stamp=3000.0 + index,
                )
            )

        report = MODULE.fit_semantic_from_lidar(samples, MODULE.AlignmentConfig())

        self.assertTrue(report["valid"])
        self.assertLess(report["motion_baseline"]["translation_m"], 0.05)
        self.assertGreater(report["motion_baseline"]["yaw_deg"], 35.0)
        matrix = np.asarray(report["semantic_from_lidar_se2"], dtype=np.float64)
        self.assertAlmostEqual(math.atan2(matrix[1, 0], matrix[0, 0]), theta, delta=0.02)
        np.testing.assert_allclose(matrix[:2, 2], translation, atol=0.03)

    def test_large_timestamp_skew_never_enters_trajectory(self) -> None:
        estimator = MODULE.TrajectoryAlignmentEstimator(
            MODULE.AlignmentConfig(max_pair_time_skew_sec=0.5)
        )
        added = estimator.add_pair(
            [1.0, 2.0, 0.2],
            [0.0, 0.0, -0.1],
            100.0,
            101.0,
        )

        self.assertFalse(added)
        self.assertEqual(estimator.samples, [])
        self.assertEqual(estimator.latest_pair_status, "pose_pair_time_skew_above_gate")

    def test_one_stale_semantic_pose_is_not_reused(self) -> None:
        estimator = MODULE.TrajectoryAlignmentEstimator(MODULE.AlignmentConfig())
        self.assertTrue(
            estimator.add_pair([0.0, 0.0, 0.0], [1.0, 1.0, 0.2], 10.0, 10.02)
        )
        added = estimator.add_pair(
            [0.0, 0.0, 0.0],
            [1.4, 1.0, 0.2],
            10.0,
            10.42,
        )

        self.assertFalse(added)
        self.assertEqual(len(estimator.samples), 1)
        self.assertEqual(estimator.latest_pair_status, "duplicate_pose_timestamp")


if __name__ == "__main__":
    unittest.main()
