from __future__ import annotations

import hashlib
import math
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.sim_map_calibration import (  # noqa: E402
    SimMapCalibration,
    fit_sim_T_map,
    transform_points,
)


class SimMapCalibrationTest(unittest.TestCase):
    def test_kabsch_recovers_unit_scale_se3(self) -> None:
        points = np.asarray(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.2], [0.0, 0.0, 1.0]]
        )
        yaw = 0.4
        expected = np.eye(4)
        expected[:3, :3] = [
            [math.cos(yaw), -math.sin(yaw), 0.0],
            [math.sin(yaw), math.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ]
        expected[:3, 3] = [1.2, -0.7, 0.3]
        target = transform_points(expected, points)
        actual, residuals = fit_sim_T_map(points, target)
        np.testing.assert_allclose(expected, actual, atol=1e-10)
        np.testing.assert_allclose(residuals, 0.0, atol=1e-10)

    def test_collinear_landmarks_are_rejected(self) -> None:
        points = [[0, 0, 0], [1, 0, 0], [2, 0, 0]]
        with self.assertRaisesRegex(ValueError, "non-collinear"):
            fit_sim_T_map(points, points)

    def test_calibration_rejects_non_unit_scale_metadata(self) -> None:
        value = SimMapCalibration(
            calibration_id="cal",
            sim_T_map=np.eye(4),
            correspondence_count=3,
            rmse_m=0.0,
            median_error_m=0.0,
            max_error_m=0.0,
            method="rigid_kabsch_se3",
            source_sha256=hashlib.sha256(b"x").hexdigest(),
            created_at_ns=1,
        ).to_dict()
        value["scale"] = 2.0
        with self.assertRaisesRegex(ValueError, "cannot contain scale"):
            SimMapCalibration.from_dict(value)


if __name__ == "__main__":
    unittest.main()
