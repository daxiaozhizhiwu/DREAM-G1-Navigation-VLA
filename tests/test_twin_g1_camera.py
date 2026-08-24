from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from dream.twin.g1_camera import (
    G1CameraExtrinsic,
    load_g1_camera_extrinsic,
    reference_T_camera_from_rgbd_header,
)


class G1CameraTransformTest(unittest.TestCase):
    def test_unvalidated_config_is_rejected_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "camera.yaml"
            path.write_text(
                """calibration:\n  status: candidate\n  physically_validated_complete_6dof: false\nextrinsics:\n  base_to_camera:\n    matrix:\n      - [1, 0, 0, 0.2]\n      - [0, 1, 0, 0.0]\n      - [0, 0, 1, 1.0]\n      - [0, 0, 0, 1]\n""",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "not marked physically_validated"):
                load_g1_camera_extrinsic(path)
            loaded = load_g1_camera_extrinsic(path, allow_unvalidated=True)
            self.assertFalse(loaded.physically_validated_complete_6dof)

    def test_composes_pose_and_checks_timestamp(self) -> None:
        base_T_camera = np.eye(4)
        base_T_camera[:3, 3] = [0.2, 0.0, 1.0]
        extrinsic = G1CameraExtrinsic(
            base_T_camera=base_T_camera,
            source_path="fixture",
            source_sha256="fixture",
            status="fixture",
            physically_validated_complete_6dof=True,
        )
        map_T_base = np.eye(4)
        map_T_base[:3, 3] = [2.0, 3.0, 0.0]
        header = {
            "base_pose_matrix": map_T_base.tolist(),
            "base_pose_stamp_sec": 10.02,
            "rgb_stamp": {"sec": 10, "nanosec": 0},
        }
        result, delta = reference_T_camera_from_rgbd_header(
            header,
            extrinsic,
            max_pose_delta_sec=0.05,
        )
        np.testing.assert_allclose(result[:3, 3], [2.2, 3.0, 1.0])
        self.assertAlmostEqual(delta, 0.02)
        with self.assertRaisesRegex(ValueError, "timestamp delta"):
            reference_T_camera_from_rgbd_header(header, extrinsic, max_pose_delta_sec=0.01)

    def test_missing_base_pose_does_not_silently_use_identity(self) -> None:
        extrinsic = G1CameraExtrinsic(
            base_T_camera=np.eye(4),
            source_path="fixture",
            source_sha256="fixture",
            status="fixture",
            physically_validated_complete_6dof=True,
        )
        with self.assertRaisesRegex(ValueError, "no synchronized base_pose_matrix"):
            reference_T_camera_from_rgbd_header(
                {"rgb_stamp": {"sec": 10, "nanosec": 0}},
                extrinsic,
            )


if __name__ == "__main__":
    unittest.main()
