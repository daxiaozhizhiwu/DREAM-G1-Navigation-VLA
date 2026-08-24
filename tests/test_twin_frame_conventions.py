from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.frame_conventions import (  # noqa: E402
    invert_transform,
    map_from_object,
    matrix_to_quaternion_xyzw,
    pose_matrix,
    sim_from_asset,
    validate_rigid_transform,
)


class TwinFrameConventionTest(unittest.TestCase):
    def test_map_object_chain_uses_left_from_right_order(self) -> None:
        map_T_base = pose_matrix((1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        base_T_camera = pose_matrix((0.0, 2.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        camera_T_object = pose_matrix((0.0, 0.0, 3.0), (0.0, 0.0, 0.0, 1.0))
        result = map_from_object(map_T_base, base_T_camera, camera_T_object)
        np.testing.assert_allclose(result[:3, 3], [1.0, 2.0, 3.0])

    def test_quaternion_round_trip_and_inverse(self) -> None:
        yaw = math.radians(70.0)
        quaternion = (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
        transform = pose_matrix((0.5, -0.2, 1.1), quaternion)
        np.testing.assert_allclose(
            pose_matrix((0.5, -0.2, 1.1), matrix_to_quaternion_xyzw(transform)),
            transform,
            atol=1.0e-8,
        )
        np.testing.assert_allclose(invert_transform(transform) @ transform, np.eye(4))

    def test_sim_asset_applies_alignment_and_asset_origin_offset(self) -> None:
        sim_T_map = pose_matrix((10.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
        map_T_object = pose_matrix((1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0))
        object_T_asset = pose_matrix((0.0, 0.0, -0.1), (0.0, 0.0, 0.0, 1.0))
        result = sim_from_asset(sim_T_map, map_T_object, object_T_asset)
        np.testing.assert_allclose(result[:3, 3], [11.0, 2.0, 2.9])

    def test_reflection_is_not_a_rigid_transform(self) -> None:
        reflected = np.eye(4)
        reflected[0, 0] = -1.0
        with self.assertRaisesRegex(ValueError, "determinant"):
            validate_rigid_transform(reflected)


if __name__ == "__main__":
    unittest.main()
