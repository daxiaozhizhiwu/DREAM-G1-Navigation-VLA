from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.pose_validation_demo import (  # noqa: E402
    BOTTLE_PARTS,
    BOTTLE_SPECS,
    PHASE_DURATION_SEC,
    create_registration_meshes,
    decode_rgbd_parts,
    encode_rgbd_parts,
    interpolate_bottle_pose,
    scenario_state,
    world_T_camera_cv,
)


class PoseValidationDemoTest(unittest.TestCase):
    def test_camera_pose_is_rigid_and_looks_down(self) -> None:
        transform = world_T_camera_cv()
        np.testing.assert_allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-9)
        self.assertAlmostEqual(1.0, np.linalg.det(transform[:3, :3]), places=9)
        self.assertLess(transform[2, 2], 0.0)

    def test_motion_is_sequential_large_and_returns(self) -> None:
        for index, spec in enumerate(BOTTLE_SPECS):
            initial = interpolate_bottle_pose(spec, 0.0)
            samples = [interpolate_bottle_pose(spec, t) for t in np.linspace(0.0, PHASE_DURATION_SEC, 129)]
            max_distance = max(np.linalg.norm(item[:3, 3] - initial[:3, 3]) for item in samples)
            self.assertGreater(max_distance, 0.35)
            np.testing.assert_allclose(samples[-1], initial, atol=1e-7)
            active, poses, finished = scenario_state(index * PHASE_DURATION_SEC + 8.0)
            self.assertEqual(spec.object_id, active.object_id)
            self.assertFalse(finished)
            moved = [
                object_id
                for object_id, pose in poses.items()
                if np.linalg.norm(
                    pose[:3, 3]
                    - np.asarray(next(item.initial_position_m for item in BOTTLE_SPECS if item.object_id == object_id))
                )
                > 1.0e-5
            ]
            self.assertEqual([spec.object_id], moved)

    def test_registration_meshes_contain_asymmetric_tab(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = create_registration_meshes(directory)
            self.assertEqual({item.object_id for item in BOTTLE_SPECS}, set(paths))
            for path in paths.values():
                self.assertTrue(path.is_file())
                self.assertGreater(path.stat().st_size, 1000)
            self.assertTrue((Path(directory) / "assets.json").is_file())
        self.assertTrue(any(part.suffix == "tab" for part in BOTTLE_PARTS))

    def test_rgbd_transport_round_trip(self) -> None:
        rgb = np.zeros((32, 48, 3), dtype=np.uint8)
        rgb[..., 0] = 180
        depth = np.full((32, 48), 1.234, dtype=np.float32)
        mask = np.zeros((32, 48), dtype=bool)
        mask[4:20, 7:31] = True
        parts = encode_rgbd_parts({"seq": 7}, rgb, depth, mask)
        header, decoded_rgb, decoded_depth, decoded_mask = decode_rgbd_parts(parts)
        self.assertEqual(7, header["seq"])
        self.assertEqual(rgb.shape, decoded_rgb.shape)
        self.assertLess(float(np.mean(np.abs(decoded_rgb.astype(float) - rgb.astype(float)))), 3.0)
        np.testing.assert_allclose(depth, decoded_depth, atol=0.0011)
        np.testing.assert_array_equal(mask, decoded_mask)


if __name__ == "__main__":
    unittest.main()
