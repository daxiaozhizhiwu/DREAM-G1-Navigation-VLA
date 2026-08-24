import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dream.navigation.lidar_occupancy import (  # noqa: E402
    SparseLidarOccupancy,
    lidar_navigation_readiness,
)


class SimulatedLidarOccupancyTest(unittest.TestCase):
    def test_navigation_waits_until_occupied_hits_can_be_confirmed(self) -> None:
        first = lidar_navigation_readiness(
            accumulated_frames=1,
            min_occupied_hits=2,
            configured_warmup_frames=3,
        )
        ready = lidar_navigation_readiness(
            accumulated_frames=3,
            min_occupied_hits=2,
            configured_warmup_frames=3,
        )
        self.assertFalse(first["ready"])
        self.assertEqual(3, first["required_frames"])
        self.assertTrue(ready["ready"])
        self.assertFalse(ready["ground_truth_used"])

    def test_live_accumulator_uses_scan_and_pose(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scan_path = root / "scan.npy"
            pose_path = root / "pose.npy"
            np.save(scan_path, np.asarray([1.0, 2.0, 1.0, 2.0], dtype=np.float32))
            np.save(pose_path, np.eye(4, dtype=np.float32))
            frame = {
                "lidar": {
                    "scan_path": str(scan_path),
                    "pose_path": str(pose_path),
                    "min_range_m": 0.1,
                    "max_range_m": 2.0,
                    "horizontal_fov_deg": 360.0,
                }
            }
            occupancy = SparseLidarOccupancy(
                resolution_m=0.05,
                min_occupied_hits=1,
                ray_stride=1,
            )
            self.assertTrue(occupancy.update_frame(frame))
            pgm, display, metadata = occupancy.render(padding_m=0.1)
            self.assertEqual(1, metadata["frames"])
            self.assertEqual(4, metadata["rays"])
            self.assertFalse(metadata["ground_truth_traversability_used"])
            self.assertGreater(metadata["occupied_cells"], 0)
            self.assertGreater(metadata["observed_free_cells"], 0)
            self.assertEqual((*pgm.shape, 3), display.shape)
            self.assertIn(0, pgm)
            self.assertIn(254, pgm)

            obstacles, explored, history, grid_origin, planning = occupancy.planning_grid(
                padding_m=0.1,
                obstacle_inflation_m=0.05,
            )
            self.assertEqual(obstacles.shape, explored.shape)
            self.assertEqual(obstacles.shape, history.shape)
            self.assertEqual((2,), grid_origin.shape)
            self.assertGreater(np.count_nonzero(explored & ~obstacles), 0)
            self.assertGreater(np.count_nonzero(obstacles), planning["occupied_cells"])
            origin_cell = np.rint(grid_origin).astype(int)
            self.assertTrue(explored[origin_cell[0], origin_cell[1]])
            world_xy = (origin_cell.astype(np.float32) - grid_origin) * occupancy.resolution_m
            np.testing.assert_allclose(world_xy, np.zeros(2), atol=occupancy.resolution_m)

            raw_obstacles, _, _, raw_origin, raw_planning = occupancy.planning_grid(
                padding_m=0.1,
                obstacle_inflation_m=0.0,
            )
            self.assertEqual(obstacles.shape, raw_obstacles.shape)
            np.testing.assert_array_equal(grid_origin, raw_origin)
            self.assertTrue(np.all(~raw_obstacles | obstacles))
            self.assertEqual(0.0, raw_planning["planning_obstacle_inflation_m"])

    def test_scan_and_pose_create_sensor_derived_map(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capture = root / "capture"
            scan_dir = capture / "lidar/scan"
            pose_dir = capture / "lidar/pose"
            scan_dir.mkdir(parents=True)
            pose_dir.mkdir(parents=True)
            frames = []
            for index, x in enumerate((0.0, 0.05)):
                scan_path = scan_dir / f"{index:06d}.npy"
                pose_path = pose_dir / f"{index:06d}.npy"
                np.save(scan_path, np.asarray([2.0, 4.0, 2.0, 4.0], dtype=np.float32))
                pose = np.eye(4, dtype=np.float32)
                pose[0, 3] = x
                np.save(pose_path, pose)
                frames.append(
                    {
                        "lidar": {
                            "scan_path": str(scan_path),
                            "pose_path": str(pose_path),
                            "min_range_m": 0.1,
                            "max_range_m": 4.0,
                            "horizontal_fov_deg": 360.0,
                        }
                    }
                )
            (capture / "frames.json").write_text(json.dumps({"frames": frames}), encoding="utf-8")
            output = root / "navigation"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools/build_simulated_lidar_occupancy.py"),
                    "--capture-dir",
                    str(capture),
                    "--output-dir",
                    str(output),
                    "--resolution",
                    "0.05",
                    "--min-occupied-hits",
                    "1",
                ],
                check=True,
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            metadata = json.loads((output / "lidar_occupancy_metadata.json").read_text(encoding="utf-8"))
            map_yaml = yaml.safe_load((output / "map.yaml").read_text(encoding="utf-8"))
            pixels = np.asarray(Image.open(output / "map.pgm"))
            self.assertFalse(metadata["ground_truth_traversability_used"])
            self.assertEqual(metadata["frames"], 2)
            self.assertGreater(metadata["free_cells"], 0)
            self.assertGreater(metadata["occupied_cells"], 0)
            self.assertEqual(map_yaml["resolution"], 0.05)
            self.assertIn(0, pixels)
            self.assertIn(254, pixels)


if __name__ == "__main__":
    unittest.main()
