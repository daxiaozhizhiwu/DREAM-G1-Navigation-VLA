from __future__ import annotations

import json
import math
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.baseline import (  # noqa: E402
    apply_similarity,
    build_baseline_package,
    estimate_similarity_transform,
    verify_baseline_package,
)
from dream.navigation.viewpoint import (  # noqa: E402
    CameraModel,
    load_occupancy_map,
    plan_fixture_viewpoints,
)


class BaselineWorkflowTest(unittest.TestCase):
    def test_similarity_alignment_recovers_metric_transform(self) -> None:
        source = np.asarray(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]],
            dtype=np.float64,
        )
        yaw = 0.4
        rotation = np.asarray(
            [
                [math.cos(yaw), -math.sin(yaw), 0.0],
                [math.sin(yaw), math.cos(yaw), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        target = 1.7 * (source @ rotation.T) + np.asarray([2.0, -1.0, 0.4])
        result = estimate_similarity_transform(source, target)
        self.assertAlmostEqual(result.scale, 1.7, places=7)
        self.assertLess(result.rmse_m, 1.0e-10)
        np.testing.assert_allclose(apply_similarity(source, result.matrix), target, atol=1.0e-9)

    def make_inputs(self, root: Path) -> dict[str, Path]:
        semantic = root / "semantic_map.pkl"
        semantic.write_bytes(b"test semantic map")
        graph = root / "total_scene_graph_latest.json"
        graph.write_text(
            json.dumps(
                {
                    "nodes": {
                        "floor_0": {"node_id": "floor_0", "class_name": "floor", "children": ["table_1"]},
                        "table_1": {
                            "node_id": "table_1",
                            "class_name": "table",
                            "parent_id": "floor_0",
                            "children": ["table_1::local::capture::cup_1"],
                            "bbox_min": [-0.5, -0.4, 0.0],
                            "bbox_max": [0.5, 0.4, 0.8],
                        },
                        "table_1::local::capture::cup_1": {
                            "node_id": "table_1::local::capture::cup_1",
                            "class_name": "cup",
                            "source": "local_fine_grained_image",
                            "parent_id": "table_1",
                            "children": [],
                        },
                    },
                    "edges": [
                        {"parent_id": "floor_0", "child_id": "table_1"},
                        {"parent_id": "table_1", "child_id": "table_1::local::capture::cup_1"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        pgm = root / "source_map.pgm"
        cv2.imwrite(str(pgm), np.full((80, 100), 254, dtype=np.uint8))
        map_yaml = root / "source_map.yaml"
        map_yaml.write_text(
            yaml.safe_dump(
                {
                    "image": str(pgm),
                    "resolution": 0.05,
                    "origin": [-2.5, -2.0, 0.0],
                    "negate": 0,
                    "occupied_thresh": 0.65,
                    "free_thresh": 0.196,
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        return {
            "semantic_map": semantic,
            "scene_graph": graph,
            "nav_map_yaml": map_yaml,
            "nav_map_pgm": pgm,
        }

    def test_baseline_is_immutable_verified_and_strips_fine_objects(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            destination = root / "baseline_v1"
            build_baseline_package(destination, assets=self.make_inputs(root))
            verification = verify_baseline_package(destination)
            self.assertTrue(verification.ok, verification.errors)
            graph = json.loads(
                (destination / "scene_graph/total_scene_graph_latest.json").read_text()
            )
            self.assertNotIn("table_1::local::capture::cup_1", graph["nodes"])
            self.assertEqual(graph["nodes"]["table_1"]["children"], [])
            semantic = destination / "semantic/semantic_map.pkl"
            self.assertFalse(bool(semantic.stat().st_mode & stat.S_IWUSR))
            with self.assertRaises(FileExistsError):
                build_baseline_package(destination, assets=self.make_inputs(root))
            semantic.chmod(semantic.stat().st_mode | stat.S_IWUSR)
            semantic.write_bytes(b"tampered")
            damaged = verify_baseline_package(destination)
            self.assertFalse(damaged.ok)
            self.assertTrue(any("sha256 mismatch" in error for error in damaged.errors))

    def test_prepare_incremental_session_never_writes_inside_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline = root / "baseline_v1"
            build_baseline_package(baseline, assets=self.make_inputs(root))
            output = root / "runs" / "run_001"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools/prepare_g1_incremental_session.py"),
                    "--baseline-package",
                    str(baseline),
                    "--output-dir",
                    str(output),
                    "--fine-grained-policy",
                    "reinspect",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            manifest = json.loads((output / "incremental_session.json").read_text())
            self.assertEqual(manifest["baseline_package_id"], "baseline_v1")
            self.assertTrue(manifest["baseline_integrity_at_start"]["ok"])
            self.assertTrue((output / "overlays/semantic").is_dir())
            self.assertTrue((output / "total_scene_graph_latest.json").is_file())
            with self.assertRaises(subprocess.CalledProcessError):
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "tools/prepare_g1_incremental_session.py"),
                        "--baseline-package",
                        str(baseline),
                        "--output-dir",
                        str(baseline / "forbidden_run"),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

    def test_viewpoint_planner_uses_free_space_and_camera_frustum(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = np.full((240, 240), 254, dtype=np.uint8)
            pgm = root / "map.pgm"
            cv2.imwrite(str(pgm), image)
            map_yaml = root / "map.yaml"
            map_yaml.write_text(
                yaml.safe_dump(
                    {"image": "map.pgm", "resolution": 0.05, "origin": [-6.0, -6.0, 0.0]},
                    sort_keys=False,
                )
            )
            occupancy = load_occupancy_map(map_yaml)
            pitch = math.radians(30.0)
            cosine, sine = math.cos(pitch), math.sin(pitch)
            rotation = np.asarray(
                [[0.0, -sine, cosine], [-1.0, 0.0, 0.0], [0.0, -cosine, -sine]]
            )
            t_base_camera = np.eye(4)
            t_base_camera[:3, :3] = rotation
            t_base_camera[:3, 3] = [0.20, 0.0, 1.50]
            camera = CameraModel(
                width=1280,
                height=720,
                intrinsics=np.asarray([[700.0, 0.0, 640.0], [0.0, 700.0, 360.0], [0.0, 0.0, 1.0]]),
                t_base_camera=t_base_camera,
                image_margin_ratio=0.05,
            )
            fixture = {
                "node_id": "table_1",
                "class_name": "table",
                "bbox_min": [-0.50, -0.40, 0.65],
                "bbox_max": [0.50, 0.40, 0.80],
            }
            result = plan_fixture_viewpoints(
                fixture,
                occupancy,
                camera,
                standoff_m=0.8,
                required_coverage=0.85,
                robot_radius_m=0.3,
                safety_margin_m=0.1,
            )
            self.assertTrue(result["ok"])
            self.assertGreaterEqual(result["combined_surface_coverage"], 0.85)
            self.assertGreater(len(result["selected_viewpoints"]), 0)


if __name__ == "__main__":
    unittest.main()
