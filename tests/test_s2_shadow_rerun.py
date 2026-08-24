from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.s2_shadow_rerun import (  # noqa: E402
    VoxelColorAccumulator,
    empty_relation_graph,
    load_display_extrinsic,
    load_semantic_display_state,
    load_shadow_navigation_state,
    navigation_queue_markdown,
    occupancy_grid_to_rgb,
    occupancy_world_layers,
    project_sparse_rgbd_to_map,
    render_relation_hierarchy,
)


class S2ShadowRerunTest(unittest.TestCase):
    def test_sparse_projection_uses_only_measured_depth(self) -> None:
        rgb = np.asarray(
            [
                [[10, 20, 30], [40, 50, 60]],
                [[70, 80, 90], [100, 110, 120]],
            ],
            dtype=np.uint8,
        )
        depth = np.asarray([[1.0, np.nan], [0.0, 2.0]], dtype=np.float32)
        intrinsics = np.asarray(
            [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        transform = np.eye(4, dtype=np.float64)
        transform[:3, 3] = [1.0, 2.0, 3.0]
        points, colors, health = project_sparse_rgbd_to_map(
            rgb,
            depth,
            intrinsics,
            transform,
        )
        self.assertEqual((2, 3), points.shape)
        np.testing.assert_allclose(points[0], [1.0, 2.0, 4.0])
        np.testing.assert_allclose(points[1], [2.0, 3.0, 5.0])
        np.testing.assert_array_equal(colors, [[10, 20, 30], [100, 110, 120]])
        self.assertEqual(2, health["valid_pixels"])
        self.assertEqual(0.5, health["coverage"])

    def test_voxel_accumulator_is_bounded(self) -> None:
        accumulator = VoxelColorAccumulator(voxel_size_m=0.1, max_points=2)
        accumulator.update(
            np.asarray([[0.01, 0, 0], [0.02, 0, 0]], dtype=np.float32),
            np.asarray([[1, 2, 3], [4, 5, 6]], dtype=np.uint8),
        )
        self.assertEqual(1, len(accumulator))
        accumulator.update(
            np.asarray([[0.2, 0, 0], [0.4, 0, 0]], dtype=np.float32),
            np.asarray([[7, 8, 9], [10, 11, 12]], dtype=np.uint8),
        )
        self.assertEqual(2, len(accumulator))
        points, colors = accumulator.arrays()
        self.assertEqual((2, 3), points.shape)
        self.assertEqual((2, 3), colors.shape)

    def test_unvalidated_extrinsic_requires_explicit_display_override(self) -> None:
        payload = {
            "parent_frame": "base_link",
            "child_frame": "camera_front_optical",
            "translation_m": [0.3, 0.0, 0.2],
            "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
            "physically_validated": False,
            "calibration_id": "candidate",
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "extrinsic.yaml"
            path.write_text(yaml.safe_dump(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not physically validated"):
                load_display_extrinsic(path)
            extrinsic = load_display_extrinsic(
                path,
                allow_unvalidated=True,
            )
        self.assertFalse(extrinsic.physically_validated)
        self.assertIn("UNVALIDATED", extrinsic.warning)
        np.testing.assert_allclose(extrinsic.matrix[:3, 3], [0.3, 0.0, 0.2])

    def test_occupancy_rendering_and_world_coordinates(self) -> None:
        grid = np.asarray([[-1, 0], [50, 100]], dtype=np.int16)
        image = occupancy_grid_to_rgb(grid, flip_vertical=False)
        np.testing.assert_array_equal(image[0, 0], [42, 45, 52])
        np.testing.assert_array_equal(image[0, 1], [238, 238, 238])
        np.testing.assert_array_equal(image[1, 0], [244, 178, 62])
        np.testing.assert_array_equal(image[1, 1], [235, 55, 55])
        free, occupied = occupancy_world_layers(
            grid,
            resolution_m=0.5,
            origin_xy=(1.0, -1.0),
        )
        np.testing.assert_allclose(free[0], [1.75, -0.75, -0.025])
        np.testing.assert_allclose(occupied[0], [1.75, -0.25, 0.025])

    def test_missing_semantics_is_explicitly_empty_not_fabricated(self) -> None:
        state = load_semantic_display_state(None)
        self.assertEqual("not_run", state["status"])
        self.assertEqual({"floor_0"}, set(state["graph"]["nodes"]))
        self.assertEqual([], state["queue"])
        image = render_relation_hierarchy(state)
        self.assertGreaterEqual(image.shape[1], 960)
        self.assertEqual(3, image.shape[2])

    def test_candidate_is_not_promoted_into_authoritative_graph(self) -> None:
        graph = empty_relation_graph()
        graph.update(
            {
                "schema_version": "dream/s2-stage1-coarse-relation-graph/v1",
                "authoritative_only": True,
                "ground_truth_used": False,
            }
        )
        queue = {
            "schema_version": "dream/s2-stage1-suggested-inspection-queue/v1",
            "advisory_only": True,
            "motion_authorized": False,
            "contains_navigation_commands": False,
            "ground_truth_used": False,
            "items": [
                {
                    "track_id": "table_1",
                    "class_name": "table",
                    "seen_checks": 1,
                    "required_confirmations": 3,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "relation_graph_latest.json").write_text(
                json.dumps(graph),
                encoding="utf-8",
            )
            (directory / "suggested_inspection_queue_latest.json").write_text(
                json.dumps(queue),
                encoding="utf-8",
            )
            state = load_semantic_display_state(directory)
        self.assertEqual("candidate", state["status"])
        self.assertEqual({"floor_0"}, set(state["graph"]["nodes"]))
        self.assertEqual("table_1", state["queue"][0]["track_id"])
        markdown = navigation_queue_markdown(
            state,
            load_shadow_navigation_state(None),
        )
        self.assertIn("not dispatched", markdown)

    def test_semantic_loader_rejects_gt_or_motion_queue(self) -> None:
        graph = empty_relation_graph()
        queue = {
            "advisory_only": True,
            "motion_authorized": True,
            "contains_navigation_commands": False,
            "ground_truth_used": False,
            "items": [],
        }
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "relation_graph_latest.json").write_text(
                json.dumps(graph),
                encoding="utf-8",
            )
            (directory / "suggested_inspection_queue_latest.json").write_text(
                json.dumps(queue),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "authorizes motion"):
                load_semantic_display_state(directory)

    def test_navigation_file_must_be_explicit_shadow_and_never_sent(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "nav.json"
            path.write_text(
                json.dumps(
                    {
                        "ground_truth_used": False,
                        "shadow_only": True,
                        "motion_authorized": False,
                        "dispatch_enabled": False,
                        "sent_to_robot": False,
                        "mode": "frontier",
                        "goal_xyt": [1.0, 2.0, 0.5],
                    }
                ),
                encoding="utf-8",
            )
            state = load_shadow_navigation_state(path)
            self.assertTrue(state["available"])
            self.assertFalse(state["dispatch_enabled"])
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["sent_to_robot"] = True
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sent_to_robot=true"):
                load_shadow_navigation_state(path)

    def test_native_shadow_goal_queue_selects_highest_priority_for_display(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "queue.json"
            path.write_text(
                json.dumps(
                    {
                        "queue_sequence": 4,
                        "goals": [
                            {
                                "goal_id": "frontier_1",
                                "kind": "frontier",
                                "priority": 10,
                                "target": {"x": 1, "y": 2, "yaw": 0},
                                "fixture_id": None,
                                "reason": "fallback",
                            },
                            {
                                "goal_id": "table_1",
                                "kind": "fixture_inspection",
                                "priority": 100,
                                "target": {"x": 3, "y": 4, "yaw": 1.5},
                                "fixture_id": "table_1",
                                "reason": "candidate",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            state = load_shadow_navigation_state(path)
        self.assertEqual("fixture_inspection", state["mode"])
        self.assertEqual([3.0, 4.0, 1.5], state["goal_xyt"])
        self.assertEqual("unbound_queue_spec", state["binding_status"])
        self.assertFalse(state["dispatch_enabled"])

    def test_live_entry_point_contains_no_ros_output_or_client_calls(self) -> None:
        source_path = ROOT / "tools" / "s2_shadow_live_rerun.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        forbidden = {
            "create_publisher",
            "create_client",
            "create_service",
            "send_goal_async",
            "send_request",
            "StaticTransformBroadcaster",
            "TransformBroadcaster",
        }
        observed: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                observed.add(node.func.attr)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                observed.add(node.func.id)
        self.assertEqual(set(), forbidden & observed)


if __name__ == "__main__":
    unittest.main()
