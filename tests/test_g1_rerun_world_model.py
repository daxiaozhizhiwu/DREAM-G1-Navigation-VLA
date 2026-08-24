from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
SPEC = importlib.util.spec_from_file_location(
    "live_g1_dream_mapping",
    TOOLS / "live_g1_dream_mapping.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class _VoxelMap:
    grid_origin = np.asarray([12.0, 12.0], dtype=np.float32)
    grid_resolution = 0.25


class G1RerunWorldModelTest(unittest.TestCase):
    def test_pose_integrity_gate_rejects_near_pi_convention_flip(self) -> None:
        first = np.eye(4, dtype=np.float32)
        second = np.eye(4, dtype=np.float32)
        second[0, 0] = -1.0
        second[1, 1] = -1.0
        second[0, 3] = 0.02
        diagnostic = MODULE.implausible_pose_convention_flip(
            10.0, first, 10.02, second
        )
        self.assertIsNotNone(diagnostic)
        self.assertGreater(float(diagnostic["yaw_deg"]), 179.0)

    def test_pose_integrity_gate_allows_normal_motion(self) -> None:
        first = np.eye(4, dtype=np.float32)
        second = MODULE.xyt_to_pose_matrix(
            np.asarray([0.08, 0.02, np.deg2rad(12.0)], dtype=np.float32)
        )
        self.assertIsNone(
            MODULE.implausible_pose_convention_flip(10.0, first, 10.1, second)
        )

    def test_reviewed_task_seed_commits_big_then_small_table_without_fake_pose(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            graph_dir = root / "graph"
            output_dir = root / "run"
            graph_dir.mkdir()
            output_dir.mkdir()
            (graph_dir / "scene_objects.json").write_text(
                json.dumps(
                    {
                        "objects": [
                            {
                                "object_id": "table_2",
                                "class_name": "table",
                                "center": [2.0, 0.0, 0.4],
                                "bbox_extent": [0.7, 0.7, 0.8],
                            },
                            {
                                "object_id": "table_1",
                                "class_name": "table",
                                "center": [8.0, 0.0, 0.4],
                                "bbox_extent": [3.5, 1.2, 0.8],
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            payload = MODULE.seed_reviewed_inspection_task_queue(
                args=SimpleNamespace(
                    inspection_support_classes="table",
                    inspection_visited_ids="",
                    inspection_object_order="table_1,table_2",
                ),
                scene_graph_dir=graph_dir,
                output_dir=output_dir,
                obs_id=0,
            )
            self.assertEqual(
                ["table_1", "table_2"],
                [item["object_id"] for item in payload["pending_targets"]],
            )
            self.assertEqual([], payload["queue"])
            self.assertTrue(
                all(item["goal_xyt"] is None for item in payload["pending_targets"])
            )
            self.assertFalse(
                payload["dispatch_contract"]["metric_goal_dispatch_enabled"]
            )

    def test_relation_signature_changes_without_new_semantic_keyframe(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            coarse = Path(temporary) / "coarse"
            output.mkdir()
            coarse.mkdir()
            total = output / "total_scene_graph_latest.json"
            total.write_text('{"nodes": {}}', encoding="utf-8")
            before = MODULE.rerun_world_model_signature(output, coarse)
            total.write_text(
                '{"nodes": {"table_1::local::can_1": {}}}',
                encoding="utf-8",
            )
            after = MODULE.rerun_world_model_signature(output, coarse)
            self.assertNotEqual(before, after)

    def test_p100_goal_is_drawn_as_authoritative_camera_map_target(self) -> None:
        explored = np.zeros((32, 32), dtype=bool)
        explored[7:25, 7:25] = True
        obstacles = np.zeros_like(explored)
        base_pose = np.eye(4, dtype=np.float32)
        active = {
            "ok": True,
            "mode": "inspect_support_object",
            "priority": 100,
            "goal_xyt": [1.0, 0.5, 0.0],
            "target_object": {
                "object_id": "table_1",
                "class_name": "table",
            },
        }
        cell = MODULE.navigation_goal_grid_cell(_VoxelMap(), active)
        self.assertEqual([16, 14], cell)
        image = MODULE.make_zoomed_map2d_vis(
            obstacles,
            explored,
            _VoxelMap(),
            base_pose,
            recommendation=None,
            active_navigation_goal=active,
            target_size=320,
            padding_cells=3,
        )
        bright_green = (
            (image[:, :, 0] < 100)
            & (image[:, :, 1] > 240)
            & (image[:, :, 2] < 100)
        )
        self.assertGreater(int(bright_green.sum()), 40)

    def test_total_graph_is_preferred_and_fine_updates_are_visible(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            coarse = Path(temporary) / "coarse"
            output.mkdir()
            coarse.mkdir()
            (coarse / "scene_graph.json").write_text(
                json.dumps(
                    {
                        "root_id": "floor_0",
                        "nodes": {
                            "floor_0": {"class_name": "floor"},
                            "bed_1": {
                                "object_id": "bed_1",
                                "class_name": "bed",
                                "parent_id": "floor_0",
                            },
                        },
                        "edges": [],
                    }
                ),
                encoding="utf-8",
            )
            total_path = output / "total_scene_graph_latest.json"
            total_payload = {
                "root_id": "floor_0",
                "nodes": {
                    "floor_0": {"class_name": "floor"},
                    "table_1": {
                        "object_id": "table_1",
                        "class_name": "table",
                        "parent_id": "floor_0",
                    },
                },
                "edges": [],
            }
            total_path.write_text(json.dumps(total_payload), encoding="utf-8")
            state = MODULE.load_g1_relation_display_state(
                output_dir=output,
                scene_graph_dir=coarse,
                navigation_goal=None,
            )
            self.assertEqual("cumulative_total", state["source_kind"])
            self.assertEqual(
                {"table"},
                {item["class_name"] for item in state["fixture_candidates"]},
            )

            total_payload["nodes"]["table_1::local::cup_1"] = {
                "object_id": "table_1::local::cup_1",
                "class_name": "cup",
                "parent_id": "table_1",
                "parent_relation": "on",
                "source": "local_fine_grained_image",
            }
            total_path.write_text(json.dumps(total_payload), encoding="utf-8")
            updated = MODULE.load_g1_relation_display_state(
                output_dir=output,
                scene_graph_dir=coarse,
                navigation_goal=None,
            )
            self.assertEqual(1, updated["fine_count"])
            self.assertEqual(
                "fine",
                updated["graph"]["node_kinds"]["table_1::local::cup_1"],
            )
            self.assertEqual(
                "table_1",
                updated["graph"]["node_parent_ids"]["table_1::local::cup_1"],
            )

    def test_every_fixture_is_kept_on_one_hierarchy_level(self) -> None:
        state = MODULE.g1_scene_graph_display_state(
            {
                "root_id": "floor_0",
                "nodes": {
                    "floor_0": {"class_name": "floor"},
                    "bed_1": {
                        "object_id": "bed_1",
                        "class_name": "bed",
                        "parent_id": "floor_0",
                    },
                    "table_1": {
                        "object_id": "table_1",
                        "class_name": "table",
                        "parent_id": "floor_0",
                    },
                    "cup_1": {
                        "object_id": "cup_1",
                        "class_name": "cup",
                        "parent_id": "table_1",
                        "source": "local_fine_grained_image",
                    },
                },
                "edges": [],
            }
        )
        layout = MODULE.build_rerun_relation_hierarchy_layout(state["graph"])
        fixture_tops = {
            layout["nodes"][node_id]["bbox"][1]
            for node_id in ("bed_1", "table_1")
        }
        self.assertEqual(1, len(fixture_tops))
        self.assertGreater(
            layout["nodes"]["cup_1"]["bbox"][1],
            layout["nodes"]["table_1"]["bbox"][1],
        )

    def test_queue_markdown_names_real_active_target_and_manual_control(self) -> None:
        command = {
            "ok": True,
            "mode": "inspect_support_object",
            "priority": 100,
            "goal_xyt": [1.2, -0.4, 1.57],
            "target_object": {
                "object_id": "table_1",
                "class_name": "table",
            },
        }
        queue = {
            "queue": [
                {
                    "object_id": "table_1",
                    "class_name": "table",
                    "goal_xyt": [1.2, -0.4, 1.57],
                },
                {
                    "object_id": "shelf_1",
                    "class_name": "shelf",
                    "goal_xyt": [2.0, 0.0, 0.0],
                },
            ]
        }
        text = MODULE.make_g1_navigation_queue_markdown(
            command,
            queue,
            {
                "source_kind": "cumulative_total",
                "fixture_count": 2,
                "fine_count": 3,
            },
        )
        self.assertIn("P100", text)
        self.assertIn("table_1", text)
        self.assertIn("shelf_1", text)
        self.assertIn("Operator control only", text)

    def test_queue_markdown_shows_fine_inspection_hold(self) -> None:
        text = MODULE.make_g1_navigation_queue_markdown(
            {
                "ok": True,
                "mode": "inspect_support_object",
                "priority": 100,
                "goal_xyt": [1.0, 2.0, 0.0],
            },
            {"queue": []},
            {
                "source_kind": "cumulative_total",
                "fixture_count": 1,
                "fine_count": 0,
            },
            {
                "hold": {
                    "hold_position_required": True,
                    "phase": "recognition_and_graph_materialization",
                },
                "status": {"state": "recognizing"},
            },
        )
        self.assertIn("HOLD POSITION", text)
        self.assertIn("Keep G1 stationary", text)
        self.assertIn("recognition_and_graph_materialization", text)

    def test_released_hold_allows_motion_even_if_arrival_is_still_true(self) -> None:
        text = MODULE.make_g1_navigation_queue_markdown(
            {
                "ok": True,
                "mode": "inspect_support_object",
                "priority": 100,
                "goal_xyt": [1.0, 2.0, 0.0],
                "target_object": {"object_id": "table_1", "class_name": "table"},
                "arrival": {"arrived": True, "distance_m": 0.1},
            },
            {"queue": []},
            {
                "source_kind": "cumulative_total",
                "fixture_count": 1,
                "fine_count": 2,
            },
            {
                "hold": {
                    "hold_position_required": False,
                    "phase": "released",
                    "target_object": {"object_id": "table_1", "class_name": "table"},
                },
                "status": {"state": "inspection_completed"},
            },
        )
        self.assertIn("MOVEMENT ALLOWED", text)
        self.assertNotIn("ARRIVED — STOP AND WAIT", text)

    def test_unreadable_or_missing_runtime_hold_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "inspection_hold_latest.json").write_text(
                "{partial", encoding="utf-8"
            )
            unreadable = MODULE.load_g1_inspection_runtime(output)
            self.assertTrue(
                unreadable["hold"]["hold_position_required"]
            )
            self.assertTrue(unreadable["hold"]["fail_closed"])

            (output / "inspection_hold_latest.json").unlink()
            (output / "fine_grained_inspection_status.json").write_text(
                json.dumps({"state": "merging_total_graph"}),
                encoding="utf-8",
            )
            missing = MODULE.load_g1_inspection_runtime(output)
            self.assertTrue(missing["hold"]["hold_position_required"])
            self.assertEqual(
                "in_progress_status_without_hold_record",
                missing["hold"]["reason"],
            )

    def test_lidar_overlay_requires_explicit_validated_transform(self) -> None:
        self.assertEqual(
            (False, "semantic_alignment_missing"),
            MODULE.lidar_semantic_alignment_status(
                {
                    "frame_id": "map",
                    "pose_valid": True,
                }
            ),
        )
        valid, reason = MODULE.lidar_semantic_alignment_status(
            {
                "semantic_alignment": {
                    "valid": True,
                    "semantic_from_lidar": np.eye(4).tolist(),
                }
            }
        )
        self.assertTrue(valid)
        self.assertEqual("explicit_validated_transform", reason)

    def test_lidar_goal_projection_uses_inverse_validated_transform(self) -> None:
        metadata = {
            "resolution_m": 0.1,
            "origin": [-1.0, -1.0, 0.0],
            "semantic_alignment": {
                "valid": True,
                # p_semantic = p_lidar + [1, -0.5].
                "semantic_from_lidar": [
                    [1.0, 0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0, -0.5],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            },
        }
        cell = MODULE.lidar_navigation_goal_grid_cell(
            metadata,
            (40, 50, 3),
            {
                "ok": True,
                "priority": 100,
                "mode": "inspect_support_object",
                "goal_xyt": [2.0, 0.5, 0.0],
            },
        )
        # Semantic [2, .5] -> LiDAR [1, 1]; col=20, row=19.
        self.assertEqual((19, 20), cell)

    def test_lidar_goal_is_hidden_without_validated_alignment(self) -> None:
        metadata = {
            "resolution_m": 0.1,
            "origin": [-1.0, -1.0, 0.0],
            "semantic_alignment": {
                "valid": False,
                "semantic_from_lidar": np.eye(4).tolist(),
            },
        }
        cell = MODULE.lidar_navigation_goal_grid_cell(
            metadata,
            (40, 50, 3),
            {"ok": True, "goal_xyt": [0.0, 0.0, 0.0]},
        )
        self.assertIsNone(cell)

    def test_lidar_rerun_image_draws_goal_only_after_alignment(self) -> None:
        import cv2

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            pgm = directory / "lidar_nav_map_latest.pgm"
            cv2.imwrite(str(pgm), np.full((40, 50), 220, dtype=np.uint8))
            metadata = {
                "resolution_m": 0.1,
                "origin": [-1.0, -1.0, 0.0],
                "frame_id": "map",
                "pose_valid": True,
                "semantic_alignment": {
                    "valid": True,
                    "semantic_from_lidar": np.eye(4).tolist(),
                },
            }
            pgm.with_suffix(".json").write_text(
                json.dumps(metadata),
                encoding="utf-8",
            )
            image, status = MODULE.load_lidar_map_for_rerun(
                pgm,
                {
                    "ok": True,
                    "priority": 10,
                    "mode": "frontier_exploration",
                    "goal_xyt": [0.0, 0.0, 0.0],
                },
            )
            self.assertTrue(status["goal_overlay"])
            self.assertEqual([29, 10], status["goal_cell"])
            green = (
                (image[:, :, 0] < 100)
                & (image[:, :, 1] > 220)
                & (image[:, :, 2] < 100)
            )
            self.assertGreater(int(green.sum()), 10)


if __name__ == "__main__":
    unittest.main()
