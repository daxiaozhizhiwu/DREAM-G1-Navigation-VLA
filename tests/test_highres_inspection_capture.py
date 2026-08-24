from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import yaml

from dream.scene_graph.online_fixture_reconciliation import (
    FINE_SUPPORT_ENVELOPE_SOURCE,
    validate_fine_support_envelope,
)


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_g1_local_inspection",
    ROOT / "tools" / "run_g1_local_inspection.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class HighResolutionInspectionCaptureTest(unittest.TestCase):
    @staticmethod
    def _merge_args() -> argparse.Namespace:
        return argparse.Namespace(
            require_mllm_confirmed_for_merge=False,
            local_keep_classes="",
            local_drop_classes="",
            local_min_confidence=0.1,
            local_min_box_area_ratio=0.0,
            local_max_box_area_ratio=1.0,
            focus_roi="",
            require_center_in_focus_roi=False,
            focus_min_overlap_ratio=0.0,
            mllm_ambiguity_competitor_ratio=0.80,
        )

    def test_completion_status_retains_state_without_duplicate_keyword(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            result = {
                "state": "inspection_completed",
                "target_object_id": "table_1",
                "local_objects_attached": 3,
            }

            MODULE.write_pipeline_completion(
                output,
                "inspection_completed",
                result,
            )

            status = json.loads(
                (output / "fine_grained_inspection_status.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual("inspection_completed", status["state"])
            self.assertEqual("table_1", status["target_object_id"])
            self.assertEqual(3, status["local_objects_attached"])
            self.assertEqual("inspection_completed", result["state"])

    def test_merge_gate_rejects_parent_self_alias_but_keeps_named_parts(self) -> None:
        args = argparse.Namespace(
            require_mllm_confirmed_for_merge=False,
            local_keep_classes="",
            local_drop_classes="",
            local_min_confidence=0.1,
            local_min_box_area_ratio=0.0,
            local_max_box_area_ratio=1.0,
            focus_roi="",
            require_center_in_focus_roi=False,
            focus_min_overlap_ratio=0.0,
        )
        base = {
            "confidence": 0.9,
            "bbox_xyxy": [10.0, 10.0, 30.0, 30.0],
            "attributes": {},
        }

        allowed, reason = MODULE.local_object_allowed(
            {**base, "class_name": "wooden shelf"},
            args,
            (100, 100),
            parent_class="shelf",
        )
        self.assertFalse(allowed)
        self.assertEqual("target_support_self_alias", reason)

        for parent_alias in (
            "wooden bookcase",
            "wooden shelving unit",
            "wooden bed-frame",
        ):
            with self.subTest(parent_alias=parent_alias):
                parent = "bed" if "bed" in parent_alias else "shelf"
                allowed, reason = MODULE.local_object_allowed(
                    {**base, "class_name": parent_alias},
                    args,
                    (100, 100),
                    parent_class=parent,
                )
                self.assertFalse(allowed)
                self.assertEqual("target_support_self_alias", reason)

        allowed, reason = MODULE.local_object_allowed(
            {**base, "class_name": "shelf bracket"},
            args,
            (100, 100),
            parent_class="shelf",
        )
        self.assertTrue(allowed)
        self.assertEqual("kept", reason)

    def test_merge_gate_applies_class_scoped_min_confidence_override(self) -> None:
        args = self._merge_args()
        args.local_min_confidence = 0.12
        candidate = {
            "class_name": "pen",
            "confidence": 0.11,
            "bbox_xyxy": [10.0, 10.0, 40.0, 14.0],
            "attributes": {},
        }

        default_allowed, _ = MODULE.local_object_allowed(
            candidate,
            args,
            (100, 100),
        )
        override_allowed, reason = MODULE.local_object_allowed(
            candidate,
            args,
            (100, 100),
            class_min_confidence_overrides={"pen": 0.08},
        )

        self.assertFalse(default_allowed)
        self.assertTrue(override_allowed)
        self.assertEqual("kept", reason)

    def test_target_support_projection_forwards_bbox_and_center_to_detector(self) -> None:
        self.assertEqual(
            [
                "--target-support-bbox-xyxy",
                "10,20,110,220",
                "--target-support-center-uv",
                "60,120",
            ],
            MODULE.target_support_projection_cli(
                "10,20,110,220",
                "60,120",
            ),
        )

    def test_immutable_replay_can_remerge_an_already_visited_target(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            target = {
                "mode": "inspect_support_object",
                "target_object": {"object_id": "bed_2", "class_name": "bed"},
                "goal_xyt": [1.0, 2.0, 0.0],
            }
            (output / "navigation_goal_latest.json").write_text(
                json.dumps(target), encoding="utf-8"
            )
            (output / "nav_map_latest.json").write_text(
                json.dumps({"robot_xyt": [1.0, 2.0, 0.0]}), encoding="utf-8"
            )
            (output / "inspection_visited_ids.txt").write_text(
                "bed_2\n", encoding="utf-8"
            )
            args = argparse.Namespace(
                output_dir=str(output),
                wait_timeout_sec=0.0,
                arrival_distance_m=0.35,
                arrival_yaw_deg=15.0,
                wait_until_arrived=False,
                require_arrived=True,
                allowed_parent_classes="bed",
                allow_processed_target=True,
            )

            replay_goal = MODULE.wait_for_inspection_goal(args)
            self.assertEqual("bed_2", MODULE.inspection_target_id(replay_goal))

            args.allow_processed_target = False
            with self.assertRaisesRegex(RuntimeError, "already processed"):
                MODULE.wait_for_inspection_goal(args)

            args.retry_processed_target_once = "bed_2"
            retry_goal = MODULE.wait_for_inspection_goal(args)
            self.assertEqual("bed_2", MODULE.inspection_target_id(retry_goal))

    def test_arrival_requires_distinct_low_motion_samples_and_dwell(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            target = {
                "mode": "inspect_support_object",
                "target_object": {
                    "object_id": "table_1",
                    "class_name": "table",
                },
                "goal_xyt": [1.0, 2.0, 0.0],
            }
            sample_index = 0

            def fake_load(path: Path, default=None):
                nonlocal sample_index
                if path.name == "navigation_goal_latest.json":
                    return target.copy()
                if path.name == "nav_map_latest.json":
                    sample_index += 1
                    return {
                        "robot_xyt": [1.0, 2.0, 0.0],
                        "updated_at": sample_index,
                    }
                return default if default is not None else {}

            args = argparse.Namespace(
                output_dir=str(output),
                wait_timeout_sec=0.0,
                arrival_distance_m=0.35,
                arrival_yaw_deg=15.0,
                arrival_confirm_samples=3,
                arrival_min_stable_sec=1.0,
                arrival_max_translation_speed_mps=0.08,
                arrival_max_yaw_speed_degps=8.0,
                wait_until_arrived=True,
                wait_poll_sec=0.01,
                require_arrived=True,
                allowed_parent_classes="table",
                allow_processed_target=False,
            )
            with (
                patch.object(MODULE, "load_json", side_effect=fake_load),
                patch.object(
                    MODULE.time,
                    "monotonic",
                    side_effect=[0.0, 0.6, 1.2],
                ),
                patch.object(MODULE.time, "sleep", return_value=None),
            ):
                goal = MODULE.wait_for_inspection_goal(args)

            self.assertTrue(goal["arrival_stability"]["passed"])
            self.assertEqual(
                3,
                goal["arrival_stability"]["accepted_samples"],
            )
            self.assertGreaterEqual(
                goal["arrival_stability"]["stable_duration_sec"],
                1.0,
            )

    def test_startup_immediate_goal_needs_no_robot_or_arrival_pose(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            target = {
                "mode": "inspect_support_object",
                "target_object": {
                    "object_id": "table_2",
                    "class_name": "table",
                },
                "trigger_mode": "startup_immediate_no_navigation_arrival",
            }
            (output / "session_local_static_table_goal.json").write_text(
                json.dumps(target), encoding="utf-8"
            )
            args = argparse.Namespace(
                output_dir=str(output),
                navigation_goal_file="session_local_static_table_goal.json",
                wait_timeout_sec=0.0,
                arrival_distance_m=0.35,
                arrival_yaw_deg=15.0,
                wait_until_arrived=True,
                wait_poll_sec=0.01,
                require_arrived=False,
                allowed_parent_classes="table",
                allow_processed_target=False,
            )

            goal = MODULE.wait_for_inspection_goal(args)

            self.assertEqual("table_2", MODULE.inspection_target_id(goal))
            self.assertNotIn("goal_xyt", goal)
            self.assertFalse(
                goal["arrival_recomputed_by_local_inspection"]["known"]
            )

    def test_quality_gate_rejects_non_native_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            frame = Path(temporary)
            cv2.imwrite(str(frame / "rgb.png"), np.full((360, 640, 3), 127, dtype=np.uint8))
            cv2.imwrite(str(frame / "depth.png"), np.full((360, 640), 1000, dtype=np.uint16))
            (frame / "meta.json").write_text(
                '{"seq": 1, "capture_request_id": "test", "capture_mode": "forced_burst"}',
                encoding="utf-8",
            )
            result = MODULE.score_relay_frame(frame, 0.05, 1920, 1080)
            self.assertIsNotNone(result)
            self.assertFalse(result["resolution_ok"])
            self.assertLess(result["quality_score"], -900000.0)

    def test_native_burst_request_keeps_independent_quality_floor(self) -> None:
        args = argparse.Namespace(
            capture_width=0,
            capture_height=0,
            capture_min_width=640,
            capture_min_height=360,
        )

        self.assertEqual(
            (640, 360),
            MODULE.capture_minimum_resolution(args),
        )

    def test_relay_odom_produces_capture_camera_pose(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config = Path(temporary) / "robot.yaml"
            config.write_text(
                yaml.safe_dump(
                    {
                        "extrinsics": {
                            "base_to_camera": {
                                "matrix": [
                                    [1.0, 0.0, 0.0, 0.2],
                                    [0.0, 1.0, 0.0, 0.0],
                                    [0.0, 0.0, 1.0, 1.1],
                                    [0.0, 0.0, 0.0, 1.0],
                                ]
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            base, camera, evidence = MODULE.capture_pose_from_relay_metadata(
                {
                    "base_pose_xyt": [2.0, 3.0, np.pi / 2.0],
                    "base_pose_stamp_sec": 10.0,
                    "rgb_odom_delta_sec": 0.01,
                },
                config,
                0.30,
            )
            np.testing.assert_allclose(base[:2, 3], [2.0, 3.0], atol=1.0e-6)
            np.testing.assert_allclose(camera[:3, 3], [2.0, 3.2, 1.1], atol=1.0e-6)
            self.assertEqual(
                evidence["source"],
                "relay_rgb_timestamp_matched_odom_plus_calibrated_base_to_camera",
            )

    def test_relay_pose_rejects_stale_odom(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config = Path(temporary) / "robot.yaml"
            config.write_text(
                yaml.safe_dump(
                    {
                        "extrinsics": {
                            "base_to_camera": {
                                "matrix": np.eye(4).tolist(),
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError):
                MODULE.capture_pose_from_relay_metadata(
                    {"base_pose_xyt": [0.0, 0.0, 0.0], "rgb_odom_delta_sec": 0.50},
                    config,
                    0.30,
                )

    def test_complete_candidate_owns_rgbd_intrinsics_pose_and_projects_target(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            checker = (
                (np.indices((360, 640)).sum(axis=0) % 2) * 255
            ).astype(np.uint8)
            rgb = np.repeat(checker[:, :, None], 3, axis=2)
            cv2.imwrite(str(root / "rgb.png"), rgb)
            cv2.imwrite(
                str(root / "depth.png"),
                np.full((360, 640), 2000, dtype=np.uint16),
            )
            intrinsics = np.asarray(
                [[320.0, 0.0, 320.0], [0.0, 320.0, 180.0], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )
            np.save(root / "intrinsics.npy", intrinsics)
            np.save(root / "camera_pose.npy", np.eye(4, dtype=np.float32))
            candidate = {
                "candidate_id": "semantic_obs_000007",
                "source_kind": "semantic_source_observation",
                "rgb_path": str(root / "rgb.png"),
                "depth_path": str(root / "depth.png"),
                "intrinsics_path": str(root / "intrinsics.npy"),
                "camera_pose_path": str(root / "camera_pose.npy"),
                "minimum_width": 640,
                "minimum_height": 360,
            }
            target = {
                "object_id": "table_1",
                "bbox_min": [-0.40, -0.30, 1.8],
                "bbox_max": [0.40, 0.30, 2.4],
            }

            finalized = MODULE.finalize_evidence_candidate(
                candidate,
                target_record=target,
                min_valid_depth_ratio=0.05,
                min_target_area_ratio=0.004,
            )

            self.assertTrue(finalized["eligible_as_primary"])
            self.assertTrue(finalized["complete_registered_geometry"])
            self.assertTrue(finalized["target_visible"])
            self.assertGreater(
                finalized["target_projection"]["projected_area_ratio"],
                0.004,
            )
            audit = MODULE.evidence_candidate_audit(finalized)
            self.assertNotIn("_camera_pose_matrix", audit)

    def test_pose_varied_auxiliary_is_semantic_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            primary_rgb = root / "primary.png"
            context_rgb = root / "context.png"
            cv2.imwrite(
                str(primary_rgb),
                np.full((48, 64, 3), 120, dtype=np.uint8),
            )
            cv2.imwrite(
                str(context_rgb),
                np.full((48, 64, 3), 130, dtype=np.uint8),
            )
            primary_base = np.eye(4, dtype=np.float32)
            context_base = np.eye(4, dtype=np.float32)
            context_base[0, 3] = 0.5
            primary = {
                "candidate_id": "burst_1",
                "rgb_path": str(primary_rgb),
                "_base_pose_matrix": primary_base,
            }
            context = {
                "candidate_id": "semantic_obs_2",
                "source_kind": "semantic_source_observation",
                "rgb_path": str(context_rgb),
                "_base_pose_matrix": context_base,
                "selection_score": 0.8,
                "target_projection": {
                    "projected_bbox_xyxy": [5.0, 5.0, 50.0, 40.0],
                    "projected_area_ratio": 0.5,
                    "target_relevance_normalized": 0.9,
                },
            }

            selected = MODULE.select_semantic_context_views(
                [primary, context],
                primary,
                maximum=2,
            )

            self.assertEqual(1, len(selected))
            self.assertFalse(selected[0]["fixed_base_position"])
            self.assertTrue(selected[0]["semantic_context_only"])
            self.assertFalse(selected[0]["geometry_fusion_allowed"])
            self.assertFalse(selected[0]["depth_backprojection_allowed"])

    def test_evidence_pool_includes_burst_and_fixture_source_observation(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "mapping"
            graph = root / "graph"
            frame = output / "relay_recent" / "frame_000000001"
            for path in (
                frame,
                graph,
                output / "rgb",
                output / "depth",
                output / "intrinsics",
                output / "camera_pose",
                output / "base_pose",
            ):
                path.mkdir(parents=True, exist_ok=True)
            target = {
                "object_id": "table_1",
                "class_name": "table",
                "bbox_min": [-0.4, -0.3, 1.8],
                "bbox_max": [0.4, 0.3, 2.4],
                "source_obs_ids": [7],
            }
            (graph / "scene_objects.json").write_text(
                json.dumps([target]),
                encoding="utf-8",
            )
            robot_config = root / "robot.yaml"
            robot_config.write_text(
                yaml.safe_dump(
                    {
                        "extrinsics": {
                            "base_to_camera": {
                                "matrix": np.eye(4).tolist(),
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            def save_rgbd(
                rgb_path: Path,
                depth_path: Path,
                width: int,
                height: int,
            ) -> None:
                image = np.full((height, width, 3), 120, dtype=np.uint8)
                cv2.line(image, (0, 0), (width - 1, height - 1), (255, 255, 255), 2)
                cv2.imwrite(str(rgb_path), image)
                cv2.imwrite(
                    str(depth_path),
                    np.full((height, width), 2000, dtype=np.uint16),
                )

            save_rgbd(frame / "rgb.png", frame / "depth.png", 640, 360)
            intrinsics = np.asarray(
                [[320.0, 0.0, 320.0], [0.0, 320.0, 180.0], [0.0, 0.0, 1.0]],
                dtype=np.float32,
            )
            np.save(frame / "intrinsics.npy", intrinsics)
            meta = {
                "seq": 1,
                "capture_request_id": "inspect-test",
                "capture_mode": "forced_burst",
                "base_pose_xyt": [0.0, 0.0, 0.0],
                "base_pose_stamp_sec": 1.0,
                "rgb_odom_delta_sec": 0.01,
            }
            (frame / "meta.json").write_text(
                json.dumps(meta),
                encoding="utf-8",
            )
            stem = "000007"
            save_rgbd(
                output / "rgb" / f"{stem}.png",
                output / "depth" / f"{stem}.png",
                640,
                360,
            )
            np.save(output / "intrinsics" / f"{stem}.npy", intrinsics)
            np.save(
                output / "camera_pose" / f"{stem}.npy",
                np.eye(4, dtype=np.float32),
            )
            np.save(
                output / "base_pose" / f"{stem}.npy",
                np.eye(4, dtype=np.float32),
            )
            scored_burst = MODULE.score_relay_frame(
                frame,
                min_valid_depth_ratio=0.05,
                min_width=640,
                min_height=360,
            )
            self.assertIsNotNone(scored_burst)
            args = argparse.Namespace(
                robot_config=str(robot_config),
                capture_width=640,
                capture_height=360,
                capture_max_odom_delta_sec=0.30,
                capture_min_valid_depth_ratio=0.05,
                evidence_recent_process_frames=0,
                evidence_semantic_source_frames=12,
                evidence_min_target_area_ratio=0.004,
            )
            pool, audit = MODULE.collect_inspection_evidence_pool(
                args,
                output_dir=output,
                graph_dir=graph,
                nav_goal={
                    "target_object": {
                        "object_id": "table_1",
                        "class_name": "table",
                    }
                },
                burst_candidates=[scored_burst],
                request_id="inspect-test",
            )

            self.assertEqual(
                {
                    "arrival_burst",
                    "semantic_source_observation",
                },
                {item["source_kind"] for item in pool},
            )
            self.assertTrue(all(item["eligible_as_primary"] for item in pool))
            self.assertEqual([7], audit["source_obs_ids"])
            self.assertFalse(audit["ground_truth_used"])

    @staticmethod
    def _hotel_support_nodes() -> dict[str, dict[str, object]]:
        return {
            "bed_2": {
                "class_name": "bed",
                "bbox_min": [-2.199626, -1.055882, -0.002153],
                "bbox_max": [-0.069492, 0.610694, 0.611955],
            },
            "nightstand_2": {
                "class_name": "nightstand",
                "bbox_min": [-2.301806, 0.298249, -0.003185],
                "bbox_max": [-1.738057, 1.271895, 0.445774],
            },
        }

    def test_neighboring_support_prevents_lamp_from_being_attached_to_bed(self) -> None:
        nodes = self._hotel_support_nodes()
        compatible, evidence = MODULE.center_matches_parent_support(
            [-1.946415, 0.699782, 0.869630],
            {"method": "depth_sam2_mask_median_backprojection"},
            nodes["bed_2"],
            "on",
            global_nodes=nodes,
            parent_id="bed_2",
        )
        self.assertFalse(compatible)
        self.assertEqual("better_matching_global_support", evidence["reason"])
        self.assertEqual(
            "nightstand_2", evidence["competing_global_support"]["parent_id"]
        )

    def test_strict_target_footprint_keeps_object_on_inspected_bed(self) -> None:
        nodes = self._hotel_support_nodes()
        compatible, evidence = MODULE.center_matches_parent_support(
            [-0.704674, -0.372672, 0.559814],
            {"method": "depth_sam2_mask_median_backprojection"},
            nodes["bed_2"],
            "on",
            global_nodes=nodes,
            parent_id="bed_2",
        )
        self.assertTrue(compatible)
        self.assertTrue(evidence["strict_inside_xy"])
        self.assertIsNone(evidence["competing_global_support"])

    def test_partial_online_bed_footprint_keeps_real_edge_cup(self) -> None:
        parent = {
            "class_name": "bed",
            "bbox_min": [-2.302803, -1.060379, 0.085934],
            "bbox_max": [-0.974256, 0.499444, 1.485987],
            "support_surface_z": 0.511975,
        }

        compatible, evidence = MODULE.center_matches_parent_support(
            [-0.708888, -0.370510, 0.560455],
            {"method": "depth_sam2_mask_median_backprojection"},
            parent,
            "on",
            global_nodes={"bed_1": parent},
            parent_id="bed_1",
        )

        self.assertTrue(compatible)
        self.assertFalse(evidence["strict_inside_xy"])
        self.assertTrue(evidence["inside_xy"])
        self.assertEqual(0.35, evidence["horizontal_margin_m"])

    def test_initial_merge_reuses_validated_temporal_support_envelope(self) -> None:
        parent = {
            "class_name": "bed",
            "bbox_min": [-2.286399, -1.174609, -0.003949],
            "bbox_max": [-0.551063, -0.083537, 1.195520],
            "support_surface_z": 0.502168,
        }
        envelope_min = [-2.307678, -1.441256, -0.003949]
        envelope_max = [0.297396, 0.758612, 1.586809]
        parent["fine_support_envelope"] = {
            "bbox_min": envelope_min,
            "bbox_max": envelope_max,
            "source": FINE_SUPPORT_ENVELOPE_SOURCE,
            "validation": validate_fine_support_envelope(
                parent["bbox_min"],
                parent["bbox_max"],
                envelope_min,
                envelope_max,
            ),
            "ground_truth_used": False,
        }

        compatible, evidence = MODULE.center_matches_parent_support(
            [-2.121027, 0.296677, 0.722510],
            {"method": "depth_sam2_mask_median_backprojection"},
            parent,
            "on",
            global_nodes={"bed_1": parent},
            parent_id="bed_1",
            object_class="drink bottle",
        )

        self.assertTrue(compatible)
        self.assertFalse(evidence["inside_current_margin_xy"])
        self.assertTrue(evidence["inside_fine_support_envelope_xy"])
        self.assertTrue(evidence["fine_support_envelope"]["accepted"])

    def test_only_detector_and_qwen_verified_inventory_is_geometry_deferred(self) -> None:
        verified = {
            "source": "inventory_confirmed_groundingdino_sam2",
            "attributes": {
                "proposal_group": "inventory_confirmed",
                "semantic_source": "qwen_full_image_inventory",
                "mllm_verification": {
                    "status": "verified",
                    "answer": True,
                    "confidence": 0.95,
                },
            },
        }
        self.assertTrue(MODULE.algorithm_verified_for_geometry_retry(verified))

        detector_only = {
            **verified,
            "attributes": {
                **verified["attributes"],
                "mllm_verification": {},
            },
        }
        self.assertFalse(
            MODULE.algorithm_verified_for_geometry_retry(detector_only)
        )
        fallback = {
            **verified,
            "attributes": {
                **verified["attributes"],
                "proposal_group": "sop_inventory_miss_fallback",
            },
        }
        self.assertFalse(MODULE.algorithm_verified_for_geometry_retry(fallback))
        malformed_confidence = {
            **verified,
            "attributes": {
                **verified["attributes"],
                "mllm_verification": {
                    **verified["attributes"]["mllm_verification"],
                    "confidence": {"not": "numeric"},
                },
            },
        }
        self.assertFalse(
            MODULE.algorithm_verified_for_geometry_retry(malformed_confidence)
        )

    def test_merge_defers_then_recovers_verified_object_with_new_parent_geometry(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            graph_dir = root / "graph"
            output_dir = root / "output"
            first_capture = root / "capture_122"
            first_local = root / "local_122"
            second_capture = root / "capture_160"
            second_local = root / "local_160"
            for directory in (
                graph_dir,
                output_dir,
                first_capture,
                first_local,
                second_capture,
                second_local,
            ):
                directory.mkdir(parents=True)

            def write_global(bbox_max_x: float) -> None:
                (graph_dir / "scene_graph.json").write_text(
                    json.dumps(
                        {
                            "root_id": "floor_0",
                            "nodes": {
                                "floor_0": {
                                    "class_name": "floor",
                                    "children": ["bed_2"],
                                },
                                "bed_2": {
                                    "class_name": "bed",
                                    "bbox_min": [-2.302916, -3.478090, 0.340675],
                                    "bbox_max": [
                                        bbox_max_x,
                                        -1.228748,
                                        1.396033,
                                    ],
                                    "support_surface_z": 0.501343,
                                    "children": [],
                                },
                            },
                            "edges": [
                                {
                                    "child_id": "bed_2",
                                    "parent_id": "floor_0",
                                    "relation": "on",
                                }
                            ],
                        }
                    ),
                    encoding="utf-8",
                )

            verified_bottle = {
                "object_id": "plastic_bottle_1",
                "class_name": "plastic bottle",
                "confidence": 0.87,
                "bbox_xyxy": [0.1, 0.1, 0.8, 0.9],
                "source": "inventory_confirmed_groundingdino_sam2",
                "attributes": {
                    "proposal_group": "inventory_confirmed",
                    "semantic_source": "qwen_full_image_inventory",
                    "mllm_verification": {
                        "status": "verified",
                        "answer": True,
                        "confidence": 0.95,
                    },
                },
            }
            (first_local / "local_scene_graph.json").write_text(
                json.dumps({"objects": [verified_bottle], "images": []}),
                encoding="utf-8",
            )
            (second_local / "local_scene_graph.json").write_text(
                json.dumps({"objects": [], "images": []}),
                encoding="utf-8",
            )
            nav_goal = {
                "target_object": {"object_id": "bed_2", "class_name": "bed"}
            }
            center = [-0.694630, -2.574261, 0.642363]
            projection = {
                "method": "depth_sam2_mask_median_backprojection",
                "valid_depth_pixels": 100,
            }

            write_global(-1.239015)
            with patch.object(
                MODULE,
                "estimate_center_3d",
                return_value=(center, projection),
            ):
                MODULE.merge_total_graph(
                    self._merge_args(),
                    output_dir,
                    graph_dir,
                    first_local,
                    first_capture,
                    nav_goal,
                )
            first = json.loads(
                (output_dir / "total_scene_graph_latest.json").read_text(
                    encoding="utf-8"
                )
            )
            node_id = (
                "bed_2::local::capture_122::plastic_bottle_1"
            )
            self.assertNotIn(node_id, first["nodes"])
            self.assertEqual(node_id, first["pending_fine_objects"][0]["node_id"])
            self.assertTrue(
                first["local_merge_filter"]["dropped"][0][
                    "deferred_for_geometry_reevaluation"
                ]
            )

            write_global(0.297559)
            MODULE.merge_total_graph(
                self._merge_args(),
                output_dir,
                graph_dir,
                second_local,
                second_capture,
                nav_goal,
            )
            second = json.loads(
                (output_dir / "total_scene_graph_latest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertIn(node_id, second["nodes"])
            self.assertEqual([], second["pending_fine_objects"])
            self.assertEqual(
                1, second["summary"]["recovered_after_parent_geometry_update"]
            )
            self.assertEqual(2, len(second["fine_geometry_audit_history"]))

    def test_observed_surface_ignores_headboard_contaminated_bbox_top(self) -> None:
        parent = {
            "class_name": "bed",
            "bbox_min": [-2.30, -2.76, 0.24],
            "bbox_max": [-0.03, -1.49, 1.11],
            "evidence": {"geometry_stats": {"support_surface_z": 0.50}},
        }
        compatible, evidence = MODULE.center_matches_parent_support(
            [-1.56, -2.46, 0.52],
            {"method": "depth_sam2_mask_median_backprojection"},
            parent,
            "on",
        )
        self.assertTrue(compatible)
        self.assertEqual("estimated_horizontal_support_surface", evidence["vertical_reference"])
        self.assertAlmostEqual(0.50, evidence["parent_support_surface_z"])

    def test_final_replay_can_reuse_same_capture_online_depth_geometry_after_support_drift(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output_dir = root / "fine_inspection"
            capture_dir = output_dir / "local_captures" / "capture_127_table_3"
            online_dir = output_dir / "online_runtime"
            online_dir.mkdir(parents=True)
            node_id = "table_3::local::capture_127_table_3::notebook_1"
            (online_dir / "total_scene_graph_latest.json").write_text(
                json.dumps(
                    {
                        "nodes": {
                            node_id: {
                                "node_id": node_id,
                                "object_id": "notebook_1",
                                "class_name": "notebook",
                                "parent_id": "table_3",
                                "center": [0.34, 6.07, 0.77],
                                "evidence": {
                                    "capture_dir": str(capture_dir),
                                    "projection": {
                                        "method": "depth_sam2_mask_median_backprojection",
                                        "parent_support_check": {
                                            "compatible": True,
                                            "strict_inside_xy": True,
                                            "vertical_ok": True,
                                            "parent_support_surface_z": 0.56,
                                        },
                                    },
                                },
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            accepted, audit = MODULE.corroborate_with_online_capture_geometry(
                output_dir=output_dir,
                capture_dir=capture_dir,
                parent_id="table_3",
                local_object_id="notebook_1",
                object_class="notebook",
                center=[0.34, 6.07, 0.77],
                finalized_support_check={
                    "reason": "object_center_above_class_support_limit",
                    "strict_inside_xy": True,
                    "parent_support_surface_z": 0.44,
                },
            )

        self.assertTrue(accepted)
        self.assertEqual(
            "capture_time_depth_geometry_corroborates_object",
            audit["reason"],
        )
        self.assertAlmostEqual(0.12, audit["support_surface_drift_m"])
        self.assertFalse(audit["ground_truth_used"])

    def test_notebook_depth_center_above_support_limit_is_rejected(self) -> None:
        parent = {
            "class_name": "bed",
            "bbox_min": [-2.30, -3.31, 0.02],
            "bbox_max": [-1.22, -1.29, 1.14],
            "support_surface_z": 0.568618,
        }

        false_compatible, false_evidence = MODULE.center_matches_parent_support(
            [-2.20, -2.17, 0.880297],
            {"method": "depth_sam2_mask_median_backprojection"},
            parent,
            "on",
            object_class="notebook",
        )
        true_compatible, true_evidence = MODULE.center_matches_parent_support(
            [-1.69, -2.32, 0.547115],
            {"method": "depth_sam2_mask_median_backprojection"},
            parent,
            "on",
            object_class="notebook",
        )

        self.assertFalse(false_compatible)
        self.assertTrue(true_compatible)
        self.assertEqual(
            "object_center_above_class_support_limit",
            false_evidence["reason"],
        )
        self.assertEqual(
            0.25,
            false_evidence["object_max_center_above_support_m"],
        )
        self.assertLess(
            true_evidence["vertical_delta_from_support_m"],
            true_evidence["object_max_center_above_support_m"],
        )

    def test_weak_inventory_overflow_cannot_replace_primary_localization(self) -> None:
        primary = {
            "object_id": "notebook_2",
            "class_name": "notebook",
            "confidence": 0.604,
            "attributes": {
                "proposal_group": "inventory_confirmed",
                "inventory_expected_count": 1,
                "inventory_confidence": 0.98,
            },
        }
        overflow = {
            "object_id": "notebook_1",
            "class_name": "notebook",
            "confidence": 0.353,
            "attributes": {
                "proposal_group": "inventory_confirmed",
                "inventory_expected_count": 1,
                "inventory_confidence": 0.98,
                "mllm_verification": {"status": "verified", "confidence": 0.95},
            },
        }
        kept, dropped = MODULE.filter_weak_inventory_overflow(
            [overflow, primary], minimum_relative_confidence=0.80
        )
        self.assertEqual(["notebook_2"], [item["object_id"] for item in kept])
        self.assertEqual("weak_inventory_overflow_localization", dropped[0]["reason"])
        self.assertLess(dropped[0]["relative_detector_confidence"], 0.80)

    def test_strong_inventory_overflow_survives_possible_vlm_undercount(self) -> None:
        objects = [
            {
                "object_id": object_id,
                "class_name": "cup",
                "confidence": confidence,
                "bbox_xyxy": bbox,
                "attributes": {
                    "proposal_group": "inventory_confirmed",
                    "inventory_expected_count": 1,
                    "inventory_confidence": 0.98,
                    "mask_area": mask_area,
                },
            }
            for object_id, confidence, bbox, mask_area in (
                ("cup_1", 0.60, [10.0, 10.0, 50.0, 70.0], 1800),
                ("cup_2", 0.51, [70.0, 12.0, 108.0, 75.0], 1750),
            )
        ]
        kept, dropped = MODULE.filter_weak_inventory_overflow(
            objects, minimum_relative_confidence=0.80
        )
        self.assertEqual(2, len(kept))
        self.assertEqual([], dropped)

    def test_hotel_headboard_notebook_is_extreme_scale_overflow(self) -> None:
        real_notebook = {
            "object_id": "notebook_2",
            "class_name": "notebook",
            "confidence": 0.5716172456741333,
            "bbox_xyxy": [910.85, 569.29, 1011.24, 617.8],
            "attributes": {
                "proposal_group": "inventory_confirmed",
                "inventory_expected_count": 1,
                "inventory_confidence": 0.98,
                "mask_area": 2858,
                "mllm_verification": {
                    "status": "verified",
                    "answer": True,
                    "confidence": 0.95,
                },
            },
        }
        headboard_alias = {
            "object_id": "notebook_1",
            "class_name": "notebook",
            "confidence": 0.48941829800605774,
            "bbox_xyxy": [871.09, 221.23, 1512.93, 566.37],
            "attributes": {
                "proposal_group": "inventory_confirmed",
                "inventory_expected_count": 1,
                "inventory_confidence": 0.98,
                "mask_area": 143650,
                "mllm_verification": {
                    "status": "verified",
                    "answer": True,
                    "confidence": 0.95,
                },
            },
        }

        kept, dropped = MODULE.filter_weak_inventory_overflow(
            [headboard_alias, real_notebook],
            minimum_relative_confidence=0.80,
        )

        self.assertEqual(["notebook_2"], [item["object_id"] for item in kept])
        self.assertEqual(
            "extreme_scale_inventory_overflow_localization",
            dropped[0]["reason"],
        )
        self.assertFalse(dropped[0]["weak_detector_evidence"])
        self.assertTrue(
            dropped[0]["geometry_outlier_evidence"][
                "extreme_scale_outlier"
            ]
        )
        self.assertGreater(
            dropped[0]["geometry_outlier_evidence"]["bbox_area_ratio"],
            45.0,
        )
        self.assertGreater(
            dropped[0]["geometry_outlier_evidence"]["mask_area_ratio"],
            50.0,
        )
        self.assertEqual(
            [
                "high_confidence_count_prior",
                "extreme_scale_outlier",
            ],
            dropped[0]["drop_evidence"],
        )

    def test_low_confidence_count_prior_never_hard_caps_repeated_objects(
        self,
    ) -> None:
        objects = [
            {
                "object_id": object_id,
                "class_name": "cup",
                "confidence": confidence,
                "bbox_xyxy": bbox,
                "attributes": {
                    "proposal_group": "inventory_confirmed",
                    "inventory_expected_count": 1,
                    "inventory_confidence": 0.62,
                    "mask_area": mask_area,
                },
            }
            for object_id, confidence, bbox, mask_area in (
                ("cup_1", 0.80, [10.0, 10.0, 50.0, 70.0], 1800),
                ("cup_2", 0.30, [70.0, 12.0, 108.0, 75.0], 1750),
            )
        ]
        kept, dropped = MODULE.filter_weak_inventory_overflow(objects)
        self.assertEqual(2, len(kept))
        self.assertEqual([], dropped)

    def test_final_sanitizer_uses_observed_surface_instead_of_headboard_top(self) -> None:
        local_id = "bed_1::local::capture::notebook_1"
        graph = {
            "nodes": {
                "bed_1": {
                    "class_name": "bed",
                    "bbox_min": [-2.30, -2.76, 0.24],
                    "bbox_max": [-0.03, -1.49, 1.11],
                    "children": [local_id],
                    "evidence": {"geometry_stats": {"support_surface_z": 0.50}},
                },
                local_id: {
                    "class_name": "notebook",
                    "parent_id": "bed_1",
                    "parent_relation": "on",
                    "center": [-1.56, -2.46, 0.52],
                    "source": "local_fine_grained_image",
                    "evidence": {
                        "projection": {
                            "method": "depth_sam2_mask_median_backprojection"
                        }
                    },
                },
            },
            "edges": [
                {"child_id": local_id, "parent_id": "bed_1", "relation": "on"}
            ],
        }
        cleaned, report = MODULE.sanitize_fine_scene_graph(graph)
        self.assertIn(local_id, cleaned["nodes"])
        self.assertEqual(0, report["dropped_count"])


if __name__ == "__main__":
    unittest.main()
