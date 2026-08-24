from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dream.simulation import (  # noqa: E402
    build_fine_grained_ground_truth,
    build_ground_truth_scene_graph,
    evaluate_fine_grained_scene_graph,
    evaluate_navigation_occupancy,
    evaluate_scene_graph,
    frustum_exposed_node_ids,
    observable_ground_truth_node_ids,
    write_navigation_ground_truth,
)
from dream.simulation.pose_protocol import PoseProtocol  # noqa: E402
from dream.scene_graph.taxonomy import load_taxonomy_aliases  # noqa: E402

sys.path.insert(0, str(ROOT / "tools"))
import simulated_world_model_experiment as EXPERIMENT_MODULE  # noqa: E402
from simulated_world_model_experiment import (  # noqa: E402
    fine_inspection_mode_executed_vlm,
    successful_active_inspection_parent_ids,
    write_world_model_audit,
    write_evaluation_html,
)


class SimulationExperimentTest(unittest.TestCase):
    def test_prepare_freezes_dynamic_schedule_and_verifies_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            schedule_path = root / "fine_objects.json"
            original_schedule = {
                "schema_version": "pbd-ag/dynamic-object-schedule/v2",
                "objects": {
                    "cup_gt": {
                        "category": "coffee_cup",
                        "model": "ckkwmj",
                        "initial": {"present": False},
                    }
                },
                "events": [],
            }
            schedule_path.write_text(
                json.dumps(original_schedule), encoding="utf-8"
            )
            config_path = root / "config.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "experiment": {
                            "output_root": str(root / "episodes")
                        },
                        "simulation": {
                            "scene": "freeze_scene",
                            "seed": 7,
                        },
                        "evaluation": {
                            "dynamic_object_schedule": str(schedule_path)
                        },
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            env_path = root / "episode.env"
            args = argparse.Namespace(
                config=str(config_path),
                episode_id="freeze_test",
                inspection_mode="none",
                skip_scene_graph=False,
            )
            with mock.patch.object(
                EXPERIMENT_MODULE, "LAST_ENV", env_path
            ):
                EXPERIMENT_MODULE.prepare(args)

            episode = root / "episodes" / "freeze_scene" / "freeze_test"
            manifest = json.loads(
                (episode / "episode_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            frozen_record = manifest["frozen_inputs"][
                "dynamic_object_schedule"
            ]
            frozen_path = Path(frozen_record["snapshot_path"])
            self.assertEqual(
                episode / "frozen_inputs/dynamic_object_schedule.json",
                frozen_path,
            )
            self.assertEqual(
                EXPERIMENT_MODULE.file_sha256(frozen_path),
                frozen_record["sha256"],
            )
            snapshot_path = Path(manifest["config_snapshot_path"])
            snapshot = yaml.safe_load(
                snapshot_path.read_text(encoding="utf-8")
            )
            self.assertEqual(
                str(frozen_path),
                snapshot["evaluation"]["dynamic_object_schedule"],
            )
            environment = env_path.read_text(encoding="utf-8")
            self.assertIn(
                f'export SIM_DYNAMIC_OBJECT_SCHEDULE="{frozen_path}"',
                environment,
            )
            self.assertIn(
                f'export SIM_CONFIG="{snapshot_path}"',
                environment,
            )

            schedule_path.write_text('{"changed": true}', encoding="utf-8")
            loaded, loaded_path = EXPERIMENT_MODULE.load_episode_config(
                episode, manifest
            )
            self.assertEqual(snapshot_path, loaded_path)
            self.assertEqual(
                str(frozen_path),
                loaded["evaluation"]["dynamic_object_schedule"],
            )
            self.assertEqual(
                original_schedule,
                json.loads(frozen_path.read_text(encoding="utf-8")),
            )

            frozen_path.write_text('{"tampered": true}', encoding="utf-8")
            with self.assertRaisesRegex(
                RuntimeError, "schedule snapshot hash mismatch"
            ):
                EXPERIMENT_MODULE.load_episode_config(episode, manifest)

    def test_formal_runner_requires_cuda_before_preparing_episode(self) -> None:
        runner = (
            ROOT / "tools" / "run_simulated_world_model_experiment.sh"
        ).read_text(encoding="utf-8")
        self.assertLess(
            runner.index('require_cuda_env "$CUDA_ENV"'),
            runner.index('"${PREPARE_ARGS[@]}"'),
        )
        self.assertIn("torch.cuda.is_available()", runner)
        mapper_block = runner.split("MAPPER_ARGS=(", 1)[1].split(")", 1)[0]
        self.assertIn("--device cuda", mapper_block)

    def test_online_memory_and_selective_vlm_are_forwarded_to_runner(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {
                "experiment": {"output_root": str(root)},
                "simulation": {"scene": "hotel_suite_large"},
                "taxonomy": {"fixture_classes": ["bed"]},
                "exploration": {
                    "online_fixture_vlm_verify": True,
                    "online_fixture_vlm_selective": True,
                    "online_fixture_vlm_direct_min_confirmations": 5,
                    "online_fixture_vlm_max_inflight_calls": 1,
                },
                "long_term_memory": {
                    "enabled": True,
                    "confirmation_probability": 0.74,
                    "retention_probability": 0.31,
                    "removal_probability": 0.11,
                },
            }
            env_path = root / "episode.env"
            with mock.patch.object(EXPERIMENT_MODULE, "LAST_ENV", env_path):
                EXPERIMENT_MODULE.write_env(
                    EXPERIMENT_MODULE.episode_layout(config, "memory_test"),
                    root / "config.yaml",
                    config,
                )
            environment = env_path.read_text(encoding="utf-8")
            self.assertIn('export SIM_ONLINE_MEMORY_ENABLED="1"', environment)
            self.assertIn(
                'export SIM_ONLINE_MEMORY_CONFIRMATION_PROBABILITY="0.74"',
                environment,
            )
            self.assertIn(
                'export SIM_FIXTURE_ONLINE_VLM_SELECTIVE="1"',
                environment,
            )
            self.assertIn(
                'export SIM_FIXTURE_ONLINE_VLM_DIRECT_MIN_CONFIRMATIONS="5"',
                environment,
            )

        runner = (
            ROOT / "tools" / "run_simulated_world_model_experiment.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("MAPPER_ARGS+=(--online-memory)", runner)
        self.assertIn(
            "MAPPER_ARGS+=(--fixture-online-vlm-selective)",
            runner,
        )

    def test_prepare_only_runner_cannot_inherit_qwen_verification(self) -> None:
        runner = (
            ROOT / "tools" / "run_simulated_world_model_experiment.sh"
        ).read_text(encoding="utf-8")
        self.assertIn(
            'if [[ "$RUN_FINE_INSPECTION" -ne 1 && '
            '"$EFFECTIVE_FIXTURE_ONLINE_VLM_VERIFY" -eq 1 ]]',
            runner,
        )
        self.assertIn(
            'if [[ "$EFFECTIVE_FIXTURE_ONLINE_VLM_VERIFY" -eq 1 ]]',
            runner,
        )
        self.assertNotIn(
            'if [[ "$SIM_FIXTURE_ONLINE_VLM_VERIFY" -eq 1 ]]',
            runner,
        )

    def test_frontier_graph_guidance_is_forwarded_with_safe_defaults(self) -> None:
        runner = (
            ROOT / "tools" / "run_simulated_world_model_experiment.sh"
        ).read_text(encoding="utf-8")
        self.assertIn(
            "--frontier-graph-guidance-weight "
            '"$SIM_FRONTIER_GRAPH_GUIDANCE_WEIGHT"',
            runner,
        )
        self.assertIn(
            "--frontier-graph-influence-radius-m "
            '"$SIM_FRONTIER_GRAPH_GUIDANCE_RADIUS_M"',
            runner,
        )

        cases = (
            ({}, "0.0", "2.5"),
            (
                {
                    "frontier_graph_guidance_weight": 0.35,
                    "frontier_graph_influence_radius_m": 3.25,
                },
                "0.35",
                "3.25",
            ),
        )
        for exploration, expected_weight, expected_radius in cases:
            with self.subTest(exploration=exploration):
                with tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    config = {
                        "experiment": {"output_root": str(root)},
                        "simulation": {"scene": "hotel_suite_large"},
                        "exploration": exploration,
                    }
                    env_path = root / "episode.env"
                    with mock.patch.object(EXPERIMENT_MODULE, "LAST_ENV", env_path):
                        EXPERIMENT_MODULE.write_env(
                            EXPERIMENT_MODULE.episode_layout(
                                config, "graph_guidance_test"
                            ),
                            root / "config.yaml",
                            config,
                        )
                    environment = env_path.read_text(encoding="utf-8")
                    self.assertIn(
                        "export SIM_FRONTIER_GRAPH_GUIDANCE_WEIGHT="
                        f'"{expected_weight}"',
                        environment,
                    )
                    self.assertIn(
                        "export SIM_FRONTIER_GRAPH_GUIDANCE_RADIUS_M="
                        f'"{expected_radius}"',
                        environment,
                    )

    def test_grocery_uses_structural_executor_map_for_dense_aisles(self) -> None:
        config = yaml.safe_load(
            (
                ROOT
                / "configs"
                / "simulation"
                / "grocery_store_cafe_full_pipeline.yaml"
            ).read_text(encoding="utf-8")
        )
        self.assertFalse(config["simulation"]["trav_map_with_objects"])

    def test_restaurant_uses_structural_executor_map_with_live_lidar_avoidance(self) -> None:
        config = yaml.safe_load(
            (
                ROOT
                / "configs"
                / "simulation"
                / "restaurant_brunch_full_pipeline.yaml"
            ).read_text(encoding="utf-8")
        )
        self.assertFalse(config["simulation"]["trav_map_with_objects"])
        self.assertTrue(config["simulation"]["open_doors_on_start"])
        self.assertEqual(2, config["exploration"]["fixture_min_confirmations"])
        self.assertGreaterEqual(
            config["sensor"]["lidar"]["planning_obstacle_inflation_m"],
            0.38 + 0.15,
        )
        self.assertEqual(
            3,
            config["sensor"]["lidar"]["navigation_warmup_frames"],
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config["experiment"]["output_root"] = str(root)
            env_path = root / "episode.env"
            with mock.patch.object(EXPERIMENT_MODULE, "LAST_ENV", env_path):
                EXPERIMENT_MODULE.write_env(
                    EXPERIMENT_MODULE.episode_layout(config, "restaurant_test"),
                    root / "config.yaml",
                    config,
                )
            self.assertIn(
                'export SIM_TRAV_MAP_WITH_OBJECTS="0"',
                env_path.read_text(encoding="utf-8"),
            )
            self.assertIn(
                'export SIM_OPEN_DOORS_ON_START="1"',
                env_path.read_text(encoding="utf-8"),
            )

        runner = (
            ROOT / "tools" / "run_simulated_world_model_experiment.sh"
        ).read_text(encoding="utf-8")
        self.assertIn(
            'CAPTURE_ARGS+=(--no-trav-map-with-objects)',
            runner,
        )
        self.assertIn(
            'CAPTURE_ARGS+=(--open-doors-on-start)',
            runner,
        )

    def test_hotel_inspection_arrival_radius_is_explicitly_forwarded(self) -> None:
        config = yaml.safe_load(
            (
                ROOT
                / "configs"
                / "simulation"
                / "hotel_suite_large_full_pipeline.yaml"
            ).read_text(encoding="utf-8")
        )
        exploration = config["exploration"]
        self.assertEqual(0.20, exploration["navigation_arrival_distance_m"])
        self.assertEqual(
            0.10,
            exploration["inspection_navigation_arrival_distance_m"],
        )

        runner = (
            ROOT / "tools" / "run_simulated_world_model_experiment.sh"
        ).read_text(encoding="utf-8")
        self.assertIn(
            "--inspection-navigation-arrival-distance-m "
            '"$SIM_INSPECTION_NAVIGATION_ARRIVAL_DISTANCE_M"',
            runner,
        )

    def test_class_depth_contract_override_is_serialized_into_runner_environment(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {
                "experiment": {"output_root": str(root)},
                "simulation": {"scene": "hotel_suite_large"},
                "taxonomy": {"fixture_classes": ["bed", "nightstand", "shelf"]},
                "exploration": {"fixture_image_margin_ratio": 0.08},
                "inspection": {
                    "min_projected_support_area_ratio": 0.08,
                    "class_min_projected_support_area_ratio": {
                        "nightstand": 0.06,
                    },
                    "min_depth_consistent_surface_ratio": 0.35,
                    "class_min_depth_consistent_surface_ratio": {
                        "shelf": 0.20,
                        "nightstand": 0.80,
                    },
                    "support_focus_classes": ["bed", "nightstand"],
                    "support_focus_height_offsets_m": {
                        "bed": 0.0,
                        "nightstand": 0.08,
                    },
                },
            }
            env_path = root / "episode.env"
            with mock.patch.object(EXPERIMENT_MODULE, "LAST_ENV", env_path):
                EXPERIMENT_MODULE.write_env(
                    EXPERIMENT_MODULE.episode_layout(config, "test_episode"),
                    root / "config.yaml",
                    config,
                )

            environment = env_path.read_text(encoding="utf-8")
            self.assertIn(
                'export SIM_INSPECTION_MIN_DEPTH_CONSISTENT_SURFACE_RATIO="0.35"',
                environment,
            )
            self.assertIn(
                'export SIM_FIXTURE_MIN_PROJECTED_SUPPORT_AREA_RATIO="0.08"',
                environment,
            )
            self.assertIn(
                'export SIM_FIXTURE_CLASS_MIN_PROJECTED_SUPPORT_AREA_RATIO="nightstand=0.06"',
                environment,
            )
            self.assertIn(
                'export SIM_INSPECTION_CLASS_MIN_PROJECTED_SUPPORT_AREA_RATIO="nightstand=0.06"',
                environment,
            )
            self.assertIn(
                'export SIM_INSPECTION_CLASS_MIN_DEPTH_CONSISTENT_SURFACE_RATIO="nightstand=0.8,shelf=0.2"',
                environment,
            )
            self.assertIn(
                'export SIM_INSPECTION_SUPPORT_FOCUS_CLASSES="bed,nightstand"',
                environment,
            )
            self.assertIn(
                'export SIM_INSPECTION_SUPPORT_FOCUS_HEIGHT_OFFSETS_M="bed=0,nightstand=0.08"',
                environment,
            )
            self.assertIn(
                'export SIM_FIXTURE_IMAGE_MARGIN_RATIO="0.08"',
                environment,
            )
            self.assertIn(
                'export SIM_INSPECTION_IMAGE_MARGIN_RATIO="0.08"',
                environment,
            )
            self.assertIn(
                'export SIM_INSPECTION_NAVIGATION_ARRIVAL_DISTANCE_M="0.1"',
                environment,
            )

    def test_reconciled_partial_summary_keeps_completed_vlm_audit_true(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            audit = write_world_model_audit(
                Path(temporary) / "world_model_audit.json",
                config={
                    "inspection": {"target_fixture_classes": ["bed"]},
                    "taxonomy": {"fixture_classes": ["bed"]},
                },
                object_summary={"objects": []},
                ground_truth={"nodes": {}, "edges": []},
                predicted=None,
                evaluation=None,
                fine_inspection={
                    "mode": "online_execute_reconciled",
                    "status": "partial_failure",
                    "targets_requested": 2,
                    "targets_completed": 1,
                    "targets_failed": 1,
                    "records": [
                        {
                            "status": "completed",
                            "vlm_execution_evidence": {"passed": True},
                        }
                    ],
                },
                inspection_capture_index={"captures": []},
                visited_fixtures={"visited": []},
                requested_pipeline={"inspection_mode": "execute"},
            )

            execution = audit["fine_inspection_execution"]
            self.assertTrue(execution["vlm_actually_completed"])
            self.assertEqual(1, execution["targets_failed"])

    def test_fine_inspection_execution_modes_survive_online_reconciliation(self) -> None:
        for mode in ("execute", "online_execute", "online_execute_reconciled"):
            with self.subTest(mode=mode):
                self.assertTrue(fine_inspection_mode_executed_vlm(mode))
        for mode in (None, "prepare_only", "none", "failed"):
            with self.subTest(mode=mode):
                self.assertFalse(fine_inspection_mode_executed_vlm(mode))

    def test_evaluation_html_accepts_null_metrics_before_any_match(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / "evaluation.html"
            write_evaluation_html(
                report,
                manifest={"episode_id": "null_metrics", "scene": "restaurant_brunch"},
                summary={
                    "metrics": {
                        "node_detection": {"f1": 0.0},
                        "center_error_m": {"mean": None},
                        "parent_relation": {"relation_accuracy": None},
                    },
                    "capture": {"num_frames": 18, "trajectory_quality": {}},
                    "mapping": {"processed_frames": 18},
                },
                prefix_metrics=None,
            )
            contents = report.read_text(encoding="utf-8")
            self.assertIn("Mean center error", contents)
            self.assertIn("0.000 m", contents)

    def test_frustum_exposure_separates_front_and_back_objects(self) -> None:
        graph = build_ground_truth_scene_graph(
            {
                "objects": [
                    {"name": "desk_front", "category": "desk", "bbox_min": [-0.5, -0.5, 2.0], "bbox_max": [0.5, 0.5, 3.0]},
                    {"name": "desk_back", "category": "desk", "bbox_min": [-0.5, -0.5, -3.0], "bbox_max": [0.5, 0.5, -2.0]},
                ]
            },
            fixture_classes=["desk"],
            evaluated_classes=["desk"],
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pose_path, intrinsics_path = root / "pose.npy", root / "k.npy"
            np.save(pose_path, np.eye(4, dtype=np.float32))
            np.save(intrinsics_path, np.asarray([[100, 0, 50], [0, 100, 50], [0, 0, 1]], dtype=np.float32))
            exposed, metadata = frustum_exposed_node_ids(
                graph,
                [{"camera_pose_path": str(pose_path), "intrinsics_path": str(intrinsics_path), "width": 100, "height": 100}],
            )
        self.assertIn("desk_front", exposed)
        self.assertNotIn("desk_back", exposed)
        self.assertEqual(1, metadata["exposed_count"])

    def test_observable_ground_truth_rejects_depth_occluded_node(self) -> None:
        graph = build_ground_truth_scene_graph(
            {
                "objects": [
                    {
                        "name": "desk_front",
                        "category": "desk",
                        "bbox_min": [-0.4, -0.4, 2.0],
                        "bbox_max": [0.4, 0.4, 2.4],
                    },
                    {
                        "name": "desk_occluded",
                        "category": "desk",
                        "bbox_min": [-0.4, -0.4, 4.0],
                        "bbox_max": [0.4, 0.4, 4.4],
                    },
                ]
            },
            fixture_classes=["desk"],
            evaluated_classes=["desk"],
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pose_path = root / "pose.npy"
            intrinsics_path = root / "k.npy"
            depth_path = root / "depth.png"
            np.save(pose_path, np.eye(4, dtype=np.float32))
            np.save(
                intrinsics_path,
                np.asarray(
                    [[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]],
                    dtype=np.float32,
                ),
            )
            Image.fromarray(
                np.full((100, 100), 2000, dtype=np.uint16),
                mode="I;16",
            ).save(depth_path)
            observable, metadata = observable_ground_truth_node_ids(
                graph,
                [
                    {
                        "frame_id": 0,
                        "camera_pose_path": str(pose_path),
                        "intrinsics_path": str(intrinsics_path),
                        "depth_path": str(depth_path),
                    }
                ],
                depth_scale=1000.0,
                depth_tolerance_m=0.15,
                samples_per_axis=3,
                min_visible_samples=2,
            )
        self.assertIn("desk_front", observable)
        self.assertNotIn("desk_occluded", observable)
        self.assertTrue(metadata["occlusion_aware"])
        self.assertEqual(
            "recorded_depth_aabb_surface_line_of_sight",
            metadata["method"],
        )

    def test_pose_protocol_preserves_camera_extrinsics(self) -> None:
        base = np.eye(4, dtype=np.float32)
        base[:2, 3] = [1.0, 2.0]
        camera_in_base = np.eye(4, dtype=np.float32)
        camera_in_base[:3, 3] = [0.3, 0.0, 1.2]
        camera = base @ camera_in_base
        protocol = PoseProtocol(
            mode="drift",
            seed=11,
            translation_noise_std_m=0.02,
            yaw_noise_std_deg=1.0,
            translation_drift_m_per_m=0.05,
            yaw_drift_deg_per_m=2.0,
        )
        perturbed_camera, perturbed_base, metadata = protocol.apply(camera, base)
        np.testing.assert_allclose(
            np.linalg.inv(perturbed_base) @ perturbed_camera,
            camera_in_base,
            atol=1e-6,
        )
        self.assertEqual("drift", metadata["mode"])

    def object_summary(self) -> dict:
        return {
            "objects": [
                {
                    "name": "floors_0",
                    "category": "floors",
                    "bbox_min": [-2.0, -2.0, -0.1],
                    "bbox_max": [2.0, 2.0, 0.0],
                },
                {
                    "name": "desk_asset_0",
                    "category": "desk",
                    "position": [0.0, 0.0, 0.4],
                    "bbox_min": [-0.6, -0.4, 0.0],
                    "bbox_max": [0.6, 0.4, 0.8],
                },
                {
                    "name": "cup_asset_0",
                    "category": "cup",
                    "position": [0.2, 0.0, 0.9],
                    "bbox_min": [0.15, -0.05, 0.8],
                    "bbox_max": [0.25, 0.05, 1.0],
                },
            ],
            "relations": [
                {"child_id": "cup_asset_0", "parent_id": "desk_asset_0", "relation": "on"}
            ],
        }

    def test_ground_truth_graph_uses_explicit_support_relation(self) -> None:
        graph = build_ground_truth_scene_graph(
            self.object_summary(), fixture_classes=["desk"], evaluated_classes=["desk", "cup"]
        )
        self.assertEqual("floor", graph["nodes"]["floor_0"]["class_name"])
        self.assertEqual("floor_0", graph["nodes"]["desk_asset_0"]["parent_id"])
        self.assertEqual("desk_asset_0", graph["nodes"]["cup_asset_0"]["parent_id"])
        self.assertEqual("on", graph["nodes"]["cup_asset_0"]["parent_relation"])

    def test_ground_truth_preserves_source_class_when_aliasing_task_taxonomy(self) -> None:
        summary = {
            "objects": [
                {
                    "name": "checkout_counter_0",
                    "category": "checkout_counter",
                    "bbox_min": [-0.5, -0.5, 0.0],
                    "bbox_max": [0.5, 0.5, 1.0],
                }
            ]
        }
        graph = build_ground_truth_scene_graph(
            summary,
            fixture_classes=["service counter"],
            evaluated_classes=["service counter"],
            class_aliases={"checkout counter": "service counter"},
        )
        node = graph["nodes"]["checkout_counter_0"]
        self.assertEqual("service counter", node["class_name"])
        self.assertEqual("checkout counter", node["evidence"]["source_class_name"])
        self.assertEqual(
            {"checkout counter": "service counter"},
            graph["metadata"]["class_aliases"],
        )

    def test_scene_graph_metrics_match_ids_independently(self) -> None:
        ground_truth = build_ground_truth_scene_graph(
            self.object_summary(), fixture_classes=["desk"], evaluated_classes=["desk", "cup"]
        )
        predicted = {
            "nodes": {
                "floor_0": {"class_name": "floor", "center": [0, 0, 0]},
                "desk_1": {
                    "class_name": "desk",
                    "center": [0.05, 0.0, 0.4],
                    "parent_id": "floor_0",
                    "parent_relation": "on",
                },
                "cup_1": {
                    "class_name": "cup",
                    "center": [0.22, 0.0, 0.9],
                    "parent_id": "desk_1",
                    "parent_relation": "on",
                },
            }
        }
        metrics = evaluate_scene_graph(
            predicted, ground_truth, classes=["desk", "cup"], max_center_distance_m=0.5
        )
        self.assertEqual(1.0, metrics["node_detection"]["f1"])
        self.assertEqual(1.0, metrics["node_detection_by_class"]["desk"]["f1"])
        self.assertEqual(1.0, metrics["node_detection_by_class"]["cup"]["f1"])
        self.assertEqual(2, metrics["parent_relation"]["evaluated"])
        self.assertEqual(1.0, metrics["parent_relation"]["parent_accuracy"])
        self.assertEqual(1.0, metrics["parent_relation"]["relation_accuracy"])

    def test_scene_graph_geometry_aware_metric_matches_long_partial_fixture(self) -> None:
        ground_truth = {
            "nodes": {
                "floor_0": {"class_name": "floor", "center": [0.0, 0.0, 0.0]},
                "shelf_gt": {
                    "class_name": "shelf",
                    "center": [0.0, 2.0, 1.0],
                    "bbox_min": [-0.5, -2.0, 0.0],
                    "bbox_max": [0.5, 6.0, 2.0],
                    "parent_id": "floor_0",
                    "parent_relation": "on",
                },
            }
        }
        predicted = {
            "nodes": {
                "floor_0": {"class_name": "floor", "center": [0.0, 0.0, 0.0]},
                "shelf_fragment": {
                    "class_name": "shelf",
                    "center": [0.0, -0.5, 1.0],
                    "bbox_min": [-0.45, -1.5, 0.1],
                    "bbox_max": [0.45, 0.5, 1.9],
                    "parent_id": "floor_0",
                    "parent_relation": "on",
                },
            }
        }
        strict = evaluate_scene_graph(
            predicted,
            ground_truth,
            classes=["shelf"],
            max_center_distance_m=1.0,
        )
        geometry_aware = evaluate_scene_graph(
            predicted,
            ground_truth,
            classes=["shelf"],
            max_center_distance_m=1.0,
            min_bbox_overlap_over_smaller=0.30,
        )
        self.assertEqual(0, strict["node_detection"]["true_positive"])
        self.assertEqual(1, geometry_aware["node_detection"]["true_positive"])
        self.assertEqual("bbox_overlap", geometry_aware["matches"][0]["match_basis"])
        self.assertGreater(geometry_aware["matches"][0]["bbox_overlap_over_smaller"], 0.8)

    def test_scene_graph_geometry_aware_metric_rejects_nearby_nonoverlapping_fixture(self) -> None:
        ground_truth = {
            "nodes": {
                "shelf_gt": {
                    "class_name": "shelf",
                    "center": [0.0, 0.0, 1.0],
                    "bbox_min": [-0.5, -0.5, 0.0],
                    "bbox_max": [0.5, 0.5, 2.0],
                }
            }
        }
        predicted = {
            "nodes": {
                "shelf_pred": {
                    "class_name": "shelf",
                    "center": [1.2, 0.0, 1.0],
                    "bbox_min": [0.7, -0.5, 0.0],
                    "bbox_max": [1.7, 0.5, 2.0],
                }
            }
        }
        metrics = evaluate_scene_graph(
            predicted,
            ground_truth,
            classes=["shelf"],
            max_center_distance_m=1.0,
            min_bbox_overlap_over_smaller=0.30,
        )
        self.assertEqual(0, metrics["node_detection"]["true_positive"])

    def test_navigation_export_flips_omnigibson_y_axis(self) -> None:
        traversability = np.asarray([[255, 0], [0, 255]], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as temporary:
            metadata = write_navigation_ground_truth(
                traversability, resolution_m=0.1, output_dir=temporary
            )
            image = np.asarray(Image.open(metadata["map_pgm"]))
            np.testing.assert_array_equal(image, np.asarray([[0, 254], [254, 0]], dtype=np.uint8))
            map_yaml = yaml.safe_load(Path(metadata["map_yaml"]).read_text(encoding="utf-8"))
            self.assertEqual([-0.1, -0.1, 0.0], map_yaml["origin"])
            saved = json.loads(
                (Path(temporary) / "navigation_gt_metadata.json").read_text(encoding="utf-8")
            )
            self.assertEqual(2, saved["free_cells"])

    def test_navigation_metrics_resample_in_world_coordinates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            gt_dir, pred_dir = root / "gt", root / "pred"
            gt_dir.mkdir()
            pred_dir.mkdir()
            gt = np.asarray([[0, 254], [254, 0]], dtype=np.uint8)
            Image.fromarray(gt, mode="L").save(gt_dir / "map.pgm")
            (gt_dir / "map.yaml").write_text(
                yaml.safe_dump({"image": "map.pgm", "resolution": 0.1, "origin": [0.0, 0.0, 0.0]}),
                encoding="utf-8",
            )
            # Twice the pixel resolution, but the same metric map and labels.
            predicted = np.repeat(np.repeat(gt, 2, axis=0), 2, axis=1)
            Image.fromarray(predicted, mode="L").save(pred_dir / "map.pgm")
            (pred_dir / "map.yaml").write_text(
                yaml.safe_dump({"image": "map.pgm", "resolution": 0.05, "origin": [0.0, 0.0, 0.0]}),
                encoding="utf-8",
            )
            metrics = evaluate_navigation_occupancy(pred_dir / "map.yaml", gt_dir / "map.yaml")
            self.assertEqual(1.0, metrics["known_coverage"])
            self.assertEqual(1.0, metrics["known_cell_accuracy"])
            self.assertEqual(1.0, metrics["free"]["iou"])
            self.assertEqual(1.0, metrics["occupied"]["iou"])

    def test_shelf_parts_are_aggregated_and_scene_spanning_assets_excluded(self) -> None:
        objects = []
        for index, z_value in enumerate((0.2, 0.6, 1.0, 1.4)):
            objects.append(
                {
                    "name": f"shelf_board_{index}",
                    "category": "shelf",
                    "room_instances": ["bedroom_0"],
                    "bbox_min": [-0.5, -0.2, z_value],
                    "bbox_max": [0.5, 0.2, z_value + 0.08],
                }
            )
        objects.append(
            {
                "name": "shelf_scene_shell",
                "category": "shelf",
                "room_instances": ["corridor_0"],
                "bbox_min": [-4.0, -0.2, 0.0],
                "bbox_max": [4.0, 0.2, 2.0],
            }
        )
        graph = build_ground_truth_scene_graph(
            {"objects": objects},
            fixture_classes=["shelf"],
            evaluated_classes=["shelf"],
            aggregate_fixture_classes=["shelf"],
            fixture_assembly_xy_gap_m=0.15,
            max_fixture_horizontal_span_m=3.5,
        )
        shelves = [
            node for node in graph["nodes"].values() if node.get("class_name") == "shelf"
        ]
        self.assertEqual(1, len(shelves))
        aggregation = graph["metadata"]["fixture_assembly_aggregation"]
        self.assertEqual(3, aggregation["merged_source_objects"])
        self.assertEqual(1, len(graph["metadata"]["excluded_fixtures"]))

    def test_fixture_parts_are_aggregated_after_taxonomy_aliasing(self) -> None:
        objects = [
            {
                "name": "bottom_cabinet_0",
                "category": "bottom_cabinet_no_top",
                "room_instances": ["kitchen_0"],
                "bbox_min": [0.0, 0.0, 0.0],
                "bbox_max": [1.0, 0.6, 0.9],
            },
            {
                "name": "countertop_0",
                "category": "countertop",
                "room_instances": ["kitchen_0"],
                "bbox_min": [0.0, 0.0, 0.9],
                "bbox_max": [1.0, 0.6, 0.95],
            },
            {
                "name": "top_cabinet_0",
                "category": "top_cabinet",
                "room_instances": ["kitchen_0"],
                "bbox_min": [0.0, 0.1, 1.3],
                "bbox_max": [1.0, 0.6, 2.1],
            },
        ]
        graph = build_ground_truth_scene_graph(
            {"objects": objects},
            fixture_classes=["cabinet"],
            evaluated_classes=["cabinet"],
            aggregate_fixture_classes=["cabinet"],
            fixture_assembly_xy_gap_m=0.15,
            class_aliases={
                "bottom cabinet no top": "cabinet",
                "countertop": "cabinet",
                "top cabinet": "cabinet",
            },
        )
        cabinets = [
            node
            for node in graph["nodes"].values()
            if node.get("class_name") == "cabinet"
        ]
        self.assertEqual(1, len(cabinets))
        self.assertEqual(
            2,
            graph["metadata"]["fixture_assembly_aggregation"][
                "merged_source_objects"
            ],
        )

    def test_fixture_assembly_does_not_merge_perpendicular_aabbs(self) -> None:
        objects = [
            {
                "name": "shelf_horizontal",
                "category": "shelf",
                "room_instances": ["living_room_0"],
                "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
                "bbox_min": [-2.0, -0.2, 0.0],
                "bbox_max": [2.0, 0.2, 2.0],
            },
            {
                "name": "shelf_vertical",
                "category": "shelf",
                "room_instances": ["living_room_0"],
                "orientation_xyzw": [
                    0.0,
                    0.0,
                    0.70710678,
                    0.70710678,
                ],
                "bbox_min": [-0.2, -2.0, 0.0],
                "bbox_max": [0.2, 2.0, 2.0],
            },
        ]
        graph = build_ground_truth_scene_graph(
            {"objects": objects},
            fixture_classes=["shelf"],
            evaluated_classes=["shelf"],
            aggregate_fixture_classes=["shelf"],
            fixture_assembly_xy_gap_m=0.15,
            fixture_assembly_max_yaw_difference_deg=20.0,
        )
        shelves = [
            node
            for node in graph["nodes"].values()
            if node.get("class_name") == "shelf"
        ]
        self.assertEqual(2, len(shelves))
        self.assertEqual(
            0,
            graph["metadata"]["fixture_assembly_aggregation"][
                "merged_source_objects"
            ],
        )

    def test_lidar_surface_metric_handles_thin_lines_and_coarser_gt(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            gt_dir, pred_dir = root / "gt", root / "pred"
            gt_dir.mkdir()
            pred_dir.mkdir()
            gt = np.zeros((20, 20), dtype=np.uint8)
            gt[2:18, 2:18] = 254
            Image.fromarray(gt, mode="L").save(gt_dir / "map.pgm")
            (gt_dir / "map.yaml").write_text(
                yaml.safe_dump({"image": "map.pgm", "resolution": 0.1, "origin": [0.0, 0.0, 0.0]}),
                encoding="utf-8",
            )
            predicted = np.full((40, 40), 205, dtype=np.uint8)
            predicted[4:36, 4:36] = 254
            predicted[4, 4:36] = 0
            predicted[35, 4:36] = 0
            predicted[4:36, 4] = 0
            predicted[4:36, 35] = 0
            Image.fromarray(predicted, mode="L").save(pred_dir / "map.pgm")
            (pred_dir / "map.yaml").write_text(
                yaml.safe_dump({"image": "map.pgm", "resolution": 0.05, "origin": [0.0, 0.0, 0.0]}),
                encoding="utf-8",
            )
            metrics = evaluate_navigation_occupancy(
                pred_dir / "map.yaml", gt_dir / "map.yaml", obstacle_tolerance_m=0.15
            )
            self.assertGreater(metrics["occupied_surface"]["f1"], 0.90)
            self.assertGreater(metrics["free_space_coverage"], 0.90)

    def test_fine_grained_metrics_penalize_hallucinations_and_require_parent(self) -> None:
        summary = {
            "objects": [
                {
                    "name": "nightstand_asset",
                    "category": "nightstand",
                    "bbox_min": [-0.5, -0.4, 0.0],
                    "bbox_max": [0.5, 0.4, 0.6],
                },
                {
                    "name": "lamp_asset",
                    "category": "table_lamp",
                    "bbox_min": [-0.1, -0.1, 0.6],
                    "bbox_max": [0.1, 0.1, 1.0],
                },
            ]
        }
        coarse = build_ground_truth_scene_graph(
            summary,
            fixture_classes=["nightstand"],
            evaluated_classes=["nightstand"],
        )
        fine_gt = build_fine_grained_ground_truth(
            summary, coarse, fixture_classes=["nightstand"]
        )
        predicted = {
            "nodes": {
                "nightstand_1": {"class_name": "nightstand", "center": [0.0, 0.0, 0.3]},
                "nightstand_1::local::capture::lamp_1": {
                    "class_name": "lamp",
                    "center": [0.02, 0.0, 0.8],
                    "parent_id": "nightstand_1",
                    "parent_relation": "on",
                    "source": "local_fine_grained_image",
                },
                "nightstand_1::local::capture::notebook_1": {
                    "class_name": "notebook",
                    "center": [0.1, 0.0, 0.65],
                    "parent_id": "nightstand_1",
                    "parent_relation": "on",
                    "source": "local_fine_grained_image",
                },
            }
        }
        metrics = evaluate_fine_grained_scene_graph(
            predicted,
            fine_gt,
            coarse_matches=[
                {"predicted_id": "nightstand_1", "ground_truth_id": "nightstand_asset"}
            ],
        )
        self.assertEqual(1.0, metrics["node_detection"]["recall"])
        self.assertEqual(0.5, metrics["node_detection"]["precision"])
        self.assertIn("nightstand_1::local::capture::notebook_1", metrics["unmatched_predictions"])

    def test_fine_taxonomy_alias_maps_omnigibson_water_bottle(self) -> None:
        aliases = load_taxonomy_aliases(
            ROOT / "configs/scene_graph/july_demo_keyword_taxonomy.yaml"
        )
        self.assertEqual("bottled water", aliases["water bottle"])
        self.assertEqual("coffee cup", aliases["soda cup"])
        self.assertEqual("drink bottle", aliases["bottle of tea"])
        self.assertEqual("drink bottle", aliases["plastic bottle"])
        self.assertEqual("drink bottle", aliases["used drink bottle"])
        summary = {
            "objects": [
                {
                    "name": "table_asset",
                    "category": "table",
                    "bbox_min": [-0.6, -0.5, 0.0],
                    "bbox_max": [0.6, 0.5, 0.8],
                },
                {
                    "name": "water_bottle_asset",
                    "category": "water_bottle",
                    "bbox_min": [-0.05, -0.05, 0.8],
                    "bbox_max": [0.05, 0.05, 1.1],
                },
            ],
            "relations": [
                {
                    "child_id": "water_bottle_asset",
                    "parent_id": "table_asset",
                    "relation": "on",
                }
            ],
        }
        coarse = build_ground_truth_scene_graph(
            summary,
            fixture_classes=["table"],
            evaluated_classes=["table"],
        )
        fine_gt = build_fine_grained_ground_truth(
            summary,
            coarse,
            fixture_classes=["table"],
            evaluated_classes=["bottled water"],
            class_aliases=aliases,
        )
        bottle = fine_gt["nodes"]["water_bottle_asset"]
        self.assertEqual("bottled water", bottle["class_name"])
        self.assertEqual("water bottle", bottle["evidence"]["source_class_name"])
        metrics = evaluate_fine_grained_scene_graph(
            {
                "nodes": {
                    "table_1": {"class_name": "table", "center": [0.0, 0.0, 0.4]},
                    "table_1::local::capture::bottle_1": {
                        "class_name": "water_bottle",
                        "center": [0.0, 0.0, 0.95],
                        "parent_id": "table_1",
                        "parent_relation": "on",
                        "source": "local_fine_grained_image",
                    },
                }
            },
            fine_gt,
            coarse_matches=[
                {"predicted_id": "table_1", "ground_truth_id": "table_asset"}
            ],
            inspected_predicted_parent_ids=["table_1"],
            class_aliases=aliases,
        )
        self.assertEqual(1.0, metrics["node_detection"]["f1"])
        self.assertEqual("bottled water", metrics["matches"][0]["class_name"])

    def test_fine_metrics_scope_only_successfully_inspected_matched_parent(self) -> None:
        summary = {
            "objects": [
                {
                    "name": "bed_asset_0",
                    "category": "bed",
                    "bbox_min": [-1.0, -0.5, 0.0],
                    "bbox_max": [0.0, 0.5, 0.6],
                },
                {
                    "name": "bed_asset_1",
                    "category": "bed",
                    "bbox_min": [1.0, -0.5, 0.0],
                    "bbox_max": [2.0, 0.5, 0.6],
                },
                {
                    "name": "notebook_asset_0",
                    "category": "notebook",
                    "bbox_min": [-0.6, -0.1, 0.6],
                    "bbox_max": [-0.3, 0.1, 0.65],
                },
                {
                    "name": "notebook_asset_1",
                    "category": "notebook",
                    "bbox_min": [1.4, -0.1, 0.6],
                    "bbox_max": [1.7, 0.1, 0.65],
                },
            ],
            "relations": [
                {"child_id": "notebook_asset_0", "parent_id": "bed_asset_0", "relation": "on"},
                {"child_id": "notebook_asset_1", "parent_id": "bed_asset_1", "relation": "on"},
            ],
        }
        coarse = build_ground_truth_scene_graph(
            summary,
            fixture_classes=["bed"],
            evaluated_classes=["bed"],
        )
        fine_gt = build_fine_grained_ground_truth(
            summary,
            coarse,
            fixture_classes=["bed"],
            evaluated_classes=["notebook"],
        )
        predicted = {
            "nodes": {
                "bed_1": {"class_name": "bed", "center": [-0.5, 0.0, 0.3]},
                "bed_2": {"class_name": "bed", "center": [1.5, 0.0, 0.3]},
                "bed_1::local::capture::notebook_1": {
                    "class_name": "notebook",
                    "center": [-0.45, 0.0, 0.625],
                    "parent_id": "bed_1",
                    "parent_relation": "on",
                    "source": "local_fine_grained_image",
                },
                "bed_2::local::capture::lamp_1": {
                    "class_name": "lamp",
                    "center": [1.5, 0.0, 0.9],
                    "parent_id": "bed_2",
                    "parent_relation": "on",
                    "source": "local_fine_grained_image",
                },
            }
        }
        metrics = evaluate_fine_grained_scene_graph(
            predicted,
            fine_gt,
            coarse_matches=[
                {"predicted_id": "bed_1", "ground_truth_id": "bed_asset_0"},
                {"predicted_id": "bed_2", "ground_truth_id": "bed_asset_1"},
            ],
            inspected_predicted_parent_ids=["bed_1"],
        )
        self.assertEqual(1, metrics["node_detection"]["expected"])
        self.assertEqual(1, metrics["node_detection"]["predicted"])
        self.assertEqual(1.0, metrics["node_detection"]["f1"])
        self.assertEqual([], metrics["unmatched_ground_truth"])
        self.assertNotIn("lamp", metrics["per_class"])
        self.assertEqual(
            "successful_active_inspections_with_coarse_gt_match",
            metrics["settings"]["evaluation_scope"],
        )

    def test_successful_active_inspection_scope_uses_execution_records_only(self) -> None:
        def record(target_id: str, *, status: str = "completed", passed: bool = True) -> dict:
            return {
                "target_id": target_id,
                "status": status,
                "active_capture_match": {"capture_id": f"capture_{target_id}"},
                "selected_observation": {
                    "selection_source": "active_arrival_highres_capture",
                    "support_view_contract": {"passed": passed},
                },
                "result": {"state": "inspection_completed", "target_object_id": target_id},
            }

        summary = {
            "records": [
                record("bed_good"),
                record("bed_failed", status="failed"),
                record("bed_bad_view", passed=False),
            ]
        }
        self.assertEqual(
            ["bed_good"],
            successful_active_inspection_parent_ids(summary),
        )

    def test_full_frozen_fine_gt_keeps_uninspected_parent_children_as_false_negatives(
        self,
    ) -> None:
        summary = {
            "objects": [
                {
                    "name": "bed_asset_0",
                    "category": "bed",
                    "bbox_min": [-1.0, -0.5, 0.0],
                    "bbox_max": [0.0, 0.5, 0.6],
                },
                {
                    "name": "bed_asset_1",
                    "category": "bed",
                    "bbox_min": [1.0, -0.5, 0.0],
                    "bbox_max": [2.0, 0.5, 0.6],
                },
                {
                    "name": "notebook_asset_0",
                    "category": "notebook",
                    "bbox_min": [-0.6, -0.1, 0.6],
                    "bbox_max": [-0.3, 0.1, 0.65],
                },
                {
                    "name": "notebook_asset_1",
                    "category": "notebook",
                    "bbox_min": [1.4, -0.1, 0.6],
                    "bbox_max": [1.7, 0.1, 0.65],
                },
            ],
            "relations": [
                {
                    "child_id": "notebook_asset_0",
                    "parent_id": "bed_asset_0",
                    "relation": "on",
                },
                {
                    "child_id": "notebook_asset_1",
                    "parent_id": "bed_asset_1",
                    "relation": "on",
                },
            ],
        }
        coarse = build_ground_truth_scene_graph(
            summary,
            fixture_classes=["bed"],
            evaluated_classes=["bed"],
        )
        fine_gt = build_fine_grained_ground_truth(
            summary,
            coarse,
            fixture_classes=["bed"],
            evaluated_classes=["notebook"],
        )
        predicted = {
            "nodes": {
                "bed_1::local::capture::notebook_1": {
                    "class_name": "notebook",
                    "center": [-0.45, 0.0, 0.625],
                    "parent_id": "bed_1",
                    "parent_relation": "on",
                    "source": "local_fine_grained_image",
                }
            }
        }
        metrics = evaluate_fine_grained_scene_graph(
            predicted,
            fine_gt,
            coarse_matches=[
                {"predicted_id": "bed_1", "ground_truth_id": "bed_asset_0"},
                {"predicted_id": "bed_2", "ground_truth_id": "bed_asset_1"},
            ],
            inspected_predicted_parent_ids=None,
        )
        self.assertEqual(2, metrics["node_detection"]["expected"])
        self.assertEqual(1, metrics["node_detection"]["true_positive"])
        self.assertEqual(0.5, metrics["node_detection"]["recall"])
        self.assertEqual(
            "full_frozen_fine_gt",
            metrics["settings"]["evaluation_scope"],
        )


if __name__ == "__main__":
    unittest.main()
