from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from dream.paper_baselines.active import FrontierCandidate, rank_frontiers
from dream.paper_baselines.evaluation import evaluate_prediction
from dream.paper_baselines.memory import run_memory_baseline, run_memory_baseline_timeline
from dream.paper_baselines.protocol import prepare_episode_protocol
from dream.paper_baselines.registry import BASELINES


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def observation(label: str, x: float, source: str) -> dict[str, object]:
    return {
        "source_node_id": source,
        "class_name": label,
        "center": [x, 0.0, 0.5],
        "bbox_min": [x - 0.2, -0.2, 0.0],
        "bbox_max": [x + 0.2, 0.2, 1.0],
        "confidence": 0.8,
        "parent_id": "floor_0",
        "parent_relation": "on",
    }


class PaperBaselineTest(unittest.TestCase):
    def test_registry_pins_all_official_baselines(self) -> None:
        for name in ("dynamem", "conceptgraphs", "vlfm"):
            self.assertTrue(BASELINES[name].official_url)
            self.assertEqual(40, len(BASELINES[name].pinned_commit or ""))

    def test_memory_updates_distinguish_clear_add_and_append_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            stream = Path(temporary) / "observations.jsonl"
            batches = [
                {"frame": 20, "observations": [observation("table", 0.0, "table_a")]},
                {"frame": 40, "observations": [observation("fridge", 2.0, "fridge_a")]},
            ]
            stream.write_text("\n".join(json.dumps(item) for item in batches) + "\n")
            dynamem, dynamem_manifest = run_memory_baseline("dynamem", stream)
            append, append_manifest = run_memory_baseline("append_only", stream)
            self.assertEqual({"floor", "fridge"}, {n["class_name"] for n in dynamem["nodes"].values()})
            self.assertEqual(
                {"floor", "fridge", "table"},
                {n["class_name"] for n in append["nodes"].values()},
            )
            self.assertEqual(1, dynamem_manifest["events"]["remove"])
            self.assertEqual(0, append_manifest["events"]["remove"])
            self.assertEqual("adapted_core", dynamem_manifest["fidelity"])
            self.assertFalse(dynamem_manifest["official_backend_executed"])
            self.assertFalse(dynamem_manifest["official_equivalence_claimed"])
            self.assertEqual("mechanism_control_non_official", dynamem_manifest["paper_table_scope"])

    def test_no_persistent_id_reassigns_identity_without_changing_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            stream = Path(temporary) / "observations.jsonl"
            batches = [
                {"frame": 20, "observations": [observation("table", 0.0, "table_a")]},
                {"frame": 40, "observations": [observation("table", 0.1, "table_a")]},
                {"frame": 60, "observations": [observation("table", 0.2, "table_a")]},
            ]
            stream.write_text("\n".join(json.dumps(item) for item in batches) + "\n")
            proposed = run_memory_baseline_timeline("pbd_ag", stream)
            timeline = run_memory_baseline_timeline("no_persistent_id", stream)
            self.assertEqual({}, timeline["frames"][0]["objects"])
            first_id = next(iter(timeline["frames"][1]["objects"]))
            second_id = next(iter(timeline["frames"][2]["objects"]))
            self.assertNotEqual(first_id, second_id)
            proposed_id = next(iter(proposed["frames"][1]["objects"]))
            self.assertEqual(
                proposed_id,
                next(iter(proposed["frames"][2]["objects"])),
            )
            for frame_index in (0, 1, 2):
                self.assertEqual(
                    list(proposed["frames"][frame_index]["objects"].values()),
                    list(timeline["frames"][frame_index]["objects"].values()),
                )
            self.assertEqual(
                {
                    "reference_method": "pbd_ag",
                    "disabled_component": "persistent_identity_continuity",
                },
                timeline["ablation"],
            )
            self.assertFalse(
                timeline["probabilistic_memory"][
                    "persistent_identity_continuity"
                ]
            )
            graph, manifest = run_memory_baseline(
                "no_persistent_id", stream
            )
            self.assertIn("table_1_frame_60", graph["nodes"])
            self.assertEqual(
                "persistent_identity_continuity",
                manifest["ablation"]["disabled_component"],
            )

    def test_pbd_ag_preserves_unambiguous_identity_across_large_motion(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            stream = Path(temporary) / "observations.jsonl"
            batches = [
                {"frame": 0, "observations": [observation("notebook", 0.0, "first")]},
                {"frame": 1, "observations": [observation("notebook", 0.01, "confirm")]},
                {"frame": 10, "observations": [observation("notebook", 0.8, "moved")]},
            ]
            stream.write_text("\n".join(json.dumps(item) for item in batches) + "\n")
            timeline = run_memory_baseline_timeline(
                "pbd_ag", stream, association_distance_m=0.35
            )
            self.assertEqual({}, timeline["frames"][0]["objects"])
            first_id = next(iter(timeline["frames"][1]["objects"]))
            second_id = next(iter(timeline["frames"][2]["objects"]))
            self.assertEqual(first_id, second_id)
            self.assertAlmostEqual(
                0.8, timeline["frames"][2]["objects"][second_id]["center"][0]
            )

    def test_pbd_ag_calibration_and_persistence_are_separable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            stream = Path(temporary) / "observations.jsonl"
            weak = observation("cup", 0.0, "weak_cup")
            weak["confidence"] = 0.05
            batches = [
                {"frame": 0, "observations": [weak]},
                {"frame": 10, "observations": []},
            ]
            stream.write_text("\n".join(json.dumps(item) for item in batches) + "\n")
            calibrated = run_memory_baseline_timeline("pbd_ag", stream)
            uncalibrated = run_memory_baseline_timeline("no_calibration", stream)
            self.assertEqual({}, calibrated["frames"][0]["objects"])
            self.assertEqual(1, len(uncalibrated["frames"][0]["objects"]))
            self.assertEqual(1, len(uncalibrated["frames"][1]["objects"]))

    def test_pbd_ag_uses_appearance_for_long_range_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            stream = Path(temporary) / "observations.jsonl"
            first = observation("bottle", 0.0, "first")
            first["visual_embedding"] = [1.0, 0.0]
            false_local = observation("bottle", 0.1, "false_local")
            false_local["confidence"] = 0.4
            false_local["visual_embedding"] = [0.0, 1.0]
            moved = observation("bottle", 1.0, "moved")
            moved["confidence"] = 0.5
            moved["visual_embedding"] = [0.9, 0.1]
            batches = [
                {"frame": 0, "observations": [first]},
                {"frame": 1, "observations": [first]},
                {"frame": 10, "observations": [false_local]},
                {"frame": 20, "observations": [moved]},
            ]
            stream.write_text("\n".join(json.dumps(item) for item in batches) + "\n")
            timeline = run_memory_baseline_timeline(
                "pbd_ag", stream, association_distance_m=0.35
            )
            self.assertEqual({}, timeline["frames"][0]["objects"])
            first_id = next(iter(timeline["frames"][1]["objects"]))
            self.assertEqual(1, len(timeline["frames"][2]["objects"]))
            self.assertEqual(first_id, next(iter(timeline["frames"][3]["objects"])))
            self.assertAlmostEqual(
                1.0, timeline["frames"][3]["objects"][first_id]["center"][0]
            )

    def test_pbd_ag_requires_confirmation_for_weak_track_birth(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            stream = Path(temporary) / "observations.jsonl"
            first = observation("pen", 0.0, "first")
            first["confidence"] = 0.5
            first["visual_embedding"] = [1.0, 0.0]
            second = observation("pen", 0.02, "second")
            second["confidence"] = 0.5
            second["visual_embedding"] = [0.99, 0.01]
            third = observation("pen", 0.03, "third")
            third["confidence"] = 0.5
            third["visual_embedding"] = [0.98, 0.02]
            batches = [
                {"frame": 0, "observations": [first]},
                {"frame": 10, "observations": [second]},
                {"frame": 20, "observations": [third]},
            ]
            stream.write_text("\n".join(json.dumps(item) for item in batches) + "\n")
            timeline = run_memory_baseline_timeline("pbd_ag", stream)
            self.assertEqual({}, timeline["frames"][0]["objects"])
            self.assertEqual({}, timeline["frames"][1]["objects"])
            self.assertEqual(1, len(timeline["frames"][2]["objects"]))

    def test_rgbd_visibility_gates_negative_observation_updates(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            clear_depth = np.full((20, 20), 1500, dtype=np.uint16)
            occluded_depth = np.full((20, 20), 500, dtype=np.uint16)
            cv2.imwrite(str(root / "clear.png"), clear_depth)
            cv2.imwrite(str(root / "occluded.png"), occluded_depth)
            visibility = {
                "image_size_wh": [20, 20],
                "intrinsics": [[10.0, 0.0, 10.0], [0.0, 10.0, 10.0], [0.0, 0.0, 1.0]],
                "world_from_camera": np.eye(4).tolist(),
                "depth_scale": 0.001,
                "min_depth_m": 0.05,
                "max_depth_m": 3.0,
                "occlusion_tolerance_m": 0.1,
            }

            def final_objects(depth_path: Path) -> dict[str, object]:
                stream = root / f"{depth_path.stem}.jsonl"
                first = observation("cup", 0.0, "cup_a")
                first["center"] = [0.0, 0.0, 1.0]
                first["bbox_min"] = [-0.1, -0.1, 0.9]
                first["bbox_max"] = [0.1, 0.1, 1.1]
                batches = [
                    {"frame": 0, "observations": [first]},
                    {
                        "frame": 1,
                        "observations": [],
                        "visibility": {**visibility, "depth_path": str(depth_path)},
                    },
                ]
                stream.write_text("\n".join(json.dumps(item) for item in batches) + "\n")
                return run_memory_baseline_timeline("dynamem", stream)["frames"][-1]["objects"]

            self.assertEqual({}, final_objects(root / "clear.png"))
            self.assertEqual(1, len(final_objects(root / "occluded.png")))

    def test_no_visibility_gate_isolated_ablation_counts_occlusion_as_miss(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            occluded_depth = np.full((20, 20), 500, dtype=np.uint16)
            depth_path = root / "occluded.png"
            cv2.imwrite(str(depth_path), occluded_depth)
            visibility = {
                "image_size_wh": [20, 20],
                "intrinsics": [[10.0, 0.0, 10.0], [0.0, 10.0, 10.0], [0.0, 0.0, 1.0]],
                "world_from_camera": np.eye(4).tolist(),
                "depth_path": str(depth_path),
                "depth_scale": 0.001,
                "min_depth_m": 0.05,
                "max_depth_m": 3.0,
                "occlusion_tolerance_m": 0.1,
            }
            first = observation("cup", 0.0, "cup_a")
            first["center"] = [0.0, 0.0, 1.0]
            first["bbox_min"] = [-0.1, -0.1, 0.9]
            first["bbox_max"] = [0.1, 0.1, 1.1]
            stream = root / "observations.jsonl"
            batches = [
                {"frame": 0, "observations": [first]},
                {"frame": 1, "observations": [first]},
                {"frame": 2, "observations": [], "visibility": visibility},
                {"frame": 3, "observations": [], "visibility": visibility},
                {"frame": 4, "observations": [], "visibility": visibility},
                {"frame": 5, "observations": [], "visibility": visibility},
                {"frame": 6, "observations": [], "visibility": visibility},
            ]
            stream.write_text("\n".join(json.dumps(item) for item in batches) + "\n")

            proposed = run_memory_baseline_timeline("pbd_ag", stream)
            ablation = run_memory_baseline_timeline("no_visibility_gate", stream)

            self.assertEqual(1, len(proposed["frames"][-1]["objects"]))
            self.assertEqual({}, ablation["frames"][-1]["objects"])
            self.assertIn(
                "remove",
                {item["event"] for item in ablation["typed_events"]},
            )
            self.assertEqual(
                "dream.scene_graph.online_memory",
                proposed["probabilistic_memory"]["backend"],
            )
            self.assertEqual(
                ["confirmed", "stale", "persistent"],
                proposed["probabilistic_memory"]["output_memory_states"],
            )
            confirmed = next(iter(proposed["frames"][1]["objects"].values()))
            self.assertIn("existence_probability", confirmed)
            self.assertIn("class_probabilities", confirmed)
            self.assertIn("parent_probabilities", confirmed)
            self.assertEqual("no_visibility_gate", ablation["method"])
            self.assertEqual("native_ablation", ablation["fidelity"])
            self.assertEqual(
                {
                    "reference_method": "pbd_ag",
                    "disabled_component": "visibility_gated_negative_evidence",
                },
                ablation["ablation"],
            )

    def test_active_policies_use_shared_candidates(self) -> None:
        candidates = [
            FrontierCandidate(1.0, 0.0, geometry_score=0.2, language_score=0.9, information_gain=0.1),
            FrontierCandidate(3.0, 0.0, geometry_score=0.8, language_score=0.1, information_gain=0.9),
        ]
        self.assertEqual(1.0, rank_frontiers(candidates, robot_xy=(0, 0), policy="nearest")[0]["candidate"]["x"])
        self.assertEqual(3.0, rank_frontiers(candidates, robot_xy=(0, 0), policy="frontier")[0]["candidate"]["x"])
        self.assertEqual(1.0, rank_frontiers(candidates, robot_xy=(0, 0), policy="vlfm")[0]["candidate"]["x"])
        self.assertEqual(3.0, rank_frontiers(candidates, robot_xy=(0, 0), policy="pbd_ag")[0]["candidate"]["x"])
        first = rank_frontiers(candidates, robot_xy=(0, 0), policy="random", seed=7)
        second = rank_frontiers(candidates, robot_xy=(0, 0), policy="random", seed=7)
        self.assertEqual(first, second)

    def test_evaluator_reports_count_mae_without_leaking_gt(self) -> None:
        gt = {
            "nodes": {
                "floor_0": {"class_name": "floor"},
                "table_gt": {"class_name": "table", "center": [0, 0, 0.5], "parent_id": "floor_0", "parent_relation": "on"},
            }
        }
        prediction = {
            "nodes": {
                "floor_0": {"class_name": "floor"},
                "table_1": {"class_name": "table", "center": [0.1, 0, 0.5], "parent_id": "floor_0", "parent_relation": "on"},
            }
        }
        metrics = evaluate_prediction(prediction, gt, classes=["table"])
        self.assertEqual(1.0, metrics["node_detection"]["f1"])
        self.assertEqual(0.0, metrics["count_mae"])
        self.assertFalse(metrics["evaluation_scope"]["ground_truth_used_by_algorithm"])

    def test_evaluator_applies_frozen_class_aliases_to_both_graphs(self) -> None:
        ground_truth = {
            "nodes": {
                "shelf_gt": {"class_name": "shelf", "center": [1.0, 2.0, 0.5]},
            }
        }
        prediction = {
            "nodes": {
                "bookcase_1": {"class_name": "bookcase", "center": [1.1, 2.0, 0.5]},
            }
        }
        metrics = evaluate_prediction(
            prediction,
            ground_truth,
            classes=["shelf"],
            class_aliases={"bookcase": "shelf"},
        )
        self.assertEqual(1.0, metrics["node_detection"]["f1"])
        self.assertEqual({"bookcase": "shelf"}, metrics["evaluation_scope"]["class_aliases"])

    def test_protocol_exports_conceptgraphs_pose_and_hides_gt(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            episode = Path(temporary) / "episode"
            capture = episode / "01_capture"
            for directory in ("rgb", "depth", "intrinsics", "camera_pose"):
                (capture / directory).mkdir(parents=True, exist_ok=True)
            (capture / "rgb" / "000000.png").write_bytes(b"png")
            (capture / "depth" / "000000.png").write_bytes(b"depth")
            intrinsics = np.asarray([[100, 0, 50], [0, 100, 40], [0, 0, 1]], dtype=np.float32)
            pose = np.eye(4, dtype=np.float32)
            pose[:3, 3] = [1, 2, 3]
            np.save(capture / "intrinsics" / "000000.npy", intrinsics)
            np.save(capture / "camera_pose" / "000000.npy", pose)
            write_json(
                capture / "frames.json",
                {
                    "frames": [
                        {
                            "image_id": 0,
                            "width": 100,
                            "height": 80,
                            "camera_params": [100, 100, 50, 40],
                            "rgb_path": str(capture / "rgb" / "000000.png"),
                            "depth_path": str(capture / "depth" / "000000.png"),
                            "intrinsics_path": str(capture / "intrinsics" / "000000.npy"),
                            "camera_pose_path": str(capture / "camera_pose" / "000000.npy"),
                            "ground_truth": {"forbidden": True},
                        }
                    ]
                },
            )
            write_json(
                episode / "02_mapping" / "fixture_scene_graph_frame_000020.json",
                {
                    "frame": 20,
                    "nodes": {
                        "floor_0": {"class_name": "floor"},
                        "table_a": {**observation("table", 0.0, "table_a"), "last_seen_frame": 20},
                    },
                },
            )
            protocol = prepare_episode_protocol(episode, max_frames=1)
            manifest = json.loads(protocol.frame_manifest.read_text())
            self.assertNotIn("ground_truth", manifest["frames"][0])
            protocol_manifest = json.loads(protocol.protocol_manifest.read_text())
            self.assertEqual(1, protocol_manifest["frame_count"])
            self.assertEqual(1, protocol_manifest["max_frames_requested"])
            self.assertEqual(
                "confirmed_track_deltas_legacy_fallback",
                protocol_manifest["observation_stream"]["source"],
            )
            conversion = np.diag([1, -1, -1, 1]).astype(np.float32)
            stored = np.load(protocol.conceptgraphs_root / "scene" / "poses" / "000000.npy")
            np.testing.assert_allclose(conversion @ stored @ conversion.T, pose)
            self.assertTrue(protocol.conceptgraphs_config.is_file())

            with self.assertRaisesRegex(ValueError, "max_frames must be positive"):
                prepare_episode_protocol(episode, output_dir=episode / "invalid", max_frames=0)


if __name__ == "__main__":
    unittest.main()
