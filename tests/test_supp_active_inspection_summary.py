from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from prepare_supp_active_inspection_matrix import (  # noqa: E402
    normalized_fairness_view,
)
from summarize_supp_active_inspection import (  # noqa: E402
    run_summary,
)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_yaml(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def pose(x: float = 0.0, y: float = 0.0) -> list[list[float]]:
    return [
        [1.0, 0.0, 0.0, x],
        [0.0, 1.0, 0.0, y],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def coarse_graph(
    *,
    graph_id: str,
    include_bed: bool = True,
    ground_truth_used: bool | None = None,
) -> dict[str, Any]:
    nodes: dict[str, Any] = {
        "floor_0": {
            "node_id": "floor_0",
            "class_name": "floor",
            "parent_id": None,
        }
    }
    if include_bed:
        nodes["bed_1"] = {
            "node_id": "bed_1",
            "class_name": "bed",
            "center": [1.0, 0.0, 0.5],
            "parent_id": "floor_0",
            "parent_relation": "on",
        }
    result: dict[str, Any] = {
        "graph_id": graph_id,
        "nodes": nodes,
        "edges": [],
    }
    if ground_truth_used is not None:
        result["ground_truth_used"] = ground_truth_used
    return result


def fine_gt(*, graph_id: str) -> dict[str, Any]:
    return {
        "graph_id": graph_id,
        "nodes": {
            "floor_0": {
                "node_id": "floor_0",
                "class_name": "floor",
                "parent_id": None,
            },
            "bed_1": {
                "node_id": "bed_1",
                "class_name": "bed",
                "center": [1.0, 0.0, 0.5],
                "parent_id": "floor_0",
            },
            "cup_1": {
                "node_id": "cup_1",
                "class_name": "coffee cup",
                "center": [1.0, 0.0, 0.8],
                "parent_id": "bed_1",
                "parent_relation": "on",
            },
        },
        "edges": [],
        "metadata": {"fine_grained_node_ids": ["cup_1"]},
    }


class MatrixFixture:
    policies = {
        "combined": {
            "fixture_target_policy": "dream",
            "fixture_priority_enabled": True,
            "definition": "0.8 graph-state uncertainty + 0.2 proximity",
        },
        "frontier_only": {
            "fixture_target_policy": "geometry_only",
            "fixture_priority_enabled": False,
            "definition": "frontier exploration only",
        },
    }

    def __init__(self, root: Path) -> None:
        self.root = root
        self.config_root = root / "configs"
        self.episodes_root = root / "episodes"
        self.output = root / "summary"
        self.records: list[dict[str, Any]] = [
            {
                "phase": "smoke",
                "scene": "tiny",
                "policy": "combined",
                "seed": 31,
                "episode_id": "aaai27_supp_active_v1_smoke_tiny_combined_seed031",
                "config": str(root / "unused_smoke.yaml"),
                "config_sha256": "not-read",
                "normalized_fairness_sha256": "not-read",
            }
        ]
        for policy in self.policies:
            self._add_formal_episode(policy)
        self.matrix_path = root / "matrix_manifest.json"
        self.write_matrix()

    def config(self, policy: str) -> dict[str, Any]:
        spec = self.policies[policy]
        return {
            "experiment": {"name": f"formal_{policy}_seed037"},
            "simulation": {
                "seed": 37,
                "num_frames": 4,
            },
            "exploration": {
                "navigation_step_m": 0.3,
                "fixture_priority_enabled": spec[
                    "fixture_priority_enabled"
                ],
                "baseline_policy": "frontier",
                "fixture_target_policy": spec["fixture_target_policy"],
                "baseline_random_seed": 37,
                "max_path_length_m": 10.0,
                "max_vlfm_calls": 0,
                "online_fixture_vlm_verify": False,
            },
            "inspection": {"max_targets": 2},
            "benchmark": {
                "method": policy,
                "seed": 37,
                "policy_definition": spec["definition"],
                "budgets": {
                    "frames": 4,
                    "path_length_m": 10.0,
                    "coarse_vlm_calls": 0,
                    "fine_inspection_transactions": 2,
                },
            },
        }

    def _add_formal_episode(self, policy: str) -> None:
        episode_id = (
            f"aaai27_supp_active_v1_formal_tiny_{policy}_seed037"
        )
        episode = self.episodes_root / "tiny" / episode_id
        config = self.config(policy)
        config_path = self.config_root / f"{policy}.yaml"
        snapshot_path = episode / "config_snapshot.yaml"
        write_yaml(config_path, config)
        write_yaml(snapshot_path, config)
        normalized_hash = canonical_hash(
            normalized_fairness_view(config)
        )
        record = {
            "phase": "formal",
            "scene": "tiny",
            "policy": policy,
            "seed": 37,
            "episode_id": episode_id,
            "config": str(config_path),
            "config_sha256": sha256(config_path),
            "normalized_fairness_sha256": normalized_hash,
        }
        self.records.append(record)

        gt_path = episode / "04_ground_truth/scene_graph_gt.json"
        fine_gt_path = episode / "04_ground_truth/fine_scene_graph_gt.json"
        write_json(gt_path, coarse_graph(graph_id=f"{policy}::coarse_gt"))
        write_json(fine_gt_path, fine_gt(graph_id=f"{policy}::fine_gt"))
        checkpoint = coarse_graph(
            graph_id=f"{policy}::checkpoint",
            ground_truth_used=False,
        )
        checkpoint["frame"] = 4
        write_json(
            episode
            / "02_mapping/fixture_scene_graph_frame_000004.json",
            checkpoint,
        )
        write_json(
            episode / "02_mapping/fixture_scene_graph_latest.json",
            checkpoint,
        )

        if policy == "combined":
            frame_logs = [
                {
                    "processed_frames": 1,
                    "base_pose": pose(),
                    "navigation_command": {
                        "ok": True,
                        "goal_id": "frontier-a",
                        "goal_xyt": [1.0, 0.0, 0.0],
                        "priority": 10,
                        "mode": "frontier_exploration",
                    },
                },
                {
                    "processed_frames": 2,
                    "base_pose": pose(),
                    "navigation_command": {
                        "ok": True,
                        "goal_id": "frontier-a",
                        "goal_xyt": [1.0, 0.0, 0.0],
                        "priority": 10,
                        "mode": "frontier_exploration",
                    },
                },
                {
                    "processed_frames": 3,
                    "base_pose": pose(),
                    "navigation_command": {
                        "ok": True,
                        "goal_id": "bed_1:viewpoint:1",
                        "goal_xyt": [2.0, 0.0, 0.0],
                        "target_object_id": "bed_1",
                        "priority": 100,
                        "mode": "inspect_support_object",
                    },
                },
                {
                    "processed_frames": 4,
                    "base_pose": pose(),
                    "navigation_command": {
                        "ok": True,
                        "goal_id": "bed_1:viewpoint:1",
                        "goal_xyt": [2.0, 0.0, 0.0],
                        "target_object_id": "bed_1",
                        "priority": 100,
                        "mode": "inspect_support_object",
                    },
                },
            ]
            navigation_failures = [
                {
                    "frame": 4,
                    "target_object_id": "bed_1",
                    "reason": "online_fine_inspection_failed",
                }
            ]
            planning_attempts = [
                {
                    "frame": 2,
                    "object_id": "bed_2",
                    "recommendation": {
                        "ok": False,
                        "reason": "no_reachable_free_cells",
                    },
                }
            ]
        else:
            frame_logs = [
                {
                    "processed_frames": index,
                    "base_pose": pose(),
                    "navigation_command": {
                        "ok": True,
                        "goal_id": "frontier-a",
                        "goal_xyt": [1.0, 0.0, 0.0],
                        "priority": 10,
                        "mode": "frontier_exploration",
                    },
                }
                for index in range(1, 5)
            ]
            navigation_failures = []
            planning_attempts = []
        write_json(
            episode / "02_mapping/run_summary.json",
            {
                "processed_frames": 4,
                "path_length_m": 4.0,
                "path_budget_m": 10.0,
                "vlfm_call_count": 0,
                "vlfm_call_budget": 0,
                "metric_history": [{"frame": 4, "path_length_m": 4.0}],
                "frame_logs": frame_logs,
                "online_fixture_vlm_verification": {"reports": []},
                "fixture_navigation_failures": navigation_failures,
                "fixture_planning_attempts": planning_attempts,
            },
        )

        artifacts: dict[str, Any] = {
            "ground_truth_scene_graph": str(gt_path),
            "ground_truth_fine_scene_graph": str(fine_gt_path),
            "fine_inspection_summary": None,
            "fine_grained_metrics": None,
        }
        if policy == "combined":
            fine_root = episode / "07_incremental_runs/fine_inspection"
            fine_summary_path = (
                fine_root / "simulated_fine_inspection_summary.json"
            )
            fine_metrics_path = (
                episode / "06_evaluation/fine_grained_metrics.json"
            )
            write_json(
                fine_root
                / "online_runtime/local_captures/attempt_001/"
                "local_relation_mllm/mllm_api_usage_summary.json",
                {"calls_with_usage": 3},
            )
            write_json(
                fine_summary_path,
                {
                    "schema_version": "dream/simulated_fine_inspection/v1",
                    "mode": "online_execute_reconciled",
                    "ground_truth_used": False,
                    "targets_requested": 1,
                    "targets_completed": 1,
                    "targets_failed": 0,
                    "capture_attempt_count": 2,
                    "capture_attempts_completed": 1,
                    "capture_attempts_failed": 1,
                    "capture_attempts_interrupted": 0,
                    "online_targets_pending": 0,
                    "online_parent_targets_attempted": 1,
                    "online_parent_targets_completed": 1,
                    "records": [
                        {
                            "target_id": "bed_1",
                            "status": "completed",
                            "active_capture_match": {
                                "capture_id": "capture_001"
                            },
                            "selected_observation": {
                                "selection_source": (
                                    "active_arrival_highres_capture"
                                ),
                                "support_view_contract": {"passed": True},
                            },
                            "result": {
                                "state": "inspection_completed",
                                "target_object_id": "bed_1",
                            },
                            "vlm_execution_evidence": {"passed": True},
                        }
                    ],
                },
            )
            write_json(
                fine_metrics_path,
                {
                    "node_detection": {
                        "true_positive": 1,
                        "predicted": 1,
                        "expected": 1,
                        "precision": 1.0,
                        "recall": 1.0,
                        "f1": 1.0,
                    },
                    "settings": {
                        "evaluation_scope": "full_frozen_fine_gt",
                        "ground_truth_used_by_algorithm": False,
                    },
                },
            )
            artifacts["fine_inspection_summary"] = str(fine_summary_path)
            artifacts["fine_grained_metrics"] = str(fine_metrics_path)

        write_json(
            episode / "episode_manifest.json",
            {
                "status": "finalized",
                "episode_id": episode_id,
                "scene": "tiny",
                "seed": 37,
                "config_snapshot_path": str(snapshot_path),
                "config_snapshot_sha256": sha256(snapshot_path),
                "evaluated_classes": ["bed"],
                "fixture_classes": ["bed"],
                "artifacts": artifacts,
            },
        )

    def write_matrix(self) -> None:
        write_json(
            self.matrix_path,
            {
                "schema_version": (
                    "dream/supp-active-inspection-matrix/v1"
                ),
                "scene": "tiny",
                "development_smoke_seed": 31,
                "formal_held_out_seeds": [37],
                "policies": self.policies,
                "formal_budgets": {
                    "semantic_keyframes": 4,
                    "path_length_m": 10.0,
                    "coarse_vlm_calls": 0,
                    "fine_inspection_transactions": 2,
                },
                "records": self.records,
            },
        )

    def episode(self, policy: str) -> Path:
        record = next(
            item
            for item in self.records
            if item.get("phase") == "formal"
            and item.get("policy") == policy
        )
        return self.episodes_root / "tiny" / record["episode_id"]

    def record(self, policy: str) -> dict[str, Any]:
        return next(
            item
            for item in self.records
            if item.get("phase") == "formal"
            and item.get("policy") == policy
        )


class SupplementaryActiveInspectionSummaryTest(unittest.TestCase):
    def test_formal_summary_excludes_smoke_and_reports_paired_metrics(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = MatrixFixture(Path(temporary))
            payload = run_summary(
                fixture.matrix_path,
                episodes_root=fixture.episodes_root,
                output_dir=fixture.output,
            )
            self.assertTrue(payload["fairness_audit"]["passed"])
            self.assertTrue(payload["fairness_audit"]["smoke_excluded"])
            self.assertEqual(2, len(payload["formal_runs"]))
            self.assertEqual(
                {37},
                {row["seed"] for row in payload["formal_runs"]},
            )
            combined = next(
                row
                for row in payload["formal_runs"]
                if row["policy"] == "combined"
            )
            self.assertEqual(1, combined["unique_completed_fixtures"])
            self.assertEqual(2, combined["attempted_inspections"])
            self.assertEqual(1, combined["completed_inspections"])
            self.assertEqual(1, combined["failed_inspections"])
            self.assertEqual(1, combined["redundant_revisits"])
            self.assertEqual(1, combined["failed_inspection_goals"])
            self.assertEqual(0, combined["infeasible_inspections"])
            self.assertEqual(
                1,
                combined["transient_planning_infeasible_events"],
            )
            self.assertEqual(
                3,
                combined["fine_inventory_verification_vlm_calls"],
            )
            self.assertEqual(1, combined["inspection_transitions"])
            self.assertEqual(1, combined["frontier_transitions"])
            difference = payload["paired_differences"][0]
            self.assertEqual("frontier_only", difference["comparator_policy"])
            self.assertEqual(1.0, difference["fine_f1_difference"])
            for filename in (
                "active_inspection_summary.json",
                "formal_per_run.csv",
                "formal_by_policy.csv",
                "paired_differences.csv",
                "paired_difference_aggregate.csv",
                "fairness_audit.json",
                "FORMAL_SUMMARY.md",
            ):
                self.assertTrue((fixture.output / filename).is_file())

    def test_accepts_dual_cap_terminal_graph_and_one_step_overshoot(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = MatrixFixture(Path(temporary))
            for policy in fixture.policies:
                episode = fixture.episode(policy)
                summary_path = episode / "02_mapping/run_summary.json"
                summary = json.loads(
                    summary_path.read_text(encoding="utf-8")
                )
                summary["processed_frames"] = 3
                summary["path_length_m"] = 10.2
                summary["stop_reason"] = "path_budget_exhausted"
                write_json(summary_path, summary)
                terminal = coarse_graph(
                    graph_id=f"{policy}::terminal",
                    ground_truth_used=False,
                )
                terminal["frame"] = 3
                write_json(
                    episode
                    / "02_mapping/fixture_scene_graph_latest.json",
                    terminal,
                )
            payload = run_summary(
                fixture.matrix_path,
                episodes_root=fixture.episodes_root,
                output_dir=fixture.output,
            )
            self.assertTrue(payload["fairness_audit"]["passed"])
            for row in payload["formal_runs"]:
                self.assertEqual("path_cap", row["terminal_reason"])
                self.assertAlmostEqual(0.2, row["path_cap_overshoot_m"])

    def test_completed_transactions_may_reconcile_to_one_fixture(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = MatrixFixture(Path(temporary))
            episode = fixture.episode("combined")
            path = (
                episode
                / "07_incremental_runs/fine_inspection/"
                "simulated_fine_inspection_summary.json"
            )
            summary = json.loads(path.read_text(encoding="utf-8"))
            duplicate = json.loads(json.dumps(summary["records"][0]))
            duplicate["active_capture_match"]["capture_id"] = "capture_002"
            summary["records"].append(duplicate)
            summary["targets_requested"] = 2
            summary["targets_completed"] = 2
            summary["capture_attempt_count"] = 2
            summary["capture_attempts_completed"] = 2
            summary["capture_attempts_failed"] = 0
            summary["online_parent_targets_attempted"] = 2
            summary["online_parent_targets_completed"] = 2
            write_json(path, summary)

            payload = run_summary(
                fixture.matrix_path,
                episodes_root=fixture.episodes_root,
                output_dir=fixture.output,
            )
            combined = next(
                row
                for row in payload["formal_runs"]
                if row["policy"] == "combined"
            )
            self.assertEqual(2, combined["completed_inspections"])
            self.assertEqual(1, combined["unique_completed_fixtures"])

    def test_rejects_path_overshoot_beyond_one_navigation_step(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = MatrixFixture(Path(temporary))
            episode = fixture.episode("combined")
            summary_path = episode / "02_mapping/run_summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["processed_frames"] = 3
            summary["path_length_m"] = 10.31
            summary["stop_reason"] = "path_budget_exhausted"
            write_json(summary_path, summary)
            terminal = coarse_graph(
                graph_id="combined::terminal",
                ground_truth_used=False,
            )
            terminal["frame"] = 3
            write_json(
                episode / "02_mapping/fixture_scene_graph_latest.json",
                terminal,
            )
            with self.assertRaisesRegex(
                ValueError,
                "more than one navigation step",
            ):
                run_summary(
                    fixture.matrix_path,
                    episodes_root=fixture.episodes_root,
                    output_dir=fixture.output,
                )

    def test_rejects_non_finalized_episode(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = MatrixFixture(Path(temporary))
            manifest_path = (
                fixture.episode("frontier_only")
                / "episode_manifest.json"
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["status"] = "prepared"
            write_json(manifest_path, manifest)
            with self.assertRaisesRegex(ValueError, "not finalized"):
                run_summary(
                    fixture.matrix_path,
                    episodes_root=fixture.episodes_root,
                    output_dir=fixture.output,
                )

    def test_rejects_paired_gt_or_initial_pose_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = MatrixFixture(Path(temporary))
            gt_path = (
                fixture.episode("frontier_only")
                / "04_ground_truth/scene_graph_gt.json"
            )
            changed = json.loads(gt_path.read_text(encoding="utf-8"))
            changed["nodes"]["bed_1"]["center"] = [4.0, 0.0, 0.5]
            write_json(gt_path, changed)
            with self.assertRaisesRegex(
                ValueError,
                "coarse_gt_hash_matches",
            ):
                run_summary(
                    fixture.matrix_path,
                    episodes_root=fixture.episodes_root,
                    output_dir=fixture.output,
                )

        with tempfile.TemporaryDirectory() as temporary:
            fixture = MatrixFixture(Path(temporary))
            summary_path = (
                fixture.episode("frontier_only")
                / "02_mapping/run_summary.json"
            )
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary["frame_logs"][0]["base_pose"] = pose(x=2.0)
            write_json(summary_path, summary)
            with self.assertRaisesRegex(
                ValueError,
                "initial_pose_matches",
            ):
                run_summary(
                    fixture.matrix_path,
                    episodes_root=fixture.episodes_root,
                    output_dir=fixture.output,
                )

    def test_rejects_normalized_config_hash_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = MatrixFixture(Path(temporary))
            fixture.record("frontier_only")[
                "normalized_fairness_sha256"
            ] = "0" * 64
            fixture.write_matrix()
            with self.assertRaisesRegex(
                ValueError,
                "normalized config hash mismatch",
            ):
                run_summary(
                    fixture.matrix_path,
                    episodes_root=fixture.episodes_root,
                    output_dir=fixture.output,
                )

    def test_rejects_resolved_budget_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = MatrixFixture(Path(temporary))
            policy = "frontier_only"
            record = fixture.record(policy)
            config_path = Path(record["config"])
            config = copy.deepcopy(
                yaml.safe_load(config_path.read_text(encoding="utf-8"))
            )
            config["exploration"]["max_path_length_m"] = 11.0
            config["benchmark"]["budgets"]["path_length_m"] = 11.0
            write_yaml(config_path, config)
            record["config_sha256"] = sha256(config_path)
            record["normalized_fairness_sha256"] = canonical_hash(
                normalized_fairness_view(config)
            )
            snapshot_path = (
                fixture.episode(policy) / "config_snapshot.yaml"
            )
            write_yaml(snapshot_path, config)
            manifest_path = (
                fixture.episode(policy) / "episode_manifest.json"
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["config_snapshot_sha256"] = sha256(snapshot_path)
            write_json(manifest_path, manifest)
            fixture.write_matrix()
            with self.assertRaisesRegex(ValueError, "budget mismatch"):
                run_summary(
                    fixture.matrix_path,
                    episodes_root=fixture.episodes_root,
                    output_dir=fixture.output,
                )

    def test_rejects_policy_label_and_target_ranker_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            fixture = MatrixFixture(Path(temporary))
            policy = "combined"
            record = fixture.record(policy)
            config_path = Path(record["config"])
            config = copy.deepcopy(
                yaml.safe_load(config_path.read_text(encoding="utf-8"))
            )
            config["exploration"][
                "fixture_target_policy"
            ] = "geometry_only"
            write_yaml(config_path, config)
            record["config_sha256"] = sha256(config_path)
            # The fairness view deliberately masks this policy field, so the
            # explicit policy/config check must catch the incorrect label.
            record["normalized_fairness_sha256"] = canonical_hash(
                normalized_fairness_view(config)
            )
            snapshot_path = (
                fixture.episode(policy) / "config_snapshot.yaml"
            )
            write_yaml(snapshot_path, config)
            manifest_path = (
                fixture.episode(policy) / "episode_manifest.json"
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["config_snapshot_sha256"] = sha256(snapshot_path)
            write_json(manifest_path, manifest)
            fixture.write_matrix()
            with self.assertRaisesRegex(
                ValueError,
                "policy/config mismatch",
            ):
                run_summary(
                    fixture.matrix_path,
                    episodes_root=fixture.episodes_root,
                    output_dir=fixture.output,
                )


if __name__ == "__main__":
    unittest.main()
