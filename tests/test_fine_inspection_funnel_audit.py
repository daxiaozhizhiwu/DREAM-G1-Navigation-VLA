from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "audit_fine_inspection_funnel",
    ROOT / "tools" / "audit_fine_inspection_funnel.py",
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


class FineInspectionFunnelAuditTest(unittest.TestCase):
    def test_builds_evidence_backed_funnel_without_claiming_static_visibility(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            episode = root / "episode"
            schedule = root / "fine_objects.json"
            _write_json(
                schedule,
                {
                    "objects": {
                        "a": {
                            "name": "fine_a",
                            "initial": {"present": True, "parent_id": "parent_a"},
                        },
                        "b": {
                            "name": "fine_b",
                            "initial": {"present": True, "parent_id": "parent_b"},
                        },
                        "c": {
                            "name": "fine_c",
                            "initial": {"present": True, "parent_id": "parent_b"},
                        },
                    }
                },
            )
            _write_json(
                episode / "episode_manifest.json",
                {"episode_id": "synthetic", "scene": "test", "seed": 7},
            )
            _write_json(
                episode / "01_capture/surface_placement_manifest.json",
                {
                    "all_placements_valid": False,
                    "placements": [
                        {
                            "object_id": "a",
                            "simulator_name": "fine_a",
                            "parent_id": "parent_a",
                            "placement_valid": True,
                        },
                        {
                            "object_id": "b",
                            "simulator_name": "fine_b",
                            "parent_id": "parent_b",
                            "placement_valid": True,
                        },
                        {
                            "object_id": "c",
                            "simulator_name": "fine_c",
                            "parent_id": "parent_b",
                            "placement_valid": False,
                            "overlap_with": ["b"],
                        },
                    ],
                },
            )
            coarse_nodes = {
                "floor_0": {"class_name": "floor"},
                "parent_a": {"class_name": "table"},
                "parent_b": {"class_name": "desk"},
            }
            _write_json(
                episode / "04_ground_truth/scene_graph_gt.json",
                {"nodes": coarse_nodes},
            )
            _write_json(
                episode / "04_ground_truth/fine_scene_graph_gt.json",
                {
                    "nodes": {
                        **coarse_nodes,
                        "fine_a": {
                            "class_name": "cup",
                            "parent_id": "parent_a",
                        },
                        "fine_b": {
                            "class_name": "book",
                            "parent_id": "parent_b",
                        },
                        "native_lamp": {
                            "class_name": "lamp",
                            "parent_id": "parent_b",
                        },
                    },
                    "metadata": {
                        "fine_grained_node_ids": [
                            "fine_a",
                            "fine_b",
                            "native_lamp",
                        ]
                    },
                },
            )
            _write_json(
                episode
                / "07_incremental_runs/fine_inspection"
                / "online_fine_inspection_state.json",
                {
                    "records": {
                        "capture_a": {
                            "target_id": "predicted_parent_a",
                            "status": "completed",
                            "active_capture_match": {"association": "goal_bound"},
                            "selected_observation": {
                                "support_view_contract": {"passed": True}
                            },
                            "result": {
                                "state": "inspection_completed",
                                "parent_fixture_verification": {"passed": True},
                            },
                            "vlm_execution_evidence": {"passed": True},
                        },
                        "capture_b": {
                            "target_id": "predicted_parent_b",
                            "status": "failed",
                        },
                    }
                },
            )
            _write_json(
                episode / "06_evaluation/fine_grained_metrics.json",
                {
                    "node_detection": {
                        "true_positive": 1,
                        "predicted": 2,
                        "expected": 3,
                    },
                    "settings": {
                        "matched_inspected_ground_truth_parent_ids": ["parent_a"]
                    },
                    "matches": [
                        {
                            "ground_truth_id": "fine_a",
                            "parent_ground_truth_id": "parent_a",
                        }
                    ],
                },
            )

            audit = MODULE.build_funnel_audit(
                episode,
                schedule_path=schedule,
            )

        counts = {stage["key"]: stage["count"] for stage in audit["stages"]}
        self.assertEqual(3, counts["configured_fine_objects"])
        self.assertEqual(2, counts["valid_placements"])
        self.assertEqual(3, counts["fine_ground_truth"])
        self.assertEqual(2, counts["coarse_gt_support_parents"])
        self.assertEqual(1, counts["confirmed_support_parents"])
        self.assertEqual(1, counts["reachable_contract_viewpoints"])
        self.assertEqual(1, counts["successful_fine_inspections"])
        self.assertEqual(2, counts["fine_predictions"])
        self.assertEqual(1, counts["fine_true_positives"])
        self.assertFalse(
            audit["visibility_preflight"]["rendered_object_visibility_available"]
        )
        self.assertEqual(1, len(audit["placement_audit"]["invalid_placements"]))
        self.assertIn("AABB-valid placements", MODULE.render_markdown(audit))

    def test_missing_post_run_artifacts_are_reported_as_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            episode = Path(temporary) / "episode"
            _write_json(episode / "episode_manifest.json", {"episode_id": "preflight"})
            audit = MODULE.build_funnel_audit(episode)

        counts = {stage["key"]: stage["count"] for stage in audit["stages"]}
        self.assertIsNone(counts["reachable_contract_viewpoints"])
        self.assertIsNone(counts["fine_true_positives"])
        self.assertEqual("partial", audit["artifact_completeness"])

    def test_reads_current_placement_manifest_and_prepare_only_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            episode = root / "episode"
            schedule = root / "fine_objects.json"
            _write_json(
                schedule,
                {
                    "objects": {
                        "a": {
                            "name": "fine_a",
                            "initial": {"present": True, "parent_id": "parent_a"},
                        }
                    }
                },
            )
            _write_json(
                episode / "episode_manifest.json",
                {"episode_id": "prepare-only"},
            )
            _write_json(
                episode
                / "01_capture"
                / "dynamic_object_schedule_placement_manifest.json",
                {
                    "all_placements_valid": True,
                    "placements": [
                        {
                            "object_id": "a",
                            "simulator_name": "fine_a",
                            "parent_id": "parent_a",
                            "placement_valid": True,
                        }
                    ],
                },
            )
            _write_json(
                episode
                / "07_incremental_runs"
                / "fine_inspection"
                / "simulated_fine_inspection_summary.json",
                {
                    "mode": "prepare_only",
                    "records": [
                        {
                            "target_id": "table_1",
                            "status": "replay_prepared",
                            "active_capture_match": {"association": "goal_bound"},
                            "selected_observation": {
                                "support_view_contract": {"passed": True}
                            },
                        }
                    ],
                },
            )

            audit = MODULE.build_funnel_audit(
                episode,
                schedule_path=schedule,
            )

        counts = {stage["key"]: stage["count"] for stage in audit["stages"]}
        self.assertEqual(1, counts["valid_placements"])
        self.assertEqual(1, counts["reachable_contract_viewpoints"])
        self.assertEqual(0, counts["successful_fine_inspections"])


if __name__ == "__main__":
    unittest.main()
