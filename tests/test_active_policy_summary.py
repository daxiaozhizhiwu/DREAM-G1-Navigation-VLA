from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from summarize_active_policy_multiseed import (  # noqa: E402
    DISPLAY_NAMES,
    canonical_ground_truth_sha256,
    count_coarse_verification_calls,
    count_goal_transitions,
    normalized_trapezoid_auc,
    summarize_episode,
    summarize_frontier_guidance_decisions,
    validate_fairness,
)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def graph(*, frame: int | None = None, with_bed: bool) -> dict:
    nodes = {
        "floor_0": {
            "node_id": "floor_0",
            "class_name": "floor",
            "parent_id": None,
        }
    }
    if with_bed:
        nodes["bed_1"] = {
            "node_id": "bed_1",
            "class_name": "bed",
            "center": [1.0, 0.0, 0.5],
            "parent_id": "floor_0",
            "parent_relation": "on",
        }
    payload = {"nodes": nodes, "edges": []}
    if frame is not None:
        payload.update({"frame": frame, "ground_truth_used": False})
    return payload


class ActivePolicySummaryTest(unittest.TestCase):
    def test_normalized_auc_requires_exact_budget_checkpoint(self) -> None:
        self.assertAlmostEqual(
            0.25,
            normalized_trapezoid_auc(
                [(20, 0.0), (40, 1.0)],
                frame_budget=40,
            ),
        )
        with self.assertRaises(ValueError):
            normalized_trapezoid_auc([(20, 0.5)], frame_budget=40)

    def test_goal_transitions_split_inspection_and_frontier(self) -> None:
        logs = [
            {
                "processed_frames": 1,
                "navigation_command": {
                    "ok": True,
                    "goal_id": "frontier-a",
                    "goal_xyt": [1, 0, 0],
                    "priority": 10,
                },
            },
            {
                "processed_frames": 2,
                "navigation_command": {
                    "ok": True,
                    "goal_id": "frontier-a",
                    "goal_xyt": [1, 0, 0],
                    "priority": 10,
                },
            },
            {
                "processed_frames": 3,
                "navigation_command": {
                    "ok": True,
                    "goal_id": "bed:viewpoint:1",
                    "goal_xyt": [2, 0, 0],
                    "priority": 100,
                    "mode": "inspect_support_object",
                },
            },
        ]
        self.assertEqual(
            {
                "selected_goal_transitions": 2,
                "inspection_goal_transitions": 1,
                "frontier_goal_transitions": 1,
            },
            count_goal_transitions(logs, frame_budget=3),
        )

    def test_coarse_vlm_calls_deduplicate_cumulative_reports(self) -> None:
        repeated = {
            "object_id": "bed_1",
            "attempt_count": 1,
            "attempts": [{"frame": 20, "source_obs_id": 18}],
        }
        later = {
            "object_id": "bed_1",
            "attempt_count": 2,
            "attempts": [
                {"frame": 20, "source_obs_id": 18},
                {"frame": 40, "source_obs_id": 35},
            ],
        }
        other = {
            "object_id": "desk_1",
            "attempt_count": 1,
            "attempts": [],
        }
        self.assertEqual(
            3,
            count_coarse_verification_calls([repeated, repeated, later, other]),
        )

    def test_frontier_guidance_diagnostics_distinguish_issued_decisions(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            episode = Path(temporary) / "episode"
            path = (
                episode
                / "02_mapping"
                / "frontier_guidance_decisions.jsonl"
            )
            path.parent.mkdir(parents=True)
            records = [
                {
                    "frame": 10,
                    "graph_uncertainty_score": 0.2,
                    "selection_changed_by_graph": True,
                    "executed_selection_changed_by_graph": False,
                    "issued_as_navigation_command": False,
                },
                {
                    "frame": 20,
                    "candidates": [
                        {"graph_uncertainty_score": 0.4}
                    ],
                    "selection_changed_by_graph": True,
                    "executed_selection_changed_by_graph": True,
                    "issued_as_navigation_command": True,
                },
                {
                    "frame": 30,
                    "graph_uncertainty_score": 0.0,
                    "selection_changed_by_graph": False,
                    "executed_selection_changed_by_graph": False,
                    "issued_as_navigation_command": True,
                },
                {
                    "frame": 50,
                    "graph_uncertainty_score": 0.9,
                    "selection_changed_by_graph": True,
                    "issued_as_navigation_command": True,
                },
            ]
            path.write_text(
                "\n".join(json.dumps(item) for item in records) + "\n",
                encoding="utf-8",
            )
            summary = summarize_frontier_guidance_decisions(
                episode,
                frame_budget=40,
            )
            self.assertEqual(
                3,
                summary["frontier_guidance_decision_count"],
            )
            self.assertEqual(
                2,
                summary["frontier_guidance_nonzero_count"],
            )
            self.assertEqual(
                2,
                summary["frontier_guidance_selection_changed_count"],
            )
            self.assertEqual(
                2,
                summary["frontier_guidance_issued_decision_count"],
            )
            self.assertEqual(
                1,
                summary[
                    "frontier_guidance_issued_graph_changed_count"
                ],
            )
            self.assertAlmostEqual(
                0.5,
                summary[
                    "frontier_guidance_issued_graph_changed_rate"
                ],
            )

    def test_display_names_cover_v3_causal_methods(self) -> None:
        self.assertEqual("Full GUAI", DISPLAY_NAMES["full_guai"])
        self.assertEqual(
            "w/o Graph-to-Frontier",
            DISPLAY_NAMES["wo_graph_frontier"],
        )

    def test_canonical_gt_hash_ignores_episode_graph_id(self) -> None:
        left = graph(with_bed=True)
        right = graph(with_bed=True)
        left["graph_id"] = "episode-a::ground_truth"
        right["graph_id"] = "episode-b::ground_truth"
        self.assertEqual(
            canonical_ground_truth_sha256(left),
            canonical_ground_truth_sha256(right),
        )

    def test_fairness_checks_gt_content_budget_and_initial_pose(self) -> None:
        common = {
            "scene": "tiny",
            "seed": 7,
            "evaluated_classes": ["bed"],
            "frozen_gt_count": 1,
            "frozen_gt_canonical_sha256": "same",
            "frame_budget": 40,
            "path_budget_m": 10.0,
            "vlm_call_budget": 0,
            "initial_pose_xyt": [0.0, 1.0, 0.0],
        }
        full = {**common, "method": "full_guai"}
        ablated = {**common, "method": "wo_graph_frontier"}
        self.assertTrue(validate_fairness([full, ablated])["passed"])
        mismatched = {
            **ablated,
            "frozen_gt_canonical_sha256": "different",
        }
        audit = validate_fairness([full, mismatched])
        self.assertFalse(audit["passed"])
        self.assertIn(
            "tiny/seed7: frozen_gt_content_matches",
            audit["violations"],
        )

    def test_episode_summary_uses_frozen_gt_and_online_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            episode = Path(temporary) / "episode"
            gt_path = episode / "04_ground_truth" / "scene_graph_gt.json"
            write_json(gt_path, graph(with_bed=True))
            write_json(
                episode / "episode_manifest.json",
                {
                    "status": "finalized",
                    "episode_id": "smoke",
                    "scene": "tiny",
                    "seed": 7,
                    "evaluated_classes": ["bed"],
                    "artifacts": {"ground_truth_scene_graph": str(gt_path)},
                },
            )
            write_json(
                episode
                / "02_mapping"
                / "fixture_scene_graph_frame_000020.json",
                graph(frame=20, with_bed=False),
            )
            write_json(
                episode
                / "02_mapping"
                / "fixture_scene_graph_frame_000040.json",
                graph(frame=40, with_bed=True),
            )
            write_json(
                episode / "02_mapping" / "run_summary.json",
                {
                    "processed_frames": 40,
                    "path_budget_m": 10.0,
                    "vlfm_call_budget": 5,
                    "vlfm_call_count": 2,
                    "metric_history": [
                        {"frame": 20, "path_length_m": 2.0},
                        {"frame": 40, "path_length_m": 4.0},
                    ],
                    "frame_logs": [],
                    "online_fixture_vlm_verification": {
                        "reports": [
                            {
                                "object_id": "bed_1",
                                "attempt_count": 1,
                                "attempts": [
                                    {"frame": 20, "source_obs_id": 18}
                                ],
                            }
                        ]
                    },
                },
            )
            row = summarize_episode(
                {"scene": "tiny", "method": "pbd_ag", "seed": 7},
                episode,
                frame_budget=40,
                f1_threshold=0.8,
                max_center_distance_m=1.0,
            )
            self.assertAlmostEqual(0.25, row["graph_f1_frame_auc"])
            self.assertEqual(1.0, row["graph_f1_at_budget"])
            self.assertEqual(40, row["threshold_frame"])
            self.assertEqual(4.0, row["path_at_threshold_m"])
            self.assertEqual(1, row["coarse_verification_vlm_calls"])
            self.assertEqual(2, row["frontier_language_vlm_calls"])
            self.assertEqual(3, row["all_reported_policy_vlm_calls"])


if __name__ == "__main__":
    unittest.main()
