from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from prepare_paper_baseline_matrix import main  # noqa: E402


class PreparePaperBaselineMatrixTest(unittest.TestCase):
    def test_v3_methods_freeze_only_intended_policy_differences(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_config = root / "base.yaml"
            output = root / "generated"
            frozen_gt = root / "scene_graph_gt.json"
            base_config.write_text(
                yaml.safe_dump(
                    {
                        "experiment": {"name": "base"},
                        "simulation": {
                            "scene": "tiny",
                            "trajectory_mode": "dream_frontier",
                            "seed": 7,
                        },
                        "exploration": {
                            "baseline_policy": "dream",
                            "fixture_priority_enabled": True,
                            "frontier_graph_guidance_weight": 0.0,
                            "frontier_graph_influence_radius_m": 2.5,
                        },
                        "evaluation": {"pose_seed": 7},
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            frozen_gt.write_text(
                json.dumps(
                    {
                        "graph_id": "canonical-source::ground_truth",
                        "root_id": "floor_0",
                        "nodes": {
                            "floor_0": {
                                "node_id": "floor_0",
                                "class_name": "floor",
                            }
                        },
                        "edges": [],
                    }
                ),
                encoding="utf-8",
            )
            argv = [
                "prepare_paper_baseline_matrix.py",
                "--base-config",
                str(base_config),
                "--output-dir",
                str(output),
                "--methods",
                "full_guai,wo_graph_frontier,frontier",
                "--seeds",
                "7",
                "--frame-budget",
                "300",
                "--path-budget-m",
                "75",
                "--online-fixture-vlm",
                "disabled",
                "--graph-guidance-weight",
                "0.35",
                "--graph-influence-radius-m",
                "2.5",
                "--frozen-coarse-gt",
                str(frozen_gt),
            ]
            with patch.object(sys, "argv", argv):
                main()

            manifest = json.loads(
                (output / "baseline_matrix.json").read_text(
                    encoding="utf-8"
                )
            )
            parameters = manifest["method_parameters"]
            self.assertEqual(
                {
                    "baseline_policy": "dream",
                    "fixture_priority_enabled": True,
                    "frontier_graph_guidance_weight": 0.35,
                    "frontier_graph_influence_radius_m": 2.5,
                },
                parameters["full_guai"],
            )
            self.assertEqual(
                0.0,
                parameters["wo_graph_frontier"][
                    "frontier_graph_guidance_weight"
                ],
            )
            self.assertTrue(
                parameters["wo_graph_frontier"][
                    "fixture_priority_enabled"
                ]
            )
            self.assertEqual(
                "frontier",
                parameters["frontier"]["baseline_policy"],
            )
            self.assertFalse(
                parameters["frontier"]["fixture_priority_enabled"]
            )
            self.assertEqual(
                0.0,
                parameters["frontier"][
                    "frontier_graph_guidance_weight"
                ],
            )
            self.assertEqual(
                300,
                manifest["protocol"]["frame_budget"],
            )
            self.assertEqual(
                75.0,
                manifest["protocol"]["path_budget_m"],
            )
            self.assertIsNotNone(
                manifest["protocol"]["frozen_ground_truth"][
                    "canonical_sha256"
                ]
            )
            self.assertEqual(
                {
                    "config_plumbing",
                    "frontier_policy",
                    "live_mapper",
                    "matrix_generator",
                    "runner",
                    "summarizer",
                },
                set(manifest["source_snapshot"]),
            )

            full_config = yaml.safe_load(
                (
                    output / "tiny_full_guai_seed007.yaml"
                ).read_text(encoding="utf-8")
            )
            ablated_config = yaml.safe_load(
                (
                    output / "tiny_wo_graph_frontier_seed007.yaml"
                ).read_text(encoding="utf-8")
            )
            frontier_config = yaml.safe_load(
                (
                    output / "tiny_frontier_seed007.yaml"
                ).read_text(encoding="utf-8")
            )
            self.assertEqual(
                0.35,
                full_config["exploration"][
                    "frontier_graph_guidance_weight"
                ],
            )
            self.assertEqual(
                0.0,
                ablated_config["exploration"][
                    "frontier_graph_guidance_weight"
                ],
            )
            self.assertFalse(
                frontier_config["exploration"][
                    "fixture_priority_enabled"
                ]
            )


if __name__ == "__main__":
    unittest.main()
