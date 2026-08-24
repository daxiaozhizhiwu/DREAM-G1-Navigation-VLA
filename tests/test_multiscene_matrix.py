from __future__ import annotations

import unittest
from pathlib import Path

from tools.prepare_pbd_ag_multiscene_matrix import shell_command, stage_episode


class MultisceneMatrixTest(unittest.TestCase):
    def setUp(self) -> None:
        self.record = {
            "episode_id": "house_ours_seed007_paper_v1",
            "output_root": "/tmp/pbd-ag-results",
            "simulation_scene": "house_single_floor",
            "config": "/tmp/house.yaml",
        }

    def test_stages_use_disjoint_episode_directories(self) -> None:
        stages = ["mapping", "capture_contract", "full_vlm"]
        resolved = [stage_episode(self.record, stage) for stage in stages]
        self.assertEqual(len({episode_id for episode_id, _ in resolved}), 3)
        self.assertEqual(len({directory for _, directory in resolved}), 3)
        self.assertTrue(str(resolved[-1][1]).endswith("_full_vlm"))

    def test_completion_marker_matches_stage_episode(self) -> None:
        lines = shell_command(
            self.record,
            " --run-fine-inspection",
            "full_vlm",
        )
        text = "\n".join(lines)
        expected = "house_ours_seed007_paper_v1_full_vlm"
        self.assertIn(f"--episode-id {expected}", text)
        self.assertIn(str(Path("/tmp/pbd-ag-results/house_single_floor") / expected), text)


if __name__ == "__main__":
    unittest.main()
