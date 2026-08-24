from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.gates_demo import (  # noqa: E402
    SYNTHETIC_GATES_SOURCE,
    SyntheticGatesScenario,
    generate_synthetic_gates_states,
)
from dream.twin.scene_snapshot import scene_graph_to_snapshot  # noqa: E402


EXPERIMENT = (
    ROOT
    / "simulated experiments"
    / "gates_bedroom"
    / "gates_bedroom_ours_seed007_aaai27_frozen_v11_600cap_full_vlm"
)


class GatesSyntheticDemoTest(unittest.TestCase):
    def test_scenario_emits_long_multi_object_keyframe_motion(self) -> None:
        snapshot = scene_graph_to_snapshot(
            EXPERIMENT / "03_scene_graph" / "scene_graph.json", seq=0
        )
        scenario = SyntheticGatesScenario.load(
            ROOT / "configs" / "twin" / "gates_bedroom_synthetic_motion_demo.json"
        )
        scheduled = generate_synthetic_gates_states(
            snapshot, scenario, start_stamp_ns=1_000_000_000
        )
        self.assertGreater(len(scheduled), 1_400)
        self.assertGreaterEqual(scenario.duration_sec, 36.0)
        self.assertEqual(
            {"nightstand_1", "sofa_1", "table_1", "table_2"},
            {item.state.object_id for item in scheduled},
        )
        occluded = [
            item for item in scheduled if item.state.tracking_state.value == "OCCLUDED"
        ]
        self.assertEqual(1, len(occluded))
        self.assertEqual("table_1", occluded[0].state.object_id)
        self.assertTrue(all(item.state.source == SYNTHETIC_GATES_SOURCE for item in scheduled))
        self.assertTrue(all(item.state.quality == 0.0 for item in scheduled))

        table_initial = snapshot.object_map()["table_1"]
        table_states = [item.state for item in scheduled if item.state.object_id == "table_1"]
        self.assertEqual(list(range(len(table_states))), [item.seq for item in table_states])
        table_displacements = [
            (
                item.position_m[0] - table_initial.position_m[0],
                item.position_m[1] - table_initial.position_m[1],
            )
            for item in table_states
        ]
        self.assertGreater(
            max((x * x + y * y) ** 0.5 for x, y in table_displacements), 1.4
        )
        self.assertLess(min(x for x, _ in table_displacements), -1.3)
        self.assertGreater(max(x for x, _ in table_displacements), 0.8)
        self.assertAlmostEqual(table_initial.position_m[0], table_states[-1].position_m[0])
        self.assertAlmostEqual(table_initial.position_m[1], table_states[-1].position_m[1])

    def test_keyframes_reject_non_increasing_times(self) -> None:
        from dream.twin.gates_demo import SyntheticMotion

        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            SyntheticMotion.from_dict(
                {
                    "object_id": "table_1",
                    "duration_sec": 1.0,
                    "keyframes": [
                        {"time_sec": 0.0},
                        {"time_sec": 0.0},
                    ],
                }
            )


if __name__ == "__main__":
    unittest.main()
