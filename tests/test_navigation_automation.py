from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.navigation.automation import NavigationArbiter, command_from_handoff  # noqa: E402


def write_handoff(
    root: Path,
    mode: str,
    task_id: str,
    goal: list[float],
    revision: int = 1,
    *,
    frame_id: str = "map",
    map_session_id: str = "map_session_test",
) -> Path:
    task_path = root / f"{task_id}.yaml"
    task = {
        "map_session_id": map_session_id,
        "task": {"task_id": task_id, "revision": revision},
        "frames": {"global_frame": frame_id},
        "goal": {"pose_xyt_rad": goal},
        "nav2_navigate_to_pose": {
            "goal": {
                "pose": {
                    "header": {"frame_id": frame_id},
                    "pose": {
                        "position": {"x": goal[0], "y": goal[1], "z": 0.0},
                    }
                }
            }
        },
    }
    task_path.write_text(yaml.safe_dump(task), encoding="utf-8")
    manifest = root / f"{task_id}.json"
    manifest.write_text(
        json.dumps(
            {
                "task_id": task_id,
                "revision": revision,
                "mode": mode,
                "frame_id": frame_id,
                "map_session_id": map_session_id,
                "task_yaml": str(task_path),
            }
        ),
        encoding="utf-8",
    )
    return manifest


class NavigationAutomationTest(unittest.TestCase):
    def test_handoff_priority_and_brain_preemption(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arbiter = NavigationArbiter(root / "state.json", brain_lease_sec=5.0)
            frontier = command_from_handoff(write_handoff(root, "frontier_exploration", "frontier_1", [1, 2, 0.3]))
            inspection = command_from_handoff(
                write_handoff(
                    root,
                    "inspect_support_object",
                    "table_1",
                    [3, 4, 0.5],
                    frame_id="building_map",
                    map_session_id="mapping_session_0042",
                )
            )
            self.assertEqual(frontier["priority"], 10)
            self.assertEqual(inspection["priority"], 100)
            self.assertEqual("building_map", inspection["frame_id"])
            self.assertEqual("mapping_session_0042", inspection["map_session_id"])
            arbiter.enqueue(frontier)
            arbiter.enqueue(inspection)
            active = arbiter.next_for_dispatch()
            self.assertEqual(active["task_id"], "table_1")
            arbiter.mark_active(active["command_id"])

            brain = arbiter.enqueue_brain(
                {
                    "x": 8,
                    "y": 9,
                    "target_yaw": 1.2,
                    "frame_id": "map",
                    "map_session_id": "mapping_session_0042",
                }
            )
            self.assertTrue(brain.preemption_required)
            self.assertEqual("map", brain.command["frame_id"])
            self.assertEqual("mapping_session_0042", brain.command["map_session_id"])
            arbiter.request_preemption()
            arbiter.force_cancel_active("brain priority")
            next_command = arbiter.next_for_dispatch()
            self.assertEqual(next_command["source"], "brain")

    def test_brain_lease_blocks_autonomy_until_release(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arbiter = NavigationArbiter(root / "state.json", brain_lease_sec=60.0)
            arbiter.enqueue(command_from_handoff(write_handoff(root, "frontier_exploration", "frontier_1", [1, 0, 0])))
            arbiter.enqueue_brain({"x": 2, "y": 0, "target_yaw": 0})
            brain = arbiter.next_for_dispatch()
            arbiter.mark_active(brain["command_id"])
            arbiter.finish({"command_id": brain["command_id"], "status": "SUCCEEDED"})
            self.assertIsNone(arbiter.next_for_dispatch())
            arbiter.release_brain_override()
            self.assertEqual(arbiter.next_for_dispatch()["source"], "frontier")

    def test_duplicate_handoff_is_not_queued_twice(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = write_handoff(root, "inspect_support_object", "table_1", [1, 2, 0])
            arbiter = NavigationArbiter(root / "state.json")
            self.assertTrue(arbiter.enqueue_handoff(manifest).inserted)
            self.assertFalse(arbiter.enqueue_handoff(manifest).inserted)
            self.assertEqual(len(arbiter.snapshot()["queue"]), 1)


if __name__ == "__main__":
    unittest.main()
