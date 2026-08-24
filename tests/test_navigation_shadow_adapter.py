from __future__ import annotations

import ast
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.navigation.executor import (  # noqa: E402
    NavigationExecutor,
    NavigationGoal,
)
from dream.navigation.shadow_adapter import (  # noqa: E402
    MapRevisionTracker,
    OccupancyMapSnapshot,
    ShadowNavigationBackend,
    StreamWindow,
    frontier_command_from_map,
    validate_shadow_goal,
    would_send_pose_stamped,
)


def make_map(*, frontier: bool = False) -> OccupancyMapSnapshot:
    width = height = 120
    data = np.full((height, width), -1 if frontier else 0, dtype=np.int16)
    if frontier:
        data[15:105, 15:105] = 0
    data[57:64, 72:79] = 100
    return OccupancyMapSnapshot.from_values(
        frame_id="map",
        stamp_sec=100.0,
        resolution_m=0.05,
        width=width,
        height=height,
        origin_x=-3.0,
        origin_y=-3.0,
        origin_yaw=0.0,
        data=data.reshape(-1),
    )


class StreamWindowTest(unittest.TestCase):
    def test_rate_gap_age_and_staleness(self) -> None:
        stream = StreamWindow(
            stale_after_sec=0.25,
            minimum_rate_hz=5.0,
            window_sec=10.0,
        )
        for index in range(4):
            stream.record(
                receive_wall=100.0 + index * 0.1,
                receive_mono=index * 0.1,
                header_stamp=99.98 + index * 0.1,
                processing_ms=0.2,
            )
        summary = stream.summary(now_mono=0.35)
        self.assertAlmostEqual(10.0, summary["rate_hz"], places=6)
        self.assertFalse(summary["stale"])
        self.assertTrue(summary["rate_valid"])
        self.assertAlmostEqual(0.02, summary["header_age_p50_sec"], places=6)
        self.assertTrue(stream.summary(now_mono=0.70)["stale"])


class OccupancyMapSnapshotTest(unittest.TestCase):
    def test_oriented_world_grid_roundtrip_uses_cell_center(self) -> None:
        snapshot = OccupancyMapSnapshot.from_values(
            frame_id="map",
            stamp_sec=None,
            resolution_m=0.5,
            width=4,
            height=3,
            origin_x=1.0,
            origin_y=2.0,
            origin_yaw=math.pi / 2.0,
            data=[0] * 12,
        )
        world = snapshot.grid_to_world_center(2, 1)
        self.assertEqual((2, 1), snapshot.world_to_grid(*world))
        self.assertAlmostEqual(0.25, world[0], places=6)
        self.assertAlmostEqual(3.25, world[1], places=6)

    def test_revision_changes_only_when_content_changes(self) -> None:
        snapshot = make_map()
        tracker = MapRevisionTracker()
        first = tracker.update(snapshot)
        duplicate = tracker.update(snapshot)
        changed_data = snapshot.data_yx.copy()
        changed_data.setflags(write=True)
        changed_data[10, 10] = 100
        changed = OccupancyMapSnapshot.from_values(
            frame_id="map",
            stamp_sec=101.0,
            resolution_m=snapshot.resolution_m,
            width=snapshot.width,
            height=snapshot.height,
            origin_x=snapshot.origin_x,
            origin_y=snapshot.origin_y,
            origin_yaw=snapshot.origin_yaw,
            data=changed_data.reshape(-1),
        )
        third = tracker.update(changed)
        self.assertEqual(1, first["map_revision"])
        self.assertEqual(1, duplicate["map_revision"])
        self.assertEqual(2, third["map_revision"])
        self.assertEqual(first["map_session_id"], third["map_session_id"])

    def test_goal_validation_matches_frame_session_and_inflation(self) -> None:
        snapshot = make_map()
        session = "map_session_test"
        safe = NavigationGoal(
            command_id="safe",
            task_id="safe",
            x=-1.5,
            y=-1.5,
            yaw=0.0,
            frame_id="map",
            map_session_id=session,
            source="frontier",
            revision=1,
        )
        result = validate_shadow_goal(
            safe,
            snapshot=snapshot,
            map_session_id=session,
            map_revision=1,
            robot_xyt=[0.0, 0.0, 0.0],
        )
        self.assertTrue(result["ok"], result)
        mismatch = NavigationGoal(
            **{**safe.__dict__, "command_id": "mismatch", "map_session_id": "old"}
        )
        rejected = validate_shadow_goal(
            mismatch,
            snapshot=snapshot,
            map_session_id=session,
            map_revision=1,
            robot_xyt=[0.0, 0.0, 0.0],
        )
        self.assertFalse(rejected["ok"])
        self.assertIn("goal_map_session_mismatch", rejected["reasons"])
        near_obstacle = NavigationGoal(
            **{**safe.__dict__, "command_id": "blocked", "x": 0.75, "y": 0.0}
        )
        blocked = validate_shadow_goal(
            near_obstacle,
            snapshot=snapshot,
            map_session_id=session,
            map_revision=1,
            robot_xyt=[0.0, 0.0, 0.0],
        )
        self.assertFalse(blocked["ok"])
        self.assertIn(
            "goal_in_unknown_obstacle_or_inflation", blocked["reasons"]
        )

    def test_frontier_command_is_derived_from_received_map(self) -> None:
        snapshot = make_map(frontier=True)
        command, evidence = frontier_command_from_map(
            snapshot=snapshot,
            map_session_id="fixture_session",
            map_revision=3,
            robot_xyt=[0.0, 0.0, 0.0],
        )
        self.assertIsNotNone(command, evidence)
        assert command is not None
        self.assertEqual("frontier", command["source"])
        self.assertEqual("map", command["frame_id"])
        self.assertEqual("fixture_session", command["map_session_id"])
        self.assertEqual(snapshot.content_sha256, command["map_content_sha256"])
        self.assertTrue(all(math.isfinite(value) for value in command["goal_xyt"]))
        self.assertGreaterEqual(evidence["goal_clearance_m"] + 1.0e-9, 0.10)
        self.assertTrue(evidence["goal_adjusted_for_clearance"])


class ShadowBackendTest(unittest.TestCase):
    def test_backend_records_would_send_and_cancels_without_transport(self) -> None:
        events = []
        backend = ShadowNavigationBackend(
            readiness=lambda: {"ok": True},
            validate=lambda _goal: {"ok": True, "map_revision": 1},
            audit=events.append,
        )
        with tempfile.TemporaryDirectory() as temporary:
            executor = NavigationExecutor(
                backend, Path(temporary) / "executor.json"
            )
            response = executor.submit(
                {
                    "x": 1.0,
                    "y": 2.0,
                    "target_yaw": 0.3,
                    "frame_id": "map",
                    "map_session_id": "session",
                    "command_id": "shadow_goal",
                }
            )
            self.assertTrue(response["accepted"])
            self.assertEqual("none", events[0]["transport"])
            self.assertFalse(events[0]["motion_publishers_created"])
            self.assertEqual(
                "/g1pilot/goal", events[0]["would_send_topic"]
            )
            canceled = executor.cancel({"command_id": "shadow_goal"})
            self.assertTrue(canceled["accepted"])
            self.assertEqual("CANCELED", executor.snapshot()["history"][-1]["status"])

    def test_pose_stamped_yaw_is_normalized(self) -> None:
        goal = NavigationGoal(
            command_id="goal",
            task_id="goal",
            x=1.0,
            y=2.0,
            yaw=1.2,
            frame_id="map",
            map_session_id="session",
            source="frontier",
            revision=1,
        )
        pose = would_send_pose_stamped(goal)
        orientation = pose["pose"]["orientation"]
        norm = math.sqrt(sum(float(value) ** 2 for value in orientation.values()))
        self.assertAlmostEqual(1.0, norm, places=7)

    def test_ros_bridge_source_has_no_publisher_or_publish_call(self) -> None:
        path = ROOT / "tools/g1_navigation_shadow_bridge.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        forbidden_attributes = {
            node.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute)
            and node.attr in {"create_publisher", "publish"}
        }
        self.assertEqual(set(), forbidden_attributes)


if __name__ == "__main__":
    unittest.main()
