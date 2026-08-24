from __future__ import annotations

import hashlib
import sys
import unittest
from dataclasses import replace
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.scene_diff import diff_scene_snapshots  # noqa: E402
from dream.twin.scene_snapshot import (  # noqa: E402
    ProxyGeometry,
    SceneTwinObject,
    SceneTwinSnapshot,
)
from dream.twin.schemas import TrackingState  # noqa: E402


def item(object_id: str, x: float = 0.0, parent: str = "floor_0") -> SceneTwinObject:
    return SceneTwinObject(
        object_id=object_id,
        semantic_class="box",
        asset_id="proxy_box",
        parent_id=parent,
        parent_relation="on",
        position_m=(x, 0.0, 0.5),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        proxy=ProxyGeometry("box", (1.0, 1.0, 1.0), "pbd_axis_aligned_bbox"),
        mobility="unknown",
        tracking_state=TrackingState.DETECTED,
        quality=0.5,
        source="pbd_scene_graph_proxy_geometry",
        identity_source="graph_node_key_fallback",
    )


def snapshot(seq: int, objects: tuple[SceneTwinObject, ...]) -> SceneTwinSnapshot:
    return SceneTwinSnapshot(
        snapshot_id=f"scene_{seq}",
        seq=seq,
        stamp_ns=seq * 1_000,
        frame_id="map",
        graph_id="graph",
        root_id="floor_0",
        source_graph="/tmp/graph.json",
        source_graph_sha256=hashlib.sha256(str(seq).encode()).hexdigest(),
        objects=objects,
    )


class SceneDiffTest(unittest.TestCase):
    def test_spawn_lost_move_and_reparent_are_deterministic(self) -> None:
        before = snapshot(1, (item("gone"), item("moved"), item("reparented")))
        after = snapshot(
            2,
            (
                item("added"),
                item("moved", x=0.2),
                replace(item("reparented"), parent_id="moved"),
            ),
        )
        events = diff_scene_snapshots(before, after, start_event_seq=10)
        self.assertEqual(
            ["SPAWN", "LOST", "MOVE", "REPARENT"],
            [event.type.value for event in events],
        )
        self.assertEqual(list(range(10, 14)), [event.seq for event in events])
        lost = events[1]
        self.assertEqual("gone", lost.object_id)
        self.assertIn("no_visibility_proof", lost.state_delta["reason"])
        self.assertEqual(
            [event.to_dict() for event in events],
            [event.to_dict() for event in diff_scene_snapshots(before, after, start_event_seq=10)],
        )

    def test_changes_below_threshold_are_suppressed(self) -> None:
        before = snapshot(1, (item("box"),))
        after = snapshot(2, (item("box", x=0.049),))
        self.assertEqual([], diff_scene_snapshots(before, after))

    def test_snapshot_order_must_increase(self) -> None:
        with self.assertRaisesRegex(ValueError, "greater"):
            diff_scene_snapshots(snapshot(2, ()), snapshot(1, ()))


if __name__ == "__main__":
    unittest.main()
