from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.object_pool import (  # noqa: E402
    ObjectPoolAction,
    ObjectPoolCommand,
    TwinObjectPoolDryRun,
    bootstrap_commands,
    event_commands,
    prim_path_for_object,
)
from dream.twin.scene_snapshot import (  # noqa: E402
    ProxyGeometry,
    SceneTwinObject,
    SceneTwinSnapshot,
)
from dream.twin.schemas import TrackingState, TwinEvent, TwinEventType  # noqa: E402


def scene_item(object_id: str) -> SceneTwinObject:
    return SceneTwinObject(
        object_id=object_id,
        semantic_class="cola_can",
        asset_id="proxy_cola_can",
        parent_id="floor_0",
        parent_relation="on",
        position_m=(1.0, 2.0, 0.5),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        proxy=ProxyGeometry("box", (0.1, 0.1, 0.2), "pbd_axis_aligned_bbox"),
        mobility="unknown",
        tracking_state=TrackingState.DETECTED,
        quality=0.5,
        source="pbd_scene_graph_proxy_geometry",
        identity_source="graph_node_key_fallback",
    )


def snapshot() -> SceneTwinSnapshot:
    return SceneTwinSnapshot(
        snapshot_id="scene_1",
        seq=1,
        stamp_ns=100,
        frame_id="map",
        graph_id="graph",
        root_id="floor_0",
        source_graph="/tmp/graph.json",
        source_graph_sha256=hashlib.sha256(b"graph").hexdigest(),
        objects=(scene_item("a::b"),),
    )


class ObjectPoolTest(unittest.TestCase):
    def test_bootstrap_creates_stable_safe_prim_and_proxy_payload(self) -> None:
        first = bootstrap_commands(snapshot())
        second = bootstrap_commands(snapshot())
        self.assertEqual([command.to_dict() for command in first], [command.to_dict() for command in second])
        command = first[0]
        self.assertEqual(ObjectPoolAction.ACTIVATE, command.action)
        self.assertEqual(prim_path_for_object("a::b"), command.prim_path)
        self.assertEqual("kinematic_proxy", command.payload["physics_mode"])
        self.assertFalse(command.payload["collision_enabled"])
        self.assertIn("no_registered_mesh", command.payload["asset_readiness"])

    def test_lost_retains_slot_and_last_pose(self) -> None:
        commands = bootstrap_commands(snapshot())
        lost = TwinEvent(
            event_id="evt_1",
            seq=1,
            stamp_ns=200,
            type=TwinEventType.LOST,
            object_id="a::b",
            state_delta={"reason": "not_observed"},
        )
        commands += event_commands([lost], start_command_seq=len(commands))
        pool = TwinObjectPoolDryRun()
        pool.apply_all(commands)
        report = pool.report()
        self.assertEqual(1, report["total_slots"])
        self.assertEqual(0, report["active_slots"])
        self.assertEqual(1, report["lost_slots"])
        self.assertIsNotNone(report["objects"][0]["last_pose"])

    def test_stale_command_is_rejected(self) -> None:
        commands = bootstrap_commands(snapshot())
        pool = TwinObjectPoolDryRun()
        pool.apply(commands[0])
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            pool.apply(commands[0])

    def test_attachment_state_survives_cross_socket_message_order(self) -> None:
        pool = TwinObjectPoolDryRun()
        pool.apply(bootstrap_commands(snapshot())[0])

        def pose_command(seq: int, tracking_state: str) -> ObjectPoolCommand:
            return ObjectPoolCommand(
                command_id=f"cmd_{seq:08d}",
                seq=seq,
                stamp_ns=100 + seq,
                action=ObjectPoolAction.UPDATE_POSE,
                object_id="a::b",
                prim_path=prim_path_for_object("a::b"),
                payload={
                    "frame_id": "map",
                    "position_m": [1.0, 2.0, 0.5],
                    "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "tracking_state": tracking_state,
                },
            )

        pool.apply(pose_command(1, "CARRIED"))
        self.assertEqual(1, pool.report()["attached_slots"])
        pool.apply(pose_command(2, "RELEASE_PENDING"))
        report = pool.report()
        self.assertEqual(0, report["active_slots"])
        self.assertEqual(1, report["release_pending_slots"])


if __name__ == "__main__":
    unittest.main()
