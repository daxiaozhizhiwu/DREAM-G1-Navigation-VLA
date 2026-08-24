from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.live_pipeline import LiveSceneTwinEngine  # noqa: E402
from dream.twin.scene_snapshot import (  # noqa: E402
    ProxyGeometry,
    SceneTwinObject,
    SceneTwinSnapshot,
)
from dream.twin.schemas import ObjectTwinState, TrackingState  # noqa: E402
from dream.twin.sim_map_calibration import SimMapCalibration  # noqa: E402


def item(object_id: str, x: float = 0.0) -> SceneTwinObject:
    return SceneTwinObject(
        object_id=object_id,
        semantic_class="box",
        asset_id="proxy_box",
        parent_id="floor_0",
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
        stamp_ns=seq * 1_000_000_000,
        frame_id="map",
        graph_id=f"graph_{seq}",
        root_id="floor_0",
        source_graph=f"/tmp/graph_{seq}.json",
        source_graph_sha256=hashlib.sha256(str(seq).encode()).hexdigest(),
        objects=objects,
    )


def calibration() -> SimMapCalibration:
    transform = np.eye(4)
    transform[0, 3] = 10.0
    return SimMapCalibration(
        calibration_id="cal_1",
        sim_T_map=transform,
        correspondence_count=3,
        rmse_m=0.0,
        median_error_m=0.0,
        max_error_m=0.0,
        method="rigid_kabsch_se3",
        source_sha256=hashlib.sha256(b"cal").hexdigest(),
        created_at_ns=1,
    )


def state(seq: int, tracking: TrackingState) -> ObjectTwinState:
    return ObjectTwinState(
        seq=seq,
        stamp_ns=3_000_000_000 + seq,
        frame_id="map",
        object_id="box_1",
        semantic_class="box",
        asset_id="proxy_box",
        position_m=(2.0, 0.0, 0.5),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        covariance_6x6=tuple([0.0] * 36),
        tracking_state=tracking,
        quality=0.8,
        visible_ratio=0.7,
        source="foundationpose_ngc",
    )


class LivePipelineTest(unittest.TestCase):
    def test_snapshot_and_pose_commands_share_calibration(self) -> None:
        engine = LiveSceneTwinEngine(calibration())
        initial = engine.process_snapshot(snapshot(1, (item("box_1"),)))
        self.assertEqual(1, len(initial.sim_commands))
        pose = initial.sim_commands[0].payload["pose"]
        self.assertEqual([10.0, 0.0, 0.5], pose["position_m"])
        update = engine.process_state(state(1, TrackingState.TRACKING))
        self.assertEqual("UPDATE_POSE", update.sim_commands[0].action.value)
        self.assertEqual([12.0, 0.0, 0.5], update.sim_commands[0].payload["position_m"])
        lost = engine.process_state(state(2, TrackingState.OCCLUDED))
        self.assertEqual("MARK_LOST", lost.sim_commands[0].action.value)
        self.assertTrue(lost.sim_commands[0].payload["retain_last_pose"])

    def test_unknown_pose_object_is_rejected(self) -> None:
        engine = LiveSceneTwinEngine(None)
        with self.assertRaisesRegex(ValueError, "not initialized"):
            engine.process_state(state(1, TrackingState.TRACKING))


if __name__ == "__main__":
    unittest.main()
