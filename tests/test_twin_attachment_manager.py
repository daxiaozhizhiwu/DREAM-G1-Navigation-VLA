from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.attachment_manager import (  # noqa: E402
    AttachmentManager,
    g1_fk_hand_poses,
)
from dream.twin.schemas import ObjectTwinState, TrackingState  # noqa: E402


def state() -> ObjectTwinState:
    return ObjectTwinState(
        seq=4,
        stamp_ns=100,
        frame_id="map",
        object_id="can_1",
        semantic_class="cola_can",
        asset_id="can_v1",
        position_m=(1.0, 0.0, 0.5),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        covariance_6x6=tuple([0.0] * 36),
        tracking_state=TrackingState.TRACKING,
        quality=0.8,
        visible_ratio=0.7,
        source="foundationpose_ngc",
        parent_id="table_1",
    )


class AttachmentManagerTest(unittest.TestCase):
    def test_attach_carry_detach_preserves_hand_offset(self) -> None:
        manager = AttachmentManager()
        hand = np.eye(4)
        hand[:3, 3] = [0.9, 0.0, 0.4]
        event, attached = manager.attach(
            state(),
            map_T_hand=hand,
            attachment_link="right_gripper",
            event_seq=10,
            event_stamp_ns=200,
        )
        self.assertEqual("ATTACH", event.type.value)
        self.assertEqual(TrackingState.ATTACHED, attached.tracking_state)
        moved_hand = hand.copy()
        moved_hand[0, 3] += 1.0
        carried = manager.update_from_hand(
            "can_1", map_T_hand=moved_hand, seq=6, stamp_ns=300
        )
        self.assertAlmostEqual(2.0, carried.position_m[0])
        detached_event, released = manager.detach(
            "can_1",
            map_T_hand=moved_hand,
            seq=7,
            event_seq=11,
            stamp_ns=400,
            provisional_parent_id="table_2",
        )
        self.assertEqual("DETACH", detached_event.type.value)
        self.assertEqual(TrackingState.RELEASE_PENDING, released.tracking_state)
        self.assertEqual("table_2", released.parent_id)
        self.assertFalse(manager.is_attached("can_1"))

    def test_verified_fk_is_converted_from_sim_to_map_and_visual_offset_removed(self) -> None:
        sim_T_map = np.eye(4)
        sim_T_map[0, 3] = 2.0
        payload = {
            "schema_version": "dream/g1-fk/v1",
            "state_seq": 9,
            "applied_ns": 500,
            "source": "unitree_sdk2py_read_only",
            "diagnostic_root_z_offset_m": 0.13,
            "left_hand": {
                "link_name": "left_hand_palm_link",
                "position_m": [3.0, 0.0, 1.13],
                "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
            },
            "right_hand": {
                "link_name": "right_hand_palm_link",
                "position_m": [4.0, 0.0, 1.13],
                "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
            },
        }
        snapshot = g1_fk_hand_poses(payload, sim_T_map)
        np.testing.assert_allclose(snapshot.map_T_left_hand[:3, 3], [1.0, 0.0, 1.0])
        link, transform = snapshot.resolve("right_gripper")
        self.assertEqual("right_hand_palm_link", link)
        np.testing.assert_allclose(transform[:3, 3], [2.0, 0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
