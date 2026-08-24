from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.schemas import (  # noqa: E402
    ObjectStateSequenceGate,
    ObjectTwinState,
    TrackingState,
    TwinEvent,
    TwinEventType,
)


def state(seq: int = 1) -> ObjectTwinState:
    covariance = [0.0] * 36
    covariance[0] = covariance[7] = covariance[14] = 0.001
    return ObjectTwinState(
        seq=seq,
        stamp_ns=123_000_000,
        frame_id="map",
        object_id="cola_can_001",
        semantic_class="cola_can",
        asset_id="coke_can_v1",
        position_m=(1.0, 2.0, 0.8),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        covariance_6x6=tuple(covariance),
        tracking_state=TrackingState.TRACKING,
        quality=0.9,
        visible_ratio=0.7,
        source="foundationpose_rgbd",
        parent_id="table_001",
        symmetry_equivalence="axial_z",
    )


class TwinSchemaTest(unittest.TestCase):
    def test_state_round_trip_uses_flat_frozen_contract(self) -> None:
        original = state()
        encoded = original.to_dict()
        self.assertNotIn("pose", encoded)
        self.assertEqual(36, len(encoded["covariance_6x6"]))
        self.assertEqual(original, ObjectTwinState.from_dict(encoded))

    def test_nested_design_document_form_remains_readable(self) -> None:
        encoded = state().to_dict()
        encoded["pose"] = {
            key: encoded.pop(key)
            for key in ("position_m", "quaternion_xyzw", "covariance_6x6")
        }
        self.assertEqual(state(), ObjectTwinState.from_dict(encoded))

    def test_state_rejects_bad_covariance_and_quaternion(self) -> None:
        encoded = state().to_dict()
        encoded["covariance_6x6"] = [0.0]
        with self.assertRaisesRegex(ValueError, "36"):
            ObjectTwinState.from_dict(encoded)
        encoded = state().to_dict()
        encoded["quaternion_xyzw"] = [0.0, 0.0, 0.0, 2.0]
        with self.assertRaisesRegex(ValueError, "normalized"):
            ObjectTwinState.from_dict(encoded)
        encoded = state().to_dict()
        encoded["seq"] = 1.5
        with self.assertRaisesRegex(ValueError, "integer"):
            ObjectTwinState.from_dict(encoded)
        encoded = state().to_dict()
        encoded["object_id"] = None
        with self.assertRaisesRegex(ValueError, "string"):
            ObjectTwinState.from_dict(encoded)

    def test_sequence_gate_is_per_object_and_strictly_increasing(self) -> None:
        gate = ObjectStateSequenceGate()
        self.assertTrue(gate.accept(state(3)))
        self.assertFalse(gate.accept(state(3)))
        self.assertFalse(gate.accept(state(2)))
        other = state(0).to_dict()
        other["object_id"] = "cola_can_002"
        self.assertTrue(gate.accept(ObjectTwinState.from_dict(other)))

    def test_twin_event_validation(self) -> None:
        event = TwinEvent(
            event_id="evt_001",
            seq=1,
            stamp_ns=123,
            type=TwinEventType.ATTACH,
            object_id="cola_can_001",
            state_delta={"parent_id": "right_gripper"},
        )
        self.assertEqual("ATTACH", event.to_dict()["type"])


if __name__ == "__main__":
    unittest.main()
