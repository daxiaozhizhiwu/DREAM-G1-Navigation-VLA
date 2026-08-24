from __future__ import annotations

import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.metrics import evaluate_pose_pairs  # noqa: E402
from dream.twin.schemas import ObjectTwinState, TrackingState  # noqa: E402


def state(x: float, source: str, stamp: int = 100) -> ObjectTwinState:
    return ObjectTwinState(
        seq=1,
        stamp_ns=stamp,
        frame_id="map",
        object_id="can_1",
        semantic_class="cola_can",
        asset_id="can_v1",
        position_m=(x, 0.0, 0.0),
        quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        covariance_6x6=tuple([0.0] * 36),
        tracking_state=TrackingState.TRACKING,
        quality=1.0,
        visible_ratio=1.0,
        source=source,
    )


class TwinMetricsTest(unittest.TestCase):
    def test_pose_errors_are_measured_and_fixture_claim_is_disabled(self) -> None:
        report = evaluate_pose_pairs(
            [state(0.1, "foundationpose_ngc")],
            [state(0.0, "mocap_ground_truth")],
        )
        self.assertAlmostEqual(0.1, report["translation_error_m"]["median"])
        self.assertTrue(report["real_measurement_claim_allowed"])
        fixture = evaluate_pose_pairs(
            [state(0.1, "diagnostic_fixture")],
            [state(0.0, "mocap_ground_truth")],
        )
        self.assertFalse(fixture["real_measurement_claim_allowed"])


if __name__ == "__main__":
    unittest.main()
