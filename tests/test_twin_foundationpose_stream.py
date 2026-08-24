from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.asset_registry import AssetRecord  # noqa: E402
from dream.twin.foundationpose_stream import (  # noqa: E402
    FoundationPoseMeasurement,
    FoundationPoseStateProjector,
    validate_disjoint_instance_masks,
)
from dream.twin.schemas import TrackingState  # noqa: E402
from dream.twin.g1_object_sync import object_estimate_in_sim  # noqa: E402
from dream.twin.sim_map_calibration import SimMapCalibration  # noqa: E402
import hashlib


def asset() -> AssetRecord:
    return AssetRecord(
        asset_id="can_v1",
        semantic_class="cola_can",
        readiness="pending_geometry",
        visual_usd=None,
        registration_mesh=None,
        collision_mesh=None,
        canonical_size_m=None,
        object_origin="bottom_center",
        front_axis="+X",
        up_axis="+Z",
        object_T_asset=np.eye(4),
        symmetry={"type": "continuous_axial", "axis": "+Z"},
        mass_kg=None,
        provenance={},
    )


def measurement(seq: int = 1) -> FoundationPoseMeasurement:
    camera_T_object = np.eye(4)
    camera_T_object[:3, 3] = [0.0, 0.0, 1.0]
    return FoundationPoseMeasurement(
        seq=seq,
        obs_id=4,
        stamp_ns=1_000_000_000,
        object_id="can_1",
        asset_id="can_v1",
        camera_T_object=camera_T_object,
        map_T_camera=np.eye(4),
        quality=0.9,
        visible_ratio=0.8,
        tracking_state=TrackingState.TRACKING,
        covariance_6x6=tuple([0.0] * 36),
        source="foundationpose_ngc",
    )


class FoundationPoseStreamTest(unittest.TestCase):
    def test_reacquisition_flag_reaches_sim_interpolation_metadata(self) -> None:
        state = measurement().to_dict()
        state.update(
            {
                "schema_version": "1.0",
                "seq": 8,
                "stamp_ns": 1_000_000_000,
                "frame_id": "map",
                "semantic_class": "cola_can",
                "position_m": [0.0, 0.0, 0.8],
                "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                "covariance_6x6": [0.0] * 36,
                "quality": 0.0,
                "visible_ratio": 0.0,
                "source": "foundationpose_g1_rgbd",
                "temporal_gate_reacquired": True,
            }
        )
        calibration = SimMapCalibration(
            calibration_id="identity",
            sim_T_map=np.eye(4),
            correspondence_count=3,
            rmse_m=0.0,
            median_error_m=0.0,
            max_error_m=0.0,
            method="rigid_kabsch_se3",
            source_sha256=hashlib.sha256(b"x").hexdigest(),
            created_at_ns=1,
        )
        _object_id, _matrix, metadata = object_estimate_in_sim(
            state,
            calibration,
            allow_diagnostic_world_frame_as_sim=False,
        )
        self.assertTrue(metadata["temporal_gate_reacquired"])

    def test_projector_composes_camera_pose_and_rejects_duplicate(self) -> None:
        projector = FoundationPoseStateProjector(require_production_asset=False)
        map_T_camera = np.eye(4)
        map_T_camera[:3, 3] = [1.0, 2.0, 0.0]
        state = projector.project(
            measurement(),
            asset=asset(),
            map_T_camera=map_T_camera,
            received_ns=1_100_000_000,
        )
        self.assertEqual((1.0, 2.0, 1.0), state.position_m)
        self.assertEqual("axial_z", state.symmetry_equivalence)
        self.assertIsNone(
            projector.project(
                measurement(), asset=asset(), map_T_camera=map_T_camera
            )
        )

    def test_real_projector_fails_closed_without_production_asset(self) -> None:
        with self.assertRaisesRegex(ValueError, "not production_ready"):
            FoundationPoseStateProjector().project(measurement(), asset=asset())

    def test_diagnostic_source_is_rejected(self) -> None:
        value = measurement().to_dict()
        value["source"] = "diagnostic_fixture_not_measurement"
        with self.assertRaisesRegex(ValueError, "approved deployment"):
            FoundationPoseMeasurement.from_dict(value)

    def test_identical_instance_masks_must_not_overlap(self) -> None:
        left = np.zeros((10, 10), dtype=bool)
        right = np.zeros((10, 10), dtype=bool)
        left[1:5, 1:5] = True
        right[5:9, 5:9] = True
        self.assertEqual(
            {"can_1|can_2": 0.0},
            validate_disjoint_instance_masks({"can_1": left, "can_2": right}),
        )
        right[2:6, 2:6] = True
        with self.assertRaisesRegex(ValueError, "overlap"):
            validate_disjoint_instance_masks({"can_1": left, "can_2": right})


if __name__ == "__main__":
    unittest.main()
