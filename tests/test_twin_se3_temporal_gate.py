import numpy as np
from scipy.spatial.transform import Rotation

from dream.twin.se3_temporal_gate import (
    PoseContinuityGate,
    nearest_axial_equivalent,
    rotation_distance_deg,
)


def pose(x=0.0, y=0.0, z=0.0, rotation=None):
    result = np.eye(4)
    result[:3, 3] = (x, y, z)
    if rotation is not None:
        result[:3, :3] = Rotation.from_euler("xyz", rotation, degrees=True).as_matrix()
    return result


def test_axial_equivalence_removes_only_local_z_spin() -> None:
    reference = Rotation.from_euler("xyz", [35.0, -20.0, 15.0], degrees=True).as_matrix()
    spun = reference @ Rotation.from_euler("z", 171.0, degrees=True).as_matrix()
    equivalent = nearest_axial_equivalent(reference, spun)
    assert rotation_distance_deg(reference, equivalent) < 1.0e-8
    assert np.allclose(spun[:, 2], equivalent[:, 2], atol=1.0e-12)


def test_isolated_pose_flip_is_not_published() -> None:
    gate = PoseContinuityGate(symmetry_equivalence="axial_z")
    assert gate.update(pose(), stamp_ns=1_000_000_000, seq=1).accepted
    bad = pose(1.4, 0.0, 0.0, rotation=[180.0, 0.0, 0.0])
    decision = gate.update(bad, stamp_ns=1_100_000_000, seq=2)
    assert not decision.accepted
    assert decision.reason == "jump_awaiting_confirmation"
    good = gate.update(pose(0.01), stamp_ns=1_200_000_000, seq=3)
    assert good.accepted
    assert not good.reacquired


def test_consistent_arbitrary_reorientation_is_reacquired() -> None:
    gate = PoseContinuityGate(
        symmetry_equivalence="axial_z", jump_confirmation_frames=3
    )
    assert gate.update(pose(), stamp_ns=1_000_000_000, seq=1).accepted
    moved = pose(0.8, -0.2, 0.4, rotation=[110.0, 25.0, -70.0])
    assert not gate.update(moved, stamp_ns=1_100_000_000, seq=2).accepted
    assert not gate.update(moved, stamp_ns=1_200_000_000, seq=3).accepted
    accepted = gate.update(moved, stamp_ns=1_300_000_000, seq=4)
    assert accepted.accepted and accepted.reacquired
    # No upright/support constraint was introduced.
    assert np.allclose(accepted.matrix[:3, 3], moved[:3, 3])
    assert np.allclose(accepted.matrix[:3, 2], moved[:3, 2])


def test_stale_or_out_of_order_measurement_is_rejected() -> None:
    gate = PoseContinuityGate(symmetry_equivalence="axial_z")
    assert gate.update(pose(), stamp_ns=2_000_000_000, seq=5).accepted
    decision = gate.update(pose(0.01), stamp_ns=1_900_000_000, seq=4)
    assert not decision.accepted
    assert decision.reason == "non_monotonic_measurement"


def test_pose_authority_can_fail_closed_without_jump_reacquisition() -> None:
    gate = PoseContinuityGate(allow_discontinuous_reacquisition=False)
    assert gate.update(pose(), stamp_ns=1_000_000_000, seq=1).accepted
    jump = pose(1.4, rotation=[0.0, 0.0, 180.0])
    for seq in range(2, 20):
        decision = gate.update(
            jump, stamp_ns=1_000_000_000 + seq * 100_000_000, seq=seq
        )
        assert not decision.accepted
        assert decision.reason == "discontinuous_measurement"
