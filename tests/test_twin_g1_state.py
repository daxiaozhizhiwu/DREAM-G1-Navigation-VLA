from __future__ import annotations

import numpy as np
import pytest

from dream.twin.g1_state import (
    G1_29_BODY_JOINT_NAMES,
    G1State,
    JointBlock,
    LEFT_ARM_JOINT_NAMES,
    LEFT_DEX3_JOINT_NAMES,
    RIGHT_ARM_JOINT_NAMES,
    RIGHT_DEX3_JOINT_NAMES,
    RootPose,
    WAIST_JOINT_NAMES,
    resolve_joint_targets,
)


def state(*, hands: bool = True) -> G1State:
    hand = JointBlock(tuple(np.arange(7, dtype=float)), (0.0,) * 7, 123)
    return G1State(
        seq=4,
        source_wall_ns=123,
        sent_wall_ns=124,
        body=JointBlock(tuple(np.arange(29, dtype=float)), (0.0,) * 29, 123),
        left_hand=hand if hands else None,
        right_hand=hand if hands else None,
        root_pose=RootPose("map", (1.0, 2.0, 0.8), (0.0, 0.0, 0.0, 1.0), "dog_odom", 123),
        imu_quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        source="unitree_sdk2py_read_only",
        lowstate_tick=99,
    )


def test_round_trip_and_fixed_unitree_indices() -> None:
    restored = G1State.from_dict(state().to_dict())
    named = restored.named_positions()
    assert named["waist_yaw_joint"] == 12.0
    assert named["left_shoulder_pitch_joint"] == 15.0
    assert named["left_wrist_yaw_joint"] == 21.0
    assert named["right_shoulder_pitch_joint"] == 22.0
    assert named["right_wrist_yaw_joint"] == 28.0
    assert named["left_hand_thumb_0_joint"] == 0.0
    assert named["left_hand_index_1_joint"] == 6.0


def test_resolution_uses_simulator_names_not_simulator_order() -> None:
    required = list(WAIST_JOINT_NAMES + LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES)
    simulator_order = list(reversed(required + list(LEFT_DEX3_JOINT_NAMES) + list(RIGHT_DEX3_JOINT_NAMES)))
    positions, indices, selected = resolve_joint_targets(state(), simulator_order)
    named = state().named_positions()
    assert positions.tolist() == pytest.approx([named[name] for name in selected])
    assert indices.tolist() == [simulator_order.index(name) for name in selected]


def test_missing_hand_samples_are_not_fabricated() -> None:
    restored = G1State.from_dict(state(hands=False).to_dict())
    assert restored.left_hand is None
    assert restored.right_hand is None
    assert not any(name.startswith("left_hand") for name in restored.named_positions())


def test_required_arm_dof_missing_fails_closed() -> None:
    dofs = [name for name in G1_29_BODY_JOINT_NAMES if name != "right_wrist_yaw_joint"]
    with pytest.raises(ValueError, match="missing required"):
        resolve_joint_targets(state(), dofs)


def test_invalid_packet_is_rejected() -> None:
    payload = state().to_dict()
    payload["body"]["positions_rad"] = payload["body"]["positions_rad"][:-1]
    with pytest.raises(ValueError, match="29 values"):
        G1State.from_dict(payload)
