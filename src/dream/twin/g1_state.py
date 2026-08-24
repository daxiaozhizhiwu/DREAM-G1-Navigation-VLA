"""Validated state schema and joint mappings for a Unitree G1 29-DOF + Dex3 twin.

The real robot sends motor arrays without joint names.  This module is the
single boundary where Unitree's documented array order is converted to names;
simulator code must resolve those names against the loaded USD instead of
assuming that the USD uses the same DOF order.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np


G1_STATE_SCHEMA_VERSION = "dream/g1-state/v1"
G1_FK_SCHEMA_VERSION = "dream/g1-fk/v1"

G1_29_BODY_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

DEX3_MOTOR_SUFFIXES: tuple[str, ...] = (
    "thumb_0_joint",
    "thumb_1_joint",
    "thumb_2_joint",
    "middle_0_joint",
    "middle_1_joint",
    "index_0_joint",
    "index_1_joint",
)
LEFT_DEX3_JOINT_NAMES = tuple(f"left_hand_{suffix}" for suffix in DEX3_MOTOR_SUFFIXES)
RIGHT_DEX3_JOINT_NAMES = tuple(f"right_hand_{suffix}" for suffix in DEX3_MOTOR_SUFFIXES)

WAIST_JOINT_NAMES = G1_29_BODY_JOINT_NAMES[12:15]
LEFT_ARM_JOINT_NAMES = G1_29_BODY_JOINT_NAMES[15:22]
RIGHT_ARM_JOINT_NAMES = G1_29_BODY_JOINT_NAMES[22:29]
DISPLAY_JOINT_NAMES = (
    WAIST_JOINT_NAMES
    + LEFT_ARM_JOINT_NAMES
    + RIGHT_ARM_JOINT_NAMES
    + LEFT_DEX3_JOINT_NAMES
    + RIGHT_DEX3_JOINT_NAMES
)


def _finite_vector(value: Sequence[Any], size: int, label: str) -> tuple[float, ...]:
    if len(value) != size:
        raise ValueError(f"{label} must contain {size} values, got {len(value)}")
    result = tuple(float(item) for item in value)
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{label} contains a non-finite value")
    return result


def normalize_quaternion_xyzw(value: Sequence[Any]) -> tuple[float, float, float, float]:
    q = np.asarray(_finite_vector(value, 4, "quaternion_xyzw"), dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm <= 1.0e-9:
        raise ValueError("quaternion_xyzw has zero norm")
    q /= norm
    return tuple(float(item) for item in q)


@dataclass(frozen=True)
class RootPose:
    frame_id: str
    position_m: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]
    source: str
    stamp_ns: int

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RootPose":
        source = str(value.get("source") or "")
        if source not in {"dog_odom", "sport_mode_state", "imu_fixed_translation", "mock"}:
            raise ValueError(f"unsupported root pose source: {source!r}")
        return cls(
            frame_id=str(value.get("frame_id") or "odom"),
            position_m=_finite_vector(value.get("position_m") or (), 3, "root.position_m"),
            quaternion_xyzw=normalize_quaternion_xyzw(value.get("quaternion_xyzw") or ()),
            source=source,
            stamp_ns=int(value.get("stamp_ns") or 0),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "position_m": list(self.position_m),
            "quaternion_xyzw": list(self.quaternion_xyzw),
            "source": self.source,
            "stamp_ns": self.stamp_ns,
        }


@dataclass(frozen=True)
class JointBlock:
    positions_rad: tuple[float, ...]
    velocities_rad_s: tuple[float, ...]
    sample_wall_ns: int

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], size: int, label: str) -> "JointBlock":
        return cls(
            positions_rad=_finite_vector(value.get("positions_rad") or (), size, f"{label}.positions_rad"),
            velocities_rad_s=_finite_vector(
                value.get("velocities_rad_s") or [0.0] * size,
                size,
                f"{label}.velocities_rad_s",
            ),
            sample_wall_ns=int(value.get("sample_wall_ns") or 0),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "positions_rad": list(self.positions_rad),
            "velocities_rad_s": list(self.velocities_rad_s),
            "sample_wall_ns": self.sample_wall_ns,
        }


@dataclass(frozen=True)
class G1State:
    seq: int
    source_wall_ns: int
    sent_wall_ns: int
    body: JointBlock
    left_hand: JointBlock | None
    right_hand: JointBlock | None
    root_pose: RootPose | None
    imu_quaternion_xyzw: tuple[float, float, float, float]
    source: str
    lowstate_tick: int | None = None
    schema_version: str = G1_STATE_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "G1State":
        if value.get("schema_version") != G1_STATE_SCHEMA_VERSION:
            raise ValueError(f"unsupported G1 state schema: {value.get('schema_version')!r}")
        source = str(value.get("source") or "")
        if source not in {"unitree_sdk2py_read_only", "recorded_replay", "synthetic_mock"}:
            raise ValueError(f"unsupported G1 state source: {source!r}")
        seq = int(value.get("seq", -1))
        if seq < 0:
            raise ValueError("seq must be non-negative")
        body_value = value.get("body")
        if not isinstance(body_value, Mapping):
            raise ValueError("body joint block is required")
        left_value = value.get("left_hand")
        right_value = value.get("right_hand")
        root_value = value.get("root_pose")
        return cls(
            seq=seq,
            source_wall_ns=int(value.get("source_wall_ns") or 0),
            sent_wall_ns=int(value.get("sent_wall_ns") or 0),
            body=JointBlock.from_dict(body_value, len(G1_29_BODY_JOINT_NAMES), "body"),
            left_hand=(
                None
                if left_value is None
                else JointBlock.from_dict(left_value, len(LEFT_DEX3_JOINT_NAMES), "left_hand")
            ),
            right_hand=(
                None
                if right_value is None
                else JointBlock.from_dict(right_value, len(RIGHT_DEX3_JOINT_NAMES), "right_hand")
            ),
            root_pose=None if root_value is None else RootPose.from_dict(root_value),
            imu_quaternion_xyzw=normalize_quaternion_xyzw(value.get("imu_quaternion_xyzw") or ()),
            source=source,
            lowstate_tick=(None if value.get("lowstate_tick") is None else int(value["lowstate_tick"])),
        )

    def named_positions(self, *, include_hands: bool = True) -> dict[str, float]:
        result = dict(zip(G1_29_BODY_JOINT_NAMES, self.body.positions_rad, strict=True))
        if include_hands and self.left_hand is not None:
            result.update(zip(LEFT_DEX3_JOINT_NAMES, self.left_hand.positions_rad, strict=True))
        if include_hands and self.right_hand is not None:
            result.update(zip(RIGHT_DEX3_JOINT_NAMES, self.right_hand.positions_rad, strict=True))
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "message_type": "G1_STATE",
            "seq": self.seq,
            "source_wall_ns": self.source_wall_ns,
            "sent_wall_ns": self.sent_wall_ns,
            "body": self.body.to_dict(),
            "left_hand": None if self.left_hand is None else self.left_hand.to_dict(),
            "right_hand": None if self.right_hand is None else self.right_hand.to_dict(),
            "root_pose": None if self.root_pose is None else self.root_pose.to_dict(),
            "imu_quaternion_xyzw": list(self.imu_quaternion_xyzw),
            "source": self.source,
            "lowstate_tick": self.lowstate_tick,
        }


def xyzw_to_wxyz(value: Sequence[Any]) -> np.ndarray:
    x, y, z, w = normalize_quaternion_xyzw(value)
    return np.asarray([w, x, y, z], dtype=np.float32)


def resolve_joint_targets(
    state: G1State,
    simulator_dof_names: Sequence[str],
    *,
    include_legs: bool = False,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    """Return values and simulator indices using joint names, never array order."""

    available = state.named_positions(include_hands=True)
    allowed = set(DISPLAY_JOINT_NAMES)
    if include_legs:
        allowed.update(G1_29_BODY_JOINT_NAMES[:12])
    missing_required = [name for name in WAIST_JOINT_NAMES + LEFT_ARM_JOINT_NAMES + RIGHT_ARM_JOINT_NAMES if name not in simulator_dof_names]
    if missing_required:
        raise ValueError(f"simulator USD is missing required G1 DOFs: {missing_required}")
    selected = tuple(name for name in simulator_dof_names if name in allowed and name in available)
    indices = np.asarray([simulator_dof_names.index(name) for name in selected], dtype=np.int64)
    positions = np.asarray([available[name] for name in selected], dtype=np.float32)
    return positions, indices, selected


__all__ = [
    "DEX3_MOTOR_SUFFIXES",
    "DISPLAY_JOINT_NAMES",
    "G1_29_BODY_JOINT_NAMES",
    "G1_FK_SCHEMA_VERSION",
    "G1_STATE_SCHEMA_VERSION",
    "G1State",
    "JointBlock",
    "LEFT_ARM_JOINT_NAMES",
    "LEFT_DEX3_JOINT_NAMES",
    "RIGHT_ARM_JOINT_NAMES",
    "RIGHT_DEX3_JOINT_NAMES",
    "RootPose",
    "WAIST_JOINT_NAMES",
    "resolve_joint_targets",
    "xyzw_to_wxyz",
]
