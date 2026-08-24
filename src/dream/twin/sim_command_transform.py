"""Apply a validated rigid T_sim_map to object-pool pose commands."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .frame_conventions import pose_components, pose_matrix
from .object_pool import ObjectPoolAction, ObjectPoolCommand
from .sim_map_calibration import SimMapCalibration


def _transform_pose(
    position_m: Any,
    quaternion_xyzw: Any,
    calibration: SimMapCalibration,
) -> tuple[list[float], list[float]]:
    map_T_object = pose_matrix(position_m, quaternion_xyzw)
    sim_T_object = calibration.sim_T_map @ map_T_object
    position, quaternion = pose_components(sim_T_object)
    return list(position), list(quaternion)


def transform_command_to_sim(
    command: ObjectPoolCommand, calibration: SimMapCalibration
) -> ObjectPoolCommand:
    payload = dict(command.payload)
    if command.action == ObjectPoolAction.ACTIVATE:
        pose = payload.get("pose")
        if not isinstance(pose, Mapping):
            raise ValueError("ACTIVATE payload lacks pose")
        position, quaternion = _transform_pose(
            pose["position_m"], pose["quaternion_xyzw"], calibration
        )
        payload["pose"] = {
            **dict(pose),
            "frame_id": "sim",
            "position_m": position,
            "quaternion_xyzw": quaternion,
        }
    elif command.action in {ObjectPoolAction.UPDATE_POSE, ObjectPoolAction.DETACH}:
        position, quaternion = _transform_pose(
            payload["position_m"], payload["quaternion_xyzw"], calibration
        )
        payload["frame_id"] = "sim"
        payload["position_m"] = position
        payload["quaternion_xyzw"] = quaternion
    payload["source_frame_id"] = "map"
    payload["calibration_id"] = calibration.calibration_id
    return ObjectPoolCommand(
        command_id=command.command_id,
        seq=command.seq,
        stamp_ns=command.stamp_ns,
        action=command.action,
        object_id=command.object_id,
        prim_path=command.prim_path,
        payload=payload,
    )


def state_pose_command(state: Any, *, command_seq: int) -> ObjectPoolCommand:
    from .object_pool import prim_path_for_object

    return ObjectPoolCommand(
        command_id=f"cmd_{command_seq:08d}",
        seq=command_seq,
        stamp_ns=state.stamp_ns,
        action=ObjectPoolAction.UPDATE_POSE,
        object_id=state.object_id,
        prim_path=prim_path_for_object(state.object_id),
        payload={
            "frame_id": state.frame_id,
            "position_m": list(state.position_m),
            "quaternion_xyzw": list(state.quaternion_xyzw),
            "tracking_state": state.tracking_state.value,
            "quality": state.quality,
            "visible_ratio": state.visible_ratio,
            "source": state.source,
            "source_state_seq": state.seq,
        },
    )


__all__ = ["state_pose_command", "transform_command_to_sim"]
