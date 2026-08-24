"""Frame-safe projection of object estimates into the OmniGibson sim frame."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from .frame_conventions import validate_rigid_transform
from .schemas import OBJECT_TWIN_SCHEMA_VERSION, ObjectTwinState
from .sim_map_calibration import SimMapCalibration


def pose_matrix(
    position_m: Sequence[float], quaternion_xyzw: Sequence[float]
) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = Rotation.from_quat(
        np.asarray(quaternion_xyzw, dtype=np.float64)
    ).as_matrix()
    result[:3, 3] = np.asarray(position_m, dtype=np.float64)
    return result


def object_estimate_in_sim(
    payload: dict[str, Any],
    calibration: SimMapCalibration,
    *,
    allow_diagnostic_world_frame_as_sim: bool,
) -> tuple[str, np.ndarray, dict[str, Any]]:
    """Resolve a supported estimator payload without accepting camera-only poses."""

    embedded_state = payload.get("state")
    top_level_state = (
        payload
        if payload.get("schema_version") == OBJECT_TWIN_SCHEMA_VERSION
        and payload.get("object_id") is not None
        else None
    )
    if isinstance(embedded_state, dict) or top_level_state is not None:
        state = ObjectTwinState.from_dict(
            embedded_state if isinstance(embedded_state, dict) else top_level_state
        )
        object_frame = pose_matrix(state.position_m, state.quaternion_xyzw)
        if state.frame_id == "sim":
            sim_T_object = object_frame
            transform_rule = "state_sim_direct"
        elif state.frame_id == "map":
            sim_T_object = calibration.sim_T_map @ object_frame
            transform_rule = "sim_T_map_x_state_map"
        elif state.frame_id == "world" and allow_diagnostic_world_frame_as_sim:
            sim_T_object = object_frame
            transform_rule = "diagnostic_world_treated_as_sim"
        else:
            raise ValueError(
                f"object state frame {state.frame_id!r} is not calibrated into sim"
            )
        metadata = {
            "schema_version": payload.get("schema_version"),
            "estimate_seq": payload.get("estimate_seq"),
            "source_frame_seq": payload.get("source_frame_seq", state.seq),
            "estimate_finished_ns": payload.get("producer_finished_ns")
            or payload.get("inference_finished_ns"),
            "latency_start": (
                "state_producer_finished_ns"
                if payload.get("producer_finished_ns") is not None
                else "inference_finished_ns"
            ),
            "tracking_state": state.tracking_state.value,
            "asset_id": state.asset_id,
            "parent_id": state.parent_id,
            "attachment_link": state.attachment_link,
            "state_source": state.source,
            "temporal_gate_reacquired": bool(
                payload.get("temporal_gate_reacquired", False)
            ),
            "transform_rule": transform_rule,
        }
        return state.object_id, sim_T_object, metadata

    if payload.get("schema_version") == "dream/foundationpose-g1-estimate/v1":
        object_id = str(payload.get("object_id") or "")
        if not object_id:
            raise ValueError("G1 FoundationPose estimate has no object_id")
        if payload.get("map_T_object") is not None:
            map_T_object = validate_rigid_transform(
                np.asarray(payload["map_T_object"], dtype=np.float64),
                "map_T_object",
            )
        elif (
            payload.get("reference_frame_id") == "map"
            and payload.get("reference_T_object") is not None
        ):
            map_T_object = validate_rigid_transform(
                np.asarray(payload["reference_T_object"], dtype=np.float64),
                "reference_T_object",
            )
        else:
            raise ValueError(
                "camera-only FoundationPose estimate rejected: map_T_object is unavailable"
            )
        metadata = {
            "schema_version": payload.get("schema_version"),
            "estimate_seq": payload.get("estimate_seq"),
            "source_frame_seq": payload.get("source_frame_seq"),
            "estimate_finished_ns": payload.get("finished_ns"),
            "tracking_state": "TRACKING",
            "asset_id": payload.get("asset_id"),
            "transform_rule": "sim_T_map_x_foundationpose_map_T_object",
        }
        return object_id, calibration.sim_T_map @ map_T_object, metadata

    raise ValueError(
        f"unsupported object estimate schema: {payload.get('schema_version')!r}"
    )


__all__ = ["object_estimate_in_sim", "pose_matrix"]
