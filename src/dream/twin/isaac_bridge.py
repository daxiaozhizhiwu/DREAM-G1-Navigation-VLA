"""Simulator-neutral preparation of Isaac/OmniGibson mirror commands."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from .asset_registry import AssetRecord
from .frame_conventions import pose_components, pose_matrix, sim_from_asset
from .schemas import ObjectStateSequenceGate, ObjectTwinState


ISAAC_COMMAND_SCHEMA_VERSION = "dream/isaac-twin-command/v1"
_PRIM_COMPONENT = re.compile(r"[^A-Za-z0-9_]+")


def object_prim_path(object_id: str) -> str:
    component = _PRIM_COMPONENT.sub("_", object_id).strip("_")
    if not component:
        raise ValueError("object_id cannot form a valid USD Prim component")
    if component[0].isdigit():
        component = f"obj_{component}"
    return f"/World/PBDObjects/{component}"


@dataclass(frozen=True)
class IsaacTwinCommand:
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return dict(self.payload)


class IsaacTwinBridgeDryRun:
    """Validate and transform states without claiming a running simulator."""

    def __init__(self, sim_T_map: np.ndarray) -> None:
        self.sim_T_map = np.asarray(sim_T_map, dtype=np.float64)
        self._gate = ObjectStateSequenceGate()

    def prepare(
        self, state: ObjectTwinState, asset: AssetRecord
    ) -> IsaacTwinCommand | None:
        if state.asset_id != asset.asset_id:
            raise ValueError(
                f"state asset_id {state.asset_id} does not match {asset.asset_id}"
            )
        if not self._gate.accept(state):
            return None
        map_T_object = pose_matrix(state.position_m, state.quaternion_xyzw)
        sim_T_asset = sim_from_asset(
            self.sim_T_map, map_T_object, asset.object_T_asset
        )
        position, quaternion = pose_components(sim_T_asset)
        payload = {
            "schema_version": ISAAC_COMMAND_SCHEMA_VERSION,
            "action": "POSE_UPDATE",
            "mode": "mirror_kinematic",
            "object_id": state.object_id,
            "asset_id": state.asset_id,
            "prim_path": object_prim_path(state.object_id),
            "source_seq": state.seq,
            "source_stamp_ns": state.stamp_ns,
            "position_m": list(position),
            "quaternion_xyzw": list(quaternion),
            "kinematic": True,
            "asset_readiness": asset.readiness,
            "tracking_state": state.tracking_state.value,
            "perception_authoritative": True,
        }
        return IsaacTwinCommand(payload)


__all__ = [
    "ISAAC_COMMAND_SCHEMA_VERSION",
    "IsaacTwinBridgeDryRun",
    "IsaacTwinCommand",
    "object_prim_path",
]
