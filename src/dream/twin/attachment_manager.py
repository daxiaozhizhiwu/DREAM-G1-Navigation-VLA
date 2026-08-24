"""Kinematic ATTACH/CARRIED/DETACH lifecycle for temporarily occluded objects."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .frame_conventions import (
    invert_transform,
    pose_components,
    pose_matrix,
    validate_rigid_transform,
)
from .schemas import ObjectTwinState, TrackingState, TwinEvent, TwinEventType


G1_FK_SCHEMA_VERSION = "dream/g1-fk/v1"


@dataclass(frozen=True)
class G1HandPoseSnapshot:
    state_seq: int
    applied_ns: int
    source: str
    map_T_left_hand: np.ndarray
    map_T_right_hand: np.ndarray
    left_link_name: str
    right_link_name: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "map_T_left_hand",
            validate_rigid_transform(self.map_T_left_hand, "map_T_left_hand"),
        )
        object.__setattr__(
            self,
            "map_T_right_hand",
            validate_rigid_transform(self.map_T_right_hand, "map_T_right_hand"),
        )

    def resolve(self, attachment_link: str) -> tuple[str, np.ndarray]:
        normalized = attachment_link.lower()
        if attachment_link == self.left_link_name or "left" in normalized:
            return self.left_link_name, self.map_T_left_hand.copy()
        if attachment_link == self.right_link_name or "right" in normalized:
            return self.right_link_name, self.map_T_right_hand.copy()
        raise ValueError(f"attachment link does not identify a G1 hand: {attachment_link!r}")


def g1_fk_hand_poses(
    payload: dict[str, Any], sim_T_map: np.ndarray
) -> G1HandPoseSnapshot:
    """Convert verified OmniGibson G1 FK from sim coordinates into map coordinates."""

    if payload.get("schema_version") != G1_FK_SCHEMA_VERSION:
        raise ValueError("unsupported G1 FK schema")
    map_T_sim = invert_transform(sim_T_map, "sim_T_map")
    diagnostic_z = float(payload.get("diagnostic_root_z_offset_m", 0.0))

    def hand(name: str) -> tuple[str, np.ndarray]:
        value = payload.get(name)
        if not isinstance(value, dict):
            raise ValueError(f"G1 FK payload has no {name}")
        link_name = str(value.get("link_name") or "")
        if not link_name:
            raise ValueError(f"G1 FK {name} has no link_name")
        sim_T_hand = pose_matrix(value["position_m"], value["quaternion_xyzw"])
        # The mirror's diagnostic floor correction is a sim-frame visual
        # translation applied after sim_T_map. It must not leak into map FK.
        sim_T_hand[2, 3] -= diagnostic_z
        return link_name, validate_rigid_transform(map_T_sim @ sim_T_hand, f"map_T_{name}")

    left_link, map_T_left = hand("left_hand")
    right_link, map_T_right = hand("right_hand")
    return G1HandPoseSnapshot(
        state_seq=int(payload["state_seq"]),
        applied_ns=int(payload["applied_ns"]),
        source=str(payload.get("source") or "unspecified"),
        map_T_left_hand=map_T_left,
        map_T_right_hand=map_T_right,
        left_link_name=left_link,
        right_link_name=right_link,
    )


@dataclass(frozen=True)
class AttachmentRecord:
    object_id: str
    attachment_link: str
    previous_parent_id: str | None
    hand_T_object: np.ndarray
    template_state: ObjectTwinState
    attached_stamp_ns: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "hand_T_object",
            validate_rigid_transform(self.hand_T_object, "hand_T_object"),
        )


class AttachmentManager:
    def __init__(self) -> None:
        self._records: dict[str, AttachmentRecord] = {}

    def is_attached(self, object_id: str) -> bool:
        return object_id in self._records

    def attach(
        self,
        state: ObjectTwinState,
        *,
        map_T_hand: np.ndarray,
        attachment_link: str,
        event_seq: int,
        event_stamp_ns: int,
    ) -> tuple[TwinEvent, ObjectTwinState]:
        if self.is_attached(state.object_id):
            raise ValueError(f"object {state.object_id} is already attached")
        map_T_hand = validate_rigid_transform(map_T_hand, "map_T_hand")
        map_T_object = pose_matrix(state.position_m, state.quaternion_xyzw)
        hand_T_object = invert_transform(map_T_hand, "map_T_hand") @ map_T_object
        hand_T_object = validate_rigid_transform(hand_T_object, "hand_T_object")
        record = AttachmentRecord(
            object_id=state.object_id,
            attachment_link=attachment_link,
            previous_parent_id=state.parent_id,
            hand_T_object=hand_T_object,
            template_state=state,
            attached_stamp_ns=int(event_stamp_ns),
        )
        self._records[state.object_id] = record
        attached_state = self._state_from_hand(
            record,
            map_T_hand=map_T_hand,
            seq=state.seq + 1,
            stamp_ns=event_stamp_ns,
            tracking_state=TrackingState.ATTACHED,
        )
        event = TwinEvent(
            event_id=f"evt_{event_seq:08d}",
            seq=event_seq,
            stamp_ns=event_stamp_ns,
            type=TwinEventType.ATTACH,
            object_id=state.object_id,
            state_delta={
                "previous_parent_id": state.parent_id,
                "parent_id": attachment_link,
                "attachment_link": attachment_link,
                "hand_T_object": hand_T_object.astype(float).tolist(),
                "current_object": attached_state.to_dict(),
                "source": "confirmed_grasp_kinematics",
            },
        )
        return event, attached_state

    def update_from_hand(
        self,
        object_id: str,
        *,
        map_T_hand: np.ndarray,
        seq: int,
        stamp_ns: int,
    ) -> ObjectTwinState:
        try:
            record = self._records[object_id]
        except KeyError as exc:
            raise KeyError(f"object {object_id} is not attached") from exc
        return self._state_from_hand(
            record,
            map_T_hand=map_T_hand,
            seq=seq,
            stamp_ns=stamp_ns,
            tracking_state=TrackingState.CARRIED,
        )

    def detach(
        self,
        object_id: str,
        *,
        map_T_hand: np.ndarray,
        seq: int,
        event_seq: int,
        stamp_ns: int,
        provisional_parent_id: str | None = None,
        release_reason: str = "confirmed_release",
    ) -> tuple[TwinEvent, ObjectTwinState]:
        try:
            record = self._records.pop(object_id)
        except KeyError as exc:
            raise KeyError(f"object {object_id} is not attached") from exc
        released = self._state_from_hand(
            record,
            map_T_hand=map_T_hand,
            seq=seq,
            stamp_ns=stamp_ns,
            tracking_state=TrackingState.RELEASE_PENDING,
            parent_id=provisional_parent_id,
            attachment_link=None,
        )
        event = TwinEvent(
            event_id=f"evt_{event_seq:08d}",
            seq=event_seq,
            stamp_ns=stamp_ns,
            type=TwinEventType.DETACH,
            object_id=object_id,
            state_delta={
                "previous_parent_id": record.attachment_link,
                "parent_id": provisional_parent_id,
                "attachment_link": None,
                "current_object": released.to_dict(),
                "release_pose_source": "hand_kinematics_provisional",
                "release_reason": release_reason,
                "requires_visual_relocalization": True,
            },
        )
        return event, released

    def _state_from_hand(
        self,
        record: AttachmentRecord,
        *,
        map_T_hand: np.ndarray,
        seq: int,
        stamp_ns: int,
        tracking_state: TrackingState,
        parent_id: str | None | object = ...,
        attachment_link: str | None | object = ...,
    ) -> ObjectTwinState:
        map_T_hand = validate_rigid_transform(map_T_hand, "map_T_hand")
        map_T_object = validate_rigid_transform(
            map_T_hand @ record.hand_T_object, "map_T_object"
        )
        position, quaternion = pose_components(map_T_object)
        template = record.template_state
        resolved_parent = record.attachment_link if parent_id is ... else parent_id
        resolved_link = record.attachment_link if attachment_link is ... else attachment_link
        return ObjectTwinState(
            seq=seq,
            stamp_ns=stamp_ns,
            frame_id="map",
            object_id=template.object_id,
            semantic_class=template.semantic_class,
            asset_id=template.asset_id,
            position_m=position,  # type: ignore[arg-type]
            quaternion_xyzw=quaternion,  # type: ignore[arg-type]
            covariance_6x6=template.covariance_6x6,
            tracking_state=tracking_state,
            quality=template.quality,
            visible_ratio=0.0,
            source="hand_kinematics_attachment",
            parent_id=resolved_parent,  # type: ignore[arg-type]
            attachment_link=resolved_link,  # type: ignore[arg-type]
            symmetry_equivalence=template.symmetry_equivalence,
        )

    def snapshot(self) -> dict[str, Any]:
        return {
            object_id: {
                "attachment_link": record.attachment_link,
                "previous_parent_id": record.previous_parent_id,
                "hand_T_object": record.hand_T_object.astype(float).tolist(),
                "attached_stamp_ns": record.attached_stamp_ns,
            }
            for object_id, record in sorted(self._records.items())
        }


__all__ = [
    "AttachmentManager",
    "AttachmentRecord",
    "G1HandPoseSnapshot",
    "g1_fk_hand_poses",
]
