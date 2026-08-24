"""Versioned, dependency-light contracts for object-level digital twins."""

from __future__ import annotations

import json
import math
import numbers
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence


OBJECT_TWIN_SCHEMA_VERSION = "1.0"
TWIN_EVENT_SCHEMA_VERSION = "1.0"
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


class TrackingState(str, Enum):
    UNSEEN = "UNSEEN"
    DETECTED = "DETECTED"
    INITIALIZING = "INITIALIZING"
    TRACKING = "TRACKING"
    OCCLUDED = "OCCLUDED"
    LOST = "LOST"
    GRASP_CANDIDATE = "GRASP_CANDIDATE"
    ATTACHED = "ATTACHED"
    CARRIED = "CARRIED"
    RELEASE_PENDING = "RELEASE_PENDING"
    PLACED = "PLACED"


class TwinEventType(str, Enum):
    SPAWN = "SPAWN"
    ADD = "ADD"
    POSE_UPDATE = "POSE_UPDATE"
    MOVE = "MOVE"
    REPARENT = "REPARENT"
    ATTACH = "ATTACH"
    DETACH = "DETACH"
    OCCLUDED = "OCCLUDED"
    LOST = "LOST"
    REMOVE = "REMOVE"
    RETIRE = "RETIRE"


def _safe_id(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string identifier")
    result = value
    if not _SAFE_ID.fullmatch(result):
        raise ValueError(f"{name} must be a safe non-empty identifier")
    return result


def _finite_tuple(value: Sequence[float], length: int, name: str) -> tuple[float, ...]:
    try:
        result = tuple(float(component) for component in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain exactly {length} finite values") from exc
    if len(result) != length or not all(math.isfinite(component) for component in result):
        raise ValueError(f"{name} must contain exactly {length} finite values")
    return result


def normalized_quaternion_xyzw(value: Sequence[float]) -> tuple[float, float, float, float]:
    quaternion = _finite_tuple(value, 4, "quaternion_xyzw")
    norm = math.sqrt(sum(component * component for component in quaternion))
    if norm < 1.0e-12:
        raise ValueError("quaternion_xyzw must have non-zero norm")
    if not 0.99 <= norm <= 1.01:
        raise ValueError("quaternion_xyzw must be normalized within one percent")
    return tuple(component / norm for component in quaternion)  # type: ignore[return-value]


@dataclass(frozen=True)
class ObjectTwinState:
    """Frozen minimum object-state contract from the 2026-08-04 handoff.

    The serialized v1 form is flat. ``from_dict`` also accepts the nested
    ``pose`` form present in the longer design document so recorded prototypes
    remain readable without creating a second schema.
    """

    seq: int
    stamp_ns: int
    frame_id: str
    object_id: str
    semantic_class: str
    asset_id: str
    position_m: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]
    covariance_6x6: tuple[float, ...]
    tracking_state: TrackingState
    quality: float
    visible_ratio: float
    source: str
    parent_id: str | None = None
    attachment_link: str | None = None
    schema_version: str = OBJECT_TWIN_SCHEMA_VERSION
    linear_velocity_mps: tuple[float, float, float] | None = None
    angular_velocity_rps: tuple[float, float, float] | None = None
    symmetry_equivalence: str | None = None

    def __post_init__(self) -> None:
        if self.schema_version != OBJECT_TWIN_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported ObjectTwinState schema_version: {self.schema_version}"
            )
        if isinstance(self.seq, bool) or not isinstance(self.seq, numbers.Integral) or int(self.seq) < 0:
            raise ValueError("seq must be a non-negative integer")
        if (
            isinstance(self.stamp_ns, bool)
            or not isinstance(self.stamp_ns, numbers.Integral)
            or int(self.stamp_ns) < 0
        ):
            raise ValueError("stamp_ns must be a non-negative integer")
        object.__setattr__(self, "seq", int(self.seq))
        object.__setattr__(self, "stamp_ns", int(self.stamp_ns))
        object.__setattr__(self, "frame_id", _safe_id(self.frame_id, "frame_id"))
        object.__setattr__(self, "object_id", _safe_id(self.object_id, "object_id"))
        object.__setattr__(
            self,
            "semantic_class",
            _safe_id(self.semantic_class, "semantic_class"),
        )
        object.__setattr__(self, "asset_id", _safe_id(self.asset_id, "asset_id"))
        object.__setattr__(
            self,
            "position_m",
            _finite_tuple(self.position_m, 3, "position_m"),
        )
        object.__setattr__(
            self,
            "quaternion_xyzw",
            normalized_quaternion_xyzw(self.quaternion_xyzw),
        )
        covariance = _finite_tuple(self.covariance_6x6, 36, "covariance_6x6")
        for index in (0, 7, 14, 21, 28, 35):
            if covariance[index] < 0.0:
                raise ValueError("covariance_6x6 diagonal entries must be non-negative")
        object.__setattr__(self, "covariance_6x6", covariance)
        try:
            state = TrackingState(self.tracking_state)
        except ValueError as exc:
            raise ValueError(f"unsupported tracking_state: {self.tracking_state}") from exc
        object.__setattr__(self, "tracking_state", state)
        for name in ("quality", "visible_ratio"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and within [0, 1]")
            object.__setattr__(self, name, value)
        object.__setattr__(self, "source", _safe_id(self.source, "source"))
        if self.parent_id is not None:
            object.__setattr__(self, "parent_id", _safe_id(self.parent_id, "parent_id"))
        if self.attachment_link is not None:
            object.__setattr__(
                self,
                "attachment_link",
                _safe_id(self.attachment_link, "attachment_link"),
            )
        for name in ("linear_velocity_mps", "angular_velocity_rps"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _finite_tuple(value, 3, name))
        if self.symmetry_equivalence is not None:
            object.__setattr__(
                self,
                "symmetry_equivalence",
                _safe_id(self.symmetry_equivalence, "symmetry_equivalence"),
            )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "schema_version": self.schema_version,
            "seq": self.seq,
            "stamp_ns": self.stamp_ns,
            "frame_id": self.frame_id,
            "object_id": self.object_id,
            "semantic_class": self.semantic_class,
            "asset_id": self.asset_id,
            "position_m": list(self.position_m),
            "quaternion_xyzw": list(self.quaternion_xyzw),
            "covariance_6x6": list(self.covariance_6x6),
            "tracking_state": self.tracking_state.value,
            "quality": self.quality,
            "visible_ratio": self.visible_ratio,
            "source": self.source,
            "parent_id": self.parent_id,
            "attachment_link": self.attachment_link,
        }
        if self.linear_velocity_mps is not None:
            result["linear_velocity_mps"] = list(self.linear_velocity_mps)
        if self.angular_velocity_rps is not None:
            result["angular_velocity_rps"] = list(self.angular_velocity_rps)
        if self.symmetry_equivalence is not None:
            result["symmetry_equivalence"] = self.symmetry_equivalence
        return result

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ObjectTwinState":
        pose = value.get("pose")
        pose_mapping = pose if isinstance(pose, Mapping) else {}
        twist = value.get("twist")
        twist_mapping = twist if isinstance(twist, Mapping) else {}
        return cls(
            schema_version=str(value.get("schema_version", OBJECT_TWIN_SCHEMA_VERSION)),
            seq=value["seq"],
            stamp_ns=value["stamp_ns"],
            frame_id=value["frame_id"],
            object_id=value["object_id"],
            semantic_class=value["semantic_class"],
            asset_id=value["asset_id"],
            position_m=value.get("position_m", pose_mapping.get("position_m")),
            quaternion_xyzw=value.get(
                "quaternion_xyzw", pose_mapping.get("quaternion_xyzw")
            ),
            covariance_6x6=value.get(
                "covariance_6x6", pose_mapping.get("covariance_6x6")
            ),
            tracking_state=value["tracking_state"],
            quality=value["quality"],
            visible_ratio=value["visible_ratio"],
            source=value["source"],
            parent_id=value.get("parent_id"),
            attachment_link=value.get("attachment_link"),
            linear_velocity_mps=value.get(
                "linear_velocity_mps", twist_mapping.get("linear_mps")
            ),
            angular_velocity_rps=value.get(
                "angular_velocity_rps", twist_mapping.get("angular_rps")
            ),
            symmetry_equivalence=value.get("symmetry_equivalence"),
        )


@dataclass(frozen=True)
class TwinEvent:
    event_id: str
    seq: int
    stamp_ns: int
    type: TwinEventType
    object_id: str
    state_delta: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = TWIN_EVENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != TWIN_EVENT_SCHEMA_VERSION:
            raise ValueError(f"unsupported TwinEvent schema_version: {self.schema_version}")
        object.__setattr__(self, "event_id", _safe_id(self.event_id, "event_id"))
        object.__setattr__(self, "object_id", _safe_id(self.object_id, "object_id"))
        if isinstance(self.seq, bool) or not isinstance(self.seq, numbers.Integral) or int(self.seq) < 0:
            raise ValueError("event seq must be a non-negative integer")
        if (
            isinstance(self.stamp_ns, bool)
            or not isinstance(self.stamp_ns, numbers.Integral)
            or int(self.stamp_ns) < 0
        ):
            raise ValueError("event stamp_ns must be a non-negative integer")
        object.__setattr__(self, "seq", int(self.seq))
        object.__setattr__(self, "stamp_ns", int(self.stamp_ns))
        object.__setattr__(self, "type", TwinEventType(self.type))
        if not isinstance(self.state_delta, Mapping):
            raise ValueError("state_delta must be a mapping")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "event_id": self.event_id,
            "seq": self.seq,
            "stamp_ns": self.stamp_ns,
            "type": self.type.value,
            "object_id": self.object_id,
            "state_delta": dict(self.state_delta),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TwinEvent":
        return cls(
            schema_version=str(value.get("schema_version", TWIN_EVENT_SCHEMA_VERSION)),
            event_id=value["event_id"],
            seq=value["seq"],
            stamp_ns=value["stamp_ns"],
            type=TwinEventType(value["type"]),
            object_id=value["object_id"],
            state_delta=value.get("state_delta", {}),
        )


class ObjectStateSequenceGate:
    """Reject stale or duplicate states independently for every object ID."""

    def __init__(self) -> None:
        self._latest: dict[str, int] = {}

    def accept(self, state: ObjectTwinState) -> bool:
        previous = self._latest.get(state.object_id)
        if previous is not None and state.seq <= previous:
            return False
        self._latest[state.object_id] = state.seq
        return True

    def latest_seq(self, object_id: str) -> int | None:
        return self._latest.get(object_id)


__all__ = [
    "OBJECT_TWIN_SCHEMA_VERSION",
    "TWIN_EVENT_SCHEMA_VERSION",
    "ObjectStateSequenceGate",
    "ObjectTwinState",
    "TrackingState",
    "TwinEvent",
    "TwinEventType",
    "normalized_quaternion_xyzw",
]
