"""Explicit live-session contract for navigation-map-authoritative twins."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .frame_conventions import validate_rigid_transform


LIVE_MAP_SESSION_SCHEMA_VERSION = "dream/live-map-session/v1"


def _frame_id(value: Any, name: str) -> str:
    result = str(value or "").strip().lstrip("/")
    if not result or any(character.isspace() for character in result):
        raise ValueError(f"{name} must be a non-empty ROS frame identifier")
    return result


@dataclass(frozen=True)
class LiveMapSessionContract:
    """Coordinate and timestamp policy shared by mapping, pose and simulator.

    The simulator is created from the live map, so its world frame is the map
    frame by construction.  This is a frame contract, not a surveyed landmark
    calibration and must never be used to align a pre-existing simulator world.
    """

    session_id: str
    map_frame_id: str
    base_frame_id: str
    navigation_pose_topic: str
    maximum_rgb_pose_delta_ms: float
    created_at_ns: int
    source: str
    timestamp_policy: str = "nearest_header_stamp_fail_closed"
    articulation_root_frame_id: str = ""
    base_T_articulation_root: np.ndarray = field(
        default_factory=lambda: np.eye(4, dtype=np.float64)
    )
    sim_frame_id: str = "sim"
    sim_alignment_policy: str = "identity_by_construction"
    sim_T_map: np.ndarray = field(
        default_factory=lambda: np.eye(4, dtype=np.float64)
    )
    schema_version: str = LIVE_MAP_SESSION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != LIVE_MAP_SESSION_SCHEMA_VERSION:
            raise ValueError(f"unsupported live-map session schema: {self.schema_version}")
        if not str(self.session_id).strip():
            raise ValueError("session_id must be non-empty")
        object.__setattr__(self, "map_frame_id", _frame_id(self.map_frame_id, "map_frame_id"))
        object.__setattr__(self, "base_frame_id", _frame_id(self.base_frame_id, "base_frame_id"))
        root_frame = self.articulation_root_frame_id or self.base_frame_id
        object.__setattr__(
            self,
            "articulation_root_frame_id",
            _frame_id(root_frame, "articulation_root_frame_id"),
        )
        object.__setattr__(self, "sim_frame_id", _frame_id(self.sim_frame_id, "sim_frame_id"))
        if self.map_frame_id == self.base_frame_id:
            raise ValueError("map and base frames must differ")
        if not str(self.navigation_pose_topic).startswith("/"):
            raise ValueError("navigation_pose_topic must be an absolute ROS topic")
        delta = float(self.maximum_rgb_pose_delta_ms)
        if not math.isfinite(delta) or not 1.0 <= delta <= 500.0:
            raise ValueError("maximum_rgb_pose_delta_ms must remain within [1, 500]")
        object.__setattr__(self, "maximum_rgb_pose_delta_ms", delta)
        if int(self.created_at_ns) <= 0:
            raise ValueError("created_at_ns must be positive")
        if not str(self.source).strip():
            raise ValueError("source must be non-empty")
        if self.timestamp_policy not in {
            "nearest_header_stamp_fail_closed",
            "nearest_host_receive_time_fail_closed",
        }:
            raise ValueError("unsupported live-map timestamp_policy")
        if self.sim_alignment_policy != "identity_by_construction":
            raise ValueError("live map sessions require identity_by_construction")
        transform = validate_rigid_transform(self.sim_T_map, "sim_T_map")
        if not np.allclose(transform, np.eye(4), atol=1.0e-9):
            raise ValueError("identity_by_construction requires sim_T_map=I")
        object.__setattr__(self, "sim_T_map", transform)
        object.__setattr__(
            self,
            "base_T_articulation_root",
            validate_rigid_transform(
                self.base_T_articulation_root, "base_T_articulation_root"
            ),
        )

    def map_T_articulation_root(self, map_T_base: np.ndarray) -> np.ndarray:
        """Convert the navigation base pose to the simulator articulation root."""

        base_pose = validate_rigid_transform(map_T_base, "map_T_base")
        return validate_rigid_transform(
            base_pose @ self.base_T_articulation_root,
            "map_T_articulation_root",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "session_id": self.session_id,
            "map_frame_id": self.map_frame_id,
            "base_frame_id": self.base_frame_id,
            "articulation_root_frame_id": self.articulation_root_frame_id,
            "base_T_articulation_root": self.base_T_articulation_root.astype(float).tolist(),
            "navigation_pose_topic": self.navigation_pose_topic,
            "navigation_pose_message_type": "nav_msgs/msg/Odometry",
            "timestamp_policy": self.timestamp_policy,
            "maximum_rgb_pose_delta_ms": self.maximum_rgb_pose_delta_ms,
            "sim_frame_id": self.sim_frame_id,
            "sim_alignment_policy": self.sim_alignment_policy,
            "sim_T_map": self.sim_T_map.astype(float).tolist(),
            "created_at_ns": int(self.created_at_ns),
            "source": self.source,
            "readiness": "declared_runtime_contract",
            "units": "metres",
            "scale": 1.0,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "LiveMapSessionContract":
        return cls(
            schema_version=str(value.get("schema_version", LIVE_MAP_SESSION_SCHEMA_VERSION)),
            session_id=str(value["session_id"]),
            map_frame_id=str(value["map_frame_id"]),
            base_frame_id=str(value["base_frame_id"]),
            articulation_root_frame_id=str(
                value.get("articulation_root_frame_id") or value["base_frame_id"]
            ),
            base_T_articulation_root=np.asarray(
                value.get("base_T_articulation_root", np.eye(4)), dtype=np.float64
            ),
            navigation_pose_topic=str(value["navigation_pose_topic"]),
            maximum_rgb_pose_delta_ms=float(value["maximum_rgb_pose_delta_ms"]),
            sim_frame_id=str(value.get("sim_frame_id", "sim")),
            sim_alignment_policy=str(value["sim_alignment_policy"]),
            sim_T_map=np.asarray(value["sim_T_map"], dtype=np.float64),
            created_at_ns=int(value["created_at_ns"]),
            source=str(value["source"]),
            timestamp_policy=str(
                value.get(
                    "timestamp_policy",
                    "nearest_header_stamp_fail_closed",
                )
            ),
        )

    @classmethod
    def load(cls, path: str | Path) -> "LiveMapSessionContract":
        payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("live-map session root must be an object")
        return cls.from_dict(payload)


__all__ = ["LIVE_MAP_SESSION_SCHEMA_VERSION", "LiveMapSessionContract"]
