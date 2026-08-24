"""Validated rigid alignment from a robot reference frame into DREAM map."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .frame_conventions import validate_rigid_transform


MAP_REFERENCE_ALIGNMENT_SCHEMA_VERSION = "dream/map-reference-alignment/v1"


def normalized_frame_id(value: Any) -> str:
    """Normalize the optional leading slash used by ROS frame identifiers."""

    result = str(value or "").strip().lstrip("/")
    if not result or any(character.isspace() for character in result):
        raise ValueError(f"invalid frame identifier: {value!r}")
    return result


@dataclass(frozen=True)
class MapReferenceAlignment:
    alignment_id: str
    reference_frame_id: str
    map_T_reference: np.ndarray
    created_at_ns: int
    method: str
    source: str
    readiness: str = "surveyed"
    schema_version: str = MAP_REFERENCE_ALIGNMENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MAP_REFERENCE_ALIGNMENT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported map-reference alignment schema: {self.schema_version}"
            )
        if not str(self.alignment_id).strip():
            raise ValueError("alignment_id must be non-empty")
        object.__setattr__(
            self, "reference_frame_id", normalized_frame_id(self.reference_frame_id)
        )
        if self.reference_frame_id == "map":
            raise ValueError("reference_frame_id must differ from map")
        object.__setattr__(
            self,
            "map_T_reference",
            validate_rigid_transform(self.map_T_reference, "map_T_reference"),
        )
        if int(self.created_at_ns) < 0:
            raise ValueError("created_at_ns must be non-negative")
        if not str(self.method).strip() or not str(self.source).strip():
            raise ValueError("method and source must be non-empty")
        if self.readiness not in {"surveyed", "diagnostic_fixture"}:
            raise ValueError(
                "map-reference readiness must be surveyed or diagnostic_fixture"
            )

    def map_pose(self, reference_frame_id: str, reference_T_value: Any) -> np.ndarray:
        observed = normalized_frame_id(reference_frame_id)
        if observed != self.reference_frame_id:
            raise ValueError(
                f"alignment expects reference frame {self.reference_frame_id!r}, "
                f"received {observed!r}"
            )
        reference_pose = validate_rigid_transform(
            np.asarray(reference_T_value, dtype=np.float64), "reference_T_value"
        )
        return validate_rigid_transform(
            self.map_T_reference @ reference_pose, "map_T_value"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "alignment_id": self.alignment_id,
            "reference_frame_id": self.reference_frame_id,
            "map_T_reference": self.map_T_reference.astype(float).tolist(),
            "created_at_ns": int(self.created_at_ns),
            "method": self.method,
            "source": self.source,
            "readiness": self.readiness,
            "scale": 1.0,
            "units": "metres",
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "MapReferenceAlignment":
        scale = float(value.get("scale", 1.0))
        if not math.isfinite(scale) or scale != 1.0:
            raise ValueError("map-reference alignment must be rigid with scale 1")
        return cls(
            schema_version=str(
                value.get(
                    "schema_version", MAP_REFERENCE_ALIGNMENT_SCHEMA_VERSION
                )
            ),
            alignment_id=str(value["alignment_id"]),
            reference_frame_id=str(value["reference_frame_id"]),
            map_T_reference=np.asarray(value["map_T_reference"], dtype=np.float64),
            created_at_ns=int(value["created_at_ns"]),
            method=str(value["method"]),
            source=str(value["source"]),
            readiness=str(value["readiness"]),
        )

    @classmethod
    def load(cls, path: Path) -> "MapReferenceAlignment":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("map-reference alignment root must be an object")
        return cls.from_dict(payload)


def map_pose_from_reference(
    reference_frame_id: str,
    reference_T_value: Any,
    alignment: MapReferenceAlignment | None,
) -> tuple[np.ndarray, str]:
    """Resolve a map pose while refusing implicit odom/world relabelling."""

    frame_id = normalized_frame_id(reference_frame_id)
    reference_pose = validate_rigid_transform(
        np.asarray(reference_T_value, dtype=np.float64), "reference_T_value"
    )
    if frame_id == "map":
        return reference_pose, "map_direct"
    if alignment is None:
        raise ValueError(
            f"reference pose is in {frame_id!r}; a surveyed map_T_{frame_id} "
            "alignment is required"
        )
    return alignment.map_pose(frame_id, reference_pose), (
        f"map_T_{alignment.reference_frame_id}_x_"
        f"{alignment.reference_frame_id}_T_value"
    )


__all__ = [
    "MAP_REFERENCE_ALIGNMENT_SCHEMA_VERSION",
    "MapReferenceAlignment",
    "map_pose_from_reference",
    "normalized_frame_id",
]
