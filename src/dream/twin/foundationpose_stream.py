"""Validated boundary for deployment FoundationPose measurements."""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from .asset_registry import AssetRecord
from .frame_conventions import map_from_object_direct, pose_components, validate_rigid_transform
from .schemas import ObjectStateSequenceGate, ObjectTwinState, TrackingState


FOUNDATIONPOSE_MEASUREMENT_SCHEMA_VERSION = "dream/foundationpose-measurement/v1"
_DEPLOYMENT_SOURCES = {
    "foundationpose_ngc",
    "isaac_ros_foundationpose",
    "foundationpose_tensorrt_deployment",
}
_ALLOWED_STATES = {
    TrackingState.INITIALIZING,
    TrackingState.TRACKING,
    TrackingState.OCCLUDED,
    TrackingState.LOST,
}


def validate_disjoint_instance_masks(
    masks_by_object_id: Mapping[str, np.ndarray], *, maximum_overlap_iou: float = 0.02
) -> dict[str, float]:
    """Reject duplicated/overlapping first-frame masks for identical instances."""

    if not 0.0 <= maximum_overlap_iou < 1.0:
        raise ValueError("maximum_overlap_iou must be in [0, 1)")
    normalized: dict[str, np.ndarray] = {}
    shape: tuple[int, ...] | None = None
    for object_id, value in masks_by_object_id.items():
        mask = np.asarray(value, dtype=bool)
        if mask.ndim != 2 or not np.any(mask):
            raise ValueError(f"instance mask for {object_id!r} must be a non-empty 2D mask")
        if shape is None:
            shape = mask.shape
        elif mask.shape != shape:
            raise ValueError("all first-frame instance masks must have the same shape")
        normalized[str(object_id)] = mask
    pairwise_iou: dict[str, float] = {}
    object_ids = sorted(normalized)
    for left_index, left_id in enumerate(object_ids):
        for right_id in object_ids[left_index + 1 :]:
            left = normalized[left_id]
            right = normalized[right_id]
            intersection = int(np.count_nonzero(left & right))
            union = int(np.count_nonzero(left | right))
            iou = 0.0 if union == 0 else intersection / union
            pairwise_iou[f"{left_id}|{right_id}"] = iou
            if iou > maximum_overlap_iou:
                raise ValueError(
                    f"first-frame masks {left_id!r}/{right_id!r} overlap at IoU "
                    f"{iou:.4f} > {maximum_overlap_iou:.4f}"
                )
    return pairwise_iou


@dataclass(frozen=True)
class FoundationPoseMeasurement:
    seq: int
    obs_id: int
    stamp_ns: int
    object_id: str
    asset_id: str
    camera_T_object: np.ndarray
    quality: float
    visible_ratio: float
    tracking_state: TrackingState
    covariance_6x6: tuple[float, ...]
    source: str
    map_T_camera: np.ndarray | None = None
    inference_started_ns: int | None = None
    inference_finished_ns: int | None = None
    schema_version: str = FOUNDATIONPOSE_MEASUREMENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FOUNDATIONPOSE_MEASUREMENT_SCHEMA_VERSION:
            raise ValueError(f"unsupported FoundationPose schema: {self.schema_version}")
        for name in ("seq", "obs_id", "stamp_ns"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
            object.__setattr__(self, name, int(value))
        if not self.object_id or not self.asset_id:
            raise ValueError("object_id and asset_id must be non-empty")
        object.__setattr__(
            self,
            "camera_T_object",
            validate_rigid_transform(self.camera_T_object, "camera_T_object"),
        )
        if self.map_T_camera is not None:
            object.__setattr__(
                self,
                "map_T_camera",
                validate_rigid_transform(self.map_T_camera, "map_T_camera"),
            )
        for name in ("quality", "visible_ratio"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and within [0, 1]")
            object.__setattr__(self, name, value)
        state = TrackingState(self.tracking_state)
        if state not in _ALLOWED_STATES:
            raise ValueError(f"unsupported FoundationPose tracking state: {state.value}")
        object.__setattr__(self, "tracking_state", state)
        covariance = tuple(float(value) for value in self.covariance_6x6)
        if len(covariance) != 36 or not all(math.isfinite(value) for value in covariance):
            raise ValueError("covariance_6x6 must contain 36 finite values")
        if any(covariance[index] < 0.0 for index in (0, 7, 14, 21, 28, 35)):
            raise ValueError("covariance diagonal entries must be non-negative")
        object.__setattr__(self, "covariance_6x6", covariance)
        if self.source not in _DEPLOYMENT_SOURCES:
            raise ValueError(
                "FoundationPose source must identify an approved deployment runtime"
            )
        for name in ("inference_started_ns", "inference_finished_ns"):
            value = getattr(self, name)
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 0:
                    raise ValueError(f"{name} must be null or a non-negative integer")
                object.__setattr__(self, name, int(value))
        if (
            self.inference_started_ns is not None
            and self.inference_finished_ns is not None
            and self.inference_finished_ns < self.inference_started_ns
        ):
            raise ValueError("inference_finished_ns precedes inference_started_ns")

    def to_dict(self) -> dict[str, Any]:
        result = {
            "schema_version": self.schema_version,
            "seq": self.seq,
            "obs_id": self.obs_id,
            "stamp_ns": self.stamp_ns,
            "object_id": self.object_id,
            "asset_id": self.asset_id,
            "camera_T_object": self.camera_T_object.astype(float).tolist(),
            "quality": self.quality,
            "visible_ratio": self.visible_ratio,
            "tracking_state": self.tracking_state.value,
            "covariance_6x6": list(self.covariance_6x6),
            "source": self.source,
            "inference_started_ns": self.inference_started_ns,
            "inference_finished_ns": self.inference_finished_ns,
        }
        if self.map_T_camera is not None:
            result["map_T_camera"] = self.map_T_camera.astype(float).tolist()
        return result

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "FoundationPoseMeasurement":
        map_transform = value.get("map_T_camera")
        return cls(
            schema_version=str(
                value.get("schema_version", FOUNDATIONPOSE_MEASUREMENT_SCHEMA_VERSION)
            ),
            seq=value["seq"],
            obs_id=value["obs_id"],
            stamp_ns=value["stamp_ns"],
            object_id=str(value["object_id"]),
            asset_id=str(value["asset_id"]),
            camera_T_object=np.asarray(value["camera_T_object"], dtype=np.float64),
            map_T_camera=(
                None
                if map_transform is None
                else np.asarray(map_transform, dtype=np.float64)
            ),
            quality=value["quality"],
            visible_ratio=value["visible_ratio"],
            tracking_state=TrackingState(value["tracking_state"]),
            covariance_6x6=tuple(value["covariance_6x6"]),
            source=str(value["source"]),
            inference_started_ns=value.get("inference_started_ns"),
            inference_finished_ns=value.get("inference_finished_ns"),
        )


def _symmetry_equivalence(asset: AssetRecord) -> str | None:
    symmetry_type = str(asset.symmetry.get("type") or "")
    axis = str(asset.symmetry.get("axis") or "")
    if symmetry_type == "continuous_axial" and axis == "+Z":
        return "axial_z"
    return None


class FoundationPoseStateProjector:
    """Project camera-frame deployment measurements into authoritative map states."""

    def __init__(
        self,
        *,
        require_production_asset: bool = True,
        max_pose_age_ns: int = 250_000_000,
    ) -> None:
        self.require_production_asset = bool(require_production_asset)
        self.max_pose_age_ns = int(max_pose_age_ns)
        self._gate = ObjectStateSequenceGate()

    def project(
        self,
        measurement: FoundationPoseMeasurement,
        *,
        asset: AssetRecord,
        map_T_camera: np.ndarray | None = None,
        parent_id: str | None = None,
        received_ns: int | None = None,
    ) -> ObjectTwinState | None:
        if measurement.asset_id != asset.asset_id:
            raise ValueError("measurement asset_id does not match registry asset")
        if self.require_production_asset:
            asset.require_production_ready()
        camera_pose = measurement.map_T_camera if map_T_camera is None else map_T_camera
        if camera_pose is None:
            raise ValueError("map_T_camera is required to publish a map-frame state")
        camera_pose = validate_rigid_transform(camera_pose, "map_T_camera")
        if received_ns is not None:
            age = int(received_ns) - measurement.stamp_ns
            if age < -50_000_000:
                raise ValueError("measurement timestamp is ahead of receiver clock")
            if age > self.max_pose_age_ns:
                raise ValueError(f"stale FoundationPose measurement: age_ns={age}")
        map_T_object = map_from_object_direct(
            camera_pose, measurement.camera_T_object
        )
        position, quaternion = pose_components(map_T_object)
        state = ObjectTwinState(
            seq=measurement.seq,
            stamp_ns=measurement.stamp_ns,
            frame_id="map",
            object_id=measurement.object_id,
            semantic_class=asset.semantic_class,
            asset_id=asset.asset_id,
            position_m=position,  # type: ignore[arg-type]
            quaternion_xyzw=quaternion,  # type: ignore[arg-type]
            covariance_6x6=measurement.covariance_6x6,
            tracking_state=measurement.tracking_state,
            quality=measurement.quality,
            visible_ratio=measurement.visible_ratio,
            source=measurement.source,
            parent_id=parent_id,
            symmetry_equivalence=_symmetry_equivalence(asset),
        )
        return state if self._gate.accept(state) else None


__all__ = [
    "FOUNDATIONPOSE_MEASUREMENT_SCHEMA_VERSION",
    "FoundationPoseMeasurement",
    "FoundationPoseStateProjector",
    "validate_disjoint_instance_masks",
]
