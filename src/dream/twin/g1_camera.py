"""Validated G1 head-camera transforms for operation-time RGB-D frames."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from .frame_conventions import validate_rigid_transform


@dataclass(frozen=True)
class G1CameraExtrinsic:
    """A base-from-camera transform plus its calibration readiness metadata."""

    base_T_camera: np.ndarray
    source_path: str
    source_sha256: str
    status: str
    physically_validated_complete_6dof: bool
    base_frame_id: str = "base_link"
    camera_frame_id: str = "camera_color_optical_frame"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "base_T_camera",
            validate_rigid_transform(self.base_T_camera, "base_T_camera"),
        )
        for name in ("base_frame_id", "camera_frame_id"):
            frame_id = str(getattr(self, name) or "").strip().lstrip("/")
            if not frame_id or any(character.isspace() for character in frame_id):
                raise ValueError(f"{name} must be a non-empty ROS frame identifier")
            object.__setattr__(self, name, frame_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "status": self.status,
            "physically_validated_complete_6dof": self.physically_validated_complete_6dof,
            "base_frame_id": self.base_frame_id,
            "camera_frame_id": self.camera_frame_id,
            "base_T_camera": self.base_T_camera.astype(float).tolist(),
        }


def _matrix_from_config(value: Mapping[str, Any]) -> Any:
    extrinsics = value.get("extrinsics") or {}
    if isinstance(extrinsics, Mapping):
        base_to_camera = extrinsics.get("base_to_camera") or {}
        if isinstance(base_to_camera, Mapping) and base_to_camera.get("matrix") is not None:
            return base_to_camera["matrix"]
    proposed = value.get("proposed_config_patch") or {}
    if isinstance(proposed, Mapping):
        proposed_extrinsics = proposed.get("extrinsics") or {}
        if isinstance(proposed_extrinsics, Mapping):
            base_to_camera = proposed_extrinsics.get("base_to_camera") or {}
            if isinstance(base_to_camera, Mapping) and base_to_camera.get("matrix") is not None:
                return base_to_camera["matrix"]
    candidate = value.get("candidate") or {}
    if isinstance(candidate, Mapping):
        return candidate.get("base_to_camera_matrix")
    return None


def load_g1_camera_extrinsic(
    path: str | Path,
    *,
    allow_unvalidated: bool = False,
) -> G1CameraExtrinsic:
    """Load a G1 camera transform and reject incomplete calibration by default."""

    resolved = Path(path).expanduser().resolve()
    raw = resolved.read_bytes()
    value = yaml.safe_load(raw)
    if not isinstance(value, Mapping):
        raise ValueError("G1 camera config must contain a YAML mapping")
    matrix = _matrix_from_config(value)
    if matrix is None:
        raise ValueError("G1 camera config has no base_to_camera matrix")
    calibration = value.get("calibration") or {}
    calibration_mapping = calibration if isinstance(calibration, Mapping) else {}
    frames = value.get("frames") or {}
    frame_mapping = frames if isinstance(frames, Mapping) else {}
    validated = bool(calibration_mapping.get("physically_validated_complete_6dof", False))
    status = str(
        calibration_mapping.get("status")
        or value.get("status")
        or "calibration_status_unspecified"
    )
    if not validated and not allow_unvalidated:
        raise ValueError(
            "G1 camera extrinsic is not marked physically_validated_complete_6dof; "
            "use --allow-unvalidated-camera-extrinsic only for an explicitly labelled diagnostic run"
        )
    return G1CameraExtrinsic(
        base_T_camera=np.asarray(matrix, dtype=np.float64),
        source_path=str(resolved),
        source_sha256=hashlib.sha256(raw).hexdigest(),
        status=status,
        physically_validated_complete_6dof=validated,
        base_frame_id=str(frame_mapping.get("base_frame") or "base_link"),
        camera_frame_id=str(
            frame_mapping.get("camera_frame") or "camera_color_optical_frame"
        ),
    )


def ros_stamp_sec(value: Any, name: str) -> float:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} is missing")
    seconds = int(value.get("sec", 0))
    nanoseconds = int(value.get("nanosec", 0))
    if seconds < 0 or not 0 <= nanoseconds < 1_000_000_000:
        raise ValueError(f"{name} is invalid")
    return float(seconds) + float(nanoseconds) * 1.0e-9


def reference_T_camera_from_rgbd_header(
    header: Mapping[str, Any],
    extrinsic: G1CameraExtrinsic,
    *,
    max_pose_delta_sec: float = 0.1,
) -> tuple[np.ndarray, float]:
    """Compose reference_T_base from odometry with base_T_camera for one frame.

    The returned reference frame is the ROS odometry header frame.  A caller
    must not rename it ``map`` unless the packet explicitly says that it is
    already expressed in ``map``.
    """

    base_pose = header.get("base_pose_matrix")
    if base_pose is None:
        raise ValueError("RGB-D frame has no synchronized base_pose_matrix")
    reference_T_base = validate_rigid_transform(
        np.asarray(base_pose, dtype=np.float64),
        "reference_T_base",
    )
    rgb_stamp = ros_stamp_sec(header.get("rgb_stamp"), "rgb_stamp")
    base_stamp_value = header.get("base_pose_stamp_sec")
    if base_stamp_value is None:
        raise ValueError("RGB-D frame has no base_pose_stamp_sec")
    base_stamp = float(base_stamp_value)
    if not np.isfinite(base_stamp):
        raise ValueError("base_pose_stamp_sec is not finite")
    delta_sec = abs(rgb_stamp - base_stamp)
    if delta_sec > float(max_pose_delta_sec):
        raise ValueError(
            f"RGB-D/base pose timestamp delta {delta_sec:.6f}s exceeds "
            f"{float(max_pose_delta_sec):.6f}s"
        )
    reference_T_camera = validate_rigid_transform(
        reference_T_base @ extrinsic.base_T_camera,
        "reference_T_camera",
    )
    return reference_T_camera, delta_sec


__all__ = [
    "G1CameraExtrinsic",
    "load_g1_camera_extrinsic",
    "reference_T_camera_from_rgbd_header",
    "ros_stamp_sec",
]
