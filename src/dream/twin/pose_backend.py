"""Offline pose-backend boundary; no model result is synthesized implicitly."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol

import numpy as np

from .frame_conventions import pose_matrix, validate_rigid_transform
from .recording import G1RecordingFrame
from .schemas import TrackingState


@dataclass(frozen=True)
class PoseMeasurement:
    obs_id: int
    stamp_ns: int
    camera_T_object: np.ndarray
    quality: float
    visible_ratio: float
    tracking_state: TrackingState
    source: str
    covariance_6x6: tuple[float, ...]

    def __post_init__(self) -> None:
        if int(self.obs_id) < 0 or int(self.stamp_ns) < 0:
            raise ValueError("pose obs_id and stamp_ns must be non-negative")
        object.__setattr__(
            self,
            "camera_T_object",
            validate_rigid_transform(self.camera_T_object, "camera_T_object"),
        )
        for name in ("quality", "visible_ratio"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"pose {name} must be within [0, 1]")
        object.__setattr__(self, "tracking_state", TrackingState(self.tracking_state))
        covariance = tuple(float(value) for value in self.covariance_6x6)
        if len(covariance) != 36 or not all(math.isfinite(value) for value in covariance):
            raise ValueError("pose covariance_6x6 must contain 36 finite values")
        object.__setattr__(self, "covariance_6x6", covariance)


class OfflinePoseBackend(Protocol):
    def measurement_for(self, frame: G1RecordingFrame) -> PoseMeasurement | None:
        ...


class JsonlPoseBackend:
    """Read actual backend results keyed by ``obs_id`` from JSONL."""

    def __init__(self, path: str | Path, *, max_stamp_delta_ns: int = 50_000_000) -> None:
        self.path = Path(path).expanduser().resolve()
        self.max_stamp_delta_ns = int(max_stamp_delta_ns)
        self._measurements: dict[int, PoseMeasurement] = {}
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                try:
                    measurement = _measurement_from_mapping(value)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"invalid pose record at line {line_number}: {exc}") from exc
                if measurement.obs_id in self._measurements:
                    raise ValueError(f"duplicate pose obs_id: {measurement.obs_id}")
                self._measurements[measurement.obs_id] = measurement

    def measurement_for(self, frame: G1RecordingFrame) -> PoseMeasurement | None:
        measurement = self._measurements.get(frame.obs_id)
        if measurement is None:
            return None
        if abs(measurement.stamp_ns - frame.stamp_ns) > self.max_stamp_delta_ns:
            raise ValueError(
                f"pose/image timestamp mismatch at obs_id {frame.obs_id}: "
                f"{abs(measurement.stamp_ns - frame.stamp_ns)} ns"
            )
        return measurement


class DiagnosticStaticPoseBackend:
    """Explicit plumbing-only fixture, never reported as a perception result."""

    def __init__(
        self,
        camera_position_m: tuple[float, float, float] = (0.0, 0.0, 1.0),
    ) -> None:
        self.camera_T_object = pose_matrix(camera_position_m, (0.0, 0.0, 0.0, 1.0))

    def measurement_for(self, frame: G1RecordingFrame) -> PoseMeasurement:
        return PoseMeasurement(
            obs_id=frame.obs_id,
            stamp_ns=frame.stamp_ns,
            camera_T_object=self.camera_T_object,
            quality=0.0,
            visible_ratio=0.0,
            tracking_state=TrackingState.INITIALIZING,
            source="diagnostic_fixture_not_measurement",
            covariance_6x6=tuple([0.0] * 36),
        )


def _measurement_from_mapping(value: Any) -> PoseMeasurement:
    if not isinstance(value, Mapping):
        raise ValueError("pose record must be a JSON object")
    transform_value = value.get("camera_T_object")
    if transform_value is None:
        pose_value = value.get("pose")
        if not isinstance(pose_value, Mapping):
            raise ValueError("pose record needs camera_T_object or pose")
        transform_value = pose_matrix(
            pose_value["position_m"], pose_value["quaternion_xyzw"]
        )
    return PoseMeasurement(
        obs_id=int(value["obs_id"]),
        stamp_ns=int(value["stamp_ns"]),
        camera_T_object=np.asarray(transform_value, dtype=np.float64),
        quality=float(value["quality"]),
        visible_ratio=float(value["visible_ratio"]),
        tracking_state=TrackingState(value["tracking_state"]),
        source=str(value["source"]),
        covariance_6x6=tuple(value.get("covariance_6x6", [0.0] * 36)),
    )


__all__ = [
    "DiagnosticStaticPoseBackend",
    "JsonlPoseBackend",
    "OfflinePoseBackend",
    "PoseMeasurement",
]
