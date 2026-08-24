"""Metric rigid alignment between DREAM's map frame and simulator world."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .frame_conventions import validate_rigid_transform


SIM_MAP_CALIBRATION_SCHEMA_VERSION = "dream/sim-map-calibration/v1"


def _points(value: Sequence[Sequence[float]], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] != 3 or result.shape[0] < 3:
        raise ValueError(f"{name} must contain at least three 3D points")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite values")
    return result


def transform_points(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    rigid = validate_rigid_transform(transform, "sim_T_map")
    source = _points(points, "points")
    return (rigid[:3, :3] @ source.T).T + rigid[:3, 3]


@dataclass(frozen=True)
class SimMapCalibration:
    calibration_id: str
    sim_T_map: np.ndarray
    correspondence_count: int
    rmse_m: float
    median_error_m: float
    max_error_m: float
    method: str
    source_sha256: str
    created_at_ns: int
    readiness: str = "surveyed"
    schema_version: str = SIM_MAP_CALIBRATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SIM_MAP_CALIBRATION_SCHEMA_VERSION:
            raise ValueError(f"unsupported calibration schema: {self.schema_version}")
        if not isinstance(self.calibration_id, str) or not self.calibration_id:
            raise ValueError("calibration_id must be non-empty")
        object.__setattr__(
            self, "sim_T_map", validate_rigid_transform(self.sim_T_map, "sim_T_map")
        )
        if self.method == "identity_by_construction":
            if int(self.correspondence_count) != 0:
                raise ValueError("identity-by-construction must not claim landmark correspondences")
            if not np.allclose(self.sim_T_map, np.eye(4), atol=1.0e-9):
                raise ValueError("identity-by-construction requires sim_T_map=I")
        elif int(self.correspondence_count) < 3:
            raise ValueError("surveyed calibration requires at least three correspondences")
        for name in ("rmse_m", "median_error_m", "max_error_m"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)
        if self.method not in {
            "rigid_kabsch_se3",
            "yaw_xy_plus_z",
            "identity_by_construction",
        }:
            raise ValueError(f"unsupported calibration method: {self.method}")
        if not isinstance(self.source_sha256, str) or len(self.source_sha256) != 64:
            raise ValueError("source_sha256 must be a SHA-256 digest")
        if int(self.created_at_ns) < 0:
            raise ValueError("created_at_ns must be non-negative")
        if self.readiness not in {
            "surveyed",
            "diagnostic_fixture",
            "identity_by_construction",
        }:
            raise ValueError(
                "calibration readiness must be surveyed, identity_by_construction "
                "or diagnostic_fixture"
            )
        if self.method == "identity_by_construction" and self.readiness != "identity_by_construction":
            raise ValueError("identity method requires identity_by_construction readiness")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "calibration_id": self.calibration_id,
            "sim_T_map": self.sim_T_map.astype(float).tolist(),
            "correspondence_count": int(self.correspondence_count),
            "rmse_m": self.rmse_m,
            "median_error_m": self.median_error_m,
            "max_error_m": self.max_error_m,
            "method": self.method,
            "source_sha256": self.source_sha256,
            "created_at_ns": int(self.created_at_ns),
            "readiness": self.readiness,
            "scale": 1.0,
            "units": "metres",
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SimMapCalibration":
        if float(value.get("scale", 1.0)) != 1.0:
            raise ValueError("sim-map calibration must be rigid and cannot contain scale")
        return cls(
            schema_version=str(
                value.get("schema_version", SIM_MAP_CALIBRATION_SCHEMA_VERSION)
            ),
            calibration_id=str(value["calibration_id"]),
            sim_T_map=np.asarray(value["sim_T_map"], dtype=np.float64),
            correspondence_count=int(value["correspondence_count"]),
            rmse_m=float(value["rmse_m"]),
            median_error_m=float(value["median_error_m"]),
            max_error_m=float(value["max_error_m"]),
            method=str(value["method"]),
            source_sha256=str(value["source_sha256"]),
            created_at_ns=int(value["created_at_ns"]),
            readiness=str(value["readiness"]),
        )

    @classmethod
    def load(cls, path: Path) -> "SimMapCalibration":
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(value, Mapping):
            raise ValueError("calibration root must be an object")
        if value.get("schema_version") == "dream/live-map-session/v1":
            canonical = json.dumps(
                value, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            return cls(
                calibration_id=f"live_session_{str(value.get('session_id') or 'unknown')}",
                sim_T_map=np.asarray(value["sim_T_map"], dtype=np.float64),
                correspondence_count=0,
                rmse_m=0.0,
                median_error_m=0.0,
                max_error_m=0.0,
                method=str(value["sim_alignment_policy"]),
                source_sha256=hashlib.sha256(canonical).hexdigest(),
                created_at_ns=int(value["created_at_ns"]),
                readiness="identity_by_construction",
            )
        return cls.from_dict(value)


def _check_geometry(points: np.ndarray) -> None:
    centered = points - points.mean(axis=0)
    singular = np.linalg.svd(centered, compute_uv=False)
    tolerance = max(float(singular[0]) * 1.0e-6, 1.0e-9)
    if int(np.count_nonzero(singular > tolerance)) < 2:
        raise ValueError("calibration landmarks must be non-collinear")


def fit_sim_T_map(
    map_points_m: Sequence[Sequence[float]],
    sim_points_m: Sequence[Sequence[float]],
    *,
    method: str = "rigid_kabsch_se3",
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a unit-scale transform from corresponding metric landmarks."""

    map_points = _points(map_points_m, "map_points_m")
    sim_points = _points(sim_points_m, "sim_points_m")
    if map_points.shape != sim_points.shape:
        raise ValueError("map and simulator point arrays must have equal shape")
    if method == "rigid_kabsch_se3":
        _check_geometry(map_points)
        _check_geometry(sim_points)
        map_center = map_points.mean(axis=0)
        sim_center = sim_points.mean(axis=0)
        covariance = (map_points - map_center).T @ (sim_points - sim_center)
        left, _, right_t = np.linalg.svd(covariance)
        rotation = right_t.T @ left.T
        if np.linalg.det(rotation) < 0.0:
            right_t[-1, :] *= -1.0
            rotation = right_t.T @ left.T
        translation = sim_center - rotation @ map_center
    elif method == "yaw_xy_plus_z":
        map_xy = map_points[:, :2]
        sim_xy = sim_points[:, :2]
        _check_geometry(np.column_stack([map_xy, np.zeros(len(map_xy))]))
        _check_geometry(np.column_stack([sim_xy, np.zeros(len(sim_xy))]))
        map_center_xy = map_xy.mean(axis=0)
        sim_center_xy = sim_xy.mean(axis=0)
        covariance = (map_xy - map_center_xy).T @ (sim_xy - sim_center_xy)
        left, _, right_t = np.linalg.svd(covariance)
        rotation_xy = right_t.T @ left.T
        if np.linalg.det(rotation_xy) < 0.0:
            right_t[-1, :] *= -1.0
            rotation_xy = right_t.T @ left.T
        rotation = np.eye(3, dtype=np.float64)
        rotation[:2, :2] = rotation_xy
        translation = np.asarray(
            [
                *(sim_center_xy - rotation_xy @ map_center_xy),
                float(np.median(sim_points[:, 2] - map_points[:, 2])),
            ],
            dtype=np.float64,
        )
    else:
        raise ValueError(f"unsupported calibration method: {method}")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    transform = validate_rigid_transform(transform, "sim_T_map")
    residuals = np.linalg.norm(transform_points(transform, map_points) - sim_points, axis=1)
    return transform, residuals


def calibration_from_payload(
    payload: Mapping[str, Any],
    *,
    created_at_ns: int,
    method: str = "rigid_kabsch_se3",
) -> SimMapCalibration:
    correspondences = payload.get("correspondences")
    if not isinstance(correspondences, list) or len(correspondences) < 3:
        raise ValueError("payload needs at least three point correspondences")
    map_points = []
    sim_points = []
    for index, item in enumerate(correspondences):
        if not isinstance(item, Mapping):
            raise ValueError(f"correspondence {index} must be an object")
        map_points.append(item["map_point_m"])
        sim_points.append(item["sim_point_m"])
    transform, residuals = fit_sim_T_map(map_points, sim_points, method=method)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    return SimMapCalibration(
        calibration_id=f"sim_map_{digest[:16]}",
        sim_T_map=transform,
        correspondence_count=len(correspondences),
        rmse_m=float(np.sqrt(np.mean(residuals**2))),
        median_error_m=float(np.median(residuals)),
        max_error_m=float(np.max(residuals)),
        method=method,
        source_sha256=digest,
        created_at_ns=int(created_at_ns),
        readiness="surveyed",
    )


__all__ = [
    "SIM_MAP_CALIBRATION_SCHEMA_VERSION",
    "SimMapCalibration",
    "calibration_from_payload",
    "fit_sim_T_map",
    "transform_points",
]
