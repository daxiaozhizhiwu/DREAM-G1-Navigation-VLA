from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SimilarityAlignment:
    matrix: np.ndarray
    scale: float
    rotation: np.ndarray
    translation: np.ndarray
    rmse_m: float
    max_error_m: float
    source_frame: str = "colmap_world"
    target_frame: str = "map"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "dream_cross_modal_alignment/v1",
            "source_frame": self.source_frame,
            "target_frame": self.target_frame,
            "transform_convention": "p_target = scale * R * p_source + t",
            "matrix_sRt": self.matrix.astype(float).tolist(),
            "scale": float(self.scale),
            "rotation": self.rotation.astype(float).tolist(),
            "translation_m": self.translation.astype(float).tolist(),
            "correspondence_rmse_m": float(self.rmse_m),
            "correspondence_max_error_m": float(self.max_error_m),
        }


def apply_similarity(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(points, dtype=np.float64).reshape((-1, 3))
    transform = np.asarray(matrix, dtype=np.float64).reshape((4, 4))
    return values @ transform[:3, :3].T + transform[:3, 3]


def estimate_similarity_transform(
    source_points: np.ndarray,
    target_points: np.ndarray,
    *,
    with_scale: bool = True,
    source_frame: str = "colmap_world",
    target_frame: str = "map",
) -> SimilarityAlignment:
    source = np.asarray(source_points, dtype=np.float64).reshape((-1, 3))
    target = np.asarray(target_points, dtype=np.float64).reshape((-1, 3))
    if source.shape != target.shape or source.shape[0] < 3:
        raise ValueError("at least three paired 3D correspondences are required")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("correspondences must be finite")

    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = target_centered.T @ source_centered / source.shape[0]
    u, singular_values, vt = np.linalg.svd(covariance)
    correction = np.eye(3, dtype=np.float64)
    if np.linalg.det(u @ vt) < 0.0:
        correction[-1, -1] = -1.0
    rotation = u @ correction @ vt

    variance = float(np.mean(np.sum(source_centered**2, axis=1)))
    if variance <= 1.0e-12:
        raise ValueError("source correspondences are degenerate")
    scale = (
        float(np.sum(singular_values * np.diag(correction)) / variance)
        if with_scale
        else 1.0
    )
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"invalid estimated scale: {scale}")
    translation = target_mean - scale * rotation @ source_mean
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = scale * rotation
    matrix[:3, 3] = translation

    transformed = apply_similarity(source, matrix)
    errors = np.linalg.norm(transformed - target, axis=1)
    return SimilarityAlignment(
        matrix=matrix,
        scale=scale,
        rotation=rotation,
        translation=translation,
        rmse_m=float(np.sqrt(np.mean(errors**2))),
        max_error_m=float(errors.max(initial=0.0)),
        source_frame=source_frame,
        target_frame=target_frame,
    )


def load_alignment(path: str | Path) -> SimilarityAlignment:
    payload = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    matrix = np.asarray(payload["matrix_sRt"], dtype=np.float64).reshape((4, 4))
    scale = float(payload.get("scale") or np.cbrt(abs(np.linalg.det(matrix[:3, :3]))))
    rotation = np.asarray(payload.get("rotation") or matrix[:3, :3] / scale, dtype=np.float64)
    translation = np.asarray(payload.get("translation_m") or matrix[:3, 3], dtype=np.float64)
    return SimilarityAlignment(
        matrix=matrix,
        scale=scale,
        rotation=rotation.reshape((3, 3)),
        translation=translation.reshape(3),
        rmse_m=float(payload.get("correspondence_rmse_m", float("nan"))),
        max_error_m=float(payload.get("correspondence_max_error_m", float("nan"))),
        source_frame=str(payload.get("source_frame") or "colmap_world"),
        target_frame=str(payload.get("target_frame") or "map"),
    )

