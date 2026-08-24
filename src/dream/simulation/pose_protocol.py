from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


def _rotation_z(yaw_rad: float) -> np.ndarray:
    cosine = math.cos(float(yaw_rad))
    sine = math.sin(float(yaw_rad))
    return np.asarray(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


@dataclass
class PoseProtocol:
    """Generate reproducible pose streams without changing RGB-D observations.

    The same planar error is applied to the robot base and the camera. Camera
    extrinsics therefore remain rigid, matching a real odometry/localization
    error instead of independently jittering both poses.
    """

    mode: str = "oracle"
    seed: int = 7
    translation_noise_std_m: float = 0.0
    yaw_noise_std_deg: float = 0.0
    translation_drift_m_per_m: float = 0.0
    yaw_drift_deg_per_m: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in {"oracle", "noisy_odom", "drift"}:
            raise ValueError(f"unsupported pose protocol: {self.mode}")
        self._rng = np.random.default_rng(int(self.seed))
        self._previous_xy: np.ndarray | None = None
        self._travelled_m = 0.0
        self._drift_heading = float(self._rng.uniform(-math.pi, math.pi))

    def apply(
        self,
        camera_pose: np.ndarray,
        base_pose: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        camera_gt = np.asarray(camera_pose, dtype=np.float64)
        base_gt = np.asarray(base_pose, dtype=np.float64)
        if camera_gt.shape != (4, 4) or base_gt.shape != (4, 4):
            raise ValueError("camera_pose and base_pose must be 4x4 transforms")

        current_xy = base_gt[:2, 3].copy()
        if self._previous_xy is not None:
            self._travelled_m += float(np.linalg.norm(current_xy - self._previous_xy))
        self._previous_xy = current_xy

        if self.mode == "oracle":
            translation_error = np.zeros(2, dtype=np.float64)
            yaw_error_rad = 0.0
        else:
            translation_error = self._rng.normal(
                0.0, max(0.0, float(self.translation_noise_std_m)), size=2
            )
            yaw_error_rad = math.radians(
                float(self._rng.normal(0.0, max(0.0, float(self.yaw_noise_std_deg))))
            )
            if self.mode == "drift":
                drift_distance = self._travelled_m * max(
                    0.0, float(self.translation_drift_m_per_m)
                )
                translation_error += drift_distance * np.asarray(
                    [math.cos(self._drift_heading), math.sin(self._drift_heading)]
                )
                yaw_error_rad += math.radians(
                    self._travelled_m * float(self.yaw_drift_deg_per_m)
                )

        camera_in_base = np.linalg.inv(base_gt) @ camera_gt
        perturbed_base = base_gt.copy()
        perturbed_base[:3, :3] = _rotation_z(yaw_error_rad) @ base_gt[:3, :3]
        perturbed_base[:2, 3] = base_gt[:2, 3] + translation_error
        perturbed_camera = perturbed_base @ camera_in_base
        metadata = {
            "mode": self.mode,
            "travelled_m": float(self._travelled_m),
            "translation_error_xy_m": translation_error.astype(float).tolist(),
            "translation_error_norm_m": float(np.linalg.norm(translation_error)),
            "yaw_error_deg": float(math.degrees(yaw_error_rad)),
        }
        return (
            perturbed_camera.astype(np.float32),
            perturbed_base.astype(np.float32),
            metadata,
        )
