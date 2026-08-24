"""Causal SE(3) continuity gates for live object-twin measurements.

The gate deliberately makes no scene assumptions: it does not constrain an
object to a table, a height, or an upright orientation.  It only suppresses an
isolated, physically discontinuous measurement and accepts a genuinely moved
object once the new pose is observed consistently.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .frame_conventions import validate_rigid_transform


def rotation_distance_deg(left: np.ndarray, right: np.ndarray) -> float:
    """Return the shortest SO(3) distance in degrees."""

    relative = np.asarray(left, dtype=np.float64).T @ np.asarray(
        right, dtype=np.float64
    )
    return float(np.degrees(Rotation.from_matrix(relative).magnitude()))


def nearest_axial_equivalent(
    reference: np.ndarray, candidate: np.ndarray
) -> np.ndarray:
    """Choose the candidate's closest equivalent rotation about local +Z.

    This removes only the unobservable spin of a continuously axial-symmetric
    mesh.  Its position and local +Z direction (including arbitrary tilt or an
    upside-down pose) are unchanged.
    """

    reference_rotation = np.asarray(reference, dtype=np.float64)
    candidate_rotation = np.asarray(candidate, dtype=np.float64)
    if reference_rotation.shape != (3, 3) or candidate_rotation.shape != (3, 3):
        raise ValueError("axial equivalence requires two 3x3 rotations")
    relative = reference_rotation.T @ candidate_rotation
    phi = math.atan2(
        float(relative[0, 1] - relative[1, 0]),
        float(relative[0, 0] + relative[1, 1]),
    )
    cosine, sine = math.cos(phi), math.sin(phi)
    local_z_rotation = np.asarray(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return candidate_rotation @ local_z_rotation


@dataclass(frozen=True)
class PoseGateDecision:
    accepted: bool
    matrix: np.ndarray | None
    reason: str
    translation_m: float | None
    rotation_deg: float | None
    confirmation_count: int = 0
    reacquired: bool = False


class PoseContinuityGate:
    """Reject one-frame SE(3) jumps while preserving unrestricted motion."""

    def __init__(
        self,
        *,
        maximum_linear_speed_mps: float = 1.5,
        maximum_angular_speed_deg_s: float = 360.0,
        translation_slack_m: float = 0.05,
        angular_slack_deg: float = 20.0,
        maximum_direct_gap_sec: float = 0.5,
        jump_confirmation_frames: int = 3,
        reacquire_translation_m: float = 0.15,
        reacquire_rotation_deg: float = 35.0,
        symmetry_equivalence: str | None = None,
        allow_discontinuous_reacquisition: bool = True,
    ) -> None:
        numeric = {
            "maximum_linear_speed_mps": maximum_linear_speed_mps,
            "maximum_angular_speed_deg_s": maximum_angular_speed_deg_s,
            "translation_slack_m": translation_slack_m,
            "angular_slack_deg": angular_slack_deg,
            "maximum_direct_gap_sec": maximum_direct_gap_sec,
            "reacquire_translation_m": reacquire_translation_m,
            "reacquire_rotation_deg": reacquire_rotation_deg,
        }
        if any(not math.isfinite(float(value)) or float(value) < 0.0 for value in numeric.values()):
            raise ValueError("pose gate limits must be finite and non-negative")
        if maximum_linear_speed_mps <= 0.0 or maximum_angular_speed_deg_s <= 0.0:
            raise ValueError("pose gate velocity limits must be positive")
        if maximum_direct_gap_sec <= 0.0:
            raise ValueError("maximum_direct_gap_sec must be positive")
        if jump_confirmation_frames < 2:
            raise ValueError("jump_confirmation_frames must be at least two")
        if symmetry_equivalence not in (None, "axial_z"):
            raise ValueError("unsupported symmetry equivalence")
        self.maximum_linear_speed_mps = float(maximum_linear_speed_mps)
        self.maximum_angular_speed_deg_s = float(maximum_angular_speed_deg_s)
        self.translation_slack_m = float(translation_slack_m)
        self.angular_slack_deg = float(angular_slack_deg)
        self.maximum_direct_gap_sec = float(maximum_direct_gap_sec)
        self.jump_confirmation_frames = int(jump_confirmation_frames)
        self.reacquire_translation_m = float(reacquire_translation_m)
        self.reacquire_rotation_deg = float(reacquire_rotation_deg)
        self.symmetry_equivalence = symmetry_equivalence
        self.allow_discontinuous_reacquisition = bool(
            allow_discontinuous_reacquisition
        )
        self._last: np.ndarray | None = None
        self._last_stamp_ns: int | None = None
        self._last_seq: int | None = None
        self._pending: np.ndarray | None = None
        self._pending_stamp_ns: int | None = None
        self._pending_count = 0

    @property
    def last_matrix(self) -> np.ndarray | None:
        return None if self._last is None else self._last.copy()

    def _canonicalize(self, matrix: np.ndarray, reference: np.ndarray) -> np.ndarray:
        result = matrix.copy()
        if self.symmetry_equivalence == "axial_z":
            result[:3, :3] = nearest_axial_equivalent(
                reference[:3, :3], result[:3, :3]
            )
        return result

    @staticmethod
    def _difference(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
        translation = float(np.linalg.norm(right[:3, 3] - left[:3, 3]))
        rotation = rotation_distance_deg(left[:3, :3], right[:3, :3])
        return translation, rotation

    def _commit(
        self, matrix: np.ndarray, stamp_ns: int, seq: int, *, reacquired: bool
    ) -> PoseGateDecision:
        translation = rotation = None
        if self._last is not None:
            translation, rotation = self._difference(self._last, matrix)
        self._last = matrix.copy()
        self._last_stamp_ns = int(stamp_ns)
        self._last_seq = int(seq)
        count = self._pending_count
        self._pending = None
        self._pending_stamp_ns = None
        self._pending_count = 0
        return PoseGateDecision(
            accepted=True,
            matrix=matrix.copy(),
            reason="confirmed_reacquisition" if reacquired else "continuous_measurement",
            translation_m=translation,
            rotation_deg=rotation,
            confirmation_count=count,
            reacquired=reacquired,
        )

    def update(self, matrix: np.ndarray, *, stamp_ns: int, seq: int) -> PoseGateDecision:
        candidate = validate_rigid_transform(
            np.asarray(matrix, dtype=np.float64), "candidate_object_pose"
        )
        stamp_ns = int(stamp_ns)
        seq = int(seq)
        if stamp_ns <= 0 or seq < 0:
            raise ValueError("pose stamp and sequence must be positive/non-negative")
        if self._last is None:
            self._last = candidate.copy()
            self._last_stamp_ns = stamp_ns
            self._last_seq = seq
            return PoseGateDecision(
                True, candidate.copy(), "initial_measurement", None, None
            )
        assert self._last_stamp_ns is not None and self._last_seq is not None
        if stamp_ns <= self._last_stamp_ns or seq <= self._last_seq:
            return PoseGateDecision(
                False, None, "non_monotonic_measurement", None, None
            )

        candidate = self._canonicalize(candidate, self._last)
        dt = (stamp_ns - self._last_stamp_ns) * 1.0e-9
        translation, rotation = self._difference(self._last, candidate)
        stationary_after_gap = (
            translation <= self.translation_slack_m
            and rotation <= self.angular_slack_deg
        )
        direct = stationary_after_gap or (
            dt <= self.maximum_direct_gap_sec
            and translation
            <= self.translation_slack_m + self.maximum_linear_speed_mps * dt
            and rotation
            <= self.angular_slack_deg + self.maximum_angular_speed_deg_s * dt
        )
        if direct:
            return self._commit(candidate, stamp_ns, seq, reacquired=False)

        if not self.allow_discontinuous_reacquisition:
            return PoseGateDecision(
                False,
                None,
                "discontinuous_measurement",
                translation,
                rotation,
            )

        if self._pending is not None and self._pending_stamp_ns is not None:
            pending_candidate = self._canonicalize(candidate, self._pending)
            pending_translation, pending_rotation = self._difference(
                self._pending, pending_candidate
            )
            pending_dt = max(0.0, (stamp_ns - self._pending_stamp_ns) * 1.0e-9)
            consistent = (
                pending_translation
                <= self.reacquire_translation_m
                + self.maximum_linear_speed_mps * min(
                    pending_dt, self.maximum_direct_gap_sec
                )
                and pending_rotation
                <= self.reacquire_rotation_deg
                + self.maximum_angular_speed_deg_s
                * min(pending_dt, self.maximum_direct_gap_sec)
            )
            if consistent:
                self._pending = pending_candidate.copy()
                self._pending_stamp_ns = stamp_ns
                self._pending_count += 1
                if self._pending_count >= self.jump_confirmation_frames:
                    return self._commit(
                        pending_candidate, stamp_ns, seq, reacquired=True
                    )
                return PoseGateDecision(
                    False,
                    None,
                    "jump_awaiting_confirmation",
                    translation,
                    rotation,
                    self._pending_count,
                )

        self._pending = candidate.copy()
        self._pending_stamp_ns = stamp_ns
        self._pending_count = 1
        return PoseGateDecision(
            False,
            None,
            "jump_awaiting_confirmation",
            translation,
            rotation,
            self._pending_count,
        )


__all__ = [
    "PoseContinuityGate",
    "PoseGateDecision",
    "nearest_axial_equivalent",
    "rotation_distance_deg",
]
