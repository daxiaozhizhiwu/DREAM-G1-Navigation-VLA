"""Bounded SE(3) interpolation for smooth display of measured object poses."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .frame_conventions import validate_rigid_transform


@dataclass(frozen=True)
class TimedPose:
    receive_time_sec: float
    source_seq: int
    matrix: np.ndarray

    def __post_init__(self) -> None:
        if not np.isfinite(self.receive_time_sec) or self.receive_time_sec < 0.0:
            raise ValueError("receive_time_sec must be finite and non-negative")
        if self.source_seq < 0:
            raise ValueError("source_seq must be non-negative")
        object.__setattr__(
            self, "matrix", validate_rigid_transform(self.matrix, "display_pose")
        )


@dataclass(frozen=True)
class InterpolatedPose:
    matrix: np.ndarray
    mode: str
    alpha: float
    source_seq_start: int
    source_seq_end: int


class ObjectPoseInterpolator:
    """Small receive-clock buffer; it never extrapolates beyond measurements."""

    def __init__(self, *, maximum_samples: int = 4) -> None:
        if maximum_samples < 2:
            raise ValueError("maximum_samples must be at least two")
        self.maximum_samples = int(maximum_samples)
        self._samples: list[TimedPose] = []

    @property
    def samples(self) -> tuple[TimedPose, ...]:
        return tuple(self._samples)

    def reset(self) -> None:
        self._samples.clear()

    def add(self, matrix: np.ndarray, *, receive_time_sec: float, source_seq: int) -> None:
        sample = TimedPose(receive_time_sec, int(source_seq), matrix)
        if self._samples:
            previous = self._samples[-1]
            if sample.receive_time_sec < previous.receive_time_sec:
                raise ValueError("object pose receive time moved backwards")
            if sample.source_seq < previous.source_seq:
                raise ValueError("object pose source sequence moved backwards")
            if (
                sample.receive_time_sec == previous.receive_time_sec
                and sample.source_seq == previous.source_seq
            ):
                self._samples[-1] = sample
                return
        self._samples.append(sample)
        del self._samples[: max(0, len(self._samples) - self.maximum_samples)]

    def sample(self, query_time_sec: float) -> InterpolatedPose | None:
        if not self._samples:
            return None
        if not np.isfinite(query_time_sec) or query_time_sec < 0.0:
            raise ValueError("query_time_sec must be finite and non-negative")
        if len(self._samples) == 1 or query_time_sec >= self._samples[-1].receive_time_sec:
            item = self._samples[-1]
            return InterpolatedPose(
                matrix=item.matrix.copy(),
                mode="hold_latest_measurement",
                alpha=1.0,
                source_seq_start=item.source_seq,
                source_seq_end=item.source_seq,
            )
        if query_time_sec <= self._samples[0].receive_time_sec:
            item = self._samples[0]
            return InterpolatedPose(
                matrix=item.matrix.copy(),
                mode="hold_oldest_measurement",
                alpha=0.0,
                source_seq_start=item.source_seq,
                source_seq_end=item.source_seq,
            )
        left = self._samples[0]
        right = self._samples[-1]
        for before, after in zip(self._samples, self._samples[1:], strict=True):
            if before.receive_time_sec <= query_time_sec <= after.receive_time_sec:
                left, right = before, after
                break
        duration = right.receive_time_sec - left.receive_time_sec
        if duration <= 1.0e-9:
            return InterpolatedPose(
                matrix=right.matrix.copy(),
                mode="hold_latest_measurement",
                alpha=1.0,
                source_seq_start=right.source_seq,
                source_seq_end=right.source_seq,
            )
        alpha = float(np.clip((query_time_sec - left.receive_time_sec) / duration, 0.0, 1.0))
        result = np.eye(4, dtype=np.float64)
        result[:3, 3] = (1.0 - alpha) * left.matrix[:3, 3] + alpha * right.matrix[:3, 3]
        rotations = Rotation.from_matrix(
            np.stack((left.matrix[:3, :3], right.matrix[:3, :3]))
        )
        result[:3, :3] = Slerp([0.0, 1.0], rotations)([alpha]).as_matrix()[0]
        return InterpolatedPose(
            matrix=result,
            mode="interpolated_between_measurements",
            alpha=alpha,
            source_seq_start=left.source_seq,
            source_seq_end=right.source_seq,
        )


class MultiObjectPoseInterpolator:
    def __init__(self, *, maximum_samples: int = 4) -> None:
        self.maximum_samples = int(maximum_samples)
        self._objects: dict[str, ObjectPoseInterpolator] = {}

    @property
    def object_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._objects))

    def reset(self, object_id: str) -> None:
        self._objects.pop(str(object_id), None)

    def add(
        self,
        object_id: str,
        matrix: np.ndarray,
        *,
        receive_time_sec: float,
        source_seq: int,
        discontinuity: bool = False,
    ) -> None:
        key = str(object_id)
        if not key:
            raise ValueError("object_id must be non-empty")
        if discontinuity:
            self.reset(key)
        buffer = self._objects.setdefault(
            key, ObjectPoseInterpolator(maximum_samples=self.maximum_samples)
        )
        buffer.add(
            matrix,
            receive_time_sec=receive_time_sec,
            source_seq=source_seq,
        )

    def sample(self, object_id: str, query_time_sec: float) -> InterpolatedPose | None:
        buffer = self._objects.get(str(object_id))
        return None if buffer is None else buffer.sample(query_time_sec)


__all__ = [
    "InterpolatedPose",
    "MultiObjectPoseInterpolator",
    "ObjectPoseInterpolator",
    "TimedPose",
]
