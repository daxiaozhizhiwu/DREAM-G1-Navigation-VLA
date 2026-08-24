"""Bounded timestamp matching for navigation-authoritative map poses."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .frame_conventions import pose_matrix, validate_rigid_transform


@dataclass(frozen=True)
class TimestampedMapPose:
    stamp_ns: int
    map_T_base: np.ndarray
    map_frame_id: str
    base_frame_id: str
    received_ns: int

    def __post_init__(self) -> None:
        if int(self.stamp_ns) <= 0 or int(self.received_ns) <= 0:
            raise ValueError("pose timestamps must be positive")
        object.__setattr__(
            self, "map_T_base", validate_rigid_transform(self.map_T_base, "map_T_base")
        )


class TimestampedMapPoseBuffer:
    """Small ordered buffer with a strict nearest-stamp lookup."""

    def __init__(self, *, maximum_samples: int = 256) -> None:
        if maximum_samples < 2:
            raise ValueError("maximum_samples must be at least two")
        self._samples: deque[TimestampedMapPose] = deque(maxlen=int(maximum_samples))
        self._total_added = 0

    def add(self, sample: TimestampedMapPose) -> None:
        if self._samples and sample.stamp_ns < self._samples[-1].stamp_ns:
            values = list(self._samples)
            values.append(sample)
            values.sort(key=lambda item: item.stamp_ns)
            self._samples = deque(values[-self._samples.maxlen :], maxlen=self._samples.maxlen)
        else:
            self._samples.append(sample)
        self._total_added += 1

    @property
    def total_added(self) -> int:
        return self._total_added

    def nearest(
        self,
        stamp_ns: int,
        *,
        maximum_delta_ns: int,
        expected_map_frame_id: str,
        expected_base_frame_id: str,
        timestamp_domain: str = "header",
    ) -> tuple[TimestampedMapPose, int]:
        if int(stamp_ns) <= 0:
            raise ValueError("sensor stamp must be positive")
        if not self._samples:
            raise LookupError("navigation map pose buffer is empty")
        if timestamp_domain == "header":
            timestamp = lambda item: item.stamp_ns
        elif timestamp_domain == "received":
            timestamp = lambda item: item.received_ns
        else:
            raise ValueError("timestamp_domain must be header or received")
        sample = min(
            self._samples,
            key=lambda item: abs(timestamp(item) - int(stamp_ns)),
        )
        delta_ns = abs(timestamp(sample) - int(stamp_ns))
        if delta_ns > int(maximum_delta_ns):
            raise LookupError(
                f"nearest navigation pose {timestamp_domain} delta "
                f"{delta_ns * 1.0e-6:.3f} ms exceeds "
                f"{int(maximum_delta_ns) * 1.0e-6:.3f} ms"
            )
        if sample.map_frame_id.lstrip("/") != expected_map_frame_id.lstrip("/"):
            raise ValueError(
                f"navigation pose frame {sample.map_frame_id!r} does not match "
                f"session map frame {expected_map_frame_id!r}"
            )
        if sample.base_frame_id.lstrip("/") != expected_base_frame_id.lstrip("/"):
            raise ValueError(
                f"navigation pose child frame {sample.base_frame_id!r} does not match "
                f"camera-extrinsic base frame {expected_base_frame_id!r}"
            )
        return sample, delta_ns


def drain_ready_pose_callbacks(
    spin_once: Callable[..., Any],
    node: Any,
    pose_buffer: TimestampedMapPoseBuffer,
    *,
    maximum_callbacks: int = 128,
) -> int:
    """Drain currently queued ROS pose callbacks without blocking.

    RGB-D consumers may spend longer than one odometry period processing a
    frame.  Calling ``spin_once`` only once per RGB-D loop then permanently
    follows the oldest queued pose.  Drain until no new pose was observed so
    timestamp matching sees both the recent pose and its short history.
    """

    if maximum_callbacks < 1:
        raise ValueError("maximum_callbacks must be positive")
    drained = 0
    for _ in range(maximum_callbacks):
        before = pose_buffer.total_added
        spin_once(node, timeout_sec=0.0)
        added = pose_buffer.total_added - before
        if added <= 0:
            break
        drained += added
    return drained


def timestamped_map_pose_from_odometry(message: Any, *, received_ns: int) -> TimestampedMapPose:
    stamp = message.header.stamp
    stamp_ns = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
    pose = message.pose.pose
    return TimestampedMapPose(
        stamp_ns=stamp_ns,
        map_T_base=pose_matrix(
            [pose.position.x, pose.position.y, pose.position.z],
            [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w],
        ),
        map_frame_id=str(message.header.frame_id or ""),
        base_frame_id=str(message.child_frame_id or ""),
        received_ns=int(received_ns),
    )


__all__ = [
    "TimestampedMapPose",
    "TimestampedMapPoseBuffer",
    "drain_ready_pose_callbacks",
    "timestamped_map_pose_from_odometry",
]
