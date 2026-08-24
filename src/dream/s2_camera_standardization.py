"""Pure S2 RGB/sparse-depth standardization primitives.

The S2 controller publishes an RGB image and an unorganized XYZ cloud in the
same camera frame.  Its clock is not synchronized with the DREAM host, so the
two messages must be paired in the controller's original time domain before a
single host capture timestamp is assigned.

This module deliberately has no ROS dependency.  It contains the timestamp
matcher and the optical-frame z-buffer used by the read-only ROS wrapper in
``tools/s2_camera_standardizer.py`` and by offline unit tests.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal, Mapping

import numpy as np


NANOSECONDS_PER_SECOND = 1_000_000_000


def calibration_sha256(
    *,
    intrinsics_source: str,
    width: int,
    height: int,
    K: np.ndarray,
    distortion_model: str,
    distortion: list[float] | tuple[float, ...],
    point_axes: str,
    projection_status: str,
) -> str:
    """Return the frozen calibration/projection fingerprint used on the wire."""

    matrix = np.asarray(K, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("K must be a finite 3x3 matrix")
    distortion_values = [float(value) for value in distortion]
    if not np.isfinite(np.asarray(distortion_values, dtype=np.float64)).all():
        raise ValueError("distortion must contain finite values")
    payload = {
        "intrinsics_source": str(intrinsics_source),
        "width": int(width),
        "height": int(height),
        "K": matrix.tolist(),
        "distortion_model": str(distortion_model),
        "distortion": distortion_values,
        "point_axes": str(point_axes),
        "projection_status": str(projection_status),
    }
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def seconds_to_nanoseconds(value: float) -> int:
    """Convert a finite non-negative timestamp in seconds to integer ns."""

    seconds = float(value)
    if not np.isfinite(seconds) or seconds < 0.0:
        raise ValueError("timestamp must be finite and non-negative")
    return int(round(seconds * NANOSECONDS_PER_SECOND))


def split_nanoseconds(value: int) -> tuple[int, int]:
    """Return a ROS-compatible ``(sec, nanosec)`` pair."""

    timestamp = int(value)
    if timestamp < 0:
        raise ValueError("timestamp must be non-negative")
    return divmod(timestamp, NANOSECONDS_PER_SECOND)


@dataclass(frozen=True)
class TimedSample:
    """One message with both source-clock and host-receipt timestamps."""

    source_stamp_ns: int
    received_host_ns: int
    payload: Any

    def __post_init__(self) -> None:
        if int(self.source_stamp_ns) < 0:
            raise ValueError("source_stamp_ns must be non-negative")
        if int(self.received_host_ns) < 0:
            raise ValueError("received_host_ns must be non-negative")


@dataclass(frozen=True)
class MatchedSourcePair:
    """A one-to-one RGB/cloud pair selected in the source clock domain."""

    image: TimedSample
    cloud: TimedSample

    @property
    def source_delta_ns(self) -> int:
        return abs(int(self.image.source_stamp_ns) - int(self.cloud.source_stamp_ns))

    @property
    def host_receive_delta_ns(self) -> int:
        return abs(int(self.image.received_host_ns) - int(self.cloud.received_host_ns))


class SourceStampMatcher:
    """Bounded one-to-one nearest matcher for two source-timestamped streams.

    Matching is performed exclusively with ``source_stamp_ns``.  Host receipt
    time is retained only for latency/audit metadata and never affects which
    image and cloud are paired.
    """

    def __init__(self, *, max_delta_ns: int, queue_size: int = 40) -> None:
        if int(max_delta_ns) < 0:
            raise ValueError("max_delta_ns must be non-negative")
        if int(queue_size) < 1:
            raise ValueError("queue_size must be positive")
        self.max_delta_ns = int(max_delta_ns)
        self.queue_size = int(queue_size)
        self._images: list[TimedSample] = []
        self._clouds: list[TimedSample] = []
        self.dropped_images = 0
        self.dropped_clouds = 0

    @property
    def pending_images(self) -> int:
        return len(self._images)

    @property
    def pending_clouds(self) -> int:
        return len(self._clouds)

    def add_image(self, sample: TimedSample) -> MatchedSourcePair | None:
        self._images.append(sample)
        self._images.sort(key=lambda item: item.source_stamp_ns)
        self.dropped_images += self._trim(self._images)
        return self._pop_best_pair()

    def add_cloud(self, sample: TimedSample) -> MatchedSourcePair | None:
        self._clouds.append(sample)
        self._clouds.sort(key=lambda item: item.source_stamp_ns)
        self.dropped_clouds += self._trim(self._clouds)
        return self._pop_best_pair()

    def _trim(self, samples: list[TimedSample]) -> int:
        overflow = max(0, len(samples) - self.queue_size)
        if overflow:
            del samples[:overflow]
        return overflow

    def _pop_best_pair(self) -> MatchedSourcePair | None:
        if not self._images or not self._clouds:
            return None

        best: tuple[int, int, int] | None = None
        for image_index, image in enumerate(self._images):
            for cloud_index, cloud in enumerate(self._clouds):
                delta = abs(image.source_stamp_ns - cloud.source_stamp_ns)
                candidate = (delta, image_index, cloud_index)
                if best is None or candidate < best:
                    best = candidate

        if best is None or best[0] > self.max_delta_ns:
            self._discard_unmatchable_prefix()
            return None

        _, image_index, cloud_index = best
        image = self._images.pop(image_index)
        cloud = self._clouds.pop(cloud_index)
        return MatchedSourcePair(image=image, cloud=cloud)

    def _discard_unmatchable_prefix(self) -> None:
        """Drop only samples that are already too old for the opposite queue.

        This bounds latency when one stream stalls without using host receipt
        times in the matching decision.
        """

        while self._images and self._clouds:
            image_stamp = self._images[0].source_stamp_ns
            cloud_stamp = self._clouds[0].source_stamp_ns
            if image_stamp + self.max_delta_ns < cloud_stamp:
                self._images.pop(0)
                self.dropped_images += 1
            elif cloud_stamp + self.max_delta_ns < image_stamp:
                self._clouds.pop(0)
                self.dropped_clouds += 1
            else:
                break


@dataclass(frozen=True)
class SparseDepthProjection:
    """Result of projecting an XYZ cloud into an uncompleted depth image."""

    depth_m: np.ndarray
    input_points: int
    finite_points: int
    range_valid_points: int
    projected_in_bounds: int
    observed_pixels: int

    @property
    def z_buffer_collisions(self) -> int:
        return int(self.projected_in_bounds - self.observed_pixels)

    @property
    def coverage_ratio(self) -> float:
        return float(self.observed_pixels / max(1, self.depth_m.size))


def _optical_xyz(
    xyz: np.ndarray,
    axes: Literal["optical_right_down_forward", "camera_link_forward_left_up"],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if axes == "optical_right_down_forward":
        return xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if axes == "camera_link_forward_left_up":
        return -xyz[:, 1], -xyz[:, 2], xyz[:, 0]
    raise ValueError(f"unsupported point axes: {axes}")


def project_sparse_depth(
    xyz: np.ndarray,
    *,
    width: int,
    height: int,
    K: np.ndarray,
    point_axes: Literal[
        "optical_right_down_forward", "camera_link_forward_left_up"
    ] = "optical_right_down_forward",
    min_depth_m: float = 0.10,
    max_depth_m: float = 5.50,
) -> SparseDepthProjection:
    """Project camera XYZ points into a ``32FC1``-compatible depth array.

    The output is measured in metres.  Pixels without a measurement remain
    ``NaN``.  If multiple points round to the same pixel, a nearest-depth
    z-buffer is used.  No interpolation, dilation, or depth completion occurs.
    """

    image_width = int(width)
    image_height = int(height)
    if image_width <= 0 or image_height <= 0:
        raise ValueError("width and height must be positive")
    minimum = float(min_depth_m)
    maximum = float(max_depth_m)
    if not np.isfinite(minimum) or not np.isfinite(maximum):
        raise ValueError("depth limits must be finite")
    if minimum <= 0.0 or maximum <= minimum:
        raise ValueError("depth limits must satisfy 0 < min < max")

    matrix = np.asarray(K, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("K must be a finite 3x3 matrix")
    fx, fy = float(matrix[0, 0]), float(matrix[1, 1])
    cx, cy = float(matrix[0, 2]), float(matrix[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError("K focal lengths must be positive")

    points = np.asarray(xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("xyz must have shape (N,3) or wider")
    points = points[:, :3]
    input_count = int(points.shape[0])
    finite_mask = np.isfinite(points).all(axis=1)
    points = points[finite_mask]
    finite_count = int(points.shape[0])

    x_opt, y_opt, z_opt = _optical_xyz(points, point_axes)
    range_mask = (z_opt >= minimum) & (z_opt <= maximum)
    x_opt = x_opt[range_mask]
    y_opt = y_opt[range_mask]
    z_opt = z_opt[range_mask]
    range_count = int(z_opt.size)

    u = np.rint(fx * x_opt / z_opt + cx).astype(np.int64)
    v = np.rint(fy * y_opt / z_opt + cy).astype(np.int64)
    inside = (u >= 0) & (u < image_width) & (v >= 0) & (v < image_height)
    u = u[inside]
    v = v[inside]
    z_opt = z_opt[inside]
    projected_count = int(z_opt.size)

    flat_depth = np.full(image_width * image_height, np.inf, dtype=np.float32)
    if projected_count:
        flat_indices = v * image_width + u
        np.minimum.at(flat_depth, flat_indices, z_opt.astype(np.float32))
    unobserved = np.isinf(flat_depth)
    observed_count = int(flat_depth.size - np.count_nonzero(unobserved))
    flat_depth[unobserved] = np.nan
    depth = flat_depth.reshape(image_height, image_width)

    return SparseDepthProjection(
        depth_m=depth,
        input_points=input_count,
        finite_points=finite_count,
        range_valid_points=range_count,
        projected_in_bounds=projected_count,
        observed_pixels=observed_count,
    )


def build_pair_audit(
    *,
    sequence: int,
    pair: MatchedSourcePair,
    capture_host_ns: int,
    standardized_frame_id: str,
    rgb_topic: str,
    cloud_topic: str,
    output_topics: Mapping[str, str],
    calibration_sha256: str,
    projection: SparseDepthProjection,
) -> dict[str, Any]:
    """Build transport-neutral provenance for one standardized capture."""

    capture_sec, capture_nanosec = split_nanoseconds(capture_host_ns)
    image_sec, image_nanosec = split_nanoseconds(pair.image.source_stamp_ns)
    cloud_sec, cloud_nanosec = split_nanoseconds(pair.cloud.source_stamp_ns)
    return {
        "schema_version": "dream_s2_camera_pair/v1",
        "sequence": int(sequence),
        "pairing": {
            "clock_domain": "controller_source_stamp",
            "policy": "nearest_one_to_one_within_frozen_slop",
            "rgb_source_stamp": {
                "sec": image_sec,
                "nanosec": image_nanosec,
            },
            "cloud_source_stamp": {
                "sec": cloud_sec,
                "nanosec": cloud_nanosec,
            },
            "source_delta_sec": pair.source_delta_ns / NANOSECONDS_PER_SECOND,
            "rgb_received_host_ns": int(pair.image.received_host_ns),
            "cloud_received_host_ns": int(pair.cloud.received_host_ns),
            "host_receive_delta_sec": (
                pair.host_receive_delta_ns / NANOSECONDS_PER_SECOND
            ),
        },
        "capture_stamp": {
            "clock_domain": "host_wall_clock",
            "sec": capture_sec,
            "nanosec": capture_nanosec,
        },
        "source_topics": {
            "rgb": str(rgb_topic),
            "points": str(cloud_topic),
        },
        "output_topics": {str(key): str(value) for key, value in output_topics.items()},
        "standardized_frame_id": str(standardized_frame_id),
        "calibration_sha256": str(calibration_sha256),
        "depth": {
            "encoding": "32FC1",
            "unit": "meter",
            "invalid_value": "nan",
            "completion_applied": False,
            "input_points": int(projection.input_points),
            "finite_points": int(projection.finite_points),
            "range_valid_points": int(projection.range_valid_points),
            "projected_in_bounds": int(projection.projected_in_bounds),
            "observed_pixels": int(projection.observed_pixels),
            "z_buffer_collisions": int(projection.z_buffer_collisions),
            "coverage_ratio": float(projection.coverage_ratio),
        },
    }
