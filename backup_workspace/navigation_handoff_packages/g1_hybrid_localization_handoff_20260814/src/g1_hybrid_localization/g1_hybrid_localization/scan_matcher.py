"""Pure 2-D scan matching primitives used by the hybrid localizer.

The module deliberately has no ROS dependency so the geometry and scoring can
be regression-tested on the development workstation.
"""

from dataclasses import dataclass
import math
from typing import Callable, Iterable, Optional, Tuple

import cv2
import numpy as np


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def compose(a: Tuple[float, float, float],
            b: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Return the SE(2) composition ``a * b``."""
    cosine = math.cos(a[2])
    sine = math.sin(a[2])
    return (
        a[0] + cosine * b[0] - sine * b[1],
        a[1] + sine * b[0] + cosine * b[1],
        wrap_angle(a[2] + b[2]),
    )


def inverse(pose: Tuple[float, float, float]) -> Tuple[float, float, float]:
    cosine = math.cos(pose[2])
    sine = math.sin(pose[2])
    return (
        -cosine * pose[0] - sine * pose[1],
        sine * pose[0] - cosine * pose[1],
        wrap_angle(-pose[2]),
    )


def interpolate(a: Tuple[float, float, float],
                b: Tuple[float, float, float], alpha: float
                ) -> Tuple[float, float, float]:
    alpha = min(1.0, max(0.0, float(alpha)))
    return (
        a[0] + alpha * (b[0] - a[0]),
        a[1] + alpha * (b[1] - a[1]),
        wrap_angle(a[2] + alpha * wrap_angle(b[2] - a[2])),
    )


def interpolate_stamped_pose(samples, target_time: float):
    """Return an SE(2) pose at ``target_time`` and maximum supporting-sample time skew."""
    samples = tuple(samples)
    if not samples:
        return None, float('inf')
    target_time = float(target_time)
    for source_time, pose in samples:
        if source_time == target_time:
            return pose, 0.0
    if target_time <= samples[0][0]:
        return samples[0][1], samples[0][0] - target_time
    if target_time >= samples[-1][0]:
        return samples[-1][1], target_time - samples[-1][0]
    for (time0, pose0), (time1, pose1) in zip(samples, samples[1:]):
        if time0 <= target_time <= time1:
            duration = max(1.0e-9, time1 - time0)
            alpha = (target_time - time0) / duration
            return interpolate(pose0, pose1, alpha), max(
                target_time - time0, time1 - target_time)
    return samples[-1][1], abs(target_time - samples[-1][0])


@dataclass(frozen=True)
class SearchWindow:
    linear: float
    angular: float
    linear_step: float
    angular_step: float


@dataclass(frozen=True)
class MatchResult:
    pose: Tuple[float, float, float]
    score: float
    inlier_ratio: float
    coverage: float
    free_space_violation: float = 0.0
    # Difference between the best objective and the best geometrically
    # distinct coarse hypothesis. A small value means the scan is ambiguous
    # (typically parallel/repeated corridors) even if its raw score is high.
    objective_margin: float = float('inf')


class DistanceFieldMap:
    """Obstacle distance field retaining the OccupancyGrid origin transform."""

    def __init__(self, cells: Iterable[int], width: int, height: int,
                 resolution: float, origin: Tuple[float, float, float],
                 occupancy_threshold: int = 50,
                 maximum_distance: float = 1.0):
        self.width = int(width)
        self.height = int(height)
        self.resolution = float(resolution)
        self.origin = tuple(float(value) for value in origin)
        if self.width <= 0 or self.height <= 0 or self.resolution <= 0.0:
            raise ValueError('map geometry must be positive')
        data = np.asarray(list(cells), dtype=np.int16)
        if data.size != self.width * self.height:
            raise ValueError('map data length does not match geometry')
        data = data.reshape(self.height, self.width)
        self.known = data >= 0
        self.occupied = data >= int(occupancy_threshold)
        if not np.any(self.occupied):
            raise ValueError('static localization map has no occupied cells')
        distance_input = np.full(data.shape, 255, dtype=np.uint8)
        distance_input[self.occupied] = 0
        distance_cells = cv2.distanceTransform(
            distance_input, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        self.distance = np.minimum(
            distance_cells * self.resolution, float(maximum_distance))

    def sample(self, x: np.ndarray, y: np.ndarray,
               invalid_distance: float) -> Tuple[np.ndarray, np.ndarray]:
        """Nearest-cell distance and known-map mask for map-frame points."""
        dx = np.asarray(x, dtype=np.float64) - self.origin[0]
        dy = np.asarray(y, dtype=np.float64) - self.origin[1]
        cosine = math.cos(self.origin[2])
        sine = math.sin(self.origin[2])
        local_x = cosine * dx + sine * dy
        local_y = -sine * dx + cosine * dy
        gx = np.floor(local_x / self.resolution).astype(np.int64)
        gy = np.floor(local_y / self.resolution).astype(np.int64)
        inside = (
            (gx >= 0) & (gx < self.width) &
            (gy >= 0) & (gy < self.height)
        )
        values = np.full(gx.shape, float(invalid_distance), dtype=np.float64)
        known = np.zeros(gx.shape, dtype=bool)
        if np.any(inside):
            values[inside] = self.distance[gy[inside], gx[inside]]
            known[inside] = self.known[gy[inside], gx[inside]]
        return values, known

    def sample_occupied(
            self, x: np.ndarray,
            y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return occupied and known masks for map-frame points."""
        dx = np.asarray(x, dtype=np.float64) - self.origin[0]
        dy = np.asarray(y, dtype=np.float64) - self.origin[1]
        cosine = math.cos(self.origin[2])
        sine = math.sin(self.origin[2])
        local_x = cosine * dx + sine * dy
        local_y = -sine * dx + cosine * dy
        gx = np.floor(local_x / self.resolution).astype(np.int64)
        gy = np.floor(local_y / self.resolution).astype(np.int64)
        inside = (
            (gx >= 0) & (gx < self.width) &
            (gy >= 0) & (gy < self.height)
        )
        occupied = np.zeros(gx.shape, dtype=bool)
        known = np.zeros(gx.shape, dtype=bool)
        if np.any(inside):
            occupied[inside] = self.occupied[gy[inside], gx[inside]]
            known[inside] = self.known[gy[inside], gx[inside]]
        return occupied, known


class CorrelativeScanMatcher:
    def __init__(self, distance_field: DistanceFieldMap,
                 hit_sigma: float = 0.15, inlier_distance: float = 0.25,
                 minimum_coverage: float = 0.55,
                 free_space_weight: float = 0.50):
        self.map = distance_field
        self.hit_sigma = float(hit_sigma)
        self.inlier_distance = float(inlier_distance)
        self.minimum_coverage = float(minimum_coverage)
        self.free_space_weight = float(free_space_weight)
        if self.hit_sigma <= 0.0 or self.inlier_distance <= 0.0:
            raise ValueError('matcher distances must be positive')

    @staticmethod
    def _offsets(radius: float, step: float) -> np.ndarray:
        if radius <= 0.0:
            return np.asarray([0.0])
        count = int(math.floor(radius / step + 1.0e-9))
        return np.arange(-count, count + 1, dtype=np.float64) * step

    def _score(self, points: np.ndarray,
               pose: Tuple[float, float, float]
               ) -> Tuple[float, float, float, float]:
        cosine = math.cos(pose[2])
        sine = math.sin(pose[2])
        x = pose[0] + cosine * points[:, 0] - sine * points[:, 1]
        y = pose[1] + sine * points[:, 0] + cosine * points[:, 1]
        distances, known = self.map.sample(
            x, y, invalid_distance=max(1.0, 4.0 * self.inlier_distance))
        coverage = float(np.mean(known))
        likelihood = np.exp(
            -0.5 * np.square(distances / self.hit_sigma))
        likelihood[~known] = 0.0
        inliers = known & (distances <= self.inlier_distance)
        inlier_ratio = float(np.mean(inliers))
        raw_score = 0.65 * inlier_ratio + 0.35 * float(np.mean(likelihood))
        coverage_gate = min(1.0, coverage / max(self.minimum_coverage, 1e-6))
        # A hit-only objective is ambiguous in corridors: a scan can land on a
        # farther parallel wall even though its rays cross a nearer wall.  Use
        # several samples before every endpoint and the distance field (rather
        # than exact occupied cells) so thin map walls cannot fall between
        # samples unnoticed.
        fractions = np.linspace(0.10, 0.90, 9, dtype=np.float64)
        free_x = (pose[0] + cosine * points[:, 0, None] * fractions -
                  sine * points[:, 1, None] * fractions)
        free_y = (pose[1] + sine * points[:, 0, None] * fractions +
                  cosine * points[:, 1, None] * fractions)
        free_distances, known_free = self.map.sample(
            free_x.reshape(-1), free_y.reshape(-1), invalid_distance=1.0)
        clearance = max(0.08, 1.5 * self.map.resolution)
        occupied_free = free_distances <= clearance
        known_count = int(np.count_nonzero(known_free))
        free_space_violation = (
            float(np.count_nonzero(occupied_free & known_free)) / known_count
            if known_count else 1.0)
        score = max(
            0.0,
            raw_score * coverage_gate -
            self.free_space_weight * free_space_violation)
        return score, inlier_ratio, coverage, free_space_violation

    def _endpoint_scores(self, points: np.ndarray, poses: np.ndarray
                         ) -> np.ndarray:
        """Vectorized inexpensive score used only to shortlist hypotheses."""
        output = np.empty(len(poses), dtype=np.float64)
        # Bound temporary arrays when a wide initial search spans the map.
        for start in range(0, len(poses), 256):
            batch = poses[start:start + 256]
            cosine = np.cos(batch[:, 2])[:, None]
            sine = np.sin(batch[:, 2])[:, None]
            x = (batch[:, 0, None] + cosine * points[None, :, 0] -
                 sine * points[None, :, 1])
            y = (batch[:, 1, None] + sine * points[None, :, 0] +
                 cosine * points[None, :, 1])
            distances, known = self.map.sample(
                x, y, invalid_distance=max(
                    1.0, 4.0 * self.inlier_distance))
            coverage = np.mean(known, axis=1)
            likelihood = np.exp(
                -0.5 * np.square(distances / self.hit_sigma))
            likelihood[~known] = 0.0
            inliers = np.mean(
                known & (distances <= self.inlier_distance), axis=1)
            raw = 0.65 * inliers + 0.35 * np.mean(likelihood, axis=1)
            gate = np.minimum(
                1.0, coverage / max(self.minimum_coverage, 1.0e-6))
            output[start:start + len(batch)] = raw * gate
        return output

    @staticmethod
    def _distinct(a, b, linear=0.40, angular=math.radians(8.0)):
        return (
            math.hypot(a[0] - b[0], a[1] - b[1]) >= linear or
            abs(wrap_angle(a[2] - b[2])) >= angular
        )

    def search(
            self, points: np.ndarray,
            prediction: Tuple[float, float, float],
            coarse: SearchWindow, fine: SearchWindow,
            translation_prior_weight: float = 0.0,
            yaw_prior_weight: float = 0.0,
            pose_validator: Optional[
                Callable[[Tuple[float, float, float]], bool]
            ] = None) -> MatchResult:
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
            raise ValueError('at least three planar scan points are required')

        def run(center, window):
            best = MatchResult(center, -1.0, 0.0, 0.0)
            best_objective = -float('inf')
            second_objective = -float('inf')

            yaw_offsets = self._offsets(
                window.angular, window.angular_step)
            linear_offsets = self._offsets(
                window.linear, window.linear_step)
            candidate_count = (
                len(yaw_offsets) * len(linear_offsets) ** 2)

            if candidate_count <= 5000:
                candidates = [
                    (center[0] + float(dx), center[1] + float(dy),
                     wrap_angle(center[2] + float(dyaw)))
                    for dyaw in yaw_offsets
                    for dx in linear_offsets
                    for dy in linear_offsets
                ]
                if pose_validator is not None:
                    candidates = [
                        pose for pose in candidates
                        if pose_validator(pose)
                    ]
            else:
                # Wide initialization cannot afford full ray scoring at every
                # grid cell. Rank all hypotheses using vectorized endpoint
                # likelihood, then retain spatially diverse candidates for
                # the exact endpoint + free-space objective.
                all_candidates = np.asarray([
                    (center[0] + float(dx), center[1] + float(dy),
                     wrap_angle(center[2] + float(dyaw)))
                    for dyaw in yaw_offsets
                    for dx in linear_offsets
                    for dy in linear_offsets
                ], dtype=np.float64)
                if pose_validator is not None:
                    feasible = np.asarray([
                        pose_validator(tuple(float(value) for value in pose))
                        for pose in all_candidates
                    ], dtype=bool)
                    all_candidates = all_candidates[feasible]
                if not len(all_candidates):
                    return MatchResult(
                        center, 0.0, 0.0, 0.0, 1.0, 0.0)
                endpoint = self._endpoint_scores(points, all_candidates)
                innovation_distance = np.hypot(
                    all_candidates[:, 0] - prediction[0],
                    all_candidates[:, 1] - prediction[1])
                innovation_yaw = np.abs(np.arctan2(
                    np.sin(all_candidates[:, 2] - prediction[2]),
                    np.cos(all_candidates[:, 2] - prediction[2])))
                approximate = (
                    endpoint -
                    float(translation_prior_weight) * innovation_distance -
                    float(yaw_prior_weight) * innovation_yaw)
                shortlist_size = min(512, len(all_candidates))
                shortlist = np.argpartition(
                    approximate, -shortlist_size)[-shortlist_size:]
                shortlist = shortlist[
                    np.argsort(approximate[shortlist])[::-1]]
                candidates = []
                for index in shortlist:
                    pose = tuple(float(value)
                                 for value in all_candidates[index])
                    if all(self._distinct(pose, kept, 0.20,
                                          math.radians(4.0))
                           for kept in candidates):
                        candidates.append(pose)
                    if len(candidates) >= 48:
                        break

            if not candidates:
                return MatchResult(
                    center, 0.0, 0.0, 0.0, 1.0, 0.0)
            evaluated = []
            for pose in candidates:
                score, inliers, coverage, violation = self._score(
                    points, pose)
                innovation_distance = math.hypot(
                    pose[0] - prediction[0], pose[1] - prediction[1])
                innovation_yaw = abs(wrap_angle(
                    pose[2] - prediction[2]))
                objective = (
                    score -
                    float(translation_prior_weight) * innovation_distance -
                    float(yaw_prior_weight) * innovation_yaw)
                evaluated.append((objective, pose, score, inliers,
                                  coverage, violation))
                if objective > best_objective:
                    best = MatchResult(
                        pose, score, inliers, coverage, violation)
                    best_objective = objective

            for objective, pose, *_ in evaluated:
                if self._distinct(pose, best.pose):
                    second_objective = max(second_objective, objective)
            margin = (
                best_objective - second_objective
                if math.isfinite(second_objective) else float('inf'))
            return MatchResult(
                best.pose, best.score, best.inlier_ratio, best.coverage,
                best.free_space_violation, margin)

        coarse_result = run(prediction, coarse)
        fine_result = run(coarse_result.pose, fine)
        # Fine neighbors are intentionally similar and therefore do not
        # measure global ambiguity. Preserve the distinct coarse margin.
        return MatchResult(
            fine_result.pose, fine_result.score, fine_result.inlier_ratio,
            fine_result.coverage, fine_result.free_space_violation,
            coarse_result.objective_margin)
