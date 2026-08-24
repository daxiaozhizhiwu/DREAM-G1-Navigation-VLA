"""Receding-horizon, coverage-driven next-best-view selection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .geometry import Camera, SurfaceGrid, astar_path, camera_pose_map, project_points


@dataclass(frozen=True)
class ViewCandidate:
    candidate_id: str
    side: str
    longitudinal_bin: int | None
    standoff_m: float
    pose_xyt: tuple[float, float, float]
    aim_xy: tuple[float, float]
    predicted_visible_indices: frozenset[int]
    predicted_coverage: float


@dataclass(frozen=True)
class NextViewDecision:
    selected: ViewCandidate | None
    path_xy: tuple[tuple[float, float], ...]
    path_length_m: float
    predicted_gain_indices: frozenset[int]
    predicted_gain_ratio: float
    score: float
    stop_reason: str | None
    audit: tuple[dict[str, Any], ...]


class ActiveViewPlanner:
    def __init__(
        self,
        *,
        camera: Camera,
        grid: SurfaceGrid,
        coarse_bounds_xyxy: Sequence[float],
        room_xyxy: Sequence[float],
        config: Mapping[str, Any],
    ):
        self.camera = camera
        self.grid = grid
        self.bounds = tuple(float(value) for value in coarse_bounds_xyxy)
        self.room = tuple(float(value) for value in room_xyxy)
        self.config = dict(config)
        clearance = float(config["robot_radius_m"]) + float(config["safety_margin_m"])
        x0, y0, x1, y1 = self.bounds
        self.inflated_obstacle = (
            x0 - clearance,
            y0 - clearance,
            x1 + clearance,
            y1 + clearance,
        )
        self.boundary_indices = self._boundary_indices()
        self.candidates = tuple(self._generate_candidates())
        if not self.candidates:
            raise RuntimeError("active planner generated no collision-free candidates")

    def _boundary_indices(self) -> frozenset[int]:
        ny, nx = self.grid.shape
        values: set[int] = set()
        for row in range(ny):
            for col in range(nx):
                if row <= 1 or col <= 1 or row >= ny - 2 or col >= nx - 2:
                    values.add(row * nx + col)
        return frozenset(values)

    @staticmethod
    def _sample_axis(lower: float, upper: float, spacing: float) -> np.ndarray:
        count = max(2, int(math.ceil((upper - lower) / spacing)) + 1)
        return np.linspace(lower, upper, count, dtype=np.float64)

    def _candidate(
        self,
        candidate_id: str,
        side: str,
        base_xy: tuple[float, float],
        aim_xy: tuple[float, float],
        standoff_m: float,
    ) -> ViewCandidate | None:
        yaw = math.atan2(aim_xy[1] - base_xy[1], aim_xy[0] - base_xy[0])
        pose = (float(base_xy[0]), float(base_xy[1]), yaw)
        rx0, ry0, rx1, ry1 = self.room
        if not (rx0 <= pose[0] <= rx1 and ry0 <= pose[1] <= ry1):
            return None
        ox0, oy0, ox1, oy1 = self.inflated_obstacle
        if ox0 <= pose[0] <= ox1 and oy0 <= pose[1] <= oy1:
            return None
        _uv, depth, visible = project_points(
            self.grid.points, camera_pose_map(pose, self.camera), self.camera
        )
        reference_height_m = float(
            self.config.get("reference_fine_object_height_m", 0.12)
        )
        minimum_height_px = float(
            self.config.get("minimum_reference_object_height_px", 0.0)
        )
        predicted_height_px = self.camera.fy * reference_height_m / np.maximum(
            depth, 1.0e-6
        )
        visible &= predicted_height_px >= minimum_height_px
        visible_indices = frozenset(np.flatnonzero(visible).astype(int).tolist())
        if len(visible_indices) < max(3, int(0.01 * self.grid.count)):
            return None
        return ViewCandidate(
            candidate_id=candidate_id,
            side=side,
            longitudinal_bin=self._longitudinal_bin(side, base_xy),
            standoff_m=float(standoff_m),
            pose_xyt=pose,
            aim_xy=(float(aim_xy[0]), float(aim_xy[1])),
            predicted_visible_indices=visible_indices,
            predicted_coverage=len(visible_indices) / self.grid.count,
        )

    def _longitudinal_bin(
        self, side: str, base_xy: tuple[float, float]
    ) -> int | None:
        """Return a geometry-derived bin, never a fixed waypoint ordinal."""
        if side not in {"north", "south"}:
            return None
        width = max(0.10, float(self.config.get("long_side_bin_size_m", 1.20)))
        return max(0, int(math.floor((float(base_xy[0]) - self.bounds[0]) / width)))

    def _generate_candidates(self) -> list[ViewCandidate]:
        x0, y0, x1, y1 = self.bounds
        spacing = float(self.config["candidate_spacing_m"])
        configured = self.config.get("candidate_standoffs_m")
        standoffs = (
            tuple(float(value) for value in configured)
            if isinstance(configured, Sequence) and not isinstance(configured, (str, bytes))
            else (float(self.config["standoff_m"]),)
        )
        standoffs = tuple(sorted(set(standoffs)))
        if not standoffs or any(value <= 0 for value in standoffs):
            raise ValueError("candidate standoffs must be positive")
        # Fixed camera pitch intersects the support after this horizontal run.
        run = (self.camera.height_m - self.grid.z_m) / max(
            math.tan(self.camera.downward_pitch_rad), 1.0e-6
        )
        values: list[ViewCandidate] = []
        multiple_rings = len(standoffs) > 1
        for ring_index, standoff in enumerate(standoffs):
            inward = max(0.18, run - standoff + self.camera.forward_offset_m)
            for side, base_y, aim_y in (
                ("north", y1 + standoff, max(y0, y1 - inward)),
                ("south", y0 - standoff, min(y1, y0 + inward)),
            ):
                for index, x in enumerate(
                    self._sample_axis(x0 + 0.18, x1 - 0.18, spacing)
                ):
                    candidate_id = (
                        f"{side}_r{ring_index:02d}_{index:02d}"
                        if multiple_rings
                        else f"{side}_{index:02d}"
                    )
                    candidate = self._candidate(
                        candidate_id,
                        side,
                        (float(x), base_y),
                        (float(x), aim_y),
                        standoff,
                    )
                    if candidate is not None:
                        values.append(candidate)
            for side, base_x, aim_x in (
                ("east", x1 + standoff, max(x0, x1 - inward)),
                ("west", x0 - standoff, min(x1, x0 + inward)),
            ):
                for index, y in enumerate(
                    self._sample_axis(y0 + 0.18, y1 - 0.18, spacing)
                ):
                    candidate_id = (
                        f"{side}_r{ring_index:02d}_{index:02d}"
                        if multiple_rings
                        else f"{side}_{index:02d}"
                    )
                    candidate = self._candidate(
                        candidate_id,
                        side,
                        (base_x, float(y)),
                        (aim_x, float(y)),
                        standoff,
                    )
                    if candidate is not None:
                        values.append(candidate)
        return values

    @property
    def maximum_single_view_coverage(self) -> float:
        return max(candidate.predicted_coverage for candidate in self.candidates)

    @property
    def maximum_reachable_coverage(self) -> float:
        visible: set[int] = set()
        for candidate in self.candidates:
            visible.update(candidate.predicted_visible_indices)
        return len(visible) / self.grid.count

    def select_next(
        self,
        *,
        current_xyt: Sequence[float],
        inspected_indices: set[int],
        attempts: Mapping[str, int],
        observed_long_side_bins: Mapping[str, set[int]] | None = None,
        reinspection_targets: Mapping[str, Sequence[float]] | None = None,
    ) -> NextViewDecision:
        observed_long_side_bins = observed_long_side_bins or {}
        reinspection_targets = reinspection_targets or {}
        required_sides = tuple(
            str(value)
            for value in self.config.get("required_long_sides", ("north", "south"))
        )
        required_bins = max(
            0, int(self.config.get("minimum_distinct_positions_per_long_side", 0))
        )
        audits: list[dict[str, Any]] = []
        best: tuple[
            float, ViewCandidate, list[list[float]], float, set[int], set[str]
        ] | None = None
        for candidate in self.candidates:
            attempted = int(attempts.get(candidate.candidate_id, 0))
            if attempted >= 2:
                continue
            gain = set(candidate.predicted_visible_indices) - inspected_indices
            gain_ratio = len(gain) / self.grid.count
            boundary_gain_ratio = len(gain & self.boundary_indices) / max(
                1, len(self.boundary_indices)
            )
            try:
                path, path_length = astar_path(
                    current_xyt[:2],
                    candidate.pose_xyt[:2],
                    room_xyxy=self.room,
                    obstacle_xyxy=self.inflated_obstacle,
                )
            except (RuntimeError, ValueError):
                continue
            retry_penalty = 0.45 * attempted
            seen_bins = set(observed_long_side_bins.get(candidate.side, set()))
            side_is_incomplete = (
                candidate.side in required_sides and len(seen_bins) < required_bins
            )
            is_new_required_bin = bool(
                side_is_incomplete
                and candidate.longitudinal_bin is not None
                and candidate.longitudinal_bin not in seen_bins
            )
            side_completion_bonus = (
                float(self.config.get("incomplete_long_side_bonus", 1.20))
                if side_is_incomplete
                else 0.0
            )
            new_bin_bonus = (
                float(self.config.get("new_long_side_bin_bonus", 0.80))
                if is_new_required_bin
                else 0.0
            )
            visible_reinspection_targets: set[str] = set()
            if reinspection_targets:
                target_ids = list(reinspection_targets)
                target_points = np.asarray(
                    [reinspection_targets[target_id] for target_id in target_ids],
                    dtype=np.float64,
                )
                _target_uv, target_depth, target_visible = project_points(
                    target_points,
                    camera_pose_map(candidate.pose_xyt, self.camera),
                    self.camera,
                )
                target_height_px = self.camera.fy * float(
                    self.config.get("reference_fine_object_height_m", 0.12)
                ) / np.maximum(target_depth, 1.0e-6)
                target_visible &= target_height_px >= float(
                    self.config.get("minimum_reference_object_height_px", 0.0)
                )
                visible_reinspection_targets = {
                    target_ids[index]
                    for index in np.flatnonzero(target_visible).astype(int).tolist()
                }
            reinspection_ratio = len(visible_reinspection_targets) / max(
                1, len(reinspection_targets)
            )
            reinspection_bonus = float(
                self.config.get("semantic_reinspection_bonus", 0.0)
            ) * reinspection_ratio
            score = (
                7.0 * gain_ratio
                + 1.4 * boundary_gain_ratio
                + side_completion_bonus
                + new_bin_bonus
                + reinspection_bonus
                - 0.055 * path_length
                - retry_penalty
            )
            audit = {
                "candidate_id": candidate.candidate_id,
                "side": candidate.side,
                "longitudinal_bin": candidate.longitudinal_bin,
                "standoff_m": candidate.standoff_m,
                "pose_xyt": list(candidate.pose_xyt),
                "predicted_visible_ratio": candidate.predicted_coverage,
                "predicted_gain_ratio": gain_ratio,
                "predicted_boundary_gain_ratio": boundary_gain_ratio,
                "path_length_m": path_length,
                "attempt_count": attempted,
                "side_is_incomplete": side_is_incomplete,
                "is_new_required_long_side_bin": is_new_required_bin,
                "side_completion_bonus": side_completion_bonus,
                "new_long_side_bin_bonus": new_bin_bonus,
                "visible_reinspection_target_ids": sorted(
                    visible_reinspection_targets
                ),
                "semantic_reinspection_ratio": reinspection_ratio,
                "semantic_reinspection_bonus": reinspection_bonus,
                "score": score,
            }
            audits.append(audit)
            identity = (
                score,
                candidate,
                path,
                path_length,
                gain,
                visible_reinspection_targets,
            )
            if best is None or score > best[0] + 1.0e-12 or (
                abs(score - best[0]) <= 1.0e-12
                and candidate.candidate_id < best[1].candidate_id
            ):
                best = identity
        audits.sort(key=lambda item: (-float(item["score"]), str(item["candidate_id"])))
        if best is None:
            return NextViewDecision(
                selected=None,
                path_xy=(),
                path_length_m=0.0,
                predicted_gain_indices=frozenset(),
                predicted_gain_ratio=0.0,
                score=-math.inf,
                stop_reason="no_reachable_candidate",
                audit=tuple(audits),
            )
        score, candidate, path, path_length, gain, visible_reinspection_targets = best
        minimum_gain = float(self.config["minimum_predicted_gain"])
        seen_bins = set(observed_long_side_bins.get(candidate.side, set()))
        required_side_evidence = bool(
            candidate.side in required_sides
            and len(seen_bins) < required_bins
            and candidate.longitudinal_bin is not None
            and candidate.longitudinal_bin not in seen_bins
            and int(attempts.get(candidate.candidate_id, 0)) == 0
        )
        semantic_reinspection_required = bool(
            visible_reinspection_targets
            and float(self.config.get("semantic_reinspection_bonus", 0.0)) > 0.0
            and int(attempts.get(candidate.candidate_id, 0)) == 0
        )
        if (
            len(gain) / self.grid.count < minimum_gain
            and not required_side_evidence
            and not semantic_reinspection_required
        ):
            return NextViewDecision(
                selected=None,
                path_xy=tuple(tuple(value) for value in path),
                path_length_m=path_length,
                predicted_gain_indices=frozenset(gain),
                predicted_gain_ratio=len(gain) / self.grid.count,
                score=score,
                stop_reason="marginal_information_gain_exhausted",
                audit=tuple(audits),
            )
        return NextViewDecision(
            selected=candidate,
            path_xy=tuple(tuple(value) for value in path),
            path_length_m=path_length,
            predicted_gain_indices=frozenset(gain),
            predicted_gain_ratio=len(gain) / self.grid.count,
            score=score,
            stop_reason=None,
            audit=tuple(audits),
        )


__all__ = ["ActiveViewPlanner", "NextViewDecision", "ViewCandidate"]
