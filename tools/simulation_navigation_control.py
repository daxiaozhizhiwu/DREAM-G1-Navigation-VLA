"""Pure command-arbitration helpers for the OmniGibson navigation proxy."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


class SensorRouteDeviationError(ValueError):
    """A delayed sensor route no longer starts near the live robot pose."""

    def __init__(
        self,
        distance_m: float,
        *,
        rejoin_goal_xy: np.ndarray,
        route_progress_m: float,
        route_length_m: float,
    ) -> None:
        super().__init__(
            "robot deviated too far from sensor navigation route: "
            f"{float(distance_m):.3f} m"
        )
        self.distance_m = float(distance_m)
        self.rejoin_goal_xy = (
            np.asarray(rejoin_goal_xy, dtype=np.float32).reshape(2)
        )
        self.route_progress_m = float(route_progress_m)
        self.route_length_m = float(route_length_m)


def select_initial_traversable_cell(
    traversable: np.ndarray,
    *,
    seed: int = 0,
    min_clearance_cells: int = 3,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select a deterministic high-clearance cell in the largest free component."""

    free = np.asarray(traversable, dtype=bool)
    if free.ndim != 2 or not np.any(free):
        raise ValueError("traversability map must contain at least one free cell")
    component_count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        free.astype(np.uint8), connectivity=4
    )
    if component_count <= 1:
        raise ValueError("traversability map has no connected free component")
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = int(np.argmax(areas)) + 1
    component = labels == largest_label
    clearance = cv2.distanceTransform(component.astype(np.uint8), cv2.DIST_L2, 5)
    required = max(1.0, float(min_clearance_cells))
    candidates = np.argwhere(component & (clearance >= required))
    if candidates.size == 0:
        best = float(np.max(clearance))
        candidates = np.argwhere(component & (clearance >= max(1.0, best - 1e-6)))
    rng = np.random.default_rng(int(seed))
    selected = candidates[int(rng.integers(0, len(candidates)))].astype(np.int64)
    return selected, {
        "policy": "largest_traversable_component_high_clearance",
        "connected_components": int(component_count - 1),
        "selected_component_label": largest_label,
        "selected_component_cells": int(stats[largest_label, cv2.CC_STAT_AREA]),
        "total_free_cells": int(np.count_nonzero(free)),
        "selected_map_cell": selected.astype(int).tolist(),
        "selected_clearance_cells": float(clearance[tuple(selected)]),
        "minimum_clearance_cells": int(min_clearance_cells),
        "random_seed": int(seed),
    }


def command_target_id(command: dict[str, Any] | None) -> str:
    target = (command or {}).get("target_object") or {}
    return str(target.get("object_id") or target.get("node_id") or "")


def sensor_route_step_target(
    command: dict[str, Any] | None,
    *,
    robot_xy: list[float] | np.ndarray,
    final_goal_xy: list[float] | np.ndarray,
    step_m: float,
    max_route_deviation_m: float = 0.40,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Select the next short-horizon target on DREAM's sensor-derived route.

    The simulation executor has a static floor NavMesh, which can incorrectly
    regard the space below a counter as traversable.  DREAM therefore sends
    the path from its fused sensor occupancy, and the executor advances only a
    short distance along that polyline instead of replanning directly to the
    final goal through high structures.
    """

    final_goal = np.asarray(final_goal_xy, dtype=np.float64).reshape(2)
    robot = np.asarray(robot_xy, dtype=np.float64).reshape(2)
    payload = command if isinstance(command, dict) else {}
    raw_route = payload.get("navigation_route_xy")
    if raw_route is None:
        return final_goal.astype(np.float32), {
            "route_available": False,
            "route_source": None,
            "route_intermediate": False,
            "route_target_xy": final_goal.astype(float).tolist(),
            "route_ground_truth_used": None,
        }
    try:
        route = np.asarray(raw_route, dtype=np.float64).reshape((-1, 2))
    except (TypeError, ValueError):
        route = np.empty((0, 2), dtype=np.float64)
    if (
        route.shape[0] == 0
        or not np.all(np.isfinite(route))
        or not np.all(np.isfinite(robot))
        or not np.all(np.isfinite(final_goal))
    ):
        raise ValueError("sensor navigation route is malformed")
    if payload.get("navigation_route_ground_truth_used") is not False:
        raise ValueError("sensor navigation route provenance is invalid")
    step_distance = float(step_m)
    maximum_deviation = float(max_route_deviation_m)
    if (
        not math.isfinite(step_distance)
        or step_distance <= 0.0
        or not math.isfinite(maximum_deviation)
        or maximum_deviation <= 0.0
    ):
        raise ValueError("route execution thresholds must be finite and positive")

    if route.shape[0] == 1:
        route = np.vstack([route, final_goal.reshape(1, 2)])
    elif float(np.linalg.norm(route[-1] - final_goal)) > 1.0e-4:
        raise ValueError("sensor navigation route does not terminate at final goal")

    segments = route[1:] - route[:-1]
    lengths = np.linalg.norm(segments, axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    best_distance = float("inf")
    best_progress = 0.0
    best_projection = route[0].copy()
    for index, (start, segment, length) in enumerate(
        zip(route[:-1], segments, lengths)
    ):
        if float(length) <= 1.0e-9:
            projection = start
            alpha = 0.0
        else:
            alpha = float(
                np.clip(
                    np.dot(robot - start, segment) / float(length * length),
                    0.0,
                    1.0,
                )
            )
            projection = start + alpha * segment
        distance = float(np.linalg.norm(robot - projection))
        progress = float(cumulative[index] + alpha * length)
        if distance < best_distance - 1.0e-9 or (
            math.isclose(distance, best_distance, abs_tol=1.0e-9)
            and progress > best_progress
        ):
            best_distance = distance
            best_progress = progress
            best_projection = projection.copy()
    # A delayed command may start slightly beside its sensor-derived route.
    # Advancing a full ``step_m`` along the route in addition to that lateral
    # correction can make the actual keyframe displacement exceed ``step_m``
    # (observed as a 0.558 m jump for a nominal 0.3 m step).  Rejoin first when
    # the route is farther away than one step; otherwise spend part of the
    # Euclidean step budget on the lateral correction.
    if best_distance > min(maximum_deviation, step_distance):
        raise SensorRouteDeviationError(
            best_distance,
            rejoin_goal_xy=best_projection,
            route_progress_m=best_progress,
            route_length_m=float(cumulative[-1]),
        )

    total_length = float(cumulative[-1])
    longitudinal_budget = math.sqrt(
        max(0.0, step_distance * step_distance - best_distance * best_distance)
    )
    target_progress = min(total_length, best_progress + longitudinal_budget)
    target = route[-1].copy()
    target_index = int(route.shape[0] - 1)
    for index, length in enumerate(lengths):
        if target_progress > float(cumulative[index + 1]) + 1.0e-9:
            continue
        if float(length) <= 1.0e-9:
            target = route[index + 1].copy()
        else:
            alpha = float(
                np.clip(
                    (target_progress - float(cumulative[index]))
                    / float(length),
                    0.0,
                    1.0,
                )
            )
            target = route[index] + alpha * segments[index]
        target_index = index + 1
        break
    remaining = max(0.0, total_length - target_progress)
    return target.astype(np.float32), {
        "route_available": True,
        "route_source": str(
            payload.get("navigation_route_source")
            or "sensor_occupancy"
        ),
        "route_ground_truth_used": False,
        "route_point_count": int(route.shape[0]),
        "route_length_m": total_length,
        "route_nearest_distance_m": best_distance,
        "route_lateral_correction_budget_m": best_distance,
        "route_longitudinal_step_budget_m": longitudinal_budget,
        "route_progress_before_step_m": best_progress,
        "route_target_progress_m": target_progress,
        "route_remaining_after_step_m": remaining,
        "route_target_index": target_index,
        "route_target_xy": target.astype(float).tolist(),
        "route_intermediate": bool(remaining > 1.0e-6),
    }


def navigation_arrival_policy(
    *,
    frontier_arrival_distance_m: float,
    inspection_arrival_distance_m: float,
) -> dict[str, Any]:
    """Validate and expose the command-specific navigation arrival contract.

    Fine-grained inspection captures are sensitive to small base-pose errors,
    whereas an ordinary exploration frontier only needs to place the robot near
    the requested map cell. Keep those tolerances independent and fail closed
    if a configuration accidentally makes inspection no stricter than frontier
    exploration.
    """

    frontier_distance = float(frontier_arrival_distance_m)
    inspection_distance = float(inspection_arrival_distance_m)
    for name, value in (
        ("frontier_arrival_distance_m", frontier_distance),
        ("inspection_arrival_distance_m", inspection_distance),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be a finite positive distance")
    if inspection_distance >= frontier_distance:
        raise ValueError(
            "inspection_arrival_distance_m must be strictly smaller than "
            "frontier_arrival_distance_m"
        )
    return {
        "schema_version": "dream/navigation-arrival-policy/v2",
        "frontier_arrival_distance_m": frontier_distance,
        "inspection_arrival_distance_m": inspection_distance,
        # A current robot pose may be a better fixture viewpoint than the
        # exact requested map cell.  The shared fixture-view contract decides
        # whether that pose is safe to capture from; this ordinary navigation
        # radius is only an outer bound on how far it may deviate from the
        # executable goal.  Legacy commands without projection context keep
        # the strict inspection radius above.
        "inspection_contract_outer_distance_m": frontier_distance,
        "inspection_command_mode": "inspect_support_object",
        "inspection_is_stricter": True,
    }


def navigation_arrival_decision(
    command: dict[str, Any] | None,
    *,
    robot_xy: list[float] | np.ndarray,
    executed_goal_xy: list[float] | np.ndarray,
    policy: dict[str, Any],
    projection_failed: bool = False,
    actual_pose_projection_decision: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return an auditable reached decision at the robot's actual base pose.

    Inspection commands carrying an executor projection context are gated by
    the same fixture-view contract used by the planner and projected-goal
    executor.  This permits capture at a small residual (for example 0.14 m)
    when the *actual* pose still preserves free-space, line-of-sight, surface
    coverage, projected area, and image margins, avoiding an artificial
    position cycle around an otherwise valid viewpoint.

    A present context without a valid actual-pose decision fails closed.
    Legacy commands with no context retain the strict inspection distance
    fallback and cannot silently acquire the more permissive outer radius.
    """

    payload = command if isinstance(command, dict) else {}
    mode = str(payload.get("mode") or "frontier_exploration")
    inspection = mode == str(policy["inspection_command_mode"])
    projection_context_available = isinstance(
        payload.get("executor_projection_validation_context"), dict
    )
    actual_decision = (
        actual_pose_projection_decision
        if isinstance(actual_pose_projection_decision, dict)
        else {}
    )
    actual_contract = actual_decision.get("projected_fixture_view_contract")
    actual_contract = actual_contract if isinstance(actual_contract, dict) else None

    contract_gated_inspection = bool(inspection and projection_context_available)
    if contract_gated_inspection:
        threshold_key = "inspection_contract_outer_distance_m"
    elif inspection:
        threshold_key = "inspection_arrival_distance_m"
    else:
        threshold_key = "frontier_arrival_distance_m"
    threshold = float(policy[threshold_key])
    robot = np.asarray(robot_xy, dtype=np.float64).reshape(2)
    goal = np.asarray(executed_goal_xy, dtype=np.float64).reshape(2)
    residual = float(np.linalg.norm(robot - goal))
    distance_gate_passed = bool(residual <= threshold)

    actual_contract_passed = bool(
        contract_gated_inspection
        and actual_decision.get("accepted") is True
        and actual_contract is not None
        and actual_contract.get("passed") is True
        and actual_contract.get("reason") == "projected_fixture_view_valid"
        and actual_contract.get("ground_truth_used") is False
    )
    if contract_gated_inspection:
        view_gate_passed = actual_contract_passed
        gate_source = (
            "actual_pose_fixture_view_contract"
            if actual_contract is not None
            else "actual_pose_fixture_view_contract_missing_decision"
        )
        arrival_policy = "actual_pose_fixture_view_contract"
    else:
        view_gate_passed = True
        gate_source = (
            "strict_inspection_distance_fallback_no_projection_context"
            if inspection
            else "frontier_distance"
        )
        arrival_policy = (
            "strict_inspection_capture"
            if inspection
            else "frontier_exploration"
        )
    reached = bool(
        not projection_failed
        and distance_gate_passed
        and view_gate_passed
    )
    return {
        "schema_version": "dream/navigation-arrival-decision/v2",
        "command_mode": mode,
        "distance_to_executed_goal_m": residual,
        "arrival_distance_threshold_m": threshold,
        "arrival_distance_threshold_source": threshold_key,
        "arrival_policy": arrival_policy,
        "arrival_gate_source": gate_source,
        "distance_gate_passed": distance_gate_passed,
        "projection_context_available": projection_context_available,
        "actual_pose_projection_accepted": (
            actual_decision.get("accepted")
            if contract_gated_inspection
            else None
        ),
        "actual_pose_projection_decision_reason": (
            actual_decision.get("reason")
            if contract_gated_inspection
            else None
        ),
        "actual_pose_fixture_view_contract_passed": (
            actual_contract_passed
            if contract_gated_inspection
            else None
        ),
        "actual_pose_fixture_view_contract": (
            actual_contract
            if contract_gated_inspection
            else None
        ),
        "actual_pose_executed_goal_yaw_rad": (
            actual_decision.get("executed_goal_yaw_rad")
            if actual_contract_passed
            else None
        ),
        "projection_failed": bool(projection_failed),
        "reached": reached,
    }


def should_preempt_navigation_command(
    active: dict[str, Any] | None,
    incoming: dict[str, Any] | None,
) -> bool:
    """Return whether a newly published command should replace an active goal."""

    if not incoming or not incoming.get("ok") or not isinstance(incoming.get("goal_xyt"), list):
        return False
    if active is None:
        return True
    active_priority = int(active.get("priority", 0))
    incoming_priority = int(incoming.get("priority", 0))
    if incoming_priority > active_priority:
        return True
    if incoming_priority < active_priority or incoming_priority < 100:
        return False
    active_target = command_target_id(active)
    incoming_target = command_target_id(incoming)
    if (
        active_target
        and incoming_target == active_target
        and int(incoming.get("obs_id", -1)) > int(active.get("obs_id", -1))
    ):
        # Refresh an inspection route from the latest fused sensor occupancy
        # even when its final viewpoint is unchanged. This lets newly observed
        # counter/shelf geometry replace a stale path before the executor
        # reaches it.
        if (
            isinstance(incoming.get("navigation_route_xy"), list)
            and incoming.get("navigation_route_ground_truth_used") is False
        ):
            return True
        active_goal = active.get("goal_xyt") or []
        incoming_goal = incoming.get("goal_xyt") or []
        if len(active_goal) >= 2 and len(incoming_goal) >= 2:
            changed_distance = math.dist(
                [float(active_goal[0]), float(active_goal[1])],
                [float(incoming_goal[0]), float(incoming_goal[1])],
            )
            if changed_distance >= 0.10 or incoming.get("goal_id") != active.get("goal_id"):
                return True
    return bool(
        active_target
        and incoming_target
        and active_target != incoming_target
        and int(incoming.get("obs_id", -1)) > int(active.get("obs_id", -1))
    )


@dataclass
class NavigationProgressMonitor:
    """Detect a stalled or oscillating navigation command over a sliding window."""

    window_frames: int = 8
    min_path_progress_m: float = 0.08
    min_net_displacement_m: float = 0.12
    max_oscillation_ratio: float = 0.25
    _command_key: str = ""
    _positions: deque[np.ndarray] = field(default_factory=deque)
    _remaining_distances: deque[float] = field(default_factory=deque)

    def reset(self, command_key: str = "") -> None:
        self._command_key = str(command_key)
        self._positions.clear()
        self._remaining_distances.clear()

    def update(
        self,
        *,
        command_key: str,
        robot_xy: list[float] | np.ndarray,
        remaining_path_distance_m: float | None,
    ) -> dict[str, Any]:
        key = str(command_key)
        if key != self._command_key:
            self.reset(key)
        # ``robot_xy`` is commonly a view into a mutable pose vector. Keep an
        # immutable sample; otherwise every historical entry changes in place
        # and a moving robot is falsely classified as stationary.
        position = np.asarray(robot_xy, dtype=np.float32).reshape(2).copy()
        remaining = (
            float(remaining_path_distance_m)
            if remaining_path_distance_m is not None
            and math.isfinite(float(remaining_path_distance_m))
            else math.nan
        )
        self._positions.append(position)
        self._remaining_distances.append(remaining)
        limit = max(2, int(self.window_frames))
        while len(self._positions) > limit:
            self._positions.popleft()
            self._remaining_distances.popleft()

        result: dict[str, Any] = {
            "failed": False,
            "reason": None,
            "window_samples": len(self._positions),
        }
        if len(self._positions) < limit:
            return result

        positions = list(self._positions)
        step_distances = [
            float(np.linalg.norm(positions[index] - positions[index - 1]))
            for index in range(1, len(positions))
        ]
        travelled = float(sum(step_distances))
        net_displacement = float(np.linalg.norm(positions[-1] - positions[0]))
        oscillation_ratio = net_displacement / max(travelled, 1e-6)
        finite_remaining = [value for value in self._remaining_distances if math.isfinite(value)]
        path_progress = (
            float(finite_remaining[0] - min(finite_remaining))
            if len(finite_remaining) >= 2
            else 0.0
        )
        little_path_progress = path_progress < float(self.min_path_progress_m)
        little_net_motion = net_displacement < float(self.min_net_displacement_m)
        oscillating = travelled >= float(self.min_net_displacement_m) and oscillation_ratio < float(
            self.max_oscillation_ratio
        )
        failed = little_path_progress and (little_net_motion or oscillating)
        result.update(
            {
                "failed": bool(failed),
                "reason": "navigation_no_progress" if failed else None,
                "path_progress_m": path_progress,
                "net_displacement_m": net_displacement,
                "travelled_distance_m": travelled,
                "oscillation_ratio": oscillation_ratio,
                "little_net_motion": bool(little_net_motion),
                "oscillating": bool(oscillating),
            }
        )
        return result
