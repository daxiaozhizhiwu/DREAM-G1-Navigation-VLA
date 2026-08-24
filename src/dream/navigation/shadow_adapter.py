"""Fail-closed helpers for the G1 navigation zero-motion shadow bridge.

This module intentionally has no ROS imports.  It converts an approved ROS
occupancy map into DREAM's x/y grid convention, validates queued goals against
the navigation planner's map contract, and provides an audit-only backend for
``NavigationExecutor``.  The backend can record what would have been sent, but
it has no transport capable of sending a robot command.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from .executor import NavigationGoal
from .frontier_policy import FrontierPolicyConfig, recommend_frontier_goal


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * float(percentile) / 100.0
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


class StreamWindow:
    """Thread-safe sliding receive/gap/age statistics for one ROS topic."""

    def __init__(
        self,
        *,
        stale_after_sec: float,
        minimum_rate_hz: float = 0.0,
        window_sec: float = 60.0,
        max_samples: int = 8192,
    ) -> None:
        self.stale_after_sec = max(0.0, float(stale_after_sec))
        self.minimum_rate_hz = max(0.0, float(minimum_rate_hz))
        self.window_sec = max(1.0, float(window_sec))
        self._receives: deque[float] = deque(maxlen=max(2, int(max_samples)))
        self._gaps: deque[tuple[float, float]] = deque(maxlen=max(2, int(max_samples)))
        self._header_ages: deque[tuple[float, float]] = deque(
            maxlen=max(2, int(max_samples))
        )
        self._processing_ms: deque[tuple[float, float]] = deque(
            maxlen=max(2, int(max_samples))
        )
        self._total_messages = 0
        self._max_gap_ever_sec = 0.0
        self._last_receive_wall: float | None = None
        self._last_receive_mono: float | None = None
        self._last_header_stamp: float | None = None
        self._lock = threading.Lock()

    def record(
        self,
        *,
        receive_wall: float,
        receive_mono: float,
        header_stamp: float | None = None,
        processing_ms: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            gap = None
            if self._last_receive_mono is not None:
                gap = max(0.0, float(receive_mono) - self._last_receive_mono)
                self._gaps.append((float(receive_mono), gap))
                self._max_gap_ever_sec = max(self._max_gap_ever_sec, gap)
            self._receives.append(float(receive_mono))
            self._total_messages += 1
            self._last_receive_wall = float(receive_wall)
            self._last_receive_mono = float(receive_mono)
            age = None
            if header_stamp is not None and float(header_stamp) > 0.0:
                self._last_header_stamp = float(header_stamp)
                age = float(receive_wall) - float(header_stamp)
                self._header_ages.append((float(receive_mono), age))
            if processing_ms is not None and math.isfinite(float(processing_ms)):
                self._processing_ms.append(
                    (float(receive_mono), max(0.0, float(processing_ms)))
                )
            self._trim(float(receive_mono))
            return {
                "receive_sequence": self._total_messages,
                "gap_sec": gap,
                "header_age_sec": age,
            }

    def _trim(self, now_mono: float) -> None:
        cutoff = float(now_mono) - self.window_sec
        while self._receives and self._receives[0] < cutoff:
            self._receives.popleft()
        for samples in (self._gaps, self._header_ages, self._processing_ms):
            while samples and samples[0][0] < cutoff:
                samples.popleft()

    def summary(self, *, now_mono: float | None = None) -> dict[str, Any]:
        current = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            self._trim(current)
            receives = list(self._receives)
            gaps = [value for _, value in self._gaps]
            header_ages = [value for _, value in self._header_ages]
            processing = [value for _, value in self._processing_ms]
            rate_hz = (
                (len(receives) - 1) / (receives[-1] - receives[0])
                if len(receives) >= 2 and receives[-1] > receives[0]
                else 0.0
            )
            current_gap = (
                None
                if self._last_receive_mono is None
                else max(0.0, current - self._last_receive_mono)
            )
            stale = current_gap is None or current_gap > self.stale_after_sec
            rate_valid = (
                True
                if self.minimum_rate_hz <= 0.0
                else rate_hz + 1.0e-9 >= self.minimum_rate_hz
            )
            return {
                "total_messages": self._total_messages,
                "window_messages": len(receives),
                "window_sec": self.window_sec,
                "rate_hz": rate_hz,
                "minimum_rate_hz": self.minimum_rate_hz,
                "rate_valid": rate_valid,
                "stale_after_sec": self.stale_after_sec,
                "current_gap_sec": current_gap,
                "stale": stale,
                "last_receive_wall_time": self._last_receive_wall,
                "last_header_stamp": self._last_header_stamp,
                "gap_p50_sec": _percentile(gaps, 50.0),
                "gap_p95_sec": _percentile(gaps, 95.0),
                "max_gap_window_sec": max(gaps) if gaps else None,
                "max_gap_ever_sec": self._max_gap_ever_sec,
                "header_age_p50_sec": _percentile(header_ages, 50.0),
                "header_age_p95_sec": _percentile(header_ages, 95.0),
                "processing_p50_ms": _percentile(processing, 50.0),
                "processing_p95_ms": _percentile(processing, 95.0),
            }


@dataclass(frozen=True)
class OccupancyMapSnapshot:
    """Immutable metadata plus a copied ROS row-major occupancy array."""

    frame_id: str
    stamp_sec: float | None
    resolution_m: float
    width: int
    height: int
    origin_x: float
    origin_y: float
    origin_yaw: float
    data_yx: np.ndarray
    content_sha256: str
    geometry_sha256: str

    @classmethod
    def from_values(
        cls,
        *,
        frame_id: str,
        stamp_sec: float | None,
        resolution_m: float,
        width: int,
        height: int,
        origin_x: float,
        origin_y: float,
        origin_yaw: float,
        data: Sequence[int] | np.ndarray,
    ) -> "OccupancyMapSnapshot":
        frame = str(frame_id or "").strip()
        if not frame:
            raise ValueError("navigation map frame_id must not be empty")
        resolution = float(resolution_m)
        if not math.isfinite(resolution) or resolution <= 0.0:
            raise ValueError("navigation map resolution must be finite and positive")
        dimensions = (int(width), int(height))
        if dimensions[0] <= 0 or dimensions[1] <= 0:
            raise ValueError("navigation map width/height must be positive")
        origin = (float(origin_x), float(origin_y), float(origin_yaw))
        if not all(math.isfinite(value) for value in origin):
            raise ValueError("navigation map origin must be finite")
        values = np.asarray(data, dtype=np.int16).reshape(-1)
        if values.size != dimensions[0] * dimensions[1]:
            raise ValueError(
                f"navigation map data size {values.size} does not match "
                f"{dimensions[0]}x{dimensions[1]}"
            )
        if np.any(values < -1) or np.any(values > 100):
            raise ValueError("navigation map occupancy values must be in [-1, 100]")
        data_yx = values.reshape(dimensions[1], dimensions[0]).copy()
        data_yx.setflags(write=False)
        geometry = {
            "frame_id": frame,
            "resolution_m": resolution,
            "width": dimensions[0],
            "height": dimensions[1],
            "origin_x": origin[0],
            "origin_y": origin[1],
            "origin_yaw": origin[2],
        }
        canonical = json.dumps(
            geometry, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        geometry_sha = hashlib.sha256(canonical).hexdigest()
        digest = hashlib.sha256()
        digest.update(canonical)
        digest.update(values.astype(np.int8, copy=False).tobytes(order="C"))
        return cls(
            frame_id=frame,
            stamp_sec=(
                float(stamp_sec)
                if stamp_sec is not None and math.isfinite(float(stamp_sec))
                else None
            ),
            resolution_m=resolution,
            width=dimensions[0],
            height=dimensions[1],
            origin_x=origin[0],
            origin_y=origin[1],
            origin_yaw=origin[2],
            data_yx=data_yx,
            content_sha256=digest.hexdigest(),
            geometry_sha256=geometry_sha,
        )

    def metadata(self) -> dict[str, Any]:
        values = self.data_yx
        return {
            "frame_id": self.frame_id,
            "stamp_sec": self.stamp_sec,
            "resolution_m": self.resolution_m,
            "width": self.width,
            "height": self.height,
            "origin": [self.origin_x, self.origin_y, self.origin_yaw],
            "content_sha256": self.content_sha256,
            "geometry_sha256": self.geometry_sha256,
            "unknown_cells": int(np.count_nonzero(values < 0)),
            "free_cells": int(np.count_nonzero((values >= 0) & (values < 50))),
            "occupied_cells": int(np.count_nonzero(values >= 50)),
        }

    def world_to_local(self, x: float, y: float) -> tuple[float, float]:
        delta_x = float(x) - self.origin_x
        delta_y = float(y) - self.origin_y
        cosine = math.cos(self.origin_yaw)
        sine = math.sin(self.origin_yaw)
        return (
            cosine * delta_x + sine * delta_y,
            -sine * delta_x + cosine * delta_y,
        )

    def local_to_world(self, x: float, y: float) -> tuple[float, float]:
        cosine = math.cos(self.origin_yaw)
        sine = math.sin(self.origin_yaw)
        return (
            self.origin_x + cosine * float(x) - sine * float(y),
            self.origin_y + sine * float(x) + cosine * float(y),
        )

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        local_x, local_y = self.world_to_local(x, y)
        return (
            int(math.floor(local_x / self.resolution_m)),
            int(math.floor(local_y / self.resolution_m)),
        )

    def grid_to_world_center(self, x_index: int, y_index: int) -> tuple[float, float]:
        return self.local_to_world(
            (int(x_index) + 0.5) * self.resolution_m,
            (int(y_index) + 0.5) * self.resolution_m,
        )

    def in_bounds(self, cell: tuple[int, int]) -> bool:
        return 0 <= cell[0] < self.width and 0 <= cell[1] < self.height

    def planning_arrays(
        self,
        *,
        occupied_threshold: int = 50,
        inflation_radius_m: float = 0.40,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Return DREAM x/y arrays matching the navigation planner's gates."""

        threshold = int(occupied_threshold)
        known_yx = self.data_yx >= 0
        occupied_yx = self.data_yx >= threshold
        inflation_cells = max(
            0, int(math.ceil(float(inflation_radius_m) / self.resolution_m))
        )
        inflated_yx = occupied_yx.copy()
        if inflation_cells > 0 and np.any(occupied_yx):
            size = 2 * inflation_cells + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            inflated_yx = cv2.dilate(
                occupied_yx.astype(np.uint8), kernel, iterations=1
            ).astype(bool)
        # Unknown cells stay unknown, matching dijkstra_planner.inflate_occupancy.
        inflated_yx &= known_yx
        obstacles_xy = inflated_yx.T.copy()
        explored_xy = known_yx.T.copy()
        history_xy = np.zeros_like(obstacles_xy, dtype=np.float32)
        return obstacles_xy, explored_xy, history_xy, {
            "occupied_threshold": threshold,
            "inflation_radius_m": float(inflation_radius_m),
            "inflation_cells": inflation_cells,
            "navigable_cells": int(np.count_nonzero(explored_xy & ~obstacles_xy)),
        }


class MapRevisionTracker:
    """Bind content revisions to a stable map-geometry session."""

    def __init__(self, *, explicit_session_id: str = "") -> None:
        self.explicit_session_id = str(explicit_session_id or "").strip()
        self.session_id = ""
        self.revision = 0
        self.geometry_sha256 = ""
        self.content_sha256 = ""

    def update(self, snapshot: OccupancyMapSnapshot) -> dict[str, Any]:
        geometry_changed = snapshot.geometry_sha256 != self.geometry_sha256
        content_changed = snapshot.content_sha256 != self.content_sha256
        if geometry_changed:
            self.geometry_sha256 = snapshot.geometry_sha256
            self.session_id = (
                self.explicit_session_id
                or f"g1_navmap_{snapshot.geometry_sha256[:16]}"
            )
            self.revision = 1
        elif content_changed:
            self.revision += 1
        self.content_sha256 = snapshot.content_sha256
        return {
            "map_session_id": self.session_id,
            "map_revision": self.revision,
            "geometry_changed": geometry_changed,
            "content_changed": content_changed,
            "geometry_sha256": self.geometry_sha256,
            "content_sha256": self.content_sha256,
        }


def validate_shadow_goal(
    goal: NavigationGoal,
    *,
    snapshot: OccupancyMapSnapshot,
    map_session_id: str,
    map_revision: int,
    robot_xyt: Sequence[float],
    occupied_threshold: int = 50,
    inflation_radius_m: float = 0.40,
    minimum_goal_clearance_m: float = 0.10,
) -> dict[str, Any]:
    """Validate frame/session/clearance/connectivity without publishing."""

    reasons: list[str] = []
    if goal.frame_id != snapshot.frame_id:
        reasons.append("goal_frame_mismatch")
    if not goal.map_session_id:
        reasons.append("goal_map_session_missing")
    elif goal.map_session_id != str(map_session_id):
        reasons.append("goal_map_session_mismatch")
    values = [goal.x, goal.y, goal.yaw, *[float(value) for value in robot_xyt[:3]]]
    if len(values) != 6 or not all(math.isfinite(value) for value in values):
        reasons.append("nonfinite_goal_or_robot_pose")
        return {
            "ok": False,
            "reasons": reasons,
            "command_id": goal.command_id,
            "map_session_id": map_session_id,
            "map_revision": int(map_revision),
        }

    obstacles, explored, _history, planning = snapshot.planning_arrays(
        occupied_threshold=occupied_threshold,
        inflation_radius_m=inflation_radius_m,
    )
    start = snapshot.world_to_grid(float(robot_xyt[0]), float(robot_xyt[1]))
    target = snapshot.world_to_grid(goal.x, goal.y)
    if not snapshot.in_bounds(start):
        reasons.append("robot_outside_navigation_map")
    if not snapshot.in_bounds(target):
        reasons.append("goal_outside_navigation_map")
    navigable = explored & ~obstacles
    if snapshot.in_bounds(start) and not bool(navigable[start]):
        reasons.append("robot_in_unknown_obstacle_or_inflation")
    if snapshot.in_bounds(target) and not bool(navigable[target]):
        reasons.append("goal_in_unknown_obstacle_or_inflation")

    clearance_m = None
    route_cells = None
    if snapshot.in_bounds(target):
        raw_free_xy = (
            (snapshot.data_yx >= 0)
            & (snapshot.data_yx < int(occupied_threshold))
        ).T
        clearance = cv2.distanceTransform(
            raw_free_xy.astype(np.uint8), cv2.DIST_L2, 5
        ) * snapshot.resolution_m
        clearance_m = float(clearance[target])
        if clearance_m + 1.0e-6 < float(minimum_goal_clearance_m):
            reasons.append("goal_clearance_below_minimum")

    if not reasons:
        count, labels = cv2.connectedComponents(
            navigable.astype(np.uint8), connectivity=4
        )
        start_label = int(labels[start]) if count > 1 else 0
        target_label = int(labels[target]) if count > 1 else 0
        if start_label <= 0 or start_label != target_label:
            reasons.append("goal_not_connected_to_robot")
        else:
            route_cells = int(np.count_nonzero(labels == start_label))

    return {
        "ok": not reasons,
        "reasons": reasons,
        "command_id": goal.command_id,
        "goal_frame_id": goal.frame_id,
        "map_frame_id": snapshot.frame_id,
        "goal_map_session_id": goal.map_session_id,
        "map_session_id": str(map_session_id),
        "map_revision": int(map_revision),
        "map_content_sha256": snapshot.content_sha256,
        "robot_grid_xy": list(start),
        "goal_grid_xy": list(target),
        "goal_clearance_m": clearance_m,
        "reachable_component_cells": route_cells,
        "planning_contract": planning,
    }


def frontier_command_from_map(
    *,
    snapshot: OccupancyMapSnapshot,
    map_session_id: str,
    map_revision: int,
    robot_xyt: Sequence[float],
    occupied_threshold: int = 50,
    inflation_radius_m: float = 0.40,
    minimum_goal_clearance_m: float = 0.10,
    frontier_config: FrontierPolicyConfig | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Select one map-derived frontier and return a queue command plus evidence."""

    if len(robot_xyt) < 3 or not all(
        math.isfinite(float(value)) for value in robot_xyt[:3]
    ):
        return None, {"ok": False, "reason": "invalid_robot_pose"}
    obstacles, explored, history, planning = snapshot.planning_arrays(
        occupied_threshold=occupied_threshold,
        inflation_radius_m=inflation_radius_m,
    )
    start = snapshot.world_to_grid(float(robot_xyt[0]), float(robot_xyt[1]))
    if not snapshot.in_bounds(start) or not bool((explored & ~obstacles)[start]):
        return None, {
            "ok": False,
            "reason": "robot_in_unknown_obstacle_or_inflation",
            "robot_grid_xy": list(start),
            "planning_contract": planning,
        }
    local_x, local_y = snapshot.world_to_local(
        float(robot_xyt[0]), float(robot_xyt[1])
    )
    local_yaw = float(robot_xyt[2]) - snapshot.origin_yaw
    recommendation = recommend_frontier_goal(
        obstacles=obstacles,
        explored=explored,
        history=history,
        grid_origin=np.asarray([0.0, 0.0], dtype=np.float32),
        grid_resolution_m=snapshot.resolution_m,
        robot_xyt=[local_x, local_y, local_yaw],
        config=frontier_config
        or FrontierPolicyConfig(selection_policy="frontier"),
    )
    evidence = {
        **recommendation,
        "planning_contract": planning,
        "map_session_id": str(map_session_id),
        "map_revision": int(map_revision),
        "map_content_sha256": snapshot.content_sha256,
        "map_frame_id": snapshot.frame_id,
    }
    if not recommendation.get("ok"):
        return None, evidence
    raw_goal_cell = tuple(
        int(value) for value in recommendation["goal_grid"][:2]
    )
    goal_cell = raw_goal_cell
    frontier_cell = tuple(
        int(value) for value in recommendation["frontier_grid"][:2]
    )
    raw_free_xy = (
        (snapshot.data_yx >= 0)
        & (snapshot.data_yx < int(occupied_threshold))
    ).T
    clearance = cv2.distanceTransform(
        raw_free_xy.astype(np.uint8), cv2.DIST_L2, 5
    ) * snapshot.resolution_m
    route = [
        tuple(int(value) for value in cell[:2])
        for cell in recommendation.get("navigation_route_grid", [])
    ]
    clearance_adjusted = False
    if (
        float(clearance[goal_cell]) + 1.0e-6
        < float(minimum_goal_clearance_m)
    ):
        safe_route_cells = [
            cell
            for cell in route
            if float(clearance[cell]) + 1.0e-6
            >= float(minimum_goal_clearance_m)
        ]
        if not safe_route_cells:
            return None, {
                **evidence,
                "ok": False,
                "reason": "frontier_route_has_no_goal_clearance",
                "minimum_goal_clearance_m": float(minimum_goal_clearance_m),
                "raw_goal_clearance_m": float(clearance[raw_goal_cell]),
            }
        goal_cell = safe_route_cells[-1]
        clearance_adjusted = goal_cell != raw_goal_cell
    goal_x, goal_y = snapshot.grid_to_world_center(*goal_cell)
    frontier_x, frontier_y = snapshot.grid_to_world_center(*frontier_cell)
    goal_yaw = math.atan2(frontier_y - goal_y, frontier_x - goal_x)
    task_id = (
        f"frontier_{str(map_session_id)}_r{int(map_revision):06d}_"
        f"x{goal_cell[0]}_y{goal_cell[1]}"
    )
    command = {
        "source": "frontier",
        "priority": 10,
        "task_id": task_id,
        "revision": int(map_revision),
        "frame_id": snapshot.frame_id,
        "map_session_id": str(map_session_id),
        "goal_xyt": [goal_x, goal_y, goal_yaw],
        "mode": "frontier_exploration_shadow",
        "status": "QUEUED",
        "created_at": time.time(),
        "map_content_sha256": snapshot.content_sha256,
        "frontier_evidence": evidence,
    }
    command["command_id"] = f"frontier:{task_id}:r{int(map_revision)}"
    evidence["world_goal_xyt"] = list(command["goal_xyt"])
    evidence["raw_goal_grid"] = list(raw_goal_cell)
    evidence["executed_shadow_goal_grid"] = list(goal_cell)
    evidence["goal_clearance_m"] = float(clearance[goal_cell])
    evidence["minimum_goal_clearance_m"] = float(minimum_goal_clearance_m)
    evidence["goal_adjusted_for_clearance"] = clearance_adjusted
    return command, evidence


def navigation_payload_from_command(command: Mapping[str, Any]) -> dict[str, Any]:
    goal = list(command.get("goal_xyt") or [])
    if len(goal) < 3:
        raise ValueError("navigation command must contain goal_xyt")
    return {
        "x": float(goal[0]),
        "y": float(goal[1]),
        "target_yaw": float(goal[2]),
        "frame_id": str(command.get("frame_id") or "map"),
        "map_session_id": str(command.get("map_session_id") or ""),
        "task_id": str(command.get("task_id") or "navigation_goal"),
        "revision": int(command.get("revision") or 1),
        "command_id": str(command.get("command_id") or ""),
        "source": str(command.get("source") or "external"),
    }


def would_send_pose_stamped(goal: NavigationGoal) -> dict[str, Any]:
    """Serialize the exact future PoseStamped fields without creating one."""

    return {
        "header": {"frame_id": goal.frame_id, "stamp_policy": "ros_now_at_send"},
        "pose": {
            "position": {"x": goal.x, "y": goal.y, "z": 0.0},
            "orientation": {
                "x": 0.0,
                "y": 0.0,
                "z": math.sin(goal.yaw * 0.5),
                "w": math.cos(goal.yaw * 0.5),
            },
        },
    }


class ShadowNavigationBackend:
    """Audit-only backend with no ROS, HTTP, socket, or robot publisher."""

    def __init__(
        self,
        *,
        readiness: Callable[[], Mapping[str, Any]],
        validate: Callable[[NavigationGoal], Mapping[str, Any]],
        audit: Callable[[Mapping[str, Any]], None],
        simulate_result_after_sec: float = 0.0,
        simulated_terminal_status: str = "SUCCEEDED",
    ) -> None:
        self._readiness = readiness
        self._validate = validate
        self._audit = audit
        self._simulate_delay = max(0.0, float(simulate_result_after_sec))
        self._simulated_status = str(simulated_terminal_status).upper()
        self._lock = threading.Lock()
        self._active: tuple[
            str,
            threading.Event,
            Callable[[str, str, Mapping[str, Any] | None], None],
        ] | None = None

    def readiness(self, timeout_sec: float = 0.0) -> dict[str, Any]:
        del timeout_sec
        result = dict(self._readiness())
        result["shadow_only"] = True
        result["transport"] = "none"
        result["motion_publishers_created"] = False
        return result

    def available(self, timeout_sec: float = 0.0) -> bool:
        return bool(self.readiness(timeout_sec).get("ok", False))

    def start(
        self,
        goal: NavigationGoal,
        done: Callable[[str, str, Mapping[str, Any] | None], None],
    ) -> bool:
        validation = dict(self._validate(goal))
        record = {
            "schema_version": "g1_navigation_shadow_event/v1",
            "event": "would_send_navigation_goal",
            "shadow_only": True,
            "execution_mode": "would_send_only",
            "transport": "none",
            "motion_publishers_created": False,
            "wall_time": time.time(),
            "goal": goal.to_dict(),
            "would_send_topic": "/g1pilot/goal",
            "would_send_type": "geometry_msgs/msg/PoseStamped",
            "would_send_message": would_send_pose_stamped(goal),
            "validation": validation,
        }
        self._audit(record)
        if not validation.get("ok", False):
            return False
        with self._lock:
            if self._active is not None:
                return False
            cancel_event = threading.Event()
            self._active = (goal.command_id, cancel_event, done)
        if self._simulate_delay > 0.0:

            def worker() -> None:
                canceled = cancel_event.wait(self._simulate_delay)
                with self._lock:
                    active = self._active
                    if active is None or active[0] != goal.command_id:
                        return
                    self._active = None
                if canceled:
                    done(
                        "CANCELED",
                        "shadow simulation canceled",
                        {"simulated": True, "shadow_only": True},
                    )
                else:
                    done(
                        self._simulated_status,
                        "shadow simulation terminal result",
                        {"simulated": True, "shadow_only": True},
                    )

            threading.Thread(
                target=worker,
                name=f"shadow_navigation_{goal.command_id}",
                daemon=True,
            ).start()
        return True

    def cancel(self, command_id: str) -> bool:
        with self._lock:
            active = self._active
            if active is None or active[0] != str(command_id):
                return False
            self._active = None
        active[1].set()
        self._audit(
            {
                "schema_version": "g1_navigation_shadow_event/v1",
                "event": "would_cancel_navigation_goal",
                "shadow_only": True,
                "execution_mode": "would_send_only",
                "transport": "none",
                "motion_publishers_created": False,
                "wall_time": time.time(),
                "command_id": str(command_id),
                "would_send_topic": "/g1pilot/cancel",
                "would_send_type": "std_msgs/msg/Bool",
                "would_send_message": {"data": True},
            }
        )
        active[2](
            "CANCELED",
            "shadow cancellation recorded",
            {"simulated": True, "shadow_only": True},
        )
        return True


__all__ = [
    "MapRevisionTracker",
    "OccupancyMapSnapshot",
    "ShadowNavigationBackend",
    "StreamWindow",
    "frontier_command_from_map",
    "navigation_payload_from_command",
    "validate_shadow_goal",
    "would_send_pose_stamped",
]
