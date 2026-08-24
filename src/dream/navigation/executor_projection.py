"""Pure protocol helpers for executor-projected fixture inspection goals."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .frontier_policy import validate_projected_inspection_pose
from .viewpoint import CameraModel


CONTEXT_SCHEMA = "dream/executor_fixture_projection_context/v1"
CONTRACT_SCHEMA = "dream/executed_fixture_view_contract/v1"


def _target_id(command: dict[str, Any]) -> str:
    target = command.get("target_object")
    target = target if isinstance(target, dict) else {}
    return str(target.get("object_id") or target.get("node_id") or "")


def _issued_obs_id(command: dict[str, Any]) -> int:
    try:
        return int(command.get("issued_obs_id", command.get("obs_id", -1)))
    except (TypeError, ValueError):
        return -1


def write_projection_context(
    path: str | Path,
    *,
    obstacles: np.ndarray,
    explored: np.ndarray,
    visibility_obstacles: np.ndarray,
    grid_origin: np.ndarray,
    camera: CameraModel,
) -> Path:
    """Atomically persist the sensor-derived arrays needed by the executor."""

    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{id(destination)}.tmp.npz"
    )
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                obstacles=np.asarray(obstacles, dtype=np.uint8),
                explored=np.asarray(explored, dtype=np.uint8),
                visibility_obstacles=np.asarray(
                    visibility_obstacles, dtype=np.uint8
                ),
                grid_origin=np.asarray(grid_origin, dtype=np.float32),
                camera_intrinsics=np.asarray(
                    camera.intrinsics, dtype=np.float64
                ),
                camera_t_base_camera=np.asarray(
                    camera.t_base_camera, dtype=np.float64
                ),
            )
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def projection_context_metadata(
    *,
    path: str | Path,
    command_goal_id: str,
    target_object_id: str,
    issued_obs_id: int,
    grid_resolution_m: float,
    camera: CameraModel,
    min_standoff_m: float,
    max_standoff_m: float,
    required_surface_coverage: float,
    min_projected_support_area_ratio: float,
    support_focus_classes: Any,
    support_focus_height_offsets_m: Any,
    planning_map_source: str,
    projected_area_threshold_resolution: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the JSON side of an exact-attempt validation context."""

    payload = {
        "schema_version": CONTEXT_SCHEMA,
        "context_path": str(Path(path).expanduser().resolve()),
        "goal_id": str(command_goal_id),
        "target_object_id": str(target_object_id),
        "issued_obs_id": int(issued_obs_id),
        "grid_resolution_m": float(grid_resolution_m),
        "camera": {
            "width": int(camera.width),
            "height": int(camera.height),
            "min_depth_m": float(camera.min_depth_m),
            "max_depth_m": float(camera.max_depth_m),
            "image_margin_ratio": float(camera.image_margin_ratio),
        },
        "min_standoff_m": float(min_standoff_m),
        "max_standoff_m": float(max_standoff_m),
        "required_surface_coverage": float(required_surface_coverage),
        "min_projected_support_area_ratio": float(
            min_projected_support_area_ratio
        ),
        "support_focus_classes": list(support_focus_classes or []),
        "support_focus_height_offsets_m": dict(
            support_focus_height_offsets_m or {}
        ),
        "planning_map_source": str(planning_map_source),
        "ground_truth_used": False,
    }
    if projected_area_threshold_resolution is not None:
        payload["projected_area_threshold_resolution"] = dict(
            projected_area_threshold_resolution
        )
    return payload


def validate_executor_projected_fixture_goal(
    command: dict[str, Any],
    *,
    executed_goal_xy: list[float] | tuple[float, float] | np.ndarray,
) -> dict[str, Any] | None:
    """Validate one actual NavMesh-projected pose from its exact map context.

    ``None`` means a legacy command supplied no validation context.  A present
    but malformed or stale context returns a failed contract, never a fallback
    success.
    """

    context = command.get("executor_projection_validation_context")
    if not isinstance(context, dict):
        return None
    identity = {
        "goal_id": str(command.get("goal_id") or ""),
        "target_object_id": _target_id(command),
        "issued_obs_id": _issued_obs_id(command),
    }

    def failed(reason: str, **evidence: Any) -> dict[str, Any]:
        return {
            "schema_version": CONTRACT_SCHEMA,
            "passed": False,
            "reason": reason,
            **identity,
            "executed_goal_xy": np.asarray(
                executed_goal_xy, dtype=np.float32
            ).reshape(2).astype(float).tolist(),
            "ground_truth_used": False,
            **evidence,
        }

    if context.get("schema_version") != CONTEXT_SCHEMA:
        return failed("projection_context_schema_invalid")
    if context.get("ground_truth_used") is not False:
        return failed("projection_context_provenance_invalid")
    for key, expected in identity.items():
        if context.get(key) != expected:
            return failed(
                "projection_context_attempt_identity_mismatch",
                mismatch_field=key,
                context_value=context.get(key),
                command_value=expected,
            )
    threshold_resolution = context.get(
        "projected_area_threshold_resolution"
    )
    if threshold_resolution is not None:
        if not isinstance(threshold_resolution, dict):
            return failed(
                "projection_context_projected_area_threshold_invalid"
            )
        try:
            resolved_ratio = float(
                threshold_resolution["resolved_ratio"]
            )
            contract_ratio = float(
                context["min_projected_support_area_ratio"]
            )
        except (KeyError, TypeError, ValueError):
            return failed(
                "projection_context_projected_area_threshold_invalid"
            )
        if (
            not math.isfinite(resolved_ratio)
            or not math.isclose(
                resolved_ratio,
                contract_ratio,
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
        ):
            return failed(
                "projection_context_projected_area_threshold_mismatch",
                resolved_ratio=resolved_ratio,
                contract_ratio=contract_ratio,
            )

    context_path = Path(str(context.get("context_path") or "")).expanduser()
    if not context_path.is_file():
        return failed(
            "projection_context_file_unavailable",
            context_path=str(context_path),
        )
    try:
        with np.load(context_path, allow_pickle=False) as arrays:
            camera_meta = context.get("camera")
            camera_meta = camera_meta if isinstance(camera_meta, dict) else {}
            camera = CameraModel(
                width=int(camera_meta["width"]),
                height=int(camera_meta["height"]),
                intrinsics=np.asarray(
                    arrays["camera_intrinsics"], dtype=np.float64
                ).reshape((3, 3)),
                t_base_camera=np.asarray(
                    arrays["camera_t_base_camera"], dtype=np.float64
                ).reshape((4, 4)),
                min_depth_m=float(camera_meta["min_depth_m"]),
                max_depth_m=float(camera_meta["max_depth_m"]),
                image_margin_ratio=float(camera_meta["image_margin_ratio"]),
            )
            target = command.get("target_object")
            target = target if isinstance(target, dict) else {}
            validation = validate_projected_inspection_pose(
                executed_goal_xy=executed_goal_xy,
                obstacles=arrays["obstacles"],
                explored=arrays["explored"],
                visibility_obstacles=arrays["visibility_obstacles"],
                grid_origin=arrays["grid_origin"],
                grid_resolution_m=float(context["grid_resolution_m"]),
                object_xy=command["object_xy"],
                object_bbox_min_xy=command["object_bbox_min_xy"],
                object_bbox_max_xy=command["object_bbox_max_xy"],
                fixture=target,
                camera=camera,
                min_standoff_m=float(context["min_standoff_m"]),
                max_standoff_m=float(context["max_standoff_m"]),
                required_surface_coverage=float(
                    context["required_surface_coverage"]
                ),
                min_projected_support_area_ratio=float(
                    context["min_projected_support_area_ratio"]
                ),
                support_focus_classes=context.get(
                    "support_focus_classes"
                ),
                support_focus_height_offsets_m=context.get(
                    "support_focus_height_offsets_m"
                ),
            )
    except Exception as exc:
        return failed(
            "projection_context_validation_error",
            context_path=str(context_path.resolve()),
            error=repr(exc),
        )

    return {
        "schema_version": CONTRACT_SCHEMA,
        **validation,
        **identity,
        "context_path": str(context_path.resolve()),
        "planning_map_source": context.get("planning_map_source"),
        "projected_area_threshold_resolution": (
            dict(threshold_resolution)
            if isinstance(threshold_resolution, dict)
            else None
        ),
        "ground_truth_used": False,
    }


def decide_executor_projection(
    command: dict[str, Any] | None,
    *,
    requested_goal_xy: list[float] | tuple[float, float] | np.ndarray,
    executed_goal_xy: list[float] | tuple[float, float] | np.ndarray,
    max_executor_snap_m: float,
    epsilon_m: float = 1.0e-6,
) -> dict[str, Any]:
    """Decide whether the projected goal is executable and why."""

    request = np.asarray(requested_goal_xy, dtype=np.float32).reshape(2)
    executed = np.asarray(executed_goal_xy, dtype=np.float32).reshape(2)
    snap_distance = float(np.linalg.norm(executed - request))
    maximum = float(max_executor_snap_m)
    epsilon = float(epsilon_m)
    if (
        not math.isfinite(maximum)
        or maximum < 0.0
        or not math.isfinite(epsilon)
        or epsilon < 0.0
    ):
        raise ValueError("projection distance thresholds must be finite and non-negative")
    payload = command if isinstance(command, dict) else {}
    inspection = payload.get("mode") == "inspect_support_object"
    contract = (
        validate_executor_projected_fixture_goal(
            payload,
            executed_goal_xy=executed,
        )
        if inspection
        else None
    )
    exceeds_distance_limit = snap_distance > maximum + epsilon
    if contract is None:
        accepted = not exceeds_distance_limit
        reason = (
            "executor_projection_exceeds_limit"
            if not accepted
            else "executor_projection_within_limit"
        )
    else:
        accepted = bool(contract.get("passed"))
        reason = (
            "executor_projected_fixture_view_valid"
            if accepted
            else str(contract.get("reason") or "executor_projected_fixture_view_invalid")
        )
    return {
        "accepted": accepted,
        "reason": reason,
        "goal_snap_distance_m": snap_distance,
        "max_executor_projection_m": maximum,
        "distance_limit_exceeded": exceeds_distance_limit,
        "distance_limit_overridden_by_fixture_contract": bool(
            accepted and contract is not None and exceeds_distance_limit
        ),
        "projected_fixture_view_contract": contract,
        "executed_goal_yaw_rad": (
            contract.get("executed_goal_yaw_rad")
            if isinstance(contract, dict) and contract.get("passed")
            else None
        ),
    }


def resolve_route_projection_execution(
    *,
    final_goal_projection: dict[str, Any],
    route_step_projection: dict[str, Any] | None,
    route_execution: dict[str, Any] | None,
    max_deferred_final_projection_m: float = 0.45,
) -> dict[str, Any]:
    """Do not reject a valid short route step because its distant goal snaps.

    The final-goal projection is deferred only while a sensor-derived route
    explicitly reports an intermediate waypoint, that exact short step passes
    its own projection decision, and the terminal NavMesh disagreement is
    bounded.  The last condition prevents a locally valid LiDAR ray corridor
    from walking the robot into an unmodelled exterior when the requested
    terminal goal is several metres away from any executable floor. At the
    final waypoint, the original final-goal or fixture-view contract remains
    authoritative.
    """

    final_accepted = bool(final_goal_projection.get("accepted"))
    try:
        final_projection_distance_m = float(
            final_goal_projection.get("goal_snap_distance_m")
        )
        deferred_limit_m = float(max_deferred_final_projection_m)
    except (TypeError, ValueError):
        final_projection_distance_m = float("inf")
        deferred_limit_m = -1.0
    bounded_final_disagreement = bool(
        math.isfinite(final_projection_distance_m)
        and math.isfinite(deferred_limit_m)
        and deferred_limit_m >= 0.0
        and final_projection_distance_m <= deferred_limit_m
    )
    route = route_execution if isinstance(route_execution, dict) else {}
    route_available = bool(route.get("route_available"))
    route_intermediate = bool(route.get("route_intermediate"))
    step_available = isinstance(route_step_projection, dict)
    step_accepted = bool(
        route_step_projection.get("accepted")
        if step_available
        else not route_available
    )
    defer_final = bool(
        route_available
        and route_intermediate
        and step_available
        and step_accepted
        and bounded_final_disagreement
    )
    failed = bool(
        (step_available and not step_accepted)
        or (not defer_final and not final_accepted)
    )
    if step_available and not step_accepted:
        reason = str(
            route_step_projection.get("reason")
            or "route_step_projection_rejected"
        )
    elif failed:
        reason = (
            "final_goal_projection_too_far_for_route_deferral"
            if (
                route_available
                and route_intermediate
                and step_available
                and step_accepted
                and not bounded_final_disagreement
            )
            else str(
                final_goal_projection.get("reason")
                or "final_goal_projection_rejected"
            )
        )
    elif defer_final:
        reason = "final_goal_projection_deferred_for_valid_intermediate_route_step"
    else:
        reason = "projection_contract_satisfied"
    return {
        "failed": failed,
        "reason": reason,
        "final_goal_projection_accepted": final_accepted,
        "route_step_projection_available": step_available,
        "route_step_projection_accepted": (
            step_accepted if step_available else None
        ),
        "route_available": route_available,
        "route_intermediate": route_intermediate,
        "final_goal_projection_deferred": defer_final,
        "final_goal_projection_distance_m": (
            final_projection_distance_m
            if math.isfinite(final_projection_distance_m)
            else None
        ),
        "max_deferred_final_projection_m": deferred_limit_m,
        "bounded_final_projection_disagreement": bounded_final_disagreement,
        "ground_truth_used": False,
    }
