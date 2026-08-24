"""Pure helpers for arrival-triggered simulated inspection captures."""

from __future__ import annotations

import math
from copy import deepcopy
from collections.abc import Collection, Mapping
from typing import Any

from dream.navigation.viewpoint import inspection_support_focus


def _canonical_fixture_class(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().replace("_", " ").split())


def parse_camera_sweep_offsets_degrees(
    value: Any,
    *,
    field_name: str = "camera_sweep_offsets_deg",
) -> tuple[float, ...]:
    """Parse a deterministic, bounded camera pan/tilt offset list."""

    if value is None or value == "":
        raw_values: list[Any] = [0.0]
    elif isinstance(value, str):
        raw_values = [
            item.strip() for item in value.split(",") if item.strip()
        ]
    elif isinstance(value, Collection) and not isinstance(value, Mapping):
        raw_values = list(value)
    else:
        raise ValueError(
            f"{field_name} must be a sequence or comma-separated degree list"
        )
    parsed: list[float] = []
    for raw_value in raw_values:
        try:
            offset = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field_name} contains a non-numeric offset") from exc
        if not math.isfinite(offset) or abs(offset) > 45.0:
            raise ValueError(
                f"{field_name} offsets must be finite and within [-45, 45] degrees"
            )
        if not any(abs(offset - previous) <= 1.0e-9 for previous in parsed):
            parsed.append(offset)
    if not any(abs(offset) <= 1.0e-9 for offset in parsed):
        parsed.append(0.0)
    return tuple(sorted(parsed))


def serialize_camera_sweep_offsets_degrees(value: Any) -> str:
    """Return the stable CLI representation for pan or tilt offsets."""

    return ",".join(
        f"{offset:.12g}" for offset in parse_camera_sweep_offsets_degrees(value)
    )


def ordered_camera_sweep_offsets(
    *,
    yaw_offsets_deg: Any,
    pitch_offsets_deg: Any,
    max_candidates: int,
) -> list[dict[str, float | int | str]]:
    """Convert an identical-frame burst into centre-first pan/tilt views."""

    yaw_offsets = parse_camera_sweep_offsets_degrees(
        yaw_offsets_deg,
        field_name="camera_sweep_yaw_offsets_deg",
    )
    pitch_offsets = parse_camera_sweep_offsets_degrees(
        pitch_offsets_deg,
        field_name="camera_sweep_pitch_offsets_deg",
    )
    pairs = [(yaw, pitch) for yaw in yaw_offsets for pitch in pitch_offsets]
    max_yaw = max(max(abs(value) for value in yaw_offsets), 1.0)
    max_pitch = max(max(abs(value) for value in pitch_offsets), 1.0)
    pairs.sort(
        key=lambda pair: (
            abs(pair[0]) > 1.0e-9 or abs(pair[1]) > 1.0e-9,
            max(abs(pair[0]) / max_yaw, abs(pair[1]) / max_pitch),
            abs(pair[0]) / max_yaw + abs(pair[1]) / max_pitch,
            abs(pair[1]),
            abs(pair[0]),
            pair[1],
            pair[0],
        )
    )
    selected = pairs[: max(1, int(max_candidates))]
    return [
        {
            "candidate_index": index,
            "candidate_id": f"pan_tilt_{index:02d}",
            "yaw_offset_deg": float(yaw),
            "pitch_offset_deg": float(pitch),
        }
        for index, (yaw, pitch) in enumerate(selected)
    ]


def offset_camera_look_target(
    camera_position: Collection[float],
    nominal_focus_point: Collection[float],
    *,
    yaw_offset_deg: float,
    pitch_offset_deg: float,
) -> list[float]:
    """Apply pan/tilt offsets to a target-centred look direction."""

    position = [float(value) for value in camera_position]
    focus = [float(value) for value in nominal_focus_point]
    if len(position) < 3 or len(focus) < 3:
        raise ValueError("camera position and focus point must contain x/y/z")
    dx = focus[0] - position[0]
    dy = focus[1] - position[1]
    dz = focus[2] - position[2]
    horizontal = math.hypot(dx, dy)
    distance = math.sqrt(dx * dx + dy * dy + dz * dz)
    if distance <= 1.0e-8:
        raise ValueError("camera position and focus point must be distinct")
    yaw = math.atan2(dy, dx) + math.radians(float(yaw_offset_deg))
    pitch = math.atan2(dz, max(horizontal, 1.0e-8)) + math.radians(
        float(pitch_offset_deg)
    )
    pitch = min(math.radians(80.0), max(math.radians(-80.0), pitch))
    horizontal_direction = math.cos(pitch)
    direction = [
        horizontal_direction * math.cos(yaw),
        horizontal_direction * math.sin(yaw),
        math.sin(pitch),
    ]
    return [
        position[index] + distance * direction[index] for index in range(3)
    ]


def select_best_inspection_camera_candidate(
    candidates: Collection[Mapping[str, Any]],
) -> dict[str, Any]:
    """Select contract-first; use visual sharpness only as a tie-break."""

    items = [dict(candidate) for candidate in candidates]
    if not items:
        raise ValueError("at least one inspection camera candidate is required")

    def safe_ratio(value: Any, threshold: Any) -> float:
        measured = max(0.0, float(value or 0.0))
        required = max(0.0, float(threshold or 0.0))
        return measured if required <= 1.0e-9 else measured / required

    def rank(candidate: Mapping[str, Any]) -> tuple[Any, ...]:
        contract = candidate.get("support_view_contract")
        contract = contract if isinstance(contract, Mapping) else {}
        coverage_ratio = safe_ratio(
            candidate.get("projected_surface_coverage"),
            contract.get("min_projected_surface_coverage"),
        )
        area_ratio = safe_ratio(
            candidate.get("projected_area_ratio"),
            contract.get("min_projected_support_area_ratio"),
        )
        depth_ratio = safe_ratio(
            candidate.get("depth_consistent_surface_ratio"),
            contract.get("min_depth_consistent_surface_ratio"),
        )
        satisfied_count = sum(
            ratio + 1.0e-9 >= 1.0
            for ratio in (coverage_ratio, area_ratio, depth_ratio)
        )
        margins = candidate.get("projected_bbox_margin_clearance_px")
        minimum_margin = (
            min(float(value) for value in margins)
            if isinstance(margins, (list, tuple)) and len(margins) == 4
            else float("-inf")
        )
        return (
            bool(contract.get("passed")),
            int(satisfied_count),
            # Once the hard contract passes, depth consistency is the best
            # sensor-only proxy for foreground occlusion. Tiny coverage
            # differences (for example 1.000 vs 0.996) must not make a lamp-
            # dominated view beat a clear view of the supporting fixture.
            depth_ratio,
            min(coverage_ratio, area_ratio),
            coverage_ratio,
            area_ratio,
            bool(contract.get("image_margin_satisfied")),
            minimum_margin,
            float(candidate.get("score", 0.0)),
            -int(candidate.get("candidate_index", candidate.get("burst_index", 0))),
        )

    selected = max(items, key=rank)
    selected["selection_rank"] = list(rank(selected))
    return selected


def _unit_ratio(value: Any, *, field_name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a finite number in [0, 1]") from exc
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{field_name} must be a finite number in [0, 1]")
    return result


def _parse_class_ratios(value: Any, *, field_name: str) -> dict[str, float]:
    if value is None or value == "":
        return {}
    if isinstance(value, Mapping):
        entries = list(value.items())
    elif isinstance(value, str):
        entries = []
        for raw_item in value.split(","):
            item = raw_item.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"{field_name} entries must use class_name=value")
            entries.append(item.rsplit("=", 1))
    else:
        raise ValueError(
            f"{field_name} must be a mapping or comma-separated "
            "class_name=value text"
        )

    parsed: dict[str, float] = {}
    for raw_class, raw_ratio in entries:
        class_name = _canonical_fixture_class(raw_class)
        if not class_name:
            raise ValueError(f"{field_name} contains an empty class name")
        parsed[class_name] = _unit_ratio(
            raw_ratio,
            field_name=f"{field_name}[{class_name}]",
        )
    return dict(sorted(parsed.items()))


def parse_class_depth_consistency_ratios(value: Any) -> dict[str, float]:
    """Parse per-fixture depth thresholds from mapping or ``class=value`` text."""

    return _parse_class_ratios(
        value,
        field_name="class_min_depth_consistent_surface_ratio",
    )


def parse_class_projected_area_ratios(value: Any) -> dict[str, float]:
    """Parse per-fixture minimum projected support-area ratios."""

    return _parse_class_ratios(
        value,
        field_name="class_min_projected_support_area_ratio",
    )


def serialize_class_depth_consistency_ratios(value: Any) -> str:
    """Return the stable CLI/env representation used by the experiment runner."""

    parsed = parse_class_depth_consistency_ratios(value)
    return ",".join(f"{class_name}={ratio:.12g}" for class_name, ratio in parsed.items())


def serialize_class_projected_area_ratios(value: Any) -> str:
    """Return the stable projected-area override representation."""

    parsed = parse_class_projected_area_ratios(value)
    return ",".join(
        f"{class_name}={ratio:.12g}" for class_name, ratio in parsed.items()
    )


def resolve_depth_consistency_threshold(
    *,
    target_class: Any,
    default_ratio: Any,
    class_ratios: Any = None,
) -> dict[str, Any]:
    """Resolve the active depth-consistency threshold with audit provenance."""

    global_default = _unit_ratio(
        default_ratio,
        field_name="min_depth_consistent_surface_ratio",
    )
    overrides = parse_class_depth_consistency_ratios(class_ratios)
    class_name = _canonical_fixture_class(target_class)
    if class_name and class_name in overrides:
        resolved = overrides[class_name]
        source = "class_override"
        source_key = f"class_min_depth_consistent_surface_ratio[{class_name}]"
    else:
        resolved = global_default
        source = "global_default"
        source_key = "min_depth_consistent_surface_ratio"
    return {
        "resolved_ratio": float(resolved),
        "source": source,
        "source_key": source_key,
        "target_class": class_name,
        "global_default_ratio": float(global_default),
    }


def resolve_projected_area_threshold(
    *,
    target_class: Any,
    default_ratio: Any,
    class_ratios: Any = None,
) -> dict[str, Any]:
    """Resolve the active projected-area threshold with audit provenance."""

    global_default = _unit_ratio(
        default_ratio,
        field_name="min_projected_support_area_ratio",
    )
    overrides = parse_class_projected_area_ratios(class_ratios)
    class_name = _canonical_fixture_class(target_class)
    if class_name and class_name in overrides:
        resolved = overrides[class_name]
        source = "class_override"
        source_key = f"class_min_projected_support_area_ratio[{class_name}]"
    else:
        resolved = global_default
        source = "global_default"
        source_key = "min_projected_support_area_ratio"
    return {
        "resolved_ratio": float(resolved),
        "source": source,
        "source_key": source_key,
        "target_class": class_name,
        "global_default_ratio": float(global_default),
    }


def build_support_view_contract(
    *,
    selected_quality: Mapping[str, Any],
    target_class: Any,
    min_projected_surface_coverage: Any,
    min_projected_support_area_ratio: Any,
    min_depth_consistent_surface_ratio: Any,
    class_min_projected_support_area_ratio: Any = None,
    class_min_depth_consistent_surface_ratio: Any = None,
    image_margin_ratio: Any | None = None,
) -> dict[str, Any]:
    """Build the recorded active-capture contract using the resolved class threshold."""

    minimum_coverage = _unit_ratio(
        min_projected_surface_coverage,
        field_name="min_projected_surface_coverage",
    )
    projected_area_resolution = resolve_projected_area_threshold(
        target_class=target_class,
        default_ratio=min_projected_support_area_ratio,
        class_ratios=class_min_projected_support_area_ratio,
    )
    minimum_area = float(projected_area_resolution["resolved_ratio"])
    depth_resolution = resolve_depth_consistency_threshold(
        target_class=target_class,
        default_ratio=min_depth_consistent_surface_ratio,
        class_ratios=class_min_depth_consistent_surface_ratio,
    )
    resolved_depth_ratio = float(depth_resolution["resolved_ratio"])
    margin_ratio = (
        None
        if image_margin_ratio is None
        else _unit_ratio(image_margin_ratio, field_name="image_margin_ratio")
    )
    margin_clearance = selected_quality.get(
        "projected_bbox_margin_clearance_px"
    )
    border_clearance = selected_quality.get(
        "projected_bbox_border_clearance_px"
    )
    margin_audited = bool(
        margin_ratio is not None
        and isinstance(margin_clearance, (list, tuple))
        and len(margin_clearance) == 4
    )
    margin_satisfied = bool(
        margin_audited
        and all(float(value) >= -1.0e-6 for value in margin_clearance)
    )
    projected_coverage = float(selected_quality["projected_surface_coverage"])
    # Arrival can differ slightly from the planned pose.  Treat falling below
    # the configured margin-aware coverage floor as severe cropping, while
    # retaining an auditable margin warning for large fixtures (notably beds)
    # that still preserve enough useful support surface.
    severe_crop_rejected = projected_coverage < minimum_coverage
    return {
        "passed": bool(
            not severe_crop_rejected
            and float(selected_quality["projected_area_ratio"]) >= minimum_area
            and float(selected_quality["depth_consistent_surface_ratio"])
            >= resolved_depth_ratio
        ),
        "min_projected_surface_coverage": minimum_coverage,
        "min_projected_support_area_ratio": minimum_area,
        "min_projected_support_area_ratio_source": (
            projected_area_resolution["source"]
        ),
        "projected_area_threshold_resolution": projected_area_resolution,
        # Preserve the established scalar field, but make it the threshold
        # actually used for this target rather than only the global default.
        "min_depth_consistent_surface_ratio": resolved_depth_ratio,
        "min_depth_consistent_surface_ratio_source": depth_resolution["source"],
        "depth_consistency_threshold_resolution": depth_resolution,
        "required_image_margin_ratio": margin_ratio,
        "projected_bbox_border_clearance_px": border_clearance,
        "projected_bbox_margin_clearance_px": margin_clearance,
        "image_margin_audited": margin_audited,
        "image_margin_satisfied": margin_satisfied,
        "severe_crop_rejected": severe_crop_rejected,
    }


def active_inspection_attempt_identity(
    navigation_command: dict[str, Any] | None,
    navigation_execution: dict[str, Any] | None,
) -> tuple[str, str, int] | None:
    """Identify one issued inspection viewpoint independently of frame polling.

    The exporter can observe the same reached command for several frames while
    the mapper consumes a failed capture contract.  ``goal_id`` alone is not
    sufficient because viewpoint numbering may restart after a retry cooldown;
    the stable ``issued_obs_id`` distinguishes that later attempt while the
    republished ``obs_id`` remains free to express command freshness.
    """

    command = navigation_command if isinstance(navigation_command, dict) else {}
    execution = navigation_execution if isinstance(navigation_execution, dict) else {}
    target_id = str(
        execution.get("target_object_id")
        or ((command.get("target_object") or {}).get("object_id"))
        or ((command.get("target_object") or {}).get("node_id"))
        or ""
    )
    goal_id = str(execution.get("goal_id") or command.get("goal_id") or "")
    raw_issued_obs_id = execution.get("issued_obs_id")
    if raw_issued_obs_id is None:
        raw_issued_obs_id = command.get("issued_obs_id", command.get("obs_id", -1))
    try:
        issued_obs_id = int(raw_issued_obs_id)
    except (TypeError, ValueError):
        issued_obs_id = -1
    if not target_id:
        return None
    return target_id, goal_id, issued_obs_id


def active_inspection_execution_state(
    active_goal: dict[str, Any] | None,
    navigation_command: dict[str, Any] | None,
    navigation_execution: dict[str, Any] | None,
    *,
    max_executor_snap_m: float,
    snap_epsilon_m: float = 1.0e-6,
) -> dict[str, Any]:
    """Attribute one executor result to exactly one issued inspection attempt.

    The mapper publishes a new P100 goal while the capture adapter may still be
    returning the previous frontier or inspection viewpoint.  Target identity
    alone is therefore insufficient: retries of the same fixture must also
    match ``goal_id`` and the immutable ``issued_obs_id`` before their executor
    status, snap distance, arrival, or stall sample can affect the active goal.
    """

    command = navigation_command if isinstance(navigation_command, dict) else {}
    execution = navigation_execution if isinstance(navigation_execution, dict) else {}
    active_identity = active_inspection_attempt_identity(active_goal, None)
    execution_identity = active_inspection_attempt_identity(command, execution)
    matches_active_attempt = bool(
        execution.get("command_mode") == "inspect_support_object"
        and active_identity is not None
        and execution_identity == active_identity
    )
    maximum_snap = float(max_executor_snap_m)
    epsilon = float(snap_epsilon_m)
    if not math.isfinite(maximum_snap) or maximum_snap < 0.0:
        raise ValueError("max_executor_snap_m must be a finite non-negative number")
    if not math.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError("snap_epsilon_m must be a finite non-negative number")

    snap_distance: float | None = None
    if matches_active_attempt and execution.get("goal_snap_distance_m") is not None:
        try:
            candidate_snap = float(execution["goal_snap_distance_m"])
        except (TypeError, ValueError):
            candidate_snap = math.inf
        snap_distance = candidate_snap if math.isfinite(candidate_snap) else math.inf
    projected_contract = execution.get("projected_fixture_view_contract")
    projected_contract = (
        projected_contract if isinstance(projected_contract, dict) else {}
    )
    try:
        projected_contract_issued_obs_id = int(
            projected_contract.get("issued_obs_id", -1)
        )
    except (TypeError, ValueError):
        projected_contract_issued_obs_id = -1
    projected_contract_identity = (
        str(projected_contract.get("target_object_id") or ""),
        str(projected_contract.get("goal_id") or ""),
        projected_contract_issued_obs_id,
    )
    projected_contract_accepted = bool(
        matches_active_attempt
        and execution_identity is not None
        and projected_contract.get("schema_version")
        == "dream/executed_fixture_view_contract/v1"
        and projected_contract.get("passed") is True
        and projected_contract.get("reason") == "projected_fixture_view_valid"
        and projected_contract.get("ground_truth_used") is False
        and projected_contract_identity == execution_identity
        and projected_contract.get("observed_free") is True
        and projected_contract.get("standoff_valid") is True
        and projected_contract.get("line_of_sight_valid") is True
        and projected_contract.get("camera_contract_valid") is True
    )
    projection_exceeds_limit = bool(
        snap_distance is not None and snap_distance > maximum_snap + epsilon
        and not projected_contract_accepted
    )
    executor_failed = bool(
        matches_active_attempt and execution.get("status") == "failed"
    )
    return {
        "matches_active_attempt": matches_active_attempt,
        # Callers must gate stall accounting with this field.  Keeping it
        # explicit makes stale-command handling auditable and easy to test.
        "may_accumulate_stall": matches_active_attempt,
        "active_identity": active_identity,
        "execution_identity": execution_identity,
        "snap_distance_m": snap_distance,
        "projection_exceeds_limit": projection_exceeds_limit,
        "projected_fixture_view_contract_accepted": (
            projected_contract_accepted
        ),
        "projected_fixture_view_contract": (
            projected_contract if matches_active_attempt else None
        ),
        "executor_failed": executor_failed,
        "failure_reason": (
            str(execution.get("failure_reason") or "navigation_execution_failed")
            if executor_failed
            else None
        ),
        "reached": bool(
            matches_active_attempt
            and execution.get("active_goal_reached_after_step")
        ),
        "max_executor_snap_m": maximum_snap,
        "snap_epsilon_m": epsilon,
    }


def resolve_active_inspection_failure_reason(
    execution_state: Mapping[str, Any],
    *,
    stalled: bool = False,
) -> str | None:
    """Return the most specific failure attributable to the active attempt.

    A contract-aware executor can reject a NavMesh-projected pose for a
    semantic reason while that same projection also exceeds the legacy
    distance limit. The exact executor contract reason is actionable and must
    win over the generic distance fallback.
    """

    if bool(execution_state.get("executor_failed")):
        return str(
            execution_state.get("failure_reason")
            or "navigation_execution_failed"
        )
    if bool(execution_state.get("projection_exceeds_limit")):
        return "executor_projection_exceeds_limit"
    if bool(stalled) and bool(execution_state.get("may_accumulate_stall")):
        return "fixture_goal_no_progress"
    return None


def active_inspection_execution_evidence(
    execution_state: Mapping[str, Any],
    navigation_execution: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Preserve the exact executor attempt and projected-view contract."""

    if not bool(execution_state.get("matches_active_attempt")):
        return None
    execution = (
        navigation_execution
        if isinstance(navigation_execution, Mapping)
        else {}
    )

    def identity_payload(value: Any) -> dict[str, Any] | None:
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            return None
        try:
            issued_obs_id = int(value[2])
        except (TypeError, ValueError):
            issued_obs_id = -1
        return {
            "target_object_id": str(value[0]),
            "goal_id": str(value[1]),
            "issued_obs_id": issued_obs_id,
        }

    return {
        "active_attempt_identity": identity_payload(
            execution_state.get("active_identity")
        ),
        "execution_attempt_identity": identity_payload(
            execution_state.get("execution_identity")
        ),
        "matches_active_attempt": True,
        "execution_status": str(execution.get("status") or ""),
        "failure_reason": execution_state.get("failure_reason"),
        "executor_projection_decision_reason": execution.get(
            "executor_projection_decision_reason"
        ),
        "executor_projection_accepted": execution.get(
            "executor_projection_accepted"
        ),
        "goal_snap_distance_m": execution_state.get("snap_distance_m"),
        "projected_fixture_view_contract": deepcopy(
            execution_state.get("projected_fixture_view_contract")
        ),
        "ground_truth_used": False,
    }


def active_inspection_attempt_to_capture(
    navigation_command: dict[str, Any] | None,
    navigation_execution: dict[str, Any] | None,
    attempted_viewpoints: Collection[tuple[str, str, int]],
) -> tuple[str, str, int] | None:
    """Return the reached issued viewpoint when it still needs one capture.

    Capture deduplication is intentionally scoped to an issued viewpoint, not
    to the fixture ID. The mapper owns fixture completion and stops issuing
    goals after successful fine-inspection feedback. If independent
    verification rejects a capture and the mapper issues another viewpoint
    (including the same ``goal_id`` with a new ``issued_obs_id``), the exporter
    must allow a fresh burst.
    """

    execution = navigation_execution if isinstance(navigation_execution, dict) else {}
    if execution.get("command_mode") != "inspect_support_object":
        return None
    if not bool(execution.get("active_goal_reached_after_step")):
        return None
    identity = active_inspection_attempt_identity(
        navigation_command,
        execution,
    )
    if identity is None or identity in attempted_viewpoints:
        return None
    return identity
