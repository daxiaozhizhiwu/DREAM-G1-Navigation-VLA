from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True)
class OnlineMemoryConfig:
    """Sensor-only belief updates for persistent online scene-graph tracks.

    The semantic detector supplies positive evidence.  A missed detection is
    negative evidence only when the remembered 3D extent is inside the current
    RGB-D view and is not occluded by a closer measured surface.
    """

    enabled: bool = True
    prior_existence_probability: float = 0.35
    positive_log_odds: float = 1.0
    visible_miss_log_odds: float = -0.70
    vlm_positive_log_odds: float = 1.80
    vlm_negative_log_odds: float = -2.20
    confirmation_probability: float = 0.72
    retention_probability: float = 0.30
    removal_probability: float = 0.12
    min_visible_misses_for_removal: int = 3
    occlusion_tolerance_m: float = 0.15
    samples_per_axis: int = 4
    min_visible_samples: int = 2
    max_depth_m: float = 5.0
    move_threshold_m: float = 0.35
    class_evidence_weight: float = 1.0
    vlm_class_evidence_weight: float = 3.0
    parent_evidence_weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clip_probability(value: Any) -> float:
    try:
        probability = float(value)
    except (TypeError, ValueError):
        probability = 0.5
    return float(np.clip(probability, 1e-5, 1.0 - 1e-5))


def _logit(probability: Any) -> float:
    value = _clip_probability(probability)
    return math.log(value / (1.0 - value))


def _sigmoid(log_odds: Any) -> float:
    try:
        value = float(log_odds)
    except (TypeError, ValueError):
        value = 0.0
    if value >= 0.0:
        z = math.exp(-min(value, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(value, -60.0))
    return z / (1.0 + z)


def _normalise_distribution(evidence: dict[str, Any]) -> dict[str, float]:
    clean: dict[str, float] = {}
    for key, value in evidence.items():
        label = str(key or "").strip()
        try:
            weight = float(value)
        except (TypeError, ValueError):
            continue
        if label and np.isfinite(weight) and weight > 0.0:
            clean[label] = clean.get(label, 0.0) + weight
    total = sum(clean.values())
    if total <= 0.0:
        return {}
    return {
        label: float(weight / total)
        for label, weight in sorted(clean.items())
    }


def _append_event(
    events: list[dict[str, Any]],
    *,
    frame_count: int,
    event: str,
    track: dict[str, Any],
    scope: str,
    details: dict[str, Any] | None = None,
) -> None:
    events.append(
        {
            "sequence": len(events) + 1,
            "frame": int(frame_count),
            "event": str(event),
            "scope": str(scope),
            "track_id": str(track.get("object_id") or ""),
            "class_name": str(track.get("class_name") or ""),
            "existence_probability": float(
                track.get("existence_probability", 0.0)
            ),
            "memory_state": str(track.get("memory_state") or "hypothesis"),
            "details": dict(details or {}),
            "ground_truth_used": False,
        }
    )


def _bbox_surface_samples(track: dict[str, Any], samples_per_axis: int) -> np.ndarray:
    try:
        minimum = np.asarray(track["bbox_min"], dtype=np.float64).reshape(-1)[:3]
        maximum = np.asarray(track["bbox_max"], dtype=np.float64).reshape(-1)[:3]
        if minimum.size != 3 or maximum.size != 3:
            raise ValueError
        if not np.all(np.isfinite(minimum)) or not np.all(np.isfinite(maximum)):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        try:
            center = np.asarray(track["center"], dtype=np.float64).reshape(-1)[:3]
        except (KeyError, TypeError, ValueError):
            return np.empty((0, 3), dtype=np.float64)
        return center.reshape((1, 3)) if center.size == 3 else np.empty((0, 3))

    axes = [
        np.linspace(minimum[index], maximum[index], max(2, int(samples_per_axis)))
        for index in range(3)
    ]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape((-1, 3))
    boundary = np.any(
        np.isclose(grid, minimum.reshape((1, 3)), atol=1e-7)
        | np.isclose(grid, maximum.reshape((1, 3)), atol=1e-7),
        axis=1,
    )
    return grid[boundary]


def observable_track_ids(
    tracks: Iterable[dict[str, Any]],
    *,
    depth: np.ndarray,
    intrinsics: np.ndarray,
    camera_pose: np.ndarray,
    config: OnlineMemoryConfig,
) -> tuple[set[str], dict[str, dict[str, Any]]]:
    """Return remembered extents that are testable in the current RGB-D view."""

    try:
        depth_image = np.asarray(depth, dtype=np.float64)
        height, width = depth_image.shape[:2]
        k = np.asarray(intrinsics, dtype=np.float64).reshape((3, 3))
        world_from_camera = np.asarray(camera_pose, dtype=np.float64).reshape((4, 4))
        camera_from_world = np.linalg.inv(world_from_camera)
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return set(), {}

    observable: set[str] = set()
    audit: dict[str, dict[str, Any]] = {}
    for track in tracks:
        track_id = str(track.get("object_id") or "")
        if not track_id:
            continue
        points = _bbox_surface_samples(track, config.samples_per_axis)
        if points.size == 0:
            continue
        points_h = np.concatenate(
            [points, np.ones((points.shape[0], 1), dtype=np.float64)],
            axis=1,
        )
        camera_points = (camera_from_world @ points_h.T).T[:, :3]
        expected_depths = camera_points[:, 2]
        valid_depth = (
            np.isfinite(expected_depths)
            & (expected_depths > 0.05)
            & (expected_depths <= float(config.max_depth_m))
        )
        camera_points = camera_points[valid_depth]
        expected_depths = expected_depths[valid_depth]
        if camera_points.shape[0] == 0:
            audit[track_id] = {
                "observable": False,
                "reason": "outside_depth_range",
                "projected_samples": 0,
                "visible_samples": 0,
            }
            continue
        projected_h = (k @ camera_points.T).T
        projected = projected_h[:, :2] / camera_points[:, 2:3]
        inside = (
            np.isfinite(projected).all(axis=1)
            & (projected[:, 0] >= 2.0)
            & (projected[:, 0] < width - 2.0)
            & (projected[:, 1] >= 2.0)
            & (projected[:, 1] < height - 2.0)
        )
        projected = projected[inside]
        expected_depths = expected_depths[inside]
        visible_samples = 0
        for pixel, expected_depth in zip(projected, expected_depths):
            col, row = int(round(float(pixel[0]))), int(round(float(pixel[1])))
            patch = depth_image[
                max(0, row - 2) : min(height, row + 3),
                max(0, col - 2) : min(width, col + 3),
            ]
            valid = patch[
                np.isfinite(patch)
                & (patch > 0.05)
                & (patch <= float(config.max_depth_m))
            ]
            if valid.size == 0:
                continue
            measured_depth = float(np.median(valid))
            # A closer surface means the memory is occluded.  Equal or farther
            # depth makes its remembered location testable for negative evidence.
            if measured_depth + float(config.occlusion_tolerance_m) >= float(
                expected_depth
            ):
                visible_samples += 1
        is_observable = visible_samples >= max(1, int(config.min_visible_samples))
        if is_observable:
            observable.add(track_id)
        audit[track_id] = {
            "observable": bool(is_observable),
            "reason": (
                "unoccluded_rgbd_support"
                if is_observable
                else "outside_view_or_occluded"
            ),
            "projected_samples": int(projected.shape[0]),
            "visible_samples": int(visible_samples),
        }
    return observable, audit


def _update_geometry_uncertainty(track: dict[str, Any]) -> None:
    history = [
        item
        for item in (track.get("position_history") or [])
        if isinstance(item, dict) and item.get("center") is not None
    ]
    centers: list[np.ndarray] = []
    for item in history[-32:]:
        try:
            center = np.asarray(item["center"], dtype=np.float64).reshape(-1)[:3]
        except (TypeError, ValueError):
            continue
        if center.size == 3 and np.all(np.isfinite(center)):
            centers.append(center)
    if not centers:
        try:
            center = np.asarray(track["center"], dtype=np.float64).reshape(-1)[:3]
        except (KeyError, TypeError, ValueError):
            return
        if center.size == 3:
            centers.append(center)
    matrix = np.stack(centers, axis=0)
    covariance = (
        np.cov(matrix.T, ddof=1)
        if matrix.shape[0] >= 2
        else np.zeros((3, 3), dtype=np.float64)
    )
    covariance = np.nan_to_num(covariance, nan=0.0, posinf=0.0, neginf=0.0)
    track["position_covariance"] = covariance.astype(float).tolist()
    track["position_std_m"] = np.sqrt(
        np.maximum(np.diag(covariance), 0.0)
    ).astype(float).tolist()


def _initialise_track_memory(
    track: dict[str, Any],
    *,
    frame_count: int,
    config: OnlineMemoryConfig,
    events: list[dict[str, Any]],
    scope: str,
) -> None:
    if track.get("memory_schema_version"):
        return
    positive_count = max(1, int(track.get("seen_checks", 1)))
    log_odds = _logit(config.prior_existence_probability) + (
        float(config.positive_log_odds) * positive_count
    )
    class_name = str(track.get("class_name") or "unknown")
    parent_id = str(track.get("parent_id") or "floor_0")
    track.update(
        {
            "memory_schema_version": "dream/online-probabilistic-memory/v1",
            "existence_log_odds": float(log_odds),
            "existence_probability": float(_sigmoid(log_odds)),
            "class_evidence": {
                class_name: float(config.class_evidence_weight) * positive_count
            },
            "class_probabilities": {class_name: 1.0},
            "parent_evidence": {
                parent_id: float(config.parent_evidence_weight) * positive_count
            },
            "parent_probabilities": {parent_id: 1.0},
            "positive_evidence_count": positive_count,
            "visible_miss_count": 0,
            "total_visible_miss_count": 0,
            "last_visible_miss_frame": -1,
            "last_memory_update_frame": int(frame_count),
            "last_positive_evidence_frame": int(
                track.get("last_seen_frame", frame_count)
            ),
            "memory_state": "hypothesis",
            "ever_confirmed": False,
            "last_memory_center": list(track.get("center") or []),
            "last_memory_parent_id": parent_id,
            "last_vlm_memory_signature": "",
        }
    )
    _update_geometry_uncertainty(track)
    _append_event(
        events,
        frame_count=frame_count,
        event="add",
        track=track,
        scope=scope,
        details={"initial_positive_evidence_count": positive_count},
    )


def _vlm_signature(state: dict[str, Any]) -> str:
    return "|".join(
        [
            str(state.get("status") or ""),
            str(state.get("verified_class_name") or ""),
            str(state.get("attempt_count") or 0),
            str(state.get("positive_view_count") or 0),
            str(state.get("negative_view_count") or 0),
        ]
    )


def update_online_memory(
    tracks: list[dict[str, Any]],
    *,
    frame_count: int,
    observed_track_ids: set[str],
    observable_track_ids_set: set[str],
    persistent_track_ids: set[str] | None,
    min_confirmations: int,
    config: OnlineMemoryConfig,
    events: list[dict[str, Any]],
    scope: str = "fixture",
) -> list[dict[str, Any]]:
    """Update persistent beliefs in-place and return the same track list."""

    if not config.enabled:
        return tracks
    persistent_ids = persistent_track_ids or set()
    for track in tracks:
        track_id = str(track.get("object_id") or "")
        if not track_id:
            continue
        _initialise_track_memory(
            track,
            frame_count=frame_count,
            config=config,
            events=events,
            scope=scope,
        )
        previous_probability = float(track["existence_probability"])
        previous_state = str(track.get("memory_state") or "hypothesis")
        previous_center = np.asarray(
            track.get("last_memory_center") or track.get("center") or [],
            dtype=np.float64,
        ).reshape(-1)
        log_odds = float(track["existence_log_odds"])
        is_observed = track_id in observed_track_ids
        is_observable = track_id in observable_track_ids_set

        if is_observed:
            track["visible_miss_count"] = 0
            if int(track.get("last_positive_evidence_frame", -1)) < int(
                frame_count
            ):
                log_odds += float(config.positive_log_odds)
                track["positive_evidence_count"] = int(
                    track.get("positive_evidence_count", 0)
                ) + 1
                track["last_positive_evidence_frame"] = int(frame_count)
                class_name = str(track.get("class_name") or "unknown")
                class_evidence = dict(track.get("class_evidence") or {})
                class_evidence[class_name] = float(
                    class_evidence.get(class_name, 0.0)
                ) + float(config.class_evidence_weight)
                track["class_evidence"] = class_evidence
                parent_id = str(track.get("parent_id") or "floor_0")
                parent_evidence = dict(track.get("parent_evidence") or {})
                parent_evidence[parent_id] = float(
                    parent_evidence.get(parent_id, 0.0)
                ) + float(config.parent_evidence_weight)
                track["parent_evidence"] = parent_evidence
                _append_event(
                    events,
                    frame_count=frame_count,
                    event="update",
                    track=track,
                    scope=scope,
                    details={"evidence": "positive_semantic_observation"},
                )
        elif is_observable and int(
            track.get("last_visible_miss_frame", -1)
        ) < int(frame_count):
            log_odds += float(config.visible_miss_log_odds)
            track["visible_miss_count"] = int(track.get("visible_miss_count", 0)) + 1
            track["total_visible_miss_count"] = int(
                track.get("total_visible_miss_count", 0)
            ) + 1
            track["last_visible_miss_frame"] = int(frame_count)
            _append_event(
                events,
                frame_count=frame_count,
                event="negative_observation",
                track=track,
                scope=scope,
                details={"evidence": "visible_unoccluded_semantic_miss"},
            )

        vlm_state = track.get("online_vlm_verification")
        if isinstance(vlm_state, dict):
            signature = _vlm_signature(vlm_state)
            if signature and signature != str(
                track.get("last_vlm_memory_signature") or ""
            ):
                status = str(vlm_state.get("status") or "")
                verified_class = str(
                    vlm_state.get("verified_class_name") or ""
                ).strip()
                if status in {"accepted", "sensor_accepted"}:
                    log_odds += float(config.vlm_positive_log_odds)
                    if verified_class and verified_class != "none":
                        class_evidence = dict(track.get("class_evidence") or {})
                        class_evidence[verified_class] = float(
                            class_evidence.get(verified_class, 0.0)
                        ) + float(config.vlm_class_evidence_weight)
                        track["class_evidence"] = class_evidence
                    _append_event(
                        events,
                        frame_count=frame_count,
                        event=(
                            "vlm_confirm"
                            if status == "accepted"
                            else "sensor_consensus_confirm"
                        ),
                        track=track,
                        scope=scope,
                        details={"verified_class_name": verified_class},
                    )
                elif status == "rejected":
                    log_odds += float(config.vlm_negative_log_odds)
                    _append_event(
                        events,
                        frame_count=frame_count,
                        event="vlm_reject",
                        track=track,
                        scope=scope,
                    )
                track["last_vlm_memory_signature"] = signature

        probability = _sigmoid(log_odds)
        track["existence_log_odds"] = float(log_odds)
        track["existence_probability"] = float(probability)
        track["class_probabilities"] = _normalise_distribution(
            dict(track.get("class_evidence") or {})
        )
        track["parent_probabilities"] = _normalise_distribution(
            dict(track.get("parent_evidence") or {})
        )
        track["last_memory_update_frame"] = int(frame_count)
        _update_geometry_uncertainty(track)

        current_center = np.asarray(
            track.get("center") or [], dtype=np.float64
        ).reshape(-1)
        if (
            is_observed
            and previous_center.size >= 3
            and current_center.size >= 3
        ):
            displacement = float(
                np.linalg.norm(current_center[:3] - previous_center[:3])
            )
            if displacement >= float(config.move_threshold_m):
                _append_event(
                    events,
                    frame_count=frame_count,
                    event="move",
                    track=track,
                    scope=scope,
                    details={"displacement_m": displacement},
                )
        if is_observed:
            track["last_memory_center"] = current_center.astype(float).tolist()

        current_parent = str(track.get("parent_id") or "floor_0")
        previous_parent = str(track.get("last_memory_parent_id") or "floor_0")
        if is_observed and current_parent != previous_parent:
            _append_event(
                events,
                frame_count=frame_count,
                event="reparent",
                track=track,
                scope=scope,
                details={
                    "previous_parent_id": previous_parent,
                    "parent_id": current_parent,
                },
            )
        track["last_memory_parent_id"] = current_parent

        enough_confirmations = int(track.get("seen_checks", 0)) >= max(
            1, int(min_confirmations)
        )
        if track_id in persistent_ids and enough_confirmations:
            state = "persistent"
        elif probability >= float(config.confirmation_probability) and enough_confirmations:
            state = "confirmed"
            track["ever_confirmed"] = True
        elif (
            bool(track.get("ever_confirmed"))
            and probability >= float(config.retention_probability)
        ):
            state = "stale"
        elif (
            probability <= float(config.removal_probability)
            and int(track.get("visible_miss_count", 0))
            >= max(1, int(config.min_visible_misses_for_removal))
        ):
            state = "removed"
            track.setdefault("removed_frame", int(frame_count))
        else:
            state = "hypothesis"
        track["memory_state"] = state

        if state != previous_state:
            transition_event = {
                "confirmed": "confirm",
                "persistent": "pin",
                "stale": "stale",
                "removed": "remove",
                "hypothesis": (
                    "restore_hypothesis"
                    if previous_state == "removed"
                    else "demote"
                ),
            }.get(state, "state_change")
            _append_event(
                events,
                frame_count=frame_count,
                event=transition_event,
                track=track,
                scope=scope,
                details={
                    "previous_state": previous_state,
                    "previous_existence_probability": previous_probability,
                },
            )
    return tracks


def memory_candidates(
    tracks: Iterable[dict[str, Any]],
    *,
    min_confirmations: int,
    persistent_track_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Materialize the authoritative long-term memory without TTL deletion."""

    persistent_ids = persistent_track_ids or set()
    candidates: list[dict[str, Any]] = []
    for source in tracks:
        track_id = str(source.get("object_id") or "")
        if int(source.get("seen_checks", 0)) < max(1, int(min_confirmations)):
            continue
        state = str(source.get("memory_state") or "hypothesis")
        is_persistent = track_id in persistent_ids or state == "persistent"
        if state not in {"confirmed", "stale", "persistent"} and not is_persistent:
            continue
        item = dict(source)
        item["online_track_state"] = (
            "persistent_history"
            if is_persistent or state == "stale"
            else "active_confirmation_window"
        )
        item["semantic_state"] = state
        candidates.append(item)
    return sorted(
        candidates,
        key=lambda item: (
            float(item.get("existence_probability", 0.0)),
            int(item.get("seen_checks", 0)),
            float(item.get("confidence", 0.0)),
        ),
        reverse=True,
    )


def online_memory_summary(
    *,
    frame_count: int,
    fixture_tracks: list[dict[str, Any]],
    dynamic_tracks: list[dict[str, Any]],
    events: list[dict[str, Any]],
    visibility_audit: dict[str, dict[str, Any]],
    config: OnlineMemoryConfig,
) -> dict[str, Any]:
    def state_counts(tracks: list[dict[str, Any]]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for track in tracks:
            state = str(track.get("memory_state") or "uninitialized")
            counts[state] = counts.get(state, 0) + 1
        return dict(sorted(counts.items()))

    return {
        "schema_version": "dream/online-probabilistic-memory/v1",
        "frame": int(frame_count),
        "config": config.to_dict(),
        "fixture_state_counts": state_counts(fixture_tracks),
        "dynamic_state_counts": state_counts(dynamic_tracks),
        "fixture_tracks": fixture_tracks,
        "dynamic_tracks": dynamic_tracks,
        "visibility_audit": visibility_audit,
        "event_count": len(events),
        "events": events,
        "ground_truth_used": False,
    }
