from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Match:
    frame: int
    gt_id: str
    predicted_id: str
    distance_m: float


def _class_name(value: Any) -> str:
    return " ".join(
        str(value or "").strip().lower().replace("_", " ").replace("-", " ").split()
    )


def _center(state: dict[str, Any]) -> np.ndarray | None:
    try:
        value = np.asarray(state.get("center"), dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if value.size < 3 or not np.all(np.isfinite(value[:3])):
        return None
    return value[:3]


def _is_present(state: Any) -> bool:
    """Use the timeline convention that an existing state is present by default."""

    return bool(isinstance(state, dict) and state.get("present", True))


def _present_objects(frame: dict[str, Any]) -> dict[str, dict[str, Any]]:
    objects = frame.get("objects") or {}
    if not isinstance(objects, dict):
        raise ValueError("timeline frame objects must be a dictionary")
    return {
        str(object_id): state
        for object_id, state in objects.items()
        if isinstance(state, dict) and _is_present(state)
    }


def _frames(timeline: dict[str, Any]) -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    for item in timeline.get("frames") or []:
        if not isinstance(item, dict) or "frame" not in item:
            raise ValueError("each timeline frame must contain a frame index")
        index = int(item["frame"])
        if index in result:
            raise ValueError(f"duplicate timeline frame: {index}")
        result[index] = item
    if not result:
        raise ValueError("timeline contains no frames")
    return result


def _match_frame(
    frame_index: int,
    ground_truth: dict[str, dict[str, Any]],
    prediction: dict[str, dict[str, Any]],
    *,
    max_center_distance_m: float,
) -> list[Match]:
    gt_items = list(ground_truth.items())
    predicted_items = list(prediction.items())
    if not gt_items or not predicted_items:
        return []
    invalid = max(1e6, max_center_distance_m * 1000.0)
    costs = np.full((len(gt_items), len(predicted_items)), invalid, dtype=np.float64)
    for gt_index, (_gt_id, gt_state) in enumerate(gt_items):
        gt_center = _center(gt_state)
        gt_class = _class_name(gt_state.get("class_name"))
        if gt_center is None or not gt_class:
            continue
        for predicted_index, (_predicted_id, predicted_state) in enumerate(predicted_items):
            predicted_center = _center(predicted_state)
            predicted_class = _class_name(predicted_state.get("class_name"))
            if predicted_center is None or predicted_class != gt_class:
                continue
            costs[gt_index, predicted_index] = float(np.linalg.norm(gt_center - predicted_center))
    rows, columns = linear_sum_assignment(costs)
    matches: list[Match] = []
    for row, column in zip(rows.tolist(), columns.tolist()):
        distance = float(costs[row, column])
        if distance <= max_center_distance_m:
            matches.append(
                Match(
                    frame=frame_index,
                    gt_id=gt_items[row][0],
                    predicted_id=predicted_items[column][0],
                    distance_m=distance,
                )
            )
    return matches


def _global_identity_assignment(
    matches: Iterable[Match],
    gt_ids: set[str],
    predicted_ids: set[str],
) -> dict[str, str]:
    if not gt_ids or not predicted_ids:
        return {}
    gt_list = sorted(gt_ids)
    predicted_list = sorted(predicted_ids)
    cooccurrence = np.zeros((len(gt_list), len(predicted_list)), dtype=np.int64)
    gt_lookup = {value: index for index, value in enumerate(gt_list)}
    predicted_lookup = {value: index for index, value in enumerate(predicted_list)}
    for match in matches:
        cooccurrence[gt_lookup[match.gt_id], predicted_lookup[match.predicted_id]] += 1
    rows, columns = linear_sum_assignment(-cooccurrence)
    return {
        gt_list[row]: predicted_list[column]
        for row, column in zip(rows.tolist(), columns.tolist())
        if int(cooccurrence[row, column]) > 0
    }


def _event_type(
    previous: dict[str, Any] | None,
    current: dict[str, Any] | None,
    *,
    movement_threshold_m: float,
) -> str | None:
    was_present = _is_present(previous)
    is_present = _is_present(current)
    if not was_present and is_present:
        return "appear"
    if was_present and not is_present:
        return "disappear"
    if not was_present or not is_present or previous is None or current is None:
        return None
    if previous.get("parent_id") != current.get("parent_id"):
        return "reparent"
    previous_center, current_center = _center(previous), _center(current)
    if (
        previous_center is not None
        and current_center is not None
        and float(np.linalg.norm(previous_center - current_center)) >= movement_threshold_m
    ):
        return "move"
    return None


def _state_detected(
    event_type: str,
    gt_state: dict[str, Any] | None,
    predicted_state: dict[str, Any] | None,
    *,
    max_center_distance_m: float,
) -> bool:
    predicted_present = _is_present(predicted_state)
    if event_type == "disappear":
        return not predicted_present
    if not predicted_present or gt_state is None or predicted_state is None:
        return False
    if event_type == "reparent" and predicted_state.get("parent_id") != gt_state.get("parent_id"):
        gt_parent_class = str(gt_state.get("parent_class_name") or "").strip().lower()
        predicted_parent_class = str(
            predicted_state.get("parent_class_name") or ""
        ).strip().lower()
        if not gt_parent_class or predicted_parent_class != gt_parent_class:
            return False
    gt_center, predicted_center = _center(gt_state), _center(predicted_state)
    return bool(
        gt_center is not None
        and predicted_center is not None
        and float(np.linalg.norm(gt_center - predicted_center)) <= max_center_distance_m
    )


def _matched_prediction_id(matches: Iterable[Match], gt_id: str) -> str | None:
    return next(
        (match.predicted_id for match in matches if match.gt_id == gt_id),
        None,
    )


def _post_acquisition_false_absence(
    *,
    frame_indices: list[int],
    gt_frames: dict[int, dict[str, Any]],
    per_frame_matches: dict[int, list[Match]],
    gt_ids: Iterable[str],
) -> dict[str, Any]:
    """Summarize observable tracking dropouts without claiming an internal delete.

    A checkpoint is eligible only after the GT object has first been matched in
    the current continuous-presence interval.  An eligible checkpoint with a
    present GT object but no class-and-position match is a false absence.  This
    is intentionally narrower and more auditable than calling every miss a
    "false deletion", because prediction timelines do not expose the internal
    operation that removed or hid a track.
    """

    matched_by_frame = {
        frame_index: {match.gt_id for match in per_frame_matches[frame_index]}
        for frame_index in frame_indices
    }
    eligible_checkpoints = 0
    false_absence_checkpoints = 0
    episodes = 0
    affected_objects: set[str] = set()
    for gt_id in sorted(gt_ids):
        acquired = False
        in_false_absence = False
        for frame_index in frame_indices:
            state = (gt_frames[frame_index].get("objects") or {}).get(gt_id)
            if not _is_present(state):
                acquired = False
                in_false_absence = False
                continue
            matched = gt_id in matched_by_frame[frame_index]
            if matched:
                acquired = True
                in_false_absence = False
            if not acquired:
                continue
            eligible_checkpoints += 1
            if matched:
                continue
            false_absence_checkpoints += 1
            affected_objects.add(gt_id)
            if not in_false_absence:
                episodes += 1
                in_false_absence = True
    return {
        "eligible_gt_present_checkpoints": int(eligible_checkpoints),
        "false_absence_checkpoints": int(false_absence_checkpoints),
        "false_absence_rate": (
            float(false_absence_checkpoints / eligible_checkpoints)
            if eligible_checkpoints
            else None
        ),
        "episodes": int(episodes),
        "affected_gt_objects": len(affected_objects),
        "definition": (
            "GT-present checkpoints without a class-and-position match, counted "
            "from and including the first acquisition checkpoint in the same "
            "continuous-presence interval"
        ),
        "internal_delete_event_observable": False,
    }


def evaluate_dynamic_timeline(
    predicted_timeline: dict[str, Any],
    ground_truth_timeline: dict[str, Any],
    *,
    max_center_distance_m: float = 1.0,
    movement_threshold_m: float = 0.25,
) -> dict[str, Any]:
    """Evaluate time-indexed object memory without exposing GT to the algorithm."""

    gt_frames = _frames(ground_truth_timeline)
    predicted_frames = _frames(predicted_timeline)
    frame_indices = sorted(gt_frames)
    all_matches: list[Match] = []
    gt_detections = 0
    predicted_detections = 0
    gt_ids: set[str] = set()
    predicted_ids: set[str] = set()
    per_frame_matches: dict[int, list[Match]] = {}
    for frame_index in frame_indices:
        gt_objects = _present_objects(gt_frames[frame_index])
        predicted_objects = _present_objects(predicted_frames.get(frame_index, {"objects": {}}))
        gt_detections += len(gt_objects)
        predicted_detections += len(predicted_objects)
        gt_ids.update(gt_objects)
        predicted_ids.update(predicted_objects)
        matches = _match_frame(
            frame_index,
            gt_objects,
            predicted_objects,
            max_center_distance_m=max_center_distance_m,
        )
        per_frame_matches[frame_index] = matches
        all_matches.extend(matches)

    identity_map = _global_identity_assignment(all_matches, gt_ids, predicted_ids)
    cooccurrence = defaultdict(int)
    for match in all_matches:
        cooccurrence[(match.gt_id, match.predicted_id)] += 1
    idtp = sum(cooccurrence[(gt_id, predicted_id)] for gt_id, predicted_id in identity_map.items())
    idfp = predicted_detections - idtp
    idfn = gt_detections - idtp
    id_precision = idtp / (idtp + idfp) if idtp + idfp else 0.0
    id_recall = idtp / (idtp + idfn) if idtp + idfn else 0.0
    idf1 = 2 * idtp / (2 * idtp + idfp + idfn) if 2 * idtp + idfp + idfn else 0.0

    previous_match: dict[str, str] = {}
    id_switches = 0
    for frame_index in frame_indices:
        for match in per_frame_matches[frame_index]:
            old = previous_match.get(match.gt_id)
            if old is not None and old != match.predicted_id:
                id_switches += 1
            previous_match[match.gt_id] = match.predicted_id

    presence_tp = presence_fp = presence_fn = 0
    all_gt_ids = sorted(
        {
            str(object_id)
            for item in gt_frames.values()
            for object_id in (item.get("objects") or {})
        }
    )
    for frame_index in frame_indices:
        gt_objects = gt_frames[frame_index].get("objects") or {}
        predicted_objects = predicted_frames.get(frame_index, {}).get("objects") or {}
        for gt_id in all_gt_ids:
            gt_present = _is_present(gt_objects.get(gt_id))
            predicted_id = identity_map.get(gt_id)
            predicted_present = _is_present(
                predicted_objects.get(predicted_id) if predicted_id else None
            )
            if gt_present and predicted_present:
                presence_tp += 1
            elif not gt_present and predicted_present:
                presence_fp += 1
            elif gt_present and not predicted_present:
                presence_fn += 1
    presence_precision = presence_tp / (presence_tp + presence_fp) if presence_tp + presence_fp else 0.0
    presence_recall = presence_tp / (presence_tp + presence_fn) if presence_tp + presence_fn else 0.0
    presence_f1 = (
        2 * presence_precision * presence_recall / (presence_precision + presence_recall)
        if presence_precision + presence_recall
        else 0.0
    )

    event_specs: list[dict[str, Any]] = []
    for previous_frame, current_frame in zip(frame_indices, frame_indices[1:]):
        previous_objects = gt_frames[previous_frame].get("objects") or {}
        current_objects = gt_frames[current_frame].get("objects") or {}
        for gt_id in all_gt_ids:
            current_state = current_objects.get(gt_id)
            event_type = _event_type(
                previous_objects.get(gt_id),
                current_state,
                movement_threshold_m=movement_threshold_m,
            )
            if event_type is None:
                continue
            event_frame = current_frame
            if (
                isinstance(current_state, dict)
                and str(current_state.get("last_event") or "") == event_type
                and current_state.get("last_event_frame") is not None
            ):
                source_event_frame = int(current_state["last_event_frame"])
                if previous_frame < source_event_frame <= current_frame:
                    event_frame = source_event_frame
            event_specs.append(
                {
                    "object_id": gt_id,
                    "event": event_type,
                    "frame": event_frame,
                    "previous_evaluation_checkpoint": previous_frame,
                    "first_evaluation_checkpoint": current_frame,
                }
            )

    # A change can only be credited before the next GT change of the same
    # object.  Otherwise (for example) a second move could incorrectly satisfy
    # the first move and make its latency look finite.
    indices_by_object: dict[str, list[int]] = defaultdict(list)
    for index, item in enumerate(event_specs):
        indices_by_object[item["object_id"]].append(index)
    for indices in indices_by_object.values():
        for current_index, next_index in zip(indices, indices[1:]):
            event_specs[current_index]["next_event_checkpoint_exclusive"] = event_specs[
                next_index
            ]["first_evaluation_checkpoint"]

    event_records: list[dict[str, Any]] = []
    latencies: dict[str, list[int]] = defaultdict(list)
    for event in event_specs:
        gt_id = str(event["object_id"])
        event_type = str(event["event"])
        event_frame = int(event["frame"])
        previous_frame = int(event["previous_evaluation_checkpoint"])
        current_frame = int(event["first_evaluation_checkpoint"])
        next_event_checkpoint = event.get("next_event_checkpoint_exclusive")
        previous_predicted_id = _matched_prediction_id(
            per_frame_matches[previous_frame], gt_id
        )
        current_predicted_id = _matched_prediction_id(
            per_frame_matches[current_frame], gt_id
        )
        if event_type == "appear":
            # Appearance does not require a pre-existing identity.  A global
            # assignment lets a later checkpoint detect an initially missed
            # appearance, provided no subsequent GT event has occurred.
            predicted_id = current_predicted_id or identity_map.get(gt_id)
            eligible = True
        else:
            # Move, reparent, and disappearance are changes to an already
            # acquired identity; detecting a new unrelated track is not enough.
            predicted_id = previous_predicted_id
            eligible = predicted_id is not None
        candidate_frames = [
            frame_index
            for frame_index in frame_indices
            if frame_index >= current_frame
            and (
                next_event_checkpoint is None
                or frame_index < int(next_event_checkpoint)
            )
        ]
        detected_frame = None
        if eligible and predicted_id is not None:
            for candidate_frame in candidate_frames:
                gt_state = (gt_frames[candidate_frame].get("objects") or {}).get(gt_id)
                predicted_state = (
                    predicted_frames.get(candidate_frame, {}).get("objects") or {}
                ).get(predicted_id)
                if _state_detected(
                    event_type,
                    gt_state,
                    predicted_state,
                    max_center_distance_m=max_center_distance_m,
                ):
                    detected_frame = candidate_frame
                    break
        latency = None if detected_frame is None else detected_frame - event_frame
        if latency is not None:
            latencies[event_type].append(latency)

        stale_checkpoints = None
        stale_retention_lower_bound = None
        stale_retention_censored = None
        if event_type == "disappear" and eligible and predicted_id is not None:
            stale_frames = [
                frame_index
                for frame_index in candidate_frames
                if (detected_frame is None or frame_index < detected_frame)
                and _is_present(
                    (
                        predicted_frames.get(frame_index, {}).get("objects") or {}
                    ).get(predicted_id)
                )
            ]
            stale_checkpoints = len(stale_frames)
            stale_retention_censored = detected_frame is None
            if detected_frame is None and candidate_frames:
                stale_retention_lower_bound = max(
                    0, int(candidate_frames[-1]) - event_frame
                )

        event_records.append(
            {
                **event,
                "next_event_checkpoint_exclusive": next_event_checkpoint,
                "last_evaluation_checkpoint": (
                    candidate_frames[-1] if candidate_frames else None
                ),
                "predicted_id": predicted_id,
                "eligible": bool(eligible),
                "detected_frame": detected_frame,
                "latency_frames": latency,
                "stale_retention_checkpoints": stale_checkpoints,
                "stale_retention_censored": stale_retention_censored,
                "stale_retention_lower_bound_frames": stale_retention_lower_bound,
            }
        )

    latency_summary: dict[str, dict[str, Any]] = {}
    for event_type in ("appear", "disappear", "move", "reparent"):
        typed_records = [
            item for item in event_records if item["event"] == event_type
        ]
        values = latencies[event_type]
        eligible_records = [item for item in typed_records if item["eligible"]]
        eligible_detected = sum(
            item["detected_frame"] is not None for item in eligible_records
        )
        latency_summary[event_type] = {
            "events": len(typed_records),
            "detected": len(values),
            "undetected": len(typed_records) - len(values),
            "detected_rate": (
                float(len(values) / len(typed_records)) if typed_records else None
            ),
            "eligible_events": len(eligible_records),
            "eligible_detected": int(eligible_detected),
            "eligible_detected_rate": (
                float(eligible_detected / len(eligible_records))
                if eligible_records
                else None
            ),
            # Latency is necessarily conditional on successful detection; the
            # accompanying detected_rate prevents selective low-latency claims.
            "mean_frames": float(np.mean(values)) if values else None,
            "median_frames": float(np.median(values)) if values else None,
            "max_frames": int(max(values)) if values else None,
        }

    present_event_types = [
        event_type
        for event_type, item in latency_summary.items()
        if item["events"] > 0
    ]
    all_latency_values = [
        int(item["latency_frames"])
        for item in event_records
        if item["latency_frames"] is not None
    ]
    event_count = len(event_records)
    detected_count = len(all_latency_values)
    eligible_records = [item for item in event_records if item["eligible"]]
    eligible_detected_count = sum(
        item["detected_frame"] is not None for item in eligible_records
    )
    type_mean_latencies = [
        float(latency_summary[event_type]["mean_frames"])
        for event_type in present_event_types
        if latency_summary[event_type]["mean_frames"] is not None
    ]
    event_detection = {
        "events": event_count,
        "detected": detected_count,
        "undetected": event_count - detected_count,
        "micro_detected_rate": (
            float(detected_count / event_count) if event_count else None
        ),
        "macro_detected_rate": (
            float(
                np.mean(
                    [
                        latency_summary[event_type]["detected_rate"]
                        for event_type in present_event_types
                    ]
                )
            )
            if present_event_types
            else None
        ),
        "eligible_events": len(eligible_records),
        "eligible_detected": int(eligible_detected_count),
        "eligible_micro_detected_rate": (
            float(eligible_detected_count / len(eligible_records))
            if eligible_records
            else None
        ),
        "mean_latency_frames_detected": (
            float(np.mean(all_latency_values)) if all_latency_values else None
        ),
        "median_latency_frames_detected": (
            float(np.median(all_latency_values)) if all_latency_values else None
        ),
        "macro_mean_latency_frames_detected_types": (
            float(np.mean(type_mean_latencies)) if type_mean_latencies else None
        ),
        "latency_conditioning": "successfully detected events only",
    }

    disappear_records = [
        item
        for item in event_records
        if item["event"] == "disappear" and item["eligible"]
    ]
    resolved_disappearances = [
        item for item in disappear_records if item["detected_frame"] is not None
    ]
    censored_disappearances = [
        item for item in disappear_records if item["detected_frame"] is None
    ]
    stale_retention = {
        "disappear_events": sum(
            item["event"] == "disappear" for item in event_records
        ),
        "eligible_events": len(disappear_records),
        "resolved_events": len(resolved_disappearances),
        "censored_events": len(censored_disappearances),
        "resolution_rate": (
            float(len(resolved_disappearances) / len(disappear_records))
            if disappear_records
            else None
        ),
        "mean_frames_resolved": (
            float(
                np.mean(
                    [
                        item["latency_frames"]
                        for item in resolved_disappearances
                    ]
                )
            )
            if resolved_disappearances
            else None
        ),
        "median_frames_resolved": (
            float(
                np.median(
                    [
                        item["latency_frames"]
                        for item in resolved_disappearances
                    ]
                )
            )
            if resolved_disappearances
            else None
        ),
        "stale_checkpoints": int(
            sum(
                int(item["stale_retention_checkpoints"] or 0)
                for item in disappear_records
            )
        ),
        "mean_censored_lower_bound_frames": (
            float(
                np.mean(
                    [
                        item["stale_retention_lower_bound_frames"]
                        for item in censored_disappearances
                        if item["stale_retention_lower_bound_frames"] is not None
                    ]
                )
            )
            if any(
                item["stale_retention_lower_bound_frames"] is not None
                for item in censored_disappearances
            )
            else None
        ),
        "definition": (
            "time from a GT disappearance to absence of the previously matched "
            "predicted identity; unresolved intervals are right-censored at the "
            "next GT event or final evaluation checkpoint"
        ),
    }
    false_absence = _post_acquisition_false_absence(
        frame_indices=frame_indices,
        gt_frames=gt_frames,
        per_frame_matches=per_frame_matches,
        gt_ids=all_gt_ids,
    )

    return {
        "schema_version": "pbd-ag/dynamic-metrics/v1",
        "frame_count": len(frame_indices),
        "thresholds": {
            "max_center_distance_m": float(max_center_distance_m),
            "movement_threshold_m": float(movement_threshold_m),
        },
        "identity": {
            "idf1": float(idf1),
            "id_precision": float(id_precision),
            "id_recall": float(id_recall),
            "idtp": int(idtp),
            "idfp": int(idfp),
            "idfn": int(idfn),
            "id_switches": int(id_switches),
            "global_assignment": identity_map,
        },
        "presence_state": {
            "precision": float(presence_precision),
            "recall": float(presence_recall),
            "f1": float(presence_f1),
            "tp": int(presence_tp),
            "fp": int(presence_fp),
            "fn": int(presence_fn),
        },
        "change_detection_latency": latency_summary,
        "event_detection": event_detection,
        "stale_retention": stale_retention,
        "post_acquisition_false_absence": false_absence,
        "events": event_records,
        "ground_truth_used_by_algorithm": False,
    }
