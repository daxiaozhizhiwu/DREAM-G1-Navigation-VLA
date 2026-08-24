#!/usr/bin/env python3
"""Summarize independent active-policy rollouts under one frozen protocol.

The primary quality measure is the class- and geometry-matched *online coarse
fixture-node F1*.  It is evaluated against the same frozen full-scene GT at
every saved checkpoint.  Per-policy observable GT is deliberately not used:
changing the denominator with the trajectory would reward policies that avoid
hard-to-see objects.

This script never reruns perception and never exposes GT to a policy.  It only
evaluates immutable ``fixture_scene_graph_frame_*.json`` products after all
rollouts have completed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.simulation.ground_truth import evaluate_scene_graph  # noqa: E402


CHECKPOINT_RE = re.compile(r"fixture_scene_graph_frame_(\d+)\.json$")
DISPLAY_NAMES = {
    "pbd_ag": "PBD-AG",
    "full_guai": "Full GUAI",
    "wo_graph_frontier": "w/o Graph-to-Frontier",
    "frontier": "Frontier-only",
    "geometry_only": "Geometry-only",
    "random": "Random",
    "nearest": "Nearest",
    "vlfm": "VLFM",
}


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_ground_truth_sha256(payload: dict[str, Any]) -> str:
    """Hash GT semantics while excluding the episode-specific graph ID."""

    canonical = json.loads(json.dumps(payload))
    canonical.pop("graph_id", None)
    serialized = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def read_jsonl_objects(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"invalid JSONL at {path}:{line_number}: {exc}"
            ) from exc
        if not isinstance(payload, dict):
            raise ValueError(
                f"expected a JSON object at {path}:{line_number}"
            )
        records.append(payload)
    return records


def _record_frame(record: dict[str, Any]) -> int | None:
    for key in ("frame", "processed_frames", "decision_frame"):
        value = record.get(key)
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
    return None


def _graph_score_values(value: Any) -> Iterable[float]:
    """Yield graph-uncertainty scores without mistaking weights for scores."""

    score_keys = {
        "graph_uncertainty_score",
        "graph_score",
        "selected_graph_score",
        "max_graph_score",
        "graph_guidance_score",
    }
    if isinstance(value, dict):
        for key, child in value.items():
            if key in score_keys:
                try:
                    numeric = float(child)
                except (TypeError, ValueError):
                    pass
                else:
                    if math.isfinite(numeric):
                        yield numeric
            elif isinstance(child, (dict, list, tuple)):
                yield from _graph_score_values(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _graph_score_values(child)


def summarize_frontier_guidance_decisions(
    episode: Path,
    *,
    frame_budget: int,
) -> dict[str, Any]:
    """Summarize the causal graph-guidance audit stream.

    Legacy episodes legitimately have no audit stream and receive zero
    diagnostic counts.  New v3 episodes write the stream in ``02_mapping``.
    Only decisions at or before the formal frame budget are included.
    """

    candidates = [
        episode / "02_mapping" / "frontier_guidance_decisions.jsonl",
        episode / "frontier_guidance_decisions.jsonl",
    ]
    existing = [path for path in candidates if path.is_file()]
    if not existing:
        recursive = sorted(episode.glob("*/frontier_guidance_decisions.jsonl"))
        existing = [path for path in recursive if path.is_file()]
    if len(existing) > 1:
        raise ValueError(
            "multiple frontier-guidance audit streams found for "
            f"{episode}: {existing}"
        )
    if not existing:
        return {
            "frontier_guidance_decisions_path": None,
            "frontier_guidance_decision_count": 0,
            "frontier_guidance_nonzero_count": 0,
            "frontier_guidance_selection_changed_count": 0,
            "frontier_guidance_selection_changed_rate": 0.0,
            "frontier_guidance_issued_decision_count": 0,
            "frontier_guidance_issued_nonzero_count": 0,
            "frontier_guidance_issued_graph_changed_count": 0,
            "frontier_guidance_issued_graph_changed_rate": 0.0,
            "frontier_guidance_executed_selection_changed_count": 0,
            "frontier_guidance_executed_selection_changed_rate": 0.0,
        }

    path = existing[0]
    records = [
        record
        for record in read_jsonl_objects(path)
        if (
            _record_frame(record) is None
            or int(_record_frame(record) or 0) <= int(frame_budget)
        )
    ]
    nonzero = 0
    changed = 0
    issued_count = 0
    issued_nonzero = 0
    issued_changed = 0
    for record in records:
        explicit_nonzero = record.get("graph_guidance_nonzero")
        if explicit_nonzero is None:
            explicit_nonzero = record.get("nonzero_graph_guidance")
        score_nonzero = any(
            abs(score) > 1.0e-12
            for score in _graph_score_values(record)
        )
        record_nonzero = bool(explicit_nonzero) or score_nonzero
        record_changed = bool(
            record.get("selection_changed_by_graph", False)
        )
        record_issued = bool(
            record.get("issued_as_navigation_command", False)
        )
        if "executed_selection_changed_by_graph" in record:
            executed_changed = bool(
                record.get("executed_selection_changed_by_graph")
            )
        else:
            # Backward-compatible fallback for the earliest v3 audit schema:
            # an issued ranking change was the best available proxy.
            executed_changed = record_issued and record_changed
        if record_nonzero:
            nonzero += 1
        if record_changed:
            changed += 1
        if record_issued:
            issued_count += 1
            if record_nonzero:
                issued_nonzero += 1
            if executed_changed:
                issued_changed += 1
    decision_count = len(records)
    return {
        "frontier_guidance_decisions_path": str(path.resolve()),
        "frontier_guidance_decision_count": decision_count,
        "frontier_guidance_nonzero_count": nonzero,
        "frontier_guidance_selection_changed_count": changed,
        "frontier_guidance_selection_changed_rate": (
            changed / decision_count if decision_count else 0.0
        ),
        "frontier_guidance_issued_decision_count": issued_count,
        "frontier_guidance_issued_nonzero_count": issued_nonzero,
        "frontier_guidance_issued_graph_changed_count": issued_changed,
        "frontier_guidance_issued_graph_changed_rate": (
            issued_changed / issued_count if issued_count else 0.0
        ),
        "frontier_guidance_executed_selection_changed_count": (
            issued_changed
        ),
        "frontier_guidance_executed_selection_changed_rate": (
            issued_changed / issued_count if issued_count else 0.0
        ),
    }


def checkpoint_frame(path: Path) -> int:
    match = CHECKPOINT_RE.search(path.name)
    if match is None:
        raise ValueError(f"invalid online fixture checkpoint name: {path}")
    return int(match.group(1))


def normalized_trapezoid_auc(
    points: Iterable[tuple[int, float]],
    *,
    frame_budget: int,
) -> float:
    """Return trapezoidal F1-frame AUC normalized to [0, 1].

    The online graph is empty before the first saved checkpoint, so ``(0, 0)``
    is inserted when absent.  A checkpoint exactly at ``frame_budget`` is
    required; this prevents silently extrapolating an early-stopped rollout.
    """

    budget = int(frame_budget)
    if budget <= 0:
        raise ValueError("frame_budget must be positive")
    ordered = sorted(
        (int(frame), float(value))
        for frame, value in points
        if 0 <= int(frame) <= budget
    )
    if not ordered:
        raise ValueError("no quality checkpoints within the frame budget")
    if len({frame for frame, _value in ordered}) != len(ordered):
        raise ValueError("duplicate quality checkpoint frame")
    if ordered[-1][0] != budget:
        raise ValueError(
            f"quality checkpoint at exact frame budget {budget} is required"
        )
    if ordered[0][0] != 0:
        ordered.insert(0, (0, 0.0))
    area = 0.0
    for (left_frame, left_value), (right_frame, right_value) in zip(
        ordered, ordered[1:]
    ):
        if right_frame <= left_frame:
            raise ValueError("quality checkpoint frames must increase")
        if not (
            math.isfinite(left_value)
            and math.isfinite(right_value)
            and 0.0 <= left_value <= 1.0
            and 0.0 <= right_value <= 1.0
        ):
            raise ValueError("checkpoint F1 must be finite and in [0, 1]")
        area += (right_frame - left_frame) * (left_value + right_value) / 2.0
    return float(area / budget)


def path_at_frame(metric_history: Iterable[dict[str, Any]], frame: int) -> float:
    """Read cumulative executed path at a frame, using the latest prior sample."""

    candidates: list[tuple[int, float]] = []
    for item in metric_history:
        if not isinstance(item, dict):
            continue
        item_frame = item.get("frame")
        path = item.get("path_length_m")
        if item_frame is None or path is None:
            continue
        if int(item_frame) <= int(frame):
            candidates.append((int(item_frame), float(path)))
    if not candidates:
        raise ValueError(f"no path-length sample at or before frame {frame}")
    return max(candidates, key=lambda item: item[0])[1]


def _goal_token(command: dict[str, Any]) -> tuple[Any, ...] | None:
    if not command.get("ok"):
        return None
    goal = command.get("goal_xyt")
    if not isinstance(goal, list) or len(goal) < 2:
        return None
    goal_id = str(command.get("goal_id") or "").strip()
    if goal_id:
        return ("id", goal_id)
    return (
        "pose",
        *(round(float(value), 4) for value in goal[:3]),
    )


def count_goal_transitions(
    frame_logs: Iterable[dict[str, Any]],
    *,
    frame_budget: int,
) -> dict[str, int]:
    """Count selected-goal episodes, not per-frame repeated commands."""

    total = inspection = frontier = 0
    previous: tuple[Any, ...] | None = None
    for index, item in enumerate(frame_logs, start=1):
        if not isinstance(item, dict):
            previous = None
            continue
        frame = int(item.get("processed_frames") or index)
        if frame > int(frame_budget):
            break
        command = item.get("navigation_command")
        command = command if isinstance(command, dict) else {}
        token = _goal_token(command)
        if token is None:
            previous = None
            continue
        if token == previous:
            continue
        total += 1
        mode = str(command.get("mode") or "")
        if int(command.get("priority") or 0) >= 100 or mode == "inspect_support_object":
            inspection += 1
        else:
            frontier += 1
        previous = token
    return {
        "selected_goal_transitions": total,
        "inspection_goal_transitions": inspection,
        "frontier_goal_transitions": frontier,
    }


def count_coarse_verification_calls(reports: Iterable[dict[str, Any]]) -> int:
    """Count unique coarse-verification VLM invocations.

    The verification log is append-only and later reports can repeat the full
    cumulative ``attempts`` list for a track.  Summing ``attempt_count`` over
    reports therefore over-counts.  We deduplicate detailed attempts within
    each track and use the maximum cumulative count as a conservative fallback.
    """

    groups: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"tokens": set(), "max_count": 0}
    )
    for report_index, report in enumerate(reports):
        if not isinstance(report, dict):
            continue
        object_id = str(report.get("object_id") or f"anonymous_{report_index}")
        group = groups[object_id]
        group["max_count"] = max(
            int(group["max_count"]), int(report.get("attempt_count") or 0)
        )
        for attempt_index, attempt in enumerate(report.get("attempts") or []):
            if not isinstance(attempt, dict):
                continue
            token = (
                attempt.get("frame"),
                attempt.get("source_obs_id"),
                attempt.get("image_path"),
                attempt.get("crop_path"),
                attempt.get("request_id"),
            )
            if all(value is None for value in token):
                token = ("anonymous_attempt", report_index, attempt_index)
            group["tokens"].add(token)
    return int(
        sum(
            max(len(group["tokens"]), int(group["max_count"]))
            for group in groups.values()
        )
    )


def _load_episode_manifest(episode: Path) -> dict[str, Any]:
    path = episode / "episode_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    manifest = read_json(path)
    if str(manifest.get("status") or "") != "finalized":
        raise ValueError(f"episode is not finalized: {episode}")
    return manifest


def resolve_episode_dir(
    record: dict[str, Any],
    *,
    episodes_root: Path,
) -> Path:
    direct = record.get("episode_dir") or record.get("episode")
    if direct:
        path = Path(str(direct)).expanduser()
        if path.is_dir():
            return path.resolve()
    episode_id = str(record.get("episode_id") or "").strip()
    scene = str(record.get("scene") or "").strip()
    if not episode_id:
        raise ValueError(f"matrix record has no episode_id: {record}")
    candidates = []
    if scene:
        candidates.append(episodes_root / scene / episode_id)
    candidates.append(episodes_root / episode_id)
    candidates.extend(episodes_root.glob(f"*/{episode_id}"))
    existing = sorted({path.resolve() for path in candidates if path.is_dir()})
    if len(existing) != 1:
        raise FileNotFoundError(
            f"could not resolve one episode for {episode_id}; found {existing}"
        )
    return existing[0]


def _evaluated_classes(manifest: dict[str, Any]) -> list[str]:
    classes = [
        str(item).strip()
        for item in manifest.get("evaluated_classes") or []
        if str(item).strip()
    ]
    if not classes:
        classes = [
            str(item).strip()
            for item in manifest.get("fixture_classes") or []
            if str(item).strip()
        ]
    if not classes:
        raise ValueError("episode manifest has no evaluated coarse classes")
    return sorted(set(classes))


def _gt_path(episode: Path, manifest: dict[str, Any]) -> Path:
    artifact = (manifest.get("artifacts") or {}).get("ground_truth_scene_graph")
    if artifact and Path(str(artifact)).is_file():
        return Path(str(artifact)).resolve()
    path = episode / "04_ground_truth" / "scene_graph_gt.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _initial_pose_signature(frame_logs: list[dict[str, Any]]) -> list[float] | None:
    if not frame_logs:
        return None
    pose = frame_logs[0].get("base_pose")
    if not isinstance(pose, list) or len(pose) < 2:
        return None
    try:
        return [
            round(float(pose[0][3]), 4),
            round(float(pose[1][3]), 4),
            round(math.atan2(float(pose[1][0]), float(pose[0][0])), 4),
        ]
    except (IndexError, TypeError, ValueError):
        return None


def summarize_episode(
    record: dict[str, Any],
    episode: Path,
    *,
    frame_budget: int,
    f1_threshold: float,
    max_center_distance_m: float,
) -> dict[str, Any]:
    manifest = _load_episode_manifest(episode)
    classes = _evaluated_classes(manifest)
    ground_truth_path = _gt_path(episode, manifest)
    ground_truth = read_json(ground_truth_path)
    run_summary_path = episode / "02_mapping" / "run_summary.json"
    run_summary = read_json(run_summary_path)
    if int(run_summary.get("processed_frames") or 0) < int(frame_budget):
        raise ValueError(
            f"{episode} processed fewer than {frame_budget} frames"
        )

    curve: list[dict[str, Any]] = []
    checkpoint_paths = sorted(
        (episode / "02_mapping").glob("fixture_scene_graph_frame_*.json"),
        key=checkpoint_frame,
    )
    for path in checkpoint_paths:
        frame = checkpoint_frame(path)
        if frame > int(frame_budget):
            continue
        prediction = read_json(path)
        if prediction.get("ground_truth_used") is not False:
            raise ValueError(f"checkpoint does not assert GT isolation: {path}")
        metrics = evaluate_scene_graph(
            prediction,
            ground_truth,
            classes=classes,
            max_center_distance_m=float(max_center_distance_m),
        )
        detection = metrics["node_detection"]
        curve.append(
            {
                "frame": frame,
                "f1": float(detection["f1"]),
                "precision": float(detection["precision"]),
                "recall": float(detection["recall"]),
                "true_positive": int(detection["true_positive"]),
                "predicted": int(detection["predicted"]),
                "expected": int(detection["expected"]),
                "checkpoint": str(path.resolve()),
            }
        )
    if not curve or curve[-1]["frame"] != int(frame_budget):
        raise ValueError(
            f"{episode} lacks an online graph checkpoint at frame {frame_budget}"
        )
    auc = normalized_trapezoid_auc(
        ((item["frame"], item["f1"]) for item in curve),
        frame_budget=frame_budget,
    )
    threshold_item = next(
        (item for item in curve if item["f1"] >= float(f1_threshold)),
        None,
    )
    metric_history = run_summary.get("metric_history") or []
    threshold_frame = (
        int(threshold_item["frame"]) if threshold_item is not None else None
    )
    threshold_path = (
        path_at_frame(metric_history, threshold_frame)
        if threshold_frame is not None
        else None
    )
    final_path = path_at_frame(metric_history, int(frame_budget))
    goals = count_goal_transitions(
        run_summary.get("frame_logs") or [],
        frame_budget=frame_budget,
    )
    verification = run_summary.get("online_fixture_vlm_verification") or {}
    coarse_calls = count_coarse_verification_calls(
        verification.get("reports") or []
    )
    language_calls = int(run_summary.get("vlfm_call_count") or 0)
    guidance_diagnostics = summarize_frontier_guidance_decisions(
        episode,
        frame_budget=frame_budget,
    )
    final = curve[-1]
    method = str(record.get("method") or "")
    return {
        "scene": str(record.get("scene") or manifest.get("scene") or ""),
        "method": method,
        "display_name": DISPLAY_NAMES.get(method, method),
        "seed": int(record.get("seed", manifest.get("seed", 0))),
        "episode_id": str(
            record.get("episode_id") or manifest.get("episode_id") or episode.name
        ),
        "episode_dir": str(episode.resolve()),
        "frame_budget": int(frame_budget),
        "processed_frames": int(run_summary.get("processed_frames") or 0),
        "evaluated_classes": classes,
        "frozen_gt_count": int(final["expected"]),
        "frozen_gt_path": str(ground_truth_path.resolve()),
        "frozen_gt_file_sha256": sha256_file(ground_truth_path),
        "frozen_gt_canonical_sha256": canonical_ground_truth_sha256(
            ground_truth
        ),
        "max_center_distance_m": float(max_center_distance_m),
        "graph_f1_frame_auc": auc,
        "graph_f1_at_budget": float(final["f1"]),
        "precision_at_budget": float(final["precision"]),
        "recall_at_budget": float(final["recall"]),
        "f1_threshold": float(f1_threshold),
        "threshold_reached": threshold_item is not None,
        "threshold_frame": threshold_frame,
        "threshold_checkpoint_f1": (
            float(threshold_item["f1"]) if threshold_item is not None else None
        ),
        "path_at_threshold_m": threshold_path,
        "final_path_m": final_path,
        **goals,
        "coarse_verification_vlm_calls": coarse_calls,
        "frontier_language_vlm_calls": language_calls,
        "all_reported_policy_vlm_calls": coarse_calls + language_calls,
        "path_budget_m": float(run_summary.get("path_budget_m") or 0.0),
        "vlm_call_budget": int(run_summary.get("vlfm_call_budget") or 0),
        "initial_pose_xyt": _initial_pose_signature(
            run_summary.get("frame_logs") or []
        ),
        "config_snapshot_sha256": manifest.get("config_snapshot_sha256"),
        **guidance_diagnostics,
        "quality_curve": curve,
    }


def _mean_std(values: Iterable[float | int | None]) -> tuple[float | None, float | None]:
    numeric = [
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    ]
    if not numeric:
        return None, None
    return (
        float(statistics.mean(numeric)),
        float(statistics.stdev(numeric)) if len(numeric) > 1 else 0.0,
    )


def aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["method"])].append(row)
    result: list[dict[str, Any]] = []
    metrics = [
        "graph_f1_frame_auc",
        "graph_f1_at_budget",
        "precision_at_budget",
        "recall_at_budget",
        "threshold_frame",
        "path_at_threshold_m",
        "final_path_m",
        "selected_goal_transitions",
        "inspection_goal_transitions",
        "frontier_goal_transitions",
        "coarse_verification_vlm_calls",
        "frontier_language_vlm_calls",
        "all_reported_policy_vlm_calls",
        "frontier_guidance_decision_count",
        "frontier_guidance_nonzero_count",
        "frontier_guidance_selection_changed_count",
        "frontier_guidance_selection_changed_rate",
        "frontier_guidance_issued_decision_count",
        "frontier_guidance_issued_nonzero_count",
        "frontier_guidance_issued_graph_changed_count",
        "frontier_guidance_issued_graph_changed_rate",
        "frontier_guidance_executed_selection_changed_count",
        "frontier_guidance_executed_selection_changed_rate",
    ]
    for method, method_rows in sorted(grouped.items()):
        reached = [row for row in method_rows if row["threshold_reached"]]
        aggregate: dict[str, Any] = {
            "method": method,
            "display_name": DISPLAY_NAMES.get(method, method),
            "runs": len(method_rows),
            "threshold_reached_count": len(reached),
            "threshold_success_rate": len(reached) / len(method_rows),
        }
        for metric in metrics:
            source = (
                reached
                if metric in {"threshold_frame", "path_at_threshold_m"}
                else method_rows
            )
            mean, std = _mean_std(row.get(metric) for row in source)
            aggregate[f"{metric}_mean"] = mean
            aggregate[f"{metric}_std"] = std
        result.append(aggregate)
    return result


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "--"
    return f"{float(value):.{digits}f}"


def _pm(row: dict[str, Any], metric: str, digits: int = 3) -> str:
    mean = row.get(f"{metric}_mean")
    std = row.get(f"{metric}_std")
    if mean is None:
        return "--"
    return f"{_fmt(mean, digits)} ± {_fmt(std, digits)}"


def _threshold_text(row: dict[str, Any], *, frame_budget: int) -> str:
    reached = int(row["threshold_reached_count"])
    runs = int(row["runs"])
    if reached == 0:
        return f">{frame_budget} (0/{runs})"
    suffix = "" if reached == runs else f" ({reached}/{runs})"
    return _pm(row, "threshold_frame", 1) + suffix


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    serializable = [
        {
            key: (
                json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                if isinstance(value, (list, dict))
                else value
            )
            for key, value in row.items()
            if key != "quality_curve"
        }
        for row in rows
    ]
    fieldnames = sorted({key for row in serializable for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(serializable)


def write_paper_markdown(
    path: Path,
    aggregate: list[dict[str, Any]],
    *,
    frame_budget: int,
    f1_threshold: float,
) -> None:
    lines = [
        "# Active-policy independent-rollout results",
        "",
        (
            "| Policy | F1@%d ↑ | F1–frame AUC ↑ | T@%.2f [frames] ↓ "
            "| Path@T [m] ↓ | Goals (inspect/frontier) ↓ | VLM calls "
            "(coarse/language) ↓ |" % (frame_budget, f1_threshold)
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate:
        goals = (
            f"{_pm(row, 'selected_goal_transitions', 1)} "
            f"({_pm(row, 'inspection_goal_transitions', 1)}/"
            f"{_pm(row, 'frontier_goal_transitions', 1)})"
        )
        calls = (
            f"{_pm(row, 'all_reported_policy_vlm_calls', 1)} "
            f"({_pm(row, 'coarse_verification_vlm_calls', 1)}/"
            f"{_pm(row, 'frontier_language_vlm_calls', 1)})"
        )
        lines.append(
            "| {name} | {f1} | {auc} | {threshold} | {path_t} | {goals} | {calls} |".format(
                name=row["display_name"],
                f1=_pm(row, "graph_f1_at_budget"),
                auc=_pm(row, "graph_f1_frame_auc"),
                threshold=_threshold_text(row, frame_budget=frame_budget),
                path_t=_pm(row, "path_at_threshold_m", 2),
                goals=goals,
                calls=calls,
            )
        )
    lines.extend(
        [
            "",
            (
                "AUC is the normalized trapezoidal area under online coarse "
                "fixture-node F1 versus frame, evaluated against the frozen "
                "full-scene GT. T is checkpoint-quantized; means for T and "
                "Path@T are conditional on reaching the threshold, so the "
                "reach count must be read with them."
            ),
            "",
            (
                "Coarse-verification and frontier-language calls are counted "
                "separately because they may use different VLM backends. Their "
                "sum is an invocation count, not a claim of equal latency, "
                "token cost, or compute."
            ),
            "",
            "## Graph-guidance diagnostics",
            "",
            (
                "| Policy | All decisions | All nonzero | All changed "
                "| Issued decisions | Issued nonzero | Issued changed "
                "| Issued changed rate |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in aggregate:
        lines.append(
            (
                "| {name} | {decisions} | {nonzero} | {changed} "
                "| {issued} | {issued_nonzero} | {issued_changed} "
                "| {issued_rate} |"
            ).format(
                name=row["display_name"],
                decisions=_pm(
                    row,
                    "frontier_guidance_decision_count",
                    1,
                ),
                nonzero=_pm(
                    row,
                    "frontier_guidance_nonzero_count",
                    1,
                ),
                changed=_pm(
                    row,
                    "frontier_guidance_selection_changed_count",
                    1,
                ),
                issued=_pm(
                    row,
                    "frontier_guidance_issued_decision_count",
                    1,
                ),
                issued_nonzero=_pm(
                    row,
                    "frontier_guidance_issued_nonzero_count",
                    1,
                ),
                issued_changed=_pm(
                    row,
                    "frontier_guidance_issued_graph_changed_count",
                    1,
                ),
                issued_rate=_pm(
                    row,
                    "frontier_guidance_issued_graph_changed_rate",
                    3,
                ),
            )
        )
    lines.extend(
        [
            "",
            (
                "The issued columns exclude frontier choices overridden by a "
                "P100 fixture-inspection command. They are the causal audit "
                "for navigation behavior; all counts remain diagnostic rather "
                "than task-quality metrics."
            ),
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _latex_escape(value: str) -> str:
    return (
        value.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace(" ± ", r" $\pm$ ")
    )


def write_paper_latex(
    path: Path,
    aggregate: list[dict[str, Any]],
    *,
    frame_budget: int,
    f1_threshold: float,
) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        (
            r"\caption{Policy-only active rollouts under equal budgets. "
            r"AUC uses the frozen full-scene online fixture graph.}"
        ),
        r"\label{tab:active_policy}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        (
            f"Policy & F1@{frame_budget} $\\uparrow$ & AUC $\\uparrow$ & "
            f"$T_{{{f1_threshold:.2f}}}$ $\\downarrow$ & "
            r"Path@T $\downarrow$ & VLM $\downarrow$ \\"
        ),
        r"\midrule",
    ]
    for row in aggregate:
        calls = _pm(row, "all_reported_policy_vlm_calls", 1)
        lines.append(
            "{} & {} & {} & {} & {} & {} \\\\".format(
                _latex_escape(str(row["display_name"])),
                _latex_escape(_pm(row, "graph_f1_at_budget")),
                _latex_escape(_pm(row, "graph_f1_frame_auc")),
                _latex_escape(
                    _threshold_text(row, frame_budget=frame_budget)
                ),
                _latex_escape(_pm(row, "path_at_threshold_m", 2)),
                _latex_escape(calls),
            )
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            (
                r"\vspace{1mm}\parbox{\linewidth}{\scriptsize "
                r"$T$ and Path@T are conditional on threshold attainment; "
                r"coarse-verification and frontier-language VLM calls are "
                r"logged separately in the released results.}"
            ),
            r"\end{table}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_fairness(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit fields that must be paired across methods within each seed."""

    by_scene_seed: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_scene_seed[(str(row["scene"]), int(row["seed"]))].append(row)
    violations: list[str] = []
    groups: list[dict[str, Any]] = []
    for (scene, seed), paired in sorted(by_scene_seed.items()):
        class_sets = {
            tuple(row["evaluated_classes"])
            for row in paired
        }
        gt_counts = {int(row["frozen_gt_count"]) for row in paired}
        gt_hashes = {
            str(row["frozen_gt_canonical_sha256"])
            for row in paired
            if row.get("frozen_gt_canonical_sha256")
        }
        frame_budgets = {int(row["frame_budget"]) for row in paired}
        path_budgets = {
            round(float(row["path_budget_m"]), 6)
            for row in paired
        }
        vlm_budgets = {int(row["vlm_call_budget"]) for row in paired}
        initial_poses = {
            tuple(row["initial_pose_xyt"])
            for row in paired
            if row["initial_pose_xyt"] is not None
        }
        all_initial_poses_reported = all(
            row["initial_pose_xyt"] is not None for row in paired
        )
        paired_comparison = len(paired) > 1
        checks = {
            "evaluated_classes_match": len(class_sets) == 1,
            "frozen_gt_count_matches": len(gt_counts) == 1,
            "frozen_gt_content_matches": len(gt_hashes) == 1,
            "frame_budget_matches": len(frame_budgets) == 1,
            "path_budget_matches": len(path_budgets) == 1,
            "vlm_budget_matches": len(vlm_budgets) == 1,
            "initial_pose_matches": (
                len(initial_poses) <= 1
                and (not paired_comparison or all_initial_poses_reported)
            ),
        }
        for name, ok in checks.items():
            if not ok:
                violations.append(f"{scene}/seed{seed}: {name}")
        groups.append(
            {
                "scene": scene,
                "seed": seed,
                "methods": sorted(str(row["method"]) for row in paired),
                "checks": checks,
            }
        )
    return {
        "passed": not violations,
        "violations": violations,
        "paired_groups": groups,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument(
        "--episodes-root",
        type=Path,
        default=ROOT / "simulated experiments",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-budget", type=int, default=300)
    parser.add_argument("--f1-threshold", type=float, default=0.80)
    parser.add_argument("--max-center-distance-m", type=float, default=1.0)
    parser.add_argument(
        "--allow-fairness-violations",
        action="store_true",
        help="Write diagnostic outputs instead of failing on paired-protocol mismatches.",
    )
    args = parser.parse_args()
    if not 0.0 < float(args.f1_threshold) <= 1.0:
        raise ValueError("f1-threshold must be in (0, 1]")

    matrix_path = args.matrix.expanduser().resolve()
    matrix = read_json(matrix_path)
    records = matrix.get("runs")
    if not isinstance(records, list) or not records:
        raise ValueError("matrix manifest must contain a non-empty runs list")
    seen: set[tuple[str, int]] = set()
    matrix_gt = (matrix.get("protocol") or {}).get(
        "frozen_ground_truth"
    ) or {}
    expected_gt_canonical_sha256 = str(
        matrix_gt.get("canonical_sha256") or ""
    ).strip()
    rows: list[dict[str, Any]] = []
    for raw_record in records:
        if not isinstance(raw_record, dict):
            raise ValueError("every matrix run must be a JSON object")
        key = (str(raw_record.get("method") or ""), int(raw_record.get("seed", 0)))
        if key in seen:
            raise ValueError(f"duplicate method/seed matrix entry: {key}")
        seen.add(key)
        episode = resolve_episode_dir(
            raw_record,
            episodes_root=args.episodes_root.expanduser().resolve(),
        )
        row = summarize_episode(
            raw_record,
            episode,
            frame_budget=args.frame_budget,
            f1_threshold=args.f1_threshold,
            max_center_distance_m=args.max_center_distance_m,
        )
        if (
            expected_gt_canonical_sha256
            and row["frozen_gt_canonical_sha256"]
            != expected_gt_canonical_sha256
        ):
            raise ValueError(
                f"{episode} GT canonical hash does not match the frozen "
                "matrix reference"
            )
        rows.append(row)
    fairness = validate_fairness(rows)
    if not fairness["passed"] and not args.allow_fairness_violations:
        raise ValueError(
            "paired active-policy protocol mismatch: "
            + "; ".join(fairness["violations"])
        )
    aggregate = aggregate_rows(rows)
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "pbd-ag/active-policy-multiseed/v1",
        "protocol": {
            "matrix_manifest": str(matrix_path),
            "fresh_independent_rollout_required": True,
            "quality_definition": (
                "class_and_3d_center_matched_online_coarse_fixture_node_f1"
            ),
            "ground_truth_denominator": "frozen_full_scene_coarse_gt",
            "per_policy_observable_gt_used": False,
            "ground_truth_used_for_navigation_or_stopping": False,
            "frame_budget": int(args.frame_budget),
            "f1_threshold": float(args.f1_threshold),
            "threshold_is_checkpoint_quantized": True,
            "auc": "trapezoidal_f1_over_frames_divided_by_frame_budget",
            "auc_origin": [0, 0.0],
            "max_center_distance_m": float(args.max_center_distance_m),
            "vlm_accounting": {
                "coarse_verification": (
                    "deduplicated online_fixture_vlm_verification attempts"
                ),
                "frontier_language": "run_summary.vlfm_call_count",
                "reported_total": "coarse_verification + frontier_language",
                "warning": (
                    "Invocation count does not imply equal model compute, "
                    "latency, token use, or monetary cost."
                ),
            },
        },
        "fairness_audit": fairness,
        "runs": rows,
        "aggregate": aggregate,
    }
    (output / "active_policy_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_csv(output / "active_policy_per_seed.csv", rows)
    write_csv(output / "active_policy_aggregate.csv", aggregate)
    write_paper_markdown(
        output / "active_policy_paper_table.md",
        aggregate,
        frame_budget=args.frame_budget,
        f1_threshold=args.f1_threshold,
    )
    write_paper_latex(
        output / "active_policy_table.tex",
        aggregate,
        frame_budget=args.frame_budget,
        f1_threshold=args.f1_threshold,
    )
    print(
        json.dumps(
            {
                "output_dir": str(output),
                "runs": len(rows),
                "methods": len(aggregate),
                "fairness_passed": fairness["passed"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
