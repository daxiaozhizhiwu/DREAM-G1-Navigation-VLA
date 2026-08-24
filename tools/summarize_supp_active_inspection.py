#!/usr/bin/env python3
"""Strictly summarize the frozen AAAI-27 P1 active-inspection matrix.

This is an offline, read-only consumer of finalized episode artifacts.  It
intentionally does not import or modify the live mapper or matrix generator's
execution paths.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TOOLS = ROOT / "tools"
for import_root in (SRC, TOOLS):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from dream.simulation import evaluate_fine_grained_scene_graph  # noqa: E402
from dream.simulation.ground_truth import evaluate_scene_graph  # noqa: E402
from prepare_supp_active_inspection_matrix import (  # noqa: E402
    normalized_fairness_view,
)
from simulated_world_model_experiment import (  # noqa: E402
    successful_active_inspection_parent_ids,
)
from summarize_active_policy_multiseed import (  # noqa: E402
    _evaluated_classes,
    _gt_path,
    _initial_pose_signature,
    canonical_ground_truth_sha256,
    count_coarse_verification_calls,
    count_goal_transitions,
    read_json,
    resolve_episode_dir,
    sha256_file,
    summarize_frontier_guidance_decisions,
    write_csv,
)


DEFAULT_MATRIX = (
    ROOT
    / "configs/simulation/generated/"
    "aaai27_supp_active_inspection_20260730_v1/matrix_manifest.json"
)
DEFAULT_OUTPUT = (
    ROOT
    / "experiment_matrices/"
    "aaai27_supp_active_inspection_20260730_v1/summary"
)

SCHEMA_VERSION = "pbd-ag/supp-active-inspection-summary/v1"
MATRIX_SCHEMA_VERSION = "dream/supp-active-inspection-matrix/v1"
DISPLAY_NAMES = {
    "combined": "PBD-AG combined",
    "uncertainty_only": "Uncertainty-only",
    "proximity_only": "Proximity-only",
    "frontier_only": "Frontier-only",
}
EXECUTED_FINE_MODES = {"online_execute_reconciled"}
TERMINAL_INFEASIBLE_REASONS = {"uninspectable_geometry"}


def _canonical_json_sha256(payload: Any) -> str:
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _load_yaml_object(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a YAML object: {path}")
    return payload


def _resolve_artifact(
    episode: Path,
    value: Any,
    *,
    fallback: Path | None = None,
    required: bool,
) -> Path | None:
    candidates: list[Path] = []
    if value:
        candidate = Path(str(value)).expanduser()
        candidates.append(
            candidate if candidate.is_absolute() else episode / candidate
        )
    if fallback is not None:
        candidates.append(fallback)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    if required:
        raise FileNotFoundError(
            f"required episode artifact is missing; candidates={candidates}"
        )
    return None


def _verified_config(
    record: dict[str, Any],
    episode: Path,
    episode_manifest: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Verify the generated config and the episode's frozen resolved snapshot."""

    source_path = Path(str(record.get("config") or "")).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    expected_source_sha = str(record.get("config_sha256") or "")
    actual_source_sha = sha256_file(source_path)
    if actual_source_sha != expected_source_sha:
        raise ValueError(
            f"generated config hash mismatch for {record.get('episode_id')}: "
            f"{actual_source_sha} != {expected_source_sha}"
        )

    snapshot_value = (
        episode_manifest.get("config_snapshot_path")
        or episode / "config_snapshot.yaml"
    )
    snapshot_path = Path(str(snapshot_value)).expanduser()
    if not snapshot_path.is_absolute():
        snapshot_path = episode / snapshot_path
    snapshot_path = snapshot_path.resolve()
    if not snapshot_path.is_file():
        raise FileNotFoundError(snapshot_path)
    snapshot_sha = sha256_file(snapshot_path)
    if snapshot_sha != str(episode_manifest.get("config_snapshot_sha256") or ""):
        raise ValueError(f"episode config snapshot hash mismatch: {snapshot_path}")

    source = _load_yaml_object(source_path)
    snapshot = _load_yaml_object(snapshot_path)
    comparable_snapshot = copy.deepcopy(snapshot)

    # Episode preparation freezes this external input and rewrites its path.
    # Verify the frozen bytes, then restore the source spelling solely for the
    # semantic config comparison and normalized-fairness hash.
    frozen_inputs = episode_manifest.get("frozen_inputs") or {}
    dynamic = (
        frozen_inputs.get("dynamic_object_schedule")
        if isinstance(frozen_inputs, dict)
        else None
    )
    if isinstance(dynamic, dict):
        frozen_path = Path(str(dynamic.get("snapshot_path") or "")).expanduser()
        if not frozen_path.is_absolute():
            frozen_path = episode / frozen_path
        frozen_path = frozen_path.resolve()
        if not frozen_path.is_file():
            raise FileNotFoundError(frozen_path)
        if sha256_file(frozen_path) != str(dynamic.get("sha256") or ""):
            raise ValueError(
                f"frozen dynamic-object schedule hash mismatch: {frozen_path}"
            )
        configured_snapshot = (
            (snapshot.get("evaluation") or {}).get("dynamic_object_schedule")
        )
        if Path(str(configured_snapshot)).expanduser().resolve() != frozen_path:
            raise ValueError(
                "config snapshot does not point to its frozen dynamic schedule"
            )
        comparable_snapshot.setdefault("evaluation", {})[
            "dynamic_object_schedule"
        ] = (source.get("evaluation") or {}).get("dynamic_object_schedule")

    if comparable_snapshot != source:
        raise ValueError(
            "episode config snapshot differs from the manifest config beyond "
            f"the audited frozen-input path: {episode}"
        )

    actual_normalized_hash = _canonical_json_sha256(
        normalized_fairness_view(comparable_snapshot)
    )
    expected_normalized_hash = str(
        record.get("normalized_fairness_sha256") or ""
    )
    if actual_normalized_hash != expected_normalized_hash:
        raise ValueError(
            f"normalized config hash mismatch for {record.get('episode_id')}: "
            f"{actual_normalized_hash} != {expected_normalized_hash}"
        )
    return snapshot, actual_normalized_hash


def _validate_config_budget(
    config: dict[str, Any],
    budgets: dict[str, Any],
    *,
    episode_id: str,
) -> None:
    simulation = config.get("simulation") or {}
    exploration = config.get("exploration") or {}
    inspection = config.get("inspection") or {}
    benchmark = config.get("benchmark") or {}
    benchmark_budgets = benchmark.get("budgets") or {}
    expected = {
        "semantic_keyframes": int(budgets["semantic_keyframes"]),
        "path_length_m": float(budgets["path_length_m"]),
        "coarse_vlm_calls": int(budgets["coarse_vlm_calls"]),
        "fine_inspection_transactions": int(
            budgets["fine_inspection_transactions"]
        ),
    }
    checks = {
        "simulation.num_frames": (
            int(simulation.get("num_frames") or 0),
            expected["semantic_keyframes"],
        ),
        "exploration.max_path_length_m": (
            float(exploration.get("max_path_length_m") or 0.0),
            expected["path_length_m"],
        ),
        "exploration.max_vlfm_calls": (
            int(exploration.get("max_vlfm_calls") or 0),
            expected["coarse_vlm_calls"],
        ),
        "inspection.max_targets": (
            int(inspection.get("max_targets") or 0),
            expected["fine_inspection_transactions"],
        ),
        "benchmark.budgets.frames": (
            int(benchmark_budgets.get("frames") or 0),
            expected["semantic_keyframes"],
        ),
        "benchmark.budgets.path_length_m": (
            float(benchmark_budgets.get("path_length_m") or 0.0),
            expected["path_length_m"],
        ),
        "benchmark.budgets.coarse_vlm_calls": (
            int(benchmark_budgets.get("coarse_vlm_calls") or 0),
            expected["coarse_vlm_calls"],
        ),
        "benchmark.budgets.fine_inspection_transactions": (
            int(
                benchmark_budgets.get("fine_inspection_transactions")
                or 0
            ),
            expected["fine_inspection_transactions"],
        ),
    }
    violations = [
        f"{name}: actual={actual!r}, expected={wanted!r}"
        for name, (actual, wanted) in checks.items()
        if actual != wanted
    ]
    if violations:
        raise ValueError(
            f"budget mismatch for {episode_id}: " + "; ".join(violations)
        )


def _validate_policy_config(
    config: dict[str, Any],
    *,
    record: dict[str, Any],
    policy_spec: dict[str, Any],
) -> None:
    policy = str(record["policy"])
    seed = int(record["seed"])
    simulation = config.get("simulation") or {}
    exploration = config.get("exploration") or {}
    benchmark = config.get("benchmark") or {}
    expected_target_policy = str(
        policy_spec.get("fixture_target_policy") or ""
    )
    expected_definition = str(policy_spec.get("definition") or "")
    checks = {
        "simulation.seed": (int(simulation.get("seed", -1)), seed),
        "exploration.baseline_policy": (
            str(exploration.get("baseline_policy") or ""),
            "frontier",
        ),
        "exploration.fixture_target_policy": (
            str(exploration.get("fixture_target_policy") or ""),
            expected_target_policy,
        ),
        "exploration.fixture_priority_enabled": (
            bool(exploration.get("fixture_priority_enabled")),
            bool(policy_spec.get("fixture_priority_enabled")),
        ),
        "exploration.baseline_random_seed": (
            int(exploration.get("baseline_random_seed", -1)),
            seed,
        ),
        "benchmark.method": (
            str(benchmark.get("method") or ""),
            policy,
        ),
        "benchmark.seed": (int(benchmark.get("seed", -1)), seed),
        "benchmark.policy_definition": (
            str(benchmark.get("policy_definition") or ""),
            expected_definition,
        ),
    }
    violations = [
        f"{name}: actual={actual!r}, expected={expected!r}"
        for name, (actual, expected) in checks.items()
        if actual != expected
    ]
    if violations:
        raise ValueError(
            f"policy/config mismatch for {record['episode_id']}: "
            + "; ".join(violations)
        )


def _fine_gt_path(
    episode: Path,
    episode_manifest: dict[str, Any],
) -> Path:
    return _resolve_artifact(
        episode,
        (episode_manifest.get("artifacts") or {}).get(
            "ground_truth_fine_scene_graph"
        ),
        fallback=episode / "04_ground_truth/fine_scene_graph_gt.json",
        required=True,
    )  # type: ignore[return-value]


def _fine_metrics(
    episode: Path,
    episode_manifest: dict[str, Any],
    fine_gt: dict[str, Any],
    *,
    completed_inspections: int,
) -> tuple[dict[str, Any], Path | None]:
    path = _resolve_artifact(
        episode,
        (episode_manifest.get("artifacts") or {}).get(
            "fine_grained_metrics"
        ),
        fallback=episode / "06_evaluation/fine_grained_metrics.json",
        required=False,
    )
    if path is None:
        if completed_inspections:
            raise ValueError(
                f"completed fine inspections but no fine metrics: {episode}"
            )
        metrics = evaluate_fine_grained_scene_graph(
            {"nodes": {}, "edges": []},
            fine_gt,
            coarse_matches=[],
        )
        return metrics, None

    metrics = read_json(path)
    settings = metrics.get("settings") or {}
    if settings.get("evaluation_scope") != "full_frozen_fine_gt":
        raise ValueError(
            f"fine metric is not full-frozen-GT evaluation: {path}"
        )
    if settings.get("ground_truth_used_by_algorithm") is not False:
        raise ValueError(f"fine metric does not assert GT isolation: {path}")
    return metrics, path


def _load_fine_summary(
    episode: Path,
    episode_manifest: dict[str, Any],
    *,
    frontier_only: bool,
) -> tuple[dict[str, Any], Path | None]:
    path = _resolve_artifact(
        episode,
        (episode_manifest.get("artifacts") or {}).get(
            "fine_inspection_summary"
        ),
        fallback=(
            episode
            / "07_incremental_runs/fine_inspection/"
            "simulated_fine_inspection_summary.json"
        ),
        required=False,
    )
    if path is None:
        if frontier_only:
            return {}, None
        raise FileNotFoundError(
            f"inspection policy has no fine-worker summary: {episode}"
        )
    summary = read_json(path)
    if summary.get("ground_truth_used") is not False:
        raise ValueError(f"fine summary does not assert GT isolation: {path}")
    if str(summary.get("mode") or "") not in EXECUTED_FINE_MODES:
        raise ValueError(f"fine worker was not executed: {path}")
    return summary, path


def _fine_transaction_counts(
    fine: dict[str, Any],
) -> dict[str, Any]:
    if not fine:
        return {
            "attempted_inspections": 0,
            "completed_inspections": 0,
            "failed_inspections": 0,
            "pending_or_interrupted_inspections": 0,
            "unique_attempted_fixtures": 0,
            "online_completed_parent_fixtures": 0,
            "unique_completed_fixtures": 0,
            "unique_completed_fixture_ids": [],
            "redundant_revisits": 0,
        }

    records = [
        item
        for item in fine.get("records") or []
        if isinstance(item, dict)
    ]
    completed_ids = successful_active_inspection_parent_ids(fine)
    completed_active_records = []
    for record in records:
        if str(record.get("status") or "") != "completed":
            continue
        result = (
            record.get("result")
            if isinstance(record.get("result"), dict)
            else {}
        )
        active_match = (
            record.get("active_capture_match")
            if isinstance(record.get("active_capture_match"), dict)
            else {}
        )
        selected = (
            record.get("selected_observation")
            if isinstance(record.get("selected_observation"), dict)
            else {}
        )
        contract = (
            selected.get("support_view_contract")
            if isinstance(selected.get("support_view_contract"), dict)
            else {}
        )
        if (
            str(result.get("state") or "") == "inspection_completed"
            and active_match.get("capture_id")
            and str(selected.get("selection_source") or "")
            == "active_arrival_highres_capture"
            and contract.get("passed") is True
        ):
            completed_active_records.append(record)
    attempted = int(
        fine.get(
            "capture_attempt_count",
            fine.get("online_targets_attempted", len(records)),
        )
        or 0
    )
    completed = int(
        fine.get(
            "capture_attempts_completed",
            fine.get("online_targets_completed", fine.get("targets_completed")),
        )
        or 0
    )
    failed = int(
        fine.get(
            "capture_attempts_failed",
            fine.get("online_targets_failed", fine.get("targets_failed")),
        )
        or 0
    )
    interrupted = int(
        fine.get("capture_attempts_interrupted")
        or fine.get("online_targets_interrupted")
        or 0
    )
    pending = int(fine.get("online_targets_pending") or 0)
    unique_attempted = int(
        fine.get(
            "online_parent_targets_attempted",
            fine.get("targets_requested"),
        )
        or 0
    )
    online_completed_parents = int(
        fine.get("online_parent_targets_completed") or 0
    )
    declared_completed = int(
        fine.get(
            "targets_completed",
            fine.get("online_parent_targets_completed"),
        )
        or 0
    )
    if declared_completed != len(completed_active_records):
        raise ValueError(
            "fine summary completed count is not backed by completed "
            f"active-view records: {declared_completed} != "
            f"{len(completed_active_records)}"
        )
    if completed != len(completed_active_records):
        raise ValueError(
            "fine transaction completed count is not backed by completed "
            f"active-view records: {completed} != "
            f"{len(completed_active_records)}"
        )
    if min(
        attempted,
        completed,
        failed,
        interrupted,
        pending,
        unique_attempted,
    ) < 0:
        raise ValueError("negative fine-inspection counter")
    if attempted < completed + failed + interrupted + pending:
        raise ValueError(
            "fine-inspection outcomes exceed the attempted transaction count"
        )
    if unique_attempted > attempted:
        raise ValueError(
            "unique attempted fixtures exceed fine transaction attempts"
        )
    return {
        "attempted_inspections": attempted,
        "completed_inspections": completed,
        "failed_inspections": failed,
        "pending_or_interrupted_inspections": interrupted + pending,
        "unique_attempted_fixtures": unique_attempted,
        "online_completed_parent_fixtures": online_completed_parents,
        "unique_completed_fixtures": len(completed_ids),
        "unique_completed_fixture_ids": completed_ids,
        "redundant_revisits": max(0, attempted - unique_attempted),
    }


def _fine_vlm_calls(episode: Path) -> tuple[int, list[dict[str, Any]]]:
    root = episode / "07_incremental_runs/fine_inspection"
    if not root.is_dir():
        return 0, []
    paths = sorted(
        {
            path.resolve()
            for path in root.rglob("mllm_api_usage_summary.json")
            if path.is_file()
        }
    )
    total = 0
    audit: list[dict[str, Any]] = []
    for path in paths:
        payload = read_json(path)
        calls = int(payload.get("calls_with_usage") or 0)
        if calls < 0:
            raise ValueError(f"negative fine VLM calls: {path}")
        total += calls
        audit.append(
            {
                "path": str(path),
                "calls_with_usage": calls,
                "sha256": sha256_file(path),
            }
        )
    return total, audit


def _inspection_goal_outcomes(
    run_summary: dict[str, Any],
) -> dict[str, Any]:
    failures = [
        item
        for item in run_summary.get("fixture_navigation_failures") or []
        if isinstance(item, dict)
    ]

    def terminal_infeasible(item: dict[str, Any]) -> bool:
        return (
            str(item.get("reason") or "") in TERMINAL_INFEASIBLE_REASONS
            or isinstance(item.get("planning_exhaustion_evidence"), dict)
        )

    infeasible_records = [item for item in failures if terminal_infeasible(item)]
    failed_records = [item for item in failures if not terminal_infeasible(item)]
    planning_infeasible = [
        item
        for item in run_summary.get("fixture_planning_attempts") or []
        if isinstance(item, dict)
        and isinstance(item.get("recommendation"), dict)
        and item["recommendation"].get("ok") is False
    ]
    terminal_ids = sorted(
        {
            str(item.get("target_object_id") or "")
            for item in infeasible_records
            if str(item.get("target_object_id") or "")
        }
    )
    transient_ids = sorted(
        {
            str(item.get("object_id") or "")
            for item in planning_infeasible
            if str(item.get("object_id") or "")
        }
    )
    return {
        "failed_inspection_goals": len(failed_records),
        "infeasible_inspection_goals": len(infeasible_records),
        "infeasible_inspections": len(terminal_ids),
        "terminal_infeasible_fixture_ids": terminal_ids,
        "transient_planning_infeasible_events": len(planning_infeasible),
        "transient_planning_infeasible_fixture_ids": transient_ids,
    }


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    if not math.isfinite(numerator) or not math.isfinite(denominator):
        return None
    if denominator <= 0.0:
        return None
    return numerator / denominator


def _validate_fine_detection(
    detection: dict[str, Any],
    fine_gt: dict[str, Any],
    *,
    episode: Path,
) -> None:
    fine_ids = {
        str(value)
        for value in (fine_gt.get("metadata") or {}).get(
            "fine_grained_node_ids"
        )
        or []
    }
    true_positive = int(detection.get("true_positive") or 0)
    predicted = int(detection.get("predicted") or 0)
    expected = int(detection.get("expected") or 0)
    if min(true_positive, predicted, expected) < 0:
        raise ValueError(f"negative fine detection count: {episode}")
    if true_positive > predicted or true_positive > expected:
        raise ValueError(f"invalid fine detection count: {episode}")
    if expected != len(fine_ids):
        raise ValueError(
            f"fine metric/GT denominator mismatch for {episode}: "
            f"{expected} != {len(fine_ids)}"
        )
    precision = true_positive / predicted if predicted else 0.0
    recall = true_positive / expected if expected else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    for key, recomputed in (
        ("precision", precision),
        ("recall", recall),
        ("f1", f1),
    ):
        reported = float(detection.get(key) or 0.0)
        if not math.isclose(reported, recomputed, abs_tol=1e-12):
            raise ValueError(
                f"fine {key} is inconsistent with counts for {episode}: "
                f"{reported} != {recomputed}"
            )


def _summarize_terminal_coarse(
    record: dict[str, Any],
    episode: Path,
    *,
    episode_manifest: dict[str, Any],
    config: dict[str, Any],
    frame_cap: int,
    path_cap_m: float,
    max_center_distance_m: float,
) -> dict[str, Any]:
    """Evaluate the authoritative online graph at the dual-cap terminal state.

    A rollout stops when either its semantic-keyframe cap or path cap is
    reached. The path cap is observed after an executed navigation step, so at
    most one configured step of overshoot is admissible and audited.
    """

    run_summary = read_json(episode / "02_mapping/run_summary.json")
    processed_frames = int(run_summary.get("processed_frames") or 0)
    path_length_m = float(run_summary.get("path_length_m") or 0.0)
    if processed_frames <= 0 or processed_frames > int(frame_cap):
        raise ValueError(
            f"invalid terminal frame count for {episode}: "
            f"{processed_frames}/{frame_cap}"
        )
    runtime_path_cap = float(run_summary.get("path_budget_m") or 0.0)
    if not math.isclose(runtime_path_cap, float(path_cap_m), abs_tol=1e-6):
        raise ValueError(f"runtime path budget mismatch: {episode}")

    # The frozen runner reads the navigation executor step from the
    # exploration block.  Keep a legacy simulation-block fallback for older
    # fixtures used by unit tests and archived configurations.
    navigation_step_m = float(
        (config.get("exploration") or {}).get("navigation_step_m")
        or (config.get("simulation") or {}).get("navigation_step_m")
        or 0.0
    )
    if navigation_step_m <= 0.0:
        raise ValueError(f"invalid configured navigation step: {episode}")
    if path_length_m > float(path_cap_m) + navigation_step_m + 1e-6:
        raise ValueError(
            "runtime exceeded the path cap by more than one navigation step: "
            f"{episode}"
        )
    frame_cap_reached = processed_frames == int(frame_cap)
    path_cap_reached = path_length_m >= float(path_cap_m)
    if not (frame_cap_reached or path_cap_reached):
        raise ValueError(
            f"episode ended before either frozen cap was reached: {episode}"
        )
    stop_reason = str(run_summary.get("stop_reason") or "")
    if path_cap_reached and stop_reason != "path_budget_exhausted":
        raise ValueError(
            f"path-capped episode lacks the expected stop reason: {episode}"
        )

    prediction_path = episode / "02_mapping/fixture_scene_graph_latest.json"
    prediction = read_json(prediction_path)
    if prediction.get("ground_truth_used") is not False:
        raise ValueError(
            "terminal online graph does not assert GT isolation: "
            f"{prediction_path}"
        )
    if int(prediction.get("frame") or -1) != processed_frames:
        raise ValueError(
            f"terminal online graph/frame mismatch for {episode}: "
            f"{prediction.get('frame')} != {processed_frames}"
        )

    classes = _evaluated_classes(episode_manifest)
    ground_truth_path = _gt_path(episode, episode_manifest)
    ground_truth = read_json(ground_truth_path)
    metrics = evaluate_scene_graph(
        prediction,
        ground_truth,
        classes=classes,
        max_center_distance_m=float(max_center_distance_m),
    )
    detection = metrics["node_detection"]
    frame_logs = run_summary.get("frame_logs") or []
    goals = count_goal_transitions(
        frame_logs,
        frame_budget=processed_frames,
    )
    verification = run_summary.get("online_fixture_vlm_verification") or {}
    coarse_calls = count_coarse_verification_calls(
        verification.get("reports") or []
    )
    language_calls = int(run_summary.get("vlfm_call_count") or 0)
    guidance = summarize_frontier_guidance_decisions(
        episode,
        frame_budget=processed_frames,
    )
    return {
        "processed_frames": processed_frames,
        "terminal_reason": (
            "path_cap" if path_cap_reached else "semantic_keyframe_cap"
        ),
        "path_cap_overshoot_m": max(
            0.0,
            path_length_m - float(path_cap_m),
        ),
        "initial_pose_xyt": _initial_pose_signature(frame_logs),
        "frozen_gt_count": int(detection["expected"]),
        "frozen_gt_file_sha256": sha256_file(ground_truth_path),
        "frozen_gt_canonical_sha256": canonical_ground_truth_sha256(
            ground_truth
        ),
        "graph_f1_at_budget": float(detection["f1"]),
        "precision_at_budget": float(detection["precision"]),
        "recall_at_budget": float(detection["recall"]),
        "final_path_m": path_length_m,
        "path_budget_m": runtime_path_cap,
        **goals,
        "coarse_verification_vlm_calls": coarse_calls,
        "frontier_language_vlm_calls": language_calls,
        **guidance,
    }


def summarize_formal_episode(
    record: dict[str, Any],
    episode: Path,
    *,
    budgets: dict[str, Any],
    policy_spec: dict[str, Any],
    max_center_distance_m: float,
) -> dict[str, Any]:
    manifest_path = episode / "episode_manifest.json"
    episode_manifest = read_json(manifest_path)
    if str(episode_manifest.get("status") or "") != "finalized":
        raise ValueError(f"episode is not finalized: {episode}")
    if str(episode_manifest.get("episode_id") or "") != str(
        record.get("episode_id") or ""
    ):
        raise ValueError(f"episode ID mismatch: {episode}")
    if str(episode_manifest.get("scene") or "") != str(record.get("scene") or ""):
        raise ValueError(f"scene mismatch: {episode}")
    if int(episode_manifest.get("seed", -1)) != int(record.get("seed", -2)):
        raise ValueError(f"seed mismatch: {episode}")

    config, normalized_hash = _verified_config(
        record,
        episode,
        episode_manifest,
    )
    _validate_config_budget(
        config,
        budgets,
        episode_id=str(record["episode_id"]),
    )
    _validate_policy_config(
        config,
        record=record,
        policy_spec=policy_spec,
    )
    policy = str(record["policy"])

    coarse = _summarize_terminal_coarse(
        record,
        episode,
        episode_manifest=episode_manifest,
        config=config,
        frame_cap=int(budgets["semantic_keyframes"]),
        path_cap_m=float(budgets["path_length_m"]),
        max_center_distance_m=max_center_distance_m,
    )
    if coarse["initial_pose_xyt"] is None:
        raise ValueError(f"initial pose is not auditable: {episode}")
    if not math.isclose(
        float(coarse["path_budget_m"]),
        float(budgets["path_length_m"]),
        abs_tol=1e-6,
    ):
        raise ValueError(f"runtime path budget mismatch: {episode}")
    if int(coarse["coarse_verification_vlm_calls"]) > int(
        budgets["coarse_vlm_calls"]
    ):
        raise ValueError(f"runtime exceeded the coarse VLM budget: {episode}")
    if int(coarse["frontier_language_vlm_calls"]) != 0:
        raise ValueError(
            f"language-conditioned frontier calls must be disabled: {episode}"
        )

    run_summary = read_json(episode / "02_mapping/run_summary.json")
    if not math.isclose(
        float(coarse["final_path_m"]),
        float(run_summary.get("path_length_m") or 0.0),
        abs_tol=1e-6,
    ):
        raise ValueError(
            f"metric-history and terminal path disagree: {episode}"
        )
    fine_summary, fine_summary_path = _load_fine_summary(
        episode,
        episode_manifest,
        frontier_only=policy == "frontier_only",
    )
    transactions = _fine_transaction_counts(fine_summary)
    if transactions["attempted_inspections"] > int(
        budgets["fine_inspection_transactions"]
    ):
        raise ValueError(f"runtime exceeded the fine transaction cap: {episode}")

    fine_gt_path = _fine_gt_path(episode, episode_manifest)
    fine_gt = read_json(fine_gt_path)
    fine_metrics, fine_metrics_path = _fine_metrics(
        episode,
        episode_manifest,
        fine_gt,
        completed_inspections=int(transactions["completed_inspections"]),
    )
    fine_detection = fine_metrics.get("node_detection") or {}
    _validate_fine_detection(fine_detection, fine_gt, episode=episode)
    for key in ("precision", "recall", "f1"):
        value = float(fine_detection.get(key) or 0.0)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"invalid fine {key}: {episode}")

    fine_calls, fine_call_audit = _fine_vlm_calls(episode)
    if (
        int(transactions["completed_inspections"]) > 0
        and fine_calls <= 0
    ):
        raise ValueError(
            f"completed fine inspection lacks VLM usage evidence: {episode}"
        )
    outcomes = _inspection_goal_outcomes(run_summary)

    path_m = float(coarse["final_path_m"])
    inspection_transitions = int(coarse["inspection_goal_transitions"])
    completed_fixtures = int(transactions["unique_completed_fixtures"])
    fine_recall = float(fine_detection.get("recall") or 0.0)
    fine_f1 = float(fine_detection.get("f1") or 0.0)
    coarse_f1 = float(coarse["graph_f1_at_budget"])
    return {
        "phase": "formal",
        "scene": str(record["scene"]),
        "seed": int(record["seed"]),
        "policy": policy,
        "display_name": DISPLAY_NAMES.get(policy, policy),
        "episode_id": str(record["episode_id"]),
        "episode_dir": str(episode.resolve()),
        "config": str(Path(str(record["config"])).resolve()),
        "config_sha256": str(record["config_sha256"]),
        "config_snapshot_sha256": str(
            episode_manifest["config_snapshot_sha256"]
        ),
        "normalized_fairness_sha256": normalized_hash,
        "frame_budget": int(budgets["semantic_keyframes"]),
        "path_budget_m": float(budgets["path_length_m"]),
        "coarse_vlm_budget": int(budgets["coarse_vlm_calls"]),
        "fine_transaction_budget": int(
            budgets["fine_inspection_transactions"]
        ),
        "processed_frames": int(coarse["processed_frames"]),
        "terminal_reason": coarse["terminal_reason"],
        "path_cap_overshoot_m": float(coarse["path_cap_overshoot_m"]),
        "initial_pose_xyt": coarse["initial_pose_xyt"],
        "coarse_gt_count": int(coarse["frozen_gt_count"]),
        "coarse_gt_canonical_sha256": coarse[
            "frozen_gt_canonical_sha256"
        ],
        "coarse_gt_file_sha256": coarse["frozen_gt_file_sha256"],
        "fine_gt_count": int(fine_detection.get("expected") or 0),
        "fine_gt_canonical_sha256": canonical_ground_truth_sha256(fine_gt),
        "fine_gt_file_sha256": sha256_file(fine_gt_path),
        "coarse_precision": float(coarse["precision_at_budget"]),
        "coarse_recall": float(coarse["recall_at_budget"]),
        "coarse_f1": coarse_f1,
        "fine_precision": float(fine_detection.get("precision") or 0.0),
        "fine_recall": fine_recall,
        "fine_f1": fine_f1,
        **transactions,
        **outcomes,
        "inspection_transitions": inspection_transitions,
        "frontier_transitions": int(coarse["frontier_goal_transitions"]),
        "total_goal_transitions": int(coarse["selected_goal_transitions"]),
        "path_length_m": path_m,
        "coarse_verification_vlm_calls": int(
            coarse["coarse_verification_vlm_calls"]
        ),
        "fine_inventory_verification_vlm_calls": fine_calls,
        "fine_recall_gain": fine_recall,
        "fine_recall_gain_per_completed_fixture": _safe_ratio(
            fine_recall,
            float(completed_fixtures),
        ),
        "fine_recall_gain_per_m": _safe_ratio(fine_recall, path_m),
        "fine_recall_gain_per_inspection_transition": _safe_ratio(
            fine_recall,
            float(inspection_transitions),
        ),
        "fine_f1_per_m": _safe_ratio(fine_f1, path_m),
        "coarse_f1_per_m": _safe_ratio(coarse_f1, path_m),
        "fine_f1_per_inspection_transition": _safe_ratio(
            fine_f1,
            float(inspection_transitions),
        ),
        "fine_summary_path": (
            str(fine_summary_path) if fine_summary_path else None
        ),
        "fine_metrics_path": (
            str(fine_metrics_path) if fine_metrics_path else None
        ),
        "fine_vlm_call_audit": fine_call_audit,
    }


def _formal_records(matrix: dict[str, Any]) -> list[dict[str, Any]]:
    if matrix.get("schema_version") != MATRIX_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported matrix schema: {matrix.get('schema_version')!r}"
        )
    records = matrix.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("matrix manifest must contain records")
    policies = list((matrix.get("policies") or {}).keys())
    seeds = [int(seed) for seed in matrix.get("formal_held_out_seeds") or []]
    if not policies or not seeds:
        raise ValueError("matrix has no formal policies or held-out seeds")
    if len(set(policies)) != len(policies) or len(set(seeds)) != len(seeds):
        raise ValueError("duplicate policy or formal seed in matrix")
    smoke_seed = int(matrix.get("development_smoke_seed", -1))
    if smoke_seed in seeds:
        raise ValueError("development smoke seed appears in formal seeds")

    formal = [
        record
        for record in records
        if isinstance(record, dict) and record.get("phase") == "formal"
    ]
    expected = {(policy, seed) for seed in seeds for policy in policies}
    actual: set[tuple[str, int]] = set()
    for record in formal:
        policy = str(record.get("policy") or "")
        seed = int(record.get("seed", -1))
        key = (policy, seed)
        if key in actual:
            raise ValueError(f"duplicate formal matrix record: {key}")
        actual.add(key)
        episode_id = str(record.get("episode_id") or "")
        if seed == smoke_seed or "_smoke_" in episode_id:
            raise ValueError(f"smoke run is labelled formal: {episode_id}")
    if actual != expected:
        raise ValueError(
            "formal matrix is incomplete or contains extras: "
            f"missing={sorted(expected - actual)}, extras={sorted(actual - expected)}"
        )
    return sorted(
        formal,
        key=lambda record: (
            int(record["seed"]),
            policies.index(str(record["policy"])),
        ),
    )


def validate_fairness(
    rows: list[dict[str, Any]],
    *,
    policies: Iterable[str],
    seeds: Iterable[int],
) -> dict[str, Any]:
    expected_policies = set(policies)
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["seed"])].append(row)
    violations: list[str] = []
    groups: list[dict[str, Any]] = []
    for seed in seeds:
        paired = grouped.get(int(seed), [])
        checks = {
            "all_policies_present": {
                str(row["policy"]) for row in paired
            }
            == expected_policies,
            "coarse_gt_hash_matches": len(
                {row["coarse_gt_canonical_sha256"] for row in paired}
            )
            == 1,
            "fine_gt_hash_matches": len(
                {row["fine_gt_canonical_sha256"] for row in paired}
            )
            == 1,
            "budget_matches": len(
                {
                    (
                        row["frame_budget"],
                        row["path_budget_m"],
                        row["coarse_vlm_budget"],
                        row["fine_transaction_budget"],
                    )
                    for row in paired
                }
            )
            == 1,
            "initial_pose_matches": len(
                {tuple(row["initial_pose_xyt"]) for row in paired}
            )
            == 1,
            "normalized_config_matches": len(
                {row["normalized_fairness_sha256"] for row in paired}
            )
            == 1,
        }
        for name, passed in checks.items():
            if not passed:
                violations.append(f"seed{int(seed):03d}: {name}")
        groups.append(
            {
                "seed": int(seed),
                "policies": sorted(
                    str(row["policy"]) for row in paired
                ),
                "checks": checks,
            }
        )
    all_normalized_hashes = {
        row["normalized_fairness_sha256"] for row in rows
    }
    one_formal_normalized_config = len(all_normalized_hashes) == 1
    if not one_formal_normalized_config:
        violations.append("formal matrix: normalized_config_matches")
    return {
        "passed": not violations,
        "smoke_excluded": True,
        "violations": violations,
        "one_formal_normalized_config": one_formal_normalized_config,
        "paired_groups": groups,
    }


AGGREGATE_METRICS = [
    "coarse_precision",
    "coarse_recall",
    "coarse_f1",
    "fine_precision",
    "fine_recall",
    "fine_f1",
    "unique_completed_fixtures",
    "attempted_inspections",
    "completed_inspections",
    "failed_inspections",
    "infeasible_inspections",
    "redundant_revisits",
    "failed_inspection_goals",
    "infeasible_inspection_goals",
    "inspection_transitions",
    "frontier_transitions",
    "path_length_m",
    "coarse_verification_vlm_calls",
    "fine_inventory_verification_vlm_calls",
    "fine_recall_gain_per_completed_fixture",
    "fine_recall_gain_per_m",
    "fine_recall_gain_per_inspection_transition",
    "fine_f1_per_m",
    "coarse_f1_per_m",
    "fine_f1_per_inspection_transition",
]


def _mean_std(values: Iterable[Any]) -> tuple[float | None, float | None]:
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


def aggregate_by_policy(
    rows: list[dict[str, Any]],
    policy_order: Iterable[str],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["policy"])].append(row)
    aggregates: list[dict[str, Any]] = []
    for policy in policy_order:
        policy_rows = grouped[str(policy)]
        aggregate: dict[str, Any] = {
            "policy": str(policy),
            "display_name": DISPLAY_NAMES.get(str(policy), str(policy)),
            "runs": len(policy_rows),
        }
        for metric in AGGREGATE_METRICS:
            mean, std = _mean_std(row.get(metric) for row in policy_rows)
            aggregate[f"{metric}_mean"] = mean
            aggregate[f"{metric}_std"] = std
        aggregates.append(aggregate)
    return aggregates


def paired_differences(
    rows: list[dict[str, Any]],
    *,
    reference_policy: str = "combined",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_seed_policy = {
        (int(row["seed"]), str(row["policy"])): row for row in rows
    }
    policies = sorted({str(row["policy"]) for row in rows})
    seeds = sorted({int(row["seed"]) for row in rows})
    if reference_policy not in policies:
        raise ValueError(f"paired reference policy is absent: {reference_policy}")
    per_seed: list[dict[str, Any]] = []
    for comparator in policies:
        if comparator == reference_policy:
            continue
        for seed in seeds:
            reference = by_seed_policy[(seed, reference_policy)]
            other = by_seed_policy[(seed, comparator)]
            item: dict[str, Any] = {
                "seed": seed,
                "reference_policy": reference_policy,
                "comparator_policy": comparator,
                "difference_direction": (
                    f"{reference_policy}_minus_{comparator}"
                ),
            }
            for metric in AGGREGATE_METRICS:
                left = reference.get(metric)
                right = other.get(metric)
                item[f"{metric}_difference"] = (
                    None
                    if left is None or right is None
                    else float(left) - float(right)
                )
            per_seed.append(item)

    aggregate: list[dict[str, Any]] = []
    for comparator in policies:
        if comparator == reference_policy:
            continue
        paired = [
            row
            for row in per_seed
            if row["comparator_policy"] == comparator
        ]
        item = {
            "reference_policy": reference_policy,
            "comparator_policy": comparator,
            "paired_seeds": len(paired),
        }
        for metric in AGGREGATE_METRICS:
            key = f"{metric}_difference"
            mean, std = _mean_std(row.get(key) for row in paired)
            item[f"{metric}_difference_mean"] = mean
            item[f"{metric}_difference_std"] = std
            numeric = [
                float(row[key])
                for row in paired
                if row.get(key) is not None
            ]
            item[f"{metric}_positive_seed_count"] = sum(
                value > 0.0 for value in numeric
            )
            item[f"{metric}_negative_seed_count"] = sum(
                value < 0.0 for value in numeric
            )
            item[f"{metric}_tie_seed_count"] = sum(
                value == 0.0 for value in numeric
            )
        aggregate.append(item)
    return per_seed, aggregate


def _fmt_pm(row: dict[str, Any], metric: str, digits: int = 3) -> str:
    mean = row.get(f"{metric}_mean")
    std = row.get(f"{metric}_std")
    if mean is None:
        return "--"
    return f"{float(mean):.{digits}f} ± {float(std):.{digits}f}"


def write_markdown(
    path: Path,
    aggregate: list[dict[str, Any]],
    *,
    formal_run_count: int,
) -> None:
    lines = [
        "# Frozen P1 active-inspection summary",
        "",
        (
            f"This table contains {formal_run_count} finalized formal runs. "
            "The development/smoke seed is excluded."
        ),
        "",
        (
            "| Policy | Coarse P/R/F1 | Fine P/R/F1 | Unique complete "
            "| Complete/attempt | Failed/infeasible | Redundant | "
            "Inspect/frontier transitions | Path [m] | VLM coarse/fine |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate:
        lines.append(
            "| {name} | {cp}/{cr}/{cf} | {fp}/{fr}/{ff} | {unique} | "
            "{complete}/{attempt} | {failed}/{infeasible} | {redundant} | "
            "{inspect}/{frontier} | {path_m} | {coarse_vlm}/{fine_vlm} |".format(
                name=row["display_name"],
                cp=_fmt_pm(row, "coarse_precision"),
                cr=_fmt_pm(row, "coarse_recall"),
                cf=_fmt_pm(row, "coarse_f1"),
                fp=_fmt_pm(row, "fine_precision"),
                fr=_fmt_pm(row, "fine_recall"),
                ff=_fmt_pm(row, "fine_f1"),
                unique=_fmt_pm(row, "unique_completed_fixtures", 1),
                complete=_fmt_pm(row, "completed_inspections", 1),
                attempt=_fmt_pm(row, "attempted_inspections", 1),
                failed=_fmt_pm(row, "failed_inspections", 1),
                infeasible=_fmt_pm(row, "infeasible_inspections", 1),
                redundant=_fmt_pm(row, "redundant_revisits", 1),
                inspect=_fmt_pm(row, "inspection_transitions", 1),
                frontier=_fmt_pm(row, "frontier_transitions", 1),
                path_m=_fmt_pm(row, "path_length_m", 2),
                coarse_vlm=_fmt_pm(
                    row, "coarse_verification_vlm_calls", 1
                ),
                fine_vlm=_fmt_pm(
                    row, "fine_inventory_verification_vlm_calls", 1
                ),
            )
        )
    lines.extend(
        [
            "",
            (
                "Attempt/completion/failure use the fine-worker transaction "
                "ledger. Redundant revisits are transactions beyond the first "
                "attempted fixture ID. Only terminal `uninspectable_geometry` "
                "or an explicit planning-exhaustion record is counted as "
                "infeasible; transient `ok=false` planning decisions are "
                "retained only as diagnostics."
            ),
            "",
            (
                "Fine quality uses the full frozen fine-GT denominator. "
                "Fine VLM calls are the sum of audited successful API responses "
                "in `mllm_api_usage_summary.json`, including inventory and "
                "verification calls."
            ),
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_summary(
    matrix_path: Path,
    *,
    episodes_root: Path,
    output_dir: Path,
    max_center_distance_m: float = 1.0,
) -> dict[str, Any]:
    matrix_path = matrix_path.expanduser().resolve()
    episodes_root = episodes_root.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    matrix = read_json(matrix_path)
    records = _formal_records(matrix)
    budgets = matrix.get("formal_budgets")
    if not isinstance(budgets, dict):
        raise ValueError("matrix has no formal_budgets object")
    required_budget_keys = {
        "semantic_keyframes",
        "path_length_m",
        "coarse_vlm_calls",
        "fine_inspection_transactions",
    }
    if not required_budget_keys.issubset(budgets):
        raise ValueError(
            f"matrix formal_budgets lacks {sorted(required_budget_keys - set(budgets))}"
        )

    rows: list[dict[str, Any]] = []
    for record in records:
        episode = resolve_episode_dir(
            record,
            episodes_root=episodes_root,
        )
        rows.append(
            summarize_formal_episode(
                record,
                episode,
                budgets=budgets,
                policy_spec=(matrix["policies"] or {})[record["policy"]],
                max_center_distance_m=max_center_distance_m,
            )
        )

    policy_order = list((matrix.get("policies") or {}).keys())
    formal_seeds = [
        int(seed) for seed in matrix.get("formal_held_out_seeds") or []
    ]
    fairness = validate_fairness(
        rows,
        policies=policy_order,
        seeds=formal_seeds,
    )
    if not fairness["passed"]:
        raise ValueError(
            "formal paired-protocol validation failed: "
            + "; ".join(fairness["violations"])
        )
    aggregate = aggregate_by_policy(rows, policy_order)
    per_seed_differences, aggregate_differences = paired_differences(rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "protocol": {
            "matrix_manifest": str(matrix_path),
            "matrix_manifest_sha256": sha256_file(matrix_path),
            "formal_only": True,
            "development_smoke_seed": matrix.get(
                "development_smoke_seed"
            ),
            "formal_held_out_seeds": formal_seeds,
            "policy_order": policy_order,
            "budgets": budgets,
            "coarse_quality": (
                "authoritative online fixture graph at the dual-cap terminal "
                "state (semantic-keyframe cap or path cap, whichever occurs "
                "first), evaluated with the existing class-and-3D-center "
                "evaluator"
            ),
            "path_cap_execution": (
                "the cap is checked after each executed navigation step; at "
                "most one configured navigation step of terminal overshoot is "
                "accepted and reported"
            ),
            "fine_quality": "full frozen fine-GT denominator",
            "fine_recall_gain_baseline": (
                "zero pre-inspection fine inventory; terminal fine recall is "
                "the gain"
            ),
            "inspection_transactions": (
                "fine-worker capture-attempt ledger; completed and failed are "
                "attempt-level outcomes"
            ),
            "unique_completed_fixtures": (
                "unique parent IDs with completed active-arrival capture, "
                "passed support-view contract, and verified VLM execution"
            ),
            "redundant_revisits": (
                "fine transaction attempts minus unique attempted parent IDs"
            ),
            "failed_inspection_goals": (
                "logged fixture-navigation failures excluding terminal "
                "infeasible geometry"
            ),
            "infeasible_inspections": (
                "unique fixtures with terminal uninspectable-geometry or "
                "explicit planning-exhaustion evidence"
            ),
            "transient_planning_infeasible_events": (
                "diagnostic only; planner ok=false events are not promoted to "
                "terminal infeasible outcomes"
            ),
            "coarse_vlm_calls": (
                "deduplicated online fixture-verification attempts"
            ),
            "fine_vlm_calls": (
                "sum of calls_with_usage across fine-worker inventory and "
                "verification audit files"
            ),
            "paired_difference_direction": (
                "combined minus comparator for every formal seed"
            ),
            "max_coarse_center_distance_m": float(
                max_center_distance_m
            ),
        },
        "fairness_audit": fairness,
        "formal_runs": rows,
        "aggregate_by_policy": aggregate,
        "paired_differences": per_seed_differences,
        "paired_difference_aggregate": aggregate_differences,
    }
    (output_dir / "active_inspection_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_csv(output_dir / "formal_per_run.csv", rows)
    write_csv(output_dir / "formal_by_policy.csv", aggregate)
    write_csv(
        output_dir / "paired_differences.csv",
        per_seed_differences,
    )
    write_csv(
        output_dir / "paired_difference_aggregate.csv",
        aggregate_differences,
    )
    (output_dir / "fairness_audit.json").write_text(
        json.dumps(fairness, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_markdown(
        output_dir / "FORMAL_SUMMARY.md",
        aggregate,
        formal_run_count=len(rows),
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument(
        "--episodes-root",
        type=Path,
        default=ROOT / "simulated experiments",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--max-center-distance-m",
        type=float,
        default=1.0,
    )
    args = parser.parse_args()
    payload = run_summary(
        args.matrix,
        episodes_root=args.episodes_root,
        output_dir=args.output_dir,
        max_center_distance_m=args.max_center_distance_m,
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir.expanduser().resolve()),
                "formal_runs": len(payload["formal_runs"]),
                "policies": len(payload["aggregate_by_policy"]),
                "paired_differences": len(payload["paired_differences"]),
                "fairness_passed": payload["fairness_audit"]["passed"],
                "smoke_excluded": payload["fairness_audit"][
                    "smoke_excluded"
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
