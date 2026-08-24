#!/usr/bin/env python3
"""Run and reconcile simulated active fine inspection without ground-truth input.

The default mode replays finalized predicted fixtures.  The online mode watches
atomically committed arrival captures while mapping is active, executes the real
Qwen + GroundingDINO + SAM2 path once per capture, and publishes verified fine
nodes for Rerun.  Reconciliation later attaches those stored local graphs to the
final coarse graph without issuing another API request.  Every mode reads only
DREAM predictions, RGB-D, intrinsics and estimated poses; simulator ground truth
is never used to select a fixture or image.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class CameraSweepInspectionError(RuntimeError):
    """All qualified views at one reached base pose failed fine inspection."""

    def __init__(
        self,
        message: str,
        *,
        attempts: list[dict[str, Any]],
        capture_dir: Path,
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.capture_dir = capture_dir


def split_names(value: str) -> list[str]:
    return [item.strip().lower() for item in str(value or "").split(",") if item.strip()]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def validate_vlm_execution(
    capture_dir: Path,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Return auditable evidence that Qwen completed, not just a zero exit code."""

    relation_dir = capture_dir / "local_relation_mllm"
    inventory_path = relation_dir / "mllm_full_image_inventory.json"
    parent_verification_path = relation_dir / "target_support_mllm_verification.json"
    usage_path = relation_dir / "mllm_api_usage_summary.json"
    local_graph_path = relation_dir / "local_scene_graph.json"
    total_graph_path = capture_dir / "total_scene_graph/total_scene_graph.json"
    inventory = load_json(inventory_path) if inventory_path.is_file() else {}
    reports = inventory.get("reports") or [] if isinstance(inventory, dict) else []
    successful_reports = [
        report
        for report in reports
        if isinstance(report, dict) and str(report.get("status")) == "ok"
    ]
    usage = load_json(usage_path) if usage_path.is_file() else {}
    errors: list[str] = []
    if str(result.get("state")) != "inspection_completed":
        errors.append(f"pipeline_state={result.get('state')!r}")
    parent_verification = (
        result.get("parent_fixture_verification")
        if isinstance(result.get("parent_fixture_verification"), dict)
        else {}
    )
    if parent_verification and parent_verification.get("contract_valid") is not True:
        errors.append(
            "parent_fixture_not_independently_vlm_verified:"
            + str(parent_verification.get("status") or "unknown")
        )
    if not inventory_path.is_file():
        errors.append("missing_mllm_full_image_inventory")
    elif not successful_reports:
        errors.append("no_successful_qwen_inventory_report")
    if not local_graph_path.is_file():
        errors.append("missing_local_scene_graph")
    if not total_graph_path.is_file():
        errors.append("missing_total_scene_graph")
    calls_with_usage = int((usage or {}).get("calls_with_usage") or 0)
    if calls_with_usage <= 0:
        errors.append("no_qwen_api_usage_evidence")
    return {
        "passed": not errors,
        "pipeline_state": result.get("state"),
        "inventory_report_count": len(reports),
        "successful_inventory_report_count": len(successful_reports),
        "calls_with_usage": calls_with_usage,
        "parent_fixture_verification": parent_verification,
        "parent_fixture_verification_path": str(parent_verification_path),
        "inventory_path": str(inventory_path),
        "local_scene_graph_path": str(local_graph_path),
        "total_scene_graph_path": str(total_graph_path),
        "errors": errors,
    }


def load_failed_parent_vlm_verification(
    capture_dir: Path,
    capture: dict[str, Any],
) -> dict[str, Any] | None:
    """Safely retain an existing, algorithm-only parent-verification verdict.

    A parent rejection can be emitted before the remaining fine-inspection
    pipeline completes.  Preserve only the small structured verdict produced by
    the known independent Qwen verifier; malformed, untrusted, or GT-labelled
    payloads remain ordinary execution failures.
    """

    if capture.get("ground_truth_used") is not False:
        return None
    path = capture_dir / "local_relation_mllm/target_support_mllm_verification.json"
    try:
        report = load_json(path)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    if not isinstance(report, dict):
        return None
    if report.get("schema_version") != "dream/target_support_mllm_verification/v1":
        return None
    if report.get("ground_truth_used") is True:
        return None
    if (
        report.get("evidence_source")
        != "independent_target_support_crop_and_full_image_mllm"
        or report.get("independent_of_small_object_inventory") is not True
        or report.get("detector_confidence_withheld_from_vlm") is not True
    ):
        return None
    target = (
        capture.get("target_object")
        if isinstance(capture.get("target_object"), dict)
        else {}
    )
    expected_label = " ".join(
        str(target.get("class_name") or "")
        .strip()
        .lower()
        .replace("_", " ")
        .split()
    )
    requested_label = " ".join(
        str(report.get("requested_label") or "")
        .strip()
        .lower()
        .replace("_", " ")
        .split()
    )
    if expected_label and requested_label != expected_label:
        return None
    api_usage = report.get("api_usage")
    try:
        api_total_tokens = int(
            (api_usage or {}).get("total_tokens")
            if isinstance(api_usage, dict)
            else 0
        )
    except (TypeError, ValueError):
        api_total_tokens = 0
    return {
        "schema_version": report["schema_version"],
        "object_id": str(report.get("object_id") or ""),
        "requested_label": str(report.get("requested_label") or ""),
        "status": str(report.get("status") or ""),
        "passed": report.get("passed"),
        "answer": report.get("answer"),
        "confidence": report.get("confidence"),
        "raw_identified_label": str(report.get("raw_identified_label") or ""),
        "identified_label": str(report.get("identified_label") or ""),
        "label_matches_requested": report.get("label_matches_requested"),
        "alternate_fixture_evidence_eligible": report.get(
            "alternate_fixture_evidence_eligible"
        ),
        "failure_reason": str(report.get("failure_reason") or ""),
        "evidence_source": report["evidence_source"],
        "independent_of_small_object_inventory": True,
        "detector_confidence_withheld_from_vlm": True,
        "api_usage": {"total_tokens": api_total_tokens},
        "artifact_path": str(path),
        "ground_truth_used": False,
    }


def fixture_records(scene_graph_dir: Path, fixture_classes: list[str]) -> list[dict[str, Any]]:
    payload = load_json(scene_graph_dir / "scene_objects.json")
    records = payload.get("objects", []) if isinstance(payload, dict) else payload
    allowed = set(fixture_classes)
    selected = [
        item
        for item in records
        if isinstance(item, dict)
        and str(item.get("class_name", "")).strip().lower() in allowed
        and item.get("source_obs_ids")
    ]
    selected.sort(
        key=lambda item: (
            -float(item.get("confidence") or 0.0),
            -int(item.get("num_points") or 0),
            str(item.get("object_id") or ""),
        )
    )
    return selected


def active_capture_records(
    capture_root: Path,
    fixture_classes: list[str],
    *,
    min_width: int,
    min_height: int,
    require_support_view_contract: bool,
) -> list[dict[str, Any]]:
    """Load usable active captures without assuming online/final ID equivalence."""

    allowed = set(fixture_classes)
    records: list[dict[str, Any]] = []
    if not capture_root.is_dir():
        return records
    for info_path in sorted(capture_root.glob("*/capture_info.json")):
        try:
            info = load_json(info_path)
            target = info.get("target_object") or {}
            class_name = str(target.get("class_name") or "").strip().lower()
            center = np.asarray(target.get("center") or target.get("center_xy") or [], dtype=np.float64)
            resolution = info.get("actual_resolution") or []
            support_contract = info.get("support_view_contract") or {}
            capture_dir = info_path.parent
            required = (
                capture_dir / "rgb.png",
                capture_dir / "depth.png",
                capture_dir / "intrinsics.npy",
                capture_dir / "camera_pose.npy",
                capture_dir / "base_pose.npy",
            )
            if allowed and class_name not in allowed:
                continue
            if center.size < 2 or not np.isfinite(center[:2]).all():
                continue
            if len(resolution) < 2 or int(resolution[0]) < min_width or int(resolution[1]) < min_height:
                continue
            if require_support_view_contract and not bool(support_contract.get("passed")):
                continue
            if not all(path.is_file() for path in required):
                continue
            records.append(
                {
                    "capture_id": str(info.get("capture_id") or capture_dir.name),
                    "target_object_id": str(info.get("target_object_id") or ""),
                    "class_name": class_name,
                    "center_xy": center[:2],
                    "bbox_min": target.get("bbox_min"),
                    "bbox_max": target.get("bbox_max"),
                    "source_frame": int(info.get("source_frame", -1)),
                    "selected_quality_score": float(
                        (info.get("selected_quality") or {}).get("score") or 0.0
                    ),
                }
            )
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
    return records


def horizontal_bbox_overlap_over_smaller(
    first: dict[str, Any], second: dict[str, Any]
) -> float:
    try:
        first_min = np.asarray(first.get("bbox_min") or [], dtype=np.float64)[:2]
        first_max = np.asarray(first.get("bbox_max") or [], dtype=np.float64)[:2]
        second_min = np.asarray(second.get("bbox_min") or [], dtype=np.float64)[:2]
        second_max = np.asarray(second.get("bbox_max") or [], dtype=np.float64)[:2]
        if any(value.shape != (2,) for value in (first_min, first_max, second_min, second_max)):
            return 0.0
        if not all(np.isfinite(value).all() for value in (first_min, first_max, second_min, second_max)):
            return 0.0
        first_extent = np.maximum(first_max - first_min, 0.0)
        second_extent = np.maximum(second_max - second_min, 0.0)
        smaller_area = min(float(np.prod(first_extent)), float(np.prod(second_extent)))
        if smaller_area <= 0.0:
            return 0.0
        intersection_extent = np.maximum(
            np.minimum(first_max, second_max) - np.maximum(first_min, second_min), 0.0
        )
        return float(np.prod(intersection_extent) / smaller_area)
    except (TypeError, ValueError):
        return 0.0


def match_fixtures_to_active_captures(
    fixtures: list[dict[str, Any]],
    captures: list[dict[str, Any]],
    *,
    max_center_distance_m: float,
    min_bbox_overlap_ratio: float = 0.25,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Associate online captures and final fixtures by lineage, class and geometry.

    A capture is assigned to at most one finalized fixture. Ordinarily a
    finalized fixture receives one best capture. When GT-free global
    reconciliation explicitly merges multiple online fragment tracks, the
    canonical fixture may receive the best capture from each recorded member
    track so their immutable fine evidence is not discarded.
    """

    # A confirmed online fixture may be revisited and captured more than once.
    # Reconciliation needs one observation per persistent track, otherwise the
    # greedy one-to-one matcher can consume the earliest capture even when a
    # later burst is substantially sharper and less occluded.  Collapse only
    # captures sharing the same non-empty online track ID; captures without a
    # stable identity remain independent.  This is sensor-quality selection,
    # not GT-dependent result selection.
    best_capture_by_track: dict[tuple[str, str], dict[str, Any]] = {}
    independent_captures: list[dict[str, Any]] = []
    for capture in captures:
        target_id = str(capture.get("target_object_id") or "").strip()
        class_name = str(capture.get("class_name") or "").strip().lower()
        if not target_id:
            independent_captures.append(capture)
            continue
        key = (class_name, target_id)
        incumbent = best_capture_by_track.get(key)
        capture_rank = (
            float(capture.get("selected_quality_score") or 0.0),
            int(capture.get("source_frame", -1)),
            str(capture.get("capture_id") or ""),
        )
        incumbent_rank = (
            float((incumbent or {}).get("selected_quality_score") or 0.0),
            int((incumbent or {}).get("source_frame", -1)),
            str((incumbent or {}).get("capture_id") or ""),
        )
        if incumbent is None or capture_rank > incumbent_rank:
            best_capture_by_track[key] = capture
    captures = independent_captures + list(best_capture_by_track.values())

    pairs: list[tuple[int, float, float, int, int, int]] = []
    lineage_matches: list[tuple[int, int, float, float, str]] = []
    for fixture_index, fixture in enumerate(fixtures):
        fixture_class = str(fixture.get("class_name") or "").strip().lower()
        fixture_center = np.asarray(fixture.get("center") or [], dtype=np.float64)
        if fixture_center.size < 2 or not np.isfinite(fixture_center[:2]).all():
            continue
        reconciliation = (
            (fixture.get("geometry_stats") or {}).get(
                "online_fixture_reconciliation"
            )
            if isinstance(fixture.get("geometry_stats"), dict)
            else {}
        )
        lineage_ids = {
            str(value).strip()
            for value in (
                (reconciliation or {}).get("merged_online_object_ids") or []
            )
            if str(value).strip()
        }
        for capture_index, capture in enumerate(captures):
            if fixture_class != str(capture.get("class_name") or "").strip().lower():
                continue
            distance = float(np.linalg.norm(fixture_center[:2] - capture["center_xy"]))
            bbox_overlap_ratio = horizontal_bbox_overlap_over_smaller(fixture, capture)
            capture_target_id = str(capture.get("target_object_id") or "")
            if capture_target_id and capture_target_id in lineage_ids:
                lineage_matches.append(
                    (
                        fixture_index,
                        capture_index,
                        distance,
                        bbox_overlap_ratio,
                        "online_duplicate_lineage",
                    )
                )
                continue
            center_match = bool(distance <= float(max_center_distance_m))
            bbox_match = bool(bbox_overlap_ratio >= float(min_bbox_overlap_ratio))
            if not (center_match or bbox_match):
                continue
            fixture_id = str(fixture.get("object_id") or "")
            id_match = int(
                bool(fixture_id and capture_target_id and fixture_id == capture_target_id)
            )
            pairs.append(
                (
                    0 if bbox_match else 1,
                    -bbox_overlap_ratio,
                    distance,
                    -id_match,
                    fixture_index,
                    capture_index,
                )
            )

    assigned_fixtures: set[int] = set()
    assigned_captures: set[int] = set()
    matches: list[tuple[int, int, float, float, str]] = []
    # A duplicate-lineage member ID is an explicit output of the algorithmic
    # reconciliation stage. Preserve one best capture per member track. This
    # does not inspect labels, GT, or final metric outcomes.
    for fixture_index, capture_index, distance, bbox_overlap_ratio, basis in sorted(
        lineage_matches,
        key=lambda item: (
            item[0],
            str(captures[item[1]].get("target_object_id") or ""),
            -float(captures[item[1]].get("selected_quality_score") or 0.0),
            -int(captures[item[1]].get("source_frame", -1)),
        ),
    ):
        if capture_index in assigned_captures:
            continue
        assigned_fixtures.add(fixture_index)
        assigned_captures.add(capture_index)
        matches.append(
            (
                fixture_index,
                capture_index,
                distance,
                bbox_overlap_ratio,
                basis,
            )
        )
    for match_tier, negative_overlap, distance, _, fixture_index, capture_index in sorted(pairs):
        if fixture_index in assigned_fixtures or capture_index in assigned_captures:
            continue
        assigned_fixtures.add(fixture_index)
        assigned_captures.add(capture_index)
        matches.append(
            (
                fixture_index,
                capture_index,
                distance,
                -negative_overlap,
                "horizontal_bbox_overlap" if match_tier == 0 else "center_distance",
            )
        )

    matches.sort(
        key=lambda item: (
            int(captures[item[1]].get("source_frame", -1)),
            0 if item[4] == "horizontal_bbox_overlap" else 1,
            -item[3],
            item[2],
            str(fixtures[item[0]].get("object_id") or ""),
        )
    )
    matched: list[dict[str, Any]] = []
    for fixture_index, capture_index, distance, bbox_overlap_ratio, match_basis in matches:
        fixture = dict(fixtures[fixture_index])
        capture = captures[capture_index]
        fixture["_active_capture_match"] = {
            "capture_id": capture.get("capture_id"),
            "online_target_object_id": capture.get("target_object_id"),
            "center_distance_m": distance,
            "bbox_overlap_over_smaller": bbox_overlap_ratio,
            "association": (
                "class_and_algorithmic_duplicate_lineage_capture_to_fixture"
                if match_basis == "online_duplicate_lineage"
                else f"class_and_{match_basis}_one_to_one"
            ),
        }
        matched.append(fixture)
    unmatched = [fixture for index, fixture in enumerate(fixtures) if index not in assigned_fixtures]
    return matched, unmatched


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_.")
    return cleaned or "fixture"


def run(command: list[str], *, log_prefix: Path | None = None) -> subprocess.CompletedProcess[str]:
    print("[sim-inspect]", " ".join(command), flush=True)
    completed = subprocess.run(command, cwd=str(ROOT), text=True, capture_output=True, env=os.environ.copy())
    if log_prefix is not None:
        log_prefix.parent.mkdir(parents=True, exist_ok=True)
        log_prefix.with_suffix(".stdout.log").write_text(completed.stdout, encoding="utf-8")
        log_prefix.with_suffix(".stderr.log").write_text(completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        if completed.stdout:
            print(completed.stdout)
        if completed.stderr:
            print(completed.stderr, file=sys.stderr)
        raise RuntimeError(f"command failed with exit code {completed.returncode}: {' '.join(command)}")
    return completed


def stage_replay_state(replay_dir: Path, state_dir: Path) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "rgb_latest.png",
        "depth_latest.png",
        "intrinsics_latest.npy",
        "camera_pose_latest.npy",
        "base_pose_latest.npy",
        "navigation_goal_latest.json",
        "nav_map_latest.json",
        "inspection_goal_queue_latest.json",
        "simulation_inspection_replay.json",
    ):
        source = replay_dir / name
        if not source.is_file():
            raise FileNotFoundError(source)
        temporary = state_dir / f".{name}.tmp"
        shutil.copy2(source, temporary)
        os.replace(temporary, state_dir / name)


def publish_inspection_audit(
    *,
    scene_graph_dir: Path,
    index: int,
    fixture_id: str,
    replay_dir: Path,
    capture_dir: Path,
) -> Path:
    audit_dir = scene_graph_dir / "inspection_audit" / f"{index:03d}_{safe_name(fixture_id)}"
    audit_dir.mkdir(parents=True, exist_ok=True)
    sources = {
        "best_rgb.png": replay_dir / "rgb_latest.png",
        "best_depth.png": replay_dir / "depth_latest.png",
        "capture_selection.json": replay_dir / "simulation_inspection_replay.json",
        "parent_fixture_verification.json": capture_dir / "local_relation_mllm/target_support_mllm_verification.json",
        "vlm_inventory.json": capture_dir / "local_relation_mllm/mllm_full_image_inventory.json",
        "vlm_crop_verification.json": capture_dir / "local_relation_mllm/mllm_local_object_verification.json",
        "support_anchor_report.json": capture_dir / "local_relation_mllm/target_support_filter_report.json",
        "fine_scene_graph.json": capture_dir / "local_relation_mllm/local_scene_graph.json",
        "fine_scene_graph_overlay.png": capture_dir / "local_relation_mllm/local_scene_graph_overlay.png",
        "api_usage.json": capture_dir / "local_relation_mllm/mllm_api_usage_summary.json",
        "cumulative_scene_graph.json": capture_dir / "total_scene_graph/total_scene_graph.json",
        "cumulative_scene_graph_3d.html": capture_dir / "total_scene_graph/total_scene_graph_3d.html",
    }
    copied: dict[str, str] = {}
    for destination_name, source in sources.items():
        if not source.is_file():
            continue
        destination = audit_dir / destination_name
        shutil.copy2(source, destination)
        copied[destination_name] = str(source)
    manifest = {
        "schema_version": "dream/simulated_inspection_audit/v1",
        "fixture_id": fixture_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "ground_truth_used": False,
        "files": copied,
    }
    (audit_dir / "audit_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return audit_dir


def target_support_projection_cli(selected_observation: dict[str, Any]) -> list[str]:
    """Serialize replay projection evidence for the local inspection tool."""

    command: list[str] = []
    projected_bbox = selected_observation.get("projected_bbox_xyxy")
    if isinstance(projected_bbox, list) and len(projected_bbox) >= 4:
        try:
            command.extend(
                [
                    "--target-support-bbox-xyxy",
                    ",".join(str(float(value)) for value in projected_bbox[:4]),
                ]
            )
        except (TypeError, ValueError):
            pass
    projected_center = selected_observation.get("projected_center_uv")
    if isinstance(projected_center, list) and len(projected_center) >= 2:
        try:
            command.extend(
                [
                    "--target-support-center-uv",
                    ",".join(str(float(value)) for value in projected_center[:2]),
                ]
            )
        except (TypeError, ValueError):
            pass
    return command


def local_inspection_command(
    args: argparse.Namespace,
    state_dir: Path,
    capture_dir: Path,
    replay_report: dict[str, Any],
    *,
    scene_graph_dir: Path | None = None,
    local_scene_graph_json: Path | None = None,
) -> list[str]:
    command = [
        sys.executable,
        str(ROOT / "tools/run_g1_local_inspection.py"),
        "--output-dir",
        str(state_dir),
        "--scene-graph-dir",
        str((scene_graph_dir or Path(args.scene_graph_dir)).resolve()),
        "--capture-dir",
        str(capture_dir),
        "--require-arrived",
        "--mark-visited",
        "--allowed-parent-classes",
        args.fixture_classes,
        "--disable-forced-capture",
        "--backend",
        "qwen_grounded_sam2",
        "--dovsg-root",
        str(Path(args.dovsg_root).expanduser().resolve()),
        "--local-classes",
        str(Path(args.local_classes).expanduser().resolve()),
        "--local-taxonomy",
        str(Path(args.local_taxonomy).expanduser().resolve()),
        "--box-threshold",
        str(args.box_threshold),
        "--text-threshold",
        str(args.text_threshold),
        "--nms-iou",
        "0.50",
        "--local-min-confidence",
        str(args.local_min_confidence),
        "--local-min-box-area-ratio",
        "0.00010",
        "--local-max-box-area-ratio",
        "0.60",
        "--local-keep-classes",
        "",
        "--focus-roi",
        "0,0,1,1",
        "--focus-min-overlap-ratio",
        "0.0",
        "--use-mllm-inventory",
        "--mllm-inventory-model",
        args.inventory_model,
        "--mllm-inventory-max-extra-classes",
        "12",
        "--mllm-inventory-review-passes",
        str(args.inventory_review_passes),
        "--use-mllm-verify",
        "--mllm-provider",
        "qwen",
        "--mllm-model",
        args.crop_model,
        "--mllm-base-url",
        args.base_url,
        "--mllm-confidence-threshold",
        "0.45",
        "--mllm-timeout-sec",
        "120",
        "--mllm-crop-padding",
        "32",
        "--mllm-drop-rejected",
        "--mllm-drop-unverified",
        "--mllm-accept-corrections",
        "--mllm-correction-confidence-threshold",
        "0.60",
        "--mllm-verify-ambiguous-only",
        "--mllm-ambiguity-detector-confidence",
        "0.20",
        "--mllm-ambiguity-competitor-ratio",
        "0.80",
        "--require-mllm-confirmed-for-merge",
        "--require-target-support-anchor",
        "--allow-sensor-projected-support-vlm-fallback",
        "--target-support-min-projected-iou",
        "0.10",
        "--device",
        args.device,
    ]
    if local_scene_graph_json is not None:
        command.extend(
            [
                "--local-scene-graph-json",
                str(local_scene_graph_json.resolve()),
                "--allow-processed-target",
            ]
        )
    selected = replay_report.get("selected_observation") or {}
    command.extend(target_support_projection_cli(selected))
    return command


def committed_active_capture_infos(
    capture_root: Path,
    fixture_classes: list[str],
    *,
    min_width: int,
    min_height: int,
    require_support_view_contract: bool,
) -> list[dict[str, Any]]:
    """Return fully committed active captures in producer index order.

    ``index.json`` is the producer's atomic commit record.  Looking only for
    directories can expose a half-written burst to the online consumer.
    """

    index_path = capture_root / "index.json"
    if not index_path.is_file():
        return []
    try:
        index = load_json(index_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return []
    allowed = set(fixture_classes)
    committed: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for indexed in index.get("captures", []) if isinstance(index, dict) else []:
        if not isinstance(indexed, dict):
            continue
        capture_id = str(indexed.get("capture_id") or "").strip()
        if not capture_id or capture_id in seen_ids:
            continue
        info_path = capture_root / capture_id / "capture_info.json"
        try:
            info = load_json(info_path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if str(info.get("capture_id") or capture_id) != capture_id:
            continue
        target = info.get("target_object") if isinstance(info.get("target_object"), dict) else {}
        target_id = str(info.get("target_object_id") or target.get("object_id") or "").strip()
        source_frame = int(info.get("source_frame", -1))
        goal_id = str((info.get("navigation_command") or {}).get("goal_id") or "").strip()
        class_name = str(target.get("class_name") or "").strip().lower()
        resolution = info.get("actual_resolution") or []
        support_contract = (
            info.get("support_view_contract")
            if isinstance(info.get("support_view_contract"), dict)
            else {}
        )
        required = (
            info_path.parent / "rgb.png",
            info_path.parent / "depth.png",
            info_path.parent / "intrinsics.npy",
            info_path.parent / "camera_pose.npy",
            info_path.parent / "base_pose.npy",
        )
        if not target_id or source_frame < 0 or not goal_id:
            continue
        if indexed.get("source_frame") is not None and int(indexed["source_frame"]) != source_frame:
            continue
        if (allowed and class_name not in allowed):
            continue
        if info.get("ground_truth_used") is not False:
            continue
        if len(resolution) < 2 or int(resolution[0]) < min_width or int(resolution[1]) < min_height:
            continue
        if require_support_view_contract and support_contract.get("passed") is not True:
            continue
        if not all(path.is_file() for path in required):
            continue
        seen_ids.add(capture_id)
        committed.append({**info, "capture_id": capture_id, "capture_dir": str(info_path.parent)})
    return sorted(
        committed,
        key=lambda item: (int(item.get("source_frame", -1)), str(item.get("capture_id") or "")),
    )


def materialize_online_scene_graph(
    mapping_dir: Path,
    capture: dict[str, Any],
    destination: Path,
) -> Path:
    """Snapshot the current predicted fixture graph for one online inspection."""

    source_path = mapping_dir / "fixture_scene_graph_latest.json"
    try:
        source = load_json(source_path) if source_path.is_file() else {}
    except (OSError, ValueError, json.JSONDecodeError):
        source = {}
    nodes = {
        str(key): dict(value)
        for key, value in (source.get("nodes") or {}).items()
        if isinstance(value, dict)
    } if isinstance(source, dict) else {}
    edges = [dict(edge) for edge in (source.get("edges") or []) if isinstance(edge, dict)] if isinstance(source, dict) else []
    nodes.setdefault(
        "floor_0",
        {
            "node_id": "floor_0",
            "object_id": "floor_0",
            "class_name": "floor",
            "parent_id": None,
            "parent_relation": None,
            "children": [],
            "source": "canonical_root",
        },
    )
    target = dict(capture.get("target_object") or {})
    target_id = str(capture.get("target_object_id") or target.get("object_id") or "").strip()
    if not target_id:
        raise RuntimeError("active capture has no predicted target_object_id")
    target.update(
        {
            "node_id": target_id,
            "object_id": target_id,
            "parent_id": "floor_0",
            "parent_relation": "on",
            "children": list((nodes.get(target_id) or {}).get("children") or []),
            "source_obs_ids": [int(capture.get("source_frame", -1))],
            "source": "online_semantic_fixture_proposal",
        }
    )
    nodes[target_id] = {**(nodes.get(target_id) or {}), **target}
    floor_children = nodes["floor_0"].setdefault("children", [])
    if target_id not in floor_children:
        floor_children.append(target_id)
    edge_identity = (target_id, "floor_0", "on")
    if not any(
        (
            str(edge.get("child_id") or ""),
            str(edge.get("parent_id") or ""),
            str(edge.get("relation") or ""),
        )
        == edge_identity
        for edge in edges
    ):
        edges.append(
            {
                "child_id": target_id,
                "parent_id": "floor_0",
                "relation": "on",
                "confidence": float(target.get("confidence") or 0.0),
            }
        )
    graph = {
        "schema_version": "dream/online_fixture_scene_graph_snapshot/v1",
        "graph_id": f"online_inspection::{capture.get('capture_id')}",
        "root_id": "floor_0",
        "nodes": nodes,
        "edges": edges,
        "ground_truth_used": False,
    }
    object_records = []
    for node_id, node in nodes.items():
        if node_id == "floor_0":
            continue
        item = dict(node)
        item.setdefault("object_id", node_id)
        if node_id == target_id:
            item["source_obs_ids"] = [int(capture.get("source_frame", -1))]
        object_records.append(item)
    destination.mkdir(parents=True, exist_ok=True)
    atomic_json(destination / "scene_graph.json", graph)
    atomic_json(
        destination / "scene_objects.json",
        {
            "schema_version": "dream/online_fixture_objects_snapshot/v1",
            "objects": object_records,
            "ground_truth_used": False,
        },
    )
    return destination


def fine_tracks_from_total_graph(graph_path: Path) -> list[dict[str, Any]]:
    if not graph_path.is_file():
        return []
    graph = load_json(graph_path)
    tracks: list[dict[str, Any]] = []
    for node_id, node in (graph.get("nodes") or {}).items():
        if not isinstance(node, dict) or node.get("source") != "local_fine_grained_image":
            continue
        evidence = node.get("evidence") if isinstance(node.get("evidence"), dict) else {}
        tracks.append(
            {
                "graph_node_id": str(node_id),
                "object_id": str(node.get("object_id") or node_id),
                "class_name": str(node.get("class_name") or "fine object"),
                "parent_id": str(node.get("parent_id") or "floor_0"),
                "parent_relation": str(node.get("parent_relation") or "on"),
                "center": node.get("center"),
                "bbox_min": node.get("bbox_min"),
                "bbox_max": node.get("bbox_max"),
                "confidence": float(node.get("confidence") or 0.0),
                "seen_checks": 1,
                "source": "verified_active_fine_inspection",
                "capture_dir": evidence.get("capture_dir"),
                "vlm_verified": True,
            }
        )
    return sorted(tracks, key=lambda item: item["graph_node_id"])


def completed_record_total_graph_path(record: dict[str, Any]) -> Path | None:
    """Return the immutable per-capture graph recorded after verified execution."""

    evidence = (
        record.get("vlm_execution_evidence")
        if isinstance(record.get("vlm_execution_evidence"), dict)
        else {}
    )
    result = record.get("result") if isinstance(record.get("result"), dict) else {}
    candidates = (
        evidence.get("total_scene_graph_path"),
        result.get("total_scene_graph"),
    )
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(str(candidate)).expanduser().resolve()
        if path.is_file():
            return path
    return None


def publish_online_fine_tracks(
    output_dir: Path,
    ledger_records: dict[str, Any],
) -> list[dict[str, Any]]:
    """Publish a lossless handoff from completed, immutable capture records.

    ``online_runtime/total_scene_graph_latest.json`` is working state and may be
    replaced by every subsequent inspection.  It is therefore deliberately not
    an input here.  Each completed ledger record points at a graph stored below
    its unique capture directory; rebuilding from all of those records makes a
    restart or a later empty snapshot unable to erase an earlier fine node.
    """

    tracks_by_node: dict[str, dict[str, Any]] = {}
    all_ordered_records = sorted(
        (
            (str(capture_id), record)
            for capture_id, record in ledger_records.items()
            if isinstance(record, dict)
        ),
        key=lambda item: (int(item[1].get("source_frame", -1)), item[0]),
    )
    completed_parent_ids = {
        str(record.get("target_id"))
        for _capture_id, record in all_ordered_records
        if record.get("status") == "completed" and record.get("target_id")
    }
    latest_record_by_parent: dict[str, tuple[str, dict[str, Any]]] = {}
    for ledger_capture_id, record in all_ordered_records:
        target_id = str(record.get("target_id") or "")
        if target_id:
            latest_record_by_parent[target_id] = (ledger_capture_id, record)

    failed_parent_ids: set[str] = set()
    in_progress_parent_ids: set[str] = set()
    failed_parent_evidence: list[dict[str, Any]] = []
    for target_id, (ledger_capture_id, record) in sorted(
        latest_record_by_parent.items()
    ):
        # Once any capture for a parent completed, an older or speculative
        # retry failure must not downgrade that verified result.
        if target_id in completed_parent_ids:
            continue
        status = str(record.get("status") or "")
        if status == "claimed":
            in_progress_parent_ids.add(target_id)
            continue
        if status not in {"failed", "interrupted_after_claim"}:
            continue
        failed_parent_ids.add(target_id)

    # Keep every immutable failed capture, rather than only the latest one, so
    # the mapper can require independent viewpoints before a semantic rejection.
    for ledger_capture_id, record in all_ordered_records:
        target_id = str(record.get("target_id") or "")
        status = str(record.get("status") or "")
        has_parent_verification = bool(
            record.get("ground_truth_used") is False
            and isinstance(record.get("parent_fixture_verification"), dict)
        )
        latest_for_parent = latest_record_by_parent.get(target_id)
        latest_capture_id = (
            str(latest_for_parent[0]) if latest_for_parent is not None else ""
        )
        if (
            not target_id
            or target_id in completed_parent_ids
            or status not in {"failed", "interrupted_after_claim"}
            or (
                not has_parent_verification
                and (
                    target_id not in failed_parent_ids
                    or str(ledger_capture_id) != latest_capture_id
                )
            )
        ):
            continue
        failure = {
            "target_id": target_id,
            "capture_id": str(record.get("capture_id") or ledger_capture_id),
            "source_frame": int(record.get("source_frame", -1)),
            "goal_id": str(record.get("goal_id") or ""),
            "class_name": str(record.get("class_name") or ""),
            "status": status,
            "error": str(record.get("error") or ""),
        }
        if isinstance(record.get("goal_xyt"), list):
            failure["goal_xyt"] = list(record["goal_xyt"])
        for key in ("claimed_at", "failed_at", "retry_policy"):
            if record.get(key):
                failure[key] = record[key]
        if isinstance(record.get("support_view_contract"), dict):
            failure["support_view_contract"] = dict(
                record["support_view_contract"]
            )
        if has_parent_verification:
            failure["parent_fixture_verification"] = dict(
                record["parent_fixture_verification"]
            )
        failure["ground_truth_used"] = (
            False if record.get("ground_truth_used") is False else True
        )
        failed_parent_evidence.append(failure)

    ordered_records = [
        (capture_id, record)
        for capture_id, record in all_ordered_records
        if record.get("status") == "completed"
    ]
    for ledger_capture_id, record in ordered_records:
        target_id = str(record.get("target_id") or "")
        graph_path = completed_record_total_graph_path(record)
        if graph_path is None:
            # A completed zero-node inspection still completes its parent.  A
            # missing graph is retained in the ledger/audit rather than being
            # substituted with mutable runtime state.
            continue
        record_capture_dir = str(record.get("capture_dir") or "")
        normalized_record_capture_dir = (
            str(Path(record_capture_dir).expanduser().resolve())
            if record_capture_dir
            else ""
        )
        active_match = (
            record.get("active_capture_match")
            if isinstance(record.get("active_capture_match"), dict)
            else {}
        )
        provenance = {
            "capture_id": str(record.get("capture_id") or ledger_capture_id),
            "source_frame": int(record.get("source_frame", -1)),
            "goal_id": str(record.get("goal_id") or ""),
            "online_target_object_id": str(
                active_match.get("online_target_object_id") or target_id
            ),
        }
        for track in fine_tracks_from_total_graph(graph_path):
            track_capture_dir = str(track.get("capture_dir") or "")
            normalized_track_capture_dir = (
                str(Path(track_capture_dir).expanduser().resolve())
                if track_capture_dir
                else ""
            )
            # Per-capture total graphs can contain earlier cumulative nodes.
            # Keep only the nodes owned by this immutable capture.  Parent ID
            # is a compatibility fallback for older graphs without evidence.
            owned_by_capture = bool(
                normalized_record_capture_dir
                and normalized_track_capture_dir == normalized_record_capture_dir
            )
            if not owned_by_capture and track_capture_dir:
                continue
            if (
                not owned_by_capture
                and target_id
                and str(track.get("parent_id") or "") != target_id
            ):
                continue
            track.update(provenance)
            tracks_by_node[str(track["graph_node_id"])] = track
    tracks = sorted(tracks_by_node.values(), key=lambda item: item["graph_node_id"])
    handoff_path = output_dir / "online_fine_tracks_latest.json"
    atomic_json(
        handoff_path,
        {
            "schema_version": "dream/online_verified_fine_tracks/v1",
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "tracks": tracks,
            "completed_parent_ids": sorted(completed_parent_ids),
            "failed_parent_ids": sorted(failed_parent_ids),
            "failed_parent_evidence": failed_parent_evidence,
            "in_progress_parent_ids": sorted(in_progress_parent_ids),
            "ground_truth_used": False,
        },
    )
    return tracks


def online_parent_outcomes(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Collapse capture attempts into task-level parent outcomes.

    A failed viewpoint is audit evidence, not a failed fixture task, once a
    later capture of that same parent completes.  This mirrors the mapper's
    completed-parent-wins rule while retaining attempt counters separately.
    """

    ordered = sorted(
        (dict(record) for record in records if isinstance(record, dict)),
        key=lambda item: (
            int(item.get("source_frame", -1)),
            str(item.get("capture_id") or ""),
        ),
    )
    latest_by_parent: dict[str, dict[str, Any]] = {}
    completed_parent_ids: set[str] = set()
    for index, record in enumerate(ordered):
        parent_id = str(record.get("target_id") or "").strip()
        if not parent_id:
            parent_id = f"capture:{record.get('capture_id') or index}"
        latest_by_parent[parent_id] = record
        if record.get("status") == "completed":
            completed_parent_ids.add(parent_id)

    failed_parent_ids: set[str] = set()
    in_progress_parent_ids: set[str] = set()
    pending_parent_ids: set[str] = set()
    for parent_id, record in latest_by_parent.items():
        if parent_id in completed_parent_ids:
            continue
        status = str(record.get("status") or "")
        if status in {"failed", "interrupted_after_claim"}:
            failed_parent_ids.add(parent_id)
        elif status == "claimed":
            in_progress_parent_ids.add(parent_id)
        else:
            pending_parent_ids.add(parent_id)
    return {
        "parent_ids": set(latest_by_parent),
        "completed_parent_ids": completed_parent_ids,
        "failed_parent_ids": failed_parent_ids,
        "in_progress_parent_ids": in_progress_parent_ids,
        "pending_parent_ids": pending_parent_ids,
        "latest_by_parent": latest_by_parent,
    }


def online_summary(state: dict[str, Any]) -> dict[str, Any]:
    records = [
        dict(record)
        for _capture_id, record in sorted(
            (state.get("records") or {}).items(),
            key=lambda item: (
                int((item[1] or {}).get("source_frame", -1)),
                str(item[0]),
            ),
        )
        if isinstance(record, dict)
    ]
    attempt_completed = sum(record.get("status") == "completed" for record in records)
    attempt_failed = sum(
        record.get("status") in {"failed", "interrupted_after_claim"}
        for record in records
    )
    outcomes = online_parent_outcomes(records)
    parent_count = len(outcomes["parent_ids"])
    completed = len(outcomes["completed_parent_ids"])
    failed = len(outcomes["failed_parent_ids"])
    in_progress = len(outcomes["in_progress_parent_ids"])
    pending = len(outcomes["pending_parent_ids"])
    return {
        "schema_version": "dream/simulated_fine_inspection/v1",
        "created_at": state.get("created_at"),
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": "online_execute",
        "status": (
            "completed"
            if parent_count > 0 and completed == parent_count
            else "partial_failure"
            if completed and failed
            else "failed"
            if failed and not completed and not in_progress and not pending
            else "waiting_for_active_capture"
        ),
        "selection_source": "online_active_arrival_highres_capture_required",
        "ground_truth_used": False,
        "predicted_fixture_count": parent_count,
        "matched_active_capture_count": len(records),
        "targets_requested": parent_count,
        "targets_completed": completed,
        "targets_prepared": 0,
        "targets_failed": failed,
        "targets_with_active_1080p_capture": len(records),
        "targets_with_verified_vlm_execution": sum(
            bool((record.get("vlm_execution_evidence") or {}).get("passed"))
            for record in records
        ),
        "online_execution": True,
        "capture_attempt_count": len(records),
        "capture_attempts_completed": attempt_completed,
        "capture_attempts_failed_or_interrupted": attempt_failed,
        "parent_targets_in_progress": in_progress,
        "parent_targets_pending": pending,
        "records": records,
    }


def write_online_state(output_dir: Path, state: dict[str, Any]) -> None:
    atomic_json(output_dir / "online_fine_inspection_state.json", state)
    atomic_json(output_dir / "simulated_fine_inspection_summary.json", online_summary(state))


def prepare_replay_command(
    args: argparse.Namespace,
    *,
    scene_graph_dir: Path,
    replay_dir: Path,
    fixture_id: str,
    capture_id: str,
    inspection_capture_root: Path | None = None,
) -> list[str]:
    capture_root = (
        inspection_capture_root
        if inspection_capture_root is not None
        else Path(args.inspection_capture_root).expanduser().resolve()
    )
    command = [
        sys.executable,
        str(ROOT / "tools/prepare_simulated_inspection_replay.py"),
        "--mapping-dir",
        str(Path(args.mapping_dir).expanduser().resolve()),
        "--scene-graph-dir",
        str(scene_graph_dir.resolve()),
        "--output-dir",
        str(replay_dir),
        "--target-id",
        fixture_id,
        "--inspection-capture-root",
        str(capture_root),
        "--capture-id",
        capture_id,
        "--capture-match-max-center-distance-m",
        str(args.capture_match_max_center_distance_m),
        "--capture-match-min-bbox-overlap-ratio",
        str(args.capture_match_min_bbox_overlap_ratio),
        "--min-capture-width",
        str(args.min_capture_width),
        "--min-capture-height",
        str(args.min_capture_height),
        "--require-active-capture",
    ]
    if args.require_support_view_contract:
        command.append("--require-support-view-contract")
    return command


def camera_sweep_vlm_candidates(
    capture: dict[str, Any],
    *,
    max_candidates: int,
) -> list[dict[str, Any] | None]:
    """Rank contract-valid angles for same-position VLM fallback."""

    raw_candidates = [
        dict(candidate)
        for candidate in capture.get("candidates", [])
        if isinstance(candidate, dict)
        and isinstance(candidate.get("support_view_contract"), dict)
        and candidate["support_view_contract"].get("passed") is True
    ]
    if not raw_candidates:
        return [None]
    selected_id = str(
        (capture.get("camera_orientation_sweep") or {}).get(
            "selected_candidate_id"
        )
        or ""
    )
    raw_candidates.sort(
        key=lambda candidate: (
            str(candidate.get("candidate_id") or "") == selected_id,
            float(candidate.get("depth_consistent_surface_ratio") or 0.0),
            float(candidate.get("projected_surface_coverage") or 0.0),
            float(candidate.get("projected_area_ratio") or 0.0),
            float(candidate.get("score") or 0.0),
        ),
        reverse=True,
    )
    return raw_candidates[: max(1, int(max_candidates))]


def parent_verification_requires_camera_fallback(
    verification: dict[str, Any] | None,
) -> bool:
    """Distinguish a bad view from a later API/network pipeline failure."""

    return bool(
        isinstance(verification, dict)
        and verification.get("passed") is False
        and str(verification.get("evidence_source") or "")
        == "independent_target_support_crop_and_full_image_mllm"
        and verification.get("ground_truth_used") is not True
    )


def materialize_camera_sweep_capture(
    capture: dict[str, Any],
    candidate: dict[str, Any] | None,
    output_dir: Path,
) -> tuple[dict[str, Any], Path]:
    """Create an immutable active-capture view without moving the robot again."""

    original_capture_dir = Path(str(capture["capture_dir"])).expanduser().resolve()
    original_capture_id = str(capture["capture_id"])
    candidate_id = (
        str(candidate.get("candidate_id") or "candidate")
        if candidate is not None
        else "selected"
    )
    variant_capture_id = f"{original_capture_id}__{safe_name(candidate_id)}"
    variant_root = (
        output_dir
        / "camera_sweep_replay_captures"
        / safe_name(original_capture_id)
    )
    variant_dir = variant_root / variant_capture_id
    variant_dir.mkdir(parents=True, exist_ok=True)

    if candidate is None:
        sources = {
            "rgb.png": original_capture_dir / "rgb.png",
            "depth.png": original_capture_dir / "depth.png",
            "intrinsics.npy": original_capture_dir / "intrinsics.npy",
            "camera_pose.npy": original_capture_dir / "camera_pose.npy",
        }
        selected_quality = dict(capture.get("selected_quality") or {})
        support_contract = dict(capture.get("support_view_contract") or {})
        selected_burst_index = int(capture.get("selected_burst_index", 0))
    else:
        sources = {
            "rgb.png": Path(str(candidate["rgb_path"])).expanduser().resolve(),
            "depth.png": Path(str(candidate["depth_path"])).expanduser().resolve(),
            "intrinsics.npy": Path(
                str(candidate["intrinsics_path"])
            ).expanduser().resolve(),
            "camera_pose.npy": Path(
                str(candidate["camera_pose_path"])
            ).expanduser().resolve(),
        }
        selected_quality = {
            key: value
            for key, value in candidate.items()
            if key
            not in {
                "rgb_path",
                "depth_path",
                "intrinsics_path",
                "camera_pose_path",
                "support_view_contract",
            }
        }
        support_contract = dict(candidate["support_view_contract"])
        selected_burst_index = int(candidate.get("burst_index", 0))
    sources["base_pose.npy"] = original_capture_dir / "base_pose.npy"
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"camera sweep candidate is incomplete: {missing}"
        )
    for destination_name, source in sources.items():
        shutil.copy2(source, variant_dir / destination_name)

    variant = json.loads(json.dumps(capture))
    variant.update(
        {
            "capture_id": variant_capture_id,
            "capture_dir": str(variant_dir),
            "capture_mode": "active_arrival_highres_camera_sweep_candidate",
            "selected_burst_index": selected_burst_index,
            "selected_quality": selected_quality,
            "support_view_contract": support_contract,
            "camera_sweep_parent_capture_id": original_capture_id,
            "camera_sweep_candidate_id": candidate_id,
            "ground_truth_used": False,
        }
    )
    atomic_json(variant_dir / "capture_info.json", variant)
    return variant, variant_root


def execute_online_capture(
    args: argparse.Namespace,
    output_dir: Path,
    capture: dict[str, Any],
) -> dict[str, Any]:
    capture_id = str(capture["capture_id"])
    target = dict(capture.get("target_object") or {})
    fixture_id = str(capture.get("target_object_id") or target.get("object_id") or "")
    snapshot_dir = materialize_online_scene_graph(
        Path(args.mapping_dir).expanduser().resolve(),
        capture,
        output_dir / "online_scene_graphs" / safe_name(capture_id),
    )
    runtime_dir = output_dir / "online_runtime"
    attempts: list[dict[str, Any]] = []
    final_local_capture_dir = (
        output_dir / "local_captures" / f"online_{safe_name(capture_id)}"
    )
    selected_variant: dict[str, Any] | None = None
    replay_dir: Path | None = None
    replay_report: dict[str, Any] = {}
    result: dict[str, Any] = {}
    evidence: dict[str, Any] = {}
    sweep_candidates = camera_sweep_vlm_candidates(
        capture,
        max_candidates=args.camera_sweep_vlm_fallback_max_candidates,
    )
    for attempt_index, candidate in enumerate(sweep_candidates):
        variant, variant_root = materialize_camera_sweep_capture(
            capture,
            candidate,
            output_dir,
        )
        variant_id = str(variant["capture_id"])
        replay_dir = (
            output_dir / "online_replay_sources" / safe_name(variant_id)
        )
        local_capture_dir = (
            final_local_capture_dir
            if attempt_index == 0
            else output_dir
            / "local_captures"
            / f"online_{safe_name(variant_id)}"
        )
        try:
            if not replay_dir.exists():
                run(
                    prepare_replay_command(
                        args,
                        scene_graph_dir=snapshot_dir,
                        replay_dir=replay_dir,
                        fixture_id=fixture_id,
                        capture_id=variant_id,
                        inspection_capture_root=variant_root,
                    ),
                    log_prefix=(
                        output_dir
                        / "logs"
                        / f"online_{safe_name(variant_id)}_prepare"
                    ),
                )
            stage_replay_state(replay_dir, runtime_dir)
            replay_report = load_json(
                replay_dir / "simulation_inspection_replay.json"
            )
            run(
                local_inspection_command(
                    args,
                    runtime_dir,
                    local_capture_dir,
                    replay_report,
                    scene_graph_dir=snapshot_dir,
                ),
                log_prefix=(
                    output_dir
                    / "logs"
                    / f"online_{safe_name(variant_id)}_inspect"
                ),
            )
            status_path = runtime_dir / "fine_grained_inspection_status.json"
            result = load_json(status_path) if status_path.is_file() else {}
            evidence = validate_vlm_execution(local_capture_dir, result)
            if not evidence["passed"]:
                raise RuntimeError(
                    "online fine inspection returned without verified Qwen "
                    "artifacts: " + ", ".join(evidence["errors"])
                )
        except Exception as exc:
            verification = load_failed_parent_vlm_verification(
                local_capture_dir,
                variant,
            )
            attempts.append(
                {
                    "attempt_index": attempt_index,
                    "candidate_id": variant.get(
                        "camera_sweep_candidate_id"
                    ),
                    "variant_capture_id": variant_id,
                    "status": "failed",
                    "error": repr(exc),
                    "parent_fixture_verification": verification,
                    "ground_truth_used": False,
                }
            )
            # Retry only when a completed independent parent-VLM verdict says
            # the view is visually unusable. Network/process failures have no
            # such evidence and must not trigger uncertain duplicate calls.
            if (
                parent_verification_requires_camera_fallback(verification)
                and attempt_index + 1 < len(sweep_candidates)
            ):
                continue
            raise CameraSweepInspectionError(
                "same-position camera sweep exhausted without a verified "
                "fixture view",
                attempts=attempts,
                capture_dir=local_capture_dir,
            ) from exc
        attempts.append(
            {
                "attempt_index": attempt_index,
                "candidate_id": variant.get("camera_sweep_candidate_id"),
                "variant_capture_id": variant_id,
                "status": "completed",
                "parent_fixture_verification": evidence.get(
                    "parent_fixture_verification"
                ),
                "ground_truth_used": False,
            }
        )
        selected_variant = variant
        final_local_capture_dir = local_capture_dir
        break
    if selected_variant is None or replay_dir is None:
        raise CameraSweepInspectionError(
            "same-position camera sweep produced no executable candidate",
            attempts=attempts,
            capture_dir=final_local_capture_dir,
        )
    selected = replay_report.get("selected_observation") or {}
    navigation_command = (
        capture.get("navigation_command")
        if isinstance(capture.get("navigation_command"), dict)
        else {}
    )
    return {
        "capture_id": capture_id,
        "source_frame": int(capture.get("source_frame", -1)),
        "goal_id": str((capture.get("navigation_command") or {}).get("goal_id") or ""),
        "goal_xyt": list(navigation_command.get("goal_xyt") or []),
        "target_id": fixture_id,
        "class_name": target.get("class_name"),
        "active_capture_match": {
            "capture_id": capture_id,
            "camera_sweep_variant_capture_id": selected_variant["capture_id"],
            "camera_sweep_candidate_id": selected_variant.get(
                "camera_sweep_candidate_id"
            ),
            "online_target_object_id": fixture_id,
            "source_frame": int(capture.get("source_frame", -1)),
            "goal_id": str((capture.get("navigation_command") or {}).get("goal_id") or ""),
            "association": "capture_id_goal_bound_online_execution",
        },
        "status": "completed",
        "replay_dir": str(replay_dir),
        "selected_observation": selected,
        "capture_dir": str(final_local_capture_dir),
        "local_scene_graph_path": str(
            final_local_capture_dir
            / "local_relation_mllm/local_scene_graph.json"
        ),
        "result": result,
        "vlm_execution_evidence": evidence,
        "camera_sweep_vlm_fallback": {
            "enabled": len(sweep_candidates) > 1,
            "base_position_held_fixed": True,
            "max_candidates": int(
                args.camera_sweep_vlm_fallback_max_candidates
            ),
            "attempt_count": len(attempts),
            "selected_candidate_id": selected_variant.get(
                "camera_sweep_candidate_id"
            ),
            "attempts": attempts,
            "ground_truth_used": False,
        },
        "ground_truth_used": False,
    }


def watch_active_captures(args: argparse.Namespace) -> None:
    if not args.execute:
        raise RuntimeError("--watch-active-captures requires --execute")
    if not os.getenv("DASHSCOPE_API_KEY", "").strip():
        raise RuntimeError("DASHSCOPE_API_KEY is empty for online fine inspection")
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    capture_root = Path(args.inspection_capture_root).expanduser().resolve()
    stop_path = Path(args.watch_stop_path).expanduser().resolve()
    done_path = Path(args.watch_done_file).expanduser().resolve()
    lock_path = output_dir / "online_fine_inspection.lock"
    state_path = output_dir / "online_fine_inspection_state.json"
    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another online fine-inspection worker already owns this run") from exc
        if state_path.is_file():
            state = load_json(state_path)
        else:
            state = {
                "schema_version": "dream/online_fine_inspection_state/v1",
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "status": "watching",
                "records": {},
                "ground_truth_used": False,
            }
        records = state.setdefault("records", {})
        if not isinstance(records, dict):
            raise RuntimeError("online fine-inspection ledger has invalid records")
        if getattr(args, "retry_failed", False):
            retry_history = state.setdefault("retry_history", {})
            if not isinstance(retry_history, dict):
                raise RuntimeError("online fine-inspection ledger has invalid retry_history")
            for capture_id, record in list(records.items()):
                if not isinstance(record, dict) or record.get("status") != "failed":
                    continue
                retry_history.setdefault(capture_id, []).append(
                    {
                        **record,
                        "retry_requested_at": datetime.now()
                        .astimezone()
                        .isoformat(timespec="seconds"),
                    }
                )
                del records[capture_id]
        # A claimed record is deliberately not retried automatically: the
        # preceding process may already have consumed API tokens before dying.
        for record in records.values():
            if isinstance(record, dict) and record.get("status") == "claimed":
                record["status"] = "interrupted_after_claim"
                record["retry_policy"] = "manual_only_to_avoid_duplicate_api_call"
        write_online_state(output_dir, state)
        # Rebuild the handoff from the authoritative completed ledger on every
        # start.  This also repairs a handoff left behind by an interrupted old
        # worker without issuing any new API request.
        publish_online_fine_tracks(output_dir, records)
        try:
            while True:
                captures = committed_active_capture_infos(
                    capture_root,
                    split_names(args.fixture_classes),
                    min_width=args.min_capture_width,
                    min_height=args.min_capture_height,
                    require_support_view_contract=args.require_support_view_contract,
                )
                attempted = sum(
                    isinstance(record, dict)
                    and record.get("status")
                    in {"claimed", "completed", "failed", "interrupted_after_claim"}
                    for record in records.values()
                )
                for capture in captures:
                    capture_id = str(capture["capture_id"])
                    if capture_id in records:
                        continue
                    if args.max_targets > 0 and attempted >= args.max_targets:
                        break
                    records[capture_id] = {
                        "capture_id": capture_id,
                        "source_frame": int(capture.get("source_frame", -1)),
                        "target_id": capture.get("target_object_id"),
                        "goal_id": str(
                            (capture.get("navigation_command") or {}).get("goal_id") or ""
                        ),
                        "goal_xyt": list(
                            (capture.get("navigation_command") or {}).get("goal_xyt")
                            or []
                        ),
                        "class_name": (capture.get("target_object") or {}).get("class_name"),
                        "status": "claimed",
                        "claimed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                        "ground_truth_used": False,
                    }
                    attempted += 1
                    write_online_state(output_dir, state)
                    # Publish the claimed state before entering the API call so
                    # a future retry consumer can distinguish in-flight work
                    # from the latest terminal failure for this parent.
                    publish_online_fine_tracks(output_dir, records)
                    try:
                        records[capture_id] = execute_online_capture(
                            args, output_dir, capture
                        )
                    except Exception as exc:
                        local_capture_dir = (
                            exc.capture_dir
                            if isinstance(exc, CameraSweepInspectionError)
                            else output_dir
                            / "local_captures"
                            / f"online_{safe_name(capture_id)}"
                        )
                        parent_verification = load_failed_parent_vlm_verification(
                            local_capture_dir,
                            capture,
                        )
                        records[capture_id].update(
                            {
                                "status": "failed",
                                "error": repr(exc),
                                "capture_dir": str(local_capture_dir),
                                "support_view_contract": dict(
                                    capture.get("support_view_contract") or {}
                                ),
                                "failed_at": datetime.now()
                                .astimezone()
                                .isoformat(timespec="seconds"),
                            }
                        )
                        if isinstance(exc, CameraSweepInspectionError):
                            records[capture_id][
                                "camera_sweep_vlm_fallback"
                            ] = {
                                "enabled": True,
                                "base_position_held_fixed": True,
                                "attempt_count": len(exc.attempts),
                                "attempts": exc.attempts,
                                "ground_truth_used": False,
                            }
                        if parent_verification is not None:
                            records[capture_id][
                                "parent_fixture_verification"
                            ] = parent_verification
                        write_online_state(output_dir, state)
                        publish_online_fine_tracks(output_dir, records)
                        if not args.continue_on_error:
                            raise
                    else:
                        write_online_state(output_dir, state)
                        publish_online_fine_tracks(output_dir, records)
                if stop_path.is_file():
                    # The producer writes the stop marker only after atomically
                    # committing its final index.  The scan above may still be
                    # stale, though: an API call can take long enough for a new
                    # capture to be committed between that scan and this check.
                    # Re-read the final index before declaring the queue drained.
                    final_captures = committed_active_capture_infos(
                        capture_root,
                        split_names(args.fixture_classes),
                        min_width=args.min_capture_width,
                        min_height=args.min_capture_height,
                        require_support_view_contract=args.require_support_view_contract,
                    )
                    unclaimed_final_captures = [
                        capture
                        for capture in final_captures
                        if str(capture["capture_id"]) not in records
                    ]
                    target_budget_exhausted = bool(
                        args.max_targets > 0 and attempted >= args.max_targets
                    )
                    if not unclaimed_final_captures or target_budget_exhausted:
                        break
                    continue
                time.sleep(max(0.1, float(args.watch_poll_sec)))
            state["status"] = "drained"
            state["completed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
            write_online_state(output_dir, state)
            publish_online_fine_tracks(output_dir, records)
            atomic_json(
                done_path,
                {
                    "schema_version": "dream/online_fine_inspection_done/v1",
                    "status": "drained",
                    "summary_path": str(output_dir / "simulated_fine_inspection_summary.json"),
                    "ground_truth_used": False,
                },
            )
        except Exception:
            state["status"] = "worker_failed"
            state["failed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
            write_online_state(output_dir, state)
            atomic_json(
                done_path,
                {
                    "schema_version": "dream/online_fine_inspection_done/v1",
                    "status": "worker_failed",
                    "ground_truth_used": False,
                },
            )
            raise


def reconcile_online_results(args: argparse.Namespace) -> None:
    """Attach online VLM results to the finalized coarse graph without API calls."""

    mapping_dir = Path(args.mapping_dir).expanduser().resolve()
    scene_graph_dir = Path(args.scene_graph_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    state_path = output_dir / "online_fine_inspection_state.json"
    state = load_json(state_path) if state_path.is_file() else {"records": {}}
    online_records = state.get("records") if isinstance(state.get("records"), dict) else {}
    online_record_values = [
        record for record in online_records.values() if isinstance(record, dict)
    ]
    capture_attempts_completed = sum(
        record.get("status") == "completed" for record in online_record_values
    )
    capture_attempts_failed = sum(
        record.get("status") == "failed" for record in online_record_values
    )
    capture_attempts_interrupted = sum(
        record.get("status") in {"claimed", "interrupted_after_claim"}
        for record in online_record_values
    )
    parent_outcomes = online_parent_outcomes(online_record_values)
    try:
        mapping_summary = load_json(mapping_dir / "run_summary.json")
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        mapping_summary = {}
    explicitly_rejected_parent_ids = {
        str(value)
        for value in (
            (mapping_summary or {}).get("rejected_false_fixture_ids") or []
        )
        if str(value).strip()
    }
    parent_ids = set(parent_outcomes["parent_ids"])
    completed_parent_ids = set(parent_outcomes["completed_parent_ids"])
    explicitly_rejected_parent_ids &= parent_ids - completed_parent_ids
    failed_parent_ids = (
        set(parent_outcomes["failed_parent_ids"])
        - explicitly_rejected_parent_ids
    )
    in_progress_parent_ids = (
        set(parent_outcomes["in_progress_parent_ids"])
        - completed_parent_ids
        - explicitly_rejected_parent_ids
    )
    pending_parent_ids = (
        set(parent_outcomes["pending_parent_ids"])
        - completed_parent_ids
        - explicitly_rejected_parent_ids
    )
    online_parent_targets_attempted = len(parent_ids)
    online_parent_targets_completed = len(completed_parent_ids)
    online_parent_targets_failed = len(failed_parent_ids)
    online_parent_targets_in_progress = len(in_progress_parent_ids)
    online_parent_targets_pending = len(pending_parent_ids)
    # Preserve the legacy online_targets_* attempt counters for downstream
    # audit consumers; the unambiguous parent-level counters below drive
    # completion status.
    online_targets_attempted = len(online_record_values)
    online_targets_completed = capture_attempts_completed
    online_targets_failed = capture_attempts_failed
    online_targets_interrupted = capture_attempts_interrupted
    online_targets_pending = (
        online_targets_attempted
        - online_targets_completed
        - online_targets_failed
        - online_targets_interrupted
    )
    completed_by_capture = {
        str(capture_id): record
        for capture_id, record in online_records.items()
        if isinstance(record, dict) and record.get("status") == "completed"
    }
    fixture_classes = split_names(args.fixture_classes)
    fixtures = fixture_records(scene_graph_dir, fixture_classes)
    captures = active_capture_records(
        Path(args.inspection_capture_root).expanduser().resolve(),
        fixture_classes,
        min_width=args.min_capture_width,
        min_height=args.min_capture_height,
        require_support_view_contract=args.require_support_view_contract,
    )
    matched, _unmatched = match_fixtures_to_active_captures(
        fixtures,
        captures,
        max_center_distance_m=args.capture_match_max_center_distance_m,
        min_bbox_overlap_ratio=args.capture_match_min_bbox_overlap_ratio,
    )
    if args.max_targets > 0:
        matched = matched[: args.max_targets]
    reconciled: list[dict[str, Any]] = []
    for index, fixture in enumerate(matched, start=1):
        fixture_id = str(fixture.get("object_id") or f"fixture_{index}")
        active_match = fixture.get("_active_capture_match") or {}
        capture_id = str(active_match.get("capture_id") or "")
        online_record = completed_by_capture.get(capture_id)
        if online_record is None:
            continue
        source_local_graph = Path(str(online_record.get("local_scene_graph_path") or ""))
        record: dict[str, Any] = {
            "target_id": fixture_id,
            "class_name": fixture.get("class_name"),
            "active_capture_match": active_match,
        }
        try:
            if not source_local_graph.is_file():
                raise FileNotFoundError(source_local_graph)
            replay_dir = output_dir / "reconciled_replay_sources" / f"{index:03d}_{safe_name(fixture_id)}"
            if not replay_dir.exists():
                run(
                    prepare_replay_command(
                        args,
                        scene_graph_dir=scene_graph_dir,
                        replay_dir=replay_dir,
                        fixture_id=fixture_id,
                        capture_id=capture_id,
                    ),
                    log_prefix=output_dir / "logs" / f"{index:03d}_reconcile_prepare",
                )
            stage_replay_state(replay_dir, output_dir)
            replay_report = load_json(replay_dir / "simulation_inspection_replay.json")
            local_capture_dir = Path(str(online_record.get("capture_dir") or "")).resolve()
            run(
                local_inspection_command(
                    args,
                    output_dir,
                    local_capture_dir,
                    replay_report,
                    scene_graph_dir=scene_graph_dir,
                    local_scene_graph_json=source_local_graph,
                ),
                log_prefix=output_dir / "logs" / f"{index:03d}_reconcile_merge",
            )
            result = load_json(output_dir / "fine_grained_inspection_status.json")
            evidence = validate_vlm_execution(local_capture_dir, online_record.get("result") or {})
            if not evidence["passed"]:
                raise RuntimeError(
                    "stored online result lost its VLM evidence: " + ", ".join(evidence["errors"])
                )
            audit_dir = publish_inspection_audit(
                scene_graph_dir=scene_graph_dir,
                index=index,
                fixture_id=fixture_id,
                replay_dir=replay_dir,
                capture_dir=local_capture_dir,
            )
            record.update(
                {
                    "capture_id": capture_id,
                    "status": "completed",
                    "replay_dir": str(replay_dir),
                    "selected_observation": replay_report.get("selected_observation"),
                    "capture_dir": str(local_capture_dir),
                    "inspection_audit_dir": str(audit_dir),
                    "result": result,
                    "vlm_execution_evidence": evidence,
                    "execution_reused": True,
                    "api_calls_during_reconciliation": 0,
                    "ground_truth_used": False,
                }
            )
        except Exception as exc:
            record.update({"status": "failed", "error": repr(exc)})
            reconciled.append(record)
            if not args.continue_on_error:
                raise
            continue
        reconciled.append(record)
    reconciled_completed = sum(item.get("status") == "completed" for item in reconciled)
    reconciled_failed = sum(item.get("status") == "failed" for item in reconciled)
    unresolved_parent_ids = (
        parent_ids
        - completed_parent_ids
        - explicitly_rejected_parent_ids
    )
    has_online_failure = bool(unresolved_parent_ids or reconciled_failed)
    if has_online_failure:
        reconciliation_status = (
            "partial_failure"
            if completed_parent_ids or explicitly_rejected_parent_ids
            else "failed"
        )
    elif parent_ids and reconciled_failed == 0:
        reconciliation_status = "completed"
    else:
        reconciliation_status = "partial_or_empty"
    summary = {
        "schema_version": "dream/simulated_fine_inspection/v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": "online_execute_reconciled",
        "status": reconciliation_status,
        "selection_source": "online_active_capture_then_final_geometry_reassociation",
        "ground_truth_used": False,
        "predicted_fixture_count": len(fixtures),
        "matched_active_capture_count": len(matched),
        "matching_protocol": {
            "max_center_distance_m": args.capture_match_max_center_distance_m,
            "min_bbox_overlap_ratio": args.capture_match_min_bbox_overlap_ratio,
            "capture_to_fixture_one_to_one": True,
            "fixture_to_capture_policy": (
                "one_best_capture_per_online_track_with_algorithmic_"
                "duplicate_lineage_preserved"
            ),
        },
        "targets_requested": online_parent_targets_attempted,
        "targets_completed": reconciled_completed,
        "targets_prepared": 0,
        "targets_failed": (
            online_parent_targets_failed
            + online_parent_targets_in_progress
            + reconciled_failed
        ),
        "targets_resolved": len(
            completed_parent_ids | explicitly_rejected_parent_ids
        ),
        "explicitly_rejected_false_parent_ids": sorted(
            explicitly_rejected_parent_ids
        ),
        "targets_with_active_1080p_capture": sum(item.get("status") == "completed" for item in reconciled),
        "targets_with_verified_vlm_execution": sum(
            bool((item.get("vlm_execution_evidence") or {}).get("passed"))
            for item in reconciled
        ),
        "online_api_execution_count": len(completed_by_capture),
        "online_targets_attempted": online_targets_attempted,
        "online_targets_completed": online_targets_completed,
        "online_targets_failed": online_targets_failed,
        "online_targets_interrupted": online_targets_interrupted,
        "online_targets_pending": online_targets_pending,
        "online_parent_targets_attempted": online_parent_targets_attempted,
        "online_parent_targets_completed": online_parent_targets_completed,
        "online_parent_targets_failed": online_parent_targets_failed,
        "online_parent_targets_in_progress": (
            online_parent_targets_in_progress
        ),
        "online_parent_targets_pending": online_parent_targets_pending,
        "capture_attempt_count": len(online_record_values),
        "capture_attempts_completed": capture_attempts_completed,
        "capture_attempts_failed": capture_attempts_failed,
        "capture_attempts_interrupted": capture_attempts_interrupted,
        "reconciliation_api_call_count": 0,
        "cumulative_total_scene_graph": str(output_dir / "total_scene_graph_latest.json"),
        "records": reconciled,
    }
    atomic_json(output_dir / "simulated_fine_inspection_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping-dir", required=True)
    parser.add_argument("--scene-graph-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--inspection-capture-root", default="")
    parser.add_argument("--require-active-capture", action="store_true")
    parser.add_argument("--capture-match-max-center-distance-m", type=float, default=1.0)
    parser.add_argument("--capture-match-min-bbox-overlap-ratio", type=float, default=0.25)
    parser.add_argument("--min-capture-width", type=int, default=1920)
    parser.add_argument("--min-capture-height", type=int, default=1080)
    parser.add_argument("--require-support-view-contract", action="store_true")
    parser.add_argument("--fixture-classes", required=True)
    parser.add_argument("--max-targets", type=int, default=0, help="0 processes every predicted fixture.")
    parser.add_argument("--execute", action="store_true", help="Run Qwen + GroundingDINO + SAM2 after preparing replays.")
    parser.add_argument(
        "--watch-active-captures",
        action="store_true",
        help="Execute each committed arrival capture while mapping is still running.",
    )
    parser.add_argument("--watch-stop-path", default="")
    parser.add_argument("--watch-done-file", default="")
    parser.add_argument("--watch-poll-sec", type=float, default=0.5)
    parser.add_argument(
        "--camera-sweep-vlm-fallback-max-candidates",
        type=int,
        default=3,
        help=(
            "Maximum contract-valid camera angles tried at one reached base "
            "pose when independent parent VLM verification reports an "
            "occluded or unrecognizable view."
        ),
    )
    parser.add_argument(
        "--reconcile-online-results",
        action="store_true",
        help="Merge stored online local graphs into the finalized coarse graph without another API call.",
    )
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help=(
            "Explicitly retry failed online capture records while preserving their "
            "previous ledger entries under retry_history."
        ),
    )
    parser.add_argument("--dovsg-root", default=str(ROOT.parent / "dovsg/DovSG"))
    parser.add_argument("--local-classes", default=str(ROOT / "configs/scene_graph/july_demo_fine_grained_classes.txt"))
    parser.add_argument("--local-taxonomy", default=str(ROOT / "configs/scene_graph/july_demo_keyword_taxonomy.yaml"))
    parser.add_argument("--inventory-model", default="qwen3-vl-flash")
    parser.add_argument("--crop-model", default="qwen3-vl-flash")
    parser.add_argument("--base-url", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--inventory-review-passes", type=int, default=1)
    parser.add_argument("--box-threshold", type=float, default=0.18)
    parser.add_argument("--text-threshold", type=float, default=0.18)
    parser.add_argument("--local-min-confidence", type=float, default=0.12)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.watch_active_captures:
        if not args.inspection_capture_root or not args.watch_stop_path or not args.watch_done_file:
            raise RuntimeError(
                "--watch-active-captures requires --inspection-capture-root, "
                "--watch-stop-path and --watch-done-file"
            )
        watch_active_captures(args)
        return
    if args.reconcile_online_results:
        if args.execute:
            raise RuntimeError("online reconciliation must not use --execute")
        if not args.inspection_capture_root:
            raise RuntimeError("--reconcile-online-results requires --inspection-capture-root")
        reconcile_online_results(args)
        return
    mapping_dir = Path(args.mapping_dir).expanduser().resolve()
    scene_graph_dir = Path(args.scene_graph_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    fixture_classes = split_names(args.fixture_classes)
    fixtures = fixture_records(scene_graph_dir, fixture_classes)
    predicted_fixture_count = len(fixtures)
    matched_active_capture_count = 0
    if args.inspection_capture_root:
        captures = active_capture_records(
            Path(args.inspection_capture_root).expanduser().resolve(),
            fixture_classes,
            min_width=args.min_capture_width,
            min_height=args.min_capture_height,
            require_support_view_contract=args.require_support_view_contract,
        )
        matched, unmatched = match_fixtures_to_active_captures(
            fixtures,
            captures,
            max_center_distance_m=args.capture_match_max_center_distance_m,
            min_bbox_overlap_ratio=args.capture_match_min_bbox_overlap_ratio,
        )
        matched_active_capture_count = len(matched)
        fixtures = matched if args.require_active_capture else matched + unmatched
    if args.max_targets > 0:
        fixtures = fixtures[: args.max_targets]
    if not fixtures:
        output_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "schema_version": "dream/simulated_fine_inspection/v1",
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "mode": "execute" if args.execute else "prepare_only",
            "selection_source": "active_arrival_highres_capture_required",
            "ground_truth_used": False,
            "status": (
                "no_matching_active_capture"
                if predicted_fixture_count and args.require_active_capture
                else "no_predicted_fixture"
            ),
            "predicted_fixture_count": predicted_fixture_count,
            "matched_active_capture_count": matched_active_capture_count,
            "matching_protocol": {
                "max_center_distance_m": args.capture_match_max_center_distance_m,
                "min_bbox_overlap_ratio": args.capture_match_min_bbox_overlap_ratio,
                "capture_to_fixture_one_to_one": True,
                "fixture_to_capture_policy": (
                    "one_best_capture_per_online_track_with_algorithmic_"
                    "duplicate_lineage_preserved"
                ),
            },
            "targets_requested": 0,
            "targets_completed": 0,
            "targets_prepared": 0,
            "targets_failed": 0,
            "records": [],
        }
        (output_dir / "simulated_fine_inspection_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    if output_dir.exists() and any(output_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"output directory is not empty; use --resume: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.execute and not os.getenv("DASHSCOPE_API_KEY", "").strip():
        raise RuntimeError("DASHSCOPE_API_KEY is empty; omit --execute to prepare replay inputs only")

    records: list[dict[str, Any]] = []
    for index, fixture in enumerate(fixtures, start=1):
        fixture_id = str(fixture.get("object_id") or f"fixture_{index}")
        replay_dir = output_dir / "replay_sources" / f"{index:03d}_{safe_name(fixture_id)}"
        capture_dir = output_dir / "local_captures" / f"{index:03d}_{safe_name(fixture_id)}"
        if args.resume and (capture_dir / "total_scene_graph/total_scene_graph.json").is_file():
            result = {
                "state": "inspection_completed",
                "target_object_id": fixture_id,
                "resumed_from_target_artifacts": True,
            }
            evidence = validate_vlm_execution(capture_dir, result)
            if evidence["passed"]:
                replay_report_path = replay_dir / "simulation_inspection_replay.json"
                replay_report = load_json(replay_report_path) if replay_report_path.is_file() else {}
                records.append(
                    {
                        "target_id": fixture_id,
                        "class_name": fixture.get("class_name"),
                        "active_capture_match": fixture.get("_active_capture_match"),
                        "status": "already_completed",
                        "replay_dir": str(replay_dir),
                        "selected_observation": replay_report.get("selected_observation"),
                        "capture_dir": str(capture_dir),
                        "result": result,
                        "vlm_execution_evidence": evidence,
                    }
                )
                continue
        prepare_command = [
            sys.executable,
            str(ROOT / "tools/prepare_simulated_inspection_replay.py"),
            "--mapping-dir",
            str(mapping_dir),
            "--scene-graph-dir",
            str(scene_graph_dir),
            "--output-dir",
            str(replay_dir),
            "--target-id",
            fixture_id,
        ]
        if args.inspection_capture_root:
            prepare_command.extend(
                [
                    "--inspection-capture-root",
                    str(Path(args.inspection_capture_root).expanduser().resolve()),
                    "--capture-match-max-center-distance-m",
                    str(args.capture_match_max_center_distance_m),
                    "--capture-match-min-bbox-overlap-ratio",
                    str(args.capture_match_min_bbox_overlap_ratio),
                    "--min-capture-width",
                    str(args.min_capture_width),
                    "--min-capture-height",
                    str(args.min_capture_height),
                ]
            )
            capture_id = str((fixture.get("_active_capture_match") or {}).get("capture_id") or "")
            if capture_id:
                prepare_command.extend(["--capture-id", capture_id])
        if args.require_active_capture:
            prepare_command.append("--require-active-capture")
        if args.require_support_view_contract:
            prepare_command.append("--require-support-view-contract")
        record: dict[str, Any] = {
            "target_id": fixture_id,
            "class_name": fixture.get("class_name"),
            "active_capture_match": fixture.get("_active_capture_match"),
        }
        try:
            if not replay_dir.exists():
                run(prepare_command, log_prefix=output_dir / "logs" / f"{index:03d}_prepare")
            stage_replay_state(replay_dir, output_dir)
            replay_report = load_json(replay_dir / "simulation_inspection_replay.json")
            record.update(
                {
                    "status": "replay_prepared",
                    "replay_dir": str(replay_dir),
                    "selected_observation": replay_report.get("selected_observation"),
                    "ground_truth_used": False,
                }
            )
            if args.execute:
                run(
                    local_inspection_command(args, output_dir, capture_dir, replay_report),
                    log_prefix=output_dir / "logs" / f"{index:03d}_inspect",
                )
                status_path = output_dir / "fine_grained_inspection_status.json"
                result = load_json(status_path) if status_path.is_file() else {}
                evidence = validate_vlm_execution(capture_dir, result)
                if not evidence["passed"]:
                    raise RuntimeError(
                        "fine inspection process returned success without verified Qwen artifacts: "
                        + ", ".join(evidence["errors"])
                    )
                audit_dir = publish_inspection_audit(
                    scene_graph_dir=scene_graph_dir,
                    index=index,
                    fixture_id=fixture_id,
                    replay_dir=replay_dir,
                    capture_dir=capture_dir,
                )
                record.update(
                    {
                        "status": "completed",
                        "capture_dir": str(capture_dir),
                        "inspection_audit_dir": str(audit_dir),
                        "result": result,
                        "vlm_execution_evidence": evidence,
                    }
                )
        except Exception as exc:
            record.update({"status": "failed", "error": repr(exc)})
            records.append(record)
            if not args.continue_on_error:
                raise
            continue
        records.append(record)

    summary = {
        "schema_version": "dream/simulated_fine_inspection/v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "mode": "execute" if args.execute else "prepare_only",
        "selection_source": (
            "active_arrival_highres_capture_required"
            if args.require_active_capture
            else "active_capture_with_historical_fallback"
        ),
        "ground_truth_used": False,
        "predicted_fixture_count": predicted_fixture_count,
        "matched_active_capture_count": matched_active_capture_count,
        "matching_protocol": {
            "max_center_distance_m": args.capture_match_max_center_distance_m,
            "min_bbox_overlap_ratio": args.capture_match_min_bbox_overlap_ratio,
            "capture_to_fixture_one_to_one": True,
            "fixture_to_capture_policy": (
                "one_best_capture_per_online_track_with_algorithmic_"
                "duplicate_lineage_preserved"
            ),
        },
        "targets_requested": len(fixtures),
        "targets_completed": sum(item.get("status") in {"completed", "already_completed"} for item in records),
        "targets_prepared": sum(item.get("status") == "replay_prepared" for item in records),
        "targets_failed": sum(item.get("status") == "failed" for item in records),
        "targets_with_active_1080p_capture": sum(
            (item.get("selected_observation") or {}).get("selection_source")
            == "active_arrival_highres_capture"
            for item in records
        ),
        "targets_with_verified_vlm_execution": sum(
            bool((item.get("vlm_execution_evidence") or {}).get("passed"))
            for item in records
        ),
        "cumulative_total_scene_graph": str(output_dir / "total_scene_graph_latest.json"),
        "cumulative_visualization_3d": str(output_dir / "total_scene_graph/total_scene_graph_3d.html"),
        "records": records,
    }
    (output_dir / "simulated_fine_inspection_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
