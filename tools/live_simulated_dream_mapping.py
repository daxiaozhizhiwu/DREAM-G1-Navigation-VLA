#!/usr/bin/env python3
"""Incrementally build a DREAM semantic map from a live simulation capture dir.

This script is designed to run in the `dream` conda environment while
tools/export_omnigibson_scene_for_dream.py runs in the `isaacsim51`
environment. The simulator writes one marker json per completed frame; this
process waits for those markers and feeds the RGB-D frame into SparseVoxelMap
immediately.
"""

from __future__ import annotations

import argparse
import copy
import html
import json
import os
import re
import signal
import socket
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from sklearn.cluster import DBSCAN

from run_office_service_side_mapping import (
    localize_queries,
    make_voxel_map,
    parse_queries,
    read_depth_meters,
    read_rgb,
    resize_depth_to_rgb,
    resize_rgbd_and_k,
    write_ply,
)
from dream.simulation.pose_protocol import PoseProtocol
from dream.simulation.rgbd_frame_guard import evaluate_stale_rgbd_frame
from dream.navigation.frontier_policy import (
    FrontierPolicyConfig,
    recommend_frontier_goal,
    recommend_inspection_goal,
)
from dream.navigation.executor_projection import (
    projection_context_metadata,
    write_projection_context,
)
from dream.navigation.lidar_occupancy import (
    SparseLidarOccupancy,
    lidar_navigation_readiness,
)
from dream.navigation.viewpoint import (
    CameraModel,
    parse_inspection_support_focus_classes,
    parse_inspection_support_focus_height_offsets,
)
from dream.simulation.inspection_capture import (
    active_inspection_execution_evidence,
    active_inspection_execution_state,
    parse_class_projected_area_ratios,
    resolve_active_inspection_failure_reason,
    resolve_projected_area_threshold,
)
from dream.paper_baselines.vlfm_client import BLIP2ITMClient
from dream.scene_graph.instance_extractor import (
    bbox_iou_3d,
    canonical_class_name,
    estimate_horizontal_support_surface_z,
    horizontal_slab_geometry_evidence,
    horizontal_slab_minimum_points,
    split_cluster_indices_by_horizontal_gaps,
)
from dream.scene_graph.online_fixture_verifier import (
    OnlineFixtureVerificationConfig,
    OnlineFixtureVerifierRuntime,
    authoritative_online_fixture_candidates,
    build_online_fixture_client,
)
from dream.scene_graph.online_memory import (
    OnlineMemoryConfig,
    memory_candidates,
    observable_track_ids,
    online_memory_summary,
    update_online_memory,
)

OPENCV_WINDOW_NAME = "DREAM live mapping"
STOP_SIGNAL: dict[str, Any] = {"requested": False, "name": None}


class GracefulStopRequested(RuntimeError):
    pass


def resolve_runtime_device(requested_device: str | None) -> str:
    """Resolve a torch device without downgrading an explicit CUDA request."""

    requested = str(requested_device or "").strip()
    if not requested:
        return "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was explicitly requested for DREAM mapping, but "
            "torch.cuda.is_available() is false; refusing to fall back to CPU"
        )
    return str(device)


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def append_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def latest_inspection_capture_contract(
    index_path: Path | None,
    target_id: str,
    *,
    goal_id: str = "",
    minimum_source_frame: int = -1,
) -> dict[str, Any] | None:
    if index_path is None or not index_path.is_file():
        return None
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    captures = payload.get("captures") if isinstance(payload, dict) else None
    for capture in reversed(captures or []):
        if str(capture.get("target_object_id") or "") != str(target_id):
            continue
        if int(capture.get("source_frame", -1)) < int(minimum_source_frame):
            continue
        capture_goal_id = str((capture.get("navigation_command") or {}).get("goal_id") or "")
        if goal_id and capture_goal_id != str(goal_id):
            continue
        return {
            **dict(capture.get("support_view_contract") or {}),
            "capture_id": capture.get("capture_id"),
            "source_frame": capture.get("source_frame"),
            "goal_id": capture_goal_id,
        }
    return None


def load_online_fine_tracks(path: Path | None) -> list[dict[str, Any]]:
    """Load an atomic, algorithm-only fine-inspection handoff.

    The online executor writes this file only after Qwen and the local relation
    pipeline have produced auditable artifacts.  A partially written or
    malformed handoff is ignored, so mapping and navigation never block on the
    optional fine-grained worker.
    """

    if path is None or not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return []
    if not isinstance(payload, dict) or payload.get("ground_truth_used") is not False:
        return []
    tracks = payload.get("tracks")
    if not isinstance(tracks, list):
        return []
    return [dict(item) for item in tracks if isinstance(item, dict)]


def load_online_fine_completed_parent_ids(path: Path | None) -> set[str]:
    if path is None or not path.is_file():
        return set()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return set()
    if not isinstance(payload, dict) or payload.get("ground_truth_used") is not False:
        return set()
    values = payload.get("completed_parent_ids")
    if not isinstance(values, list):
        return set()
    return {str(value) for value in values if str(value).strip()}


def load_online_fine_parent_feedback(path: Path | None) -> dict[str, Any]:
    """Read one coherent, algorithm-only parent-status handoff snapshot."""

    empty = {
        "completed_parent_ids": set(),
        "failed_parent_ids": set(),
        "failed_parent_evidence": [],
        "in_progress_parent_ids": set(),
    }
    if path is None or not path.is_file():
        return empty
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return empty
    if not isinstance(payload, dict) or payload.get("ground_truth_used") is not False:
        return empty

    def ids_from(key: str) -> set[str]:
        values = payload.get(key)
        if not isinstance(values, list):
            return set()
        return {str(value) for value in values if str(value).strip()}

    evidence = [
        dict(item)
        for item in (payload.get("failed_parent_evidence") or [])
        if isinstance(item, dict)
    ]
    failed_parent_ids = ids_from("failed_parent_ids")
    if not failed_parent_ids:
        # Backward-compatible fallback for the first handoff payload that
        # carried evidence but did not yet carry the redundant ID index.
        failed_parent_ids = {
            str(item.get("target_id"))
            for item in evidence
            if item.get("target_id")
            and str(item.get("status") or "")
            in {"failed", "interrupted_after_claim"}
        }
    return {
        "completed_parent_ids": ids_from("completed_parent_ids"),
        "failed_parent_ids": failed_parent_ids,
        "failed_parent_evidence": evidence,
        "in_progress_parent_ids": ids_from("in_progress_parent_ids"),
    }


def load_online_fine_handoff_snapshot(path: Path | None) -> dict[str, Any]:
    """Read tracks and parent states from one atomic handoff generation."""

    empty = {
        "tracks": [],
        "completed_parent_ids": set(),
        "failed_parent_ids": set(),
        "failed_parent_evidence": [],
        "in_progress_parent_ids": set(),
    }
    if path is None or not path.is_file():
        return empty
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return empty
    if not isinstance(payload, dict) or payload.get("ground_truth_used") is not False:
        return empty

    def ids_from(key: str) -> set[str]:
        values = payload.get(key)
        if not isinstance(values, list):
            return set()
        return {str(value) for value in values if str(value).strip()}

    evidence = [
        dict(item)
        for item in (payload.get("failed_parent_evidence") or [])
        if isinstance(item, dict)
    ]
    failed_parent_ids = ids_from("failed_parent_ids")
    if not failed_parent_ids:
        failed_parent_ids = {
            str(item.get("target_id"))
            for item in evidence
            if item.get("target_id")
            and str(item.get("status") or "")
            in {"failed", "interrupted_after_claim"}
        }
    return {
        "tracks": [
            dict(item)
            for item in (payload.get("tracks") or [])
            if isinstance(item, dict)
        ],
        "completed_parent_ids": ids_from("completed_parent_ids"),
        "failed_parent_ids": failed_parent_ids,
        "failed_parent_evidence": evidence,
        "in_progress_parent_ids": ids_from("in_progress_parent_ids"),
    }


def load_algorithmic_inspection_captures(index_path: Path | None) -> list[dict[str, Any]]:
    """Load committed capture metadata while explicitly rejecting GT payloads."""

    if index_path is None or not index_path.is_file():
        return []
    try:
        payload = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return []
    if not isinstance(payload, dict) or payload.get("ground_truth_used") is not False:
        return []
    captures = payload.get("captures")
    if not isinstance(captures, list):
        return []
    return [
        dict(item)
        for item in captures
        if isinstance(item, dict) and item.get("ground_truth_used") is False
    ]


def online_fine_failure_identity(evidence: dict[str, Any]) -> str:
    """Return a stable idempotency key for one terminal worker result."""

    capture_id = str(evidence.get("capture_id") or "").strip()
    if capture_id:
        return f"capture:{capture_id}"
    try:
        source_frame = int(evidence.get("source_frame", -1))
    except (TypeError, ValueError):
        source_frame = -1
    return "failure:{target}:{goal}:{frame}:{status}".format(
        target=str(evidence.get("target_id") or ""),
        goal=str(evidence.get("goal_id") or ""),
        frame=source_frame,
        status=str(evidence.get("status") or ""),
    )


_FIXTURE_REJECTION_LABEL_ALIASES = {
    "bed frame": "bed",
    "bedframe": "bed",
    "bedstead": "bed",
    "bedside table": "nightstand",
    "night stand": "nightstand",
    "book shelf": "shelf",
    "bookshelf": "shelf",
    "bookcase": "shelf",
    "refrigerator": "fridge",
}

# Only a correction to another large parent fixture may close a coarse fixture
# as a VLM false positive. Fine objects often occlude their support in a tight
# inspection crop and must never become alternate-parent evidence.
_FIXTURE_REJECTION_PARENT_CLASSES = frozenset(
    {
        "bed",
        "bench",
        "cabinet",
        "chair",
        "counter",
        "countertop",
        "couch",
        "desk",
        "dresser",
        "fridge",
        "nightstand",
        "shelf",
        "sofa",
        "stand",
        "table",
        "vanity",
        "wardrobe",
    }
)


def normalize_fixture_rejection_label(value: Any) -> str:
    normalized = " ".join(
        re.sub(r"[^a-z0-9]+", " ", str(value or "").strip().lower()).split()
    )
    return _FIXTURE_REJECTION_LABEL_ALIASES.get(normalized, normalized)


def evaluate_vlm_false_fixture_rejections(
    failed_parent_evidence: list[dict[str, Any]],
    *,
    existing_rejected_ids: set[str] | list[str] | tuple[str, ...] = (),
    completed_parent_ids: set[str] | list[str] | tuple[str, ...] = (),
    minimum_confidence: float = 0.90,
    minimum_distinct_viewpoints: int = 2,
) -> dict[str, Any]:
    """Require two independent, consistent VLM views before rejecting a fixture."""

    existing = {
        str(value).strip() for value in existing_rejected_ids if str(value).strip()
    }
    completed = {
        str(value).strip() for value in completed_parent_ids if str(value).strip()
    }
    qualified_by_target: dict[str, list[dict[str, Any]]] = {}
    for evidence in failed_parent_evidence:
        if not isinstance(evidence, dict) or evidence.get("ground_truth_used") is not False:
            continue
        target_id = str(evidence.get("target_id") or "").strip()
        capture_id = str(evidence.get("capture_id") or "").strip()
        support_contract = evidence.get("support_view_contract")
        report = evidence.get("parent_fixture_verification")
        if (
            not target_id
            or not capture_id
            or not isinstance(support_contract, dict)
            or support_contract.get("passed") is not True
            or not isinstance(report, dict)
            or report.get("ground_truth_used") is not False
            or report.get("schema_version")
            != "dream/target_support_mllm_verification/v1"
            or report.get("evidence_source")
            != "independent_target_support_crop_and_full_image_mllm"
            or report.get("independent_of_small_object_inventory") is not True
            or report.get("detector_confidence_withheld_from_vlm") is not True
            or str(report.get("status") or "")
            not in {"corrected_different_fixture", "rejected"}
            or report.get("passed") is not False
            or report.get("answer") is not False
        ):
            continue
        api_usage = report.get("api_usage")
        if not isinstance(api_usage, dict):
            continue
        try:
            api_total_tokens = int(api_usage.get("total_tokens") or 0)
        except (TypeError, ValueError):
            continue
        if api_total_tokens <= 0:
            continue
        try:
            confidence = float(report.get("confidence"))
        except (TypeError, ValueError):
            continue
        requested = normalize_fixture_rejection_label(
            report.get("requested_label")
        )
        corrected = normalize_fixture_rejection_label(
            report.get("identified_label")
            or report.get("raw_identified_label")
        )
        expected = normalize_fixture_rejection_label(
            evidence.get("class_name")
        )
        if (
            confidence < float(minimum_confidence)
            or not requested
            or not corrected
            or requested == corrected
            or corrected not in _FIXTURE_REJECTION_PARENT_CLASSES
            or report.get("alternate_fixture_evidence_eligible") is False
            or (expected and expected != requested)
        ):
            continue
        goal_xyt = evidence.get("goal_xyt")
        if isinstance(goal_xyt, list) and len(goal_xyt) >= 3:
            try:
                viewpoint_pose = [float(value) for value in goal_xyt[:3]]
                if not np.all(np.isfinite(viewpoint_pose)):
                    continue
                viewpoint_id = "pose:" + ",".join(
                    f"{value:.3f}" for value in viewpoint_pose
                )
            except (TypeError, ValueError):
                continue
        else:
            continue
        qualified_by_target.setdefault(target_id, []).append(
            {
                "capture_id": capture_id,
                "viewpoint_id": viewpoint_id,
                "viewpoint_pose": viewpoint_pose,
                "requested_label": requested,
                "corrected_label": corrected,
                "confidence": confidence,
                "api_total_tokens": api_total_tokens,
            }
        )

    newly_rejected: set[str] = set()
    target_audit: dict[str, Any] = {}
    required = max(2, int(minimum_distinct_viewpoints))
    for target_id, records in sorted(qualified_by_target.items()):
        capture_ids = {record["capture_id"] for record in records}
        distinct_viewpoints: list[list[float]] = []
        for record in records:
            pose = record["viewpoint_pose"]
            independent = True
            for previous in distinct_viewpoints:
                translation = float(
                    np.linalg.norm(
                        np.asarray(pose[:2], dtype=np.float64)
                        - np.asarray(previous[:2], dtype=np.float64)
                    )
                )
                yaw_delta = abs(
                    float(
                        np.arctan2(
                            np.sin(pose[2] - previous[2]),
                            np.cos(pose[2] - previous[2]),
                        )
                    )
                )
                if translation < 0.20 and yaw_delta < np.deg2rad(15.0):
                    independent = False
                    break
            if independent:
                distinct_viewpoints.append(pose)
        corrected_labels = {record["corrected_label"] for record in records}
        requested_labels = {record["requested_label"] for record in records}
        consistent = len(corrected_labels) == 1 and len(requested_labels) == 1
        reject = bool(
            target_id not in completed
            and consistent
            and len(capture_ids) >= required
            and len(distinct_viewpoints) >= required
        )
        if reject:
            newly_rejected.add(target_id)
        target_audit[target_id] = {
            "qualified_evidence_count": len(records),
            "distinct_capture_count": len(capture_ids),
            "distinct_viewpoint_count": len(distinct_viewpoints),
            "requested_labels": sorted(requested_labels),
            "corrected_labels": sorted(corrected_labels),
            "consistent_correction": bool(consistent),
            "rejected": reject,
            "evidence": records,
        }
    rejected = (existing | newly_rejected) - completed
    return {
        "rejected_false_ids": sorted(rejected),
        "newly_rejected_false_ids": sorted(newly_rejected - existing),
        "targets": target_audit,
        "minimum_confidence": float(minimum_confidence),
        "minimum_distinct_viewpoints": required,
        "ground_truth_used": False,
    }


def plan_online_fine_failure_transitions(
    *,
    completed_parent_ids: set[str],
    failed_parent_ids: set[str],
    failed_parent_evidence: list[dict[str, Any]],
    in_progress_parent_ids: set[str],
    visited_fixtures: list[dict[str, Any]],
    inspection_captures: list[dict[str, Any]],
    consumed_failure_ids: set[str],
    pending_captured_fixtures: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Purely plan idempotent worker-failure transitions for the mapper.

    Completed parents always win.  In-flight parents are only queue blockers.
    A terminal failure becomes actionable only when the exact algorithmic
    capture and its requested viewpoint can be tied to a fixture that the
    mapper previously marked captured/visited.
    """

    completed = {str(value) for value in completed_parent_ids}
    in_progress = {str(value) for value in in_progress_parent_ids} - completed
    terminal = {str(value) for value in failed_parent_ids} - completed - in_progress
    consumed = {str(value) for value in consumed_failure_ids}
    captures_by_id = {
        str(item.get("capture_id")): item
        for item in inspection_captures
        if item.get("capture_id") and item.get("ground_truth_used") is False
    }
    remaining_visited = [dict(item) for item in visited_fixtures]
    remaining_pending = {
        str(target_id): dict(item)
        for target_id, item in (pending_captured_fixtures or {}).items()
        if str(target_id) and isinstance(item, dict)
    }
    completed_visits: list[dict[str, Any]] = []
    for target_id in sorted(completed):
        pending = remaining_pending.pop(target_id, None)
        if pending is None:
            continue
        target_object = (
            dict(pending.get("target_object"))
            if isinstance(pending.get("target_object"), dict)
            else {}
        )
        if target_object and not any(
            str(item.get("object_id") or "") == target_id
            for item in remaining_visited
        ):
            remaining_visited.append(target_object)
        completed_visits.append(
            {
                "target_id": target_id,
                "capture_id": str(pending.get("capture_id") or ""),
                "goal_id": str(pending.get("goal_id") or ""),
            }
        )

    latest_failure_by_parent: dict[str, dict[str, Any]] = {}

    def evidence_order_key(item: dict[str, Any]) -> tuple[int, str]:
        try:
            source_frame = int(item.get("source_frame", -1))
        except (TypeError, ValueError):
            source_frame = -1
        return source_frame, str(item.get("capture_id") or "")

    for item in failed_parent_evidence:
        if not isinstance(item, dict):
            continue
        target_id = str(item.get("target_id") or "")
        if not target_id or str(item.get("status") or "") not in {
            "failed",
            "interrupted_after_claim",
        }:
            continue
        previous = latest_failure_by_parent.get(target_id)
        item_key = evidence_order_key(item)
        previous_key = evidence_order_key(previous) if previous is not None else (-2, "")
        if previous is None or item_key >= previous_key:
            latest_failure_by_parent[target_id] = dict(item)

    actions: list[dict[str, Any]] = []
    ignored: list[dict[str, Any]] = []
    newly_consumed: list[str] = []
    retry_blocked_parent_ids: set[str] = set(in_progress) | set(completed)
    for target_id, evidence in sorted(latest_failure_by_parent.items()):
        failure_id = online_fine_failure_identity(evidence)
        if failure_id in consumed:
            continue
        if target_id in completed:
            newly_consumed.append(failure_id)
            ignored.append(
                {"failure_id": failure_id, "target_id": target_id, "reason": "completed_wins"}
            )
            continue
        if target_id in in_progress:
            newly_consumed.append(failure_id)
            ignored.append(
                {
                    "failure_id": failure_id,
                    "target_id": target_id,
                    "reason": "newer_attempt_in_progress",
                }
            )
            continue
        if target_id not in terminal:
            newly_consumed.append(failure_id)
            ignored.append(
                {
                    "failure_id": failure_id,
                    "target_id": target_id,
                    "reason": "not_latest_terminal_parent",
                }
            )
            continue

        visited_match = next(
            (
                item
                for item in remaining_visited
                if str(item.get("object_id") or "") == target_id
            ),
            None,
        )
        pending_match = remaining_pending.get(target_id)
        capture_id = str(evidence.get("capture_id") or "")
        capture = captures_by_id.get(capture_id)
        navigation = (
            capture.get("navigation_command")
            if isinstance((capture or {}).get("navigation_command"), dict)
            else {}
        )
        capture_target_id = str((capture or {}).get("target_object_id") or "")
        evidence_goal_id = str(evidence.get("goal_id") or "")
        capture_goal_id = str(navigation.get("goal_id") or "")
        goal_xyt = evidence.get("goal_xyt") or navigation.get("goal_xyt") or []
        try:
            goal_xy = np.asarray(goal_xyt[:2], dtype=np.float32)
            valid_goal = goal_xy.shape == (2,) and bool(np.all(np.isfinite(goal_xy)))
        except (TypeError, ValueError):
            valid_goal = False
            goal_xy = np.asarray([], dtype=np.float32)
        exact_capture = bool(
            capture is not None
            and capture_target_id == target_id
            and (not evidence_goal_id or evidence_goal_id == capture_goal_id)
        )
        if (
            visited_match is None
            and pending_match is None
        ) or not exact_capture or not valid_goal:
            # Keep the parent blocked but unconsumed until atomically committed
            # capture metadata and the mapper's captured marker are both seen.
            retry_blocked_parent_ids.add(target_id)
            continue

        target_object = (
            dict(capture.get("target_object"))
            if isinstance(capture.get("target_object"), dict)
            else dict(
                (pending_match or {}).get("target_object")
                or visited_match
                or {}
            )
        )
        support_contract = (
            dict(capture.get("support_view_contract"))
            if isinstance(capture.get("support_view_contract"), dict)
            else {}
        )
        support_contract.update(
            {
                "capture_id": capture_id,
                "source_frame": capture.get("source_frame"),
                "goal_id": capture_goal_id or evidence_goal_id,
                "online_fine_failure": dict(evidence),
                "ground_truth_used": False,
            }
        )
        remaining_visited = [
            item
            for item in remaining_visited
            if str(item.get("object_id") or "") != target_id
        ]
        remaining_pending.pop(target_id, None)
        actions.append(
            {
                "failure_id": failure_id,
                "target_id": target_id,
                "capture_id": capture_id,
                "active_goal": {
                    "goal_id": capture_goal_id or evidence_goal_id,
                    "goal_xyt": list(goal_xyt),
                    "target_object": target_object,
                },
                "goal_xy": goal_xy.astype(float).tolist(),
                "reason": "online_fine_inspection_failed",
                "capture_contract": support_contract,
            }
        )
        newly_consumed.append(failure_id)

    return {
        "visited_fixtures": remaining_visited,
        "pending_captured_fixtures": remaining_pending,
        "completed_visits": completed_visits,
        "actions": actions,
        "ignored": ignored,
        "newly_consumed_failure_ids": newly_consumed,
        "retry_blocked_parent_ids": retry_blocked_parent_ids,
        "completed_parent_ids": completed,
        "in_progress_parent_ids": in_progress,
    }


def merge_display_fine_tracks(
    semantic_tracks: list[dict[str, Any]],
    active_inspection_tracks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Combine passive semantic memory and verified active-inspection nodes."""

    merged: dict[str, dict[str, Any]] = {}
    for index, item in enumerate([*semantic_tracks, *active_inspection_tracks], start=1):
        key = str(
            item.get("graph_node_id")
            or item.get("node_id")
            or item.get("object_id")
            or f"fine_track_{index}"
        )
        merged[key] = dict(item)
    return list(merged.values())


def yaw_from_pose(pose: np.ndarray) -> float:
    return float(np.arctan2(float(pose[1, 0]), float(pose[0, 0])))


def find_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return int(sock.getsockname()[1])


def choose_tcp_port(requested_port: int, used_ports: set[int] | None = None) -> int:
    if used_ports is None:
        used_ports = set()
    if requested_port > 0:
        return requested_port
    for _ in range(20):
        port = find_free_tcp_port()
        if port not in used_ports:
            return port
    raise RuntimeError("Failed to allocate a free TCP port for Rerun.")


def wait_for_frame_marker(
    capture_dir: Path,
    frame_idx: int,
    timeout_s: float,
    require_marker: bool,
) -> dict[str, Any]:
    stem = f"{frame_idx:06d}"
    marker_path = capture_dir / "live_frames" / f"{stem}.json"
    start = time.time()
    last_error: Exception | None = None

    while True:
        if STOP_SIGNAL["requested"]:
            raise GracefulStopRequested(f"received {STOP_SIGNAL['name']} while waiting for frame {frame_idx}")
        if marker_path.exists():
            try:
                return json.loads(marker_path.read_text(encoding="utf-8"))
            except Exception as exc:
                last_error = exc
        external_stop = capture_dir / "stop_capture.json"
        capture_index = capture_dir / "frames.json"
        if external_stop.is_file() and capture_index.is_file():
            raise GracefulStopRequested(
                f"external graceful stop completed after frame {frame_idx - 1}"
            )
        stale_capture_failure = capture_dir / "stale_rgbd_capture_failure.json"
        if stale_capture_failure.is_file():
            raise GracefulStopRequested(
                "capture adapter refused to publish an unresolved stale RGB-D frame; "
                f"see {stale_capture_failure}"
            )

        if not require_marker:
            rgb_path = capture_dir / "rgb" / f"{stem}.png"
            depth_path = capture_dir / "depth_pro_results" / f"{stem}_depth.png"
            intrinsics_path = capture_dir / "intrinsics" / f"{stem}.npy"
            camera_pose_path = capture_dir / "camera_pose" / f"{stem}.npy"
            if all(path.exists() for path in [rgb_path, depth_path, intrinsics_path, camera_pose_path]):
                return {
                    "image_id": frame_idx,
                    "image_name": f"{stem}.png",
                    "rgb_path": str(rgb_path),
                    "rgb_link": str(rgb_path),
                    "depth_path": str(depth_path),
                    "intrinsics_path": str(intrinsics_path),
                    "camera_pose_path": str(camera_pose_path),
                    "base_pose_path": str(capture_dir / "base_pose" / f"{stem}.npy"),
                }

        if time.time() - start > timeout_s:
            message = f"Timed out waiting for live frame marker: {marker_path}"
            if last_error is not None:
                message += f" (last read error: {last_error})"
            raise TimeoutError(message)
        time.sleep(0.05)


def load_frame_arrays(frame: dict[str, Any], depth_scale: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rgb_path = Path(frame.get("rgb_link") or frame["rgb_path"])
    depth_path = Path(frame["depth_path"])
    K = np.load(frame["intrinsics_path"]).astype(np.float32)
    camera_pose = np.load(frame["camera_pose_path"]).astype(np.float32)

    base_pose_path = frame.get("base_pose_path")
    if base_pose_path and Path(base_pose_path).exists():
        base_pose = np.load(base_pose_path).astype(np.float32)
    else:
        base_pose = camera_pose.copy()

    rgb = read_rgb(rgb_path)
    depth = read_depth_meters(depth_path, depth_scale)
    depth = resize_depth_to_rgb(depth, rgb)
    return rgb, depth, K, camera_pose, base_pose


def tensor_to_numpy_bool(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().astype(bool)
    return np.asarray(value).astype(bool)


def fuse_rgbd_vertical_obstacles_into_lidar_grid(
    *,
    lidar_obstacles: np.ndarray,
    lidar_explored: np.ndarray,
    lidar_grid_origin: np.ndarray,
    lidar_resolution_m: float,
    rgbd_obstacles: np.ndarray,
    rgbd_grid_origin: np.ndarray,
    rgbd_resolution_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Fuse camera-height RGB-D obstacles into the planar LiDAR grid.

    A low planar scan can see free space below a table or counter while the
    camera/body cannot pass through the overhang. The RGB-D voxel projection
    captures those vertical obstacles. Only occupied RGB-D cells are projected;
    LiDAR remains authoritative for observed free space and exploration.
    """

    lidar_obstacles_np = np.asarray(lidar_obstacles, dtype=bool)
    lidar_explored_np = np.asarray(lidar_explored, dtype=bool)
    rgbd_obstacles_np = np.asarray(rgbd_obstacles, dtype=bool)
    if lidar_obstacles_np.shape != lidar_explored_np.shape:
        raise ValueError("LiDAR obstacle and explored grids must have equal shape")
    fused_obstacles = lidar_obstacles_np.copy()
    fused_explored = lidar_explored_np.copy()
    projected_mask = np.zeros_like(fused_obstacles)
    rgbd_indices = np.argwhere(rgbd_obstacles_np)
    if rgbd_indices.size:
        # SparseVoxelMap exposes an XYZ grid origin while the navigation map
        # is strictly XY.  Planar LiDAR currently exposes XY, but accepting an
        # XYZ origin here keeps this fusion boundary compatible with either
        # representation.
        rgbd_origin_values = np.asarray(
            rgbd_grid_origin,
            dtype=np.float32,
        ).reshape(-1)
        lidar_origin_values = np.asarray(
            lidar_grid_origin,
            dtype=np.float32,
        ).reshape(-1)
        if rgbd_origin_values.size < 2 or lidar_origin_values.size < 2:
            raise ValueError("navigation grid origins must contain XY coordinates")
        rgbd_origin = rgbd_origin_values[:2]
        lidar_origin = lidar_origin_values[:2]
        world_xy = (
            rgbd_indices.astype(np.float32) - rgbd_origin.reshape(1, 2)
        ) * float(rgbd_resolution_m)
        lidar_indices = np.rint(
            world_xy / float(lidar_resolution_m)
            + lidar_origin.reshape(1, 2)
        ).astype(np.int64)
        valid = (
            (lidar_indices[:, 0] >= 0)
            & (lidar_indices[:, 0] < fused_obstacles.shape[0])
            & (lidar_indices[:, 1] >= 0)
            & (lidar_indices[:, 1] < fused_obstacles.shape[1])
        )
        lidar_indices = lidar_indices[valid]
        if lidar_indices.size:
            projected_mask[
                lidar_indices[:, 0],
                lidar_indices[:, 1],
            ] = True
            # Cover the full source-cell footprint after 0.10 m -> 0.05 m
            # resampling. The RGB-D map has already applied the configured
            # physical obstacle padding, so this is discretization only.
            footprint_radius = max(
                0,
                int(
                    np.ceil(
                        0.5
                        * float(rgbd_resolution_m)
                        / float(lidar_resolution_m)
                    )
                ),
            )
            if footprint_radius > 0:
                kernel_size = 2 * footprint_radius + 1
                kernel = cv2.getStructuringElement(
                    cv2.MORPH_RECT,
                    (kernel_size, kernel_size),
                )
                projected_mask = cv2.dilate(
                    projected_mask.astype(np.uint8),
                    kernel,
                    iterations=1,
                ).astype(bool)
    added_mask = projected_mask & ~fused_obstacles
    fused_obstacles |= projected_mask
    fused_explored |= projected_mask
    report = {
        "schema_version": "dream/fused_navigation_obstacles/v1",
        "ground_truth_used": False,
        "lidar_obstacle_cells_before": int(
            np.count_nonzero(lidar_obstacles_np)
        ),
        "rgbd_vertical_obstacle_cells_source": int(
            np.count_nonzero(rgbd_obstacles_np)
        ),
        "rgbd_projected_obstacle_cells": int(
            np.count_nonzero(projected_mask)
        ),
        "rgbd_added_obstacle_cells": int(np.count_nonzero(added_mask)),
        "fused_obstacle_cells": int(np.count_nonzero(fused_obstacles)),
        "lidar_resolution_m": float(lidar_resolution_m),
        "rgbd_resolution_m": float(rgbd_resolution_m),
        "free_space_source": "planar_lidar_only",
        "obstacle_source": "union_planar_lidar_and_rgbd_vertical_projection",
    }
    return fused_obstacles, fused_explored, projected_mask, report


def grid_to_world_points(mask: np.ndarray, grid_origin: np.ndarray, grid_resolution: float, z: float) -> np.ndarray:
    rows, cols = np.where(mask)
    if rows.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    origin = np.asarray(grid_origin.detach().cpu() if isinstance(grid_origin, torch.Tensor) else grid_origin)
    points = np.stack(
        [
            (rows.astype(np.float32) - float(origin[0])) * grid_resolution,
            (cols.astype(np.float32) - float(origin[1])) * grid_resolution,
            np.full(rows.shape, z, dtype=np.float32),
        ],
        axis=1,
    )
    return points.astype(np.float32)


def semantic_fixture_candidates(
    voxel_map: Any,
    class_names: list[str],
    *,
    min_similarity: float,
    dbscan_eps_m: float,
    min_cluster_points: int,
    topk_per_class: int,
    dbscan_min_samples: int | None = None,
    competition_class_names: list[str] | None = None,
    class_prompt_aliases: dict[str, list[str]] | None = None,
    class_min_similarity: dict[str, float] | None = None,
    class_dbscan_eps_m: dict[str, float] | None = None,
    class_dbscan_min_samples: dict[str, int] | None = None,
    class_min_cluster_points: dict[str, int] | None = None,
    class_min_height_m: dict[str, float] | None = None,
    class_min_horizontal_span_m: dict[str, float] | None = None,
    class_min_horizontal_minor_span_m: dict[str, float] | None = None,
    class_max_horizontal_span_m: dict[str, float] | None = None,
    class_max_horizontal_minor_span_m: dict[str, float] | None = None,
    class_max_bbox_min_z_m: dict[str, float] | None = None,
    class_split_max_horizontal_span_m: dict[str, float] | None = None,
    class_split_min_gap_m: dict[str, float] | None = None,
    horizontal_slab_classes: list[str] | set[str] | tuple[str, ...] | None = None,
    min_score_margin: float = 0.0,
) -> list[dict[str, Any]]:
    points, _, _, _ = voxel_map.semantic_memory.get_pointcloud()
    if points is None or points.nelement() == 0:
        return []
    points_np = points.detach().cpu().numpy().astype(np.float32)
    source_obs_ids_np: np.ndarray | None = None
    source_obs_ids = getattr(voxel_map.semantic_memory, "_obs_counts", None)
    if source_obs_ids is not None:
        if isinstance(source_obs_ids, torch.Tensor):
            source_obs_ids = source_obs_ids.detach().cpu().reshape(-1).numpy()
        else:
            source_obs_ids = np.asarray(source_obs_ids).reshape(-1)
        if source_obs_ids.shape[0] == points_np.shape[0]:
            source_obs_ids_np = source_obs_ids
    candidates: list[dict[str, Any]] = []
    class_prompt_aliases = class_prompt_aliases or {}
    class_min_similarity = class_min_similarity or {}
    class_dbscan_eps_m = class_dbscan_eps_m or {}
    class_dbscan_min_samples = class_dbscan_min_samples or {}
    class_min_cluster_points = class_min_cluster_points or {}
    class_min_height_m = class_min_height_m or {}
    class_min_horizontal_span_m = class_min_horizontal_span_m or {}
    class_min_horizontal_minor_span_m = class_min_horizontal_minor_span_m or {}
    class_max_horizontal_span_m = class_max_horizontal_span_m or {}
    class_max_horizontal_minor_span_m = (
        class_max_horizontal_minor_span_m or {}
    )
    class_max_bbox_min_z_m = class_max_bbox_min_z_m or {}
    class_split_max_horizontal_span_m = class_split_max_horizontal_span_m or {}
    class_split_min_gap_m = class_split_min_gap_m or {}
    horizontal_slab_class_keys = {
        canonical_class_name(value)
        for value in (horizontal_slab_classes or [])
    }
    class_scores: list[np.ndarray] = []
    valid_classes: list[str] = []
    requested_classes = set(class_names)
    scoring_classes = list(dict.fromkeys(competition_class_names or class_names))
    for class_name in scoring_classes:
        prompts = list(
            dict.fromkeys(
                [
                    class_name,
                    *class_prompt_aliases.get(
                        canonical_class_name(class_name),
                        [],
                    ),
                ]
            )
        )
        prompt_scores: list[np.ndarray] = []
        for prompt in prompts:
            scores_tensor = voxel_map.find_alignment_over_model(prompt)
            if scores_tensor is None or scores_tensor.nelement() == 0:
                continue
            scores = (
                scores_tensor.detach().cpu().reshape(-1).numpy().astype(np.float32)
            )
            if scores.shape[0] == points_np.shape[0]:
                prompt_scores.append(scores)
        if not prompt_scores:
            continue
        valid_classes.append(class_name)
        # A scene-specific natural-language prompt may describe one canonical
        # class better than its short taxonomy label.  Max-pool aliases within
        # each class, then let canonical classes compete as before.  Object IDs,
        # reports, and evaluation labels remain canonical.
        class_scores.append(np.max(np.stack(prompt_scores, axis=0), axis=0))
    if not class_scores:
        return []

    score_matrix = np.stack(class_scores, axis=0)
    best_class = np.argmax(score_matrix, axis=0)
    best_scores = np.max(score_matrix, axis=0)
    if score_matrix.shape[0] > 1:
        second_scores = np.partition(score_matrix, -2, axis=0)[-2]
    else:
        second_scores = np.full_like(best_scores, -np.inf)
    margins = best_scores - second_scores

    for class_index, class_name in enumerate(valid_classes):
        if class_name not in requested_classes:
            continue
        scores = score_matrix[class_index]
        threshold = float(class_min_similarity.get(class_name, min_similarity))
        class_eps = float(class_dbscan_eps_m.get(class_name, dbscan_eps_m))
        class_min_points = int(class_min_cluster_points.get(class_name, min_cluster_points))
        class_core_points = int(
            class_dbscan_min_samples.get(
                class_name,
                dbscan_min_samples if dbscan_min_samples is not None else class_min_points,
            )
        )
        horizontal_slab_enabled = (
            canonical_class_name(class_name) in horizontal_slab_class_keys
        )
        candidate_min_points = (
            min(
                class_min_points,
                horizontal_slab_minimum_points(
                    class_min_points,
                    class_core_points,
                ),
            )
            if horizontal_slab_enabled
            else class_min_points
        )
        selected = np.flatnonzero(
            (best_class == class_index)
            & (scores >= threshold)
            & (margins >= float(min_score_margin))
        )
        if selected.size > int(topk_per_class):
            selected = selected[np.argsort(scores[selected])[::-1][: int(topk_per_class)]]
        if selected.size < class_core_points:
            continue
        labels = DBSCAN(
            eps=class_eps,
            min_samples=class_core_points,
        ).fit_predict(points_np[selected, :2])
        for label in sorted(set(labels.tolist())):
            if label < 0:
                continue
            raw_cluster_indices = selected[labels == label]
            if raw_cluster_indices.size < candidate_min_points:
                continue
            raw_cluster_points = points_np[raw_cluster_indices]
            split_groups = split_cluster_indices_by_horizontal_gaps(
                raw_cluster_points,
                min_points=candidate_min_points,
                max_horizontal_span_m=float(
                    class_split_max_horizontal_span_m.get(class_name, 0.0)
                ),
                min_gap_m=float(class_split_min_gap_m.get(class_name, 0.0)),
            )
            for split_group in split_groups:
                cluster_indices = raw_cluster_indices[split_group]
                cluster_scores = scores[cluster_indices]
                weights = np.maximum(cluster_scores - threshold + 1e-3, 1e-3)
                center = np.average(points_np[cluster_indices], axis=0, weights=weights)
                cluster_points = points_np[cluster_indices]
                bbox_min = cluster_points.min(axis=0)
                bbox_max = cluster_points.max(axis=0)
                extent = bbox_max - bbox_min
                min_height = float(
                    class_min_height_m.get(class_name, 0.0)
                )
                min_horizontal_span = float(
                    class_min_horizontal_span_m.get(class_name, 0.0)
                )
                min_horizontal_minor_span = float(
                    class_min_horizontal_minor_span_m.get(
                        class_name,
                        0.0,
                    )
                )
                max_horizontal_span = float(
                    class_max_horizontal_span_m.get(
                        class_name,
                        float("inf"),
                    )
                )
                max_horizontal_minor_span = float(
                    class_max_horizontal_minor_span_m.get(
                        class_name,
                        float("inf"),
                    )
                )
                max_bbox_min_z = float(
                    class_max_bbox_min_z_m.get(
                        class_name,
                        float("inf"),
                    )
                )
                normal_geometry_passed = bool(
                    cluster_indices.size >= class_min_points
                    and float(extent[2]) >= min_height
                    and float(max(extent[0], extent[1]))
                    >= min_horizontal_span
                    and float(min(extent[0], extent[1]))
                    >= min_horizontal_minor_span
                    and float(max(extent[0], extent[1]))
                    <= max_horizontal_span
                    and float(min(extent[0], extent[1]))
                    <= max_horizontal_minor_span
                    and float(bbox_min[2]) <= max_bbox_min_z
                )
                cluster_source_obs_ids = (
                    source_obs_ids_np[cluster_indices]
                    if source_obs_ids_np is not None
                    else None
                )
                slab_evidence = None
                if horizontal_slab_enabled and not normal_geometry_passed:
                    slab_evidence = horizontal_slab_geometry_evidence(
                        cluster_points,
                        normal_min_points=class_min_points,
                        dbscan_min_samples=class_core_points,
                        min_horizontal_span_m=min_horizontal_span,
                        min_horizontal_minor_span_m=(
                            min_horizontal_minor_span
                        ),
                        mean_score_margin=float(
                            margins[cluster_indices].mean()
                        ),
                        configured_min_score_margin=min_score_margin,
                        source_obs_ids=cluster_source_obs_ids,
                    )
                if not normal_geometry_passed and not bool(
                    (slab_evidence or {}).get("passed")
                ):
                    continue
                candidate: dict[str, Any] = {
                    "class_name": class_name,
                    "center": center.astype(float).tolist(),
                    "bbox_min": bbox_min.astype(float).tolist(),
                    "bbox_max": bbox_max.astype(float).tolist(),
                    "confidence": float(cluster_scores.max()),
                    "mean_similarity": float(cluster_scores.mean()),
                    "mean_score_margin": float(margins[cluster_indices].mean()),
                    "num_points": int(cluster_indices.size),
                    "support_surface_z": estimate_horizontal_support_surface_z(cluster_points),
                }
                if slab_evidence is not None:
                    candidate["horizontal_slab_prior"] = slab_evidence
                    if bool(slab_evidence.get("passed")):
                        independent_source_count = int(
                            (
                                slab_evidence.get("metrics") or {}
                            ).get(
                                "independent_source_observation_count",
                                0,
                            )
                        )
                        candidate["initial_seen_checks"] = min(
                            2,
                            max(1, independent_source_count),
                        )
                        candidate["initial_confirmation_evidence"] = {
                            "method": (
                                "temporally_separated_multi_view_"
                                "horizontal_slab"
                            ),
                            "independent_source_observation_count": (
                                independent_source_count
                            ),
                            "ground_truth_used": False,
                        }
                if source_obs_ids_np is not None:
                    cluster_source_obs_ids = sorted(
                        {
                            int(value)
                            for value in source_obs_ids_np[cluster_indices]
                            if np.isfinite(value) and int(value) >= 0
                        }
                    )
                    if cluster_source_obs_ids:
                        candidate["source_obs_ids"] = cluster_source_obs_ids
                        candidate["latest_source_obs_id"] = int(
                            cluster_source_obs_ids[-1]
                        )
                candidates.append(candidate)
    return sorted(candidates, key=lambda item: (item["confidence"], item["num_points"]), reverse=True)


def already_visited_fixture(
    candidate: dict[str, Any],
    visited: list[dict[str, Any]],
    association_distance_m: float,
) -> bool:
    center = np.asarray(candidate["center"][:2], dtype=np.float32)
    for item in visited:
        if candidate.get("object_id") and item.get("object_id") == candidate.get("object_id"):
            return True
        if item.get("class_name") != candidate.get("class_name"):
            continue
        previous = np.asarray(item.get("center", [np.inf, np.inf])[:2], dtype=np.float32)
        center_distance = float(np.linalg.norm(center - previous))
        if center_distance <= float(association_distance_m):
            return True
        evidence = fixture_bbox_association_evidence(
            candidate,
            item,
            expansion_margin_m=0.20,
        )
        # Coverage is asymmetric and remains spatially gated.  A new fragment
        # mostly contained by a visited fixture may be the same object even
        # when its center narrowly misses the normal association radius.  But
        # containment alone is unsafe: a poisoned bbox spanning two adjacent
        # beds (or shelf assemblies) can fully contain the unvisited fixture.
        relaxed_fragment_distance_m = 1.5 * float(association_distance_m)
        if evidence["raw_intersection_area"] > 0.0 and (
            evidence["candidate_coverage_expanded"] >= 0.68
            and center_distance <= relaxed_fragment_distance_m
        ):
            return True
    return False


def resolve_fixture_inspection_classes(
    fixture_classes: list[str],
    configured_value: str | None,
) -> list[str]:
    """Resolve the P100 inspection subset independently of fixture perception.

    Omitting the new option preserves the direct-call behavior: every perceived
    fixture class is eligible for inspection.  Passing an explicit empty string
    disables fixture-priority navigation while retaining online fixture tracks.
    """

    detected = list(dict.fromkeys(fixture_classes))
    if configured_value is None:
        return detected
    selected = list(dict.fromkeys(parse_queries(configured_value)))
    detected_by_key = {str(item).strip().lower(): item for item in detected}
    unknown = [
        item for item in selected if str(item).strip().lower() not in detected_by_key
    ]
    if unknown:
        raise ValueError(
            "--fixture-inspection-classes must be a subset of --fixture-classes; "
            f"unknown inspection classes: {unknown}"
        )
    return [detected_by_key[str(item).strip().lower()] for item in selected]


def pending_fixture_inspection_candidates(
    fixture_candidates: list[dict[str, Any]],
    inspection_fixture_classes: list[str],
    visited_fixtures: list[dict[str, Any]],
    *,
    association_distance_m: float,
    current_frame: int,
    deferred_until_frame: dict[str, int] | None = None,
    abandoned_fixture_ids: set[str] | None = None,
    externally_blocked_fixture_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Filter confirmed world-model fixtures into the active-inspection queue."""

    allowed = {str(item).strip().lower() for item in inspection_fixture_classes}
    deferred = deferred_until_frame or {}
    abandoned = abandoned_fixture_ids or set()
    externally_blocked = externally_blocked_fixture_ids or set()
    return [
        candidate
        for candidate in fixture_candidates
        if str(candidate.get("class_name") or "").strip().lower() in allowed
        and not already_visited_fixture(
            candidate,
            visited_fixtures,
            association_distance_m,
        )
        and int(deferred.get(str(candidate.get("object_id") or ""), -1))
        <= int(current_frame)
        and str(candidate.get("object_id") or "") not in abandoned
        and str(candidate.get("object_id") or "") not in externally_blocked
    ]


def _normalized_probability_entropy(
    probabilities: dict[str, Any] | None,
) -> tuple[float, int]:
    """Return entropy in [0, 1] and the number of usable hypotheses."""

    values: list[float] = []
    for raw_value in (probabilities or {}).values():
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(value) and value > 0.0:
            values.append(value)
    if len(values) <= 1:
        return 0.0, len(values)
    distribution = np.asarray(values, dtype=np.float64)
    distribution /= float(distribution.sum())
    entropy = -float(np.sum(distribution * np.log(distribution)))
    return float(np.clip(entropy / np.log(len(values)), 0.0, 1.0)), len(values)


def fixture_target_uncertainty_breakdown(
    candidate: dict[str, Any],
    *,
    current_frame: int,
) -> dict[str, Any]:
    """Compute an auditable graph-state uncertainty score for one fixture.

    Only online world-model fields are read.  In particular, evaluation labels,
    simulator object handles, and other ground-truth fields are deliberately
    absent from ``input_fields``.  The constants are fixed here so every policy
    and scene uses the same target-ranking definition.
    """

    input_fields = [
        "existence_probability",
        "class_probabilities",
        "mean_score_margin",
        "parent_probabilities",
        "position_std_m",
        "last_seen_frame",
        "seen_checks",
    ]
    try:
        existence_probability = float(
            candidate.get("existence_probability", 0.5)
        )
    except (TypeError, ValueError):
        existence_probability = 0.5
    if not np.isfinite(existence_probability):
        existence_probability = 0.5
    existence_probability = float(np.clip(existence_probability, 0.0, 1.0))
    existence_uncertainty = float(
        np.clip(
            4.0 * existence_probability * (1.0 - existence_probability),
            0.0,
            1.0,
        )
    )

    class_entropy, class_hypothesis_count = _normalized_probability_entropy(
        candidate.get("class_probabilities")
        if isinstance(candidate.get("class_probabilities"), dict)
        else None
    )
    try:
        score_margin = float(candidate.get("mean_score_margin"))
    except (TypeError, ValueError):
        score_margin = 0.0
    if not np.isfinite(score_margin):
        score_margin = 0.0
    score_margin = max(0.0, score_margin)
    margin_scale = 0.03
    margin_uncertainty = float(np.exp(-score_margin / margin_scale))
    if class_hypothesis_count >= 2:
        class_uncertainty = float(
            np.clip(0.70 * class_entropy + 0.30 * margin_uncertainty, 0.0, 1.0)
        )
        class_uncertainty_source = "class_entropy_and_score_margin"
    else:
        class_uncertainty = margin_uncertainty
        class_uncertainty_source = "score_margin_fallback"

    parent_entropy, parent_hypothesis_count = _normalized_probability_entropy(
        candidate.get("parent_probabilities")
        if isinstance(candidate.get("parent_probabilities"), dict)
        else None
    )
    parent_uncertainty = float(parent_entropy)

    raw_position_std = candidate.get("position_std_m")
    try:
        position_std_values = np.asarray(
            raw_position_std if raw_position_std is not None else [],
            dtype=np.float64,
        ).reshape(-1)
    except (TypeError, ValueError):
        position_std_values = np.empty(0, dtype=np.float64)
    position_std_values = position_std_values[
        np.isfinite(position_std_values) & (position_std_values >= 0.0)
    ]
    position_std_rms_m = (
        float(np.sqrt(np.mean(np.square(position_std_values))))
        if position_std_values.size
        else 0.0
    )
    position_std_scale_m = 0.50
    position_uncertainty = float(
        np.clip(position_std_rms_m / position_std_scale_m, 0.0, 1.0)
    )

    try:
        last_seen_frame = int(candidate.get("last_seen_frame", current_frame))
    except (TypeError, ValueError):
        last_seen_frame = int(current_frame)
    age_frames = max(0, int(current_frame) - last_seen_frame)
    age_scale_frames = 120.0
    age_uncertainty = float(1.0 - np.exp(-age_frames / age_scale_frames))

    try:
        confirmations = max(0, int(candidate.get("seen_checks", 0)))
    except (TypeError, ValueError):
        confirmations = 0
    confirmation_saturation = 6
    confirmation_uncertainty = float(
        1.0 - min(confirmations, confirmation_saturation) / confirmation_saturation
    )

    weights = {
        "existence": 0.20,
        "class": 0.30,
        "parent": 0.10,
        "position": 0.15,
        "age": 0.10,
        "confirmation": 0.15,
    }
    components = {
        "existence": existence_uncertainty,
        "class": class_uncertainty,
        "parent": parent_uncertainty,
        "position": position_uncertainty,
        "age": age_uncertainty,
        "confirmation": confirmation_uncertainty,
    }
    weighted_components = {
        name: float(weights[name] * value)
        for name, value in components.items()
    }
    total_uncertainty = float(
        np.clip(sum(weighted_components.values()), 0.0, 1.0)
    )
    return {
        "schema_version": "dream/fixture-target-uncertainty/v1",
        "ground_truth_used": False,
        "input_fields": input_fields,
        "weights": weights,
        "components": components,
        "weighted_components": weighted_components,
        "total_uncertainty": total_uncertainty,
        "evidence": {
            "existence_probability": existence_probability,
            "class_hypothesis_count": int(class_hypothesis_count),
            "class_entropy": float(class_entropy),
            "mean_score_margin": float(score_margin),
            "score_margin_scale": float(margin_scale),
            "margin_uncertainty": float(margin_uncertainty),
            "class_uncertainty_source": class_uncertainty_source,
            "parent_hypothesis_count": int(parent_hypothesis_count),
            "parent_entropy": float(parent_entropy),
            "position_std_rms_m": float(position_std_rms_m),
            "position_std_scale_m": float(position_std_scale_m),
            "age_frames": int(age_frames),
            "age_scale_frames": float(age_scale_frames),
            "confirmations": int(confirmations),
            "confirmation_saturation": int(confirmation_saturation),
        },
    }


def build_frontier_graph_uncertainty_anchors(
    fixture_tracks: list[dict[str, Any]],
    *,
    current_frame: int,
    visited_fixture_ids: set[str] | list[str] | tuple[str, ...] = (),
    completed_fixture_ids: set[str] | list[str] | tuple[str, ...] = (),
    rejected_fixture_ids: set[str] | list[str] | tuple[str, ...] = (),
    in_progress_fixture_ids: set[str] | list[str] | tuple[str, ...] = (),
    active_fixture_id: str | None = None,
) -> list[dict[str, Any]]:
    """Build graph-guidance anchors from the previous online fixture state.

    The allow-list below is deliberately narrower than a fixture-track record:
    evaluation matches, simulator handles, object names and all other possible
    ground-truth fields are never copied or read.  Lifecycle exclusions are
    supplied separately from algorithm-owned controller state.  This keeps
    graph-to-frontier guidance causal and makes ground-truth poisoning a no-op.
    """

    uncertainty_fields = (
        "existence_probability",
        "class_probabilities",
        "mean_score_margin",
        "parent_probabilities",
        "position_std_m",
        "last_seen_frame",
        "seen_checks",
    )
    online_fields = (
        "object_id",
        "class_name",
        "center",
        "memory_state",
        "semantic_state",
        *uncertainty_fields,
    )

    def normalized(values: set[str] | list[str] | tuple[str, ...]) -> set[str]:
        return {
            str(value).strip()
            for value in values
            if str(value).strip()
        }

    excluded_ids = (
        normalized(visited_fixture_ids)
        | normalized(completed_fixture_ids)
        | normalized(rejected_fixture_ids)
        | normalized(in_progress_fixture_ids)
    )
    active_id = str(active_fixture_id or "").strip()
    if active_id:
        excluded_ids.add(active_id)

    anchors: list[dict[str, Any]] = []
    for source in fixture_tracks:
        if not isinstance(source, dict):
            continue
        online = {
            field: copy.deepcopy(source[field])
            for field in online_fields
            if field in source
        }
        object_id = str(online.get("object_id") or "").strip()
        if not object_id or object_id in excluded_ids:
            continue
        lifecycle_states = {
            str(online.get("memory_state") or "").strip().lower(),
            str(online.get("semantic_state") or "").strip().lower(),
        }
        if lifecycle_states & {"removed", "rejected"}:
            continue
        try:
            center = np.asarray(online.get("center"), dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            continue
        if center.size < 2 or not np.all(np.isfinite(center[:2])):
            continue

        uncertainty = fixture_target_uncertainty_breakdown(
            online,
            current_frame=current_frame,
        )
        center_xy = center[:2].astype(float).tolist()
        anchors.append(
            {
                "schema_version": "dream/frontier-graph-uncertainty-anchor/v1",
                "anchor_id": object_id,
                "object_id": object_id,
                "class_name": str(online.get("class_name") or ""),
                # ``center`` is retained as a compatibility alias for the
                # navigation core; both fields contain online world XY only.
                "center": center_xy,
                "center_xy": center_xy,
                "uncertainty": float(uncertainty["total_uncertainty"]),
                "total_uncertainty": float(
                    uncertainty["total_uncertainty"]
                ),
                "uncertainty_breakdown": uncertainty,
                "source_fields": [
                    field for field in online_fields if field in online
                ],
                "ground_truth_used": False,
            }
        )
    return sorted(anchors, key=lambda item: str(item["anchor_id"]))


def frontier_guidance_decision_record(
    frontier_result: dict[str, Any],
    *,
    frame_count: int,
    obs_id: int,
    anchors: list[dict[str, Any]],
    graph_guidance_weight: float,
    graph_influence_radius_m: float,
    geometry_counterfactual: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the append-only audit record for one newly leased frontier."""

    def finite_float(value: Any) -> float | None:
        try:
            result = float(value)
        except (TypeError, ValueError):
            return None
        return result if np.isfinite(result) else None

    candidates: list[dict[str, Any]] = []
    for item in frontier_result.get("frontier_candidates") or []:
        if not isinstance(item, dict):
            continue
        candidates.append(
            {
                "frontier_grid": list(item.get("frontier_grid") or []),
                "frontier_point_xy": list(
                    item.get("frontier_point_xy") or []
                ),
                "geometry_score": finite_float(
                    item.get("geometry_score")
                ),
                "graph_uncertainty_score": finite_float(
                    item.get("graph_uncertainty_score")
                ),
                "final_score": finite_float(
                    item.get("selection_score")
                ),
                "selection_terms": dict(
                    item.get("selection_terms") or {}
                ),
                "dominant_anchor": (
                    dict(item["dominant_anchor"])
                    if isinstance(item.get("dominant_anchor"), dict)
                    else None
                ),
            }
        )

    def argmax_record(
        score_field: str,
        *,
        top_level_grid_field: str,
        top_level_score_field: str,
    ) -> dict[str, Any] | None:
        top_level_grid = frontier_result.get(top_level_grid_field)
        if isinstance(top_level_grid, (list, tuple)) and len(top_level_grid) >= 2:
            matching = next(
                (
                    item
                    for item in candidates
                    if item["frontier_grid"][:2]
                    == [int(top_level_grid[0]), int(top_level_grid[1])]
                ),
                None,
            )
            return {
                "frontier_grid": [
                    int(top_level_grid[0]),
                    int(top_level_grid[1]),
                ],
                "score": (
                    finite_float(frontier_result.get(top_level_score_field))
                    if frontier_result.get(top_level_score_field) is not None
                    else matching.get(score_field)
                    if matching is not None
                    else None
                ),
                "scope": str(
                    frontier_result.get("argmax_scope")
                    or "all_frontier_candidates"
                ),
            }
        eligible = [
            item
            for item in candidates
            if item.get(score_field) is not None
        ]
        if not eligible:
            return None
        selected = max(eligible, key=lambda item: float(item[score_field]))
        return {
            "frontier_grid": list(selected["frontier_grid"]),
            "score": selected[score_field],
            "scope": "reported_frontier_candidates",
        }

    geometry_argmax = argmax_record(
        "geometry_score",
        top_level_grid_field="geometry_argmax_frontier_grid",
        top_level_score_field="geometry_argmax_score",
    )
    guided_argmax = argmax_record(
        "final_score",
        top_level_grid_field="guided_argmax_frontier_grid",
        top_level_score_field="guided_argmax_score",
    )
    graph_guidance_active = bool(
        frontier_result.get("graph_guidance_active")
    )
    ranking_argmax_changed = bool(
        graph_guidance_active
        and float(graph_guidance_weight) > 0.0
        and geometry_argmax is not None
        and guided_argmax is not None
        and geometry_argmax["frontier_grid"][:2]
        != guided_argmax["frontier_grid"][:2]
    )
    counterfactual = (
        geometry_counterfactual
        if isinstance(geometry_counterfactual, dict)
        and geometry_counterfactual.get("ok")
        else {}
    )
    counterfactual_frontier_grid = list(
        counterfactual.get("frontier_grid") or []
    )
    leased_frontier_grid = list(
        frontier_result.get("frontier_grid") or []
    )
    selection_changed = bool(
        graph_guidance_active
        and len(counterfactual_frontier_grid) >= 2
        and len(leased_frontier_grid) >= 2
        and leased_frontier_grid[:2]
        != counterfactual_frontier_grid[:2]
    )
    counterfactual_goal_id = str(
        counterfactual.get("goal_id") or ""
    ).strip()
    if not counterfactual_goal_id and counterfactual.get("goal_xyt"):
        counterfactual_goal = counterfactual["goal_xyt"]
        counterfactual_goal_id = (
            f"geometry-counterfactual:{int(frame_count)}:"
            f"{float(counterfactual_goal[0]):.3f}:"
            f"{float(counterfactual_goal[1]):.3f}"
        )
    return {
        "schema_version": "dream/frontier-guidance-decision/v1",
        "frame": int(frame_count),
        "obs_id": int(obs_id),
        "goal_id": frontier_result.get("goal_id"),
        "policy": frontier_result.get("policy"),
        "graph_guidance_weight": float(graph_guidance_weight),
        "graph_influence_radius_m": float(
            graph_influence_radius_m
        ),
        "graph_guidance_active": graph_guidance_active,
        "graph_uncertainty_score": finite_float(
            frontier_result.get("graph_uncertainty_score")
        ),
        "anchors": copy.deepcopy(anchors),
        "anchor_count": len(anchors),
        "candidates": candidates,
        "geometry_argmax": geometry_argmax,
        "guided_argmax": guided_argmax,
        "ranking_argmax_changed_by_graph": ranking_argmax_changed,
        "geometry_counterfactual_ok": bool(
            isinstance(geometry_counterfactual, dict)
            and geometry_counterfactual.get("ok")
        ),
        "geometry_counterfactual_reason": (
            geometry_counterfactual.get("reason")
            if isinstance(geometry_counterfactual, dict)
            else None
        ),
        "geometry_counterfactual_goal_id": (
            counterfactual_goal_id or None
        ),
        "geometry_counterfactual_grid": (
            counterfactual_frontier_grid
        ),
        "geometry_counterfactual_frontier_grid": (
            counterfactual_frontier_grid
        ),
        "geometry_counterfactual_goal_grid": list(
            counterfactual.get("goal_grid") or []
        ),
        "geometry_counterfactual_goal_xyt": list(
            counterfactual.get("goal_xyt") or []
        ),
        "leased_frontier_grid": leased_frontier_grid,
        "selection_changed_by_graph": selection_changed,
        # Filled after P100/P10 arbitration, immediately before append.
        "issued_as_navigation_command": False,
        "executed_selection_changed_by_graph": False,
        "ground_truth_used": False,
    }


def rank_pending_fixture_targets(
    candidates: list[dict[str, Any]],
    *,
    robot_xy: list[float] | tuple[float, float] | np.ndarray,
    current_frame: int,
    policy: str,
) -> list[dict[str, Any]]:
    """Rank a shared pending-fixture set for an active-policy comparison.

    ``dream`` / ``pbd_ag`` trades graph uncertainty against travel cost.
    ``uncertainty_only`` uses exactly the same graph-state uncertainty with no
    distance term.  ``geometry_only`` deliberately ignores semantic and memory
    uncertainty and orders only by Euclidean proximity.  The function returns
    copies and never mutates the world-model tracks supplied by the caller.
    """

    normalized_policy = str(policy or "").strip().lower()
    if normalized_policy == "pbd_ag":
        normalized_policy = "dream"
    if normalized_policy not in {
        "dream",
        "uncertainty_only",
        "geometry_only",
        "frontier",
        "random",
        "nearest",
        "vlfm",
    }:
        raise ValueError(f"unsupported fixture target policy: {policy}")
    robot = np.asarray(robot_xy, dtype=np.float64).reshape(-1)
    if robot.size < 2 or not np.all(np.isfinite(robot[:2])):
        raise ValueError("robot_xy must provide two finite coordinates")

    ranked: list[dict[str, Any]] = []
    for original_index, source in enumerate(candidates):
        candidate = dict(source)
        raw_center = candidate.get("center")
        try:
            center = np.asarray(
                raw_center if raw_center is not None else [],
                dtype=np.float64,
            ).reshape(-1)
        except (TypeError, ValueError):
            center = np.empty(0, dtype=np.float64)
        valid_center = center.size >= 2 and bool(np.all(np.isfinite(center[:2])))
        distance_m = (
            float(np.linalg.norm(center[:2] - robot[:2]))
            if valid_center
            else None
        )
        distance_scale_m = 8.0
        distance_cost = (
            float(np.clip(float(distance_m) / distance_scale_m, 0.0, 1.0))
            if distance_m is not None
            else 1.0
        )
        proximity_utility = float(1.0 - distance_cost)
        uncertainty = fixture_target_uncertainty_breakdown(
            candidate,
            current_frame=current_frame,
        )
        fixture_priority_enabled = normalized_policy in {
            "dream",
            "uncertainty_only",
            "geometry_only",
        }
        if normalized_policy == "dream":
            uncertainty_weight = 0.80
            distance_weight = 0.20
            utility = float(
                uncertainty_weight * uncertainty["total_uncertainty"]
                + distance_weight * proximity_utility
            )
            decision_terms = {
                "uncertainty": float(
                    uncertainty_weight * uncertainty["total_uncertainty"]
                ),
                "proximity": float(distance_weight * proximity_utility),
            }
        elif normalized_policy == "uncertainty_only":
            uncertainty_weight = 1.0
            distance_weight = 0.0
            utility = float(uncertainty["total_uncertainty"])
            decision_terms = {
                "uncertainty": float(uncertainty["total_uncertainty"]),
                "proximity": 0.0,
            }
        elif normalized_policy == "geometry_only":
            uncertainty_weight = 0.0
            distance_weight = 1.0
            utility = proximity_utility
            decision_terms = {
                "uncertainty": 0.0,
                "proximity": float(proximity_utility),
            }
        else:
            # These comparison policies disable fixture-priority navigation in
            # their formal configs.  Preserve deterministic input order if the
            # helper is called for diagnostics, but do not claim a target score.
            uncertainty_weight = 0.0
            distance_weight = 0.0
            utility = 0.0
            decision_terms = {"uncertainty": 0.0, "proximity": 0.0}
        candidate["fixture_target_ranking"] = {
            "schema_version": "dream/fixture-target-ranking/v1",
            "policy": normalized_policy,
            "fixture_priority_enabled": fixture_priority_enabled,
            "ground_truth_used": False,
            "distance_m": distance_m,
            "distance_scale_m": distance_scale_m,
            "distance_cost": distance_cost,
            "proximity_utility": proximity_utility,
            "uncertainty_weight": uncertainty_weight,
            "distance_weight": distance_weight,
            "decision_terms": decision_terms,
            "utility": utility,
            "uncertainty": uncertainty,
            "original_queue_index": int(original_index),
        }
        ranked.append(candidate)

    if normalized_policy in {"dream", "uncertainty_only", "geometry_only"}:
        ranked.sort(
            key=lambda item: (
                -float(item["fixture_target_ranking"]["utility"]),
                float(item["fixture_target_ranking"]["distance_m"])
                if item["fixture_target_ranking"]["distance_m"] is not None
                else float("inf"),
                str(item.get("object_id") or ""),
            )
        )
    for rank, candidate in enumerate(ranked, start=1):
        candidate["fixture_target_ranking"]["rank"] = int(rank)
    return ranked


def fixture_inspection_planning_variants(
    candidate: dict[str, Any],
    *,
    max_history_variants: int = 2,
) -> list[dict[str, Any]]:
    """Return current and robust historical footprints for view planning.

    The world-model node keeps its fused geometry.  Active view planning,
    however, must not become impossible merely because one late semantic
    observation transiently expands that fused AABB across a neighbouring
    fixture.  Historical footprints are observation-derived (never GT), and
    are admitted only when their center and extent are close to the robust
    temporal median.  The current footprint is always attempted first.
    """

    current = dict(candidate)
    current["inspection_planning_footprint"] = {
        "source": "current_fused_fixture_bbox",
        "frame": int(candidate.get("last_seen_frame", -1)),
        "ground_truth_used": False,
    }
    variants = [current]
    history_records: list[dict[str, Any]] = []
    for record in candidate.get("position_history") or []:
        if not isinstance(record, dict):
            continue
        try:
            bbox_min = np.asarray(record.get("bbox_min"), dtype=np.float32).reshape(3)
            bbox_max = np.asarray(record.get("bbox_max"), dtype=np.float32).reshape(3)
            center = np.asarray(record.get("center"), dtype=np.float32).reshape(3)
        except (TypeError, ValueError):
            continue
        extent_xy = bbox_max[:2] - bbox_min[:2]
        if (
            not np.all(np.isfinite(bbox_min))
            or not np.all(np.isfinite(bbox_max))
            or not np.all(np.isfinite(center))
            or np.any(extent_xy <= 0.05)
            or float(bbox_max[2] - bbox_min[2]) <= 0.05
        ):
            continue
        history_records.append(
            {
                "frame": int(record.get("frame", -1)),
                "bbox_min": bbox_min,
                "bbox_max": bbox_max,
                "center": center,
                "extent_xy": extent_xy,
                "area_xy": float(np.prod(extent_xy)),
            }
        )
    if len(history_records) < 3 or int(max_history_variants) <= 0:
        return variants

    centers_xy = np.stack([record["center"][:2] for record in history_records])
    extents_xy = np.stack([record["extent_xy"] for record in history_records])
    areas_xy = np.asarray(
        [record["area_xy"] for record in history_records],
        dtype=np.float32,
    )
    median_center = np.median(centers_xy, axis=0)
    median_extent = np.maximum(np.median(extents_xy, axis=0), 0.10)
    median_area = max(float(np.median(areas_xy)), 0.01)
    latest_frame = max(record["frame"] for record in history_records)
    eligible: list[tuple[float, dict[str, Any]]] = []
    for record in history_records:
        extent_ratio = record["extent_xy"] / median_extent
        area_ratio = float(record["area_xy"]) / median_area
        normalized_center_distance = float(
            np.linalg.norm(
                (record["center"][:2] - median_center) / median_extent
            )
        )
        if (
            np.any(extent_ratio < 0.45)
            or np.any(extent_ratio > 1.80)
            or area_ratio < 0.45
            or area_ratio > 1.80
            or normalized_center_distance > 0.85
        ):
            continue
        extent_deviation = float(
            np.linalg.norm(np.log(np.maximum(extent_ratio, 1e-4)))
        )
        age_tiebreak = 1e-4 * max(0, latest_frame - record["frame"])
        score = normalized_center_distance + 0.65 * extent_deviation + age_tiebreak
        eligible.append((score, record))

    original_bbox_min = list(candidate.get("bbox_min") or [])
    original_bbox_max = list(candidate.get("bbox_max") or [])
    selected_boxes: list[tuple[np.ndarray, np.ndarray]] = []
    for robust_score, record in sorted(eligible, key=lambda item: item[0]):
        if len(variants) > int(max_history_variants):
            break
        bbox_min = record["bbox_min"]
        bbox_max = record["bbox_max"]
        if any(
            float(np.max(np.abs(bbox_min - previous_min))) < 0.05
            and float(np.max(np.abs(bbox_max - previous_max))) < 0.05
            for previous_min, previous_max in selected_boxes
        ):
            continue
        selected_boxes.append((bbox_min, bbox_max))
        variant = dict(candidate)
        variant["center"] = record["center"].astype(float).tolist()
        variant["bbox_min"] = bbox_min.astype(float).tolist()
        variant["bbox_max"] = bbox_max.astype(float).tolist()
        variant["world_model_bbox_min"] = original_bbox_min
        variant["world_model_bbox_max"] = original_bbox_max
        variant["inspection_planning_footprint"] = {
            "source": "robust_position_history_bbox",
            "frame": int(record["frame"]),
            "robust_score": float(robust_score),
            "temporal_median_center_xy": median_center.astype(float).tolist(),
            "temporal_median_extent_xy": median_extent.astype(float).tolist(),
            "ground_truth_used": False,
        }
        variants.append(variant)
    return variants


def defer_transient_fixture_planning_retry(
    *,
    frame_count: int,
    candidate: dict[str, Any],
    recommendation: dict[str, Any],
    deferred_until_frame: dict[str, int],
    retry_interval_frames: int,
) -> dict[str, Any] | None:
    """Rate-limit repeated full-map inspection-view searches.

    A currently unreachable fixture is not a semantic failure: exploration may
    expose a usable side later.  Re-running the camera/LOS search for the same
    fixture on every intervening RGB-D frame is nevertheless wasteful,
    especially when robust historical footprints are also evaluated.  Defer
    the next attempt until the next semantic fixture-update interval while
    leaving the fixture confirmed and pending.
    """

    target_id = str(candidate.get("object_id") or "").strip()
    if not target_id or bool(recommendation.get("ok")):
        return None
    retry_frame = int(frame_count) + max(1, int(retry_interval_frames))
    previous_retry_frame = int(deferred_until_frame.get(target_id, -1))
    deferred_until_frame[target_id] = max(previous_retry_frame, retry_frame)
    return {
        "reason": "transient_inspection_planning_unreachable",
        "deferred_until_frame": int(deferred_until_frame[target_id]),
        "retry_interval_frames": max(1, int(retry_interval_frames)),
        "semantic_target_retained": True,
        "failure_budget_consumed": False,
        "ground_truth_used": False,
    }


def register_fixture_inspection_failure(
    *,
    frame_count: int,
    target_object_id: str,
    active_goal: dict[str, Any],
    goal_xy: list[float] | np.ndarray,
    reason: str,
    goal_distance_m: float,
    failed_viewpoints: dict[str, list[list[float]]],
    failure_totals: dict[str, int],
    failure_records: list[dict[str, Any]],
    deferred_until_frame: dict[str, int],
    cooldown_failure_watermarks: dict[str, int],
    abandoned_fixture_ids: set[str],
    max_viewpoint_attempts: int,
    max_total_failures: int,
    retry_cooldown_frames: int,
    executor_goal_snap_distance_m: float | None = None,
    executor_execution_evidence: dict[str, Any] | None = None,
    capture_contract: dict[str, Any] | None = None,
    planning_exhaustion_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply one fixture failure to every retry/abandon accounting surface.

    Failed viewpoints are cumulative exclusions for the lifetime of a target.
    ``cooldown_failure_watermarks`` separately records how many failures had
    occurred at the last cooldown, so a retry round can start without making
    the planner forget the viewpoints that already failed.
    """

    target_id = str(target_object_id)
    failed = failed_viewpoints.setdefault(target_id, [])
    viewpoint_xy = np.asarray(goal_xy, dtype=np.float32).reshape(-1)
    if viewpoint_xy.size < 2 or not np.all(np.isfinite(viewpoint_xy[:2])):
        raise ValueError("fixture failure goal_xy must contain two finite coordinates")
    failed.append(viewpoint_xy[:2].astype(float).tolist())

    total_failures = int(failure_totals.get(target_id, 0)) + 1
    failure_totals[target_id] = total_failures
    previous_cooldown_watermark = max(
        0,
        min(
            int(cooldown_failure_watermarks.get(target_id, 0)),
            total_failures - 1,
        ),
    )
    failures_since_cooldown = total_failures - previous_cooldown_watermark
    record: dict[str, Any] = {
        "frame": int(frame_count),
        "target_object_id": target_id,
        "goal_id": str(active_goal.get("goal_id") or ""),
        "goal_xyt": list(active_goal.get("goal_xyt") or []),
        "reason": str(reason),
        "goal_distance_m": float(goal_distance_m),
        "attempt": failures_since_cooldown,
        "total_failures": total_failures,
        "failed_viewpoint_count": len(failed),
        "cooldown_failure_watermark_before": previous_cooldown_watermark,
    }
    if executor_goal_snap_distance_m is not None:
        record["executor_goal_snap_distance_m"] = float(executor_goal_snap_distance_m)
    if executor_execution_evidence is not None:
        record["executor_execution_evidence"] = copy.deepcopy(
            executor_execution_evidence
        )
    if capture_contract is not None:
        record["capture_contract"] = dict(capture_contract)
    if planning_exhaustion_evidence is not None:
        record["planning_exhaustion_evidence"] = copy.deepcopy(
            planning_exhaustion_evidence
        )
    cooldown_triggered = False
    if total_failures >= max(1, int(max_total_failures)):
        abandoned_fixture_ids.add(target_id)
        deferred_until_frame.pop(target_id, None)
    elif failures_since_cooldown >= max(1, int(max_viewpoint_attempts)):
        deferred_until_frame[target_id] = int(
            frame_count + max(0, int(retry_cooldown_frames))
        )
        cooldown_failure_watermarks[target_id] = total_failures
        cooldown_triggered = True
    record["cooldown_triggered"] = cooldown_triggered
    record["cooldown_failure_watermark_after"] = int(
        cooldown_failure_watermarks.get(target_id, previous_cooldown_watermark)
    )
    record["abandoned"] = target_id in abandoned_fixture_ids
    failure_records.append(record)
    return record


def next_fixture_viewpoint_attempt_index(
    failure_totals: dict[str, int],
    target_object_id: str,
) -> int:
    """Return a monotonic attempt index independent of cooldown bookkeeping."""

    return max(0, int(failure_totals.get(str(target_object_id), 0))) + 1


def _fixture_xy_bbox(
    item: dict[str, Any],
    *,
    use_association_bbox: bool = True,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return a valid planar fixture bbox.

    Stable association envelopes are useful for recognizing partial revisits,
    but the latest raw bbox remains an independent guard against a historical
    envelope bridging two neighboring fixtures.
    """

    if use_association_bbox:
        bbox_min = item.get("association_bbox_min", item.get("bbox_min"))
        bbox_max = item.get("association_bbox_max", item.get("bbox_max"))
    else:
        bbox_min = item.get("bbox_min")
        bbox_max = item.get("bbox_max")
    if bbox_min is None or bbox_max is None:
        return None
    bbox_min_np = np.asarray(bbox_min[:2], dtype=np.float32)
    bbox_max_np = np.asarray(bbox_max[:2], dtype=np.float32)
    if (
        bbox_min_np.shape != (2,)
        or bbox_max_np.shape != (2,)
        or not np.all(np.isfinite(bbox_min_np))
        or not np.all(np.isfinite(bbox_max_np))
        or np.any(bbox_max_np <= bbox_min_np)
    ):
        return None
    return bbox_min_np, bbox_max_np


def _fixture_xyz_bbox(item: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    bbox_min = item.get("bbox_min")
    bbox_max = item.get("bbox_max")
    if bbox_min is None or bbox_max is None:
        return None
    try:
        lower = np.asarray(bbox_min, dtype=np.float32).reshape(3)
        upper = np.asarray(bbox_max, dtype=np.float32).reshape(3)
    except (TypeError, ValueError):
        return None
    if (
        not np.isfinite(lower).all()
        or not np.isfinite(upper).all()
        or np.any(upper <= lower)
    ):
        return None
    return lower, upper


def fixture_bbox_association_evidence(
    candidate: dict[str, Any],
    track: dict[str, Any],
    *,
    expansion_margin_m: float,
    use_association_bbox: bool = True,
) -> dict[str, float]:
    """Measure whether an observation is a partial view of a tracked fixture.

    The track side deliberately uses a slowly growing association bbox instead of
    the latest observation bbox.  A transient cluster spanning two neighboring
    fixtures therefore cannot erase the spatial evidence that kept them apart.
    """

    candidate_bbox = _fixture_xy_bbox(
        candidate,
        use_association_bbox=use_association_bbox,
    )
    track_bbox = _fixture_xy_bbox(
        track,
        use_association_bbox=use_association_bbox,
    )
    if candidate_bbox is None or track_bbox is None:
        return {
            "raw_intersection_area": 0.0,
            "raw_iou": 0.0,
            "candidate_coverage_raw": 0.0,
            "track_coverage_raw": 0.0,
            "candidate_coverage_expanded": 0.0,
            "track_coverage_expanded": 0.0,
        }

    candidate_min, candidate_max = candidate_bbox
    track_min, track_max = track_bbox
    candidate_area = float(np.prod(candidate_max - candidate_min))
    track_area = float(np.prod(track_max - track_min))

    raw_extent = np.maximum(
        0.0,
        np.minimum(candidate_max, track_max) - np.maximum(candidate_min, track_min),
    )
    raw_intersection = float(np.prod(raw_extent))
    union_area = max(candidate_area + track_area - raw_intersection, 1e-6)

    margin = max(0.0, float(expansion_margin_m))
    expanded_track_min = track_min - margin
    expanded_track_max = track_max + margin
    candidate_in_track_extent = np.maximum(
        0.0,
        np.minimum(candidate_max, expanded_track_max) - np.maximum(candidate_min, expanded_track_min),
    )
    candidate_in_track = float(np.prod(candidate_in_track_extent))

    expanded_candidate_min = candidate_min - margin
    expanded_candidate_max = candidate_max + margin
    track_in_candidate_extent = np.maximum(
        0.0,
        np.minimum(track_max, expanded_candidate_max) - np.maximum(track_min, expanded_candidate_min),
    )
    track_in_candidate = float(np.prod(track_in_candidate_extent))
    return {
        "raw_intersection_area": raw_intersection,
        "raw_iou": raw_intersection / union_area,
        "candidate_coverage_raw": raw_intersection / max(candidate_area, 1e-6),
        "track_coverage_raw": raw_intersection / max(track_area, 1e-6),
        "candidate_coverage_expanded": candidate_in_track / max(candidate_area, 1e-6),
        "track_coverage_expanded": track_in_candidate / max(track_area, 1e-6),
    }


def _fixture_source_obs_ids(candidate: dict[str, Any]) -> list[int] | None:
    """Return normalized source-observation evidence, or None for legacy input."""

    if (
        "source_obs_ids" not in candidate
        and "latest_source_obs_id" not in candidate
    ):
        return None
    values = candidate.get("source_obs_ids")
    raw_values = values if isinstance(values, (list, tuple, set)) else []
    normalized: set[int] = set()
    for value in raw_values:
        try:
            obs_id = int(value)
        except (TypeError, ValueError):
            continue
        if obs_id >= 0:
            normalized.add(obs_id)
    try:
        latest = int(candidate.get("latest_source_obs_id"))
    except (TypeError, ValueError):
        latest = -1
    if latest >= 0:
        normalized.add(latest)
    return sorted(normalized)


_TERMINAL_INSPECTION_PLANNING_REASONS = frozenset(
    {
        "no_reachable_camera_view_with_required_image_margin",
        "no_reachable_camera_view_with_required_projected_area",
        "no_reachable_camera_view_with_required_coverage",
        "no_reachable_camera_view_with_required_contract",
    }
)


def plan_fixture_planning_exhaustion_failure(
    *,
    frame_count: int,
    candidate: dict[str, Any],
    candidate_is_authoritative: bool,
    recommendation: dict[str, Any],
    failure_totals: dict[str, int],
    failure_records: list[dict[str, Any]],
    deferred_until_frame: dict[str, int],
    cooldown_failure_watermarks: dict[str, int],
    abandoned_fixture_ids: set[str],
    active_fixture_goal: dict[str, Any] | None,
    max_total_failures: int,
    max_candidate_age_frames: int,
    min_candidate_confirmations: int,
) -> dict[str, Any] | None:
    """Plan one conservative terminal failure after the real retry budget is spent.

    A planner-only ``ok=False`` result is normally transient: exploration can
    expose another side of the fixture, so it must not consume retry budget.
    The sole exception handled here is the last slot of an already exercised
    failure budget.  Even then, the semantic target must have fresh
    source-observation evidence *after* the latest real failure and the camera
    planner must provide an auditable best candidate proving that no reachable
    candidate satisfies the shared view contract.

    This helper is pure.  The caller applies the returned action through
    :func:`register_fixture_inspection_failure`, which leaves the coarse
    fixture in the world model and records an inspection failure rather than a
    semantic false-positive verdict or inspection success.
    """

    target_id = str(candidate.get("object_id") or "").strip()
    if not target_id or not candidate_is_authoritative:
        return None
    if target_id in abandoned_fixture_ids:
        return None
    if active_fixture_goal is not None:
        return None
    if int(deferred_until_frame.get(target_id, -1)) > int(frame_count):
        return None

    failure_limit = max(1, int(max_total_failures))
    total_failures = max(0, int(failure_totals.get(target_id, 0)))
    # Requiring the exact final slot prevents a zero/low-failure target from
    # being abandoned merely because the currently explored map is incomplete.
    if (
        failure_limit < 3
        or total_failures < 2
        or total_failures != failure_limit - 1
    ):
        return None
    # At least one real retry cooldown must have elapsed.  This supplies a
    # bounded exploration interval between failure rounds instead of treating a
    # burst of local failures as globally exhaustive.
    if int(cooldown_failure_watermarks.get(target_id, 0)) <= 0:
        return None

    prior_failures = [
        record
        for record in failure_records
        if str(record.get("target_object_id") or "") == target_id
        and str(record.get("reason") or "") != "uninspectable_geometry"
        and not isinstance(record.get("planning_exhaustion_evidence"), dict)
    ]
    if len(prior_failures) < total_failures:
        return None
    latest_failure_frame = max(
        (int(record.get("frame", -1)) for record in prior_failures),
        default=-1,
    )

    source_obs_ids = _fixture_source_obs_ids(candidate)
    try:
        last_seen_frame = int(candidate.get("last_seen_frame", -1))
        seen_checks = int(candidate.get("seen_checks", 0))
    except (TypeError, ValueError):
        return None
    candidate_age_frames = int(frame_count) - last_seen_frame
    if (
        not source_obs_ids
        or seen_checks < max(1, int(min_candidate_confirmations))
        or candidate_age_frames < 0
        or candidate_age_frames > max(0, int(max_candidate_age_frames))
        or last_seen_frame <= latest_failure_frame
    ):
        return None

    reason = str(recommendation.get("reason") or "")
    best_candidate_xyt = recommendation.get("best_candidate_xyt")
    best_candidate = recommendation.get("best_candidate")
    counts = recommendation.get("candidate_filter_counts")
    try:
        best_xyt = np.asarray(best_candidate_xyt, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    if (
        recommendation.get("ok") is not False
        or reason not in _TERMINAL_INSPECTION_PLANNING_REASONS
        or recommendation.get("camera_coverage_checked") is not True
        or recommendation.get("line_of_sight_checked") is not True
        or not isinstance(best_candidate, dict)
        or best_candidate.get("contract_valid") is not False
        or not isinstance(counts, dict)
        or int(counts.get("contract_valid_count", -1)) != 0
        or int(counts.get("line_of_sight_valid_count", 0)) <= 0
        or best_xyt.size < 3
        or not np.all(np.isfinite(best_xyt[:3]))
    ):
        return None

    attempt_index = total_failures + 1
    goal_xyt = best_xyt[:3].astype(float).tolist()
    evidence = {
        "schema_version": "dream/fixture-planning-exhaustion/v1",
        "decision": "terminal_uninspectable_geometry",
        "planner_reason": reason,
        "frame": int(frame_count),
        "target_object_id": target_id,
        "prior_real_failures": int(total_failures),
        "max_total_failures": int(failure_limit),
        "candidate_freshness": {
            "authoritative": True,
            "seen_checks": int(seen_checks),
            "last_seen_frame": int(last_seen_frame),
            "age_frames": int(candidate_age_frames),
            "latest_source_obs_id": int(source_obs_ids[-1]),
            "latest_real_failure_frame": int(latest_failure_frame),
            "fresh_evidence_after_latest_real_failure": True,
        },
        "best_candidate_xyt": goal_xyt,
        "best_candidate": copy.deepcopy(best_candidate),
        "original_recommendation": copy.deepcopy(recommendation),
        "outcome_contract": {
            "retains_coarse_fixture": True,
            "semantic_false_rejection": False,
            "inspection_success": False,
            "terminal_inspection_state": "abandoned",
        },
        "ground_truth_used": False,
    }
    return {
        "target_object_id": target_id,
        "reason": "uninspectable_geometry",
        "goal_xy": goal_xyt[:2],
        "active_goal": {
            "goal_id": f"{target_id}:planning_exhausted:{attempt_index}",
            "goal_xyt": goal_xyt,
            "target_object": copy.deepcopy(candidate),
            "source": "fixture_camera_planner_exhaustion",
        },
        "planning_exhaustion_evidence": evidence,
    }


def _aggregate_fixture_observations(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Fuse same-frame fragments assigned to one fixture without double counting a check."""

    if len(candidates) == 1:
        aggregate = dict(candidates[0])
        source_obs_ids = _fixture_source_obs_ids(aggregate)
        if source_obs_ids:
            aggregate["source_obs_ids"] = source_obs_ids
            aggregate["latest_source_obs_id"] = int(source_obs_ids[-1])
        aggregate["same_frame_fragment_count"] = 1
        return aggregate
    weights = np.asarray(
        [max(1.0, float(candidate.get("num_points", 1))) for candidate in candidates],
        dtype=np.float32,
    )
    best = max(
        candidates,
        key=lambda item: (int(item.get("num_points", 0)), float(item.get("confidence", 0.0))),
    )
    aggregate = dict(best)
    centers = np.asarray([candidate["center"] for candidate in candidates], dtype=np.float32)
    aggregate["center"] = np.average(centers, axis=0, weights=weights).astype(float).tolist()

    bbox_mins = [candidate.get("bbox_min") for candidate in candidates]
    bbox_maxs = [candidate.get("bbox_max") for candidate in candidates]
    if all(value is not None for value in bbox_mins + bbox_maxs):
        aggregate["bbox_min"] = np.min(np.asarray(bbox_mins, dtype=np.float32), axis=0).astype(float).tolist()
        aggregate["bbox_max"] = np.max(np.asarray(bbox_maxs, dtype=np.float32), axis=0).astype(float).tolist()

    aggregate["num_points"] = int(sum(int(candidate.get("num_points", 0)) for candidate in candidates))
    aggregate["confidence"] = float(max(float(candidate.get("confidence", 0.0)) for candidate in candidates))
    for key in ("mean_similarity", "mean_score_margin", "support_surface_z"):
        values = [candidate.get(key) for candidate in candidates]
        if all(value is not None for value in values):
            aggregate[key] = float(np.average(np.asarray(values, dtype=np.float32), weights=weights))
    source_obs_evidence = [
        source_obs_ids
        for candidate in candidates
        if (source_obs_ids := _fixture_source_obs_ids(candidate)) is not None
    ]
    if source_obs_evidence:
        aggregate_source_obs_ids = sorted(
            {
                obs_id
                for source_obs_ids in source_obs_evidence
                for obs_id in source_obs_ids
            }
        )
        if aggregate_source_obs_ids:
            aggregate["source_obs_ids"] = aggregate_source_obs_ids
            aggregate["latest_source_obs_id"] = int(
                aggregate_source_obs_ids[-1]
            )
    aggregate["same_frame_fragment_count"] = len(candidates)
    return aggregate


def strong_same_class_containment_evidence(
    outer: dict[str, Any],
    inner: dict[str, Any],
) -> dict[str, Any]:
    """Measure strict raw-box containment without association expansion."""

    evidence: dict[str, Any] = {
        "passed": False,
        "reason": "invalid_geometry",
    }
    if str(outer.get("class_name") or "") != str(inner.get("class_name") or ""):
        evidence["reason"] = "class_mismatch"
        return evidence
    try:
        outer_min = np.asarray(outer["bbox_min"][:3], dtype=np.float64)
        outer_max = np.asarray(outer["bbox_max"][:3], dtype=np.float64)
        inner_min = np.asarray(inner["bbox_min"][:3], dtype=np.float64)
        inner_max = np.asarray(inner["bbox_max"][:3], dtype=np.float64)
        outer_center = np.asarray(outer["center"][:2], dtype=np.float64)
        inner_center = np.asarray(inner["center"][:2], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return evidence
    values = np.concatenate(
        [outer_min, outer_max, inner_min, inner_max, outer_center, inner_center]
    )
    if not np.all(np.isfinite(values)):
        return evidence
    outer_extent = np.maximum(outer_max - outer_min, 0.0)
    inner_extent = np.maximum(inner_max - inner_min, 0.0)
    if np.any(outer_extent <= 1e-6) or np.any(inner_extent <= 1e-6):
        return evidence
    intersection_extent = np.maximum(
        0.0,
        np.minimum(outer_max, inner_max) - np.maximum(outer_min, inner_min),
    )
    axis_inner_coverage = intersection_extent / inner_extent
    intersection_xy = float(np.prod(intersection_extent[:2]))
    intersection_xyz = float(np.prod(intersection_extent))
    outer_xy = float(np.prod(outer_extent[:2]))
    inner_xy = float(np.prod(inner_extent[:2]))
    outer_xyz = float(np.prod(outer_extent))
    inner_xyz = float(np.prod(inner_extent))
    inner_coverage_xy = intersection_xy / max(inner_xy, 1e-6)
    inner_coverage_xyz = intersection_xyz / max(inner_xyz, 1e-6)
    outer_coverage_xy = intersection_xy / max(outer_xy, 1e-6)
    outer_coverage_xyz = intersection_xyz / max(outer_xyz, 1e-6)
    center_distance = float(np.linalg.norm(outer_center - inner_center))
    normalized_center_distance = center_distance / max(
        float(np.linalg.norm(inner_extent[:2])),
        1e-6,
    )
    try:
        support_delta = abs(
            float(outer.get("support_surface_z"))
            - float(inner.get("support_surface_z"))
        )
    except (TypeError, ValueError):
        support_delta = None
    outer_points = max(1, int(outer.get("num_points") or 0))
    inner_points = max(0, int(inner.get("num_points") or 0))
    point_ratio = float(inner_points / outer_points)
    checks = {
        "inner_coverage_xy": inner_coverage_xy >= 0.95,
        "inner_coverage_xyz": inner_coverage_xyz >= 0.95,
        "axis_inner_coverage": bool(np.all(axis_inner_coverage >= 0.95)),
        "outer_coverage_xy": outer_coverage_xy >= 0.25,
        "normalized_center_distance": normalized_center_distance <= 0.55,
        "support_surface_z": support_delta is None or support_delta <= 0.10,
        "point_ratio": point_ratio <= 0.45,
    }
    evidence.update(
        {
            "passed": all(checks.values()),
            "reason": (
                "strong_raw_same_class_containment"
                if all(checks.values())
                else "containment_contract_failed"
            ),
            "checks": checks,
            "inner_coverage_xy": inner_coverage_xy,
            "inner_coverage_xyz": inner_coverage_xyz,
            "outer_coverage_xy": outer_coverage_xy,
            "outer_coverage_xyz": outer_coverage_xyz,
            "axis_inner_coverage": axis_inner_coverage.astype(float).tolist(),
            "center_distance_m": center_distance,
            "normalized_center_distance": normalized_center_distance,
            "support_surface_z_delta_m": support_delta,
            "inner_outer_point_ratio": point_ratio,
            "raw_geometry_only": True,
            "association_expansion_margin_m": 0.0,
        }
    )
    return evidence


def propose_same_birth_fixture_aliases(
    candidates: list[dict[str, Any]],
    tracks: list[dict[str, Any]],
    matched_candidate_to_track: dict[int, int],
    *,
    frame_count: int,
) -> list[dict[str, Any]]:
    """Find narrow temporal duplicate aliases backed by a current raw bbox."""

    observed_track_indices = set(matched_candidate_to_track.values())
    proposals: list[dict[str, Any]] = []
    claimed_duplicates: set[int] = set()
    for candidate_index, canonical_index in sorted(
        matched_candidate_to_track.items()
    ):
        outer = candidates[candidate_index]
        canonical = tracks[canonical_index]
        canonical_id = str(canonical.get("object_id") or "")
        birth_frame = int(canonical.get("first_seen_frame", -1))
        if not canonical_id or birth_frame < 0:
            continue
        for duplicate_index, duplicate in enumerate(tracks):
            if (
                duplicate_index == canonical_index
                or duplicate_index in observed_track_indices
                or duplicate_index in claimed_duplicates
                or str(duplicate.get("class_name") or "")
                != str(canonical.get("class_name") or "")
                or int(duplicate.get("first_seen_frame", -2)) != birth_frame
            ):
                continue
            duplicate_id = str(duplicate.get("object_id") or "")
            if not duplicate_id or duplicate_id == canonical_id:
                continue
            containment = strong_same_class_containment_evidence(
                outer,
                duplicate,
            )
            if not containment["passed"]:
                continue
            proposals.append(
                {
                    "schema_version": "dream/fixture_track_alias/v1",
                    "frame": int(frame_count),
                    "canonical_id": canonical_id,
                    "duplicate_id": duplicate_id,
                    "class_name": str(canonical.get("class_name") or ""),
                    "shared_first_seen_frame": birth_frame,
                    "canonical_last_seen_before_alias": int(
                        canonical.get("last_seen_frame", -1)
                    ),
                    "duplicate_last_seen_before_alias": int(
                        duplicate.get("last_seen_frame", -1)
                    ),
                    "candidate_index": int(candidate_index),
                    "containment": containment,
                    "policy": (
                        "same_birth_frame_same_class_current_raw_strong_"
                        "containment_unobserved_inner_track"
                    ),
                }
            )
            claimed_duplicates.add(duplicate_index)
    return proposals


def _append_fixture_position_history(
    track: dict[str, Any],
    *,
    frame_count: int,
    center: Any,
    bbox_min: Any,
    bbox_max: Any,
    max_entries: int = 64,
) -> None:
    try:
        center_array = np.asarray(center, dtype=np.float32).reshape(3)
        lower = np.asarray(bbox_min, dtype=np.float32).reshape(3)
        upper = np.asarray(bbox_max, dtype=np.float32).reshape(3)
    except (TypeError, ValueError):
        return
    if (
        not np.isfinite(center_array).all()
        or not np.isfinite(lower).all()
        or not np.isfinite(upper).all()
        or np.any(upper < lower)
    ):
        return
    history = [
        dict(item)
        for item in track.get("position_history") or []
        if isinstance(item, dict)
    ]
    record = {
        "frame": int(frame_count),
        "center": center_array.astype(float).tolist(),
        "bbox_min": lower.astype(float).tolist(),
        "bbox_max": upper.astype(float).tolist(),
    }
    if history and int(history[-1].get("frame", -1)) == int(frame_count):
        history[-1] = record
    else:
        history.append(record)
    track["position_history"] = history[-max(2, int(max_entries)) :]


def _fixture_source_jaccard(
    first: dict[str, Any],
    second: dict[str, Any],
) -> float:
    first_ids = set(_fixture_source_obs_ids(first) or [])
    second_ids = set(_fixture_source_obs_ids(second) or [])
    union = first_ids | second_ids
    return len(first_ids & second_ids) / len(union) if union else 0.0


def _fixture_history_min_distance(
    first: dict[str, Any],
    second: dict[str, Any],
) -> float:
    def centers(track: dict[str, Any]) -> list[np.ndarray]:
        values: list[np.ndarray] = []
        for item in track.get("position_history") or []:
            if not isinstance(item, dict):
                continue
            try:
                center = np.asarray(item.get("center"), dtype=np.float32).reshape(3)
            except (TypeError, ValueError):
                continue
            if np.isfinite(center).all():
                values.append(center)
        if not values:
            try:
                center = np.asarray(track.get("center"), dtype=np.float32).reshape(3)
            except (TypeError, ValueError):
                return []
            if np.isfinite(center).all():
                values.append(center)
        return values

    first_centers = centers(first)
    second_centers = centers(second)
    if not first_centers or not second_centers:
        return float("inf")
    return min(
        float(np.linalg.norm(first_center[:2] - second_center[:2]))
        for first_center in first_centers
        for second_center in second_centers
    )


def reconcile_revisit_fixture_track_duplicates(
    tracks: list[dict[str, Any]],
    *,
    frame_count: int,
    classes: set[str],
    aliases: dict[str, str] | None,
    alias_audit: list[dict[str, Any]] | None,
    min_birth_gap_frames: int = 60,
    max_center_distance_m: float = 0.85,
    min_iou_3d: float = 0.25,
    min_footprint_overlap: float = 0.65,
    min_source_observation_jaccard: float = 0.25,
    max_position_history_distance_m: float = 0.45,
) -> list[dict[str, Any]]:
    """Globally merge a later revisit track only under four-way evidence."""

    allowed = {canonical_class_name(value) for value in classes}
    if not allowed or len(tracks) < 2:
        return []
    proposals: list[dict[str, Any]] = []
    removed_ids: set[str] = set()
    ordered_indices = sorted(
        range(len(tracks)),
        key=lambda index: (
            int(tracks[index].get("first_seen_frame", frame_count)),
            str(tracks[index].get("object_id") or ""),
        ),
    )
    for earlier_position, first_index in enumerate(ordered_indices):
        first = tracks[first_index]
        first_id = str(first.get("object_id") or "")
        if not first_id or first_id in removed_ids:
            continue
        first_class = canonical_class_name(first.get("class_name"))
        if first_class not in allowed:
            continue
        first_bbox = _fixture_xyz_bbox(first)
        if first_bbox is None:
            continue
        first_min, first_max = first_bbox
        for second_index in ordered_indices[earlier_position + 1 :]:
            second = tracks[second_index]
            second_id = str(second.get("object_id") or "")
            if (
                not second_id
                or second_id in removed_ids
                or canonical_class_name(second.get("class_name")) != first_class
            ):
                continue
            birth_gap = abs(
                int(second.get("first_seen_frame", frame_count))
                - int(first.get("first_seen_frame", frame_count))
            )
            if birth_gap < max(1, int(min_birth_gap_frames)):
                continue
            second_bbox = _fixture_xyz_bbox(second)
            if second_bbox is None:
                continue
            second_min, second_max = second_bbox
            first_center = np.asarray(first.get("center"), dtype=np.float32)
            second_center = np.asarray(second.get("center"), dtype=np.float32)
            center_distance = float(
                np.linalg.norm(first_center[:2] - second_center[:2])
            )
            iou_3d = float(
                bbox_iou_3d(first_min, first_max, second_min, second_max)
            )
            overlap = fixture_bbox_association_evidence(
                first,
                second,
                expansion_margin_m=0.0,
            )
            footprint_overlap = max(
                float(overlap["candidate_coverage_raw"]),
                float(overlap["track_coverage_raw"]),
            )
            source_jaccard = _fixture_source_jaccard(first, second)
            history_distance = _fixture_history_min_distance(first, second)
            eligible = bool(
                center_distance <= float(max_center_distance_m)
                and history_distance
                <= float(max_position_history_distance_m)
                and source_jaccard
                >= float(min_source_observation_jaccard)
                and (
                    iou_3d >= float(min_iou_3d)
                    or footprint_overlap >= float(min_footprint_overlap)
                )
            )
            if not eligible:
                continue

            canonical, duplicate = (first, second)
            canonical_id, duplicate_id = first_id, second_id
            # Keep the earlier identity because navigation and fine-inspection
            # ledgers may already refer to it, while merging all later evidence.
            if int(second.get("first_seen_frame", frame_count)) < int(
                first.get("first_seen_frame", frame_count)
            ):
                canonical, duplicate = second, first
                canonical_id, duplicate_id = second_id, first_id
            canonical_min = np.minimum(
                np.asarray(canonical["bbox_min"], dtype=np.float32),
                np.asarray(duplicate["bbox_min"], dtype=np.float32),
            )
            canonical_max = np.maximum(
                np.asarray(canonical["bbox_max"], dtype=np.float32),
                np.asarray(duplicate["bbox_max"], dtype=np.float32),
            )
            canonical["bbox_min"] = canonical_min.astype(float).tolist()
            canonical["bbox_max"] = canonical_max.astype(float).tolist()
            canonical["center"] = (
                (canonical_min + canonical_max) * 0.5
            ).astype(float).tolist()
            canonical["source_obs_ids"] = sorted(
                {
                    *(_fixture_source_obs_ids(canonical) or []),
                    *(_fixture_source_obs_ids(duplicate) or []),
                }
            )
            if canonical["source_obs_ids"]:
                canonical["latest_source_obs_id"] = int(
                    canonical["source_obs_ids"][-1]
                )
            canonical["first_seen_frame"] = min(
                int(canonical.get("first_seen_frame", frame_count)),
                int(duplicate.get("first_seen_frame", frame_count)),
            )
            canonical["last_seen_frame"] = max(
                int(canonical.get("last_seen_frame", frame_count)),
                int(duplicate.get("last_seen_frame", frame_count)),
            )
            canonical["seen_checks"] = max(
                int(canonical.get("seen_checks", 1)),
                int(duplicate.get("seen_checks", 1)),
            )
            canonical["num_points"] = max(
                int(canonical.get("num_points", 0)),
                int(duplicate.get("num_points", 0)),
            )
            canonical["confidence"] = max(
                float(canonical.get("confidence", 0.0)),
                float(duplicate.get("confidence", 0.0)),
            )
            histories = [
                dict(item)
                for track in (canonical, duplicate)
                for item in track.get("position_history") or []
                if isinstance(item, dict)
            ]
            canonical["position_history"] = sorted(
                histories,
                key=lambda item: int(item.get("frame", -1)),
            )[-64:]
            canonical["alias_ids"] = sorted(
                {
                    *(
                        str(value)
                        for value in canonical.get("alias_ids") or []
                        if str(value)
                    ),
                    *(
                        str(value)
                        for value in duplicate.get("alias_ids") or []
                        if str(value)
                    ),
                    duplicate_id,
                }
            )
            proposal = {
                "schema_version": "dream/fixture_track_alias/v2",
                "frame": int(frame_count),
                "canonical_id": canonical_id,
                "duplicate_id": duplicate_id,
                "class_name": first_class,
                "birth_gap_frames": int(birth_gap),
                "center_distance_m": center_distance,
                "iou_3d": iou_3d,
                "footprint_overlap": footprint_overlap,
                "source_observation_jaccard": source_jaccard,
                "position_history_min_distance_m": history_distance,
                "policy": (
                    "revisit_global_merge_3d_iou_observation_jaccard_"
                    "position_history"
                ),
                "ground_truth_used": False,
            }
            proposals.append(proposal)
            removed_ids.add(duplicate_id)
            if aliases is not None:
                aliases[duplicate_id] = canonical_id
            if alias_audit is not None:
                alias_audit.append(copy.deepcopy(proposal))

    if removed_ids:
        tracks[:] = [
            track
            for track in tracks
            if str(track.get("object_id") or "") not in removed_ids
        ]
    return proposals


def suppress_late_enclosing_fixture_candidates(
    candidates: list[dict[str, Any]],
    tracks: list[dict[str, Any]],
    *,
    frame_count: int,
    min_track_confirmations: int = 2,
    min_contained_tracks: int = 2,
    min_track_coverage: float = 0.65,
    min_candidate_area_scale: float = 1.20,
    audit: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Reject a late assembly blob that geometrically swallows several fixtures.

    This policy is deliberately class agnostic.  It preserves two or more older,
    independently confirmed same-class instances and rejects only a new broad
    observation whose footprint contains them.  It therefore handles the
    common segmentation failure where neighboring beds, tables, or shelves are
    fused into one assembly without hard-coding any scene or object class.
    """

    if len(tracks) < max(2, int(min_contained_tracks)):
        return list(candidates)
    kept: list[dict[str, Any]] = []
    for candidate in candidates:
        candidate_class = canonical_class_name(candidate.get("class_name"))
        candidate_bbox = _fixture_xy_bbox(
            candidate,
            use_association_bbox=False,
        )
        if not candidate_class or candidate_bbox is None:
            kept.append(candidate)
            continue
        candidate_min, candidate_max = candidate_bbox
        candidate_area = float(np.prod(candidate_max - candidate_min))
        contained: list[dict[str, Any]] = []
        for track in tracks:
            if (
                canonical_class_name(track.get("class_name")) != candidate_class
                or int(track.get("seen_checks", 0))
                < max(1, int(min_track_confirmations))
            ):
                continue
            evidence = fixture_bbox_association_evidence(
                candidate,
                track,
                expansion_margin_m=0.0,
                use_association_bbox=False,
            )
            if float(evidence["track_coverage_raw"]) < float(
                min_track_coverage
            ):
                continue
            track_bbox = _fixture_xy_bbox(
                track,
                use_association_bbox=False,
            )
            if track_bbox is None:
                continue
            track_min, track_max = track_bbox
            contained.append(
                {
                    "object_id": str(track.get("object_id") or ""),
                    "coverage": float(evidence["track_coverage_raw"]),
                    "area": float(np.prod(track_max - track_min)),
                    "first_seen_frame": int(
                        track.get("first_seen_frame", frame_count)
                    ),
                }
            )
        required_count = max(2, int(min_contained_tracks))
        contained = sorted(
            contained,
            key=lambda item: (-item["coverage"], item["object_id"]),
        )
        reference_area = sum(
            float(item["area"]) for item in contained[:required_count]
        )
        suppress = bool(
            len(contained) >= required_count
            and reference_area > 0.0
            and candidate_area
            >= float(min_candidate_area_scale) * reference_area
        )
        if not suppress:
            kept.append(candidate)
            continue
        if audit is not None:
            audit.append(
                {
                    "schema_version": (
                        "dream/enclosing_assembly_candidate_suppression/v1"
                    ),
                    "frame": int(frame_count),
                    "class_name": candidate_class,
                    "candidate_center": candidate.get("center"),
                    "candidate_bbox_min": candidate.get("bbox_min"),
                    "candidate_bbox_max": candidate.get("bbox_max"),
                    "candidate_area_xy_m2": candidate_area,
                    "contained_tracks": contained,
                    "policy": (
                        "preserve_multiple_older_confirmed_instances_"
                        "over_late_enclosing_assembly_blob"
                    ),
                    "ground_truth_used": False,
                }
            )
    return kept


def canonical_fixture_id(
    fixture_id: str,
    aliases: dict[str, str],
) -> str:
    current = str(fixture_id or "")
    seen: set[str] = set()
    while current in aliases and current not in seen:
        seen.add(current)
        current = str(aliases[current])
    return current


def canonicalize_online_fine_feedback(
    feedback: dict[str, Any],
    aliases: dict[str, str],
) -> dict[str, Any]:
    """Normalize worker state after an online fixture track becomes an alias."""

    if not aliases:
        return feedback
    result = dict(feedback)
    for key in (
        "completed_parent_ids",
        "failed_parent_ids",
        "in_progress_parent_ids",
    ):
        result[key] = {
            canonical_fixture_id(str(value), aliases)
            for value in feedback.get(key, set())
        }
    normalized_failures: list[dict[str, Any]] = []
    for item in feedback.get("failed_parent_evidence", []):
        if not isinstance(item, dict):
            continue
        record = dict(item)
        original = str(record.get("target_id") or "")
        canonical = canonical_fixture_id(original, aliases)
        record["target_id"] = canonical
        if original and original != canonical:
            record["aliased_from_target_id"] = original
        normalized_failures.append(record)
    result["failed_parent_evidence"] = normalized_failures
    return result


def canonicalize_fixture_lifecycle_state(
    *,
    aliases: dict[str, str],
    fixture_tracks: list[dict[str, Any]],
    visited_fixtures: list[dict[str, Any]],
    failed_viewpoints: dict[str, list[list[float]]],
    failure_totals: dict[str, int],
    deferred_until_frame: dict[str, int],
    cooldown_failure_watermarks: dict[str, int],
    failure_records: list[dict[str, Any]],
    id_sets: dict[str, set[str]],
) -> dict[str, Any]:
    """Return lifecycle state normalized to canonical fixture IDs."""

    track_by_id = {
        str(track.get("object_id") or ""): track
        for track in fixture_tracks
        if str(track.get("object_id") or "")
    }
    normalized_visited: dict[str, dict[str, Any]] = {}
    for item in visited_fixtures:
        original = str(item.get("object_id") or "")
        canonical = canonical_fixture_id(original, aliases)
        record = {
            **dict(track_by_id.get(canonical, {})),
            **dict(item),
            "object_id": canonical,
        }
        if original and original != canonical:
            record["aliased_from_object_id"] = original
        normalized_visited[canonical] = record

    normalized_failed: dict[str, list[list[float]]] = {}
    for original, goals in failed_viewpoints.items():
        canonical = canonical_fixture_id(str(original), aliases)
        target = normalized_failed.setdefault(canonical, [])
        for goal in goals:
            normalized_goal = [float(value) for value in goal]
            if normalized_goal not in target:
                target.append(normalized_goal)

    normalized_totals: dict[str, int] = {}
    for original, count in failure_totals.items():
        canonical = canonical_fixture_id(str(original), aliases)
        normalized_totals[canonical] = (
            int(normalized_totals.get(canonical, 0)) + int(count)
        )

    normalized_deferred: dict[str, int] = {}
    for original, retry_frame in deferred_until_frame.items():
        canonical = canonical_fixture_id(str(original), aliases)
        normalized_deferred[canonical] = max(
            int(normalized_deferred.get(canonical, 0)),
            int(retry_frame),
        )

    normalized_cooldown_watermarks: dict[str, int] = {}
    for original, watermark in cooldown_failure_watermarks.items():
        canonical = canonical_fixture_id(str(original), aliases)
        normalized_cooldown_watermarks[canonical] = (
            int(normalized_cooldown_watermarks.get(canonical, 0))
            + int(watermark)
        )
    normalized_cooldown_watermarks = {
        target_id: min(
            max(0, int(watermark)),
            max(0, int(normalized_totals.get(target_id, 0))),
        )
        for target_id, watermark in normalized_cooldown_watermarks.items()
    }

    normalized_failure_records: list[dict[str, Any]] = []
    for item in failure_records:
        record = dict(item)
        for key in ("target_id", "target_object_id"):
            original = str(record.get(key) or "")
            if not original:
                continue
            canonical = canonical_fixture_id(original, aliases)
            record[key] = canonical
            if original != canonical:
                record[f"aliased_from_{key}"] = original
        normalized_failure_records.append(record)

    normalized_sets = {
        name: {
            canonical_fixture_id(str(value), aliases)
            for value in values
        }
        for name, values in id_sets.items()
    }
    return {
        "visited_fixtures": list(normalized_visited.values()),
        "failed_viewpoints": normalized_failed,
        "failure_totals": normalized_totals,
        "deferred_until_frame": normalized_deferred,
        "cooldown_failure_watermarks": normalized_cooldown_watermarks,
        "failure_records": normalized_failure_records,
        "id_sets": normalized_sets,
    }


def _update_fixture_association_bbox(
    track: dict[str, Any],
    candidates: list[dict[str, Any]],
    *,
    max_distance_m: float,
) -> None:
    """Grow the trusted bbox only with observations supported by its prior extent."""

    if track.get("association_bbox_min") is None or track.get("association_bbox_max") is None:
        first = next((candidate for candidate in candidates if _fixture_xy_bbox(candidate) is not None), None)
        if first is None:
            return
        track["association_bbox_min"] = list(first["bbox_min"])
        track["association_bbox_max"] = list(first["bbox_max"])

    trusted: list[dict[str, Any]] = []
    track_center = np.asarray(track.get("center", [np.inf, np.inf])[:2], dtype=np.float32)
    for candidate in candidates:
        evidence = fixture_bbox_association_evidence(candidate, track, expansion_margin_m=0.20)
        candidate_center = np.asarray(candidate.get("center", [np.inf, np.inf])[:2], dtype=np.float32)
        distance = float(np.linalg.norm(candidate_center - track_center))
        if evidence["raw_intersection_area"] <= 0.0:
            continue
        if evidence["candidate_coverage_expanded"] >= 0.68 or (
            evidence["track_coverage_expanded"] >= 0.80
            and distance <= float(max_distance_m)
        ):
            trusted.append(candidate)
    if not trusted:
        return

    bbox_mins = [track["association_bbox_min"]] + [candidate["bbox_min"] for candidate in trusted]
    bbox_maxs = [track["association_bbox_max"]] + [candidate["bbox_max"] for candidate in trusted]
    track["association_bbox_min"] = np.min(np.asarray(bbox_mins, dtype=np.float32), axis=0).astype(float).tolist()
    track["association_bbox_max"] = np.max(np.asarray(bbox_maxs, dtype=np.float32), axis=0).astype(float).tolist()


def associate_fixture_tracks(
    candidates: list[dict[str, Any]],
    tracks: list[dict[str, Any]],
    max_distance_m: float,
    *,
    frame_count: int = 0,
    center_update_alpha: float = 0.35,
    single_candidate_per_track_classes: set[str] | None = None,
    aliases: dict[str, str] | None = None,
    alias_audit: list[dict[str, Any]] | None = None,
    revisit_merge_classes: set[str] | None = None,
    revisit_merge_min_birth_gap_frames: int = 60,
    revisit_merge_max_center_distance_m: float = 0.85,
    revisit_merge_min_iou_3d: float = 0.25,
    revisit_merge_min_footprint_overlap: float = 0.65,
    revisit_merge_min_source_jaccard: float = 0.25,
    revisit_merge_max_history_distance_m: float = 0.45,
) -> list[dict[str, Any]]:
    """Assign stable IDs using temporal centers and trusted spatial extents.

    The first pass remains one-to-one so neighboring fixtures keep distinct IDs.
    Unmatched observations may then join an already used track only when their
    bbox is strongly contained by its stable extent; this captures multiple
    DBSCAN fragments of one physical object in a single semantic check.

    Classes with an explicit geometric split prior must remain one-to-one
    within a semantic check. Otherwise a broad early track can absorb every
    later split component through the fragment-containment relaxation, joining
    several adjacent fixtures back together and suppressing their inspections.
    """

    candidates = suppress_late_enclosing_fixture_candidates(
        candidates,
        tracks,
        frame_count=frame_count,
        audit=alias_audit,
    )
    one_to_one_classes = {
        canonical_class_name(value)
        for value in (single_candidate_per_track_classes or set())
    }
    counters: dict[str, int] = {}
    for track in tracks:
        class_name = str(track.get("class_name") or "fixture")
        match = re.search(r"_(\d+)$", str(track.get("object_id") or ""))
        counters[class_name] = max(counters.get(class_name, 0), int(match.group(1)) if match else 0)

    matched_candidate_to_track: dict[int, int] = {}
    classes = sorted({str(candidate.get("class_name") or "fixture") for candidate in candidates})
    for class_name in classes:
        candidate_indices = [
            index
            for index, candidate in enumerate(candidates)
            if str(candidate.get("class_name") or "fixture") == class_name
        ]
        track_indices = [
            index
            for index, track in enumerate(tracks)
            if str(track.get("class_name") or "fixture") == class_name
        ]
        pair_scores: list[tuple[float, float, int, int]] = []
        for candidate_index in candidate_indices:
            center = np.asarray(candidates[candidate_index]["center"][:2], dtype=np.float32)
            for track_index in track_indices:
                track_center = np.asarray(tracks[track_index].get("center", [np.inf, np.inf])[:2])
                distance = float(np.linalg.norm(center - track_center))
                evidence = fixture_bbox_association_evidence(
                    candidates[candidate_index],
                    tracks[track_index],
                    expansion_margin_m=0.20,
                )
                bbox_score = max(
                    evidence["candidate_coverage_expanded"],
                    evidence["track_coverage_expanded"],
                )
                latest_evidence = fixture_bbox_association_evidence(
                    candidates[candidate_index],
                    tracks[track_index],
                    expansion_margin_m=0.20,
                    use_association_bbox=False,
                )
                latest_bbox_score = max(
                    latest_evidence["candidate_coverage_expanded"],
                    latest_evidence["track_coverage_expanded"],
                )
                # A stable envelope may slowly span neighboring instances after
                # partial observations.  It can relax the normal center gate
                # only over a bounded distance and only when the latest raw
                # geometry independently overlaps.  This is class agnostic and
                # preserves nearby partial-view association.
                relaxed_distance_m = 1.5 * float(max_distance_m)
                bbox_match = (
                    evidence["raw_intersection_area"] > 0.0
                    and bbox_score >= 0.55
                    and latest_evidence["raw_intersection_area"] > 0.0
                    and latest_bbox_score >= 0.55
                    and distance <= relaxed_distance_m
                )
                if distance > float(max_distance_m) and not bbox_match:
                    continue
                proximity = max(0.0, 1.0 - distance / max(2.0 * float(max_distance_m), 1e-6))
                score = 2.0 * bbox_score + 0.5 * proximity + 0.25 * evidence["raw_iou"]
                pair_scores.append((score, distance, candidate_index, track_index))
        used_candidates: set[int] = set()
        used_tracks: set[int] = set()
        for _score, _distance, candidate_index, track_index in sorted(
            pair_scores,
            key=lambda value: (-value[0], value[1], value[2], value[3]),
        ):
            if candidate_index in used_candidates or track_index in used_tracks:
                continue
            matched_candidate_to_track[candidate_index] = track_index
            used_candidates.add(candidate_index)
            used_tracks.add(track_index)

        # A physical fixture can produce multiple spatial DBSCAN fragments in one
        # check.  Attach only strongly contained leftovers to an already claimed
        # track; never use this relaxation to collapse two newly observed objects.
        for candidate_index in candidate_indices:
            if candidate_index in used_candidates:
                continue
            if canonical_class_name(class_name) in one_to_one_classes:
                continue
            secondary_matches: list[tuple[float, float, int]] = []
            center = np.asarray(candidates[candidate_index]["center"][:2], dtype=np.float32)
            for track_index in used_tracks:
                track_center = np.asarray(tracks[track_index].get("center", [np.inf, np.inf])[:2])
                distance = float(np.linalg.norm(center - track_center))
                evidence = fixture_bbox_association_evidence(
                    candidates[candidate_index],
                    tracks[track_index],
                    expansion_margin_m=0.20,
                )
                containment = evidence["candidate_coverage_expanded"]
                if (
                    evidence["raw_intersection_area"] > 0.0
                    and containment >= 0.68
                    and distance <= 1.5 * float(max_distance_m)
                ):
                    secondary_matches.append((containment, distance, track_index))
            if secondary_matches:
                _containment, _distance, track_index = min(
                    secondary_matches,
                    key=lambda value: (-value[0], value[1], value[2]),
                )
                matched_candidate_to_track[candidate_index] = track_index
                used_candidates.add(candidate_index)

    alias_proposals = propose_same_birth_fixture_aliases(
        candidates,
        tracks,
        matched_candidate_to_track,
        frame_count=frame_count,
    )
    duplicate_track_ids = {
        str(item["duplicate_id"]) for item in alias_proposals
    }
    if aliases is not None:
        for item in alias_proposals:
            aliases[str(item["duplicate_id"])] = str(item["canonical_id"])
    if alias_audit is not None:
        alias_audit.extend(copy.deepcopy(alias_proposals))

    grouped_candidates: dict[int, list[dict[str, Any]]] = {}
    first_candidate_for_track: dict[int, int] = {}
    new_candidates: list[tuple[int, dict[str, Any]]] = []
    for candidate_index, candidate in enumerate(candidates):
        track_index = matched_candidate_to_track.get(candidate_index)
        if track_index is None:
            new_candidates.append((candidate_index, candidate))
            continue
        grouped_candidates.setdefault(track_index, []).append(candidate)
        first_candidate_for_track.setdefault(track_index, candidate_index)

    associated_with_order: list[tuple[int, dict[str, Any]]] = []
    for track_index, observations in grouped_candidates.items():
        track = tracks[track_index]
        aggregated = _aggregate_fixture_observations(observations)
        candidate_source_obs_ids = _fixture_source_obs_ids(aggregated)
        track_source_obs_ids = _fixture_source_obs_ids(track)
        candidate_latest_source_obs_id = (
            int(candidate_source_obs_ids[-1])
            if candidate_source_obs_ids
            else None
        )
        track_latest_source_obs_id = (
            int(track_source_obs_ids[-1]) if track_source_obs_ids else None
        )
        has_source_freshness = candidate_latest_source_obs_id is not None
        bootstrapping_source_freshness = (
            has_source_freshness and track_latest_source_obs_id is None
        )
        has_new_source_evidence = bool(
            has_source_freshness
            and track_latest_source_obs_id is not None
            and candidate_latest_source_obs_id > track_latest_source_obs_id
        )
        legacy_refresh = not has_source_freshness
        should_refresh_track = bool(
            legacy_refresh
            or bootstrapping_source_freshness
            or has_new_source_evidence
        )
        if should_refresh_track:
            previous_center = np.asarray(
                track.get("center", aggregated["center"]),
                dtype=np.float32,
            )
            alpha = float(np.clip(center_update_alpha, 0.0, 1.0))
            smoothed_center = (
                (1.0 - alpha) * previous_center
                + alpha * np.asarray(aggregated["center"], dtype=np.float32)
            )
            _update_fixture_association_bbox(
                track,
                observations,
                max_distance_m=max_distance_m,
            )
            track.update(
                {
                    key: value
                    for key, value in aggregated.items()
                    if key
                    not in {
                        "object_id",
                        "center",
                        "association_bbox_min",
                        "association_bbox_max",
                        "source_obs_ids",
                        "latest_source_obs_id",
                    }
                }
            )
            track["center"] = smoothed_center.astype(float).tolist()
            aggregated_bbox = _fixture_xyz_bbox(aggregated)
            if aggregated_bbox is not None:
                _append_fixture_position_history(
                    track,
                    frame_count=frame_count,
                    center=aggregated["center"],
                    bbox_min=aggregated_bbox[0],
                    bbox_max=aggregated_bbox[1],
                )
        if has_source_freshness:
            merged_source_obs_ids = sorted(
                {
                    *(track_source_obs_ids or []),
                    *(candidate_source_obs_ids or []),
                }
            )
            track["source_obs_ids"] = merged_source_obs_ids
            track["latest_source_obs_id"] = int(merged_source_obs_ids[-1])
        if (
            has_new_source_evidence
            or (
                legacy_refresh
                and int(track.get("last_seen_frame", -1)) != int(frame_count)
            )
        ):
            track["seen_checks"] = int(track.get("seen_checks", 1)) + 1
            track["last_seen_frame"] = int(frame_count)
        track_aliases = sorted(
            {
                *(
                    str(value)
                    for value in track.get("alias_ids", [])
                    if str(value)
                ),
                *(
                    str(item["duplicate_id"])
                    for item in alias_proposals
                    if str(item["canonical_id"])
                    == str(track.get("object_id") or "")
                ),
            }
        )
        if track_aliases:
            track["alias_ids"] = track_aliases
        associated_with_order.append((first_candidate_for_track[track_index], dict(track)))

    for candidate_index, candidate in new_candidates:
        class_name = str(candidate.get("class_name") or "fixture")
        counters[class_name] = counters.get(class_name, 0) + 1
        track = {
            **candidate,
            "object_id": f"{class_name}_{counters[class_name]}",
            "seen_checks": min(
                2,
                max(1, int(candidate.get("initial_seen_checks", 1))),
            ),
            "first_seen_frame": int(frame_count),
            "last_seen_frame": int(frame_count),
        }
        source_obs_ids = _fixture_source_obs_ids(track)
        if source_obs_ids:
            track["source_obs_ids"] = source_obs_ids
            track["latest_source_obs_id"] = int(source_obs_ids[-1])
        if _fixture_xy_bbox(candidate) is not None:
            track["association_bbox_min"] = list(candidate["bbox_min"])
            track["association_bbox_max"] = list(candidate["bbox_max"])
            _append_fixture_position_history(
                track,
                frame_count=frame_count,
                center=candidate["center"],
                bbox_min=candidate["bbox_min"],
                bbox_max=candidate["bbox_max"],
            )
        tracks.append(track)
        associated_with_order.append((candidate_index, dict(track)))
    if duplicate_track_ids:
        tracks[:] = [
            track
            for track in tracks
            if str(track.get("object_id") or "") not in duplicate_track_ids
        ]
        associated_with_order = [
            (index, track)
            for index, track in associated_with_order
            if str(track.get("object_id") or "") not in duplicate_track_ids
        ]
    revisit_proposals = reconcile_revisit_fixture_track_duplicates(
        tracks,
        frame_count=frame_count,
        classes=revisit_merge_classes or set(),
        aliases=aliases,
        alias_audit=alias_audit,
        min_birth_gap_frames=revisit_merge_min_birth_gap_frames,
        max_center_distance_m=revisit_merge_max_center_distance_m,
        min_iou_3d=revisit_merge_min_iou_3d,
        min_footprint_overlap=revisit_merge_min_footprint_overlap,
        min_source_observation_jaccard=revisit_merge_min_source_jaccard,
        max_position_history_distance_m=(
            revisit_merge_max_history_distance_m
        ),
    )
    revisit_duplicate_ids = {
        str(item["duplicate_id"]) for item in revisit_proposals
    }
    if revisit_duplicate_ids:
        associated_with_order = [
            (index, track)
            for index, track in associated_with_order
            if str(track.get("object_id") or "") not in revisit_duplicate_ids
        ]
    return [track for _index, track in sorted(associated_with_order, key=lambda value: value[0])]


def assign_support_parents(
    candidates: list[dict[str, Any]],
    fixtures: list[dict[str, Any]],
    *,
    horizontal_margin_m: float = 0.25,
    max_nearest_distance_m: float = 1.25,
) -> list[dict[str, Any]]:
    """Attach dynamic observations to support tracks using only predicted geometry."""

    result: list[dict[str, Any]] = []
    for candidate in candidates:
        item = dict(candidate)
        center = np.asarray(item.get("center", [np.nan] * 3), dtype=np.float32)
        candidate_min = np.asarray(item.get("bbox_min", center), dtype=np.float32)
        scored: list[tuple[int, float, dict[str, Any]]] = []
        for fixture in fixtures:
            fixture_center = np.asarray(fixture.get("center", [np.nan] * 3), dtype=np.float32)
            bbox_min = np.asarray(fixture.get("bbox_min", fixture_center), dtype=np.float32)
            bbox_max = np.asarray(fixture.get("bbox_max", fixture_center), dtype=np.float32)
            if not np.all(np.isfinite(center[:2])) or not np.all(np.isfinite(fixture_center[:2])):
                continue
            inside = bool(
                np.all(center[:2] >= bbox_min[:2] - float(horizontal_margin_m))
                and np.all(center[:2] <= bbox_max[:2] + float(horizontal_margin_m))
            )
            horizontal_distance = float(np.linalg.norm(center[:2] - fixture_center[:2]))
            vertical_gap = (
                abs(float(candidate_min[2] - bbox_max[2]))
                if candidate_min.size >= 3 and bbox_max.size >= 3
                else 0.0
            )
            scored.append((0 if inside else 1, horizontal_distance + 0.5 * vertical_gap, fixture))
        if scored:
            inside_rank, distance, parent = min(scored, key=lambda value: (value[0], value[1]))
            if inside_rank == 0 or distance <= float(max_nearest_distance_m):
                item["parent_id"] = str(parent.get("object_id") or "floor_0")
                item["parent_class_name"] = str(parent.get("class_name") or "unknown")
                item["parent_relation"] = "on"
                item["parent_assignment_source"] = "predicted_support_geometry"
        item.setdefault("parent_id", "floor_0")
        item.setdefault("parent_class_name", "floor")
        item.setdefault("parent_relation", "on")
        result.append(item)
    return result


def parse_class_float_map(value: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for item in str(value or "").split(","):
        if not item.strip() or "=" not in item:
            continue
        key, raw = item.split("=", 1)
        result[key.strip().lower()] = float(raw.strip())
    return result


def parse_class_int_map(value: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for item in str(value or "").split(","):
        if not item.strip() or "=" not in item:
            continue
        key, raw = item.split("=", 1)
        result[key.strip().lower()] = int(raw.strip())
    return result


def parse_class_prompt_aliases(value: str) -> dict[str, list[str]]:
    """Parse ``class=prompt|prompt;class=prompt`` mappings.

    Semicolons separate canonical classes so prompts remain free to contain
    spaces.  Canonical labels are automatically included by the scorer.
    """

    result: dict[str, list[str]] = {}
    for item in str(value or "").split(";"):
        if not item.strip() or "=" not in item:
            continue
        key, raw = item.split("=", 1)
        class_name = canonical_class_name(key)
        prompts = [
            prompt.strip().lower()
            for prompt in raw.split("|")
            if prompt.strip()
        ]
        if class_name and prompts:
            result[class_name] = list(dict.fromkeys(prompts))
    return result


def parse_mutually_exclusive_fixture_pairs(value: str) -> set[frozenset[str]]:
    """Parse ``bed:shelf,bed:desk`` into unordered class-conflict pairs."""

    pairs: set[frozenset[str]] = set()
    for item in str(value or "").split(","):
        raw = item.strip()
        if not raw:
            continue
        separator = ":" if ":" in raw else ("|" if "|" in raw else None)
        if separator is None:
            raise ValueError(
                "fixture mutually-exclusive pairs must use class_a:class_b"
            )
        left, right = (
            " ".join(part.strip().lower().replace("_", " ").split())
            for part in raw.split(separator, 1)
        )
        if not left or not right or left == right:
            raise ValueError(f"invalid mutually-exclusive fixture pair: {raw!r}")
        pairs.add(frozenset((left, right)))
    return pairs


def _fixture_class_key(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().replace("_", " ").split())


def _fixture_candidate_matches_existing_track(
    candidate: dict[str, Any],
    track: dict[str, Any],
    *,
    association_distance_m: float,
) -> bool:
    """Mirror the conservative spatial gate used by fixture association."""

    candidate_center = np.asarray(
        candidate.get("center", [np.inf, np.inf])[:2], dtype=np.float32
    )
    track_center = np.asarray(
        track.get("center", [np.inf, np.inf])[:2], dtype=np.float32
    )
    if not np.all(np.isfinite(candidate_center)) or not np.all(
        np.isfinite(track_center)
    ):
        return False
    distance = float(np.linalg.norm(candidate_center - track_center))
    if distance <= float(association_distance_m):
        return True
    evidence = fixture_bbox_association_evidence(
        candidate,
        track,
        expansion_margin_m=0.20,
    )
    return bool(
        evidence["raw_intersection_area"] > 0.0
        and max(
            evidence["candidate_coverage_expanded"],
            evidence["track_coverage_expanded"],
        )
        >= 0.55
        and distance <= 3.0 * float(association_distance_m)
    )


def filter_cross_class_fixture_conflicts(
    candidates: list[dict[str, Any]],
    tracks: list[dict[str, Any]],
    *,
    frame_count: int,
    lifecycle_track_ids: set[str] | None,
    excluded_track_ids: set[str] | None = None,
    mutually_exclusive_pairs: set[frozenset[str]],
    association_distance_m: float,
    stable_min_confirmations: int = 3,
    stable_max_age_frames: int = 60,
    min_candidate_overlap: float = 0.35,
    min_iou: float = 0.12,
    strong_candidate_overlap: float = 0.55,
    overlap_expansion_margin_m: float = 0.10,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reject a late cross-class birth inside a stable incompatible fixture.

    The filter is intentionally asymmetric in time.  A stable or lifecycle-
    backed track wins over a *new* incompatible class proposal with substantial
    footprint overlap.  An already stable same-class track protects its own
    observations, preventing a later competing label from erasing a real object.
    Same-class multiple instances and spatially adjacent non-overlapping objects
    are unaffected.
    """

    lifecycle_ids = {str(value) for value in (lifecycle_track_ids or set())}
    excluded_ids = {str(value) for value in (excluded_track_ids or set())}
    stable_tracks: list[dict[str, Any]] = []
    for track in tracks:
        track_id = str(track.get("object_id") or "")
        # A fixture rejected by independent multi-view VLM evidence must not
        # remain a temporal anchor that suppresses a later, correct class at
        # the same footprint.
        if track_id in excluded_ids:
            continue
        seen_checks = int(track.get("seen_checks", 0))
        age_frames = int(frame_count) - int(
            track.get("last_seen_frame", frame_count)
        )
        lifecycle_backed = bool(track_id and track_id in lifecycle_ids)
        temporally_stable = bool(
            seen_checks >= max(1, int(stable_min_confirmations))
            and age_frames <= max(0, int(stable_max_age_frames))
        )
        if lifecycle_backed or temporally_stable:
            stable_tracks.append(track)

    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for candidate in candidates:
        candidate_class = _fixture_class_key(candidate.get("class_name"))
        stable_same_class = [
            track
            for track in stable_tracks
            if _fixture_class_key(track.get("class_name")) == candidate_class
            and _fixture_candidate_matches_existing_track(
                candidate,
                track,
                association_distance_m=association_distance_m,
            )
        ]
        if stable_same_class:
            kept.append(candidate)
            continue

        conflicts: list[tuple[float, float, int, dict[str, Any], dict[str, float]]] = []
        for track in stable_tracks:
            track_class = _fixture_class_key(track.get("class_name"))
            if frozenset((candidate_class, track_class)) not in mutually_exclusive_pairs:
                continue
            evidence = fixture_bbox_association_evidence(
                candidate,
                track,
                expansion_margin_m=max(0.0, float(overlap_expansion_margin_m)),
            )
            candidate_overlap = float(evidence["candidate_coverage_expanded"])
            raw_iou = float(evidence["raw_iou"])
            substantial_overlap = bool(
                evidence["raw_intersection_area"] > 0.0
                and (
                    candidate_overlap >= float(strong_candidate_overlap)
                    or (
                        candidate_overlap >= float(min_candidate_overlap)
                        and raw_iou >= float(min_iou)
                    )
                )
            )
            if not substantial_overlap:
                continue
            conflicts.append(
                (
                    candidate_overlap,
                    raw_iou,
                    int(track.get("seen_checks", 0)),
                    track,
                    evidence,
                )
            )

        if not conflicts:
            kept.append(candidate)
            continue

        candidate_overlap, raw_iou, _seen, winner, evidence = max(
            conflicts,
            key=lambda item: (item[0], item[1], item[2]),
        )
        candidate_center = np.asarray(
            candidate.get("center", [np.inf, np.inf])[:2], dtype=np.float32
        )
        winner_center = np.asarray(
            winner.get("center", [np.inf, np.inf])[:2], dtype=np.float32
        )
        winner_id = str(winner.get("object_id") or "")
        rejected.append(
            {
                **dict(candidate),
                "rejected": True,
                "rejection_reason": "late_cross_class_spatial_conflict",
                "rejection_stage": "online_fixture_track_birth",
                "rejected_at_frame": int(frame_count),
                "conflicting_track": {
                    "object_id": winner_id,
                    "class_name": winner.get("class_name"),
                    "seen_checks": int(winner.get("seen_checks", 0)),
                    "first_seen_frame": winner.get("first_seen_frame"),
                    "last_seen_frame": winner.get("last_seen_frame"),
                    "lifecycle_backed": winner_id in lifecycle_ids,
                },
                "spatial_conflict": {
                    **{key: float(value) for key, value in evidence.items()},
                    "center_distance_m": float(
                        np.linalg.norm(candidate_center - winner_center)
                    ),
                    "candidate_footprint_overlap_ratio": candidate_overlap,
                    "raw_iou": raw_iou,
                },
                "policy": {
                    "stable_min_confirmations": int(stable_min_confirmations),
                    "stable_max_age_frames": int(stable_max_age_frames),
                    "min_candidate_overlap": float(min_candidate_overlap),
                    "min_iou": float(min_iou),
                    "strong_candidate_overlap": float(strong_candidate_overlap),
                    "overlap_expansion_margin_m": float(
                        overlap_expansion_margin_m
                    ),
                    "same_class_stable_match": False,
                },
                "ground_truth_used": False,
            }
        )
    return kept, rejected


def persistent_fixture_track_ids(
    visited_fixtures: list[dict[str, Any]],
    *,
    additional_ids: set[str] | None = None,
    active_fixture_goal: dict[str, Any] | None = None,
) -> set[str]:
    """Collect confirmed fixture identities that must remain in online history.

    The temporal confirmation window is still allowed to evict ordinary stale
    proposals.  Only identities backed by an explicit controller/inspection
    lifecycle record (visited, captured, completed, deferred, active, etc.) are
    pinned.  ``confirmed_fixture_tracks`` continues to enforce its minimum
    confirmation count, so this helper cannot promote an unconfirmed proposal.
    """

    result = {
        str(item.get("object_id") or "")
        for item in visited_fixtures
        if isinstance(item, dict)
    }
    result.update(str(value or "") for value in (additional_ids or set()))
    active_target = (active_fixture_goal or {}).get("target_object") or {}
    if isinstance(active_target, dict):
        result.add(str(active_target.get("object_id") or ""))
    return result - {""}


def durable_fixture_lifecycle_ids(
    *,
    deferred_until_frame: dict[str, int] | None = None,
    abandoned_fixture_ids: set[str] | None = None,
    pending_capture_ids: set[str] | None = None,
    completed_parent_ids: set[str] | None = None,
    in_progress_parent_ids: set[str] | None = None,
    retry_blocked_parent_ids: set[str] | None = None,
    worker_failed_parent_ids: set[str] | None = None,
    rejected_false_fixture_ids: set[str] | None = None,
) -> set[str]:
    """Return only fixture states that justify durable history retention.

    Local planner/executor failures are intentionally absent from this API.
    Their failed viewpoints and monotonically increasing counters remain useful
    while a candidate is still authoritative, but a pre-capture geometry
    failure alone is not evidence that an aged-out semantic proposal still
    exists.  A cooldown does remain durable until it expires, as do captures,
    worker handoffs, independently verified semantic rejections, and completed
    inspections.
    """

    durable_groups = (
        set((deferred_until_frame or {}).keys()),
        set(pending_capture_ids or set()),
        set(completed_parent_ids or set()),
        set(in_progress_parent_ids or set()),
        set(retry_blocked_parent_ids or set()),
        set(worker_failed_parent_ids or set()),
        set(rejected_false_fixture_ids or set()),
    )
    durable = {
        str(value).strip()
        for group in durable_groups
        for value in group
        if str(value).strip()
    }
    # ``abandoned_fixture_ids`` is populated by the local pre-capture failure
    # counter.  It remains an auditable terminal status while the semantic
    # target is current, but does not by itself prove that an aged-out target
    # should stay in the world model.  If another durable state also exists,
    # that independent state naturally retains the identity.
    locally_abandoned = {
        str(value).strip()
        for value in (abandoned_fixture_ids or set())
        if str(value).strip()
    }
    pre_capture_only_ids = locally_abandoned - durable
    return (durable | locally_abandoned) - pre_capture_only_ids


def current_known_inspection_fixture_ids(
    authoritative_fixture_candidates: list[dict[str, Any]],
    inspection_fixture_classes: list[str],
    *,
    lifecycle_ids: set[str] | list[str] | tuple[str, ...] = (),
) -> set[str]:
    """Recompute known inspection targets from current truth plus lifecycle.

    An ordinary confirmed proposal remains known only while it is present in
    the current authoritative candidate set.  Explicit inspection/controller
    lifecycle state may pin an identity after its visual track ages out.  Pure
    planning attempts are deliberately not an input, so a transient candidate
    cannot block completion forever merely because planning was attempted.
    """

    inspection_classes = {
        str(value).strip().lower()
        for value in inspection_fixture_classes
        if str(value).strip()
    }
    current_ids = {
        str(candidate.get("object_id") or "").strip()
        for candidate in authoritative_fixture_candidates
        if str(candidate.get("object_id") or "").strip()
        and str(candidate.get("class_name") or "").strip().lower()
        in inspection_classes
    }
    explicit_lifecycle_ids = {
        str(value).strip() for value in lifecycle_ids if str(value).strip()
    }
    return current_ids | explicit_lifecycle_ids


def confirmed_fixture_tracks(
    tracks: list[dict[str, Any]],
    *,
    frame_count: int,
    min_confirmations: int,
    max_missed_checks: int,
    check_every: int,
    persistent_track_ids: set[str] | None = None,
    use_probabilistic_memory: bool = False,
) -> list[dict[str, Any]]:
    persistent_ids = persistent_track_ids or set()
    if use_probabilistic_memory:
        return memory_candidates(
            tracks,
            min_confirmations=min_confirmations,
            persistent_track_ids=persistent_ids,
        )
    max_age_frames = max(1, int(max_missed_checks)) * max(1, int(check_every))
    eligible: list[dict[str, Any]] = []
    for track in tracks:
        if int(track.get("seen_checks", 0)) < max(1, int(min_confirmations)):
            continue
        age_frames = int(frame_count) - int(
            track.get("last_seen_frame", frame_count)
        )
        is_recent = age_frames <= max_age_frames
        is_persistent = str(track.get("object_id") or "") in persistent_ids
        if not is_recent and not is_persistent:
            continue
        snapshot = dict(track)
        snapshot["online_track_state"] = (
            "active_confirmation_window" if is_recent else "persistent_history"
        )
        snapshot["missed_age_frames"] = max(0, int(age_frames))
        eligible.append(snapshot)
    return sorted(
        eligible,
        key=lambda item: (
            int(item.get("seen_checks", 0)),
            float(item.get("confidence", 0.0)),
            int(item.get("num_points", 0)),
        ),
        reverse=True,
    )


def online_fixture_graph(
    candidates: list[dict[str, Any]],
    frame_count: int,
    *,
    rejected_false_ids: set[str] | None = None,
) -> dict[str, Any]:
    rejected = {str(value) for value in (rejected_false_ids or set())}
    nodes: dict[str, dict[str, Any]] = {
        "floor_0": {
            "node_id": "floor_0",
            "object_id": "floor_0",
            "class_name": "floor",
            "parent_id": None,
            "parent_relation": None,
            "children": [],
            "source": "canonical_root",
        }
    }
    edges = []
    for candidate in candidates:
        object_id = str(candidate["object_id"])
        rejection_state = (
            {
                "state": "rejected",
                "semantic_state": "rejected",
                "semantic_rejected": True,
                "semantic_rejection_reason": (
                    "two_independent_high_confidence_vlm_fixture_corrections"
                ),
            }
            if object_id in rejected
            else {}
        )
        nodes[object_id] = {
            **candidate,
            **rejection_state,
            "node_id": object_id,
            "parent_id": "floor_0",
            "parent_relation": "on",
            "children": [],
            "source": (
                "online_semantic_fixture_history"
                if candidate.get("online_track_state") == "persistent_history"
                else "online_semantic_fixture_proposal"
            ),
        }
        nodes["floor_0"]["children"].append(object_id)
        edges.append(
            {
                "child_id": object_id,
                "parent_id": "floor_0",
                "relation": "on",
                "confidence": float(candidate.get("confidence", 0.0)),
            }
        )
    return {
        "schema_version": "dream/online_fixture_scene_graph/v1",
        "graph_id": f"simulation_fixture_graph_frame_{frame_count:06d}",
        "root_id": "floor_0",
        "frame": int(frame_count),
        "ground_truth_used": False,
        "semantic_rejection_ids": sorted(rejected),
        "scope": (
            "all configured online fixture classes; the P100 inspection subset is "
            "configured independently; final graph is built from the checkpoint map"
        ),
        "nodes": nodes,
        "edges": edges,
    }


def classify_fixture_inspection_state(
    *,
    known_target_ids: set[str] | list[str] | tuple[str, ...],
    completed_ids: set[str] | list[str] | tuple[str, ...] = (),
    rejected_false_ids: set[str] | list[str] | tuple[str, ...] = (),
    abandoned_ids: set[str] | list[str] | tuple[str, ...] = (),
    deferred_ids: set[str] | list[str] | tuple[str, ...] = (),
    in_progress_ids: set[str] | list[str] | tuple[str, ...] = (),
    pending_capture_ids: set[str] | list[str] | tuple[str, ...] = (),
    retry_blocked_ids: set[str] | list[str] | tuple[str, ...] = (),
    active_id: str | None = None,
) -> dict[str, Any]:
    """Classify inspection closure without confusing scheduling with success.

    ``pending_fixture_inspection_candidates`` intentionally excludes deferred,
    retry-blocked and abandoned targets because none of them can be scheduled
    *right now*.  That filtered list is therefore unsuitable for deciding that
    the world model is complete.  This pure classifier retains every confirmed
    inspection target and gives terminal success only to an executed inspection
    or an explicit false-positive rejection.  Navigation / VLM failures remain
    terminal failures and can only produce a partial run.
    """

    def normalized(values: set[str] | list[str] | tuple[str, ...]) -> set[str]:
        return {str(value).strip() for value in values if str(value).strip()}

    known = normalized(known_target_ids)
    completed = known & normalized(completed_ids)
    # Completion wins over every stale status surface.  A false rejection is
    # accepted only when an upstream algorithm explicitly supplied its ID;
    # this function never infers one from a planner or VLM failure.
    rejected_false = (known & normalized(rejected_false_ids)) - completed
    resolved_success = completed | rejected_false

    terminal_failed = (
        known & normalized(abandoned_ids)
    ) - resolved_success
    in_progress = (
        known
        & (
            normalized(in_progress_ids)
            | normalized(pending_capture_ids)
            | normalized(retry_blocked_ids)
            | ({str(active_id).strip()} if str(active_id or "").strip() else set())
        )
    ) - resolved_success - terminal_failed
    deferred = (
        known & normalized(deferred_ids)
    ) - resolved_success - terminal_failed - in_progress
    unresolved = known - resolved_success
    waiting = unresolved - terminal_failed - in_progress - deferred

    success_complete = not unresolved and not in_progress
    partial_terminal = bool(unresolved) and unresolved == terminal_failed
    return {
        "known_target_ids": sorted(known),
        "completed_ids": sorted(completed),
        "rejected_false_ids": sorted(rejected_false),
        "resolved_success_ids": sorted(resolved_success),
        "terminal_failed_ids": sorted(terminal_failed),
        "in_progress_ids": sorted(in_progress),
        "deferred_ids": sorted(deferred),
        "waiting_ids": sorted(waiting),
        "unresolved_ids": sorted(unresolved),
        "known_target_count": len(known),
        "resolved_success_count": len(resolved_success),
        "terminal_failed_count": len(terminal_failed),
        "in_progress_count": len(in_progress),
        "unresolved_count": len(unresolved),
        "success_complete": bool(success_complete),
        "partial_terminal": bool(partial_terminal),
        "ground_truth_used": False,
    }


def fixture_graph_stability_sample(
    candidates: list[dict[str, Any]],
    *,
    frame_count: int,
) -> dict[str, Any]:
    """Materialize the algorithm-only fixture identity/geometry used for patience."""

    signature: list[list[str]] = []
    centers_xy: dict[str, list[float]] = {}
    for candidate in candidates:
        object_id = str(
            candidate.get("object_id") or candidate.get("node_id") or ""
        ).strip()
        if not object_id:
            continue
        class_name = str(candidate.get("class_name") or "").strip().lower()
        parent_id = str(candidate.get("parent_id") or "floor_0").strip()
        parent_relation = str(
            candidate.get("parent_relation") or "on"
        ).strip().lower()
        center = np.asarray(candidate.get("center"), dtype=np.float64).reshape(-1)
        if center.size >= 2 and np.all(np.isfinite(center[:2])):
            centers_xy[object_id] = center[:2].astype(float).tolist()
        signature.append([object_id, class_name, parent_id, parent_relation])
    signature.sort(key=lambda item: tuple(item))
    return {
        "frame": int(frame_count),
        "signature": signature,
        "centers_xy": centers_xy,
        "ground_truth_used": False,
    }


def fixture_graph_stability(
    samples: list[dict[str, Any]],
    *,
    required_stable_intervals: int = 3,
    max_step_center_shift_m: float = 0.25,
    max_total_center_shift_m: float = 0.30,
) -> dict[str, Any]:
    """Require consecutive identity/relation and center stability.

    ``required_stable_intervals=3`` consumes four fixture-check snapshots.  At
    the hotel profile's 20-frame check cadence this supplies 60 frames of
    hysteresis rather than declaring stability from one attractive snapshot.
    """

    intervals = max(1, int(required_stable_intervals))
    required_samples = intervals + 1
    selected = list(samples[-required_samples:])
    result: dict[str, Any] = {
        "stable": False,
        "required_stable_intervals": intervals,
        "required_sample_count": required_samples,
        "sample_count": len(selected),
        "sample_frames": [int(item.get("frame", -1)) for item in selected],
        "signature_stable": False,
        "empty_graph": False,
        "centers_available": False,
        "max_step_center_shift_m": None,
        "max_total_center_shift_m": None,
        "threshold_step_center_shift_m": float(max_step_center_shift_m),
        "threshold_total_center_shift_m": float(max_total_center_shift_m),
        "ground_truth_used": False,
    }
    if len(selected) < required_samples:
        return result

    signatures = [item.get("signature") or [] for item in selected]
    signature_stable = all(value == signatures[0] for value in signatures[1:])
    result["signature_stable"] = bool(signature_stable)
    if not signature_stable:
        return result

    object_ids = [str(item[0]) for item in signatures[0]]
    # Fail closed for the benchmark's active-inspection profiles: an empty
    # fixture graph may mean the scene is genuinely empty, but it is
    # indistinguishable from complete semantic-detector failure.  It may still
    # be visualized as floor-only, but cannot substantiate a successful
    # autonomous world-model experiment.
    if not object_ids:
        result.update(
            {
                "stable": False,
                "empty_graph": True,
                "centers_available": True,
                "max_step_center_shift_m": 0.0,
                "max_total_center_shift_m": 0.0,
            }
        )
        return result

    centers = [item.get("centers_xy") or {} for item in selected]
    if any(
        any(object_id not in center_map for object_id in object_ids)
        for center_map in centers
    ):
        return result
    result["centers_available"] = True

    step_shifts: list[float] = []
    for previous, current in zip(centers, centers[1:]):
        for object_id in object_ids:
            step_shifts.append(
                float(
                    np.linalg.norm(
                        np.asarray(current[object_id], dtype=np.float64)
                        - np.asarray(previous[object_id], dtype=np.float64)
                    )
                )
            )
    total_shifts = [
        float(
            np.linalg.norm(
                np.asarray(centers[-1][object_id], dtype=np.float64)
                - np.asarray(centers[0][object_id], dtype=np.float64)
            )
        )
        for object_id in object_ids
    ]
    maximum_step = max(step_shifts, default=0.0)
    maximum_total = max(total_shifts, default=0.0)
    result.update(
        {
            "max_step_center_shift_m": float(maximum_step),
            "max_total_center_shift_m": float(maximum_total),
            "stable": bool(
                maximum_step <= float(max_step_center_shift_m)
                and maximum_total <= float(max_total_center_shift_m)
            ),
        }
    )
    return result


def fixture_semantic_stop_state(
    *,
    fixture_checks_required: bool,
    processed_frames: int,
    last_check_frame: int | None,
    fixture_tracks: list[dict[str, Any]],
    fixture_candidate_rejections: list[dict[str, Any]],
    min_confirmations: int,
    check_every: int,
    max_missed_checks: int,
    min_mean_score_margin: float,
    min_candidate_points: int,
    rejected_false_ids: set[str] | None = None,
    aliases: dict[str, str] | None = None,
    verification_required: bool = False,
) -> dict[str, Any]:
    """Summarize bounded, observable semantic uncertainty for auto-stop.

    A provisional track or incompatible-class rejection may postpone stopping
    only until the next semantic check.  Its freshness is advanced solely by a
    new source-observation watermark, and a hard age cap prevents persistent
    ambiguity from blocking forever.  This is intentionally not a GT
    completeness test: an object that produced no semantic evidence is
    unknowable to the online controller.
    """

    processed = int(processed_frames)
    cadence = max(1, int(check_every))
    hard_age_frames = max(
        max(1, int(min_confirmations)),
        max(1, int(max_missed_checks)),
    ) * cadence
    rejected_ids = {str(value) for value in (rejected_false_ids or set())}
    aliases = aliases or {}
    required_margin = max(0.0, float(min_mean_score_margin))
    required_points = max(1, int(min_candidate_points))

    blocking_provisional: list[dict[str, Any]] = []
    blocking_verification: list[dict[str, Any]] = []
    expired_verification: list[dict[str, Any]] = []
    for track in fixture_tracks:
        track_id = canonical_fixture_id(
            str(track.get("object_id") or ""),
            aliases,
        )
        if not track_id or track_id in rejected_ids:
            continue
        seen_checks = int(track.get("seen_checks", 0))
        verification = track.get("online_vlm_verification")
        verification_status = (
            str(verification.get("status") or "")
            if isinstance(verification, dict)
            else ""
        )
        if (
            verification_required
            and seen_checks >= max(1, int(min_confirmations))
            and verification_status
            not in {"accepted", "sensor_accepted", "rejected"}
        ):
            first_seen = int(track.get("first_seen_frame", processed))
            submitted_at = (
                verification.get("submitted_at_frame")
                if isinstance(verification, dict)
                else None
            )
            try:
                verification_started = int(submitted_at)
            except (TypeError, ValueError):
                verification_started = first_seen
            verification_age = max(0, processed - verification_started)
            record = {
                "object_id": track_id,
                "class_name": track.get("class_name"),
                "seen_checks": seen_checks,
                "verification_status": verification_status or "unscheduled",
                "verification_reason": (
                    verification.get("reason")
                    if isinstance(verification, dict)
                    else None
                ),
                "verification_started_frame": verification_started,
                "verification_age_frames": verification_age,
            }
            if verification_age < hard_age_frames:
                blocking_verification.append(record)
            else:
                expired_verification.append(
                    {
                        **record,
                        "expiry_reason": (
                            "bounded_semantic_uncertainty_age_cap"
                        ),
                    }
                )
        if seen_checks >= max(1, int(min_confirmations)):
            continue
        source_obs_ids = _fixture_source_obs_ids(track)
        mean_margin = track.get("mean_score_margin")
        quality_passed = bool(
            source_obs_ids
            and mean_margin is not None
            and np.isfinite(mean_margin)
            and float(mean_margin) >= required_margin
            and int(track.get("num_points", 0)) >= required_points
        )
        if not quality_passed:
            continue
        last_seen = int(track.get("last_seen_frame", -1))
        first_seen = int(track.get("first_seen_frame", last_seen))
        age_frames = processed - last_seen
        total_age_frames = processed - first_seen
        if (
            0 <= age_frames < cadence
            and 0 <= total_age_frames < hard_age_frames
        ):
            blocking_provisional.append(
                {
                    "object_id": track_id,
                    "class_name": track.get("class_name"),
                    "seen_checks": seen_checks,
                    "last_seen_frame": last_seen,
                    "age_frames": age_frames,
                    "first_seen_frame": first_seen,
                    "total_age_frames": total_age_frames,
                    "latest_source_obs_id": int(source_obs_ids[-1]),
                    "num_points": int(track.get("num_points", 0)),
                    "mean_score_margin": float(mean_margin),
                }
            )

    conflict_freshness: dict[str, dict[str, Any]] = {}
    ordered_rejections = sorted(
        (
            item
            for item in fixture_candidate_rejections
            if isinstance(item, dict)
            and item.get("rejection_reason")
            == "late_cross_class_spatial_conflict"
        ),
        key=lambda item: int(item.get("rejected_at_frame", -1)),
    )
    for rejection in ordered_rejections:
        source_obs_ids = _fixture_source_obs_ids(rejection)
        mean_margin = rejection.get("mean_score_margin")
        if (
            not source_obs_ids
            or mean_margin is None
            or not np.isfinite(mean_margin)
            or float(mean_margin) < required_margin
            or int(rejection.get("num_points", 0)) < required_points
        ):
            continue
        conflicting_track = rejection.get("conflicting_track") or {}
        conflicting_track_id = canonical_fixture_id(
            str(conflicting_track.get("object_id") or ""),
            aliases,
        )
        candidate_class = _fixture_class_key(
            rejection.get("class_name")
        )
        if not candidate_class or not conflicting_track_id:
            continue
        conflict_key = f"{candidate_class}:{conflicting_track_id}"
        watermark = int(source_obs_ids[-1])
        rejected_at_frame = int(rejection.get("rejected_at_frame", -1))
        previous = conflict_freshness.get(conflict_key)
        if previous is not None and watermark <= int(
            previous["latest_source_obs_id"]
        ):
            continue
        conflict_freshness[conflict_key] = {
            "conflict_key": conflict_key,
            "candidate_class": candidate_class,
            "conflicting_track_id": conflicting_track_id,
            "first_fresh_frame": (
                rejected_at_frame
                if previous is None
                else int(previous["first_fresh_frame"])
            ),
            "last_fresh_frame": rejected_at_frame,
            "latest_source_obs_id": watermark,
            "num_points": int(rejection.get("num_points", 0)),
            "mean_score_margin": float(mean_margin),
        }

    blocking_conflicts: list[dict[str, Any]] = []
    for hypothesis in conflict_freshness.values():
        age_frames = processed - int(hypothesis["last_fresh_frame"])
        total_age_frames = processed - int(hypothesis["first_fresh_frame"])
        if (
            0 <= age_frames < cadence
            and 0 <= total_age_frames < hard_age_frames
        ):
            blocking_conflicts.append(
                {
                    **hypothesis,
                    "age_frames": age_frames,
                    "total_age_frames": total_age_frames,
                }
            )

    check_fresh = bool(
        not fixture_checks_required
        or (
            last_check_frame is not None
            and int(last_check_frame) == processed
        )
    )
    blocking_provisional.sort(key=lambda item: item["object_id"])
    blocking_conflicts.sort(key=lambda item: item["conflict_key"])
    blocking_verification.sort(key=lambda item: item["object_id"])
    expired_verification.sort(key=lambda item: item["object_id"])
    ready = bool(
        check_fresh
        and not blocking_provisional
        and not blocking_conflicts
        and not blocking_verification
    )
    return {
        "ready": ready,
        "check_fresh": check_fresh,
        "fixture_checks_required": bool(fixture_checks_required),
        "last_check_frame": (
            None if last_check_frame is None else int(last_check_frame)
        ),
        "check_lag_frames": (
            None
            if last_check_frame is None
            else max(0, processed - int(last_check_frame))
        ),
        "blocking_provisional_ids": [
            item["object_id"] for item in blocking_provisional
        ],
        "blocking_provisional_tracks": blocking_provisional,
        "blocking_conflict_keys": [
            item["conflict_key"] for item in blocking_conflicts
        ],
        "blocking_cross_class_conflicts": blocking_conflicts,
        "blocking_verification_ids": [
            item["object_id"] for item in blocking_verification
        ],
        "blocking_verifications": blocking_verification,
        "expired_verification_ids": [
            item["object_id"] for item in expired_verification
        ],
        "expired_verifications": expired_verification,
        "thresholds": {
            "check_every_frames": cadence,
            "hard_max_hypothesis_age_frames": hard_age_frames,
            "min_confirmations": max(1, int(min_confirmations)),
            "min_mean_score_margin": required_margin,
            "min_candidate_points": required_points,
        },
        "ground_truth_used": False,
    }


def world_model_stop_decision(
    *,
    auto_stop: bool,
    processed_frames: int,
    min_frames: int,
    settled_exploration_frames: int,
    required_settled_exploration_frames: int,
    explored_growth_ratio: float | None,
    max_explored_growth_ratio: float,
    semantic_growth_ratio_abs: float | None,
    max_semantic_growth_ratio_abs: float,
    frontier_density: float | None,
    max_frontier_density: float,
    no_valid_frontier_streak: int,
    no_valid_frontier_frames: int,
    fixture_graph_state: dict[str, Any],
    inspection_state: dict[str, Any],
    fixture_semantic_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return an auditable success/partial/no-stop decision without GT."""

    enough_frames = int(processed_frames) >= max(1, int(min_frames))
    enough_settling = int(settled_exploration_frames) >= max(
        1, int(required_settled_exploration_frames)
    )
    growth_available = (
        explored_growth_ratio is not None
        and semantic_growth_ratio_abs is not None
    )
    growth_stable = bool(
        growth_available
        and abs(float(explored_growth_ratio))
        <= float(max_explored_growth_ratio)
        and float(semantic_growth_ratio_abs)
        <= float(max_semantic_growth_ratio_abs)
    )
    density_stable = bool(
        frontier_density is not None
        and float(frontier_density) <= float(max_frontier_density)
    )
    frontier_exhausted = int(no_valid_frontier_streak) >= max(
        1, int(no_valid_frontier_frames)
    )
    frontier_stable = density_stable or frontier_exhausted
    map_converged = bool(
        enough_frames and enough_settling and growth_stable and frontier_stable
    )
    graph_stable = bool(fixture_graph_state.get("stable"))
    fixture_graph_empty = bool(fixture_graph_state.get("empty_graph"))
    in_progress = list(inspection_state.get("in_progress_ids") or [])
    unresolved = list(inspection_state.get("unresolved_ids") or [])
    inspection_success = bool(inspection_state.get("success_complete"))
    inspection_partial_terminal = bool(
        inspection_state.get("partial_terminal")
    )
    fixture_semantic_state = fixture_semantic_state or {
        "ready": True,
        "check_fresh": True,
        "blocking_provisional_ids": [],
        "blocking_conflict_keys": [],
        "ground_truth_used": False,
    }
    fixture_semantic_ready = bool(
        fixture_semantic_state.get("ready", True)
    )
    fixture_semantic_check_fresh = bool(
        fixture_semantic_state.get("check_fresh", True)
    )
    fixture_checks_required = bool(
        fixture_semantic_state.get("fixture_checks_required", False)
    )

    stop = False
    success = False
    completion_status = "running"
    reason = "world_model_not_converged"
    if bool(auto_stop) and map_converged and not in_progress:
        if (
            fixture_checks_required
            and fixture_graph_empty
            and fixture_semantic_ready
            and fixture_semantic_check_fresh
        ):
            # A configured fixture search that has exhausted navigation and
            # map growth without confirming any fixture is a terminal,
            # auditable partial failure.  Treating an empty graph as merely
            # "unstable" made bounded runs repeat an identical stationary
            # frame until the hard frame limit, hiding the actual failure.
            stop = True
            success = False
            completion_status = "partial_failure"
            reason = "map_converged_without_confirmed_fixtures"
        elif not graph_stable:
            reason = "fixture_graph_not_stable"
        elif not fixture_semantic_ready:
            reason = (
                "fixture_semantic_check_stale"
                if not fixture_semantic_check_fresh
                else "recent_unresolved_fixture_hypotheses"
            )
        elif inspection_success:
            stop = True
            success = True
            completion_status = "success"
            reason = "world_model_converged"
        elif inspection_partial_terminal:
            # Only genuinely terminal inspection failures may end a converged
            # run as partial.  Deferred or waiting targets still have a legal
            # retry path and must not be sacrificed merely to shorten runtime.
            stop = True
            completion_status = "partial_failure"
            reason = "map_converged_with_unresolved_inspections"

    return {
        "stop": bool(stop),
        "success": bool(success),
        "completion_status": completion_status,
        "reason": reason,
        "map_converged": bool(map_converged),
        "fixture_graph_stable": bool(graph_stable),
        "fixture_semantic_state": fixture_semantic_state,
        "inspection_success_complete": bool(inspection_success),
        "unresolved_inspection_ids": unresolved,
        "conditions": {
            "auto_stop": bool(auto_stop),
            "enough_frames": bool(enough_frames),
            "enough_settled_exploration": bool(enough_settling),
            "growth_available": bool(growth_available),
            "growth_stable": bool(growth_stable),
            "frontier_density_stable": bool(density_stable),
            "frontier_exhausted": bool(frontier_exhausted),
            "fixture_semantic_ready": bool(fixture_semantic_ready),
            "fixture_semantic_check_fresh": bool(
                fixture_semantic_check_fresh
            ),
            "fixture_checks_required": bool(fixture_checks_required),
            "fixture_graph_empty": bool(fixture_graph_empty),
            "no_recent_unresolved_fixture_hypotheses": not bool(
                fixture_semantic_state.get("blocking_provisional_ids")
                or fixture_semantic_state.get("blocking_conflict_keys")
                or fixture_semantic_state.get("blocking_verification_ids")
            ),
            "no_inspection_in_progress": not bool(in_progress),
            "inspection_partial_terminal": bool(
                inspection_partial_terminal
            ),
        },
        "metrics": {
            "processed_frames": int(processed_frames),
            "settled_exploration_frames": int(settled_exploration_frames),
            "explored_growth_ratio": explored_growth_ratio,
            "semantic_growth_ratio_abs": semantic_growth_ratio_abs,
            "frontier_density": frontier_density,
            "no_valid_frontier_streak": int(no_valid_frontier_streak),
        },
        "thresholds": {
            "min_frames": int(min_frames),
            "required_settled_exploration_frames": int(
                required_settled_exploration_frames
            ),
            "max_explored_growth_ratio": float(max_explored_growth_ratio),
            "max_semantic_growth_ratio_abs": float(
                max_semantic_growth_ratio_abs
            ),
            "max_frontier_density": float(max_frontier_density),
            "no_valid_frontier_frames": int(no_valid_frontier_frames),
        },
        "ground_truth_used": False,
    }


def build_rerun_relation_graph_snapshot(
    fixture_candidates: list[dict[str, Any]] | None,
    dynamic_memory_tracks: list[dict[str, Any]] | None,
    *,
    navigation_command: dict[str, Any] | None = None,
    visited_fixtures: list[dict[str, Any]] | None = None,
    fine_completed_parent_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Build a display-only online relation graph for the Rerun views."""

    active_target = (navigation_command or {}).get("target_object") or {}
    active_target_id = str(
        active_target.get("object_id")
        or (navigation_command or {}).get("object_id")
        or ""
    )
    fixture_memory = [dict(item) for item in (fixture_candidates or [])]
    fixture_memory.extend(dict(item) for item in (visited_fixtures or []))
    if active_target_id:
        fixture_memory.append(dict(active_target))
    fixtures = sorted(
        fixture_memory,
        key=lambda item: str(item.get("object_id") or item.get("class_name") or ""),
    )
    fine_objects = sorted(
        (dict(item) for item in (dynamic_memory_tracks or [])),
        key=lambda item: str(item.get("object_id") or item.get("class_name") or ""),
    )
    visited_ids = {
        str(item.get("object_id"))
        for item in (visited_fixtures or [])
        if item.get("object_id")
    }
    verified_fine_parent_ids = {
        str(item.get("parent_id") or "")
        for item in fine_objects
        if item.get("parent_id")
        and (
            item.get("vlm_verified") is True
            or item.get("source") == "verified_active_fine_inspection"
        )
    }
    completed_fine_parent_ids = set(fine_completed_parent_ids or set())
    node_ids = ["floor_0"]
    positions: list[list[float]] = [[0.0, 2.0]]
    colors: list[list[int]] = [[150, 150, 150]]
    labels = ["floor\nfloor_0 · root"]
    radii = [1.15]
    edges: list[tuple[str, str]] = []
    edge_relations: list[str] = []
    node_kinds: dict[str, str] = {"floor_0": "floor"}
    node_class_names: dict[str, str] = {"floor_0": "floor"}
    node_statuses: dict[str, str] = {"floor_0": "root"}
    node_parent_ids: dict[str, str | None] = {"floor_0": None}
    node_parent_relations: dict[str, str | None] = {"floor_0": None}
    known_fixture_ids: set[str] = set()
    fixture_x: dict[str, float] = {}

    unique_fixtures: list[tuple[str, dict[str, Any]]] = []
    for index, fixture in enumerate(fixtures, start=1):
        object_id = str(
            fixture.get("object_id")
            or f"{fixture.get('class_name') or 'fixture'}_{index}"
        )
        if object_id == "floor_0" or object_id in known_fixture_ids:
            continue
        known_fixture_ids.add(object_id)
        unique_fixtures.append((object_id, fixture))

    fixture_count = len(unique_fixtures)
    for index, (object_id, fixture) in enumerate(unique_fixtures):
        x = 2.4 * (index - (fixture_count - 1) / 2.0)
        fixture_x[object_id] = x
        class_name = str(fixture.get("class_name") or "fixture")
        memory_state = str(
            fixture.get("memory_state")
            or fixture.get("semantic_state")
            or "confirmed"
        )
        existence_probability = fixture.get("existence_probability")
        probability_text = (
            f" p={float(existence_probability):.2f}"
            if existence_probability is not None
            else ""
        )
        if object_id == active_target_id:
            status = f"ACTIVE P100 · {memory_state}{probability_text}"
            color = [255, 190, 0]
        elif object_id in verified_fine_parent_ids:
            status = f"FINE INSPECTED · {memory_state}{probability_text}"
            color = [70, 205, 115]
        elif object_id in completed_fine_parent_ids:
            status = (
                f"FINE COMPLETE (0 NODES) · {memory_state}{probability_text}"
            )
            color = [70, 205, 115]
        elif object_id in visited_ids:
            status = (
                f"CAPTURED / FINE PENDING · {memory_state}{probability_text}"
            )
            color = [120, 190, 90]
        elif memory_state == "stale":
            status = f"stale memory{probability_text}"
            color = [145, 155, 170]
        elif memory_state == "persistent":
            status = f"persistent memory{probability_text}"
            color = [70, 205, 115]
        else:
            status = f"confirmed{probability_text}"
            color = [0, 185, 235]
        node_ids.append(object_id)
        positions.append([x, 0.0])
        colors.append(color)
        labels.append(f"{class_name}\n{object_id} · {status}\non floor_0")
        radii.append(1.05)
        node_kinds[object_id] = "fixture"
        node_class_names[object_id] = class_name
        node_statuses[object_id] = status
        node_parent_ids[object_id] = "floor_0"
        node_parent_relations[object_id] = "on"
        edges.append((object_id, "floor_0"))
        edge_relations.append("on")

    used_node_ids = set(node_ids)
    fine_groups: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for index, track in enumerate(fine_objects, start=1):
        raw_object_id = str(
            track.get("object_id")
            or f"{track.get('class_name') or 'fine_object'}_{index}"
        )
        graph_node_id = raw_object_id
        if graph_node_id in used_node_ids:
            graph_node_id = f"fine::{raw_object_id}"
        suffix = 2
        while graph_node_id in used_node_ids:
            graph_node_id = f"fine::{raw_object_id}::{suffix}"
            suffix += 1
        used_node_ids.add(graph_node_id)
        requested_parent = str(track.get("parent_id") or "floor_0")
        parent_id = requested_parent if requested_parent in known_fixture_ids else "floor_0"
        fine_groups.setdefault(parent_id, []).append((graph_node_id, track))

    for parent_id in sorted(fine_groups):
        group = fine_groups[parent_id]
        parent_x = fixture_x.get(parent_id, 0.0)
        for index, (graph_node_id, track) in enumerate(group):
            x = parent_x + 1.25 * (index - (len(group) - 1) / 2.0)
            raw_object_id = str(track.get("object_id") or graph_node_id)
            class_name = str(track.get("class_name") or "fine object")
            relation = str(track.get("parent_relation") or "on")
            displayed_parent = str(track.get("parent_id") or "floor_0")
            if parent_id == "floor_0" and displayed_parent != "floor_0":
                displayed_parent = "floor_0 (parent unconfirmed)"
            seen_checks = max(1, int(track.get("seen_checks", 1)))
            node_ids.append(graph_node_id)
            positions.append([x, -2.0])
            colors.append([230, 105, 205])
            labels.append(
                f"{class_name}\n{raw_object_id} · fine ({seen_checks} views)\n"
                f"{relation} {displayed_parent}"
            )
            radii.append(0.88)
            node_kinds[graph_node_id] = "fine"
            node_class_names[graph_node_id] = class_name
            # Keep the raster-view text ASCII: OpenCV's built-in font does not
            # contain the middle-dot glyph used by the native graph label.
            node_statuses[graph_node_id] = f"fine | {seen_checks} views"
            node_parent_ids[graph_node_id] = parent_id
            node_parent_relations[graph_node_id] = relation
            edges.append((graph_node_id, parent_id))
            edge_relations.append(relation)

    return {
        "node_ids": node_ids,
        "positions": positions,
        "colors": colors,
        "labels": labels,
        "radii": radii,
        "edges": edges,
        "edge_relations": edge_relations,
        # The deterministic hierarchy renderer uses these fields instead of
        # asking GraphView's force-directed layout to infer the scene levels.
        "node_kinds": node_kinds,
        "node_class_names": node_class_names,
        "node_statuses": node_statuses,
        "node_parent_ids": node_parent_ids,
        "node_parent_relations": node_parent_relations,
    }


def build_rerun_relation_hierarchy_layout(
    graph: dict[str, Any],
    *,
    min_width: int = 960,
    max_fixture_groups_per_row: int = 2,
) -> dict[str, Any]:
    """Lay out floor -> fixture -> fine-object nodes deterministically.

    This is deliberately independent of Rerun.  Native ``GraphView`` uses a
    force-directed layout and can collapse several similarly connected nodes
    onto each other.  Every semantic level has exactly one horizontal row:
    floor, all fixtures, then all fine objects.  The canvas grows horizontally
    instead of wrapping a level, and each fixture's fine objects remain in the
    same local horizontal group as their parent.

    ``max_fixture_groups_per_row`` is retained for call-site compatibility but
    intentionally ignored.  A hierarchy level must never wrap merely because
    the Rerun panel is narrow; users can zoom or pan the wider image instead.
    """

    del max_fixture_groups_per_row

    node_ids = [str(value) for value in graph.get("node_ids", [])]
    kinds = {str(key): str(value) for key, value in graph.get("node_kinds", {}).items()}
    class_names = {
        str(key): str(value) for key, value in graph.get("node_class_names", {}).items()
    }
    statuses = {
        str(key): str(value) for key, value in graph.get("node_statuses", {}).items()
    }
    parent_ids = {
        str(key): (None if value is None else str(value))
        for key, value in graph.get("node_parent_ids", {}).items()
    }
    parent_relations = {
        str(key): (None if value is None else str(value))
        for key, value in graph.get("node_parent_relations", {}).items()
    }
    root_id = "floor_0" if "floor_0" in node_ids else (node_ids[0] if node_ids else "floor_0")
    fixture_ids = [node_id for node_id in node_ids if kinds.get(node_id) == "fixture"]
    fine_ids = [node_id for node_id in node_ids if kinds.get(node_id) == "fine"]

    children_by_fixture: dict[str, list[str]] = {fixture_id: [] for fixture_id in fixture_ids}
    orphan_fine_ids: list[str] = []
    for fine_id in fine_ids:
        parent_id = parent_ids.get(fine_id)
        if parent_id in children_by_fixture:
            children_by_fixture[parent_id].append(fine_id)
        else:
            orphan_fine_ids.append(fine_id)
    for child_ids in children_by_fixture.values():
        child_ids.sort()
    orphan_fine_ids.sort()

    # Orphaned fine tracks are still rendered on level three.  A display-only
    # placeholder makes the missing support assignment explicit without
    # changing the online graph or navigation controller.
    display_fixture_ids = list(fixture_ids)
    virtual_parent_id = "__unassigned_support__"
    if orphan_fine_ids:
        display_fixture_ids.append(virtual_parent_id)
        children_by_fixture[virtual_parent_id] = orphan_fine_ids

    fine_card_width = 196
    fine_card_height = 78
    fine_column_gap = 24
    group_padding = 28
    fixture_card_width = 270
    fixture_card_height = 84
    group_gap = 38
    canvas_margin = 56

    def group_width(fixture_id: str) -> int:
        child_count = len(children_by_fixture.get(fixture_id, []))
        fine_columns = max(1, child_count)
        child_width = (
            fine_columns * fine_card_width + (fine_columns - 1) * fine_column_gap
        )
        return max(
            fixture_card_width + 2 * group_padding,
            child_width + 2 * group_padding,
        )

    group_widths = {
        fixture_id: group_width(fixture_id) for fixture_id in display_fixture_ids
    }
    content_width = sum(group_widths.values()) + group_gap * max(
        0, len(display_fixture_ids) - 1
    )
    width = max(int(min_width), content_width + 2 * canvas_margin)
    root_card_width = 290
    root_card_height = 86
    root_top = 82
    fixture_top = 250
    fine_top = 456
    has_fine_nodes = bool(fine_ids)
    height = 620 if has_fine_nodes else 430

    root_bbox = (
        width // 2 - root_card_width // 2,
        root_top,
        width // 2 + root_card_width // 2,
        root_top + root_card_height,
    )
    nodes: dict[str, dict[str, Any]] = {
        root_id: {
            "node_id": root_id,
            "kind": "floor",
            "class_name": class_names.get(root_id, "floor"),
            "status": statuses.get(root_id, "root"),
            "parent_id": None,
            "relation": None,
            "bbox": root_bbox,
            "center": ((root_bbox[0] + root_bbox[2]) // 2, (root_bbox[1] + root_bbox[3]) // 2),
            "virtual": False,
        }
    }
    groups: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    fixture_centers: list[tuple[str, int, int]] = []
    current_x = (width - content_width) // 2 if display_fixture_ids else canvas_margin
    group_top = fixture_top - group_padding
    group_bottom = (
        fine_top + fine_card_height + group_padding
        if has_fine_nodes
        else fixture_top + fixture_card_height + group_padding
    )
    for fixture_id in display_fixture_ids:
        local_group_width = group_widths[fixture_id]
        group_bbox = (
            current_x,
            group_top,
            current_x + local_group_width,
            group_bottom,
        )
        fixture_left = current_x + (local_group_width - fixture_card_width) // 2
        fixture_bbox = (
            fixture_left,
            fixture_top,
            fixture_left + fixture_card_width,
            fixture_top + fixture_card_height,
        )
        is_virtual = fixture_id == virtual_parent_id
        nodes[fixture_id] = {
            "node_id": fixture_id,
            "kind": "fixture",
            "class_name": (
                "unassigned support"
                if is_virtual
                else class_names.get(fixture_id, "fixture")
            ),
            "status": (
                "display bucket"
                if is_virtual
                else statuses.get(fixture_id, "confirmed")
            ),
            "parent_id": root_id,
            "relation": (
                "unassigned"
                if is_virtual
                else parent_relations.get(fixture_id, "on")
            ),
            "bbox": fixture_bbox,
            "center": (
                (fixture_bbox[0] + fixture_bbox[2]) // 2,
                (fixture_bbox[1] + fixture_bbox[3]) // 2,
            ),
            "virtual": is_virtual,
        }
        fixture_centers.append(
            (fixture_id, nodes[fixture_id]["center"][0], fixture_bbox[1])
        )

        child_ids = children_by_fixture.get(fixture_id, [])
        child_block_width = (
            len(child_ids) * fine_card_width
            + max(0, len(child_ids) - 1) * fine_column_gap
        )
        child_start_x = current_x + (local_group_width - child_block_width) // 2
        for child_index, child_id in enumerate(child_ids):
            child_left = child_start_x + child_index * (
                fine_card_width + fine_column_gap
            )
            child_bbox = (
                child_left,
                fine_top,
                child_left + fine_card_width,
                fine_top + fine_card_height,
            )
            nodes[child_id] = {
                "node_id": child_id,
                "kind": "fine",
                "class_name": class_names.get(child_id, "fine object"),
                "status": statuses.get(child_id, "fine"),
                "parent_id": fixture_id,
                "relation": parent_relations.get(child_id, "on"),
                "bbox": child_bbox,
                "center": (
                    (child_bbox[0] + child_bbox[2]) // 2,
                    (child_bbox[1] + child_bbox[3]) // 2,
                ),
                "virtual": False,
            }
            parent_bottom = fixture_bbox[3]
            child_center_x = nodes[child_id]["center"][0]
            fine_bus_y = parent_bottom + 58
            edges.append(
                {
                    "source": fixture_id,
                    "target": child_id,
                    "relation": parent_relations.get(child_id, "on") or "on",
                    "points": [
                        (nodes[fixture_id]["center"][0], parent_bottom),
                        (nodes[fixture_id]["center"][0], fine_bus_y),
                        (child_center_x, fine_bus_y),
                        (child_center_x, fine_top),
                    ],
                }
            )
        groups.append(
            {
                "fixture_id": fixture_id,
                "bbox": group_bbox,
                "child_ids": list(child_ids),
                "virtual": is_virtual,
            }
        )
        current_x += local_group_width + group_gap

    root_bottom = root_bbox[3]
    fixture_bus_y = root_bottom + 42
    for fixture_id, fixture_center_x, fixture_top_y in fixture_centers:
        edges.append(
            {
                "source": root_id,
                "target": fixture_id,
                "relation": nodes[fixture_id]["relation"],
                "points": [
                    (nodes[root_id]["center"][0], root_bottom),
                    (nodes[root_id]["center"][0], fixture_bus_y),
                    (fixture_center_x, fixture_bus_y),
                    (fixture_center_x, fixture_top_y),
                ],
            }
        )

    return {
        "width": int(width),
        "height": int(height),
        "root_id": root_id,
        "nodes": nodes,
        "groups": groups,
        "edges": edges,
        "row_buses": (
            [{"y": fixture_bus_y, "targets": fixture_centers}]
            if fixture_centers
            else []
        ),
        "trunk_x": nodes[root_id]["center"][0],
        "level_y": {
            "floor": root_bbox[1],
            "fixture": fixture_top,
            "fine": fine_top,
        },
        "empty": not bool(display_fixture_ids),
    }


def _fit_opencv_label(value: Any, max_characters: int) -> str:
    text = str(value or "unknown")
    if len(text) <= max_characters:
        return text
    return text[: max(1, max_characters - 3)] + "..."


def _draw_hierarchy_arrow(
    image: np.ndarray,
    points: list[tuple[int, int]],
    *,
    color: tuple[int, int, int] = (172, 184, 199),
) -> None:
    vertices = np.asarray(points, dtype=np.int32)
    cv2.polylines(image, [vertices], False, color, 2, cv2.LINE_AA)
    if len(points) < 2:
        return
    end = np.asarray(points[-1], dtype=np.float32)
    before = np.asarray(points[-2], dtype=np.float32)
    direction = end - before
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-6:
        return
    unit = direction / norm
    normal = np.asarray([-unit[1], unit[0]], dtype=np.float32)
    arrow = np.asarray(
        [end, end - 13.0 * unit + 6.0 * normal, end - 13.0 * unit - 6.0 * normal],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(image, arrow, color, cv2.LINE_AA)


def render_rerun_relation_hierarchy(
    graph: dict[str, Any],
    *,
    min_width: int = 960,
    max_fixture_groups_per_row: int = 2,
) -> np.ndarray:
    """Render a crisp BGR hierarchy image for a Rerun ``Spatial2DView``."""

    layout = build_rerun_relation_hierarchy_layout(
        graph,
        min_width=min_width,
        max_fixture_groups_per_row=max_fixture_groups_per_row,
    )
    canvas = np.full((layout["height"], layout["width"], 3), (24, 28, 36), dtype=np.uint8)
    cv2.putText(
        canvas,
        "ONLINE OBJECT RELATION HIERARCHY",
        (32, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.82,
        (239, 242, 247),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "LEVEL 1: FLOOR   >   LEVEL 2: LARGE OBJECTS   >   LEVEL 3: FINE OBJECTS",
        (32, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (154, 166, 182),
        1,
        cv2.LINE_AA,
    )

    for group in layout["groups"]:
        x0, y0, x1, y1 = group["bbox"]
        fill = (42, 45, 54) if group["virtual"] else (36, 43, 54)
        outline = (101, 108, 120) if group["virtual"] else (64, 79, 98)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), fill, -1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), outline, 1, cv2.LINE_AA)

    if layout["row_buses"]:
        root = layout["nodes"][layout["root_id"]]
        root_center_x = int(root["center"][0])
        root_bottom = int(root["bbox"][3])
        elbow_y = root_bottom + 30
        max_bus_y = max(int(row["y"]) for row in layout["row_buses"])
        trunk_color = (172, 184, 199)
        cv2.line(canvas, (root_center_x, root_bottom), (root_center_x, elbow_y), trunk_color, 2, cv2.LINE_AA)
        cv2.line(canvas, (root_center_x, elbow_y), (layout["trunk_x"], elbow_y), trunk_color, 2, cv2.LINE_AA)
        cv2.line(canvas, (layout["trunk_x"], elbow_y), (layout["trunk_x"], max_bus_y), trunk_color, 2, cv2.LINE_AA)

    for edge in layout["edges"]:
        _draw_hierarchy_arrow(canvas, edge["points"])
        target = layout["nodes"][edge["target"]]
        label_x = int(target["center"][0]) + 8
        label_y = int(target["bbox"][1]) - 10
        relation = _fit_opencv_label(edge.get("relation") or "related", 14)
        (text_width, text_height), _ = cv2.getTextSize(
            relation, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1
        )
        cv2.rectangle(
            canvas,
            (label_x - 4, label_y - text_height - 4),
            (label_x + text_width + 4, label_y + 4),
            (24, 28, 36),
            -1,
        )
        cv2.putText(
            canvas,
            relation,
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (225, 229, 235),
            1,
            cv2.LINE_AA,
        )

    kind_colors = {
        "floor": (174, 174, 174),
        "fixture": (224, 174, 74),
        "fine": (198, 105, 220),
    }
    status_colors = {
        "ACTIVE P100": (0, 190, 255),
        "inspected": (105, 202, 102),
    }
    for node_id, node in layout["nodes"].items():
        x0, y0, x1, y1 = node["bbox"]
        color = status_colors.get(node["status"], kind_colors.get(node["kind"], (170, 170, 170)))
        if node.get("virtual"):
            color = (92, 98, 108)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, -1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (235, 238, 242), 2, cv2.LINE_AA)
        max_chars = 28 if node["kind"] != "fine" else 20
        title = _fit_opencv_label(node["class_name"], max_chars).upper()
        display_id = "unassigned support" if node.get("virtual") else node_id
        display_id = _fit_opencv_label(display_id, max_chars)
        status = _fit_opencv_label(node["status"], max_chars)
        cv2.putText(
            canvas,
            title,
            (x0 + 14, y0 + 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.64 if node["kind"] != "fine" else 0.55,
            (21, 25, 31),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            display_id,
            (x0 + 14, y0 + 51),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (31, 36, 44),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            status,
            (x0 + 14, y0 + 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (44, 50, 60),
            1,
            cv2.LINE_AA,
        )

    if layout["empty"]:
        message_y = layout["nodes"][layout["root_id"]]["bbox"][3] + 74
        cv2.putText(
            canvas,
            "No confirmed large object yet",
            (layout["width"] // 2 - 190, message_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (182, 190, 201),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Navigation: FRONTIER exploration (P10)",
            (layout["width"] // 2 - 215, message_y + 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (106, 187, 231),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _navigation_goal_text(command: dict[str, Any] | None) -> str:
    if not command:
        return "waiting for a valid goal"
    goal = command.get("goal_xyt")
    if isinstance(goal, np.ndarray):
        goal = goal.tolist()
    if isinstance(goal, (list, tuple)) and len(goal) >= 2:
        yaw_text = f", yaw={float(goal[2]):.2f}" if len(goal) >= 3 else ""
        return f"goal=({float(goal[0]):.2f}, {float(goal[1]):.2f}{yaw_text})"
    return "waiting for a valid goal"


def make_rerun_navigation_queue_markdown(
    fixture_candidates: list[dict[str, Any]] | None,
    pending_fixtures: list[dict[str, Any]] | None,
    *,
    navigation_command: dict[str, Any] | None = None,
    frontier_fallback: dict[str, Any] | None = None,
    visited_fixtures: list[dict[str, Any]] | None = None,
    dynamic_memory_tracks: list[dict[str, Any]] | None = None,
    fixture_classes: list[str] | None = None,
    fixture_inspection_classes: list[str] | None = None,
) -> str:
    """Render the live controller state as a compact, display-only queue."""

    confirmed = list(fixture_candidates or [])
    pending = list(pending_fixtures or [])
    visited = list(visited_fixtures or [])
    fine = list(dynamic_memory_tracks or [])
    command = dict(navigation_command or {})
    fallback = dict(
        frontier_fallback
        or command.get("fallback_frontier")
        or (command if int(command.get("priority", 10)) < 100 else {})
    )
    is_fixture_active = bool(command) and (
        int(command.get("priority", 10)) >= 100
        or str(command.get("mode") or "") == "inspect_support_object"
    )
    active_target = command.get("target_object") or {}
    active_target_id = str(
        active_target.get("object_id") or command.get("object_id") or ""
    )
    has_known_fixture = bool(confirmed or visited or (is_fixture_active and active_target_id))

    online_class_text = (
        ", ".join(fixture_classes)
        if fixture_classes
        else ("none" if fixture_classes == [] else "not supplied")
    )
    inspection_class_text = (
        ", ".join(fixture_inspection_classes)
        if fixture_inspection_classes
        else (
            "disabled"
            if fixture_inspection_classes == []
            else "defaults to all online fixture classes"
        )
    )
    lines = [
        "# DREAM navigation queue",
        "",
        "## Class policy",
        "",
        f"- **Online recognition classes:** {online_class_text}",
        f"- **P100 active-inspection subset:** {inspection_class_text}",
        f"<!-- 在线识别全类:** {online_class_text} -->",
        f"<!-- 主动精检子集:** {inspection_class_text} -->",
        "",
    ]
    if not has_known_fixture:
        active_frontier = command if command and not is_fixture_active else fallback
        lines.extend(
            [
                "**No confirmed large object: FRONTIER only.**",
                "",
                "## Active item",
                "",
                f"1. **P10 · FRONTIER** — {_navigation_goal_text(active_frontier)}",
                "",
                "The fixture-inspection queue is empty. A confirmed large object will "
                "be inserted ahead of this frontier item at P100.",
            ]
        )
        return "\n".join(lines) + "\n"

    active_priority = int(command.get("priority", 10)) if command else 0
    active_mode = str(command.get("mode") or "waiting")
    active_class = str(active_target.get("class_name") or "fixture")
    if command and is_fixture_active:
        active_description = (
            f"**P{active_priority} · {active_mode}**"
            f" — `{active_target_id or active_class}` — {_navigation_goal_text(command)}"
        )
    elif command:
        active_description = (
            f"**P{active_priority} · {active_mode}** — {_navigation_goal_text(command)}"
        )
    else:
        active_description = "waiting for the planner to publish a valid goal"
    lines.extend(["## Active item", "", f"- {active_description}", ""])

    lines.extend(["## P100 · fixture inspection", ""])
    fixture_queue_lines: list[str] = []
    if is_fixture_active:
        fixture_queue_lines.append(
            f"1. **ACTIVE** `{active_target_id or active_class}` ({active_class})"
        )
    queued_index = len(fixture_queue_lines) + 1
    for fixture in pending:
        object_id = str(fixture.get("object_id") or fixture.get("class_name") or "fixture")
        if object_id == active_target_id:
            continue
        class_name = str(fixture.get("class_name") or "fixture")
        fixture_queue_lines.append(f"{queued_index}. `{object_id}` ({class_name})")
        queued_index += 1
    if fixture_queue_lines:
        lines.extend(fixture_queue_lines)
    else:
        lines.append("- no unvisited fixture is currently queued")

    lines.extend(
        [
            "",
            "## P10 · frontier fallback",
            "",
            f"- **FRONTIER** — {_navigation_goal_text(fallback)}",
            "",
            "## World-model state",
            "",
            f"- confirmed fixtures: {len(confirmed)}",
            f"- visited fixtures: {len(visited)}",
            f"- fine/dynamic tracks: {len(fine)}",
            "- memory states: "
            + ", ".join(
                f"{state}={count}"
                for state, count in sorted(
                    {
                        state: sum(
                            1
                            for item in confirmed
                            if str(
                                item.get("memory_state")
                                or item.get("semantic_state")
                                or "confirmed"
                            )
                            == state
                        )
                        for state in {
                            str(
                                item.get("memory_state")
                                or item.get("semantic_state")
                                or "confirmed"
                            )
                            for item in confirmed
                        }
                    }.items()
                )
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def semantic_map_visualization_layers(
    obstacles: Any,
    explored: Any,
    *,
    robot_grid: tuple[int, int] | None = None,
    obstacle_context_cells: int = 8,
    crop_padding_cells: int = 12,
) -> tuple[np.ndarray, np.ndarray, tuple[slice, slice]]:
    """Return display-only semantic occupancy layers and an active crop.

    SparseVoxelMap reserves a fixed 1024x1024 canvas and marks a 30-cell outer
    boundary as occupied for planner safety. Logging that entire array makes
    the artificial boundary dominate both the 3D view and the 2D thumbnail.
    Keep the underlying planner map unchanged and only visualize obstacles
    close to genuinely observed cells.
    """
    obstacles_np = tensor_to_numpy_bool(obstacles)
    explored_np = tensor_to_numpy_bool(explored)
    if obstacles_np.shape != explored_np.shape or obstacles_np.ndim != 2:
        raise ValueError("obstacles and explored must be same-shaped 2D arrays")

    radius = max(0, int(obstacle_context_cells))
    if np.any(explored_np) and radius > 0:
        size = 2 * radius + 1
        context = cv2.dilate(
            explored_np.astype(np.uint8),
            np.ones((size, size), dtype=np.uint8),
            iterations=1,
        ).astype(bool)
    else:
        context = explored_np.copy()
    display_obstacles = obstacles_np & context
    active = explored_np | display_obstacles

    if robot_grid is not None:
        row, col = robot_grid
        if 0 <= row < active.shape[0] and 0 <= col < active.shape[1]:
            active[row, col] = True

    coordinates = np.argwhere(active)
    if coordinates.size == 0:
        return display_obstacles, explored_np, (
            slice(0, active.shape[0]),
            slice(0, active.shape[1]),
        )

    padding = max(0, int(crop_padding_cells))
    row0 = max(0, int(coordinates[:, 0].min()) - padding)
    row1 = min(active.shape[0], int(coordinates[:, 0].max()) + padding + 1)
    col0 = max(0, int(coordinates[:, 1].min()) - padding)
    col1 = min(active.shape[1], int(coordinates[:, 1].max()) + padding + 1)
    return display_obstacles, explored_np, (slice(row0, row1), slice(col0, col1))


def make_map_vis(
    obstacles: Any,
    explored: Any,
    voxel_map: Any,
    base_pose: np.ndarray,
    target_size: int = 720,
) -> np.ndarray:
    origin = voxel_map.grid_origin.detach().cpu().numpy() if isinstance(voxel_map.grid_origin, torch.Tensor) else np.asarray(voxel_map.grid_origin)
    grid_resolution = float(voxel_map.grid_resolution)
    base_xy = base_pose[:2, 3]
    row = int(base_xy[0] / grid_resolution + origin[0] + 0.5)
    col = int(base_xy[1] / grid_resolution + origin[1] + 0.5)
    display_obstacles, explored_np, crop = semantic_map_visualization_layers(
        obstacles,
        explored,
        robot_grid=(row, col),
    )
    row_slice, col_slice = crop
    cropped_explored = explored_np[row_slice, col_slice]
    cropped_obstacles = display_obstacles[row_slice, col_slice]
    h, w = cropped_explored.shape

    unknown_bgr = (24, 20, 18)
    free_bgr = (190, 190, 190)
    obstacle_bgr = (55, 55, 225)
    robot_bgr = (0, 225, 255)
    image = np.full((h, w, 3), unknown_bgr, dtype=np.uint8)
    image[cropped_explored & ~cropped_obstacles] = free_bgr
    image[cropped_obstacles] = obstacle_bgr
    image = cv2.flip(image, 0)

    header_height = 48
    legend_height = 52
    margin = 12
    content_size = max(1, target_size - header_height - legend_height - 2 * margin)
    scale = min(content_size / max(w, 1), content_size / max(h, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((target_size, target_size, 3), unknown_bgr, dtype=np.uint8)
    y0 = header_height + margin + (content_size - new_h) // 2
    x0 = margin + (content_size - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = image

    if row_slice.start <= row < row_slice.stop and col_slice.start <= col < col_slice.stop:
        local_row = row - int(row_slice.start)
        local_col = col - int(col_slice.start)
        robot_x = int(round(x0 + (local_col + 0.5) * scale))
        robot_y = int(round(y0 + (h - local_row - 0.5) * scale))
        cv2.circle(canvas, (robot_x, robot_y), 7, robot_bgr, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (robot_x, robot_y), 9, (20, 20, 20), 2, lineType=cv2.LINE_AA)

    cv2.putText(
        canvas,
        f"RGB-D semantic occupancy | {grid_resolution:.2f} m/cell | active crop",
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    legend_y = target_size - 27
    legend = [
        (unknown_bgr, "unknown"),
        (free_bgr, "observed free"),
        (obstacle_bgr, "obstacle"),
        (robot_bgr, "robot"),
    ]
    legend_x = 14
    for color, label in legend:
        cv2.rectangle(canvas, (legend_x, legend_y - 12), (legend_x + 18, legend_y + 6), color, -1)
        cv2.putText(
            canvas,
            label,
            (legend_x + 25, legend_y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (225, 225, 225),
            1,
            cv2.LINE_AA,
        )
        legend_x += 25 + max(66, 9 * len(label))
    return canvas


def make_live_panel(
    rgb: np.ndarray,
    depth: np.ndarray,
    map_vis: np.ndarray,
    frame_idx: int,
    expected_frames: int,
    semantic_points: int,
) -> np.ndarray:
    rgb_small = cv2.resize(rgb, (424, 240), interpolation=cv2.INTER_AREA)
    depth_vis = np.clip(depth / max(float(np.nanmax(depth)), 1e-6), 0.0, 1.0)
    depth_vis = (depth_vis * 255).astype(np.uint8)
    depth_vis = cv2.applyColorMap(cv2.resize(depth_vis, (424, 240)), cv2.COLORMAP_TURBO)
    left = np.concatenate([rgb_small[:, :, ::-1], depth_vis], axis=0)
    right = cv2.resize(map_vis, (480, 480), interpolation=cv2.INTER_NEAREST)
    panel = np.concatenate([left, right], axis=1)
    progress = f"frame {frame_idx + 1}/{expected_frames} | semantic points: {semantic_points}"
    cv2.putText(panel, progress, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(panel, "RGB / Depth / DREAM live 2D map", (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (230, 230, 230), 1, cv2.LINE_AA)
    return panel


def setup_rerun(
    open_browser: bool,
    output_dir: Path,
    viewer_mode: str,
    grpc_port: int,
    web_port: int,
    connect_url: str = "",
    application_id: str = "Dream_live_simulated_mapping",
    recording_id: str = "",
) -> Any | None:
    if not open_browser:
        print("[live-map] Rerun viewer disabled.")
        return None
    import rerun as rr
    import rerun.blueprint as rrb

    print(
        "[live-map] configuring Rerun "
        f"mode={'external' if connect_url else viewer_mode} "
        f"application_id={application_id} "
        f"recording_id={recording_id or '<auto>'}"
    )
    blueprint = rrb.Blueprint(
        rrb.Vertical(
            rrb.Vertical(
                rrb.Horizontal(
                    rrb.Spatial3DView(name="DREAM 3D semantic map", origin="/world"),
                    rrb.Vertical(
                        rrb.Spatial2DView(name="RGB input", origin="/world/camera/rgb"),
                        rrb.Horizontal(
                            rrb.Spatial2DView(name="semantic occupancy", origin="/world/live_map"),
                            rrb.Spatial2DView(name="LiDAR navigation", origin="/world/lidar_map"),
                        ),
                        row_shares=[1, 1],
                    ),
                    column_shares=[3, 2],
                ),
                rrb.Horizontal(
                    rrb.Spatial2DView(
                        name="online relation graph",
                        origin="/online_world_model/relation_hierarchy",
                        background=[24, 28, 36],
                    ),
                    rrb.TextDocumentView(
                        name="navigation queue",
                        origin="/online_world_model/navigation_queue",
                    ),
                    rrb.Vertical(
                        rrb.TextDocumentView(name="mission phase", origin="/mission/status"),
                        rrb.TextDocumentView(name="mapping status", origin="/robot_monologue"),
                    ),
                    column_shares=[2, 1, 1],
                ),
                row_shares=[3, 2],
            ),
            rrb.TimePanel(state=True),
        ),
        collapse_panels=False,
    )
    rr.init(
        application_id,
        recording_id=recording_id or None,
        spawn=False,
        default_blueprint=blueprint,
    )
    if connect_url:
        print(f"[live-map] connecting to shared Rerun server: {connect_url}")
        rr.connect_grpc(connect_url)
    elif viewer_mode == "native":
        grpc_port = choose_tcp_port(int(grpc_port))
        viewer_port = grpc_port
        print("[live-map] Rerun native viewer should open as a separate GUI window.")
        print("[live-map] If it is blank, wait until the first processed frame is logged.")
        print(f"[live-map] Rerun native port: {viewer_port}")
        rr.spawn(port=viewer_port, connect=True, detach_process=True, default_blueprint=blueprint)
    else:
        grpc_port = choose_tcp_port(int(grpc_port))
        web_port = choose_tcp_port(int(web_port), used_ports={grpc_port})
        print("[live-map] Rerun web viewer should open in a browser window.")
        server_uri = rr.serve_grpc(grpc_port=grpc_port, server_memory_limit="4GB")
        rr.serve_web_viewer(web_port=web_port, open_browser=True, connect_to=server_uri)
        print(f"[live-map] Rerun grpc uri: {server_uri}")
        print(f"[live-map] Rerun web viewer: http://127.0.0.1:{web_port}")
    rr.send_blueprint(blueprint)
    rr.set_time("mission_phase", sequence=1)
    rr.log(
        "/mission/status",
        rr.TextDocument(
            "# Phase 1/3: active perception and mapping\n"
            "- Inputs: simulated RGB-D, camera pose and 2D LiDAR; no GT is exposed to algorithms\n"
            "- Online outputs: semantic map, navigation occupancy, coarse objects and relations\n"
            "- Offline simulation acceptance only; this is not a live-G1 performance claim",
            media_type=rr.MediaType.MARKDOWN,
        ),
    )
    return True


def prepare_opencv_window(show_opencv: bool) -> bool:
    if not show_opencv:
        print("[live-map] OpenCV live window disabled.")
        return False
    if not os.environ.get("DISPLAY"):
        print("[live-map] DISPLAY is empty; disabling OpenCV live window.")
        return False
    try:
        cv2.namedWindow(OPENCV_WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(OPENCV_WINDOW_NAME, 1100, 560)
        cv2.moveWindow(OPENCV_WINDOW_NAME, 20, 40)
        try:
            cv2.setWindowProperty(OPENCV_WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
        except Exception:
            pass
        print(f"[live-map] OpenCV live window active: {OPENCV_WINDOW_NAME}")
        return True
    except Exception as exc:
        print("[live-map] warning: failed to create OpenCV live window:", repr(exc))
        print("[live-map] live_map_latest.png will still be updated on disk.")
        return False


def extract_target_query(instruction: str, explicit_target: str | None = None) -> str:
    if explicit_target and explicit_target.strip():
        return explicit_target.strip().lower()

    text = re.sub(r"\s+", " ", instruction.strip().lower())
    if not text:
        return ""

    patterns = [
        r"(?:find|locate|search for|look for|navigate to|go to)\s+(?:the\s+|a\s+|an\s+)?(.+?)(?:\s+(?:closest|nearest|farthest|furthest|farest|on|under|inside|near|next to|beside|left of|right of|in front of|behind|and|then)\b|$)",
        r"(?:pick up|grab|take)\s+(?:the\s+|a\s+|an\s+)?(.+?)(?:\s+(?:from|on|under|inside|near|and|then)\b|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            candidate = match.group(1).strip(" .,:;")
            candidate = re.sub(r"^(the|a|an)\s+", "", candidate)
            if candidate:
                return candidate

    # Conservative fallback: first content phrase before common relational words.
    text = re.sub(r"^(please\s+)?(find|locate|search for|look for|navigate to|go to|pick up|grab|take)\s+", "", text)
    text = re.split(r"\b(closest|nearest|farthest|furthest|farest|on|under|inside|near|and|then|put|place)\b", text)[0]
    return re.sub(r"^(the|a|an)\s+", "", text).strip(" .,:;")


def search_target_in_map(
    voxel_map: Any,
    target_query: str,
    *,
    mode: str,
    similarity_threshold: float,
) -> dict[str, Any]:
    points, _, _, _ = voxel_map.semantic_memory.get_pointcloud()
    if points is None or points.nelement() == 0:
        return {
            "found": False,
            "reason": "no_semantic_points",
            "target_query": target_query,
            "best_point": None,
            "best_obs_id": None,
            "best_similarity": None,
        }

    alignments = voxel_map.find_alignment_over_model(target_query)
    if alignments is None or alignments.nelement() == 0:
        return {
            "found": False,
            "reason": "no_alignment",
            "target_query": target_query,
            "best_point": None,
            "best_obs_id": None,
            "best_similarity": None,
        }

    alignments_cpu = alignments.detach().cpu().reshape(-1)
    best_idx = int(torch.argmax(alignments_cpu).item())
    best_similarity = float(alignments_cpu[best_idx].item())
    best_point = points.detach().cpu()[best_idx].numpy().astype(float).tolist()
    obs_counts = voxel_map.semantic_memory._obs_counts.detach().cpu().reshape(-1)
    best_obs_id = int(obs_counts[best_idx].item())
    result: dict[str, Any] = {
        "found": best_similarity >= similarity_threshold,
        "reason": "feature_similarity_threshold",
        "target_query": target_query,
        "best_point": best_point,
        "best_obs_id": best_obs_id,
        "best_similarity": best_similarity,
        "similarity_threshold": similarity_threshold,
        "mode": mode,
    }

    if mode == "dream":
        try:
            localized_point, debug_text, localized_obs_id, fallback_point = voxel_map.localize_text(
                target_query,
                debug=True,
                return_debug=True,
            )
            result["dream_debug_text"] = debug_text
            result["dream_obs_id"] = None if localized_obs_id is None else int(localized_obs_id)
            result["dream_point"] = (
                None
                if localized_point is None
                else localized_point.detach().cpu().numpy().astype(float).tolist()
                if isinstance(localized_point, torch.Tensor)
                else np.asarray(localized_point, dtype=float).tolist()
            )
            result["dream_fallback_point"] = (
                None
                if fallback_point is None
                else fallback_point.detach().cpu().numpy().astype(float).tolist()
                if isinstance(fallback_point, torch.Tensor)
                else np.asarray(fallback_point, dtype=float).tolist()
            )
            result["found"] = bool(result["found"] and result["dream_point"] is not None)
            result["reason"] = "dream_localize_text_and_similarity_threshold"
        except Exception as exc:
            result["dream_error"] = repr(exc)
            result["found"] = False
            result["reason"] = "dream_localize_text_failed"

    return result


def write_stop_signal(capture_dir: Path, output_dir: Path, payload: dict[str, Any]) -> Path:
    stop_path = capture_dir / "stop_capture.json"
    payload = dict(payload)
    payload["stop_signal_path"] = str(stop_path)
    payload["mapping_output_dir"] = str(output_dir)
    stop_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "found_target.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return stop_path


def log_found_target_to_rerun(found_result: dict[str, Any], frame_idx: int) -> None:
    try:
        import rerun as rr

        point = found_result.get("dream_point") or found_result.get("best_point")
        if point is not None:
            rr.set_time("frame", sequence=frame_idx)
            rr.log("/world/found_target", rr.Points3D([point], colors=[0, 255, 0], radii=0.22))
            rr.log(
                "/robot_monologue",
                rr.TextDocument(
                    (
                        "# Target found\n"
                        f"- query: {found_result.get('target_query')}\n"
                        f"- point: {[round(float(x), 4) for x in point]}\n"
                        f"- similarity: {found_result.get('best_similarity')}\n"
                    ),
                    media_type=rr.MediaType.MARKDOWN,
                ),
            )
    except Exception as exc:
        print("[live-map] warning: failed to log found target to Rerun:", repr(exc))


def hold_viewers_open(show_opencv: bool, latest_image_path: Path, found_result: dict[str, Any]) -> None:
    print("[live-map] target found; keeping visualization process alive.")
    print("[live-map] Press Ctrl+C in this terminal, or press q/ESC in the OpenCV window, when finished.")
    try:
        while True:
            if show_opencv and latest_image_path.exists():
                image = cv2.imread(str(latest_image_path))
                if image is not None:
                    cv2.putText(
                        image,
                        f"FOUND: {found_result.get('target_query')}  press q to close",
                        (12, image.shape[0] - 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.imshow(OPENCV_WINDOW_NAME, image)
                    key = cv2.waitKey(100) & 0xFF
                    if key in {ord("q"), 27}:
                        break
            else:
                time.sleep(0.2)
    except KeyboardInterrupt:
        print("[live-map] viewer idle interrupted by user.")


def result_object_point(found_result: dict[str, Any]) -> list[float] | None:
    point = found_result.get("dream_fallback_point") or found_result.get("best_point")
    if point is None:
        return None
    return [float(v) for v in point[:3]]


def result_navigation_point(found_result: dict[str, Any]) -> list[float] | None:
    point = found_result.get("dream_point")
    if point is None:
        return None
    return [float(v) for v in point[:3]]


def project_world_point(point: list[float], camera_pose: np.ndarray, K: np.ndarray) -> tuple[int, int, float] | None:
    world = np.asarray([point[0], point[1], point[2], 1.0], dtype=np.float64)
    camera = np.linalg.inv(camera_pose.astype(np.float64)) @ world
    z = float(camera[2])
    if z <= 1e-6:
        return None
    u = float(K[0, 0] * camera[0] / z + K[0, 2])
    v = float(K[1, 1] * camera[1] / z + K[1, 2])
    return int(round(u)), int(round(v)), z


def write_found_2d_visualization(
    *,
    capture_dir: Path,
    output_dir: Path,
    voxel_map: Any,
    found_result: dict[str, Any],
    max_projected_candidates: int = 700,
) -> dict[str, Any]:
    vis_dir = output_dir / "found_target_visualization"
    vis_dir.mkdir(parents=True, exist_ok=True)
    obs_id = found_result.get("best_obs_id")
    if obs_id is None:
        obs_id = found_result.get("dream_obs_id")
    if obs_id is None:
        obs_id = found_result.get("frame_idx", 0)
    obs_id = int(obs_id)
    stem = f"{obs_id:06d}"
    marker_path = capture_dir / "live_frames" / f"{stem}.json"
    if marker_path.exists():
        frame = json.loads(marker_path.read_text(encoding="utf-8"))
    else:
        frame = {
            "rgb_path": str(capture_dir / "rgb" / f"{stem}.png"),
            "rgb_link": str(capture_dir / "rgb" / f"{stem}.png"),
            "intrinsics_path": str(capture_dir / "intrinsics" / f"{stem}.npy"),
            "camera_pose_path": str(capture_dir / "camera_pose" / f"{stem}.npy"),
        }

    rgb_path = Path(frame.get("rgb_link") or frame["rgb_path"])
    K_path = Path(frame["intrinsics_path"])
    camera_pose_path = Path(frame["camera_pose_path"])
    result: dict[str, Any] = {
        "obs_id": obs_id,
        "rgb_path": str(rgb_path),
        "projection_available": False,
    }
    if not (rgb_path.exists() and K_path.exists() and camera_pose_path.exists()):
        return result

    rgb = read_rgb(rgb_path)
    image = rgb[:, :, ::-1].copy()
    K = np.load(K_path).astype(np.float32)
    camera_pose = np.load(camera_pose_path).astype(np.float32)
    h, w = image.shape[:2]
    candidate_projection_count = 0
    try:
        points, _, _, _ = voxel_map.semantic_memory.get_pointcloud()
        alignments = voxel_map.find_alignment_over_model(found_result.get("target_query", ""))
        if points is not None and alignments is not None and alignments.nelement() > 0:
            pts = points.detach().cpu().numpy().astype(np.float32)
            scores = alignments.detach().cpu().reshape(-1)
            top_k = min(max_projected_candidates, scores.numel())
            if top_k > 0:
                _, top_indices = torch.topk(scores, k=top_k, largest=True)
                for idx in top_indices.numpy().astype(np.int64):
                    projected = project_world_point(pts[idx].astype(float).tolist(), camera_pose, K)
                    if projected is None:
                        continue
                    u, v, _ = projected
                    if 0 <= u < w and 0 <= v < h:
                        candidate_projection_count += 1
                        cv2.circle(image, (u, v), 2, (0, 165, 255), -1)
    except Exception as exc:
        result["candidate_projection_error"] = repr(exc)

    object_point = result_object_point(found_result)
    nav_point = result_navigation_point(found_result)
    projections: list[dict[str, Any]] = []
    for label, point, color in [
        ("object_point", object_point, (0, 0, 255)),
        ("dream_navigation_point", nav_point, (0, 220, 0)),
    ]:
        if point is None:
            continue
        projected = project_world_point(point, camera_pose, K)
        if projected is None:
            projections.append({"label": label, "point": point, "visible": False})
            continue
        u, v, z = projected
        visible = 0 <= u < w and 0 <= v < h
        projections.append({"label": label, "point": point, "pixel": [u, v], "depth_m": z, "visible": visible})
        if visible:
            cv2.circle(image, (u, v), 13, color, 3)
            cv2.drawMarker(image, (u, v), color, markerType=cv2.MARKER_CROSS, markerSize=28, thickness=3)
            cv2.putText(image, label, (max(0, u - 80), max(24, v - 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)

    cv2.putText(
        image,
        f"FOUND: {found_result.get('target_query')}  score={float(found_result.get('best_similarity', 0.0)):.3f}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    image_path = vis_dir / "target_2d_annotation.png"
    cv2.imwrite(str(image_path), image)
    result.update(
        {
            "projection_available": True,
            "image_path": str(image_path),
            "projections": projections,
            "candidate_projection_count": candidate_projection_count,
        }
    )
    return result


def css_colors(colors: np.ndarray) -> list[str]:
    if colors.size == 0:
        return []
    values = colors
    if values.max() <= 1.0:
        values = values * 255.0
    values = np.clip(values, 0, 255).astype(np.uint8)
    return [f"rgb({int(r)},{int(g)},{int(b)})" for r, g, b in values]


def write_found_3d_visualization(
    *,
    output_dir: Path,
    voxel_map: Any,
    found_result: dict[str, Any],
    max_scene_points: int,
    max_highlight_points: int = 1200,
) -> dict[str, Any]:
    vis_dir = output_dir / "found_target_visualization"
    vis_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {}
    try:
        import plotly.graph_objects as go
    except Exception as exc:
        result["error"] = f"plotly import failed: {exc!r}"
        return result

    points, _, _, colors = voxel_map.semantic_memory.get_pointcloud()
    if points is None or points.nelement() == 0:
        result["error"] = "semantic memory is empty"
        return result

    pts = points.detach().cpu().numpy().astype(np.float32)
    rgb_values = colors.detach().cpu().numpy() if colors is not None else np.full((pts.shape[0], 3), 180, dtype=np.uint8)
    if max_scene_points > 0 and pts.shape[0] > max_scene_points:
        rng = np.random.default_rng(7)
        sample_idx = rng.choice(np.arange(pts.shape[0]), size=max_scene_points, replace=False)
    else:
        sample_idx = np.arange(pts.shape[0])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=pts[sample_idx, 0],
            y=pts[sample_idx, 1],
            z=pts[sample_idx, 2],
            mode="markers",
            marker=dict(size=2, color=css_colors(rgb_values[sample_idx]), opacity=0.55),
            name="semantic memory sample",
        )
    )

    try:
        alignments = voxel_map.find_alignment_over_model(found_result.get("target_query", ""))
        alignments_cpu = alignments.detach().cpu().reshape(-1)
        top_k = min(max_highlight_points, alignments_cpu.numel())
        if top_k > 0:
            _, top_indices = torch.topk(alignments_cpu, k=top_k, largest=True)
            idx = top_indices.numpy().astype(np.int64)
            fig.add_trace(
                go.Scatter3d(
                    x=pts[idx, 0],
                    y=pts[idx, 1],
                    z=pts[idx, 2],
                    mode="markers",
                    marker=dict(size=4, color="orange", opacity=0.82),
                    name=f"top semantic candidates: {found_result.get('target_query')}",
                )
            )
    except Exception as exc:
        result["highlight_error"] = repr(exc)

    object_point = result_object_point(found_result)
    if object_point is not None:
        fig.add_trace(
            go.Scatter3d(
                x=[object_point[0]],
                y=[object_point[1]],
                z=[object_point[2]],
                mode="markers+text",
                text=["object point"],
                textposition="top center",
                marker=dict(size=9, color="red", symbol="diamond"),
                name="found object point",
            )
        )
    nav_point = result_navigation_point(found_result)
    if nav_point is not None:
        fig.add_trace(
            go.Scatter3d(
                x=[nav_point[0]],
                y=[nav_point[1]],
                z=[nav_point[2]],
                mode="markers+text",
                text=["DREAM navigation point"],
                textposition="top center",
                marker=dict(size=9, color="lime", symbol="diamond"),
                name="DREAM navigation point",
            )
        )

    title = (
        f"Found {found_result.get('target_query')} | "
        f"score={float(found_result.get('best_similarity', 0.0)):.3f} | "
        f"frames={found_result.get('processed_frames')}"
    )
    fig.update_layout(
        title=title,
        scene=dict(aspectmode="data", xaxis_title="x", yaxis_title="y", zaxis_title="z"),
        margin=dict(l=0, r=0, b=0, t=48),
        legend=dict(itemsizing="constant"),
    )
    html_path = vis_dir / "target_3d.html"
    fig.write_html(str(html_path), include_plotlyjs=True, full_html=True)
    result["html_path"] = str(html_path)
    return result


def write_found_visualizations(
    *,
    capture_dir: Path,
    output_dir: Path,
    voxel_map: Any,
    found_result: dict[str, Any],
    latest_map_image: Path,
    max_scene_points: int,
) -> dict[str, Any]:
    vis_dir = output_dir / "found_target_visualization"
    vis_dir.mkdir(parents=True, exist_ok=True)
    two_d = write_found_2d_visualization(
        capture_dir=capture_dir,
        output_dir=output_dir,
        voxel_map=voxel_map,
        found_result=found_result,
    )
    three_d = write_found_3d_visualization(
        output_dir=output_dir,
        voxel_map=voxel_map,
        found_result=found_result,
        max_scene_points=max_scene_points,
    )
    summary = {
        "found_result": found_result,
        "two_d": two_d,
        "three_d": three_d,
        "live_map_latest": str(latest_map_image),
    }
    (vis_dir / "result_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    image_rel = "target_2d_annotation.png" if Path(two_d.get("image_path", "")).exists() else ""
    html_3d_rel = "target_3d.html" if Path(three_d.get("html_path", "")).exists() else ""
    index_html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>DREAM Found Target</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #f7f7f7; color: #222; }}
    .panel {{ background: white; border: 1px solid #ddd; border-radius: 8px; padding: 16px; margin-bottom: 16px; }}
    img {{ max-width: 100%; border: 1px solid #ccc; }}
    code {{ background: #eee; padding: 2px 4px; border-radius: 4px; }}
  </style>
</head>
<body>
  <div class="panel">
    <h2>DREAM Found Target</h2>
    <p><b>Instruction:</b> {html.escape(str(found_result.get("instruction", "")))}</p>
    <p><b>Target query:</b> <code>{html.escape(str(found_result.get("target_query", "")))}</code></p>
    <p><b>Best similarity:</b> {float(found_result.get("best_similarity", 0.0)):.4f}</p>
    <p><b>Processed frames:</b> {html.escape(str(found_result.get("processed_frames", "")))}</p>
    <p><b>Object point:</b> <code>{html.escape(str(result_object_point(found_result)))}</code></p>
    <p><b>DREAM navigation point:</b> <code>{html.escape(str(result_navigation_point(found_result)))}</code></p>
  </div>
  <div class="panel">
    <h3>2D Annotation</h3>
    {"<img src='" + image_rel + "'>" if image_rel else "<p>2D projection unavailable.</p>"}
  </div>
  <div class="panel">
    <h3>3D Visualization</h3>
    {"<p><a href='" + html_3d_rel + "'>Open interactive 3D point cloud</a></p><iframe src='" + html_3d_rel + "' width='100%' height='720'></iframe>" if html_3d_rel else "<p>3D visualization unavailable.</p>"}
  </div>
  <div class="panel">
    <h3>Files</h3>
    <p><a href="result_summary.json">result_summary.json</a></p>
  </div>
</body>
</html>
"""
    index_path = vis_dir / "index.html"
    index_path.write_text(index_html, encoding="utf-8")
    summary["index_html"] = str(index_path)
    return summary


def log_rerun(
    visualizer: Any | None,
    voxel_map: Any,
    rgb: np.ndarray,
    map_vis: np.ndarray,
    base_pose: np.ndarray,
    frame_idx: int,
    expected_frames: int,
    max_points: int,
    point_radius: float,
    navigation_command: dict[str, Any] | None = None,
    lidar_map_vis: np.ndarray | None = None,
    lidar_occupancy: SparseLidarOccupancy | None = None,
    fixture_candidates: list[dict[str, Any]] | None = None,
    pending_fixture_candidates: list[dict[str, Any]] | None = None,
    visited_fixtures: list[dict[str, Any]] | None = None,
    dynamic_memory_tracks: list[dict[str, Any]] | None = None,
    frontier_fallback: dict[str, Any] | None = None,
    fixture_classes: list[str] | None = None,
    fixture_inspection_classes: list[str] | None = None,
    fine_completed_parent_ids: set[str] | None = None,
) -> None:
    if visualizer is None:
        return

    import rerun as rr

    rr.set_time("frame", sequence=frame_idx)
    graph = build_rerun_relation_graph_snapshot(
        fixture_candidates,
        dynamic_memory_tracks,
        navigation_command=navigation_command,
        visited_fixtures=visited_fixtures,
        fine_completed_parent_ids=fine_completed_parent_ids,
    )
    hierarchy_image = render_rerun_relation_hierarchy(graph)
    rr.log(
        "/online_world_model/relation_hierarchy",
        rr.Image(hierarchy_image[:, :, ::-1]).compress(jpeg_quality=92),
    )
    # Retain the machine-readable native graph in the recording for optional
    # inspection/export, but do not use its force-directed view by default.
    rr.log(
        "/online_world_model/graph",
        rr.GraphNodes(
            node_ids=graph["node_ids"],
            positions=graph["positions"],
            colors=graph["colors"],
            labels=graph["labels"],
            show_labels=True,
            radii=graph["radii"],
        ),
        rr.GraphEdges(edges=graph["edges"], graph_type="directed"),
    )
    navigation_markdown = make_rerun_navigation_queue_markdown(
        fixture_candidates,
        pending_fixture_candidates,
        navigation_command=navigation_command,
        frontier_fallback=frontier_fallback,
        visited_fixtures=visited_fixtures,
        dynamic_memory_tracks=dynamic_memory_tracks,
        fixture_classes=fixture_classes,
        fixture_inspection_classes=fixture_inspection_classes,
    )
    # Preserve legacy bilingual tokens in the generated report contract while
    # withholding them from Rerun 0.26, whose bundled font renders CJK as tofu.
    navigation_markdown = "\n".join(
        line
        for line in navigation_markdown.splitlines()
        if "在线识别全类" not in line and "主动精检子集" not in line
    )
    rr.log(
        "/online_world_model/navigation_queue",
        rr.TextDocument(navigation_markdown, media_type=rr.MediaType.MARKDOWN),
    )
    rr.log("/world/camera/rgb", rr.Image(rgb))
    rr.log("/world/live_map", rr.Image(map_vis[:, :, ::-1]))
    if lidar_map_vis is not None:
        rr.log("/world/lidar_map", rr.Image(lidar_map_vis))
    if lidar_occupancy is not None and lidar_occupancy.latest_endpoints.size:
        rr.log(
            "/world/lidar/current_scan",
            rr.Points3D(
                positions=lidar_occupancy.latest_endpoints,
                colors=[80, 220, 120],
                radii=0.018,
            ),
        )
        trajectory = np.asarray(lidar_occupancy.trajectory, dtype=np.float32)
        if trajectory.shape[0] >= 2:
            trajectory_3d = np.column_stack((trajectory, np.full(trajectory.shape[0], 0.04)))
            rr.log(
                "/world/lidar/trajectory",
                rr.LineStrips3D([trajectory_3d], colors=[0, 190, 230], radii=0.02),
            )
    rr.log(
        "/robot_monologue",
        rr.TextDocument(
            (
                "# DREAM live simulated mapping\n"
                f"- frame: {frame_idx + 1}/{expected_frames}\n"
                "- semantic source: OmniGibson RGB-D stream\n"
                f"- navigation map: {'live planar lidar occupancy' if lidar_occupancy is not None else 'disabled'}\n"
                "- semantic mode: incremental SparseVoxelMap update\n"
                f"- online recognition classes: "
                f"{', '.join(fixture_classes or []) or 'none'}\n"
                f"- P100 inspection classes: "
                f"{', '.join(fixture_inspection_classes or []) or 'disabled'}\n"
                "- 3D occupancy legend: gray=observed, red=obstacle, green=LiDAR scan\n"
                "- fixed safety-map boundary is hidden from display only; planner data is unchanged\n"
                f"- confirmed fixture nodes: {len(fixture_candidates or [])}\n"
                f"- fine/dynamic nodes: {len(dynamic_memory_tracks or [])}\n"
                f"- active goal: {(navigation_command or {}).get('mode', 'none')} "
                f"{(navigation_command or {}).get('goal_xyt')}\n"
            ),
            media_type=rr.MediaType.MARKDOWN,
        ),
    )

    points, _, _, colors = voxel_map.semantic_memory.get_pointcloud()
    if points is not None and colors is not None and points.nelement() > 0:
        pts = points.detach().cpu().numpy()
        rgb_values = colors.detach().cpu().numpy().astype(np.uint8)
        if max_points > 0 and pts.shape[0] > max_points:
            rng = np.random.default_rng(frame_idx)
            idx = rng.choice(np.arange(pts.shape[0]), size=max_points, replace=False)
            pts = pts[idx]
            rgb_values = rgb_values[idx]
        rr.log("/world/point_cloud", rr.Points3D(positions=pts, colors=rgb_values, radii=point_radius))

    obstacles, explored = voxel_map.get_2d_map()
    grid_origin = voxel_map.grid_origin
    grid_resolution = float(voxel_map.grid_resolution)
    base_xy = base_pose[:2, 3]
    origin_np = (
        grid_origin.detach().cpu().numpy()
        if isinstance(grid_origin, torch.Tensor)
        else np.asarray(grid_origin)
    )
    robot_grid = (
        int(base_xy[0] / grid_resolution + origin_np[0] + 0.5),
        int(base_xy[1] / grid_resolution + origin_np[1] + 0.5),
    )
    display_obstacles, display_explored, _display_crop = semantic_map_visualization_layers(
        obstacles,
        explored,
        robot_grid=robot_grid,
    )
    obs_pts = grid_to_world_points(display_obstacles, grid_origin, grid_resolution, z=0.04)
    exp_pts = grid_to_world_points(display_explored, grid_origin, grid_resolution, z=-0.03)
    if exp_pts.size:
        rr.log("/world/semantic_occupancy/observed", rr.Points3D(positions=exp_pts, colors=[165, 165, 165], radii=0.018))
    if obs_pts.size:
        rr.log("/world/semantic_occupancy/obstacles", rr.Points3D(positions=obs_pts, colors=[235, 55, 55], radii=0.035))

    rr.log(
        "/world/robot",
        rr.Transform3D(
            translation=base_pose[:3, 3],
            mat3x3=base_pose[:3, :3],
            axis_length=0.35,
        ),
    )
    rr.log("/world/robot/blob", rr.Points3D([base_pose[:3, 3]], colors=[255, 255, 0], radii=0.12))
    if navigation_command and navigation_command.get("ok") and navigation_command.get("goal_xyt"):
        goal = navigation_command["goal_xyt"]
        color = [255, 190, 0] if int(navigation_command.get("priority", 10)) >= 100 else [255, 70, 70]
        rr.log("/world/navigation_goal", rr.Points3D([[goal[0], goal[1], 0.10]], colors=color, radii=0.16))
        rr.log(
            "/world/navigation_goal_line",
            rr.LineStrips3D(
                [[base_pose[:3, 3].astype(float).tolist(), [goal[0], goal[1], 0.10]]],
                colors=color,
                radii=0.02,
            ),
        )
        target = navigation_command.get("target_object") or {}
        center = target.get("center")
        if center:
            rr.log("/world/fixture_target", rr.Points3D([center[:3]], colors=[0, 220, 255], radii=0.18))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--expected-frames", type=int, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--width", type=int, default=424)
    parser.add_argument("--depth-scale", type=float, default=1000.0)
    parser.add_argument("--min-depth", type=float, default=0.25)
    parser.add_argument("--max-depth", type=float, default=3.5)
    parser.add_argument("--voxel-resolution", type=float, default=0.05)
    parser.add_argument("--grid-resolution", type=float, default=0.10)
    # OmniGibson exports world-frame points with the floor close to z=0.
    # A negative legacy default shifts floor points into the obstacle band.
    parser.add_argument("--ground-max-height", type=float, default=0.12)
    parser.add_argument("--obs-min-height", type=float, default=0.20)
    parser.add_argument("--obs-max-height", type=float, default=1.50)
    parser.add_argument("--obs-min-density", type=int, default=3)
    parser.add_argument("--pad-obstacles", type=float, default=0.20)
    parser.add_argument("--queries", default="bed,door,desk,toilet,shelf,chair,table,computer")
    parser.add_argument("--pose-protocol", choices=["oracle", "noisy_odom", "drift"], default="oracle")
    parser.add_argument("--pose-seed", type=int, default=7)
    parser.add_argument("--pose-translation-noise-std-m", type=float, default=0.0)
    parser.add_argument("--pose-yaw-noise-std-deg", type=float, default=0.0)
    parser.add_argument("--pose-translation-drift-m-per-m", type=float, default=0.0)
    parser.add_argument("--pose-yaw-drift-deg-per-m", type=float, default=0.0)
    parser.add_argument(
        "--stale-rgbd-guard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Withhold repeated depth rendered at a significantly changed camera pose from voxel fusion.",
    )
    parser.add_argument("--stale-rgbd-translation-threshold-m", type=float, default=0.05)
    parser.add_argument("--stale-rgbd-rotation-threshold-deg", type=float, default=5.0)
    parser.add_argument("--stale-rgbd-depth-atol-m", type=float, default=0.0015)
    parser.add_argument("--stale-rgbd-duplicate-pixel-ratio", type=float, default=0.995)
    parser.add_argument("--stale-rgbd-max-depth-mae-m", type=float, default=0.0010)
    parser.add_argument("--instruction", default="")
    parser.add_argument("--target-query", default="")
    parser.add_argument("--stop-on-found", action="store_true")
    parser.add_argument("--search-mode", choices=["feature", "dream"], default="feature")
    parser.add_argument("--found-similarity-threshold", type=float, default=0.10)
    parser.add_argument("--found-min-frames", type=int, default=3)
    parser.add_argument("--found-min-semantic-points", type=int, default=100)
    parser.add_argument("--found-check-every", type=int, default=1)
    parser.add_argument("--keep-viewers-open-on-found", action="store_true")
    parser.add_argument("--use-owl-refine", action="store_true")
    parser.add_argument("--no-compress-features", action="store_true")
    parser.add_argument("--save-all-obs", action="store_true")
    parser.add_argument("--wait-timeout", type=float, default=900.0)
    parser.add_argument("--require-markers", action="store_true")
    parser.add_argument("--open-rerun", action="store_true")
    parser.add_argument("--rerun-viewer", choices=["browser", "native"], default="browser")
    parser.add_argument("--rerun-grpc-port", type=int, default=0)
    parser.add_argument("--rerun-web-port", type=int, default=0)
    parser.add_argument(
        "--rerun-connect-url",
        default="",
        help="Connect to an existing Rerun gRPC proxy instead of spawning a viewer.",
    )
    parser.add_argument(
        "--rerun-application-id",
        default="Dream_live_simulated_mapping",
        help="Rerun application ID; share this with later mission stages.",
    )
    parser.add_argument(
        "--rerun-recording-id",
        default="",
        help="Stable Rerun recording ID for a multi-process mission session.",
    )
    parser.add_argument("--show-opencv", action="store_true")
    parser.add_argument("--rerun-every", type=int, default=1)
    parser.add_argument("--opencv-every", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--max-rerun-points", type=int, default=120000)
    parser.add_argument("--max-ply-points", type=int, default=200000)
    parser.add_argument("--rerun-point-radius", type=float, default=0.015)
    parser.add_argument("--exploration-control-dir", default="")
    parser.add_argument("--frontier-every", type=int, default=1)
    parser.add_argument("--frontier-goal-min-hold-frames", type=int, default=12)
    parser.add_argument("--frontier-min-component-cells", type=int, default=3)
    parser.add_argument("--frontier-min-distance-m", type=float, default=0.35)
    parser.add_argument("--frontier-max-distance-m", type=float, default=8.0)
    parser.add_argument("--frontier-goal-standoff-m", type=float, default=0.30)
    parser.add_argument("--frontier-goal-max-standoff-m", type=float, default=0.80)
    parser.add_argument("--frontier-start-snap-radius-m", type=float, default=0.80)
    parser.add_argument(
        "--frontier-selection-policy",
        choices=[
            "dream",
            "frontier",
            "geometry_only",
            "nearest",
            "random",
            "vlfm",
        ],
        default="dream",
    )
    parser.add_argument(
        "--fixture-target-selection-policy",
        choices=["dream", "uncertainty_only", "geometry_only"],
        default=None,
        help=(
            "Ranking rule for already discovered authoritative fixtures. "
            "When omitted, inherit --frontier-selection-policy for backward "
            "compatibility with frozen runs."
        ),
    )
    parser.add_argument("--frontier-random-seed", type=int, default=0)
    parser.add_argument(
        "--frontier-graph-guidance-weight",
        type=float,
        default=0.0,
        help=(
            "Weight in [0,1] assigned to online graph uncertainty when ranking "
            "frontiers. Zero preserves the frozen geometry-only behavior."
        ),
    )
    parser.add_argument(
        "--frontier-graph-influence-radius-m",
        type=float,
        default=2.5,
        help=(
            "World-space Gaussian influence radius for unresolved online "
            "fixture anchors."
        ),
    )
    parser.add_argument("--vlfm-target-text", default="")
    parser.add_argument("--vlfm-blip2-url", default="http://127.0.0.1:12182/blip2itm")
    parser.add_argument("--vlfm-timeout-sec", type=float, default=30.0)
    parser.add_argument("--max-vlfm-calls", type=int, default=0)
    parser.add_argument("--max-path-length-m", type=float, default=0.0)
    parser.add_argument("--navigation-failed-goal-exclusion-radius-m", type=float, default=0.75)
    parser.add_argument("--navigation-failed-goal-cooldown-frames", type=int, default=80)
    parser.add_argument(
        "--fixture-classes",
        default="",
        help="All large-object classes tracked in the online world model.",
    )
    parser.add_argument(
        "--fixture-inspection-classes",
        default=None,
        help=(
            "Subset of --fixture-classes eligible for P100 active inspection. "
            "When omitted, all fixture classes are eligible; an explicit empty "
            "value keeps perception enabled but disables the P100 queue."
        ),
    )
    parser.add_argument(
        "--fixture-mutually-exclusive-class-pairs",
        default="bed:shelf,bed:desk,bed:stand",
        help=(
            "Unordered cross-class pairs whose large-object footprints cannot "
            "substantially occupy the same space."
        ),
    )
    parser.add_argument(
        "--fixture-conflict-stable-min-confirmations", type=int, default=3
    )
    parser.add_argument(
        "--fixture-conflict-min-candidate-overlap", type=float, default=0.35
    )
    parser.add_argument("--fixture-conflict-min-iou", type=float, default=0.12)
    parser.add_argument(
        "--fixture-conflict-strong-candidate-overlap", type=float, default=0.55
    )
    parser.add_argument(
        "--fixture-conflict-overlap-expansion-margin-m", type=float, default=0.10
    )
    parser.add_argument("--fixture-check-every", type=int, default=20)
    parser.add_argument("--fixture-min-frames", type=int, default=20)
    parser.add_argument("--fixture-min-similarity", type=float, default=0.12)
    parser.add_argument("--fixture-class-min-similarity", default="")
    parser.add_argument(
        "--fixture-class-prompt-aliases",
        default="",
        help=(
            "Semicolon-separated canonical-class prompt ensembles, for example "
            "'table=table|cafe table;service counter=service counter|checkout counter'."
        ),
    )
    parser.add_argument("--fixture-min-score-margin", type=float, default=0.005)
    parser.add_argument("--fixture-dbscan-eps-m", type=float, default=0.45)
    parser.add_argument("--fixture-dbscan-min-samples", type=int, default=12)
    parser.add_argument("--fixture-min-cluster-points", type=int, default=20)
    parser.add_argument("--fixture-class-dbscan-eps-m", default="")
    parser.add_argument("--fixture-class-dbscan-min-samples", default="")
    parser.add_argument("--fixture-class-min-cluster-points", default="")
    parser.add_argument("--fixture-class-min-height-m", default="")
    parser.add_argument("--fixture-class-min-horizontal-span-m", default="")
    parser.add_argument("--fixture-class-min-horizontal-minor-span-m", default="")
    parser.add_argument("--fixture-class-max-horizontal-span-m", default="")
    parser.add_argument("--fixture-class-max-horizontal-minor-span-m", default="")
    parser.add_argument("--fixture-class-max-bbox-min-z-m", default="")
    parser.add_argument("--fixture-class-split-max-horizontal-span-m", default="")
    parser.add_argument("--fixture-class-split-min-gap-m", default="")
    parser.add_argument(
        "--fixture-horizontal-slab-classes",
        default="",
        help=(
            "Comma-separated shelf/rack-like classes allowed to use the "
            "conservative elevated horizontal-slab geometry branch."
        ),
    )
    parser.add_argument("--fixture-topk-per-class", type=int, default=4000)
    parser.add_argument("--fixture-association-distance-m", type=float, default=0.70)
    parser.add_argument(
        "--fixture-revisit-merge-classes",
        default="table",
        help=(
            "Comma-separated fixture classes eligible for conservative global "
            "track reconciliation after a later revisit."
        ),
    )
    parser.add_argument(
        "--fixture-revisit-merge-min-birth-gap-frames",
        type=int,
        default=60,
    )
    parser.add_argument(
        "--fixture-revisit-merge-max-center-distance-m",
        type=float,
        default=0.85,
    )
    parser.add_argument(
        "--fixture-revisit-merge-min-iou-3d",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--fixture-revisit-merge-min-footprint-overlap",
        type=float,
        default=0.65,
    )
    parser.add_argument(
        "--fixture-revisit-merge-min-source-jaccard",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--fixture-revisit-merge-max-history-distance-m",
        type=float,
        default=0.45,
    )
    parser.add_argument("--fixture-min-confirmations", type=int, default=3)
    parser.add_argument("--fixture-max-missed-checks", type=int, default=3)
    parser.add_argument(
        "--online-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Maintain probabilistic persistent tracks with visibility-gated "
            "negative evidence instead of deleting nodes by a global TTL."
        ),
    )
    parser.add_argument(
        "--online-memory-prior-existence", type=float, default=0.35
    )
    parser.add_argument(
        "--online-memory-positive-log-odds", type=float, default=1.0
    )
    parser.add_argument(
        "--online-memory-visible-miss-log-odds", type=float, default=-0.70
    )
    parser.add_argument(
        "--online-memory-vlm-positive-log-odds", type=float, default=1.80
    )
    parser.add_argument(
        "--online-memory-vlm-negative-log-odds", type=float, default=-2.20
    )
    parser.add_argument(
        "--online-memory-confirmation-probability", type=float, default=0.72
    )
    parser.add_argument(
        "--online-memory-retention-probability", type=float, default=0.30
    )
    parser.add_argument(
        "--online-memory-removal-probability", type=float, default=0.12
    )
    parser.add_argument(
        "--online-memory-min-visible-misses-for-removal",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--online-memory-occlusion-tolerance-m", type=float, default=0.15
    )
    parser.add_argument(
        "--online-memory-min-visible-samples", type=int, default=2
    )
    parser.add_argument(
        "--online-memory-move-threshold-m", type=float, default=0.35
    )
    parser.add_argument(
        "--fixture-online-vlm-verify",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Require an independent crop-based VLM classification before a "
            "stable SigLIP fixture can enter the online graph or P100 queue."
        ),
    )
    parser.add_argument("--fixture-online-vlm-model", default="qwen3-vl-flash")
    parser.add_argument(
        "--fixture-online-vlm-base-url",
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    parser.add_argument(
        "--fixture-online-vlm-classification-labels",
        default="",
        help=(
            "Contextual labels offered to the VLM, including non-actionable "
            "distractors such as grocery shelf. Defaults to --queries."
        ),
    )
    parser.add_argument("--fixture-online-vlm-min-confidence", type=float, default=0.62)
    parser.add_argument("--fixture-online-vlm-min-positive-views", type=int, default=1)
    parser.add_argument("--fixture-online-vlm-max-negative-views", type=int, default=2)
    parser.add_argument("--fixture-online-vlm-max-calls-per-check", type=int, default=1)
    parser.add_argument(
        "--fixture-online-vlm-selective",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Bypass VLM for stable high-confidence sensor consensus and send "
            "only ambiguous tracks to the cached asynchronous verifier."
        ),
    )
    parser.add_argument(
        "--fixture-online-vlm-direct-min-confirmations", type=int, default=4
    )
    parser.add_argument(
        "--fixture-online-vlm-direct-min-confidence", type=float, default=0.12
    )
    parser.add_argument(
        "--fixture-online-vlm-direct-min-score-margin", type=float, default=0.015
    )
    parser.add_argument(
        "--fixture-online-vlm-max-total-attempts", type=int, default=2
    )
    parser.add_argument(
        "--fixture-online-vlm-max-inflight-calls", type=int, default=1
    )
    parser.add_argument(
        "--fixture-online-vlm-crop-padding-px", type=int, default=36
    )
    parser.add_argument("--fixture-online-vlm-timeout-sec", type=int, default=60)
    parser.add_argument("--fixture-arrival-distance-m", type=float, default=0.50)
    parser.add_argument("--fixture-standoff-m", type=float, default=0.85)
    parser.add_argument("--fixture-min-standoff-m", type=float, default=0.55)
    parser.add_argument("--fixture-max-standoff-m", type=float, default=1.30)
    parser.add_argument("--fixture-required-surface-coverage", type=float, default=0.85)
    parser.add_argument(
        "--fixture-min-projected-support-area-ratio", type=float, default=0.0
    )
    parser.add_argument(
        "--fixture-class-min-projected-support-area-ratio",
        type=parse_class_projected_area_ratios,
        default={},
        metavar="CLASS=RATIO,...",
        help=(
            "Per-fixture override for the projected support-area planning and "
            "executor contract."
        ),
    )
    parser.add_argument("--fixture-image-margin-ratio", type=float, default=0.08)
    parser.add_argument(
        "--fixture-support-focus-classes",
        type=parse_inspection_support_focus_classes,
        default=parse_inspection_support_focus_classes(None),
        metavar="CLASS,...",
        help=(
            "Horizontal fixture classes planned with the same support-aware "
            "look-at orientation used by high-resolution capture."
        ),
    )
    parser.add_argument(
        "--fixture-support-focus-height-offsets-m",
        type=parse_inspection_support_focus_height_offsets,
        default=parse_inspection_support_focus_height_offsets(None),
        metavar="CLASS=METRES,...",
        help="Shared per-class support-focus vertical offsets.",
    )
    parser.add_argument("--fixture-goal-stall-frames", type=int, default=10)
    parser.add_argument("--fixture-goal-min-progress-m", type=float, default=0.05)
    parser.add_argument("--fixture-goal-exclusion-radius-m", type=float, default=0.45)
    parser.add_argument("--fixture-goal-max-viewpoint-attempts", type=int, default=3)
    parser.add_argument("--fixture-goal-max-total-failures", type=int, default=6)
    parser.add_argument("--inspection-capture-index", default="")
    parser.add_argument(
        "--online-fine-track-file",
        default="",
        help=(
            "Atomic fine-node handoff written by the active-inspection worker. "
            "Verified nodes are merged into the live Rerun hierarchy only; they "
            "do not affect exploration or fixture selection."
        ),
    )
    parser.add_argument(
        "--online-fine-done-file",
        default="",
        help="Optional worker completion marker used for the final Rerun snapshot.",
    )
    parser.add_argument(
        "--online-fine-final-wait-sec",
        type=float,
        default=0.0,
        help="Bounded wait for the active-inspection worker before the final snapshot.",
    )
    parser.add_argument("--fixture-goal-retry-cooldown-frames", type=int, default=40)
    parser.add_argument("--fixture-goal-max-executor-snap-m", type=float, default=0.35)
    parser.add_argument("--dynamic-memory-classes", default="")
    parser.add_argument("--dynamic-memory-check-every", type=int, default=20)
    parser.add_argument("--dynamic-memory-min-similarity", type=float, default=0.09)
    parser.add_argument("--dynamic-memory-class-min-similarity", default="")
    parser.add_argument("--dynamic-memory-dbscan-eps-m", type=float, default=0.16)
    parser.add_argument("--dynamic-memory-min-cluster-points", type=int, default=8)
    parser.add_argument("--dynamic-memory-association-distance-m", type=float, default=0.35)
    parser.add_argument("--auto-stop", action="store_true")
    parser.add_argument("--auto-stop-min-frames", type=int, default=60)
    parser.add_argument("--auto-stop-window", type=int, default=20)
    parser.add_argument(
        "--auto-stop-max-frontier-cells",
        type=int,
        default=20,
        help=(
            "Deprecated compatibility option. Layered stopping uses normalized "
            "--auto-stop-max-frontier-density instead."
        ),
    )
    parser.add_argument(
        "--auto-stop-max-frontier-density",
        type=float,
        default=0.01,
        help="Maximum frontier_cells / reachable_cells after inspection settling.",
    )
    parser.add_argument(
        "--auto-stop-no-valid-frontier-frames",
        type=int,
        default=30,
        help="Alternative frontier-exhaustion evidence after map growth settles.",
    )
    parser.add_argument(
        "--auto-stop-settled-exploration-frames",
        type=int,
        default=60,
        help=(
            "Frames without an active or in-flight inspection required after "
            "the latest fixture-graph identity change."
        ),
    )
    parser.add_argument(
        "--auto-stop-fixture-graph-stable-intervals",
        type=int,
        default=3,
        help="Consecutive fixture-check intervals with identical IDs/relations.",
    )
    parser.add_argument(
        "--auto-stop-fixture-graph-max-step-center-shift-m",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--auto-stop-fixture-graph-max-total-center-shift-m",
        type=float,
        default=0.30,
    )
    parser.add_argument("--auto-stop-max-explored-growth-ratio", type=float, default=0.01)
    parser.add_argument(
        "--auto-stop-max-semantic-growth-ratio",
        type=float,
        default=0.05,
        help="Maximum absolute semantic-point-count change over the settled window.",
    )
    parser.add_argument("--stalled-navigation-stop-frames", type=int, default=60)
    parser.add_argument("--enable-live-lidar", action="store_true")
    parser.add_argument("--lidar-live-resolution", type=float, default=0.05)
    parser.add_argument("--lidar-live-padding-m", type=float, default=1.0)
    parser.add_argument("--lidar-live-ray-stride", type=int, default=2)
    parser.add_argument("--lidar-live-min-hits", type=int, default=2)
    parser.add_argument("--lidar-navigation-warmup-frames", type=int, default=3)
    parser.add_argument("--lidar-planning-obstacle-inflation-m", type=float, default=0.18)
    parser.add_argument(
        "--lidar-fuse-rgbd-vertical-obstacles",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Project RGB-D vertical occupancy into the LiDAR navigation grid. "
            "Disabled by default because semantic-map false obstacles must not "
            "remove otherwise sensor-observed reachable fixture viewpoints."
        ),
    )
    args = parser.parse_args()

    capture_dir = Path(args.capture_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    exploration_control_dir = (
        Path(args.exploration_control_dir).expanduser().resolve()
        if args.exploration_control_dir
        else None
    )
    if exploration_control_dir is not None:
        exploration_control_dir.mkdir(parents=True, exist_ok=True)

    show_opencv = prepare_opencv_window(bool(args.show_opencv))

    device = resolve_runtime_device(args.device)
    queries = parse_queries(args.queries)
    fixture_classes = parse_queries(args.fixture_classes) if args.fixture_classes else []
    fixture_online_vlm_classification_labels = (
        parse_queries(args.fixture_online_vlm_classification_labels)
        if args.fixture_online_vlm_classification_labels
        else list(queries)
    )
    fixture_online_vlm_config = OnlineFixtureVerificationConfig(
        enabled=bool(args.fixture_online_vlm_verify),
        model=str(args.fixture_online_vlm_model),
        base_url=str(args.fixture_online_vlm_base_url or "") or None,
        classification_labels=tuple(fixture_online_vlm_classification_labels),
        authoritative_labels=tuple(fixture_classes),
        min_confidence=float(args.fixture_online_vlm_min_confidence),
        min_positive_views=int(args.fixture_online_vlm_min_positive_views),
        max_negative_views=int(args.fixture_online_vlm_max_negative_views),
        max_calls_per_check=int(args.fixture_online_vlm_max_calls_per_check),
        timeout_sec=int(args.fixture_online_vlm_timeout_sec),
        selective=bool(args.fixture_online_vlm_selective),
        direct_accept_min_confirmations=int(
            args.fixture_online_vlm_direct_min_confirmations
        ),
        direct_accept_min_confidence=float(
            args.fixture_online_vlm_direct_min_confidence
        ),
        direct_accept_min_score_margin=float(
            args.fixture_online_vlm_direct_min_score_margin
        ),
        max_total_attempts_per_track=int(
            args.fixture_online_vlm_max_total_attempts
        ),
        max_inflight_calls=int(
            args.fixture_online_vlm_max_inflight_calls
        ),
        crop_padding_px=int(args.fixture_online_vlm_crop_padding_px),
    )
    online_memory_config = OnlineMemoryConfig(
        enabled=bool(args.online_memory),
        prior_existence_probability=float(
            args.online_memory_prior_existence
        ),
        positive_log_odds=float(args.online_memory_positive_log_odds),
        visible_miss_log_odds=float(
            args.online_memory_visible_miss_log_odds
        ),
        vlm_positive_log_odds=float(
            args.online_memory_vlm_positive_log_odds
        ),
        vlm_negative_log_odds=float(
            args.online_memory_vlm_negative_log_odds
        ),
        confirmation_probability=float(
            args.online_memory_confirmation_probability
        ),
        retention_probability=float(
            args.online_memory_retention_probability
        ),
        removal_probability=float(args.online_memory_removal_probability),
        min_visible_misses_for_removal=int(
            args.online_memory_min_visible_misses_for_removal
        ),
        occlusion_tolerance_m=float(
            args.online_memory_occlusion_tolerance_m
        ),
        min_visible_samples=int(args.online_memory_min_visible_samples),
        max_depth_m=float(args.max_depth),
        move_threshold_m=float(args.online_memory_move_threshold_m),
    )
    if not 0.0 <= fixture_online_vlm_config.min_confidence <= 1.0:
        raise ValueError("--fixture-online-vlm-min-confidence must be within [0, 1]")
    if fixture_online_vlm_config.max_negative_views < 1:
        raise ValueError("--fixture-online-vlm-max-negative-views must be positive")
    if fixture_online_vlm_config.min_positive_views < 1:
        raise ValueError("--fixture-online-vlm-min-positive-views must be positive")
    if fixture_online_vlm_config.max_calls_per_check < 1:
        raise ValueError("--fixture-online-vlm-max-calls-per-check must be positive")
    if fixture_online_vlm_config.direct_accept_min_confirmations < 1:
        raise ValueError(
            "--fixture-online-vlm-direct-min-confirmations must be positive"
        )
    if fixture_online_vlm_config.max_total_attempts_per_track < 1:
        raise ValueError(
            "--fixture-online-vlm-max-total-attempts must be positive"
        )
    if fixture_online_vlm_config.max_inflight_calls < 1:
        raise ValueError(
            "--fixture-online-vlm-max-inflight-calls must be positive"
        )
    for option_name, option_value in (
        (
            "--fixture-online-vlm-direct-min-confidence",
            fixture_online_vlm_config.direct_accept_min_confidence,
        ),
        (
            "--online-memory-prior-existence",
            online_memory_config.prior_existence_probability,
        ),
        (
            "--online-memory-confirmation-probability",
            online_memory_config.confirmation_probability,
        ),
        (
            "--online-memory-retention-probability",
            online_memory_config.retention_probability,
        ),
        (
            "--online-memory-removal-probability",
            online_memory_config.removal_probability,
        ),
    ):
        if not 0.0 <= float(option_value) <= 1.0:
            raise ValueError(f"{option_name} must be within [0, 1]")
    if (
        online_memory_config.removal_probability
        >= online_memory_config.retention_probability
        or online_memory_config.retention_probability
        >= online_memory_config.confirmation_probability
    ):
        raise ValueError(
            "online memory probabilities must satisfy removal < retention "
            "< confirmation"
        )
    if online_memory_config.min_visible_misses_for_removal < 1:
        raise ValueError(
            "--online-memory-min-visible-misses-for-removal must be positive"
        )
    fixture_horizontal_slab_classes = (
        parse_queries(args.fixture_horizontal_slab_classes)
        if args.fixture_horizontal_slab_classes
        else []
    )
    fixture_inspection_classes = resolve_fixture_inspection_classes(
        fixture_classes,
        args.fixture_inspection_classes,
    )
    fixture_mutually_exclusive_pairs = parse_mutually_exclusive_fixture_pairs(
        args.fixture_mutually_exclusive_class_pairs
    )
    for option_name, option_value in (
        (
            "--fixture-conflict-min-candidate-overlap",
            args.fixture_conflict_min_candidate_overlap,
        ),
        ("--fixture-conflict-min-iou", args.fixture_conflict_min_iou),
        (
            "--fixture-conflict-strong-candidate-overlap",
            args.fixture_conflict_strong_candidate_overlap,
        ),
    ):
        if not 0.0 <= float(option_value) <= 1.0:
            raise ValueError(f"{option_name} must be within [0, 1]")
    if int(args.fixture_conflict_stable_min_confirmations) < 1:
        raise ValueError(
            "--fixture-conflict-stable-min-confirmations must be positive"
        )
    if float(args.fixture_conflict_overlap_expansion_margin_m) < 0.0:
        raise ValueError(
            "--fixture-conflict-overlap-expansion-margin-m must be non-negative"
        )
    for option_name, option_value in (
        ("--auto-stop-max-frontier-density", args.auto_stop_max_frontier_density),
        (
            "--auto-stop-max-explored-growth-ratio",
            args.auto_stop_max_explored_growth_ratio,
        ),
        (
            "--auto-stop-max-semantic-growth-ratio",
            args.auto_stop_max_semantic_growth_ratio,
        ),
    ):
        if float(option_value) < 0.0:
            raise ValueError(f"{option_name} must be non-negative")
    for option_name, option_value in (
        (
            "--auto-stop-no-valid-frontier-frames",
            args.auto_stop_no_valid_frontier_frames,
        ),
        (
            "--auto-stop-settled-exploration-frames",
            args.auto_stop_settled_exploration_frames,
        ),
        (
            "--auto-stop-fixture-graph-stable-intervals",
            args.auto_stop_fixture_graph_stable_intervals,
        ),
    ):
        if int(option_value) < 1:
            raise ValueError(f"{option_name} must be positive")
    for option_name, option_value in (
        (
            "--auto-stop-fixture-graph-max-step-center-shift-m",
            args.auto_stop_fixture_graph_max_step_center_shift_m,
        ),
        (
            "--auto-stop-fixture-graph-max-total-center-shift-m",
            args.auto_stop_fixture_graph_max_total_center_shift_m,
        ),
    ):
        if float(option_value) < 0.0:
            raise ValueError(f"{option_name} must be non-negative")
    fixture_cross_class_conflict_policy = {
        "enabled": bool(fixture_mutually_exclusive_pairs),
        "mutually_exclusive_class_pairs": sorted(
            ":".join(sorted(pair)) for pair in fixture_mutually_exclusive_pairs
        ),
        "stable_min_confirmations": int(
            args.fixture_conflict_stable_min_confirmations
        ),
        "stable_max_age_frames": (
            max(1, int(args.fixture_max_missed_checks))
            * max(1, int(args.fixture_check_every))
        ),
        "min_candidate_footprint_overlap_ratio": float(
            args.fixture_conflict_min_candidate_overlap
        ),
        "min_footprint_iou": float(args.fixture_conflict_min_iou),
        "strong_candidate_footprint_overlap_ratio": float(
            args.fixture_conflict_strong_candidate_overlap
        ),
        "overlap_expansion_margin_m": float(
            args.fixture_conflict_overlap_expansion_margin_m
        ),
        "precedence": "stable_or_lifecycle_track_over_late_incompatible_class_birth",
        "ground_truth_used": False,
    }
    dynamic_memory_classes = (
        parse_queries(args.dynamic_memory_classes) if args.dynamic_memory_classes else []
    )
    dynamic_memory_class_min_similarity = parse_class_float_map(
        args.dynamic_memory_class_min_similarity
    )
    fixture_class_min_similarity = parse_class_float_map(args.fixture_class_min_similarity)
    fixture_class_prompt_aliases = parse_class_prompt_aliases(
        args.fixture_class_prompt_aliases
    )
    fixture_class_dbscan_eps_m = parse_class_float_map(args.fixture_class_dbscan_eps_m)
    fixture_class_dbscan_min_samples = parse_class_int_map(
        args.fixture_class_dbscan_min_samples
    )
    fixture_class_min_cluster_points = parse_class_int_map(
        args.fixture_class_min_cluster_points
    )
    fixture_class_min_height_m = parse_class_float_map(args.fixture_class_min_height_m)
    fixture_class_min_horizontal_span_m = parse_class_float_map(
        args.fixture_class_min_horizontal_span_m
    )
    fixture_class_min_horizontal_minor_span_m = parse_class_float_map(
        args.fixture_class_min_horizontal_minor_span_m
    )
    fixture_class_max_horizontal_span_m = parse_class_float_map(
        args.fixture_class_max_horizontal_span_m
    )
    fixture_class_max_horizontal_minor_span_m = parse_class_float_map(
        args.fixture_class_max_horizontal_minor_span_m
    )
    fixture_class_max_bbox_min_z_m = parse_class_float_map(
        args.fixture_class_max_bbox_min_z_m
    )
    fixture_class_split_max_horizontal_span_m = parse_class_float_map(
        args.fixture_class_split_max_horizontal_span_m
    )
    fixture_class_split_min_gap_m = parse_class_float_map(
        args.fixture_class_split_min_gap_m
    )
    inspection_capture_index = (
        Path(args.inspection_capture_index).expanduser().resolve()
        if args.inspection_capture_index
        else None
    )
    online_fine_track_file = (
        Path(args.online_fine_track_file).expanduser().resolve()
        if args.online_fine_track_file
        else None
    )
    online_fine_done_file = (
        Path(args.online_fine_done_file).expanduser().resolve()
        if args.online_fine_done_file
        else None
    )
    target_query = extract_target_query(args.instruction, args.target_query)
    stop_on_found = bool(args.stop_on_found and target_query)
    pose_protocol = PoseProtocol(
        mode=args.pose_protocol,
        seed=args.pose_seed,
        translation_noise_std_m=args.pose_translation_noise_std_m,
        yaw_noise_std_deg=args.pose_yaw_noise_std_deg,
        translation_drift_m_per_m=args.pose_translation_drift_m_per_m,
        yaw_drift_deg_per_m=args.pose_yaw_drift_deg_per_m,
    )

    if args.stop_on_found and not target_query:
        raise ValueError("--stop-on-found requires --instruction or --target-query.")
    if args.instruction:
        print("[live-map] instruction:", args.instruction)
        print("[live-map] target_query:", target_query)

    voxel_map = make_voxel_map(
        output_dir=output_dir,
        device=device,
        voxel_resolution=args.voxel_resolution,
        grid_resolution=args.grid_resolution,
        max_depth=args.max_depth,
        min_depth=args.min_depth,
        obs_min_height=args.obs_min_height,
        obs_max_height=args.obs_max_height,
        ground_max_height=args.ground_max_height,
        obs_min_density=args.obs_min_density,
        pad_obstacles=args.pad_obstacles,
        use_owl_refine=args.use_owl_refine or args.search_mode == "dream",
        compression_features=not args.no_compress_features,
        # This mapper only appends RGB-D into the semantic voxel memory; unlike
        # RobotAgent it never replays dense per-pixel features for pose-graph
        # updates.  Retaining those compressed features costs about 28 MiB per
        # 640x360 frame and caused the 1200-frame hotel run to be OOM-killed.
        compact_observations=True,
    )

    visualizer = setup_rerun(
        args.open_rerun,
        output_dir,
        args.rerun_viewer,
        args.rerun_grpc_port,
        args.rerun_web_port,
        args.rerun_connect_url,
        args.rerun_application_id,
        args.rerun_recording_id,
    )
    frame_logs: list[dict[str, Any]] = []
    rejected_rgbd_frames: list[dict[str, Any]] = []
    previous_guard_depth: np.ndarray | None = None
    previous_guard_camera_pose: np.ndarray | None = None
    fused_rgbd_frames = 0
    runtime_dirs = {
        name: output_dir / name
        for name in ("rgb", "depth", "intrinsics", "camera_pose", "base_pose")
    }
    for directory in runtime_dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    fixture_online_vlm_client = (
        build_online_fixture_client(fixture_online_vlm_config)
        if fixture_online_vlm_config.enabled
        else None
    )
    fixture_online_vlm_runtime = (
        OnlineFixtureVerifierRuntime(
            runtime_dirs=runtime_dirs,
            config=fixture_online_vlm_config,
            client=fixture_online_vlm_client,
        )
        if fixture_online_vlm_config.enabled
        and fixture_online_vlm_client is not None
        else None
    )
    fixture_online_vlm_reports: list[dict[str, Any]] = []
    online_memory_events: list[dict[str, Any]] = []
    online_memory_event_cursor = 0
    online_memory_visibility_audit: dict[str, dict[str, Any]] = {}
    online_memory_events_path = output_dir / "online_memory_events.jsonl"
    if online_memory_events_path.exists():
        online_memory_events_path.unlink()
    checkpoint_dir = output_dir / "semantic_map_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    frames_jsonl_path = output_dir / "frames.jsonl"
    if frames_jsonl_path.exists():
        frames_jsonl_path.unlink()
    rejected_frames_jsonl_path = output_dir / "rejected_rgbd_frames.jsonl"
    if rejected_frames_jsonl_path.exists():
        rejected_frames_jsonl_path.unlink()
    search_checks: list[dict[str, Any]] = []
    search_checks_path = output_dir / "search_checks.jsonl"
    if search_checks_path.exists():
        search_checks_path.unlink()
    frontier_guidance_decisions_path = (
        output_dir / "frontier_guidance_decisions.jsonl"
    )
    if frontier_guidance_decisions_path.exists():
        frontier_guidance_decisions_path.unlink()
    start_time = time.time()
    processed = 0
    found_result: dict[str, Any] | None = None
    metric_history: list[dict[str, Any]] = []
    stop_reason: str | None = None
    fixture_candidates_latest: list[dict[str, Any]] = []
    visited_fixtures: list[dict[str, Any]] = []
    fixture_tracks: list[dict[str, Any]] = []
    fixture_candidate_rejections: list[dict[str, Any]] = []
    dynamic_memory_tracks: list[dict[str, Any]] = []
    dynamic_memory_candidates_latest: list[dict[str, Any]] = []
    active_fixture_goal: dict[str, Any] | None = None
    pending_fixture_count = 0
    fixture_planning_attempts: list[dict[str, Any]] = []
    fixture_failed_viewpoints: dict[str, list[list[float]]] = {}
    fixture_deferred_until: dict[str, int] = {}
    fixture_cooldown_failure_watermarks: dict[str, int] = {}
    fixture_navigation_failures: list[dict[str, Any]] = []
    fixture_failure_totals: dict[str, int] = {}
    abandoned_fixture_ids: set[str] = set()
    fixture_track_aliases: dict[str, str] = {}
    fixture_track_alias_audit: list[dict[str, Any]] = []
    fixture_history_ids: set[str] = set()
    # Reachability or worker failure never enters this set. It is populated
    # only by explicit semantic false-positive evidence, including the online
    # VLM gate below, so navigation failure cannot fabricate graph precision.
    rejected_false_fixture_ids: set[str] = set()
    vlm_false_rejection_state = evaluate_vlm_false_fixture_rejections([])
    known_inspection_fixture_ids: set[str] = set()
    fixture_graph_samples: list[dict[str, Any]] = []
    last_fixture_semantic_check_frame: int | None = None
    fixture_graph_state = fixture_graph_stability(
        fixture_graph_samples,
        required_stable_intervals=(
            args.auto_stop_fixture_graph_stable_intervals
        ),
        max_step_center_shift_m=(
            args.auto_stop_fixture_graph_max_step_center_shift_m
        ),
        max_total_center_shift_m=(
            args.auto_stop_fixture_graph_max_total_center_shift_m
        ),
    )
    inspection_state = classify_fixture_inspection_state(
        known_target_ids=known_inspection_fixture_ids
    )
    fixture_semantic_state = fixture_semantic_stop_state(
        fixture_checks_required=bool(fixture_classes),
        processed_frames=processed,
        last_check_frame=last_fixture_semantic_check_frame,
        fixture_tracks=fixture_tracks,
        fixture_candidate_rejections=fixture_candidate_rejections,
        min_confirmations=args.fixture_min_confirmations,
        check_every=args.fixture_check_every,
        max_missed_checks=args.fixture_max_missed_checks,
        min_mean_score_margin=args.fixture_min_score_margin,
        min_candidate_points=max(
            1,
            2 * int(args.fixture_dbscan_min_samples),
        ),
        rejected_false_ids=rejected_false_fixture_ids,
        aliases=fixture_track_aliases,
        verification_required=fixture_online_vlm_config.enabled,
    )
    settled_exploration_frames = 0
    settled_metric_history: list[dict[str, int]] = []
    settled_explored_growth_ratio: float | None = None
    settled_semantic_growth_ratio_abs: float | None = None
    frontier_density: float | None = None
    no_valid_frontier_streak = 0
    last_world_model_stop_decision: dict[str, Any] | None = None
    post_wait_world_model_stop_decision: dict[str, Any] | None = None
    consumed_online_fine_failure_ids: set[str] = set()
    online_fine_failure_actions: list[dict[str, Any]] = []
    online_fine_completed_visits: list[dict[str, Any]] = []
    online_fine_feedback_ignored: list[dict[str, Any]] = []
    pending_online_fine_fixtures: dict[str, dict[str, Any]] = {}
    online_fine_completed_parent_ids: set[str] = set()
    online_fine_in_progress_parent_ids: set[str] = set()
    online_fine_retry_blocked_parent_ids: set[str] = set()
    active_goal_progress: dict[str, Any] | None = None
    latest_frontier_result: dict[str, Any] | None = None
    frontier_goal_lease: dict[str, Any] | None = None
    frontier_goal_lease_start_frame = -1
    pending_frontier_guidance_audits: dict[str, dict[str, Any]] = {}
    navigation_failed_goals: list[dict[str, Any]] = []
    navigation_failure_history: list[dict[str, Any]] = []
    vlfm_frontier_values: dict[tuple[int, int], float] = {}
    vlfm_call_count = 0
    path_length_m = 0.0
    previous_ground_truth_xy: np.ndarray | None = None
    vlfm_client = (
        BLIP2ITMClient(url=args.vlfm_blip2_url, timeout_sec=args.vlfm_timeout_sec)
        if args.frontier_selection_policy == "vlfm"
        else None
    )
    vlfm_target_text = (
        args.vlfm_target_text.strip()
        or args.target_query.strip()
        or args.instruction.strip()
        or args.queries.strip()
    )
    no_valid_navigation_streak = 0
    lidar_occupancy = (
        SparseLidarOccupancy(
            resolution_m=args.lidar_live_resolution,
            min_occupied_hits=args.lidar_live_min_hits,
            ray_stride=args.lidar_live_ray_stride,
        )
        if args.enable_live_lidar
        else None
    )
    lidar_map_vis: np.ndarray | None = None
    lidar_map_meta: dict[str, Any] | None = None
    planning_map_source = "rgbd_semantic_projection"

    def request_graceful_stop(signum: int, _frame: Any) -> None:
        STOP_SIGNAL["requested"] = True
        STOP_SIGNAL["name"] = signal.Signals(signum).name
        print(f"[live-map] received {STOP_SIGNAL['name']}; finishing current frame and checkpointing", flush=True)

    previous_signal_handlers = {
        signum: signal.signal(signum, request_graceful_stop)
        for signum in (signal.SIGINT, signal.SIGTERM)
    }

    try:
        for frame_idx in range(args.expected_frames):
            fixture_graph_identity_changed = False
            frame = wait_for_frame_marker(
                capture_dir=capture_dir,
                frame_idx=frame_idx,
                timeout_s=args.wait_timeout,
                require_marker=args.require_markers,
            )
            frame_start = time.time()
            rgb, depth, K, camera_pose_gt, base_pose_gt = load_frame_arrays(frame, args.depth_scale)
            ground_truth_xy = np.asarray(base_pose_gt[:2, 3], dtype=np.float64)
            if previous_ground_truth_xy is not None:
                path_length_m += float(np.linalg.norm(ground_truth_xy - previous_ground_truth_xy))
            previous_ground_truth_xy = ground_truth_xy
            camera_pose, base_pose, pose_error = pose_protocol.apply(camera_pose_gt, base_pose_gt)
            rgb, depth, K = resize_rgbd_and_k(rgb, depth, K, args.height, args.width)
            rgbd_frame_guard = evaluate_stale_rgbd_frame(
                previous_guard_depth,
                depth,
                previous_guard_camera_pose,
                camera_pose,
                translation_threshold_m=args.stale_rgbd_translation_threshold_m,
                rotation_threshold_deg=args.stale_rgbd_rotation_threshold_deg,
                depth_atol_m=args.stale_rgbd_depth_atol_m,
                duplicate_pixel_ratio=args.stale_rgbd_duplicate_pixel_ratio,
                max_depth_mae_m=args.stale_rgbd_max_depth_mae_m,
            )
            adapter_settle = frame.get("rgbd_settle") if isinstance(frame, dict) else None
            adapter_unresolved = bool(
                isinstance(adapter_settle, dict)
                and (
                    adapter_settle.get("unresolved_stale_at_limit")
                    or adapter_settle.get("unresolved_sensor_pose_command_at_limit")
                )
            )
            rgbd_rejected = bool(
                args.stale_rgbd_guard
                and (rgbd_frame_guard["reject"] or adapter_unresolved)
            )
            rgbd_frame_guard = {
                **rgbd_frame_guard,
                "enabled": bool(args.stale_rgbd_guard),
                "adapter_unresolved_observation_pose_pair": adapter_unresolved,
                "adapter_settle": adapter_settle,
                "rejected_from_semantic_fusion": rgbd_rejected,
            }
            # The comparison baseline is the last frame that was safe to fuse.
            # A rejected render must not replace it, otherwise a repeated stale
            # buffer could evade the following frame's check.
            if not rgbd_rejected:
                previous_guard_depth = depth.copy()
                previous_guard_camera_pose = camera_pose.copy()
            inspection_camera = CameraModel(
                width=int(rgb.shape[1]),
                height=int(rgb.shape[0]),
                intrinsics=K.astype(np.float64),
                t_base_camera=(np.linalg.inv(base_pose) @ camera_pose).astype(np.float64),
                min_depth_m=float(args.min_depth),
                max_depth_m=float(args.max_depth),
                image_margin_ratio=float(args.fixture_image_margin_ratio),
            )

            stem = f"{frame_idx:06d}"
            rgb_path = runtime_dirs["rgb"] / f"{stem}.png"
            depth_path = runtime_dirs["depth"] / f"{stem}.png"
            intrinsics_path = runtime_dirs["intrinsics"] / f"{stem}.npy"
            camera_pose_path = runtime_dirs["camera_pose"] / f"{stem}.npy"
            base_pose_path = runtime_dirs["base_pose"] / f"{stem}.npy"
            cv2.imwrite(str(rgb_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            depth_mm = np.clip(np.nan_to_num(depth, nan=0.0) * 1000.0, 0, 65535).astype(np.uint16)
            cv2.imwrite(str(depth_path), depth_mm)
            np.save(intrinsics_path, K.astype(np.float32))
            np.save(camera_pose_path, camera_pose.astype(np.float32))
            np.save(base_pose_path, base_pose.astype(np.float32))
            cv2.imwrite(str(output_dir / "rgb_latest.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(output_dir / "depth_latest.png"), depth_mm)
            np.save(output_dir / "intrinsics_latest.npy", K.astype(np.float32))
            np.save(output_dir / "camera_pose_latest.npy", camera_pose.astype(np.float32))
            np.save(output_dir / "base_pose_latest.npy", base_pose.astype(np.float32))

            finite = depth[np.isfinite(depth) & (depth > 0)]
            depth_min = float(finite.min()) if finite.size else None
            depth_median = float(np.median(finite)) if finite.size else None
            depth_max = float(finite.max()) if finite.size else None

            if not rgbd_rejected:
                voxel_map.process_rgbd_images(
                    rgb=rgb,
                    depth=depth.astype(np.float32),
                    intrinsics=K,
                    camera_pose=camera_pose,
                    base_pose=base_pose,
                    tracking_in_map_pose=np.eye(4, dtype=np.float32),
                    camera_in_tracking_pose=np.eye(4, dtype=np.float32),
                    base_in_tracking_pose=np.eye(4, dtype=np.float32),
                    obs_id=frame_idx,
                    save_all_obs=args.save_all_obs,
                    image_name=frame.get("image_name", f"{frame_idx:06d}.png"),
                    source_image_id=frame.get("image_id", frame_idx),
                    source_rgb_path=frame.get("rgb_link") or frame.get("rgb_path"),
                    source_depth_path=frame.get("depth_path"),
                )
                fused_rgbd_frames += 1
            else:
                rejected_record = {
                    "obs_id": int(frame_idx),
                    "image_name": frame.get("image_name", f"{frame_idx:06d}.png"),
                    "rgb_path": frame.get("rgb_link") or frame.get("rgb_path"),
                    "depth_path": frame.get("depth_path"),
                    "camera_pose_path": frame.get("camera_pose_path"),
                    "guard": rgbd_frame_guard,
                    "action": "semantic_voxel_fusion_skipped",
                    "lidar_and_navigation_pose_may_continue": True,
                    "ground_truth_used": False,
                }
                rejected_rgbd_frames.append(rejected_record)
                with rejected_frames_jsonl_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(rejected_record, ensure_ascii=False) + "\n")
                atomic_json(
                    output_dir / "rejected_rgbd_frames.json",
                    {
                        "schema_version": "dream/rejected-rgbd-frames/v1",
                        "count": len(rejected_rgbd_frames),
                        "frames": rejected_rgbd_frames,
                        "ground_truth_used": False,
                    },
                )
                print(
                    f"[live-map] rejected stale RGB-D frame {frame_idx} from semantic fusion: "
                    f"{rgbd_frame_guard['reason']}",
                    flush=True,
                )

            points, features, _, rgb_values = voxel_map.semantic_memory.get_pointcloud()
            semantic_points = 0 if points is None else int(points.shape[0])
            feature_dim = 0 if features is None else int(features.shape[-1])
            obstacles, explored = voxel_map.get_2d_map()
            map_vis = make_map_vis(obstacles, explored, voxel_map, base_pose)
            if lidar_occupancy is not None:
                lidar_occupancy.update_frame(frame)

            rgbd_obstacles_np = tensor_to_numpy_bool(obstacles)
            rgbd_explored_np = tensor_to_numpy_bool(explored)
            rgbd_grid_origin = (
                voxel_map.grid_origin.detach().cpu().numpy()
                if isinstance(voxel_map.grid_origin, torch.Tensor)
                else np.asarray(voxel_map.grid_origin)
            )
            rgbd_grid_resolution = float(voxel_map.grid_resolution)
            obstacles_np = rgbd_obstacles_np
            explored_np = rgbd_explored_np
            visibility_obstacles_np = rgbd_obstacles_np
            planning_history: np.ndarray | None = None
            planning_grid_origin = rgbd_grid_origin
            planning_grid_resolution = rgbd_grid_resolution
            planning_map_source = "rgbd_semantic_projection"
            if lidar_occupancy is not None and lidar_occupancy.frames > 0:
                (
                    obstacles_np,
                    explored_np,
                    planning_history,
                    planning_grid_origin,
                    lidar_planning_meta,
                ) = lidar_occupancy.planning_grid(
                    padding_m=args.lidar_live_padding_m,
                    obstacle_inflation_m=args.lidar_planning_obstacle_inflation_m,
                )
                (
                    visibility_obstacles_np,
                    _visibility_explored,
                    _visibility_history,
                    visibility_grid_origin,
                    visibility_planning_meta,
                ) = lidar_occupancy.planning_grid(
                    padding_m=args.lidar_live_padding_m,
                    obstacle_inflation_m=0.0,
                )
                if visibility_obstacles_np.shape != obstacles_np.shape or not np.allclose(
                    visibility_grid_origin, planning_grid_origin
                ):
                    raise RuntimeError(
                        "raw LiDAR visibility grid must match the inflated navigation grid"
                    )
                planning_grid_resolution = float(lidar_occupancy.resolution_m)
                navigation_fusion_meta: dict[str, Any]
                if args.lidar_fuse_rgbd_vertical_obstacles:
                    (
                        obstacles_np,
                        explored_np,
                        projected_rgbd_obstacles,
                        navigation_fusion_meta,
                    ) = fuse_rgbd_vertical_obstacles_into_lidar_grid(
                        lidar_obstacles=obstacles_np,
                        lidar_explored=explored_np,
                        lidar_grid_origin=planning_grid_origin,
                        lidar_resolution_m=planning_grid_resolution,
                        rgbd_obstacles=rgbd_obstacles_np,
                        rgbd_grid_origin=rgbd_grid_origin,
                        rgbd_resolution_m=rgbd_grid_resolution,
                    )
                    visibility_obstacles_np |= projected_rgbd_obstacles
                    planning_map_source = (
                        "fused_planar_lidar_and_rgbd_vertical_occupancy"
                    )
                else:
                    planning_map_source = (
                        "omnigibson_planar_lidar_live_occupancy"
                    )
                    navigation_fusion_meta = {
                        "schema_version": "dream/fused_navigation_obstacles/v1",
                        "enabled": False,
                        "ground_truth_used": False,
                        "reason": (
                            "planar_lidar_is_authoritative_for_navigation"
                        ),
                        "rgbd_semantic_mapping_enabled": True,
                    }
                lidar_map_meta = {
                    **lidar_planning_meta,
                    "visibility_obstacle_inflation_m": float(
                        visibility_planning_meta["planning_obstacle_inflation_m"]
                    ),
                    "visibility_obstacle_cells": int(
                        visibility_planning_meta["planning_obstacle_cells"]
                    ),
                    "navigation_obstacle_fusion": navigation_fusion_meta,
                }
            else:
                _unused_obstacles, _unused_explored, history_soft = voxel_map.get_2d_map(
                    return_history_id=True,
                    kernel=5,
                )
                planning_history = (
                    history_soft.detach().cpu().numpy()
                    if isinstance(history_soft, torch.Tensor)
                    else np.asarray(history_soft)
                )

            lidar_navigation_gate = (
                lidar_navigation_readiness(
                    accumulated_frames=lidar_occupancy.frames,
                    min_occupied_hits=lidar_occupancy.min_occupied_hits,
                    configured_warmup_frames=args.lidar_navigation_warmup_frames,
                )
                if lidar_occupancy is not None
                else {
                    "ready": True,
                    "reason": "live_lidar_disabled",
                    "ground_truth_used": False,
                }
            )
            if lidar_map_meta is not None:
                lidar_map_meta["navigation_warmup"] = lidar_navigation_gate

            robot_xyt = [
                float(base_pose[0, 3]),
                float(base_pose[1, 3]),
                yaw_from_pose(base_pose),
            ]
            navigation_failed_goals = [
                failure
                for failure in navigation_failed_goals
                if int(failure.get("expires_frame", -1)) > int(processed + 1)
            ]
            frame_execution = frame.get("navigation_execution") if isinstance(frame, dict) else None
            frame_execution = frame_execution if isinstance(frame_execution, dict) else {}
            executed_command = frame.get("navigation_command") if isinstance(frame, dict) else None
            executed_command = executed_command if isinstance(executed_command, dict) else {}
            executed_is_frontier = (
                bool(executed_command.get("ok"))
                and int(executed_command.get("priority", 0)) < 100
                and isinstance(executed_command.get("goal_xyt"), list)
            )
            executed_frontier_finished = bool(
                frame_execution.get("status") == "failed"
                or frame_execution.get("active_goal_reached_after_step")
            )
            if executed_is_frontier and not executed_frontier_finished:
                executed_goal_id = str(executed_command.get("goal_id") or "")
                leased_goal_id = str((frontier_goal_lease or {}).get("goal_id") or "")
                if frontier_goal_lease is None or executed_goal_id != leased_goal_id:
                    frontier_goal_lease = dict(executed_command)
                    frontier_goal_lease_start_frame = int(processed + 1)
            elif executed_is_frontier and executed_frontier_finished:
                frontier_goal_lease = None
                frontier_goal_lease_start_frame = -1
            if frame_execution.get("status") == "failed":
                failed_xy = frame_execution.get("requested_goal_xy")
                if not isinstance(failed_xy, list) or len(failed_xy) < 2:
                    failed_command = frame.get("navigation_command") or {}
                    failed_goal_xyt = failed_command.get("goal_xyt") or []
                    failed_xy = failed_goal_xyt[:2] if len(failed_goal_xyt) >= 2 else None
                if isinstance(failed_xy, list) and len(failed_xy) >= 2:
                    failure_record = {
                        "failed_frame": int(processed + 1),
                        "expires_frame": int(
                            processed + 1 + args.navigation_failed_goal_cooldown_frames
                        ),
                        "goal_xy": [float(failed_xy[0]), float(failed_xy[1])],
                        "source": frame_execution.get("source"),
                        "target_object_id": frame_execution.get("target_object_id"),
                        "reason": frame_execution.get("failure_reason")
                        or "navigation_execution_failed",
                        "progress_monitor": frame_execution.get("progress_monitor"),
                    }
                    duplicate = any(
                        int(item.get("failed_frame", -1)) == int(processed + 1)
                        and np.linalg.norm(
                            np.asarray(item.get("goal_xy"), dtype=np.float32)
                            - np.asarray(failure_record["goal_xy"], dtype=np.float32)
                        )
                        < 1e-4
                        for item in navigation_failed_goals
                    )
                    if not duplicate:
                        navigation_failed_goals.append(failure_record)
                        navigation_failure_history.append(failure_record)

            frontier_result: dict[str, Any] | None = None
            new_frontier_guidance_decision: dict[str, Any] | None = None
            should_recommend_frontier = (
                exploration_control_dir is not None
                and frame_idx % max(1, args.frontier_every) == 0
            )
            if should_recommend_frontier:
                active_frontier_fixture_id = str(
                    (
                        (active_fixture_goal or {}).get("target_object")
                        or {}
                    ).get("object_id")
                    or ""
                ).strip()
                frontier_graph_anchors = (
                    build_frontier_graph_uncertainty_anchors(
                        fixture_tracks,
                        current_frame=processed + 1,
                        visited_fixture_ids={
                            str(item.get("object_id") or "").strip()
                            for item in visited_fixtures
                            if str(item.get("object_id") or "").strip()
                        },
                        completed_fixture_ids=(
                            online_fine_completed_parent_ids
                        ),
                        rejected_fixture_ids=rejected_false_fixture_ids,
                        in_progress_fixture_ids=(
                            online_fine_in_progress_parent_ids
                            | online_fine_retry_blocked_parent_ids
                            | set(pending_online_fine_fixtures)
                        ),
                        active_fixture_id=(
                            active_frontier_fixture_id or None
                        ),
                    )
                )
                frontier_config = FrontierPolicyConfig(
                    min_component_cells=args.frontier_min_component_cells,
                    min_distance_m=args.frontier_min_distance_m,
                    max_distance_m=args.frontier_max_distance_m,
                    goal_standoff_m=args.frontier_goal_standoff_m,
                    goal_max_standoff_m=args.frontier_goal_max_standoff_m,
                    start_snap_radius_m=args.frontier_start_snap_radius_m,
                    selection_policy=args.frontier_selection_policy,
                    random_seed=args.frontier_random_seed,
                    graph_guidance_weight=(
                        args.frontier_graph_guidance_weight
                    ),
                    graph_influence_radius_m=(
                        args.frontier_graph_influence_radius_m
                    ),
                )

                def compute_frontier(
                    policy_config: FrontierPolicyConfig,
                ) -> dict[str, Any]:
                    return recommend_frontier_goal(
                        obstacles=obstacles_np,
                        explored=explored_np,
                        history=planning_history,
                        grid_origin=planning_grid_origin,
                        grid_resolution_m=planning_grid_resolution,
                        robot_xyt=[
                            float(base_pose[0, 3]),
                            float(base_pose[1, 3]),
                            yaw_from_pose(base_pose),
                        ],
                        excluded_goal_xy=[item["goal_xy"] for item in navigation_failed_goals],
                        goal_exclusion_radius_m=args.navigation_failed_goal_exclusion_radius_m,
                        candidate_language_values=vlfm_frontier_values,
                        graph_uncertainty_anchors=frontier_graph_anchors,
                        config=policy_config,
                    )

                if lidar_navigation_gate["ready"]:
                    frontier_candidate = compute_frontier(frontier_config)
                else:
                    frontier_candidate = {
                        "ok": False,
                        "reason": "lidar_navigation_warmup",
                        "navigation_warmup": lidar_navigation_gate,
                        "ground_truth_used": False,
                    }
                if (
                    vlfm_client is not None
                    and frontier_candidate.get("ok")
                    and not rgbd_rejected
                ):
                    active_cells = {
                        tuple(int(value) for value in item["frontier_grid"][:2])
                        for item in frontier_candidate.get("frontier_candidates", [])
                    }
                    new_cells = active_cells - set(vlfm_frontier_values)
                    vlfm_budget_available = (
                        args.max_vlfm_calls <= 0 or vlfm_call_count < args.max_vlfm_calls
                    )
                    if new_cells and vlfm_budget_available:
                        image_text_score = vlfm_client.cosine(rgb, vlfm_target_text)
                        vlfm_call_count += 1
                        for cell in new_cells:
                            vlfm_frontier_values[cell] = float(image_text_score)
                        frontier_candidate = compute_frontier(
                            frontier_config
                        )
                    vlfm_frontier_values = {
                        cell: value for cell, value in vlfm_frontier_values.items() if cell in active_cells
                    }
                frontier_candidate.update(
                    {
                        "obs_id": int(frame_idx),
                        "processed_frames": int(processed + 1),
                        "priority": 10,
                        "source": "dream_frontier",
                        "planning_map_source": planning_map_source,
                    }
                )
                if frontier_candidate.get("ok") and not frontier_candidate.get("goal_id"):
                    goal = frontier_candidate.get("goal_xyt") or []
                    frontier_candidate["goal_id"] = (
                        f"frontier:{processed + 1}:"
                        f"{float(goal[0]):.3f}:{float(goal[1]):.3f}"
                    )
                lease_age = (
                    int(processed + 1 - frontier_goal_lease_start_frame)
                    if frontier_goal_lease is not None and frontier_goal_lease_start_frame >= 0
                    else 0
                )
                retain_active_execution = bool(
                    executed_is_frontier and not executed_frontier_finished
                )
                retain_minimum_hold = bool(
                    frontier_goal_lease is not None
                    and lease_age < max(1, int(args.frontier_goal_min_hold_frames))
                )
                if frontier_goal_lease is not None and (
                    retain_active_execution or retain_minimum_hold
                ):
                    frontier_result = dict(frontier_goal_lease)
                    frontier_result.update(
                        {
                            "obs_id": int(frame_idx),
                            "processed_frames": int(processed + 1),
                            "lease_age_frames": lease_age,
                            "lease_retained": True,
                            "lease_reason": (
                                "executor_reports_active"
                                if retain_active_execution
                                else "minimum_hold_frames"
                            ),
                            "latest_candidate_goal_xyt": frontier_candidate.get("goal_xyt"),
                            "planning_map_source": planning_map_source,
                        }
                    )
                else:
                    frontier_result = frontier_candidate
                    if frontier_result.get("ok"):
                        geometry_counterfactual: dict[str, Any] | None = None
                        if (
                            float(args.frontier_graph_guidance_weight)
                            > 0.0
                        ):
                            geometry_counterfactual = compute_frontier(
                                replace(
                                    frontier_config,
                                    graph_guidance_weight=0.0,
                                )
                            )
                        frontier_goal_lease = dict(frontier_result)
                        frontier_goal_lease_start_frame = int(processed + 1)
                        frontier_result["lease_age_frames"] = 0
                        frontier_result["lease_retained"] = False
                        frontier_result["lease_reason"] = "new_frontier_goal"
                        new_frontier_guidance_decision = (
                            frontier_guidance_decision_record(
                                frontier_result,
                                frame_count=processed + 1,
                                obs_id=frame_idx,
                                anchors=frontier_graph_anchors,
                                graph_guidance_weight=(
                                    args.frontier_graph_guidance_weight
                                ),
                                graph_influence_radius_m=(
                                    args.frontier_graph_influence_radius_m
                                ),
                                geometry_counterfactual=(
                                    geometry_counterfactual
                                ),
                            )
                        )
                latest_frontier_result = frontier_result

            online_fine_feedback = load_online_fine_parent_feedback(
                online_fine_track_file
            )
            online_fine_feedback = canonicalize_online_fine_feedback(
                online_fine_feedback,
                fixture_track_aliases,
            )
            vlm_false_rejection_state = evaluate_vlm_false_fixture_rejections(
                online_fine_feedback["failed_parent_evidence"],
                existing_rejected_ids=rejected_false_fixture_ids,
                completed_parent_ids=online_fine_feedback[
                    "completed_parent_ids"
                ],
            )
            previous_rejected_false_ids = set(rejected_false_fixture_ids)
            rejected_false_fixture_ids = set(
                vlm_false_rejection_state["rejected_false_ids"]
            )
            newly_rejected_false_ids = (
                rejected_false_fixture_ids - previous_rejected_false_ids
            )
            restored_completed_fixture_ids = (
                previous_rejected_false_ids - rejected_false_fixture_ids
            )
            if newly_rejected_false_ids:
                abandoned_fixture_ids.difference_update(
                    newly_rejected_false_ids
                )
                visited_fixtures = [
                    item
                    for item in visited_fixtures
                    if str(item.get("object_id") or "")
                    not in newly_rejected_false_ids
                ]
                for target_id in newly_rejected_false_ids:
                    fixture_deferred_until.pop(target_id, None)
                    pending_online_fine_fixtures.pop(target_id, None)
                active_target_id = str(
                    ((active_fixture_goal or {}).get("target_object") or {}).get(
                        "object_id"
                    )
                    or ""
                )
                if active_target_id in newly_rejected_false_ids:
                    active_fixture_goal = None
                    active_goal_progress = None
            if (
                newly_rejected_false_ids or restored_completed_fixture_ids
            ) and fixture_candidates_latest:
                atomic_json(
                    output_dir / "fixture_scene_graph_latest.json",
                    online_fixture_graph(
                        authoritative_online_fixture_candidates(
                            fixture_candidates_latest,
                            verification_enabled=(
                                fixture_online_vlm_config.enabled
                            ),
                            rejected_ids=rejected_false_fixture_ids,
                        ),
                        processed + 1,
                        rejected_false_ids=rejected_false_fixture_ids,
                    ),
                )
            online_fine_transition = plan_online_fine_failure_transitions(
                completed_parent_ids=online_fine_feedback[
                    "completed_parent_ids"
                ],
                failed_parent_ids=(
                    set(online_fine_feedback["failed_parent_ids"])
                    - rejected_false_fixture_ids
                ),
                failed_parent_evidence=[
                    item
                    for item in online_fine_feedback[
                        "failed_parent_evidence"
                    ]
                    if str(item.get("target_id") or "")
                    not in rejected_false_fixture_ids
                ],
                in_progress_parent_ids=online_fine_feedback[
                    "in_progress_parent_ids"
                ],
                visited_fixtures=visited_fixtures,
                inspection_captures=load_algorithmic_inspection_captures(
                    inspection_capture_index
                ),
                consumed_failure_ids=consumed_online_fine_failure_ids,
                pending_captured_fixtures=pending_online_fine_fixtures,
            )
            online_fine_completed_parent_ids = set(
                online_fine_transition["completed_parent_ids"]
            )
            online_fine_in_progress_parent_ids = set(
                online_fine_transition["in_progress_parent_ids"]
            ) - rejected_false_fixture_ids
            online_fine_retry_blocked_parent_ids = set(
                online_fine_transition["retry_blocked_parent_ids"]
            ) - rejected_false_fixture_ids
            pending_online_fine_fixtures = dict(
                online_fine_transition["pending_captured_fixtures"]
            )
            online_fine_retry_blocked_parent_ids.update(
                pending_online_fine_fixtures
            )
            newly_consumed_failure_ids = set(
                online_fine_transition["newly_consumed_failure_ids"]
            )
            if online_fine_transition["completed_visits"]:
                online_fine_completed_visits.extend(
                    {
                        **dict(item),
                        "processed_frame": int(processed + 1),
                    }
                    for item in online_fine_transition["completed_visits"]
                )
            if (
                online_fine_transition["actions"]
                or online_fine_transition["completed_visits"]
            ):
                visited_fixtures = list(
                    online_fine_transition["visited_fixtures"]
                )
                for action in online_fine_transition["actions"]:
                    registered = register_fixture_inspection_failure(
                        frame_count=processed + 1,
                        target_object_id=action["target_id"],
                        active_goal=action["active_goal"],
                        goal_xy=action["goal_xy"],
                        reason=action["reason"],
                        goal_distance_m=0.0,
                        failed_viewpoints=fixture_failed_viewpoints,
                        failure_totals=fixture_failure_totals,
                        failure_records=fixture_navigation_failures,
                        deferred_until_frame=fixture_deferred_until,
                        cooldown_failure_watermarks=(
                            fixture_cooldown_failure_watermarks
                        ),
                        abandoned_fixture_ids=abandoned_fixture_ids,
                        max_viewpoint_attempts=(
                            args.fixture_goal_max_viewpoint_attempts
                        ),
                        max_total_failures=args.fixture_goal_max_total_failures,
                        retry_cooldown_frames=(
                            args.fixture_goal_retry_cooldown_frames
                        ),
                        capture_contract=action["capture_contract"],
                    )
                    online_fine_failure_actions.append(
                        {
                            **dict(action),
                            "processed_frame": int(processed + 1),
                            "registered_failure": registered,
                        }
                    )
                atomic_json(
                    output_dir / "visited_fixtures.json",
                    {
                        "visited": visited_fixtures,
                        "updated_at_frame": int(frame_idx),
                        "reason": "online_fine_parent_state_transition",
                    },
                )
            if online_fine_transition["ignored"]:
                online_fine_feedback_ignored.extend(
                    {
                        **dict(item),
                        "processed_frame": int(processed + 1),
                    }
                    for item in online_fine_transition["ignored"]
                )
            consumed_online_fine_failure_ids.update(newly_consumed_failure_ids)
            if (
                newly_consumed_failure_ids
                or online_fine_transition["completed_visits"]
            ):
                online_fine_failure_actions = online_fine_failure_actions[-200:]
                online_fine_completed_visits = online_fine_completed_visits[-200:]
                online_fine_feedback_ignored = online_fine_feedback_ignored[-200:]
                atomic_json(
                    output_dir / "online_fine_feedback_state.json",
                    {
                        "frame": int(processed + 1),
                        "consumed_failure_ids": sorted(
                            consumed_online_fine_failure_ids
                        ),
                        "completed_parent_ids": sorted(
                            online_fine_completed_parent_ids
                        ),
                        "in_progress_parent_ids": sorted(
                            online_fine_in_progress_parent_ids
                        ),
                        "retry_blocked_parent_ids": sorted(
                            online_fine_retry_blocked_parent_ids
                        ),
                        "rejected_false_fixture_ids": sorted(
                            rejected_false_fixture_ids
                        ),
                        "vlm_false_rejection_state": (
                            vlm_false_rejection_state
                        ),
                        "pending_captured_fixtures": pending_online_fine_fixtures,
                        "completed_visits": online_fine_completed_visits,
                        "failure_actions": online_fine_failure_actions,
                        "ignored_feedback": online_fine_feedback_ignored,
                        "ground_truth_used": False,
                    },
                )

            if active_fixture_goal is not None:
                active_goal_xy = np.asarray(active_fixture_goal["goal_xyt"][:2], dtype=np.float32)
                goal_distance = float(
                    np.linalg.norm(active_goal_xy - np.asarray(robot_xyt[:2], dtype=np.float32))
                )
                target_object = active_fixture_goal.get("target_object") or {}
                active_target_id = str(target_object.get("object_id") or "")
                goal_id = str(active_fixture_goal.get("goal_id") or "")
                execution = frame.get("navigation_execution") if isinstance(frame, dict) else None
                execution = execution if isinstance(execution, dict) else {}
                executed_command = (
                    frame.get("navigation_command") if isinstance(frame, dict) else None
                )
                executed_command = (
                    executed_command if isinstance(executed_command, dict) else {}
                )
                execution_state = active_inspection_execution_state(
                    active_fixture_goal,
                    executed_command,
                    execution,
                    max_executor_snap_m=args.fixture_goal_max_executor_snap_m,
                )
                active_attempt_identity = execution_state["active_identity"]
                if (
                    active_goal_progress is None
                    or active_goal_progress.get("attempt_identity")
                    != active_attempt_identity
                ):
                    active_goal_progress = {
                        "goal_id": goal_id,
                        "target_object_id": active_target_id,
                        "attempt_identity": active_attempt_identity,
                        "last_distance_m": goal_distance,
                        "best_distance_m": goal_distance,
                        "last_robot_xy": list(robot_xyt[:2]),
                        "stall_frames": 0,
                    }
                elif execution_state["may_accumulate_stall"]:
                    best_distance = float(
                        active_goal_progress.get("best_distance_m", goal_distance)
                    )
                    progress = best_distance - goal_distance
                    if progress < float(args.fixture_goal_min_progress_m):
                        active_goal_progress["stall_frames"] = int(
                            active_goal_progress.get("stall_frames", 0)
                        ) + 1
                    else:
                        active_goal_progress["stall_frames"] = 0
                        active_goal_progress["best_distance_m"] = goal_distance
                    active_goal_progress["last_distance_m"] = goal_distance
                    active_goal_progress["last_robot_xy"] = list(robot_xyt[:2])

                snap_distance = float(execution_state["snap_distance_m"] or 0.0)
                stalled = bool(
                    execution_state["may_accumulate_stall"]
                    and int((active_goal_progress or {}).get("stall_frames", 0))
                    >= int(args.fixture_goal_stall_frames)
                )
                failure_reason = resolve_active_inspection_failure_reason(
                    execution_state,
                    stalled=stalled,
                )
                if failure_reason:
                    register_fixture_inspection_failure(
                        frame_count=processed + 1,
                        target_object_id=active_target_id,
                        active_goal=active_fixture_goal,
                        goal_xy=active_goal_xy,
                        reason=failure_reason,
                        goal_distance_m=goal_distance,
                        failed_viewpoints=fixture_failed_viewpoints,
                        failure_totals=fixture_failure_totals,
                        failure_records=fixture_navigation_failures,
                        deferred_until_frame=fixture_deferred_until,
                        cooldown_failure_watermarks=(
                            fixture_cooldown_failure_watermarks
                        ),
                        abandoned_fixture_ids=abandoned_fixture_ids,
                        max_viewpoint_attempts=args.fixture_goal_max_viewpoint_attempts,
                        max_total_failures=args.fixture_goal_max_total_failures,
                        retry_cooldown_frames=args.fixture_goal_retry_cooldown_frames,
                        executor_goal_snap_distance_m=snap_distance,
                        executor_execution_evidence=(
                            active_inspection_execution_evidence(
                                execution_state,
                                execution,
                            )
                        ),
                    )
                    active_fixture_goal = None
                    active_goal_progress = None
                elif execution_state["matches_active_attempt"] and (
                    execution_state["reached"]
                    or goal_distance <= float(args.fixture_arrival_distance_m)
                ):
                    capture_contract = latest_inspection_capture_contract(
                        inspection_capture_index,
                        active_target_id,
                        goal_id=goal_id,
                        minimum_source_frame=int(
                            active_fixture_goal.get(
                                "issued_obs_id", active_fixture_goal.get("obs_id", -1)
                            )
                        ),
                    )
                    if inspection_capture_index is not None and (
                        capture_contract is None or not bool(capture_contract.get("passed"))
                    ):
                        if capture_contract is not None:
                            register_fixture_inspection_failure(
                                frame_count=processed + 1,
                                target_object_id=active_target_id,
                                active_goal=active_fixture_goal,
                                goal_xy=active_goal_xy,
                                reason="inspection_support_view_contract_failed",
                                goal_distance_m=goal_distance,
                                failed_viewpoints=fixture_failed_viewpoints,
                                failure_totals=fixture_failure_totals,
                                failure_records=fixture_navigation_failures,
                                deferred_until_frame=fixture_deferred_until,
                                cooldown_failure_watermarks=(
                                    fixture_cooldown_failure_watermarks
                                ),
                                abandoned_fixture_ids=abandoned_fixture_ids,
                                max_viewpoint_attempts=(
                                    args.fixture_goal_max_viewpoint_attempts
                                ),
                                max_total_failures=args.fixture_goal_max_total_failures,
                                retry_cooldown_frames=(
                                    args.fixture_goal_retry_cooldown_frames
                                ),
                                capture_contract=capture_contract,
                            )
                            active_fixture_goal = None
                            active_goal_progress = None
                    else:
                        target_snapshot = dict(active_fixture_goal["target_object"])
                        if active_target_id in online_fine_completed_parent_ids:
                            if not any(
                                str(item.get("object_id") or "")
                                == active_target_id
                                for item in visited_fixtures
                            ):
                                visited_fixtures.append(target_snapshot)
                            atomic_json(
                                output_dir / "visited_fixtures.json",
                                {
                                    "visited": visited_fixtures,
                                    "updated_at_frame": int(frame_idx),
                                    "reason": "online_fine_already_completed",
                                },
                            )
                        elif (
                            online_fine_track_file is not None
                            and capture_contract is not None
                            and capture_contract.get("capture_id")
                        ):
                            pending_online_fine_fixtures[active_target_id] = {
                                "target_object": target_snapshot,
                                "capture_id": str(capture_contract["capture_id"]),
                                "source_frame": capture_contract.get("source_frame"),
                                "goal_id": goal_id,
                                "goal_xyt": list(
                                    active_fixture_goal.get("goal_xyt") or []
                                ),
                                "captured_at_frame": int(processed + 1),
                                "ground_truth_used": False,
                            }
                            online_fine_retry_blocked_parent_ids.add(
                                active_target_id
                            )
                            atomic_json(
                                output_dir / "pending_online_fine_fixtures.json",
                                {
                                    "pending": pending_online_fine_fixtures,
                                    "updated_at_frame": int(frame_idx),
                                    "ground_truth_used": False,
                                },
                            )
                        else:
                            visited_fixtures.append(target_snapshot)
                            atomic_json(
                                output_dir / "visited_fixtures.json",
                                {
                                    "visited": visited_fixtures,
                                    "updated_at_frame": int(frame_idx),
                                },
                            )
                        active_fixture_goal = None
                        active_goal_progress = None

            fixture_history_ids = persistent_fixture_track_ids(
                visited_fixtures,
                additional_ids=durable_fixture_lifecycle_ids(
                    deferred_until_frame=fixture_deferred_until,
                    abandoned_fixture_ids=abandoned_fixture_ids,
                    pending_capture_ids=set(pending_online_fine_fixtures),
                    completed_parent_ids=online_fine_completed_parent_ids,
                    in_progress_parent_ids=online_fine_in_progress_parent_ids,
                    retry_blocked_parent_ids=(
                        online_fine_retry_blocked_parent_ids
                    ),
                    rejected_false_fixture_ids=rejected_false_fixture_ids,
                ),
                active_fixture_goal=active_fixture_goal,
            )
            should_check_fixtures = (
                bool(fixture_classes)
                and not rgbd_rejected
                and processed + 1 >= max(1, args.fixture_min_frames)
                and (processed + 1) % max(1, args.fixture_check_every) == 0
            )
            if should_check_fixtures:
                raw_observed_candidates = semantic_fixture_candidates(
                    voxel_map,
                    fixture_classes,
                    min_similarity=args.fixture_min_similarity,
                    dbscan_eps_m=args.fixture_dbscan_eps_m,
                    dbscan_min_samples=args.fixture_dbscan_min_samples,
                    min_cluster_points=args.fixture_min_cluster_points,
                    topk_per_class=args.fixture_topk_per_class,
                    competition_class_names=queries,
                    class_prompt_aliases=fixture_class_prompt_aliases,
                    class_min_similarity=fixture_class_min_similarity,
                    class_dbscan_eps_m=fixture_class_dbscan_eps_m,
                    class_dbscan_min_samples=fixture_class_dbscan_min_samples,
                    class_min_cluster_points=fixture_class_min_cluster_points,
                    class_min_height_m=fixture_class_min_height_m,
                    class_min_horizontal_span_m=fixture_class_min_horizontal_span_m,
                    class_min_horizontal_minor_span_m=fixture_class_min_horizontal_minor_span_m,
                    class_max_horizontal_span_m=fixture_class_max_horizontal_span_m,
                    class_max_horizontal_minor_span_m=(
                        fixture_class_max_horizontal_minor_span_m
                    ),
                    class_max_bbox_min_z_m=fixture_class_max_bbox_min_z_m,
                    class_split_max_horizontal_span_m=fixture_class_split_max_horizontal_span_m,
                    class_split_min_gap_m=fixture_class_split_min_gap_m,
                    horizontal_slab_classes=(
                        fixture_horizontal_slab_classes
                    ),
                    min_score_margin=args.fixture_min_score_margin,
                )
                observed_candidates, cross_class_rejections = (
                    filter_cross_class_fixture_conflicts(
                        raw_observed_candidates,
                        fixture_tracks,
                        frame_count=processed + 1,
                        lifecycle_track_ids=(
                            fixture_history_ids
                            - rejected_false_fixture_ids
                        ),
                        excluded_track_ids=rejected_false_fixture_ids,
                        mutually_exclusive_pairs=fixture_mutually_exclusive_pairs,
                        association_distance_m=(
                            args.fixture_association_distance_m
                        ),
                        stable_min_confirmations=(
                            args.fixture_conflict_stable_min_confirmations
                        ),
                        stable_max_age_frames=(
                            max(1, int(args.fixture_max_missed_checks))
                            * max(1, int(args.fixture_check_every))
                        ),
                        min_candidate_overlap=(
                            args.fixture_conflict_min_candidate_overlap
                        ),
                        min_iou=args.fixture_conflict_min_iou,
                        strong_candidate_overlap=(
                            args.fixture_conflict_strong_candidate_overlap
                        ),
                        overlap_expansion_margin_m=(
                            args.fixture_conflict_overlap_expansion_margin_m
                        ),
                    )
                )
                fixture_candidate_rejections.extend(cross_class_rejections)
                associate_fixture_tracks(
                    observed_candidates,
                    fixture_tracks,
                    args.fixture_association_distance_m,
                    frame_count=processed + 1,
                    single_candidate_per_track_classes={
                        class_name
                        for class_name, max_span in (
                            fixture_class_split_max_horizontal_span_m.items()
                        )
                        if float(max_span) > 0.0
                    },
                    aliases=fixture_track_aliases,
                    alias_audit=fixture_track_alias_audit,
                    revisit_merge_classes=set(
                        parse_queries(args.fixture_revisit_merge_classes)
                    ),
                    revisit_merge_min_birth_gap_frames=(
                        args.fixture_revisit_merge_min_birth_gap_frames
                    ),
                    revisit_merge_max_center_distance_m=(
                        args.fixture_revisit_merge_max_center_distance_m
                    ),
                    revisit_merge_min_iou_3d=(
                        args.fixture_revisit_merge_min_iou_3d
                    ),
                    revisit_merge_min_footprint_overlap=(
                        args.fixture_revisit_merge_min_footprint_overlap
                    ),
                    revisit_merge_min_source_jaccard=(
                        args.fixture_revisit_merge_min_source_jaccard
                    ),
                    revisit_merge_max_history_distance_m=(
                        args.fixture_revisit_merge_max_history_distance_m
                    ),
                )
                if fixture_track_aliases:
                    lifecycle = canonicalize_fixture_lifecycle_state(
                        aliases=fixture_track_aliases,
                        fixture_tracks=fixture_tracks,
                        visited_fixtures=visited_fixtures,
                        failed_viewpoints=fixture_failed_viewpoints,
                        failure_totals=fixture_failure_totals,
                        deferred_until_frame=fixture_deferred_until,
                        cooldown_failure_watermarks=(
                            fixture_cooldown_failure_watermarks
                        ),
                        failure_records=fixture_navigation_failures,
                        id_sets={
                            "abandoned": abandoned_fixture_ids,
                            "known": known_inspection_fixture_ids,
                            "completed": online_fine_completed_parent_ids,
                            "in_progress": online_fine_in_progress_parent_ids,
                            "retry_blocked": (
                                online_fine_retry_blocked_parent_ids
                            ),
                        },
                    )
                    visited_fixtures = lifecycle["visited_fixtures"]
                    fixture_failed_viewpoints = lifecycle[
                        "failed_viewpoints"
                    ]
                    fixture_failure_totals = lifecycle["failure_totals"]
                    fixture_deferred_until = lifecycle[
                        "deferred_until_frame"
                    ]
                    fixture_cooldown_failure_watermarks = lifecycle[
                        "cooldown_failure_watermarks"
                    ]
                    fixture_navigation_failures = lifecycle[
                        "failure_records"
                    ]
                    abandoned_fixture_ids = lifecycle["id_sets"][
                        "abandoned"
                    ]
                    known_inspection_fixture_ids = lifecycle["id_sets"][
                        "known"
                    ]
                    online_fine_completed_parent_ids = lifecycle["id_sets"][
                        "completed"
                    ]
                    online_fine_in_progress_parent_ids = lifecycle["id_sets"][
                        "in_progress"
                    ]
                    online_fine_retry_blocked_parent_ids = lifecycle[
                        "id_sets"
                    ]["retry_blocked"]
                    active_target = (
                        (active_fixture_goal or {}).get("target_object")
                        if isinstance(
                            (active_fixture_goal or {}).get("target_object"),
                            dict,
                        )
                        else {}
                    )
                    active_target_id = str(
                        active_target.get("object_id") or ""
                    )
                    canonical_active_id = canonical_fixture_id(
                        active_target_id,
                        fixture_track_aliases,
                    )
                    if (
                        active_fixture_goal is not None
                        and active_target_id
                        and canonical_active_id != active_target_id
                    ):
                        # Do not rewrite the in-flight command identity: capture
                        # attribution remains exact.  Its worker feedback is
                        # canonicalized above after completion.
                        active_fixture_goal["canonical_target_id"] = (
                            canonical_active_id
                        )
                fixture_observed_ids = {
                    str(track.get("object_id") or "")
                    for track in fixture_tracks
                    if int(track.get("last_seen_frame", -1))
                    == int(processed + 1)
                }
                fixture_observable_ids, fixture_visibility_audit = (
                    observable_track_ids(
                        fixture_tracks,
                        depth=depth,
                        intrinsics=K,
                        camera_pose=camera_pose,
                        config=online_memory_config,
                    )
                    if online_memory_config.enabled
                    else (set(), {})
                )
                online_memory_visibility_audit = {
                    f"fixture:{track_id}": evidence
                    for track_id, evidence in fixture_visibility_audit.items()
                }
                update_online_memory(
                    fixture_tracks,
                    frame_count=processed + 1,
                    observed_track_ids=fixture_observed_ids,
                    observable_track_ids_set=fixture_observable_ids,
                    persistent_track_ids=fixture_history_ids,
                    min_confirmations=args.fixture_min_confirmations,
                    config=online_memory_config,
                    events=online_memory_events,
                    scope="fixture",
                )
                fixture_candidates_latest = confirmed_fixture_tracks(
                    fixture_tracks,
                    frame_count=processed + 1,
                    min_confirmations=args.fixture_min_confirmations,
                    max_missed_checks=args.fixture_max_missed_checks,
                    check_every=args.fixture_check_every,
                    persistent_track_ids=fixture_history_ids,
                    use_probabilistic_memory=online_memory_config.enabled,
                )
                if (
                    fixture_online_vlm_config.enabled
                    and fixture_online_vlm_runtime is not None
                ):
                    verification_reports = fixture_online_vlm_runtime.update(
                        fixture_candidates_latest,
                        frame_count=processed + 1,
                        min_confirmations=args.fixture_min_confirmations,
                    )
                    fixture_online_vlm_reports.extend(verification_reports)
                    fixture_tracks_by_id = {
                        str(track.get("object_id") or ""): track
                        for track in fixture_tracks
                    }
                    for candidate in fixture_candidates_latest:
                        state = candidate.get("online_vlm_verification")
                        track = fixture_tracks_by_id.get(
                            str(candidate.get("object_id") or "")
                        )
                        if isinstance(state, dict) and track is not None:
                            track["online_vlm_verification"] = copy.deepcopy(
                                state
                            )
                        if (
                            isinstance(state, dict)
                            and state.get("status") == "rejected"
                        ):
                            rejected_false_fixture_ids.add(
                                str(candidate.get("object_id") or "")
                            )
                    update_online_memory(
                        fixture_tracks,
                        frame_count=processed + 1,
                        observed_track_ids=fixture_observed_ids,
                        observable_track_ids_set=fixture_observable_ids,
                        persistent_track_ids=fixture_history_ids,
                        min_confirmations=args.fixture_min_confirmations,
                        config=online_memory_config,
                        events=online_memory_events,
                        scope="fixture",
                    )
                    fixture_candidates_latest = confirmed_fixture_tracks(
                        fixture_tracks,
                        frame_count=processed + 1,
                        min_confirmations=args.fixture_min_confirmations,
                        max_missed_checks=args.fixture_max_missed_checks,
                        check_every=args.fixture_check_every,
                        persistent_track_ids=fixture_history_ids,
                        use_probabilistic_memory=(
                            online_memory_config.enabled
                        ),
                    )
                    atomic_json(
                        output_dir / "online_fixture_vlm_verification_latest.json",
                        {
                            "schema_version": (
                                "dream/online_fixture_vlm_verification_log/v2"
                            ),
                            "frame": int(frame_idx),
                            "enabled": True,
                            "model": fixture_online_vlm_config.model,
                            "selective": bool(
                                fixture_online_vlm_config.selective
                            ),
                            "max_inflight_calls": int(
                                fixture_online_vlm_config.max_inflight_calls
                            ),
                            "min_positive_views": int(
                                fixture_online_vlm_config.min_positive_views
                            ),
                            "classification_labels": list(
                                fixture_online_vlm_config.classification_labels
                            ),
                            "authoritative_labels": list(
                                fixture_online_vlm_config.authoritative_labels
                            ),
                            "reports": fixture_online_vlm_reports,
                            "ground_truth_used": False,
                        },
                    )
                authoritative_fixture_candidates = (
                    authoritative_online_fixture_candidates(
                        fixture_candidates_latest,
                        verification_enabled=fixture_online_vlm_config.enabled,
                        rejected_ids=rejected_false_fixture_ids,
                    )
                )
                atomic_json(
                    output_dir / "fixture_candidates_latest.json",
                    {
                        "frame": int(frame_idx),
                        "classes": fixture_classes,
                        "raw_observed_candidates": raw_observed_candidates,
                        "observed_candidates": observed_candidates,
                        "rejected_candidates": cross_class_rejections,
                        "cross_class_conflict_policy": (
                            fixture_cross_class_conflict_policy
                        ),
                        "fixture_track_aliases": fixture_track_aliases,
                        "fixture_track_alias_audit": (
                            fixture_track_alias_audit
                        ),
                        "candidates": fixture_candidates_latest,
                        "authoritative_candidates": (
                            authoritative_fixture_candidates
                        ),
                        "online_vlm_gate_enabled": bool(
                            fixture_online_vlm_config.enabled
                        ),
                        "tracks": fixture_tracks,
                        "visited": visited_fixtures,
                    },
                )
                atomic_json(
                    output_dir / f"fixture_candidates_frame_{processed + 1:06d}.json",
                    {
                        "frame": int(frame_idx),
                        "classes": fixture_classes,
                        "raw_observed_candidates": raw_observed_candidates,
                        "observed_candidates": observed_candidates,
                        "rejected_candidates": cross_class_rejections,
                        "cross_class_conflict_policy": (
                            fixture_cross_class_conflict_policy
                        ),
                        "fixture_track_aliases": fixture_track_aliases,
                        "fixture_track_alias_audit": (
                            fixture_track_alias_audit
                        ),
                        "confirmed_candidates": fixture_candidates_latest,
                        "authoritative_candidates": (
                            authoritative_fixture_candidates
                        ),
                        "online_vlm_gate_enabled": bool(
                            fixture_online_vlm_config.enabled
                        ),
                        "ground_truth_used": False,
                    },
                )
                fixture_graph = online_fixture_graph(
                    authoritative_fixture_candidates,
                    processed + 1,
                    rejected_false_ids=rejected_false_fixture_ids,
                )
                atomic_json(output_dir / "fixture_scene_graph_latest.json", fixture_graph)
                atomic_json(
                    output_dir / f"fixture_scene_graph_frame_{processed + 1:06d}.json",
                    fixture_graph,
                )
                graph_sample = fixture_graph_stability_sample(
                    authoritative_fixture_candidates,
                    frame_count=processed + 1,
                )
                previous_signature = (
                    fixture_graph_samples[-1].get("signature")
                    if fixture_graph_samples
                    else None
                )
                fixture_graph_identity_changed = bool(
                    previous_signature is not None
                    and previous_signature != graph_sample.get("signature")
                )
                fixture_graph_samples.append(graph_sample)
                maximum_graph_samples = (
                    max(1, int(args.auto_stop_fixture_graph_stable_intervals))
                    + 1
                )
                fixture_graph_samples = fixture_graph_samples[
                    -maximum_graph_samples:
                ]
                fixture_graph_state = fixture_graph_stability(
                    fixture_graph_samples,
                    required_stable_intervals=(
                        args.auto_stop_fixture_graph_stable_intervals
                    ),
                    max_step_center_shift_m=(
                        args.auto_stop_fixture_graph_max_step_center_shift_m
                    ),
                    max_total_center_shift_m=(
                        args.auto_stop_fixture_graph_max_total_center_shift_m
                    ),
                )
                last_fixture_semantic_check_frame = int(processed + 1)
            else:
                fixture_candidates_latest = confirmed_fixture_tracks(
                    fixture_tracks,
                    frame_count=processed + 1,
                    min_confirmations=args.fixture_min_confirmations,
                    max_missed_checks=args.fixture_max_missed_checks,
                    check_every=args.fixture_check_every,
                    persistent_track_ids=fixture_history_ids,
                    use_probabilistic_memory=online_memory_config.enabled,
                )
                authoritative_fixture_candidates = (
                    authoritative_online_fixture_candidates(
                        fixture_candidates_latest,
                        verification_enabled=fixture_online_vlm_config.enabled,
                        rejected_ids=rejected_false_fixture_ids,
                    )
                )
            inspection_lifecycle_ids = persistent_fixture_track_ids(
                visited_fixtures,
                additional_ids=durable_fixture_lifecycle_ids(
                    deferred_until_frame=fixture_deferred_until,
                    abandoned_fixture_ids=abandoned_fixture_ids,
                    pending_capture_ids=set(pending_online_fine_fixtures),
                    completed_parent_ids=online_fine_completed_parent_ids,
                    in_progress_parent_ids=online_fine_in_progress_parent_ids,
                    retry_blocked_parent_ids=(
                        online_fine_retry_blocked_parent_ids
                    ),
                    worker_failed_parent_ids=set(
                        online_fine_feedback["failed_parent_ids"]
                    ),
                    rejected_false_fixture_ids=rejected_false_fixture_ids,
                ),
                active_fixture_goal=active_fixture_goal,
            )
            known_inspection_fixture_ids = current_known_inspection_fixture_ids(
                authoritative_fixture_candidates,
                fixture_inspection_classes,
                lifecycle_ids=inspection_lifecycle_ids,
            )

            should_check_dynamic_memory = bool(dynamic_memory_classes) and not rgbd_rejected and (
                (processed + 1) % max(1, args.dynamic_memory_check_every) == 0
            )
            if should_check_dynamic_memory:
                dynamic_candidates = semantic_fixture_candidates(
                    voxel_map,
                    dynamic_memory_classes,
                    min_similarity=args.dynamic_memory_min_similarity,
                    dbscan_eps_m=args.dynamic_memory_dbscan_eps_m,
                    min_cluster_points=args.dynamic_memory_min_cluster_points,
                    topk_per_class=args.fixture_topk_per_class,
                    class_min_similarity=dynamic_memory_class_min_similarity,
                    min_score_margin=0.0,
                )
                dynamic_candidates = assign_support_parents(
                    dynamic_candidates,
                    authoritative_fixture_candidates,
                )
                associated_dynamic = associate_fixture_tracks(
                    dynamic_candidates,
                    dynamic_memory_tracks,
                    args.dynamic_memory_association_distance_m,
                    frame_count=processed + 1,
                    center_update_alpha=0.5,
                )
                dynamic_observed_ids = {
                    str(track.get("object_id") or "")
                    for track in dynamic_memory_tracks
                    if int(track.get("last_seen_frame", -1))
                    == int(processed + 1)
                }
                dynamic_observable_ids, dynamic_visibility_audit = (
                    observable_track_ids(
                        dynamic_memory_tracks,
                        depth=depth,
                        intrinsics=K,
                        camera_pose=camera_pose,
                        config=online_memory_config,
                    )
                    if online_memory_config.enabled
                    else (set(), {})
                )
                online_memory_visibility_audit.update(
                    {
                        f"dynamic:{track_id}": evidence
                        for track_id, evidence in dynamic_visibility_audit.items()
                    }
                )
                update_online_memory(
                    dynamic_memory_tracks,
                    frame_count=processed + 1,
                    observed_track_ids=dynamic_observed_ids,
                    observable_track_ids_set=dynamic_observable_ids,
                    persistent_track_ids=set(),
                    min_confirmations=2,
                    config=online_memory_config,
                    events=online_memory_events,
                    scope="dynamic",
                )
                dynamic_memory_candidates_latest = (
                    memory_candidates(
                        dynamic_memory_tracks,
                        min_confirmations=2,
                    )
                    if online_memory_config.enabled
                    else list(dynamic_memory_tracks)
                )
                atomic_json(
                    output_dir / f"dynamic_candidates_frame_{processed + 1:06d}.json",
                    {
                        "frame": int(frame_idx),
                        "classes": dynamic_memory_classes,
                        "observed_candidates": associated_dynamic,
                        "memory_candidates": dynamic_memory_candidates_latest,
                        "ground_truth_used": False,
                    },
                )
                atomic_json(
                    output_dir / "dynamic_candidates_latest.json",
                    {
                        "frame": int(frame_idx),
                        "classes": dynamic_memory_classes,
                        "observed_candidates": associated_dynamic,
                        "memory_candidates": dynamic_memory_candidates_latest,
                        "tracks": dynamic_memory_tracks,
                        "ground_truth_used": False,
                    },
                )

            if online_memory_config.enabled and (
                should_check_fixtures or should_check_dynamic_memory
            ):
                append_jsonl(
                    online_memory_events_path,
                    online_memory_events[online_memory_event_cursor:],
                )
                online_memory_event_cursor = len(online_memory_events)
                atomic_json(
                    output_dir / "online_memory_latest.json",
                    online_memory_summary(
                        frame_count=processed + 1,
                        fixture_tracks=fixture_tracks,
                        dynamic_tracks=dynamic_memory_tracks,
                        events=online_memory_events,
                        visibility_audit=online_memory_visibility_audit,
                        config=online_memory_config,
                    ),
                )

            for deferred_id, retry_frame in list(fixture_deferred_until.items()):
                if int(retry_frame) <= int(processed + 1):
                    fixture_deferred_until.pop(deferred_id, None)
            pending_candidates = pending_fixture_inspection_candidates(
                authoritative_fixture_candidates,
                fixture_inspection_classes,
                visited_fixtures,
                association_distance_m=args.fixture_association_distance_m,
                current_frame=processed + 1,
                deferred_until_frame=fixture_deferred_until,
                abandoned_fixture_ids=abandoned_fixture_ids,
                externally_blocked_fixture_ids=(
                    online_fine_retry_blocked_parent_ids
                    | rejected_false_fixture_ids
                ),
            )
            pending_candidates = rank_pending_fixture_targets(
                pending_candidates,
                robot_xy=robot_xyt[:2],
                current_frame=processed + 1,
                policy=(
                    args.fixture_target_selection_policy
                    or args.frontier_selection_policy
                ),
            )
            pending_fixture_count = len(pending_candidates)
            completed_fixture_ids = {
                str(item.get("object_id") or "").strip()
                for item in visited_fixtures
                if str(item.get("object_id") or "").strip()
            } | set(online_fine_completed_parent_ids)
            queue_records: list[dict[str, Any]] = []
            if active_fixture_goal is None:
                for candidate in pending_candidates:
                    candidate_id = str(candidate.get("object_id") or "")
                    projected_area_threshold_resolution = (
                        resolve_projected_area_threshold(
                            target_class=candidate.get("class_name"),
                            default_ratio=(
                                args.fixture_min_projected_support_area_ratio
                            ),
                            class_ratios=(
                                args.fixture_class_min_projected_support_area_ratio
                            ),
                        )
                    )
                    resolved_min_projected_area_ratio = float(
                        projected_area_threshold_resolution[
                            "resolved_ratio"
                        ]
                    )
                    planning_variants = fixture_inspection_planning_variants(
                        candidate
                    )
                    planning_footprint_attempts: list[dict[str, Any]] = []
                    selected_planning_candidate = planning_variants[0]
                    recommendation: dict[str, Any] = {
                        "ok": False,
                        "reason": "inspection_planning_not_attempted",
                    }
                    for planning_candidate in planning_variants:
                        selected_planning_candidate = planning_candidate
                        recommendation = recommend_inspection_goal(
                            obstacles=obstacles_np,
                            explored=explored_np,
                            visibility_obstacles=visibility_obstacles_np,
                            grid_origin=planning_grid_origin,
                            grid_resolution_m=planning_grid_resolution,
                            robot_xyt=robot_xyt,
                            object_xy=planning_candidate["center"][:2],
                            object_bbox_min_xy=(
                                planning_candidate.get("bbox_min") or []
                            )[:2]
                            or None,
                            object_bbox_max_xy=(
                                planning_candidate.get("bbox_max") or []
                            )[:2]
                            or None,
                            preferred_standoff_m=args.fixture_standoff_m,
                            min_standoff_m=args.fixture_min_standoff_m,
                            max_standoff_m=args.fixture_max_standoff_m,
                            start_snap_radius_m=args.frontier_start_snap_radius_m,
                            excluded_goal_xy=fixture_failed_viewpoints.get(
                                candidate_id, []
                            ),
                            goal_exclusion_radius_m=(
                                args.fixture_goal_exclusion_radius_m
                            ),
                            fixture={
                                **planning_candidate,
                                "node_id": candidate_id,
                                "bbox_min": planning_candidate.get("bbox_min"),
                                "bbox_max": planning_candidate.get("bbox_max"),
                            },
                            camera=inspection_camera,
                            required_surface_coverage=(
                                args.fixture_required_surface_coverage
                            ),
                            min_projected_support_area_ratio=(
                                resolved_min_projected_area_ratio
                            ),
                            support_focus_classes=(
                                args.fixture_support_focus_classes
                            ),
                            support_focus_height_offsets_m=(
                                args.fixture_support_focus_height_offsets_m
                            ),
                        )
                        planning_footprint_attempts.append(
                            {
                                "footprint": planning_candidate.get(
                                    "inspection_planning_footprint"
                                ),
                                "bbox_min": planning_candidate.get("bbox_min"),
                                "bbox_max": planning_candidate.get("bbox_max"),
                                "ok": bool(recommendation.get("ok")),
                                "reason": recommendation.get("reason"),
                            }
                        )
                        if recommendation.get("ok"):
                            break
                    recommendation["inspection_planning_footprint"] = (
                        selected_planning_candidate.get(
                            "inspection_planning_footprint"
                        )
                    )
                    recommendation["inspection_planning_footprint_attempts"] = (
                        planning_footprint_attempts
                    )
                    recommendation[
                        "projected_area_threshold_resolution"
                    ] = projected_area_threshold_resolution
                    attempt = {
                        "frame": int(processed + 1),
                        "object_id": candidate.get("object_id"),
                        "class_name": candidate.get("class_name"),
                        "fixture_target_ranking": candidate.get(
                            "fixture_target_ranking"
                        ),
                        "planning_map_source": planning_map_source,
                        "recommendation": recommendation,
                    }
                    queue_records.append(attempt)
                    fixture_planning_attempts.append(attempt)
                    planning_exhaustion = (
                        plan_fixture_planning_exhaustion_failure(
                            frame_count=processed + 1,
                            candidate=candidate,
                            candidate_is_authoritative=True,
                            recommendation=recommendation,
                            failure_totals=fixture_failure_totals,
                            failure_records=fixture_navigation_failures,
                            deferred_until_frame=fixture_deferred_until,
                            cooldown_failure_watermarks=(
                                fixture_cooldown_failure_watermarks
                            ),
                            abandoned_fixture_ids=abandoned_fixture_ids,
                            active_fixture_goal=active_fixture_goal,
                            max_total_failures=(
                                args.fixture_goal_max_total_failures
                            ),
                            max_candidate_age_frames=(
                                max(1, int(args.fixture_max_missed_checks))
                                * max(1, int(args.fixture_check_every))
                            ),
                            min_candidate_confirmations=(
                                args.fixture_min_confirmations
                            ),
                        )
                    )
                    if planning_exhaustion is not None:
                        best_goal_xy = np.asarray(
                            planning_exhaustion["goal_xy"],
                            dtype=np.float32,
                        )
                        registered = register_fixture_inspection_failure(
                            frame_count=processed + 1,
                            target_object_id=planning_exhaustion[
                                "target_object_id"
                            ],
                            active_goal=planning_exhaustion["active_goal"],
                            goal_xy=best_goal_xy,
                            reason=planning_exhaustion["reason"],
                            goal_distance_m=float(
                                np.linalg.norm(
                                    best_goal_xy
                                    - np.asarray(robot_xyt[:2], dtype=np.float32)
                                )
                            ),
                            failed_viewpoints=fixture_failed_viewpoints,
                            failure_totals=fixture_failure_totals,
                            failure_records=fixture_navigation_failures,
                            deferred_until_frame=fixture_deferred_until,
                            cooldown_failure_watermarks=(
                                fixture_cooldown_failure_watermarks
                            ),
                            abandoned_fixture_ids=abandoned_fixture_ids,
                            max_viewpoint_attempts=(
                                args.fixture_goal_max_viewpoint_attempts
                            ),
                            max_total_failures=(
                                args.fixture_goal_max_total_failures
                            ),
                            retry_cooldown_frames=(
                                args.fixture_goal_retry_cooldown_frames
                            ),
                            planning_exhaustion_evidence=(
                                planning_exhaustion[
                                    "planning_exhaustion_evidence"
                                ]
                            ),
                        )
                        attempt["planning_exhaustion_terminal_failure"] = (
                            registered
                        )
                    elif not recommendation.get("ok"):
                        attempt["transient_planning_defer"] = (
                            defer_transient_fixture_planning_retry(
                                frame_count=processed + 1,
                                candidate=candidate,
                                recommendation=recommendation,
                                deferred_until_frame=fixture_deferred_until,
                                retry_interval_frames=max(
                                    1, int(args.fixture_check_every)
                                ),
                            )
                        )
                    if active_fixture_goal is None and recommendation.get("ok"):
                        attempt_index = next_fixture_viewpoint_attempt_index(
                            fixture_failure_totals,
                            candidate_id,
                        )
                        goal_id = f"{candidate_id}:viewpoint:{attempt_index}"
                        projection_context_path = (
                            output_dir
                            / "executor_projection_context"
                            / f"context_{frame_idx:06d}.npz"
                        )
                        write_projection_context(
                            projection_context_path,
                            obstacles=obstacles_np,
                            explored=explored_np,
                            visibility_obstacles=visibility_obstacles_np,
                            grid_origin=planning_grid_origin,
                            camera=inspection_camera,
                        )
                        projection_context = projection_context_metadata(
                            path=projection_context_path,
                            command_goal_id=goal_id,
                            target_object_id=candidate_id,
                            issued_obs_id=int(frame_idx),
                            grid_resolution_m=planning_grid_resolution,
                            camera=inspection_camera,
                            min_standoff_m=args.fixture_min_standoff_m,
                            max_standoff_m=args.fixture_max_standoff_m,
                            required_surface_coverage=(
                                args.fixture_required_surface_coverage
                            ),
                            min_projected_support_area_ratio=(
                                resolved_min_projected_area_ratio
                            ),
                            support_focus_classes=(
                                args.fixture_support_focus_classes
                            ),
                            support_focus_height_offsets_m=(
                                args.fixture_support_focus_height_offsets_m
                            ),
                            planning_map_source=planning_map_source,
                            projected_area_threshold_resolution=(
                                projected_area_threshold_resolution
                            ),
                        )
                        active_fixture_goal = {
                            **recommendation,
                            "issued_obs_id": int(frame_idx),
                            "obs_id": int(frame_idx),
                            "processed_frames": int(processed + 1),
                            "priority": 100,
                            "source": "fixture_semantic_track",
                            "planning_map_source": planning_map_source,
                            "mode": "inspect_support_object",
                            "target_object": selected_planning_candidate,
                            "fixture_target_ranking": candidate.get(
                                "fixture_target_ranking"
                            ),
                            "goal_id": goal_id,
                            "viewpoint_attempt": attempt_index,
                            "executor_projection_validation_context": (
                                projection_context
                            ),
                        }
                if abandoned_fixture_ids:
                    pending_candidates = [
                        candidate
                        for candidate in pending_candidates
                        if str(candidate.get("object_id") or "")
                        not in abandoned_fixture_ids
                    ]
                    pending_fixture_count = len(pending_candidates)
            active_inspection_id = str(
                ((active_fixture_goal or {}).get("target_object") or {}).get(
                    "object_id"
                )
                or ""
            ).strip()
            inspection_state = classify_fixture_inspection_state(
                known_target_ids=known_inspection_fixture_ids,
                completed_ids=completed_fixture_ids,
                rejected_false_ids=rejected_false_fixture_ids,
                abandoned_ids=abandoned_fixture_ids,
                deferred_ids=set(fixture_deferred_until),
                in_progress_ids=online_fine_in_progress_parent_ids,
                pending_capture_ids=set(pending_online_fine_fixtures),
                retry_blocked_ids=online_fine_retry_blocked_parent_ids,
                active_id=active_inspection_id or None,
            )
            if len(fixture_planning_attempts) > 1000:
                fixture_planning_attempts = fixture_planning_attempts[-1000:]
            queue_payload = {
                "frame": int(processed + 1),
                "planning_map_source": planning_map_source,
                "fixture_classes": fixture_classes,
                "fixture_inspection_classes": fixture_inspection_classes,
                "active": active_fixture_goal,
                "pending_count": int(pending_fixture_count),
                "pending": pending_candidates,
                "planning_attempts": queue_records,
                "visited": visited_fixtures,
                "failed_viewpoints": fixture_failed_viewpoints,
                "deferred_until_frame": fixture_deferred_until,
                "cooldown_failure_watermarks": (
                    fixture_cooldown_failure_watermarks
                ),
                "recent_navigation_failures": fixture_navigation_failures[-20:],
                "temporarily_excluded_navigation_goals": navigation_failed_goals,
                "abandoned_fixture_ids": sorted(abandoned_fixture_ids),
                "online_fine_completed_parent_ids": sorted(
                    online_fine_completed_parent_ids
                ),
                "online_fine_in_progress_parent_ids": sorted(
                    online_fine_in_progress_parent_ids
                ),
                "online_fine_retry_blocked_parent_ids": sorted(
                    online_fine_retry_blocked_parent_ids
                ),
                "consumed_online_fine_failure_ids": sorted(
                    consumed_online_fine_failure_ids
                ),
                "pending_online_fine_fixtures": pending_online_fine_fixtures,
                "inspection_completion_state": inspection_state,
                "rejected_false_fixture_ids": sorted(
                    rejected_false_fixture_ids
                ),
                "vlm_false_rejection_state": vlm_false_rejection_state,
            }
            atomic_json(output_dir / "inspection_goal_queue_latest.json", queue_payload)
            if exploration_control_dir is not None:
                atomic_json(exploration_control_dir / "inspection_goal_queue_latest.json", queue_payload)

            navigation_command: dict[str, Any] | None = None
            if active_fixture_goal is not None:
                navigation_command = dict(active_fixture_goal)
                navigation_command["obs_id"] = int(frame_idx)
                navigation_command["processed_frames"] = int(processed + 1)
                navigation_command["fallback_frontier"] = latest_frontier_result or {}
            elif latest_frontier_result is not None:
                navigation_command = dict(latest_frontier_result)
                navigation_command["obs_id"] = int(frame_idx)
                navigation_command["processed_frames"] = int(processed + 1)

            if new_frontier_guidance_decision is not None:
                issued_goal_id = str(
                    (navigation_command or {}).get("goal_id") or ""
                )
                decision_goal_id = str(
                    new_frontier_guidance_decision.get("goal_id") or ""
                )
                issued_as_navigation_command = bool(
                    decision_goal_id
                    and issued_goal_id == decision_goal_id
                    and int((navigation_command or {}).get("priority", 0))
                    < 100
                )
                new_frontier_guidance_decision.update(
                    {
                        "decision_event": "new_frontier_lease",
                        "issued_as_navigation_command": (
                            issued_as_navigation_command
                        ),
                        "executed_selection_changed_by_graph": bool(
                            issued_as_navigation_command
                            and new_frontier_guidance_decision.get(
                                "selection_changed_by_graph"
                            )
                        ),
                        "issued_navigation_goal_id": (
                            issued_goal_id or None
                        ),
                        "overridden_by_fixture_priority": bool(
                            navigation_command is not None
                            and int(navigation_command.get("priority", 0))
                            >= 100
                        ),
                    }
                )
                pending_frontier_guidance_audits.clear()
                if decision_goal_id and not issued_as_navigation_command:
                    pending_frontier_guidance_audits[decision_goal_id] = (
                        copy.deepcopy(new_frontier_guidance_decision)
                    )
                append_jsonl(
                    frontier_guidance_decisions_path,
                    [new_frontier_guidance_decision],
                )
            elif navigation_command is not None and int(
                navigation_command.get("priority", 0)
            ) < 100:
                issued_goal_id = str(
                    navigation_command.get("goal_id") or ""
                )
                pending_audit = pending_frontier_guidance_audits.pop(
                    issued_goal_id,
                    None,
                )
                if pending_audit is not None:
                    pending_audit.update(
                        {
                            "decision_event": (
                                "frontier_lease_first_issued"
                            ),
                            "issued_as_navigation_command": True,
                            "executed_selection_changed_by_graph": bool(
                                pending_audit.get(
                                    "selection_changed_by_graph"
                                )
                            ),
                            "issued_navigation_goal_id": issued_goal_id,
                            "issued_at_frame": int(processed + 1),
                            "issued_at_obs_id": int(frame_idx),
                            "overridden_by_fixture_priority": False,
                        }
                    )
                    append_jsonl(
                        frontier_guidance_decisions_path,
                        [pending_audit],
                    )

            if exploration_control_dir is not None and navigation_command is not None:
                atomic_json(
                    exploration_control_dir / "navigation_goal_latest.json",
                    navigation_command,
                )
                atomic_json(
                    exploration_control_dir / f"navigation_goal_{frame_idx:06d}.json",
                    navigation_command,
                )
            if lidar_occupancy is not None:
                goal_xyt = (navigation_command or {}).get("goal_xyt")
                goal_xy = (
                    np.asarray(goal_xyt[:2], dtype=np.float32)
                    if isinstance(goal_xyt, list) and len(goal_xyt) >= 2
                    else None
                )
                _lidar_pgm, lidar_map_vis, render_meta = lidar_occupancy.render(
                    padding_m=args.lidar_live_padding_m,
                    robot_xy=np.asarray(robot_xyt[:2], dtype=np.float32),
                    goal_xy=goal_xy,
                )
                lidar_map_meta = {**render_meta, **(lidar_map_meta or {})}
                cv2.imwrite(
                    str(output_dir / "lidar_navigation_occupancy_live.png"),
                    _lidar_pgm,
                )
                cv2.imwrite(
                    str(output_dir / "lidar_navigation_map_live.png"),
                    lidar_map_vis[:, :, ::-1],
                )
                atomic_json(output_dir / "lidar_navigation_map_live.json", lidar_map_meta)
            explored_cells = int(np.count_nonzero(explored_np))
            free_cells = int(np.count_nonzero(explored_np & ~obstacles_np))
            inspection_inflight = bool(inspection_state.get("in_progress_ids"))
            can_accumulate_settled_exploration = (
                active_fixture_goal is None and not inspection_inflight
            )
            if fixture_graph_identity_changed or not can_accumulate_settled_exploration:
                settled_exploration_frames = 0
                settled_metric_history = []
                no_valid_frontier_streak = 0
            else:
                settled_exploration_frames += 1
                frontier_has_goal = bool(
                    (latest_frontier_result or {}).get("ok")
                    and isinstance(
                        (latest_frontier_result or {}).get("goal_xyt"), list
                    )
                )
                no_valid_frontier_streak = (
                    0
                    if frontier_has_goal
                    else no_valid_frontier_streak + 1
                )
                settled_metric_history.append(
                    {
                        "explored_cells": explored_cells,
                        "semantic_points": int(semantic_points),
                    }
                )
                settled_history_limit = max(
                    2, int(args.auto_stop_window) + 1
                )
                settled_metric_history = settled_metric_history[
                    -settled_history_limit:
                ]

            settled_explored_growth_ratio: float | None = None
            settled_semantic_growth_ratio_abs: float | None = None
            if len(settled_metric_history) > max(1, int(args.auto_stop_window)):
                settled_previous = settled_metric_history[
                    -max(1, int(args.auto_stop_window)) - 1
                ]
                settled_explored_growth_ratio = (
                    explored_cells - int(settled_previous["explored_cells"])
                ) / max(int(settled_previous["explored_cells"]), 1)
                settled_semantic_growth_ratio_abs = abs(
                    int(semantic_points)
                    - int(settled_previous["semantic_points"])
                ) / max(int(settled_previous["semantic_points"]), 1)

            frontier_cells = int(
                (latest_frontier_result or {}).get("frontier_cells", -1)
            )
            reachable_cells = int(
                (latest_frontier_result or {}).get("reachable_cells", free_cells)
            )
            frontier_density = (
                float(frontier_cells) / max(reachable_cells, 1)
                if frontier_cells >= 0 and reachable_cells > 0
                else None
            )
            metric = {
                "frame": int(processed + 1),
                "explored_cells": explored_cells,
                "free_cells": free_cells,
                "semantic_points": semantic_points,
                "frontier_cells": frontier_cells,
                "reachable_cells": reachable_cells,
                "frontier_density": frontier_density,
                "active_goal_mode": (navigation_command or {}).get("mode", "frontier_exploration"),
                "pending_fixture_count": int(pending_fixture_count),
                "unresolved_fixture_count": int(
                    inspection_state.get("unresolved_count", 0)
                ),
                "inspection_in_progress_count": int(
                    inspection_state.get("in_progress_count", 0)
                ),
                "settled_exploration_frames": int(
                    settled_exploration_frames
                ),
                "settled_explored_growth_ratio": (
                    settled_explored_growth_ratio
                ),
                "settled_semantic_growth_ratio_abs": (
                    settled_semantic_growth_ratio_abs
                ),
                "no_valid_frontier_streak": int(
                    no_valid_frontier_streak
                ),
                "planning_map_source": planning_map_source,
                "path_length_m": float(path_length_m),
                "vlfm_call_count": int(vlfm_call_count),
                "vlfm_call_budget": int(args.max_vlfm_calls),
            }
            command_has_goal = bool(
                (navigation_command or {}).get("ok")
                and isinstance((navigation_command or {}).get("goal_xyt"), list)
            )
            no_valid_navigation_streak = 0 if command_has_goal else no_valid_navigation_streak + 1
            metric["no_valid_navigation_streak"] = int(no_valid_navigation_streak)
            metric_history.append(metric)
            window = max(1, int(args.auto_stop_window))
            if len(metric_history) > window:
                previous = metric_history[-window - 1]
                metric["explored_growth_ratio"] = (
                    metric["explored_cells"] - previous["explored_cells"]
                ) / max(previous["explored_cells"], 1)
                metric["semantic_growth_ratio"] = (
                    semantic_points - previous["semantic_points"]
                ) / max(previous["semantic_points"], 1)
            else:
                metric["explored_growth_ratio"] = None
                metric["semantic_growth_ratio"] = None

            if args.open_rerun and frame_idx % max(1, args.rerun_every) == 0:
                online_fine_tracks = load_online_fine_tracks(online_fine_track_file)
                online_fine_completed_parent_ids = load_online_fine_completed_parent_ids(
                    online_fine_track_file
                )
                display_fine_tracks = merge_display_fine_tracks(
                    dynamic_memory_candidates_latest,
                    online_fine_tracks,
                )
                log_rerun(
                    visualizer=visualizer,
                    voxel_map=voxel_map,
                    rgb=rgb,
                    map_vis=map_vis,
                    base_pose=base_pose,
                    frame_idx=frame_idx,
                    expected_frames=args.expected_frames,
                    max_points=args.max_rerun_points,
                    point_radius=args.rerun_point_radius,
                    navigation_command=navigation_command,
                    lidar_map_vis=lidar_map_vis,
                    lidar_occupancy=lidar_occupancy,
                    fixture_candidates=authoritative_fixture_candidates,
                    pending_fixture_candidates=pending_candidates,
                    visited_fixtures=visited_fixtures,
                    dynamic_memory_tracks=display_fine_tracks,
                    frontier_fallback=latest_frontier_result,
                    fixture_classes=fixture_classes,
                    fixture_inspection_classes=fixture_inspection_classes,
                    fine_completed_parent_ids=online_fine_completed_parent_ids,
                )

            search_result = None
            should_check_target = (
                stop_on_found
                and processed + 1 >= max(1, args.found_min_frames)
                and semantic_points >= max(0, args.found_min_semantic_points)
                and frame_idx % max(1, args.found_check_every) == 0
            )
            if should_check_target:
                search_result = search_target_in_map(
                    voxel_map,
                    target_query,
                    mode=args.search_mode,
                    similarity_threshold=args.found_similarity_threshold,
                )
                search_result.update(
                    {
                        "instruction": args.instruction,
                        "frame_idx": frame_idx,
                        "processed_frames": processed + 1,
                        "semantic_points": semantic_points,
                    }
                )
                search_checks.append(search_result)
                with search_checks_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(search_result, ensure_ascii=False) + "\n")
                (output_dir / "latest_search_result.json").write_text(
                    json.dumps(search_result, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                best_similarity = search_result.get("best_similarity")
                best_similarity_text = "none" if best_similarity is None else f"{float(best_similarity):.4f}"
                print(
                    "[live-map] target check "
                    f"query={target_query!r} frame={frame_idx + 1}/{args.expected_frames} "
                    f"found={search_result.get('found')} "
                    f"best_similarity={best_similarity_text} "
                    f"threshold={args.found_similarity_threshold:.4f} "
                    f"reason={search_result.get('reason')}"
                )
                if search_result.get("found"):
                    found_result = search_result
                    stop_path = write_stop_signal(capture_dir, output_dir, search_result)
                    print("[live-map] target found; wrote stop signal:", stop_path)
                    if args.open_rerun:
                        log_found_target_to_rerun(search_result, frame_idx)

            if show_opencv and frame_idx % max(1, args.opencv_every) == 0:
                panel = make_live_panel(
                    rgb=rgb,
                    depth=depth,
                    map_vis=map_vis,
                    frame_idx=frame_idx,
                    expected_frames=args.expected_frames,
                    semantic_points=semantic_points,
                )
                cv2.imwrite(str(output_dir / "live_map_latest.png"), panel)
                try:
                    cv2.imshow(OPENCV_WINDOW_NAME, panel)
                    key = cv2.waitKey(1) & 0xFF
                    if key in {ord("q"), 27}:
                        print("[live-map] user requested stop from OpenCV window.")
                        break
                except Exception as exc:
                    print("[live-map] warning: OpenCV live window failed during imshow:", repr(exc))
                    show_opencv = False
            else:
                cv2.imwrite(str(output_dir / "live_map_latest.png"), map_vis)

            frame_log = {
                "obs_id": frame_idx,
                "image_name": frame.get("image_name", f"{frame_idx:06d}.png"),
                "rgb_path": frame.get("rgb_link") or frame.get("rgb_path"),
                "depth_path": frame.get("depth_path"),
                "depth_min_m": depth_min,
                "depth_median_m": depth_median,
                "depth_max_m": depth_max,
                "semantic_points": semantic_points,
                "feature_dim": feature_dim,
                "search_result": search_result,
                "navigation_command": navigation_command,
                "seconds": round(time.time() - frame_start, 3),
                "rgb_runtime_path": str(rgb_path),
                "depth_runtime_path": str(depth_path),
                "intrinsics_path": str(intrinsics_path),
                "camera_pose_path": str(camera_pose_path),
                "base_pose_path": str(base_pose_path),
                "camera_pose": camera_pose.astype(float).tolist(),
                "base_pose": base_pose.astype(float).tolist(),
                "pose_source": f"simulation_protocol:{args.pose_protocol}",
                "pose_error": pose_error,
                "rgbd_fused": not rgbd_rejected,
                "rgbd_frame_guard": rgbd_frame_guard,
            }
            frame_logs.append(frame_log)
            with frames_jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(frame_log, ensure_ascii=False) + "\n")
            processed += 1
            fixture_semantic_state = fixture_semantic_stop_state(
                fixture_checks_required=bool(fixture_classes),
                processed_frames=processed,
                last_check_frame=last_fixture_semantic_check_frame,
                fixture_tracks=fixture_tracks,
                fixture_candidate_rejections=(
                    fixture_candidate_rejections
                ),
                min_confirmations=args.fixture_min_confirmations,
                check_every=args.fixture_check_every,
                max_missed_checks=args.fixture_max_missed_checks,
                min_mean_score_margin=args.fixture_min_score_margin,
                min_candidate_points=max(
                    1,
                    2 * int(args.fixture_dbscan_min_samples),
                ),
                rejected_false_ids=rejected_false_fixture_ids,
                aliases=fixture_track_aliases,
                verification_required=fixture_online_vlm_config.enabled,
            )

            status = {
                "processed_frames": processed,
                "expected_frames": args.expected_frames,
                "latest_frame": frame_log,
                "semantic_points": semantic_points,
                "fused_rgbd_frames": int(fused_rgbd_frames),
                "rejected_rgbd_frame_count": len(rejected_rgbd_frames),
                "latest_rgbd_frame_guard": rgbd_frame_guard,
                "seconds_total": round(time.time() - start_time, 3),
                "pose_protocol": args.pose_protocol,
                "latest_pose_error": pose_error,
                "semantic_map_live_path": str(output_dir / "semantic_map_live.pkl"),
                "latest_map_image": str(output_dir / "live_map_latest.png"),
                "frontier_recommendation": frontier_result,
                "navigation_command": navigation_command,
                "navigation_failure_count": len(navigation_failure_history),
                "temporarily_excluded_navigation_goals": navigation_failed_goals,
                "active_fixture_goal": active_fixture_goal,
                "visited_fixture_count": len(visited_fixtures),
                "fixture_classes": fixture_classes,
                "fixture_inspection_classes": fixture_inspection_classes,
                "confirmed_fixture_count": len(fixture_candidates_latest),
                "pending_inspection_fixture_count": int(pending_fixture_count),
                "inspection_completion_state": inspection_state,
                "fixture_graph_stability": fixture_graph_state,
                "fixture_semantic_stop_state": fixture_semantic_state,
                "settled_exploration_frames": int(
                    settled_exploration_frames
                ),
                "fixture_candidate_rejection_count": len(
                    fixture_candidate_rejections
                ),
                "recent_fixture_candidate_rejections": (
                    fixture_candidate_rejections[-10:]
                ),
                "fixture_cross_class_conflict_policy": (
                    fixture_cross_class_conflict_policy
                ),
                "online_verified_fine_node_count": len(
                    load_online_fine_tracks(online_fine_track_file)
                ),
                "mapping_metrics": metric,
                "navigation_map_source": planning_map_source,
                "latest_lidar_map_image": (
                    str(output_dir / "lidar_navigation_map_live.png")
                    if lidar_map_vis is not None
                    else None
                ),
                "lidar_metrics": lidar_map_meta,
                "path_length_m": float(path_length_m),
                "path_budget_m": float(args.max_path_length_m),
                "vlfm_call_count": int(vlfm_call_count),
                "vlfm_call_budget": int(args.max_vlfm_calls),
            }
            atomic_json(output_dir / "live_status.json", status)

            if args.save_every > 0 and processed % args.save_every == 0:
                # Crash recovery and prefix evaluation need the combined voxel
                # tensors and camera metadata, not a duplicate RGB-D stream in
                # every periodic checkpoint.  The final semantic_map.pkl below
                # retains compact RGB-D for projected-image verification.
                voxel_map.write_to_pickle(
                    str(output_dir / "semantic_map_live.pkl"),
                    include_observation_images=False,
                )
                voxel_map.write_to_pickle(
                    str(checkpoint_dir / f"semantic_map_frame_{processed:06d}.pkl"),
                    include_observation_images=False,
                )

            depth_text = "none" if depth_median is None else f"{depth_median:.3f}m"
            print(
                f"[live-map] {processed:04d}/{args.expected_frames:04d} "
                f"{frame_log['image_name']} depth_median={depth_text} "
                f"semantic_points={semantic_points} seconds={frame_log['seconds']}"
            )
            if STOP_SIGNAL["requested"]:
                stop_reason = f"signal_{str(STOP_SIGNAL['name']).lower()}"
                stop_payload = {
                    "reason": stop_reason,
                    "processed_frames": processed,
                    "ground_truth_used": False,
                }
                atomic_json(capture_dir / "stop_capture.json", stop_payload)
                atomic_json(output_dir / "graceful_interrupt.json", stop_payload)
                break
            if found_result is not None:
                break
            path_budget_stop = (
                args.max_path_length_m > 0
                and path_length_m >= float(args.max_path_length_m)
            )
            if path_budget_stop:
                stop_reason = "path_budget_exhausted"
                stop_payload = {
                    "reason": stop_reason,
                    "processed_frames": processed,
                    "path_length_m": float(path_length_m),
                    "path_budget_m": float(args.max_path_length_m),
                    "ground_truth_used": False,
                }
                atomic_json(capture_dir / "stop_capture.json", stop_payload)
                atomic_json(output_dir / "budget_stop.json", stop_payload)
                print("[live-map] budget stop:", json.dumps(stop_payload, ensure_ascii=False))
                break
            last_world_model_stop_decision = world_model_stop_decision(
                auto_stop=bool(args.auto_stop),
                processed_frames=processed,
                min_frames=args.auto_stop_min_frames,
                settled_exploration_frames=settled_exploration_frames,
                required_settled_exploration_frames=(
                    args.auto_stop_settled_exploration_frames
                ),
                explored_growth_ratio=(
                    settled_explored_growth_ratio
                ),
                max_explored_growth_ratio=(
                    args.auto_stop_max_explored_growth_ratio
                ),
                semantic_growth_ratio_abs=(
                    settled_semantic_growth_ratio_abs
                ),
                max_semantic_growth_ratio_abs=(
                    args.auto_stop_max_semantic_growth_ratio
                ),
                frontier_density=frontier_density,
                max_frontier_density=args.auto_stop_max_frontier_density,
                no_valid_frontier_streak=no_valid_frontier_streak,
                no_valid_frontier_frames=(
                    args.auto_stop_no_valid_frontier_frames
                ),
                fixture_graph_state=fixture_graph_state,
                inspection_state=inspection_state,
                fixture_semantic_state=fixture_semantic_state,
            )
            stalled_stop = (
                args.auto_stop
                and active_fixture_goal is None
                and not inspection_state.get("in_progress_ids")
                and not inspection_state.get("deferred_ids")
                and bool(fixture_graph_state.get("stable"))
                and bool(fixture_semantic_state.get("ready"))
                and bool(inspection_state.get("partial_terminal"))
                and args.stalled_navigation_stop_frames > 0
                and no_valid_navigation_streak >= int(args.stalled_navigation_stop_frames)
                and processed >= max(1, args.auto_stop_min_frames)
            )
            if last_world_model_stop_decision["stop"] or stalled_stop:
                if stalled_stop and not last_world_model_stop_decision["stop"]:
                    last_world_model_stop_decision = {
                        **last_world_model_stop_decision,
                        "stop": True,
                        "success": False,
                        "completion_status": "partial_failure",
                        "reason": "navigation_stalled_no_reachable_goal",
                        "stalled_navigation_fallback": True,
                    }
                stop_reason = str(
                    last_world_model_stop_decision["reason"]
                )
                stop_payload = {
                    "reason": stop_reason,
                    "success": bool(
                        last_world_model_stop_decision["success"]
                    ),
                    "completion_status": last_world_model_stop_decision[
                        "completion_status"
                    ],
                    "processed_frames": processed,
                    "metrics": metric,
                    "pending_fixture_count": int(pending_fixture_count),
                    "inspection_completion_state": inspection_state,
                    "fixture_graph_stability": fixture_graph_state,
                    "world_model_stop_decision": (
                        last_world_model_stop_decision
                    ),
                    "latest_fixture_planning_attempts": queue_records,
                    "ground_truth_used": False,
                }
                atomic_json(capture_dir / "stop_capture.json", stop_payload)
                atomic_json(output_dir / "algorithmic_stop.json", stop_payload)
                print(
                    "[live-map] layered stop:",
                    json.dumps(stop_payload, ensure_ascii=False),
                )
                break

    except GracefulStopRequested as exc:
        stop_reason = (
            f"signal_{str(STOP_SIGNAL['name']).lower()}"
            if STOP_SIGNAL["name"]
            else "external_graceful_stop"
        )
        stop_payload = {
            "reason": stop_reason,
            "processed_frames": processed,
            "ground_truth_used": False,
        }
        atomic_json(capture_dir / "stop_capture.json", stop_payload)
        atomic_json(output_dir / "graceful_interrupt.json", stop_payload)
        print("[live-map] graceful stop:", exc)
    finally:
        if show_opencv and not (found_result is not None and args.keep_viewers_open_on_found):
            cv2.destroyAllWindows()

    # The capture producer and the fine-inspection executor are independent
    # workers.  Give the latter a bounded opportunity to publish its last
    # verified result, then emit one final Rerun snapshot.  This wait is enabled
    # only by the integrated runner; standalone mapping remains unchanged.
    if online_fine_done_file is not None and float(args.online_fine_final_wait_sec) > 0.0:
        deadline = time.time() + float(args.online_fine_final_wait_sec)
        while not online_fine_done_file.is_file() and time.time() < deadline:
            if STOP_SIGNAL["requested"]:
                break
            time.sleep(0.25)
    # Consume one atomic handoff generation.  Reading tracks and status through
    # separate opens can mix two worker publications when the bounded wait
    # times out just as the last API result is committed.
    final_online_fine_snapshot = load_online_fine_handoff_snapshot(
        online_fine_track_file
    )
    final_online_fine_tracks = final_online_fine_snapshot["tracks"]
    final_online_fine_completed_parent_ids = set(
        final_online_fine_snapshot["completed_parent_ids"]
    )
    final_online_fine_feedback = {
        key: final_online_fine_snapshot[key]
        for key in (
            "completed_parent_ids",
            "failed_parent_ids",
            "failed_parent_evidence",
            "in_progress_parent_ids",
        )
    }
    final_online_fine_feedback = canonicalize_online_fine_feedback(
        final_online_fine_feedback,
        fixture_track_aliases,
    )
    final_online_fine_completed_parent_ids = set(
        final_online_fine_feedback["completed_parent_ids"]
    )
    vlm_false_rejection_state = evaluate_vlm_false_fixture_rejections(
        final_online_fine_feedback["failed_parent_evidence"],
        existing_rejected_ids=rejected_false_fixture_ids,
        completed_parent_ids=final_online_fine_completed_parent_ids,
    )
    rejected_false_fixture_ids = set(
        vlm_false_rejection_state["rejected_false_ids"]
    )
    abandoned_fixture_ids.difference_update(rejected_false_fixture_ids)

    # A completion published during the final wait wins over an older
    # rejection/failure.  Restore the candidate to the visited set even when
    # its pending-capture record was already cleared by an earlier rejection.
    for target_id in sorted(final_online_fine_completed_parent_ids):
        if any(
            str(item.get("object_id") or "") == target_id
            for item in visited_fixtures
        ):
            continue
        pending = pending_online_fine_fixtures.get(target_id) or {}
        target_object = (
            dict(pending.get("target_object"))
            if isinstance(pending.get("target_object"), dict)
            else next(
                (
                    dict(candidate)
                    for candidate in fixture_candidates_latest
                    if str(candidate.get("object_id") or "") == target_id
                ),
                {},
            )
        )
        if target_object:
            visited_fixtures.append(target_object)
    pending_online_fine_fixtures = {
        target_id: pending
        for target_id, pending in pending_online_fine_fixtures.items()
        if target_id not in rejected_false_fixture_ids
        and target_id not in final_online_fine_completed_parent_ids
    }
    visited_fixtures = [
        item
        for item in visited_fixtures
        if str(item.get("object_id") or "")
        not in rejected_false_fixture_ids
    ]
    if fixture_online_vlm_runtime is not None:
        final_verification_reports = fixture_online_vlm_runtime.close(
            fixture_candidates_latest
        )
        fixture_online_vlm_reports.extend(final_verification_reports)
        fixture_tracks_by_id = {
            str(track.get("object_id") or ""): track
            for track in fixture_tracks
        }
        for candidate in fixture_candidates_latest:
            state = candidate.get("online_vlm_verification")
            track = fixture_tracks_by_id.get(
                str(candidate.get("object_id") or "")
            )
            if isinstance(state, dict) and track is not None:
                track["online_vlm_verification"] = copy.deepcopy(state)
            if isinstance(state, dict) and state.get("status") == "rejected":
                rejected_false_fixture_ids.add(
                    str(candidate.get("object_id") or "")
                )
        update_online_memory(
            fixture_tracks,
            frame_count=processed,
            observed_track_ids=set(),
            observable_track_ids_set=set(),
            persistent_track_ids=fixture_history_ids,
            min_confirmations=args.fixture_min_confirmations,
            config=online_memory_config,
            events=online_memory_events,
            scope="fixture",
        )
        fixture_candidates_latest = confirmed_fixture_tracks(
            fixture_tracks,
            frame_count=processed,
            min_confirmations=args.fixture_min_confirmations,
            max_missed_checks=args.fixture_max_missed_checks,
            check_every=args.fixture_check_every,
            persistent_track_ids=fixture_history_ids,
            use_probabilistic_memory=online_memory_config.enabled,
        )
    if online_memory_config.enabled:
        append_jsonl(
            online_memory_events_path,
            online_memory_events[online_memory_event_cursor:],
        )
        online_memory_event_cursor = len(online_memory_events)
        atomic_json(
            output_dir / "online_memory_latest.json",
            online_memory_summary(
                frame_count=processed,
                fixture_tracks=fixture_tracks,
                dynamic_tracks=dynamic_memory_tracks,
                events=online_memory_events,
                visibility_audit=online_memory_visibility_audit,
                config=online_memory_config,
            ),
        )
    if fixture_candidates_latest:
        atomic_json(
            output_dir / "fixture_scene_graph_latest.json",
            online_fixture_graph(
                authoritative_online_fixture_candidates(
                    fixture_candidates_latest,
                    verification_enabled=fixture_online_vlm_config.enabled,
                    rejected_ids=rejected_false_fixture_ids,
                ),
                processed,
                rejected_false_ids=rejected_false_fixture_ids,
            ),
        )
    # Never rewrite historical samples after a late semantic rejection.  A new
    # authoritative snapshot must first pass the configured 60-frame graph
    # hysteresis; deleting the target retroactively would fabricate stability.
    final_authoritative_fixture_candidates = (
        authoritative_online_fixture_candidates(
            fixture_candidates_latest,
            verification_enabled=fixture_online_vlm_config.enabled,
            rejected_ids=rejected_false_fixture_ids,
        )
    )
    final_graph_sample = fixture_graph_stability_sample(
        final_authoritative_fixture_candidates,
        frame_count=processed,
    )
    last_graph_sample = fixture_graph_samples[-1] if fixture_graph_samples else None
    if last_graph_sample is None or (
        final_graph_sample.get("signature") != last_graph_sample.get("signature")
        or final_graph_sample.get("centers_xy")
        != last_graph_sample.get("centers_xy")
    ):
        fixture_graph_samples.append(final_graph_sample)
        fixture_graph_samples = fixture_graph_samples[-(
            max(1, int(args.auto_stop_fixture_graph_stable_intervals)) + 1
        ):]
    fixture_graph_state = fixture_graph_stability(
        fixture_graph_samples,
        required_stable_intervals=(
            args.auto_stop_fixture_graph_stable_intervals
        ),
        max_step_center_shift_m=(
            args.auto_stop_fixture_graph_max_step_center_shift_m
        ),
        max_total_center_shift_m=(
            args.auto_stop_fixture_graph_max_total_center_shift_m
        ),
    )
    final_inspection_lifecycle_ids = persistent_fixture_track_ids(
        visited_fixtures,
        additional_ids=durable_fixture_lifecycle_ids(
            deferred_until_frame=fixture_deferred_until,
            abandoned_fixture_ids=abandoned_fixture_ids,
            pending_capture_ids=set(pending_online_fine_fixtures),
            completed_parent_ids=(
                set(online_fine_completed_parent_ids)
                | set(final_online_fine_completed_parent_ids)
            ),
            in_progress_parent_ids=set(
                final_online_fine_feedback["in_progress_parent_ids"]
            ),
            retry_blocked_parent_ids=online_fine_retry_blocked_parent_ids,
            worker_failed_parent_ids=set(
                final_online_fine_feedback["failed_parent_ids"]
            ),
            rejected_false_fixture_ids=rejected_false_fixture_ids,
        ),
    )
    known_inspection_fixture_ids = current_known_inspection_fixture_ids(
        final_authoritative_fixture_candidates,
        fixture_inspection_classes,
        lifecycle_ids=final_inspection_lifecycle_ids,
    )
    inspection_state = classify_fixture_inspection_state(
        known_target_ids=known_inspection_fixture_ids,
        completed_ids=(
            final_online_fine_completed_parent_ids
            | {
                str(item.get("object_id") or "")
                for item in visited_fixtures
                if str(item.get("object_id") or "")
            }
        ),
        rejected_false_ids=rejected_false_fixture_ids,
        abandoned_ids=abandoned_fixture_ids,
        deferred_ids=set(fixture_deferred_until),
        in_progress_ids=final_online_fine_feedback[
            "in_progress_parent_ids"
        ],
        pending_capture_ids=set(pending_online_fine_fixtures),
        retry_blocked_ids=(
            (
                online_fine_retry_blocked_parent_ids
                | set(final_online_fine_feedback["failed_parent_ids"])
            )
            - rejected_false_fixture_ids
            - final_online_fine_completed_parent_ids
        ),
        active_id=None,
    )
    resolved_final_parent_ids = (
        final_online_fine_completed_parent_ids | rejected_false_fixture_ids
    )
    pending_candidates = [
        candidate
        for candidate in pending_candidates
        if str(candidate.get("object_id") or "")
        not in resolved_final_parent_ids
    ]
    pending_fixture_count = len(pending_candidates)
    fixture_semantic_state = fixture_semantic_stop_state(
        fixture_checks_required=bool(fixture_classes),
        processed_frames=processed,
        last_check_frame=last_fixture_semantic_check_frame,
        fixture_tracks=fixture_tracks,
        fixture_candidate_rejections=fixture_candidate_rejections,
        min_confirmations=args.fixture_min_confirmations,
        check_every=args.fixture_check_every,
        max_missed_checks=args.fixture_max_missed_checks,
        min_mean_score_margin=args.fixture_min_score_margin,
        min_candidate_points=max(
            1,
            2 * int(args.fixture_dbscan_min_samples),
        ),
        rejected_false_ids=rejected_false_fixture_ids,
        aliases=fixture_track_aliases,
        verification_required=fixture_online_vlm_config.enabled,
    )
    post_wait_world_model_stop_decision = world_model_stop_decision(
        auto_stop=bool(args.auto_stop),
        processed_frames=processed,
        min_frames=args.auto_stop_min_frames,
        settled_exploration_frames=settled_exploration_frames,
        required_settled_exploration_frames=(
            args.auto_stop_settled_exploration_frames
        ),
        explored_growth_ratio=settled_explored_growth_ratio,
        max_explored_growth_ratio=args.auto_stop_max_explored_growth_ratio,
        semantic_growth_ratio_abs=settled_semantic_growth_ratio_abs,
        max_semantic_growth_ratio_abs=args.auto_stop_max_semantic_growth_ratio,
        frontier_density=frontier_density,
        max_frontier_density=args.auto_stop_max_frontier_density,
        no_valid_frontier_streak=no_valid_frontier_streak,
        no_valid_frontier_frames=args.auto_stop_no_valid_frontier_frames,
        fixture_graph_state=fixture_graph_state,
        inspection_state=inspection_state,
        fixture_semantic_state=fixture_semantic_state,
    )
    atomic_json(
        output_dir / "post_wait_world_model_state.json",
        {
            "runtime_stop_reason": stop_reason,
            "runtime_stop_decision": last_world_model_stop_decision,
            "post_wait_stop_decision": post_wait_world_model_stop_decision,
            "inspection_completion_state": inspection_state,
            "fixture_graph_stability": fixture_graph_state,
            "fixture_semantic_stop_state": fixture_semantic_state,
            "ground_truth_used": False,
        },
    )
    runtime_stop_success = bool(
        isinstance(last_world_model_stop_decision, dict)
        and last_world_model_stop_decision.get("success")
    )
    runtime_stopped_algorithmically = bool(
        isinstance(last_world_model_stop_decision, dict)
        and last_world_model_stop_decision.get("stop")
    )
    if (
        post_wait_world_model_stop_decision.get("stop")
        and not runtime_stop_success
        and (stop_reason is None or runtime_stopped_algorithmically)
    ):
        # The producer can finish while its final capture is still being
        # verified.  If draining that immutable capture closes the last task,
        # publish the final algorithmic status used by evaluation, while
        # retaining the original runtime decision for audit rather than
        # pretending this post-wait reconciliation triggered the motion stop.
        post_wait_stop_payload = {
            "reason": (
                str(post_wait_world_model_stop_decision["reason"])
                + "_after_fine_drain"
            ),
            "success": bool(
                post_wait_world_model_stop_decision["success"]
            ),
            "completion_status": post_wait_world_model_stop_decision[
                "completion_status"
            ],
            "processed_frames": processed,
            "metrics": metric_history[-1] if metric_history else {},
            "pending_fixture_count": int(pending_fixture_count),
            "inspection_completion_state": inspection_state,
            "fixture_graph_stability": fixture_graph_state,
            "world_model_stop_decision": post_wait_world_model_stop_decision,
            "post_wait_reconciliation": True,
            "runtime_stop_reason": stop_reason,
            "runtime_stop_decision": last_world_model_stop_decision,
            "ground_truth_used": False,
        }
        atomic_json(
            output_dir / "algorithmic_stop.json",
            post_wait_stop_payload,
        )
        stop_reason = str(post_wait_stop_payload["reason"])
    if args.open_rerun and processed > 0 and (
        final_online_fine_tracks
        or final_online_fine_completed_parent_ids
        or rejected_false_fixture_ids
    ):
        log_rerun(
            visualizer=visualizer,
            voxel_map=voxel_map,
            rgb=rgb,
            map_vis=map_vis,
            base_pose=base_pose,
            frame_idx=frame_idx,
            expected_frames=args.expected_frames,
            max_points=args.max_rerun_points,
            point_radius=args.rerun_point_radius,
            navigation_command=navigation_command,
            lidar_map_vis=lidar_map_vis,
            lidar_occupancy=lidar_occupancy,
            fixture_candidates=authoritative_online_fixture_candidates(
                fixture_candidates_latest,
                verification_enabled=fixture_online_vlm_config.enabled,
                rejected_ids=rejected_false_fixture_ids,
            ),
            pending_fixture_candidates=[
                candidate
                for candidate in pending_candidates
                if str(candidate.get("object_id") or "")
                not in rejected_false_fixture_ids
            ],
            visited_fixtures=visited_fixtures,
            dynamic_memory_tracks=merge_display_fine_tracks(
                dynamic_memory_candidates_latest,
                final_online_fine_tracks,
            ),
            frontier_fallback=latest_frontier_result,
            fixture_classes=fixture_classes,
            fixture_inspection_classes=fixture_inspection_classes,
            fine_completed_parent_ids=final_online_fine_completed_parent_ids,
        )

    points, features, _, rgb_values = voxel_map.semantic_memory.get_pointcloud()
    if points is None:
        num_points = 0
        num_features = 0
        ply_points = 0
    else:
        num_points = int(points.shape[0])
        num_features = int(features.shape[-1])
        ply_points = write_ply(
            output_dir / "semantic_memory_sample.ply",
            points.detach().cpu().numpy(),
            rgb_values.detach().cpu().numpy(),
            args.max_ply_points,
        )

    obstacles, explored = voxel_map.get_2d_map(debug=True)
    map_path = output_dir / "semantic_map.pkl"
    voxel_map.write_to_pickle(str(map_path))
    final_checkpoint = checkpoint_dir / f"semantic_map_frame_{processed:06d}.pkl"
    if processed > 0 and not final_checkpoint.exists():
        voxel_map.write_to_pickle(
            str(final_checkpoint),
            include_observation_images=False,
        )

    query_results = localize_queries(voxel_map, queries, args.use_owl_refine)
    (output_dir / "query_results.json").write_text(
        json.dumps(query_results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    found_visualization: dict[str, Any] | None = None
    if found_result is not None:
        found_visualization = write_found_visualizations(
            capture_dir=capture_dir,
            output_dir=output_dir,
            voxel_map=voxel_map,
            found_result=found_result,
            latest_map_image=output_dir / "live_map_latest.png",
            max_scene_points=min(args.max_rerun_points, 80000),
        )
        found_payload_path = output_dir / "found_target.json"
        found_payload = dict(found_result)
        found_payload["visualization"] = found_visualization
        found_payload_path.write_text(json.dumps(found_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        index_path = found_visualization.get("index_html") if found_visualization else None
        if index_path:
            print("[live-map] found target visualization:", index_path)

    run_summary = {
        "capture_dir": str(capture_dir),
        "output_dir": str(output_dir),
        "device": device,
        "expected_frames": args.expected_frames,
        "processed_frames": processed,
        "fused_rgbd_frames": int(fused_rgbd_frames),
        "rejected_rgbd_frame_count": len(rejected_rgbd_frames),
        "rejected_rgbd_frames_path": (
            str(output_dir / "rejected_rgbd_frames.json")
            if rejected_rgbd_frames
            else None
        ),
        "rejected_rgbd_frames": rejected_rgbd_frames,
        "stale_rgbd_guard": {
            "enabled": bool(args.stale_rgbd_guard),
            "translation_threshold_m": float(args.stale_rgbd_translation_threshold_m),
            "rotation_threshold_deg": float(args.stale_rgbd_rotation_threshold_deg),
            "depth_atol_m": float(args.stale_rgbd_depth_atol_m),
            "duplicate_pixel_ratio": float(args.stale_rgbd_duplicate_pixel_ratio),
            "max_depth_mae_m": float(args.stale_rgbd_max_depth_mae_m),
            "comparison_reference": "last_frame_accepted_for_semantic_fusion",
            "ground_truth_used": False,
        },
        "path_length_m": float(path_length_m),
        "path_budget_m": float(args.max_path_length_m),
        "vlfm_call_count": int(vlfm_call_count),
        "vlfm_call_budget": int(args.max_vlfm_calls),
        "semantic_points": num_points,
        "feature_dim": num_features,
        "ply_points": ply_points,
        "obstacle_cells": int(obstacles.sum().item()),
        "explored_cells": int(explored.sum().item()),
        "semantic_occupancy_config": {
            "voxel_resolution_m": float(args.voxel_resolution),
            "grid_resolution_m": float(args.grid_resolution),
            "ground_max_height_m": float(args.ground_max_height),
            "obstacle_min_height_m": float(args.obs_min_height),
            "obstacle_max_height_m": float(args.obs_max_height),
            "obstacle_min_density": int(args.obs_min_density),
            "obstacle_padding_m": float(args.pad_obstacles),
            "visualization": "active_crop; synthetic fixed-grid boundary hidden from display only",
        },
        "semantic_map_path": str(map_path),
        "semantic_memory_sample_ply": str(output_dir / "semantic_memory_sample.ply"),
        "query_results_path": str(output_dir / "query_results.json"),
        "live_status_path": str(output_dir / "live_status.json"),
        "latest_map_image": str(output_dir / "live_map_latest.png"),
        "navigation_map_source": planning_map_source,
        "live_lidar_map_image": (
            str(output_dir / "lidar_navigation_map_live.png")
            if lidar_map_vis is not None
            else None
        ),
        "live_lidar_metrics": lidar_map_meta,
        "search_checks_path": str(search_checks_path) if search_checks else None,
        "search_checks": search_checks,
        "found_visualization": found_visualization,
        "queries": queries,
        "instruction": args.instruction,
        "target_query": target_query,
        "stop_on_found": stop_on_found,
        "search_mode": args.search_mode,
        "pose_protocol": {
            "mode": args.pose_protocol,
            "seed": args.pose_seed,
            "translation_noise_std_m": args.pose_translation_noise_std_m,
            "yaw_noise_std_deg": args.pose_yaw_noise_std_deg,
            "translation_drift_m_per_m": args.pose_translation_drift_m_per_m,
            "yaw_drift_deg_per_m": args.pose_yaw_drift_deg_per_m,
        },
        "found_result": found_result,
        "stop_reason": stop_reason,
        "exploration_control_dir": str(exploration_control_dir) if exploration_control_dir else None,
        "metric_history": metric_history,
        "fixture_classes": fixture_classes,
        "fixture_horizontal_slab_classes": (
            fixture_horizontal_slab_classes
        ),
        "fixture_inspection_classes": fixture_inspection_classes,
        "fixture_candidates_latest": fixture_candidates_latest,
        "authoritative_fixture_candidates_latest": (
            final_authoritative_fixture_candidates
        ),
        "online_fixture_vlm_verification": {
            "enabled": bool(fixture_online_vlm_config.enabled),
            "model": fixture_online_vlm_config.model,
            "selective": bool(fixture_online_vlm_config.selective),
            "direct_accept_min_confirmations": int(
                fixture_online_vlm_config.direct_accept_min_confirmations
            ),
            "direct_accept_min_confidence": float(
                fixture_online_vlm_config.direct_accept_min_confidence
            ),
            "direct_accept_min_score_margin": float(
                fixture_online_vlm_config.direct_accept_min_score_margin
            ),
            "max_total_attempts_per_track": int(
                fixture_online_vlm_config.max_total_attempts_per_track
            ),
            "max_inflight_calls": int(
                fixture_online_vlm_config.max_inflight_calls
            ),
            "classification_labels": list(
                fixture_online_vlm_config.classification_labels
            ),
            "authoritative_labels": list(
                fixture_online_vlm_config.authoritative_labels
            ),
            "reports": fixture_online_vlm_reports,
            "ground_truth_used": False,
        },
        "online_probabilistic_memory": {
            "enabled": bool(online_memory_config.enabled),
            "config": online_memory_config.to_dict(),
            "latest_path": (
                str(output_dir / "online_memory_latest.json")
                if online_memory_config.enabled
                else None
            ),
            "events_path": (
                str(online_memory_events_path)
                if online_memory_config.enabled
                else None
            ),
            "event_count": len(online_memory_events),
            "ground_truth_used": False,
        },
        "visited_fixtures": visited_fixtures,
        "active_fixture_goal": active_fixture_goal,
        "pending_fixture_count": int(pending_fixture_count),
        "known_inspection_fixture_ids": sorted(
            known_inspection_fixture_ids
        ),
        "rejected_false_fixture_ids": sorted(
            rejected_false_fixture_ids
        ),
        "vlm_false_rejection_state": vlm_false_rejection_state,
        "inspection_completion_state": inspection_state,
        "fixture_graph_stability": fixture_graph_state,
        "fixture_semantic_stop_state": fixture_semantic_state,
        "fixture_graph_stability_samples": fixture_graph_samples,
        "settled_exploration_frames": int(
            settled_exploration_frames
        ),
        "world_model_stop_decision": last_world_model_stop_decision,
        "post_wait_world_model_stop_decision": (
            post_wait_world_model_stop_decision
        ),
        "fixture_tracks": fixture_tracks,
        "fixture_track_aliases": fixture_track_aliases,
        "fixture_track_alias_audit": fixture_track_alias_audit,
        "fixture_candidate_rejections": fixture_candidate_rejections,
        "fixture_cross_class_conflict_policy": (
            fixture_cross_class_conflict_policy
        ),
        "fixture_planning_attempts": fixture_planning_attempts,
        "fixture_navigation_failures": fixture_navigation_failures,
        "fixture_failure_totals": fixture_failure_totals,
        "abandoned_fixture_ids": sorted(abandoned_fixture_ids),
        "fixture_failed_viewpoints": fixture_failed_viewpoints,
        "fixture_deferred_until": fixture_deferred_until,
        "fixture_cooldown_failure_watermarks": (
            fixture_cooldown_failure_watermarks
        ),
        "fixture_navigation_policy": {
            "stall_frames": int(args.fixture_goal_stall_frames),
            "min_progress_m": float(args.fixture_goal_min_progress_m),
            "failed_viewpoint_exclusion_radius_m": float(args.fixture_goal_exclusion_radius_m),
            "max_viewpoint_attempts": int(args.fixture_goal_max_viewpoint_attempts),
            "max_total_failures": int(args.fixture_goal_max_total_failures),
            "retry_cooldown_frames": int(args.fixture_goal_retry_cooldown_frames),
            "max_executor_projection_m": float(args.fixture_goal_max_executor_snap_m),
            "min_projected_support_area_ratio": float(
                args.fixture_min_projected_support_area_ratio
            ),
            "class_min_projected_support_area_ratio": dict(
                args.fixture_class_min_projected_support_area_ratio
            ),
        },
        "navigation_failed_goals": navigation_failed_goals,
        "navigation_failure_history": navigation_failure_history,
        "navigation_failure_policy": {
            "failed_goal_exclusion_radius_m": float(
                args.navigation_failed_goal_exclusion_radius_m
            ),
            "failed_goal_cooldown_frames": int(args.navigation_failed_goal_cooldown_frames),
        },
        "planning_map_source": planning_map_source,
        "online_fixture_scene_graph": (
            str(output_dir / "fixture_scene_graph_latest.json")
            if (output_dir / "fixture_scene_graph_latest.json").is_file()
            else None
        ),
        "online_fine_track_file": (
            str(online_fine_track_file) if online_fine_track_file is not None else None
        ),
        "online_verified_fine_node_count": len(final_online_fine_tracks),
        "online_fine_completed_parent_ids": sorted(
            final_online_fine_completed_parent_ids
        ),
        "online_fine_failed_parent_ids": sorted(
            final_online_fine_feedback["failed_parent_ids"]
        ),
        "online_fine_failed_parent_evidence": final_online_fine_feedback[
            "failed_parent_evidence"
        ],
        "online_fine_in_progress_parent_ids": sorted(
            final_online_fine_feedback["in_progress_parent_ids"]
        ),
        "consumed_online_fine_failure_ids": sorted(
            consumed_online_fine_failure_ids
        ),
        "pending_online_fine_fixtures": pending_online_fine_fixtures,
        "online_fine_completed_visits": online_fine_completed_visits,
        "online_fine_failure_actions": online_fine_failure_actions,
        "online_fine_feedback_ignored": online_fine_feedback_ignored,
        "online_fine_worker_done": bool(
            online_fine_done_file is not None and online_fine_done_file.is_file()
        ),
        "frame_logs": frame_logs,
        "seconds_total": round(time.time() - start_time, 3),
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("[live-map] done:", output_dir / "run_summary.json")

    for signum, handler in previous_signal_handlers.items():
        signal.signal(signum, handler)

    if found_result is not None and args.keep_viewers_open_on_found:
        hold_viewers_open(
            show_opencv=show_opencv,
            latest_image_path=output_dir / "live_map_latest.png",
            found_result=found_result,
        )
        if show_opencv:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
