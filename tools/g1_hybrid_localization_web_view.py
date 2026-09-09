#!/usr/bin/env python3
"""Read-only web visualization for G1 fixed-map hybrid localization."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import heapq
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import signal
import threading
import time
from typing import Any

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Bool, String
import yaml


ROOT = Path(__file__).resolve().parents[1]


def navigation_turn_heading_error_rad(
    pose: tuple[float, float, float],
    goal: tuple[float, float, float],
    path: list[tuple[float, float]],
    navigation_state: str,
    terminal_radius_m: float,
) -> float | None:
    """Return heading error while the controller is intentionally turning.

    Distance-to-goal cannot improve during an in-place turn.  The watchdog
    therefore also observes progress toward the current path heading (or the
    final requested yaw near the goal), without treating arbitrary spinning as
    progress.
    """

    state = str(navigation_state or "").upper()
    if "TURN" not in state and "ALIGN" not in state:
        return None
    distance_to_goal = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
    if "FINAL" in state or distance_to_goal <= float(terminal_radius_m):
        desired_heading = float(goal[2])
    else:
        lookahead = next(
            (
                point
                for point in path
                if math.hypot(point[0] - pose[0], point[1] - pose[1]) >= 0.25
            ),
            (goal[0], goal[1]),
        )
        desired_heading = math.atan2(
            float(lookahead[1]) - pose[1],
            float(lookahead[0]) - pose[0],
        )
    return abs(
        math.atan2(
            math.sin(desired_heading - pose[2]),
            math.cos(desired_heading - pose[2]),
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--map-yaml",
        default=str(ROOT / "configs/navigation/active_fixed_map/active_map.yaml"),
    )
    parser.add_argument(
        "--viewpoints",
        default=str(ROOT / "configs/navigation/g1_reviewed_inspection_viewpoints.yaml"),
    )
    parser.add_argument("--object-id", default="table_2")
    parser.add_argument("--map-frame", default="codex_table2_eval_map")
    parser.add_argument("--map-topic", default="/codex_table2_eval/static_map")
    parser.add_argument(
        "--candidate-cloud-topic", default="/codex_table2_eval/candidate_cloud"
    )
    parser.add_argument(
        "--matching-cloud-topic", default="/codex_table2_eval/matching_cloud"
    )
    parser.add_argument(
        "--prior-cloud-topic", default="/codex_table2_eval/prior_cloud"
    )
    parser.add_argument("--pose-topic", default="/codex_table2_eval/global_pose")
    parser.add_argument("--status-topic", default="/codex_table2_eval/status")
    parser.add_argument("--amcl-pose-topic", default="/codex_amcl/pose")
    parser.add_argument(
        "--initial-pose-topic", default="/codex_table2_eval/initialpose"
    )
    parser.add_argument(
        "--bind", default=os.environ.get("G1_WEB_BIND", "127.0.0.1")
    )
    parser.add_argument("--port", type=int, default=9882)
    parser.add_argument("--view-label", default="cloud yaw 0 deg")
    parser.add_argument("--render-hz", type=float, default=2.0)
    parser.add_argument("--robot-radius-m", type=float, default=0.30)
    parser.add_argument("--clearance-cost-radius-m", type=float, default=0.50)
    parser.add_argument("--clearance-cost-weight", type=float, default=6.0)
    parser.add_argument(
        "--operator-control",
        action="store_true",
        help="enable explicit localization approval, navigation arm and goal dispatch",
    )
    parser.add_argument(
        "--gateway-ready-topic", default="/g1pilot/localization_navigation_ready"
    )
    parser.add_argument(
        "--gateway-status-topic", default="/g1pilot/map_localization_status"
    )
    parser.add_argument("--operator-enable-topic", default="/g1pilot/auto_enable")
    parser.add_argument("--emergency-stop-topic", default="/g1pilot/emergency_stop")
    parser.add_argument("--operator-goal-topic", default="/g1pilot/operator_goal")
    parser.add_argument("--cancel-topic", default="/g1pilot/cancel")
    parser.add_argument(
        "--token-status-topic", default="/g1pilot/token_adapter_input_status"
    )
    parser.add_argument("--goal-reached-topic", default="/g1pilot/goal_reached")
    parser.add_argument("--navigation-state-topic", default="/g1pilot/navigation_state")
    parser.add_argument(
        "--navigation-motion-mode-topic",
        default="/g1pilot/navigation_motion_mode",
    )
    parser.add_argument(
        "--navigation-arrival-profile-topic",
        default="/g1pilot/navigation_arrival_profile",
    )
    parser.add_argument("--no-progress-timeout-sec", type=float, default=10.0)
    parser.add_argument(
        "--terminal-adjustment-no-progress-timeout-sec",
        type=float,
        default=35.0,
    )
    parser.add_argument(
        "--terminal-adjustment-radius-m", type=float, default=0.40
    )
    parser.add_argument("--goal-timeout-sec", type=float, default=180.0)
    parser.add_argument(
        "--auto-relocalization-recovery",
        action="store_true",
        help=(
            "after localization loss, cancel motion and automatically reseed "
            "the localizer from the last good fixed-map pose"
        ),
    )
    parser.add_argument(
        "--recovery-seed-delay-sec", type=float, default=1.0
    )
    parser.add_argument(
        "--recovery-retry-sec", type=float, default=12.0
    )
    parser.add_argument(
        "--recovery-maximum-attempts", type=int, default=3
    )
    parser.add_argument(
        "--recovery-stable-sec", type=float, default=2.0
    )
    parser.add_argument("--goal-progress-min-m", type=float, default=0.05)
    parser.add_argument(
        "--goal-heading-progress-min-deg", type=float, default=2.0
    )
    parser.add_argument(
        "--lateral-goal-progress-min-m", type=float, default=0.02
    )
    parser.add_argument(
        "--lateral-no-progress-timeout-sec", type=float, default=45.0
    )
    parser.add_argument("--goal-yaw-tolerance-deg", type=float, default=15.0)
    parser.add_argument(
        "--table2-goal-yaw-tolerance-deg", type=float, default=8.0
    )
    parser.add_argument(
        "--localization-input-freshness-sec", type=float, default=0.50,
        help="maximum accepted age for localization pose/odom/cloud inputs",
    )
    parser.add_argument("--gateway-ready-wait-sec", type=float, default=5.0)
    parser.add_argument(
        "--pre-dispatch-input-stale-grace-sec",
        type=float,
        default=2.0,
        help=(
            "Bounded grace for a transient cloud/odom age spike after Arm but "
            "before goal dispatch. In-flight navigation still stops immediately."
        ),
    )
    parser.add_argument("--walked-path-min-distance-m", type=float, default=0.03)
    parser.add_argument("--walked-path-segment-jump-m", type=float, default=0.75)
    parser.add_argument("--walked-path-maximum-points", type=int, default=12000)
    parser.add_argument(
        "--enable-reviewed-queue",
        action="store_true",
        help="automatically preview reviewed inspection goals in the configured order",
    )
    parser.add_argument(
        "--reviewed-queue-order", default="table_2,table_1"
    )
    parser.add_argument(
        "--reviewed-queue-start-at",
        default="",
        help="Explicit test-session queue start ID; empty restores normally.",
    )
    parser.add_argument(
        "--reviewed-relays",
        default="",
        help="Optional map-bound relay waypoint YAML used in the reviewed queue.",
    )
    parser.add_argument(
        "--auto-dispatch-relay-transitions",
        action="store_true",
        help=(
            "after a position-only relay is reached, automatically dispatch "
            "the next reviewed leg while retaining localization, gateway, "
            "Token, inspection-HOLD and emergency-stop interlocks"
        ),
    )
    parser.add_argument(
        "--relay-transition-settle-sec", type=float, default=1.5
    )
    parser.add_argument(
        "--relay-transition-ready-timeout-sec", type=float, default=15.0
    )
    parser.add_argument(
        "--allow-viewpoint-recording",
        action="store_true",
        help=(
            "allow an operator to replace table1/table2 reviewed viewpoints "
            "with the current fresh accepted fixed-map pose"
        ),
    )
    parser.add_argument(
        "--require-inspection-completion",
        action="store_true",
        help=(
            "hold the reviewed queue after each arrival until the existing "
            "fine-inspection history records a new matching inspection_completed event"
        ),
    )
    parser.add_argument(
        "--inspection-goal-output",
        default="",
        help="arrival-trigger goal JSON consumed by run_g1_fine_inspection_demo.sh",
    )
    parser.add_argument(
        "--inspection-history",
        default="",
        help="fine_grained_inspection_history.jsonl written by the fine worker",
    )
    parser.add_argument(
        "--inspection-hold-status",
        default="",
        help="inspection_hold_latest.json written by the fine worker",
    )
    parser.add_argument(
        "--inspection-status",
        default="",
        help="fine_grained_inspection_status.json written by the fine worker",
    )
    parser.add_argument(
        "--inspection-operator-decisions",
        default="",
        help="auditable JSONL decisions that let an operator continue the queue",
    )
    parser.add_argument(
        "--enable-vla-handoff",
        action="store_true",
        help=(
            "enable the optional std_msgs/Bool /nav_done -> /grasp_done "
            "handoff after table2 inspection; disabled by default"
        ),
    )
    parser.add_argument(
        "--vla-handoff-after-navigation-only",
        action="store_true",
        help=(
            "after table2 arrival, skip fine inspection/camera/6D and start "
            "the VLA handoff directly; requires --enable-vla-handoff"
        ),
    )
    parser.add_argument("--vla-nav-done-topic", default="/nav_done")
    parser.add_argument("--vla-grasp-done-topic", default="/grasp_done")
    parser.add_argument(
        "--vla-navigation-port-ready-topic",
        default="/vla/navigation_port_ready",
    )
    parser.add_argument(
        "--vla-subscriber-wait-timeout-sec", type=float, default=30.0
    )
    parser.add_argument("--vla-grasp-timeout-sec", type=float, default=600.0)
    parser.add_argument("--vla-port-ready-timeout-sec", type=float, default=30.0)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "debug/g1_hybrid_localization_web_latest"),
    )
    return parser.parse_args()


def yaw_from_quaternion(value: Any) -> float:
    return math.atan2(
        2.0 * (value.w * value.z + value.x * value.y),
        1.0 - 2.0 * (value.y * value.y + value.z * value.z),
    )


def load_fixed_map(path: Path, frame_id: str) -> dict[str, Any]:
    path = path.expanduser().resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    image_path = (path.parent / str(config["image"])).resolve()
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"failed to read map image: {image_path}")
    occupancy = (
        image.astype(np.float64) / 255.0
        if int(config.get("negate", 0))
        else (255.0 - image.astype(np.float64)) / 255.0
    )
    cells = np.full(image.shape, -1, dtype=np.int8)
    cells[occupancy > float(config["occupied_thresh"])] = 100
    cells[occupancy < float(config["free_thresh"])] = 0
    # OccupancyGrid row zero is the lower map edge; a PGM row zero is top.
    cells = np.flipud(cells)
    origin = config.get("origin") or [0.0, 0.0, 0.0]
    return {
        "frame_id": frame_id,
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "resolution": float(config["resolution"]),
        "origin": tuple(float(value) for value in origin[:3]),
        "cells": cells,
        "yaml": str(path),
        "pgm": str(image_path),
        "pgm_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
    }


def load_review_context(viewpoints_path: Path, object_id: str) -> dict[str, Any]:
    document = yaml.safe_load(viewpoints_path.read_text(encoding="utf-8")) or {}
    if document.get("operator_reviewed") is not True:
        raise ValueError("inspection viewpoints are not operator reviewed")
    points = (document.get("viewpoints") or {}).get(object_id) or []
    if not points:
        raise ValueError(f"no reviewed viewpoint for {object_id}")
    pose = points[0].get("navigation_goal_xyt")
    if not isinstance(pose, list) or len(pose) != 3:
        raise ValueError(f"invalid reviewed viewpoint for {object_id}")
    bundle_path = Path(str(document.get("bundle_path") or "")).resolve()
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    object_artifact = (bundle.get("artifacts") or {}).get("scene_objects_json") or {}
    objects_path = Path(str(object_artifact.get("path") or "")).resolve()
    if hashlib.sha256(objects_path.read_bytes()).hexdigest() != object_artifact.get(
        "sha256"
    ):
        raise ValueError("reviewed scene-object artifact hash mismatch")
    payload = json.loads(objects_path.read_text(encoding="utf-8"))
    objects = payload.get("objects") or []
    if isinstance(objects, list):
        objects = {
            str(item.get("object_id")): item
            for item in objects
            if isinstance(item, dict)
        }
    support = objects.get(object_id) or {}
    manual = ((support.get("geometry_stats") or {}).get("manual_review") or {})
    center = manual.get("center")
    size = manual.get("size")
    if not isinstance(center, list) or not isinstance(size, list):
        raise ValueError(f"no reviewed support geometry for {object_id}")
    return {
        "object_id": object_id,
        "viewpoint": tuple(float(value) for value in pose),
        "center": tuple(float(value) for value in center[:2]),
        "size": tuple(float(value) for value in size[:2]),
        "yaw": math.radians(float(manual.get("yaw_deg") or 0.0)),
        "map_sha256": str(
            ((document.get("navigation_map") or {}).get("content_sha256") or "")
        ),
    }


def load_reviewed_queue(
    viewpoints_path: Path,
    order: list[str],
    relays_path: Path | None = None,
) -> tuple[list[dict[str, Any]], str]:
    document = yaml.safe_load(viewpoints_path.read_text(encoding="utf-8")) or {}
    if document.get("operator_reviewed") is not True:
        raise ValueError("inspection viewpoints are not operator reviewed")
    navigation_map = document.get("navigation_map") or {}
    digest = str(navigation_map.get("content_sha256") or "")
    if len(digest) != 64:
        raise ValueError("reviewed queue has no navigation-map digest")
    tasks = []
    viewpoints = document.get("viewpoints") or {}
    relays: dict[str, Any] = {}
    if relays_path is not None:
        relay_document = yaml.safe_load(
            relays_path.read_text(encoding="utf-8")
        ) or {}
        if relay_document.get("operator_reviewed") is not True:
            raise ValueError("relay waypoints are not fully operator reviewed")
        relay_digest = str(
            ((relay_document.get("navigation_map") or {}).get(
                "content_sha256"
            ) or "")
        )
        if relay_digest != digest:
            raise ValueError("relay waypoints are bound to a different map")
        relays = relay_document.get("waypoints") or {}
    for object_id in order:
        if object_id in viewpoints:
            points = viewpoints.get(object_id) or []
            if len(points) != 1:
                raise ValueError(
                    f"reviewed queue requires exactly one viewpoint for {object_id}"
                )
            item = points[0]
            inspection_required = True
            task_type = "inspection"
        else:
            item = relays.get(object_id) or {}
            if item.get("status") != "operator_recorded":
                raise ValueError(f"relay waypoint is not recorded: {object_id}")
            inspection_required = False
            task_type = "relay"
        pose = item.get("navigation_goal_xyt")
        if (
            not isinstance(pose, list)
            or len(pose) != 3
            or item.get("fixed_orientation") is not True
        ):
            raise ValueError(f"invalid reviewed pose for {object_id}")
        goal_xyt = [float(value) for value in pose]
        if item.get("arrival_yaw_rad") is not None:
            goal_xyt[2] = float(item["arrival_yaw_rad"])
        final_orientation_required = bool(
            item.get(
                "arrival_orientation_required",
                task_type != "relay",
            )
        )
        motion_mode = str(item.get("motion_mode") or "forward_path")
        if motion_mode not in {"forward_path", "lateral_path_aligned"}:
            raise ValueError(
                f"unsupported reviewed motion mode for {object_id}: {motion_mode}"
            )
        tasks.append(
            {
                "object_id": object_id,
                "viewpoint_id": str(
                    item.get("viewpoint_id")
                    or f"{object_id}::navigation_fixed_01"
                ),
                "goal_xyt": tuple(goal_xyt),
                "task_type": task_type,
                "inspection_required": inspection_required,
                "final_orientation_required": final_orientation_required,
                "motion_mode": motion_mode,
            }
        )
    return tasks, digest


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_yaml(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        yaml.safe_dump(value, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    if path.exists():
        os.chmod(temporary, path.stat().st_mode & 0o777)
    os.replace(temporary, path)


def inspection_completion_count(path: Path | None, object_id: str) -> int:
    """Count only successful, target-matched fine-inspection terminal events."""

    if path is None or not path.is_file():
        return 0
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(item, dict)
            and item.get("event") == "inspection_completed"
            and str(item.get("target_object_id") or "") == object_id
        ):
            count += 1
    return count


def inspection_operator_continue_count(
    path: Path | None, object_id: str
) -> int:
    if path is None or not path.is_file():
        return 0
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(item, dict)
            and item.get("event") == "operator_continue_to_next_navigation"
            and str(item.get("target_object_id") or "") == object_id
        ):
            count += 1
    return count


def reviewed_queue_completed_prefix(
    queue: list[dict[str, Any]],
    inspection_history_path: Path | None,
    operator_decisions_path: Path | None,
    navigation_progress_path: Path | None = None,
    minimum_completed_prefix: int = 0,
) -> list[dict[str, Any]]:
    """Restore only the contiguous, auditable completed queue prefix."""

    restored: list[dict[str, Any]] = []
    for index, task in enumerate(queue):
        object_id = str(task.get("object_id") or "")
        task_type = str(task.get("task_type") or "inspection")
        if index < int(minimum_completed_prefix):
            restored.append(
                {
                    "object_id": object_id,
                    "viewpoint_id": str(task.get("viewpoint_id") or ""),
                    "queue_index": index,
                    "inspection_required": bool(
                        task.get("inspection_required", True)
                    ),
                    "task_type": task_type,
                    "inspection_event": "explicit_test_start_override",
                    "restored_after_relocalization": False,
                }
            )
            continue
        navigation_reached = False
        if (
            navigation_progress_path is not None
            and navigation_progress_path.is_file()
        ):
            for line in navigation_progress_path.read_text(
                encoding="utf-8"
            ).splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (
                    isinstance(item, dict)
                    and item.get("event")
                    == "reviewed_queue_navigation_reached"
                    and str(item.get("object_id") or "") == object_id
                    and int(item.get("queue_index", -1)) == index
                    and str(item.get("viewpoint_id") or "")
                    == str(task.get("viewpoint_id") or "")
                    and (
                        task_type == "relay"
                        # In explicit camera-disabled VLA runs, table2 is a
                        # navigation-only handoff point. Its audited arrival
                        # is terminal for that queue leg even though the
                        # reviewed task type remains "inspection".
                        or item.get("inspection_required") is False
                    )
                ):
                    navigation_reached = True
                    break
        if navigation_reached:
            event = "navigation_reached"
        elif inspection_completion_count(inspection_history_path, object_id) > 0:
            event = "inspection_completed"
        elif inspection_operator_continue_count(
            operator_decisions_path, object_id
        ) > 0:
            event = "operator_continue_without_inspection_completion"
        else:
            break
        restored.append(
            {
                "object_id": object_id,
                "viewpoint_id": str(task.get("viewpoint_id") or ""),
                "queue_index": index,
                "inspection_required": bool(
                    task.get("inspection_required", True)
                ),
                "task_type": task_type,
                "inspection_event": event,
                "restored_after_relocalization": True,
            }
        )
    return restored


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


class LocalizationView(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__("g1_hybrid_localization_web_view")
        self.args = args
        self.lock = threading.RLock()
        self.output_dir = Path(args.output_dir).expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.viewpoints_path = Path(args.viewpoints).expanduser().resolve()
        reviewed_relays = str(
            getattr(args, "reviewed_relays", "") or ""
        ).strip()
        self.reviewed_relays_path = (
            Path(reviewed_relays).expanduser().resolve()
            if reviewed_relays else None
        )
        self.map = load_fixed_map(Path(args.map_yaml), args.map_frame)
        self.review = load_review_context(self.viewpoints_path, args.object_id)
        if self.review["map_sha256"] != self.map["pgm_sha256"]:
            raise ValueError("viewpoint document is bound to a different map PGM")
        queue_order = [
            value.strip()
            for value in str(args.reviewed_queue_order).split(",")
            if value.strip()
        ]
        self.reviewed_queue, queue_digest = load_reviewed_queue(
            self.viewpoints_path,
            queue_order,
            self.reviewed_relays_path,
        )
        if queue_digest != self.map["pgm_sha256"]:
            raise ValueError("reviewed queue is bound to a different map PGM")
        requested_start = str(
            getattr(args, "reviewed_queue_start_at", "") or ""
        ).strip()
        queue_ids = [item["object_id"] for item in self.reviewed_queue]
        if requested_start and requested_start not in queue_ids:
            raise ValueError(
                f"reviewed queue start ID is not in the queue: {requested_start}"
            )
        self.reviewed_queue_start_at = requested_start
        self.reviewed_queue_index = 0
        self.reviewed_queue_state = (
            "waiting_localization" if args.enable_reviewed_queue else "disabled"
        )
        self.reviewed_queue_history: list[dict[str, Any]] = []
        self.last_completed_reviewed_goal: dict[str, Any] | None = None
        self.reviewed_queue_progress_path = (
            self.output_dir / "reviewed_queue_progress.jsonl"
        )
        self.automatic_relay_transition_index: int | None = None
        self.automatic_relay_transition_ready_monotonic = 0.0
        self.automatic_relay_transition_deadline_monotonic = 0.0
        self.automatic_relay_transition_source = ""
        self.viewpoint_recording_enabled = bool(
            getattr(args, "allow_viewpoint_recording", False)
        )
        self.viewpoint_update_history_dir = (
            self.viewpoints_path.parent / "viewpoint_history"
        )
        self.last_viewpoint_update: dict[str, Any] | None = None
        inspection_values = {
            "goal": str(getattr(args, "inspection_goal_output", "") or ""),
            "history": str(getattr(args, "inspection_history", "") or ""),
            "hold": str(getattr(args, "inspection_hold_status", "") or ""),
            "status": str(getattr(args, "inspection_status", "") or ""),
            "decisions": str(
                getattr(args, "inspection_operator_decisions", "") or ""
            ),
        }
        self.require_inspection_completion = bool(
            getattr(args, "require_inspection_completion", False)
        )
        required_inspection_keys = {"goal", "history", "hold"}
        if self.require_inspection_completion and any(
            not inspection_values[key] for key in required_inspection_keys
        ):
            raise ValueError(
                "inspection completion gating requires goal, history and hold paths"
            )
        self.inspection_goal_path = (
            Path(inspection_values["goal"]).expanduser().resolve()
            if inspection_values["goal"]
            else None
        )
        self.inspection_history_path = (
            Path(inspection_values["history"]).expanduser().resolve()
            if inspection_values["history"]
            else None
        )
        self.inspection_hold_path = (
            Path(inspection_values["hold"]).expanduser().resolve()
            if inspection_values["hold"]
            else None
        )
        self.inspection_status_path = (
            Path(inspection_values["status"]).expanduser().resolve()
            if inspection_values["status"]
            else None
        )
        self.inspection_operator_decisions_path = (
            Path(inspection_values["decisions"]).expanduser().resolve()
            if inspection_values["decisions"]
            else None
        )
        if self.require_inspection_completion:
            inspection_parents = {
                path.parent
                for path in (
                    self.inspection_goal_path,
                    self.inspection_history_path,
                    self.inspection_hold_path,
                    self.inspection_status_path,
                    self.inspection_operator_decisions_path,
                )
                if path is not None
            }
            if len(inspection_parents) != 1:
                raise ValueError(
                    "inspection goal/history/hold/status must share one output directory"
                )
        self.inspection_nav_map_path = (
            None
            if self.inspection_goal_path is None
            else self.inspection_goal_path.parent / "nav_map_latest.json"
        )
        self.inspection_gate_state = (
            "idle" if self.require_inspection_completion else "disabled"
        )
        self.inspection_pending_object_id = ""
        self.inspection_count_before_arrival = 0
        self.inspection_trigger_wall_time: float | None = None
        self.inspection_completion_wall_time: float | None = None
        self.inspection_hold_status: dict[str, Any] = {}
        self.inspection_status: dict[str, Any] = {}
        self.inspection_error = ""
        self.inspection_nav_map_last_write = 0.0
        self.inspection_operator_continue_count = 0
        self.vla_handoff_enabled = bool(
            getattr(args, "enable_vla_handoff", False)
        )
        self.vla_handoff_after_navigation_only = bool(
            getattr(args, "vla_handoff_after_navigation_only", False)
        )
        self.vla_handoff_state = (
            "idle" if self.vla_handoff_enabled else "disabled"
        )
        self.vla_target_object_id = ""
        self.vla_nav_done_pending_monotonic = 0.0
        self.vla_nav_done_published_monotonic = 0.0
        self.vla_nav_done_published_wall_time: float | None = None
        self.vla_nav_done_publish_count = 0
        self.vla_grasp_done_received_wall_time: float | None = None
        self.vla_grasp_done_received_monotonic = 0.0
        self.vla_grasp_done_ignored_count = 0
        self.vla_navigation_port_ready = False
        self.vla_navigation_port_ready_wall_time: float | None = None
        self.vla_failure_reason = ""
        self.vla_event_audit_path = self.output_dir / "vla_handoff_events.jsonl"
        self.vla_nav_done_pub = None
        self.status: dict[str, Any] = {
            "initialized": False,
            "reason": "waiting for localization status",
        }
        self.accepted_pose: tuple[float, float, float] | None = None
        self.amcl_pose: tuple[float, float, float] | None = None
        self.amcl_covariance: list[float] | None = None
        self.amcl_pose_time = 0.0
        self.accepted_pose_time = 0.0
        self.accepted_pose_stamp = None
        self.status_received_monotonic = 0.0
        self.last_pose_jump_event = 0.0
        self.require_source_timing = os.environ.get("G1_SOURCE_TIMING_REQUIRED") == "1"
        self.walked_path_segments: list[list[tuple[float, float, float]]] = []
        self.walked_path_total_distance_m = 0.0
        self.walked_path_last_time = 0.0
        self.localization_approved = False
        self.navigation_armed = False
        self.gateway_ready = False
        self.gateway_status: dict[str, Any] = {}
        self.token_adapter_status: dict[str, Any] = {}
        self.token_adapter_status_time = 0.0
        self.navigation_state = "WAITING"
        self.navigation_state_time = 0.0
        self.navigation_task_state = "idle"
        self.goal_in_flight = False
        self.goal_reached = False
        self.goal_position_reached = False
        self.goal_reached_wall_time: float | None = None
        self.goal_dispatched_monotonic = 0.0
        self.goal_last_progress_time = 0.0
        self.goal_best_distance_m: float | None = None
        self.goal_current_distance_m: float | None = None
        self.goal_best_heading_error_rad: float | None = None
        self.goal_current_heading_error_rad: float | None = None
        self.goal_progress_navigation_state = ""
        self.goal_final_yaw_error_deg: float | None = None
        self.navigation_abort_reason = ""
        self.pre_dispatch_input_stale_since_monotonic = 0.0
        self.pre_dispatch_input_stale_reason = ""
        self.pre_dispatch_input_stale_grace_active = False
        self.auto_relocalization_recovery = bool(
            getattr(args, "auto_relocalization_recovery", False)
        )
        self.recovery_state = (
            "idle" if self.auto_relocalization_recovery else "disabled"
        )
        self.recovery_reason = ""
        self.recovery_seed_pose: tuple[float, float, float] | None = None
        self.recovery_started_monotonic = 0.0
        self.recovery_last_attempt_monotonic = 0.0
        self.recovery_ready_since_monotonic = 0.0
        self.recovery_attempts = 0
        self.recovery_history: list[dict[str, Any]] = []
        self.interrupted_navigation_task: dict[str, Any] | None = None
        self.shadow_goal: tuple[float, float, float] | None = None
        self.shadow_path: list[tuple[float, float]] = []
        self.shadow_plan: dict[str, Any] | None = None
        self.candidate_points = np.empty((0, 2), dtype=np.float32)
        self.matching_points = np.empty((0, 2), dtype=np.float32)
        self.prior_points = np.empty((0, 2), dtype=np.float32)
        self.candidate_frame = ""
        self.matching_frame = ""
        self.prior_frame = ""
        self.latest_png = self._placeholder()
        self.updated_wall_time = time.time()
        if args.no_progress_timeout_sec <= 0.0:
            raise ValueError("no-progress timeout must be positive")
        if args.pre_dispatch_input_stale_grace_sec < 0.0:
            raise ValueError("pre-dispatch input-stale grace must be non-negative")
        if (
            args.terminal_adjustment_no_progress_timeout_sec
            <= args.no_progress_timeout_sec
        ):
            raise ValueError(
                "terminal adjustment timeout must exceed normal no-progress timeout"
            )
        if args.terminal_adjustment_radius_m <= 0.0:
            raise ValueError("terminal adjustment radius must be positive")
        if not 10.0 <= args.goal_timeout_sec <= 900.0:
            raise ValueError("goal timeout must be within [10, 900] seconds")
        if not 0.5 <= args.recovery_seed_delay_sec <= 10.0:
            raise ValueError("recovery seed delay must be within [0.5, 10] seconds")
        if not 2.0 <= args.recovery_retry_sec <= 60.0:
            raise ValueError("recovery retry period must be within [2, 60] seconds")
        if not 1 <= args.recovery_maximum_attempts <= 10:
            raise ValueError("recovery maximum attempts must be within [1, 10]")
        if not 1.0 <= args.recovery_stable_sec <= 10.0:
            raise ValueError("recovery stable time must be within [1, 10] seconds")
        if args.goal_progress_min_m <= 0.0:
            raise ValueError("goal progress minimum must be positive")
        if args.goal_heading_progress_min_deg <= 0.0:
            raise ValueError("goal heading progress minimum must be positive")
        if args.localization_input_freshness_sec <= 0.0:
            raise ValueError("localization input freshness must be positive")
        if not 0.0 < args.lateral_goal_progress_min_m <= args.goal_progress_min_m:
            raise ValueError(
                "lateral progress minimum must be in (0, goal-progress-min]"
            )
        if args.lateral_no_progress_timeout_sec <= args.no_progress_timeout_sec:
            raise ValueError(
                "lateral no-progress timeout must exceed normal timeout"
            )
        if not 0.0 < args.goal_yaw_tolerance_deg <= 45.0:
            raise ValueError("goal yaw tolerance must be in (0, 45] degrees")
        if not 0.0 < args.table2_goal_yaw_tolerance_deg <= args.goal_yaw_tolerance_deg:
            raise ValueError(
                "table2 goal yaw tolerance must be positive and no greater "
                "than the default goal yaw tolerance"
            )
        if not 0.0 < args.gateway_ready_wait_sec <= 15.0:
            raise ValueError("gateway-ready wait must be within (0, 15] seconds")
        if not 0.5 <= args.relay_transition_settle_sec <= 10.0:
            raise ValueError(
                "relay transition settle time must be within [0.5, 10] seconds"
            )
        if not 2.0 <= args.relay_transition_ready_timeout_sec <= 60.0:
            raise ValueError(
                "relay transition ready timeout must be within [2, 60] seconds"
            )
        if not 1.0 <= args.vla_subscriber_wait_timeout_sec <= 300.0:
            raise ValueError(
                "VLA subscriber wait timeout must be within [1, 300] seconds"
            )
        if not 10.0 <= args.vla_grasp_timeout_sec <= 3600.0:
            raise ValueError("VLA grasp timeout must be within [10, 3600] seconds")
        if not 2.0 <= args.vla_port_ready_timeout_sec <= 300.0:
            raise ValueError("VLA port-ready timeout must be within [2, 300] seconds")
        if self.vla_handoff_enabled:
            if not args.operator_control:
                raise ValueError("VLA handoff requires operator-control interlocks")
            if (
                not self.require_inspection_completion
                and not self.vla_handoff_after_navigation_only
            ):
                raise ValueError(
                    "VLA handoff requires fine-inspection completion unless "
                    "navigation-only handoff is explicitly enabled"
                )
            if (
                self.require_inspection_completion
                and self.vla_handoff_after_navigation_only
            ):
                raise ValueError(
                    "navigation-only VLA handoff cannot also require fine inspection"
                )
            if not args.auto_dispatch_relay_transitions:
                raise ValueError("VLA handoff requires reviewed relay auto-dispatch")
            for label, topic in (
                ("nav_done", args.vla_nav_done_topic),
                ("grasp_done", args.vla_grasp_done_topic),
                ("navigation_port_ready", args.vla_navigation_port_ready_topic),
            ):
                if not str(topic).startswith("/"):
                    raise ValueError(f"VLA {label} topic must be absolute")
        if args.walked_path_min_distance_m <= 0.0:
            raise ValueError("walked-path minimum distance must be positive")
        if args.clearance_cost_radius_m < args.robot_radius_m:
            raise ValueError(
                "clearance cost radius must cover the hard robot radius"
            )
        if args.clearance_cost_weight < 0.0:
            raise ValueError("clearance cost weight must be non-negative")
        if args.walked_path_segment_jump_m <= args.walked_path_min_distance_m:
            raise ValueError("walked-path segment jump must exceed minimum distance")
        if args.walked_path_maximum_points < 100:
            raise ValueError("walked-path maximum points must be at least 100")

        transient = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        reliable = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self.create_subscription(OccupancyGrid, args.map_topic, self.on_map, transient)
        self.create_subscription(
            PointCloud2, args.candidate_cloud_topic, self.on_candidate, sensor
        )
        self.create_subscription(
            PointCloud2, args.matching_cloud_topic, self.on_matching, sensor
        )
        self.create_subscription(
            PointCloud2, args.prior_cloud_topic, self.on_prior, sensor
        )
        self.create_subscription(
            PoseWithCovarianceStamped, args.pose_topic, self.on_pose, reliable
        )
        self.create_subscription(
            PoseWithCovarianceStamped, args.amcl_pose_topic, self.on_amcl_pose, reliable
        )
        self.create_subscription(String, args.status_topic, self.on_status, transient)
        self.initial_pose_pub = self.create_publisher(
            PoseWithCovarianceStamped, args.initial_pose_topic, reliable
        )
        self.operator_enable_pub = None
        self.emergency_stop_pub = None
        self.operator_goal_pub = None
        self.cancel_pub = None
        self.navigation_motion_mode_pub = None
        self.navigation_arrival_profile_pub = None
        if args.operator_control:
            self.operator_enable_pub = self.create_publisher(
                Bool, args.operator_enable_topic, reliable
            )
            self.emergency_stop_pub = self.create_publisher(
                Bool, args.emergency_stop_topic, reliable
            )
            self.operator_goal_pub = self.create_publisher(
                PoseStamped, args.operator_goal_topic, reliable
            )
            self.cancel_pub = self.create_publisher(Bool, args.cancel_topic, reliable)
            self.navigation_motion_mode_pub = self.create_publisher(
                String, args.navigation_motion_mode_topic, reliable
            )
            self.navigation_arrival_profile_pub = self.create_publisher(
                String, args.navigation_arrival_profile_topic, reliable
            )
            self.create_subscription(
                Bool, args.gateway_ready_topic, self.on_gateway_ready, transient
            )
            self.create_subscription(
                String, args.gateway_status_topic, self.on_gateway_status, transient
            )
            self.create_subscription(
                String, args.token_status_topic, self.on_token_adapter_status, reliable
            )
            self.create_subscription(
                Bool, args.goal_reached_topic, self.on_goal_reached, reliable
            )
            self.create_subscription(
                String, args.navigation_state_topic, self.on_navigation_state, reliable
            )
            if getattr(self, "vla_handoff_enabled", False):
                self.vla_nav_done_pub = self.create_publisher(
                    Bool, args.vla_nav_done_topic, reliable
                )
                self.create_subscription(
                    Bool,
                    args.vla_grasp_done_topic,
                    self.on_vla_grasp_done,
                    reliable,
                )
                self.create_subscription(
                    Bool,
                    args.vla_navigation_port_ready_topic,
                    self.on_vla_navigation_port_ready,
                    reliable,
                )
            self.create_timer(0.1, self.publish_operator_interlock)
            if self.require_inspection_completion:
                self.create_timer(0.25, self.refresh_inspection_gate)
        self.create_timer(1.0 / max(0.2, args.render_hz), self.render)

    def _placeholder(self) -> bytes:
        image = np.full((720, 960, 3), 238, dtype=np.uint8)
        cv2.putText(
            image,
            "Waiting for localization topics",
            (150, 350),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.15,
            (40, 40, 40),
            2,
            cv2.LINE_AA,
        )
        return cv2.imencode(".png", image)[1].tobytes()

    def on_map(self, message: OccupancyGrid) -> None:
        cells = np.asarray(message.data, dtype=np.int16)
        if cells.size != int(message.info.width) * int(message.info.height):
            return
        with self.lock:
            self.map = {
                **self.map,
                "frame_id": str(message.header.frame_id),
                "width": int(message.info.width),
                "height": int(message.info.height),
                "resolution": float(message.info.resolution),
                "origin": (
                    float(message.info.origin.position.x),
                    float(message.info.origin.position.y),
                    yaw_from_quaternion(message.info.origin.orientation),
                ),
                "cells": cells.reshape(message.info.height, message.info.width),
            }

    @staticmethod
    def cloud_xy(message: PointCloud2) -> np.ndarray:
        try:
            values = point_cloud2.read_points_numpy(
                message, field_names=["x", "y"], skip_nans=True
            )
            values = np.asarray(values, dtype=np.float32).reshape(-1, 2)
        except Exception:
            return np.empty((0, 2), dtype=np.float32)
        if len(values) > 6000:
            indices = np.linspace(0, len(values) - 1, 6000).astype(np.int64)
            values = values[indices]
        return values

    def on_candidate(self, message: PointCloud2) -> None:
        with self.lock:
            self.candidate_points = self.cloud_xy(message)
            self.candidate_frame = str(message.header.frame_id)

    def on_matching(self, message: PointCloud2) -> None:
        with self.lock:
            self.matching_points = self.cloud_xy(message)
            self.matching_frame = str(message.header.frame_id)

    def on_prior(self, message: PointCloud2) -> None:
        with self.lock:
            self.prior_points = self.cloud_xy(message)
            self.prior_frame = str(message.header.frame_id)

    def _append_walked_pose(
        self, pose: tuple[float, float, float], now: float
    ) -> None:
        if self.status.get("initialized") is not True:
            return
        if not self.walked_path_segments:
            self.walked_path_segments.append([pose])
            self.walked_path_last_time = now
            return
        segment = self.walked_path_segments[-1]
        previous = segment[-1]
        distance = math.hypot(pose[0] - previous[0], pose[1] - previous[1])
        if (
            distance > self.args.walked_path_segment_jump_m
            or now - self.walked_path_last_time > 2.0
        ):
            self.walked_path_segments.append([pose])
        elif distance >= self.args.walked_path_min_distance_m:
            segment.append(pose)
            self.walked_path_total_distance_m += distance
        else:
            # A stationary but continuously fresh pose must refresh the
            # continuity clock. Otherwise every two seconds of standing still
            # creates a spurious one-point trajectory segment.
            self.walked_path_last_time = now
            return
        self.walked_path_last_time = now
        while sum(len(item) for item in self.walked_path_segments) > int(
            self.args.walked_path_maximum_points
        ):
            if len(self.walked_path_segments[0]) <= 1:
                self.walked_path_segments.pop(0)
            else:
                self.walked_path_segments[0].pop(0)

    def clear_walked_path(self) -> dict[str, Any]:
        with self.lock:
            self.walked_path_segments = []
            self.walked_path_total_distance_m = 0.0
            self.walked_path_last_time = 0.0
        return {"walked_path_cleared": True}

    @staticmethod
    def _read_optional_json(path: Path | None) -> tuple[dict[str, Any], str]:
        if path is None or not path.is_file():
            return {}, ""
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return {}, f"failed to read {path.name}: {exc}"
        if not isinstance(value, dict):
            return {}, f"{path.name} is not a JSON object"
        return value, ""

    def inspection_motion_lock(self) -> tuple[bool, str]:
        with self.lock:
            vla_state = getattr(self, "vla_handoff_state", "disabled")
        if vla_state in {
            "waiting_nav_done_subscriber",
            "waiting_grasp_done",
            "grasp_done_received",
            "waiting_navigation_port_ready",
        }:
            return True, f"VLA handoff is active: {vla_state}"
        if not getattr(self, "require_inspection_completion", False):
            return False, ""
        with self.lock:
            pending = self.inspection_pending_object_id
            hold = dict(self.inspection_hold_status)
            error = self.inspection_error
        if error:
            return True, error
        if hold.get("hold_position_required") is True:
            return True, str(
                hold.get("operator_instruction")
                or hold.get("phase")
                or "fine inspection requires the robot to hold position"
            )
        if pending:
            return True, f"waiting for inspection_completed for {pending}"
        return False, ""

    def _write_inspection_nav_map(self, pose: tuple[float, float, float]) -> None:
        if self.inspection_nav_map_path is None:
            return
        atomic_json(
            self.inspection_nav_map_path,
            {
                "schema_version": "dream/g1-fixed-map-inspection-pose/v1",
                "updated_at": datetime.now().isoformat(timespec="milliseconds"),
                "updated_wall_time": time.time(),
                "frame_id": self.map["frame_id"],
                "map_sha256": self.map["pgm_sha256"],
                "robot_xyt": list(pose),
                "pose_source": "accepted_fixed_map_localization",
                "synthetic": False,
            },
        )

    def _begin_inspection_handoff(
        self,
        completed: dict[str, Any],
        goal_xyt: tuple[float, float, float],
    ) -> None:
        object_id = str(completed.get("object_id") or "")
        if not object_id or self.inspection_goal_path is None:
            raise ValueError("reviewed inspection handoff lacks object/path")
        with self.lock:
            pose = self.accepted_pose
        if pose is None:
            raise ValueError("reviewed inspection handoff lacks fixed-map pose")
        before = inspection_completion_count(self.inspection_history_path, object_id)
        now = time.time()
        self._write_inspection_nav_map(pose)
        atomic_json(
            self.inspection_goal_path,
            {
                "ok": True,
                "mode": "inspect_support_object",
                "priority": 100,
                "goal_frame_id": self.map["frame_id"],
                "goal_xyt": list(goal_xyt),
                "goal_yaw_deg": math.degrees(goal_xyt[2]),
                "target_object": {
                    "object_id": object_id,
                    "class_name": "table",
                    "state": "active",
                },
                "viewpoint_id": str(completed.get("viewpoint_id") or ""),
                "source": "operator_reviewed_fixed_navigation_queue_arrival",
                "arrival": {
                    "known": True,
                    "arrived": True,
                    "robot_xyt": list(pose),
                    "distance_m": math.hypot(
                        goal_xyt[0] - pose[0], goal_xyt[1] - pose[1]
                    ),
                    "yaw_error_deg": abs(
                        math.degrees(
                            math.atan2(
                                math.sin(goal_xyt[2] - pose[2]),
                                math.cos(goal_xyt[2] - pose[2]),
                            )
                        )
                    ),
                },
                "navigation_locked": True,
                "triggered_wall_time": now,
                "map_sha256": self.map["pgm_sha256"],
                "synthetic": False,
                "motion_command_published": False,
            },
        )
        with self.lock:
            self.inspection_pending_object_id = object_id
            self.inspection_count_before_arrival = before
            self.inspection_trigger_wall_time = now
            self.inspection_completion_wall_time = None
            self.inspection_gate_state = "waiting_for_inspection"
            self.inspection_error = ""
            self.reviewed_queue_state = "waiting_inspection"
            self.navigation_task_state = "inspection_hold"

    def _audit_vla_event(self, event: str, **values: Any) -> None:
        append_jsonl(
            self.vla_event_audit_path,
            {
                "schema_version": "dream/g1-vla-topic-handoff-audit/v1",
                "event": str(event),
                "recorded_at": datetime.now().isoformat(timespec="milliseconds"),
                "wall_time": time.time(),
                "map_sha256": self.map["pgm_sha256"],
                "nav_done_topic": str(self.args.vla_nav_done_topic),
                "grasp_done_topic": str(self.args.vla_grasp_done_topic),
                "navigation_port_ready_topic": str(
                    self.args.vla_navigation_port_ready_topic
                ),
                "motion_command_published_by_event": False,
                **values,
            },
        )

    def begin_vla_handoff(self, object_id: str) -> None:
        """Arm the optional one-shot Topic handshake without enabling motion."""

        if not self.vla_handoff_enabled:
            return
        if object_id != "table_2":
            raise ValueError("VLA handoff is only defined after table_2")
        now = time.monotonic()
        with self.lock:
            if self.goal_in_flight or self.navigation_armed:
                raise ValueError("VLA handoff requires navigation locked/disarmed")
            if (
                not self.vla_handoff_after_navigation_only
                and self.inspection_pending_object_id
            ):
                raise ValueError("VLA handoff requires completed fine inspection")
            if (
                not self.vla_handoff_after_navigation_only
                and self.inspection_hold_status.get("hold_position_required") is True
            ):
                raise ValueError("VLA handoff cannot bypass inspection HOLD")
            self.vla_target_object_id = object_id
            self.vla_nav_done_pending_monotonic = now
            self.vla_nav_done_published_monotonic = 0.0
            self.vla_nav_done_published_wall_time = None
            self.vla_nav_done_publish_count = 0
            self.vla_grasp_done_received_wall_time = None
            self.vla_grasp_done_received_monotonic = 0.0
            self.vla_navigation_port_ready = False
            self.vla_navigation_port_ready_wall_time = None
            self.vla_failure_reason = ""
            self.vla_handoff_state = "waiting_nav_done_subscriber"
            self.reviewed_queue_state = "waiting_operator_or_vla"
            self.navigation_task_state = "waiting_operator_or_vla"
            self.navigation_abort_reason = ""
        self._audit_vla_event(
            "vla_handoff_ready",
            target_object_id=object_id,
            fine_inspection_completed=not self.vla_handoff_after_navigation_only,
            navigation_locked=True,
            six_d_sync_kept_running=not self.vla_handoff_after_navigation_only,
            camera_pipeline_enabled=not self.vla_handoff_after_navigation_only,
        )

    def release_table2_to_relay_chain(self, *, source: str) -> dict[str, Any]:
        """Preview and automatically enter the relay chain after one release event."""

        hold, hold_error = self._read_optional_json(self.inspection_hold_path)
        if hold_error:
            raise ValueError(hold_error)
        if hold.get("hold_position_required") is True:
            raise ValueError("fine inspection still requires stationary HOLD")
        ok, reason = self.localization_ready_for_operator()
        if not ok:
            raise ValueError(reason)
        with self.lock:
            queue_index = self.reviewed_queue_index
            if not self.localization_approved:
                raise ValueError("localization approval is required")
            if self.goal_in_flight or self.navigation_armed:
                raise ValueError("navigation must be locked before queue release")
            if self.inspection_pending_object_id:
                raise ValueError("fine inspection is still pending")
            current = self.reviewed_queue[queue_index]
            if str(current.get("object_id") or "") != "table_2":
                raise ValueError("table2 release is no longer the active queue step")
        next_index = queue_index + 1
        if next_index >= len(self.reviewed_queue):
            raise ValueError("reviewed queue has no post-table2 relay")
        next_task = self.reviewed_queue[next_index]
        if str(next_task.get("task_type") or "") != "relay":
            raise ValueError("post-table2 queue step must be a reviewed relay")
        plan = self.plan_reviewed_queue_goal(next_index)
        self.schedule_automatic_relay_transition(next_index, source=source)
        with self.lock:
            if source == "vla_grasp_done":
                self.vla_handoff_state = "navigation_released"
            elif getattr(self, "vla_handoff_enabled", False):
                self.vla_handoff_state = "operator_override_released"
            self.vla_failure_reason = ""
        if getattr(self, "vla_handoff_enabled", False):
            self._audit_vla_event(
                "post_table2_navigation_released",
                release_source=source,
                target_object_id="table_2",
                next_object_id=str(next_task.get("object_id") or ""),
                six_d_sync_kept_running=not self.vla_handoff_after_navigation_only,
            )
        return {
            "released": True,
            "release_source": source,
            "next_plan": plan,
            "automatic_dispatch_scheduled": True,
            "fresh_arm_required": False,
        }

    def advance_vla_handoff(self) -> None:
        if not getattr(self, "vla_handoff_enabled", False):
            return
        now = time.monotonic()
        with self.lock:
            state = self.vla_handoff_state
            pending_since = self.vla_nav_done_pending_monotonic
            published_since = self.vla_nav_done_published_monotonic
            publisher = self.vla_nav_done_pub
        if state == "waiting_nav_done_subscriber":
            if publisher is None:
                return
            if publisher.get_subscription_count() <= 0:
                if (
                    now - pending_since
                    < float(self.args.vla_subscriber_wait_timeout_sec)
                ):
                    return
                reason = "no VLA /nav_done subscriber discovered before timeout"
                with self.lock:
                    self.vla_handoff_state = "subscriber_timeout_manual_available"
                    self.vla_failure_reason = reason
                    self.navigation_task_state = "waiting_operator_or_vla"
                    self.reviewed_queue_state = "waiting_operator_or_vla"
                self._audit_vla_event("nav_done_not_published", reason=reason)
                return
            for _ in range(3):
                publisher.publish(Bool(data=True))
            wall_time = time.time()
            with self.lock:
                if self.vla_handoff_state != "waiting_nav_done_subscriber":
                    return
                self.vla_nav_done_published_monotonic = now
                self.vla_nav_done_published_wall_time = wall_time
                self.vla_nav_done_publish_count = 3
                self.vla_handoff_state = "waiting_grasp_done"
                self.navigation_task_state = "waiting_vla_grasp_done"
                self.reviewed_queue_state = "waiting_vla_grasp_done"
                self.vla_failure_reason = ""
            self._audit_vla_event(
                "nav_done_published",
                target_object_id="table_2",
                publish_count=3,
                subscriber_count=publisher.get_subscription_count(),
                qos="reliable_volatile_depth_10",
                six_d_sync_ready=not self.vla_handoff_after_navigation_only,
                camera_pipeline_enabled=not self.vla_handoff_after_navigation_only,
            )
            return
        if state == "waiting_grasp_done" and (
            now - published_since >= float(self.args.vla_grasp_timeout_sec)
        ):
            reason = "VLA grasp_done timeout; automatic navigation remains locked"
            with self.lock:
                self.vla_handoff_state = "grasp_timeout_manual_available"
                self.vla_failure_reason = reason
                self.navigation_task_state = "waiting_operator_or_vla"
                self.reviewed_queue_state = "waiting_operator_or_vla"
            self._audit_vla_event("grasp_done_timeout", reason=reason)
            return
        if state in {"grasp_done_received", "waiting_navigation_port_ready"}:
            with self.lock:
                grasp_received = self.vla_grasp_done_received_monotonic
                port_ready = self.vla_navigation_port_ready
            if (
                grasp_received > 0.0
                and not port_ready
                and now - grasp_received
                >= float(self.args.vla_port_ready_timeout_sec)
            ):
                reason = (
                    "VLA task completed but navigation action port was not "
                    "restored before timeout"
                )
                with self.lock:
                    self.vla_handoff_state = "port_ready_timeout_manual_available"
                    self.vla_failure_reason = reason
                    self.navigation_task_state = "waiting_operator_or_vla"
                    self.reviewed_queue_state = "waiting_operator_or_vla"
                self._audit_vla_event("navigation_port_ready_timeout", reason=reason)

    def _release_completed_vla_handoff(self) -> None:
        with self.lock:
            if self.vla_handoff_state not in {
                "grasp_done_received",
                "waiting_navigation_port_ready",
            }:
                return
            if not self.vla_navigation_port_ready:
                self.vla_handoff_state = "waiting_navigation_port_ready"
                self.navigation_task_state = "waiting_vla_navigation_port_ready"
                self.reviewed_queue_state = "waiting_vla_navigation_port_ready"
                return
        try:
            self.release_table2_to_relay_chain(source="vla_grasp_done")
        except Exception as exc:
            with self.lock:
                self.vla_handoff_state = "grasp_done_release_blocked"
                self.vla_failure_reason = str(exc)
                self.navigation_task_state = "waiting_operator_or_vla"
                self.reviewed_queue_state = "waiting_operator_or_vla"
            self._audit_vla_event(
                "grasp_done_release_blocked", reason=str(exc)
            )

    def on_vla_navigation_port_ready(self, message: Bool) -> None:
        if not message.data:
            return
        should_release = False
        with self.lock:
            if self.vla_handoff_state in {
                "waiting_grasp_done",
                "grasp_done_received",
                "waiting_navigation_port_ready",
            }:
                self.vla_navigation_port_ready = True
                self.vla_navigation_port_ready_wall_time = time.time()
                should_release = self.vla_handoff_state in {
                    "grasp_done_received",
                    "waiting_navigation_port_ready",
                }
            else:
                ignored_state = self.vla_handoff_state
                self._audit_vla_event(
                    "navigation_port_ready_ignored",
                    reason="no active post-nav_done VLA transaction",
                    state=ignored_state,
                )
                return
        self._audit_vla_event(
            "navigation_port_ready_received",
            target_object_id="table_2",
            accepted_after_nav_done=True,
        )
        if should_release:
            self._release_completed_vla_handoff()

    def on_vla_grasp_done(self, message: Bool) -> None:
        if not message.data:
            return
        with self.lock:
            if self.vla_handoff_state != "waiting_grasp_done":
                self.vla_grasp_done_ignored_count += 1
                ignored_state = self.vla_handoff_state
            else:
                ignored_state = ""
                self.vla_grasp_done_received_wall_time = time.time()
                self.vla_grasp_done_received_monotonic = time.monotonic()
                self.vla_handoff_state = "grasp_done_received"
        if ignored_state:
            self._audit_vla_event(
                "grasp_done_ignored",
                reason="no active post-nav_done VLA transaction",
                state=ignored_state,
            )
            return
        self._audit_vla_event(
            "grasp_done_received",
            target_object_id="table_2",
            accepted_after_nav_done=True,
            navigation_port_ready=self.vla_navigation_port_ready,
        )
        self._release_completed_vla_handoff()

    def refresh_inspection_gate(self) -> None:
        if not self.require_inspection_completion:
            return
        hold, hold_error = self._read_optional_json(self.inspection_hold_path)
        status, status_error = self._read_optional_json(self.inspection_status_path)
        error = hold_error or status_error
        with self.lock:
            self.inspection_hold_status = hold
            self.inspection_status = status
            self.inspection_error = error
            pending = self.inspection_pending_object_id
            before = self.inspection_count_before_arrival
            queue_index = self.reviewed_queue_index
        if not pending:
            return
        completed_count = inspection_completion_count(
            self.inspection_history_path, pending
        )
        if error:
            with self.lock:
                self.inspection_gate_state = "blocked"
                self.reviewed_queue_state = "blocked"
                self.navigation_task_state = "blocked"
                self.navigation_abort_reason = error
            return
        if completed_count <= before:
            with self.lock:
                self.inspection_gate_state = (
                    "hold_required"
                    if hold.get("hold_position_required") is True
                    else "waiting_for_inspection"
                )
                self.reviewed_queue_state = "waiting_inspection"
                self.navigation_task_state = "inspection_hold"
            return
        if hold.get("hold_position_required") is True:
            with self.lock:
                self.inspection_gate_state = "waiting_for_release"
                self.reviewed_queue_state = "waiting_inspection"
                self.navigation_task_state = "inspection_hold"
            return

        completion_wall_time = time.time()
        with self.lock:
            self.inspection_pending_object_id = ""
            self.inspection_completion_wall_time = completion_wall_time
            self.inspection_gate_state = "completed"
            for item in reversed(self.reviewed_queue_history):
                if item.get("object_id") == pending and not item.get(
                    "inspection_completed_wall_time"
                ):
                    item["inspection_completed_wall_time"] = completion_wall_time
                    item["inspection_event"] = "inspection_completed"
                    break
        next_index = queue_index + 1
        if next_index >= len(self.reviewed_queue):
            with self.lock:
                self.reviewed_queue_state = "completed"
                self.navigation_task_state = "inspection_completed"
                self.navigation_abort_reason = ""
            return
        if pending == "table_2":
            if getattr(self, "vla_handoff_enabled", False):
                try:
                    self.begin_vla_handoff(pending)
                    self.get_logger().info(
                        "Table2 fine inspection and 6D initialization completed; "
                        "waiting for a volatile /nav_done subscriber before "
                        "the optional VLA handoff. Manual continuation remains available."
                    )
                except Exception as exc:
                    with self.lock:
                        self.vla_handoff_state = "handoff_start_failed"
                        self.vla_failure_reason = str(exc)
                        self.reviewed_queue_state = "waiting_operator_or_vla"
                        self.navigation_task_state = "waiting_operator_or_vla"
                return
            with self.lock:
                self.reviewed_queue_state = "waiting_operator_confirmation"
                self.navigation_task_state = "waiting_operator_confirmation"
                self.navigation_abort_reason = ""
            self.get_logger().info(
                "Table2 fine inspection completed; use the single operator "
                "continue confirmation to enter the automatic relay chain."
            )
            return
        try:
            plan = self.plan_reviewed_queue_goal(next_index)
            with self.lock:
                self.navigation_task_state = "previewed"
                self.reviewed_queue_state = "previewed"
            self.get_logger().info(
                "Fine inspection completed; next reviewed goal previewed: "
                f"{plan.get('reviewed_object_id')}; a fresh Arm is required."
            )
        except Exception as exc:
            with self.lock:
                self.inspection_gate_state = "blocked"
                self.reviewed_queue_state = "blocked"
                self.navigation_task_state = "blocked"
                self.navigation_abort_reason = (
                    f"inspection completed but next goal preview failed: {exc}"
                )

    def continue_reviewed_queue_by_operator(
        self, confirmation: str
    ) -> dict[str, Any]:
        expected = "CONFIRM_CONTINUE_TO_NEXT_VIEWPOINT"
        if confirmation != expected:
            raise ValueError(f"operator confirmation must equal {expected}")
        if not self.args.operator_control:
            raise ValueError("operator control is disabled")
        if not self.require_inspection_completion:
            raise ValueError("inspection queue gating is disabled")
        if self.inspection_operator_decisions_path is None:
            raise ValueError("inspection operator-decision audit path is unavailable")
        with self.lock:
            pending = self.inspection_pending_object_id
            queue_index = self.reviewed_queue_index
            goal_in_flight = self.goal_in_flight
            armed = self.navigation_armed
            reached = self.goal_reached
            queue_state = getattr(self, "reviewed_queue_state", "waiting_inspection")
            vla_state = getattr(self, "vla_handoff_state", "disabled")
            queue = getattr(self, "reviewed_queue", [])
            current_object_id = (
                ""
                if not 0 <= queue_index < len(queue)
                else str(queue[queue_index].get("object_id") or "")
            )
        completed_table2_manual_release = bool(
            not pending
            and reached
            and current_object_id == "table_2"
            and queue_state
            in {
                "waiting_operator_confirmation",
                "waiting_operator_or_vla",
            }
            and vla_state
            in {
                "disabled",
                "idle",
                "waiting_nav_done_subscriber",
                "subscriber_timeout_manual_available",
                "handoff_start_failed",
            }
        )
        if not completed_table2_manual_release and (not pending or not reached):
            raise ValueError(
                "operator continue is available only after a reviewed goal is reached"
            )
        if goal_in_flight or armed:
            raise ValueError("navigation must already be locked and disarmed")
        hold, hold_error = self._read_optional_json(self.inspection_hold_path)
        if hold_error:
            raise ValueError(hold_error)
        if hold.get("hold_position_required") is True:
            raise ValueError(
                "fine inspection currently requires stationary hold: "
                + str(hold.get("phase") or "active")
            )

        if completed_table2_manual_release:
            decision_wall_time = time.time()
            append_jsonl(
                self.inspection_operator_decisions_path,
                {
                    "schema_version": "dream/g1-inspection-operator-decision/v1",
                    "event": "operator_release_after_inspection_completed",
                    "recorded_at": datetime.now().isoformat(
                        timespec="milliseconds"
                    ),
                    "recorded_wall_time": decision_wall_time,
                    "target_object_id": "table_2",
                    "queue_index": queue_index,
                    "map_sha256": self.map["pgm_sha256"],
                    "navigation_locked": True,
                    "fine_inspection_claimed_complete": True,
                    "reason": "operator selected the manual post-table2 path",
                },
            )
            return {
                "operator_continue": True,
                **self.release_table2_to_relay_chain(
                    source="operator_manual_confirmation"
                ),
            }

        decision_wall_time = time.time()
        append_jsonl(
            self.inspection_operator_decisions_path,
            {
                "schema_version": "dream/g1-inspection-operator-decision/v1",
                "event": "operator_continue_to_next_navigation",
                "recorded_at": datetime.now().isoformat(timespec="milliseconds"),
                "recorded_wall_time": decision_wall_time,
                "target_object_id": pending,
                "queue_index": queue_index,
                "map_sha256": self.map["pgm_sha256"],
                "navigation_locked": True,
                "fine_inspection_claimed_complete": False,
                "reason": (
                    "operator chose navigation flexibility without fabricating "
                    "fine-inspection success"
                ),
            },
        )
        # The fine worker polls the same decision file while waiting for a
        # stable arrival. Give it one poll cycle to reject this target, then
        # re-read HOLD so a capture that already started cannot race navigation.
        time.sleep(1.25)
        hold, hold_error = self._read_optional_json(self.inspection_hold_path)
        if hold_error:
            raise ValueError(hold_error)
        if hold.get("hold_position_required") is True:
            with self.lock:
                self.inspection_gate_state = "operator_continue_waiting_release"
                self.navigation_task_state = "inspection_hold"
            raise ValueError(
                "operator continue recorded, but fine inspection entered HOLD; "
                "wait for HOLD release and confirm again"
            )
        with self.lock:
            if self.inspection_pending_object_id != pending:
                return {
                    "operator_continue": False,
                    "already_resolved": True,
                    "target_object_id": pending,
                    "fresh_arm_required": True,
                }

        with self.lock:
            self.inspection_pending_object_id = ""
            self.inspection_gate_state = "operator_continued"
            self.inspection_error = ""
            self.inspection_operator_continue_count += 1
            for item in reversed(self.reviewed_queue_history):
                if item.get("object_id") == pending and not item.get(
                    "inspection_event"
                ):
                    item["inspection_event"] = (
                        "operator_continue_without_inspection_completion"
                    )
                    item["inspection_operator_decision_wall_time"] = (
                        decision_wall_time
                    )
                    break
        next_index = queue_index + 1
        if next_index >= len(self.reviewed_queue):
            with self.lock:
                self.reviewed_queue_state = "completed_by_operator"
                self.navigation_task_state = "queue_completed_by_operator"
                self.navigation_abort_reason = ""
            return {
                "operator_continue": True,
                "completed_queue": True,
                "skipped_wait_for": pending,
            }
        if pending == "table_2":
            return {
                "operator_continue": True,
                "skipped_wait_for": pending,
                **self.release_table2_to_relay_chain(
                    source="operator_manual_confirmation_without_inspection_completion"
                ),
            }
        plan = self.plan_reviewed_queue_goal(next_index)
        with self.lock:
            self.reviewed_queue_state = "previewed"
            self.navigation_task_state = "previewed"
            self.navigation_abort_reason = ""
        return {
            "operator_continue": True,
            "completed_queue": False,
            "skipped_wait_for": pending,
            "next_plan": plan,
            "fresh_arm_required": True,
        }

    def recorded_viewpoints(self) -> dict[str, list[float]]:
        with self.lock:
            return {
                str(item["object_id"]): [
                    float(value) for value in item["goal_xyt"]
                ]
                for item in self.reviewed_queue
            }

    def record_current_pose_as_viewpoint(
        self, object_id: str, confirmation: str
    ) -> dict[str, Any]:
        expected = "CONFIRM_RECORD_CURRENT_ACCEPTED_POSE"
        if confirmation != expected:
            raise ValueError(f"viewpoint confirmation must equal {expected}")
        if not self.viewpoint_recording_enabled:
            raise ValueError("live viewpoint recording is disabled")
        if object_id not in {"table_1", "table_2"}:
            raise ValueError("object_id must be table_1 or table_2")
        ok, reason = self.localization_ready_for_operator()
        if not ok:
            raise ValueError(reason)
        with self.lock:
            pose = self.accepted_pose
            armed = self.navigation_armed
            in_flight = self.goal_in_flight
            gateway = dict(self.gateway_status)
            token = dict(self.token_adapter_status)
            inspection_hold = dict(self.inspection_hold_status)
            localization_status = dict(self.status)
        if pose is None:
            raise ValueError("no accepted fixed-map pose is available")
        if armed or in_flight:
            raise ValueError("lock and disarm navigation before recording a viewpoint")
        if gateway.get("emergency_stopped") is not True:
            raise ValueError("Gateway software emergency stop must be active")
        if token.get("emergency_stop") is not True:
            raise ValueError("Token software emergency stop must be active")
        if inspection_hold.get("hold_position_required") is True:
            raise ValueError("fine-inspection stationary HOLD is active")
        if gateway.get("localization_valid") is not True:
            raise ValueError(
                "Gateway has not accepted the current fixed-map localization"
            )
        cell = self.world_to_cell(float(pose[0]), float(pose[1]))
        safe = self.safe_mask()
        if cell is None or not bool(safe[cell]):
            raise ValueError(
                "current accepted pose is not in the configured inflated known-free space "
                f"({self.args.robot_radius_m:.2f} m)"
            )

        document = yaml.safe_load(
            self.viewpoints_path.read_text(encoding="utf-8")
        ) or {}
        if document.get("schema_version") != (
            "dream/navigation-map-inspection-viewpoints/v2"
        ):
            raise ValueError("unsupported reviewed-viewpoint schema")
        if document.get("operator_reviewed") is not True:
            raise ValueError("viewpoint document is not operator reviewed")
        navigation_map = document.get("navigation_map") or {}
        if str(navigation_map.get("content_sha256") or "") != self.map[
            "pgm_sha256"
        ]:
            raise ValueError("viewpoint document is bound to another map")
        viewpoints = document.setdefault("viewpoints", {})
        previous = list(viewpoints.get(object_id) or [])
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        pose_list = [float(pose[0]), float(pose[1]), float(pose[2])]
        record = {
            "viewpoint_id": f"{object_id}::navigation_fixed_01",
            "navigation_goal_xyt": pose_list,
            "yaw_deg": round(math.degrees(float(pose[2])), 6),
            "fixed_orientation": True,
            "source": "operator_recorded_from_live_accepted_localization",
            "recorded_at": datetime.now().isoformat(timespec="milliseconds"),
            "recorded_map_sha256": self.map["pgm_sha256"],
            "recorded_localization": {
                "score": localization_status.get("score"),
                "inlier_ratio": localization_status.get("inlier_ratio"),
                "coverage": localization_status.get("coverage"),
                "gateway_confidence": gateway.get("confidence"),
            },
        }
        viewpoints[object_id] = [record]
        document["updated_at"] = datetime.now().isoformat(timespec="seconds")
        self.viewpoint_update_history_dir.mkdir(parents=True, exist_ok=True)
        backup = self.viewpoint_update_history_dir / (
            f"g1_reviewed_inspection_viewpoints_{stamp}_before_{object_id}.yaml"
        )
        backup.write_bytes(self.viewpoints_path.read_bytes())
        atomic_yaml(self.viewpoints_path, document)

        order = [item["object_id"] for item in self.reviewed_queue]
        queue, digest = load_reviewed_queue(
            self.viewpoints_path,
            order,
            getattr(self, "reviewed_relays_path", None),
        )
        if digest != self.map["pgm_sha256"]:
            raise ValueError("updated viewpoint queue map digest mismatch")
        audit = {
            "schema_version": "dream/g1-live-viewpoint-update/v1",
            "event": "reviewed_viewpoint_replaced_from_current_pose",
            "recorded_at": datetime.now().isoformat(timespec="milliseconds"),
            "object_id": object_id,
            "previous": previous,
            "current": record,
            "backup": str(backup),
            "viewpoints_path": str(self.viewpoints_path),
            "navigation_locked": True,
            "motion_command_published": False,
        }
        append_jsonl(self.output_dir / "viewpoint_updates.jsonl", audit)
        with self.lock:
            self.reviewed_queue = queue
            self.last_viewpoint_update = audit
            if object_id == str(self.args.object_id):
                self.review["viewpoint"] = tuple(pose_list)
            self.shadow_goal = None
            self.shadow_path = []
            self.shadow_plan = None
            self.goal_in_flight = False
            self.goal_reached = False
            self.goal_position_reached = False
            self.navigation_armed = False
            self.navigation_task_state = "viewpoint_recorded_locked"
            self.reviewed_queue_state = "viewpoint_updated"
            self.navigation_abort_reason = ""
        return {
            "recorded": True,
            "object_id": object_id,
            "navigation_goal_xyt": pose_list,
            "yaw_deg": record["yaw_deg"],
            "backup": str(backup),
            "viewpoints_path": str(self.viewpoints_path),
            "queue": self.recorded_viewpoints(),
            "navigation_armed": False,
        }

    def _update_goal_progress(self, now: float) -> None:
        if not self.goal_in_flight or self.shadow_goal is None or self.accepted_pose is None:
            return
        distance = math.hypot(
            self.shadow_goal[0] - self.accepted_pose[0],
            self.shadow_goal[1] - self.accepted_pose[1],
        )
        self.goal_current_distance_m = distance
        progress_minimum = (
            float(getattr(self.args, "lateral_goal_progress_min_m", 0.02))
            if (getattr(self, "shadow_plan", None) or {}).get("motion_mode")
            == "lateral_path_aligned"
            else self.args.goal_progress_min_m
        )
        if (
            self.goal_best_distance_m is None
            or distance <= self.goal_best_distance_m - progress_minimum
        ):
            self.goal_best_distance_m = distance
            self.goal_last_progress_time = now

        navigation_state = str(self.navigation_state or "UNKNOWN")
        if navigation_state != self.goal_progress_navigation_state:
            self.goal_progress_navigation_state = navigation_state
            self.goal_best_heading_error_rad = None
            self.goal_current_heading_error_rad = None
            self.goal_last_progress_time = now
        heading_error = navigation_turn_heading_error_rad(
            self.accepted_pose,
            self.shadow_goal,
            list(self.shadow_path),
            navigation_state,
            float(getattr(self.args, "terminal_adjustment_radius_m", 0.40)),
        )
        self.goal_current_heading_error_rad = heading_error
        if heading_error is not None and (
            self.goal_best_heading_error_rad is None
            or heading_error
            <= self.goal_best_heading_error_rad
            - math.radians(float(getattr(
                self.args, "goal_heading_progress_min_deg", 2.0
            )))
        ):
            self.goal_best_heading_error_rad = heading_error
            self.goal_last_progress_time = now

    def on_pose(self, message: PoseWithCovarianceStamped) -> None:
        stamp = message.header.stamp.sec * 1000000000 + message.header.stamp.nanosec
        previous = getattr(self, "accepted_pose_stamp", None)
        if stamp <= 0 or (previous is not None and stamp <= previous):
            return
        now = time.monotonic()
        if getattr(self, "require_source_timing", False):
            from g1_source_timing import sample_is_fresh
            if not sample_is_fresh(self.status.get("source_timing", {}), stamp * 1e-9, now):
                return
        self.accepted_pose_stamp = stamp
        with self.lock:
            self.accepted_pose = (
                float(message.pose.pose.position.x),
                float(message.pose.pose.position.y),
                yaw_from_quaternion(message.pose.pose.orientation),
            )
            self.accepted_pose_time = now
            self._append_walked_pose(self.accepted_pose, now)
            self._update_goal_progress(now)
            should_write_inspection_pose = bool(
                self.require_inspection_completion
                and self.status.get("initialized") is True
                and now - self.inspection_nav_map_last_write >= 0.10
            )
            if should_write_inspection_pose:
                self.inspection_nav_map_last_write = now
            accepted_pose = self.accepted_pose
        if should_write_inspection_pose and accepted_pose is not None:
            try:
                self._write_inspection_nav_map(accepted_pose)
            except OSError as exc:
                with self.lock:
                    self.inspection_error = f"failed to write inspection pose: {exc}"

    def on_amcl_pose(self, message: PoseWithCovarianceStamped) -> None:
        with self.lock:
            self.amcl_pose = (
                float(message.pose.pose.position.x),
                float(message.pose.pose.position.y),
                yaw_from_quaternion(message.pose.pose.orientation),
            )
            self.amcl_covariance = [float(value) for value in message.pose.covariance]
            self.amcl_pose_time = time.monotonic()

    def on_status(self, message: String) -> None:
        try:
            value = json.loads(message.data)
        except (json.JSONDecodeError, TypeError):
            return
        if isinstance(value, dict):
            with self.lock:
                self.status = value
                self.status_received_monotonic = time.monotonic()

    def on_gateway_ready(self, message: Bool) -> None:
        with self.lock:
            self.gateway_ready = bool(message.data)

    def on_gateway_status(self, message: String) -> None:
        try:
            value = json.loads(message.data)
        except (json.JSONDecodeError, TypeError):
            return
        if isinstance(value, dict):
            with self.lock:
                self.gateway_status = value
                jump = value.get("pose_jump_wall_time", 0.0)
                new_jump = (isinstance(jump, (float, int)) and math.isfinite(jump)
                            and jump > getattr(self, "last_pose_jump_event", 0.0))
                if new_jump:
                    self.last_pose_jump_event = jump
            if new_jump:
                self.lock_navigation()
                with self.lock:
                    self.navigation_task_state = "localization_jump_review_required"
                    self.navigation_abort_reason = "global localization jumped; recheck pose and Approve"

    def on_token_adapter_status(self, message: String) -> None:
        try:
            value = json.loads(message.data)
        except (json.JSONDecodeError, TypeError):
            return
        if isinstance(value, dict):
            with self.lock:
                self.token_adapter_status = value
                self.token_adapter_status_time = time.monotonic()

    def on_navigation_state(self, message: String) -> None:
        with self.lock:
            self.navigation_state = str(message.data or "UNKNOWN")
            self.navigation_state_time = time.monotonic()

    def on_goal_reached(self, message: Bool) -> None:
        if not message.data:
            return
        should_finish = False
        next_reviewed_index: int | None = None
        inspection_handoff: tuple[
            dict[str, Any], tuple[float, float, float]
        ] | None = None
        navigation_only_vla_handoff = False
        completed_task_type = ""
        completed_queue_audit: dict[str, Any] | None = None
        with self.lock:
            # nav2point can retain/repeat a completion sample. Only the first
            # completion belonging to a goal dispatched by this UI may close
            # the operator transaction.
            if self.goal_in_flight:
                orientation_required = bool(
                    (self.shadow_plan or {}).get("final_orientation_required")
                )
                yaw_error_deg = None
                if (
                    orientation_required
                    and self.shadow_goal is not None
                    and self.accepted_pose is not None
                ):
                    yaw_error = math.atan2(
                        math.sin(self.shadow_goal[2] - self.accepted_pose[2]),
                        math.cos(self.shadow_goal[2] - self.accepted_pose[2]),
                    )
                    yaw_error_deg = abs(math.degrees(yaw_error))
                self.goal_in_flight = False
                self.goal_position_reached = True
                self.goal_final_yaw_error_deg = yaw_error_deg
                arrival_target_id = str(
                    (self.shadow_plan or {}).get("reviewed_object_id")
                    or (self.shadow_plan or {}).get("agent_target_id")
                    or ""
                )
                yaw_tolerance_deg = (
                    getattr(
                        self.args,
                        "table2_goal_yaw_tolerance_deg",
                        self.args.goal_yaw_tolerance_deg,
                    )
                    if arrival_target_id == "table_2"
                    else self.args.goal_yaw_tolerance_deg
                )
                pose_complete = bool(
                    not orientation_required
                    or (
                        yaw_error_deg is not None
                        and yaw_error_deg <= yaw_tolerance_deg
                    )
                )
                self.goal_reached = pose_complete
                self.goal_reached_wall_time = time.time()
                self.navigation_task_state = (
                    "reached"
                    if pose_complete
                    else "position_reached_yaw_incomplete"
                )
                yaw_error_text = (
                    "unavailable"
                    if yaw_error_deg is None else f"{yaw_error_deg:.1f} deg"
                )
                self.navigation_abort_reason = (
                    ""
                    if pose_complete
                    else (
                        f"position reached but final yaw error "
                        f"{yaw_error_text} exceeds "
                        f"{yaw_tolerance_deg:.1f} deg"
                    )
                )
                self.navigation_armed = False
                if self.shadow_plan is not None:
                    self.shadow_plan["goal_position_reached"] = True
                    self.shadow_plan["goal_reached"] = pose_complete
                    self.shadow_plan["final_yaw_error_deg"] = yaw_error_deg
                    self.shadow_plan["applied_goal_yaw_tolerance_deg"] = (
                        yaw_tolerance_deg
                    )
                    self.shadow_plan["goal_reached_wall_time"] = (
                        self.goal_reached_wall_time
                    )
                    if pose_complete and self.shadow_plan.get("reviewed_queue"):
                        completed = {
                            "object_id": self.shadow_plan.get(
                                "reviewed_object_id"
                            ),
                            "viewpoint_id": self.shadow_plan.get("viewpoint_id"),
                            "queue_index": self.shadow_plan.get(
                                "reviewed_queue_index"
                            ),
                            "goal_reached_wall_time": self.goal_reached_wall_time,
                            "final_yaw_error_deg": yaw_error_deg,
                            "inspection_required": bool(
                                self.shadow_plan.get(
                                    "inspection_required", True
                                )
                                and getattr(
                                    self, "require_inspection_completion", False
                                )
                            ),
                            "task_type": str(
                                self.shadow_plan.get(
                                    "reviewed_task_type", "inspection"
                                )
                            ),
                        }
                        completed_task_type = completed["task_type"]
                        self.reviewed_queue_history.append(completed)
                        self.last_completed_reviewed_goal = completed
                        completed_queue_audit = dict(completed)
                        completed_index = int(
                            self.shadow_plan.get("reviewed_queue_index") or 0
                        )
                        if (
                            str(completed.get("object_id") or "") == "table_2"
                            and getattr(self, "vla_handoff_enabled", False)
                            and getattr(
                                self, "vla_handoff_after_navigation_only", False
                            )
                        ):
                            navigation_only_vla_handoff = True
                            self.reviewed_queue_state = "waiting_operator_or_vla"
                        elif completed["inspection_required"]:
                            inspection_handoff = (
                                completed,
                                tuple(float(value) for value in self.shadow_goal),
                            )
                            self.reviewed_queue_state = "waiting_inspection"
                        elif completed_index + 1 < len(self.reviewed_queue):
                            next_reviewed_index = completed_index + 1
                            self.reviewed_queue_state = "transitioning"
                        else:
                            self.reviewed_queue_state = "completed"
                should_finish = True
        if not should_finish:
            return
        progress_path = getattr(self, "reviewed_queue_progress_path", None)
        if completed_queue_audit is not None and progress_path is not None:
            append_jsonl(
                progress_path,
                {
                    "event": "reviewed_queue_navigation_reached",
                    "wall_time": time.time(),
                    "map_sha256": self.map["pgm_sha256"],
                    **completed_queue_audit,
                },
            )
        # End the real-motion transaction immediately after the first arrival
        # acknowledgement. A second target therefore needs a fresh preview and
        # an explicit Arm, and an old path cannot revive after planner replans.
        if self.operator_enable_pub is not None:
            self.operator_enable_pub.publish(Bool(data=False))
        if self.emergency_stop_pub is not None:
            self.emergency_stop_pub.publish(Bool(data=True))
        if self.cancel_pub is not None:
            self.cancel_pub.publish(Bool(data=True))
        motion_mode_pub = getattr(self, "navigation_motion_mode_pub", None)
        if motion_mode_pub is not None:
            motion_mode_pub.publish(String(data="forward_path"))
        arrival_profile_pub = getattr(
            self, "navigation_arrival_profile_pub", None
        )
        if arrival_profile_pub is not None:
            arrival_profile_pub.publish(String(data="default"))
        self.get_logger().info(
            "Goal reached; navigation disarmed and the completed path cleared."
        )
        if navigation_only_vla_handoff:
            try:
                self.begin_vla_handoff("table_2")
                self.get_logger().info(
                    "Table2 navigation completed with the camera pipeline "
                    "disabled; waiting for the sequential VLA handoff."
                )
            except Exception as exc:
                with self.lock:
                    self.vla_handoff_state = "handoff_start_failed"
                    self.vla_failure_reason = str(exc)
                    self.reviewed_queue_state = "waiting_operator_or_vla"
                    self.navigation_task_state = "waiting_operator_or_vla"
            return
        if inspection_handoff is not None:
            try:
                self._begin_inspection_handoff(*inspection_handoff)
                self.get_logger().info(
                    "Reviewed arrival handed to the fine-inspection contract; "
                    "navigation remains locked until a new matching "
                    "inspection_completed event."
                )
            except Exception as exc:
                with self.lock:
                    self.inspection_gate_state = "blocked"
                    self.reviewed_queue_state = "blocked"
                    self.navigation_task_state = "blocked"
                    self.navigation_abort_reason = (
                        f"failed to trigger fine-inspection handoff: {exc}"
                    )
            return
        if next_reviewed_index is not None:
            try:
                plan = self.plan_reviewed_queue_goal(next_reviewed_index)
                if (
                    completed_task_type == "relay"
                    and bool(
                        getattr(
                            self.args,
                            "auto_dispatch_relay_transitions",
                            False,
                        )
                    )
                ):
                    self.schedule_automatic_relay_transition(
                        next_reviewed_index,
                        source=str(
                            self.last_completed_reviewed_goal.get("object_id")
                            if self.last_completed_reviewed_goal else "relay"
                        ),
                    )
                    self.get_logger().info(
                        "Relay reached with position-only acceptance; next "
                        "reviewed leg will dispatch automatically after the "
                        "bounded stand/ready gate: "
                        f"{plan.get('reviewed_object_id')}."
                    )
                else:
                    with self.lock:
                        self.navigation_task_state = "previewed"
                    self.get_logger().info(
                        "Next reviewed goal automatically previewed: "
                        f"{plan.get('reviewed_object_id')}; operator Arm is required."
                    )
            except Exception as exc:
                with self.lock:
                    self.reviewed_queue_state = "blocked"
                    self.navigation_task_state = "blocked"
                    self.navigation_abort_reason = (
                        f"failed to preview next reviewed goal: {exc}"
                    )

    def schedule_automatic_relay_transition(
        self, next_index: int, *, source: str
    ) -> None:
        """Schedule, but do not immediately publish, a relay continuation."""

        now = time.monotonic()
        with self.lock:
            if not 0 <= next_index < len(self.reviewed_queue):
                raise ValueError("automatic relay transition index is out of range")
            if self.inspection_pending_object_id:
                raise ValueError("automatic relay transition cannot bypass inspection")
            self.automatic_relay_transition_index = int(next_index)
            self.automatic_relay_transition_ready_monotonic = (
                now + float(self.args.relay_transition_settle_sec)
            )
            self.automatic_relay_transition_deadline_monotonic = (
                self.automatic_relay_transition_ready_monotonic
                + float(self.args.relay_transition_ready_timeout_sec)
            )
            self.automatic_relay_transition_source = str(source)
            self.reviewed_queue_state = "automatic_transition_settle"
            self.navigation_task_state = "automatic_transition_settle"
            self.navigation_abort_reason = ""

    def cancel_automatic_relay_transition(self) -> None:
        with self.lock:
            self.automatic_relay_transition_index = None
            self.automatic_relay_transition_ready_monotonic = 0.0
            self.automatic_relay_transition_deadline_monotonic = 0.0
            self.automatic_relay_transition_source = ""

    def recover_current_reviewed_leg(self, confirmation: str) -> dict[str, Any]:
        """Rebuild and safely resume the first unfinished reviewed queue leg.

        This never restarts or stops SONIC.  The operator confirmation doubles
        as a fresh localization/path review; motion remains stopped until the
        existing interlock has re-armed and observed live Gateway and Token
        readiness.
        """

        expected = "CONFIRM_REVIEW_LOCALIZATION_AND_RESUME_CURRENT_LEG"
        if str(confirmation) != expected:
            raise ValueError("explicit safe-recovery confirmation is required")
        if not getattr(self.args, "enable_reviewed_queue", False):
            raise ValueError("safe current-leg recovery requires the reviewed queue")
        localization_ok, localization_reason = self.localization_ready_for_operator()
        if not localization_ok:
            raise ValueError(
                "localization is not ready for operator recovery: "
                + localization_reason
            )
        inspection_locked, inspection_reason = self.inspection_motion_lock()
        if inspection_locked:
            raise ValueError(
                "inspection/VLA navigation hold is still active: "
                + inspection_reason
            )
        with self.lock:
            vla_state = str(getattr(self, "vla_handoff_state", "disabled"))
            was_in_flight = bool(self.goal_in_flight)
        vla_navigation_safe_states = {
            "disabled",
            "idle",
            "navigation_released",
            "operator_override_released",
        }
        if vla_state not in vla_navigation_safe_states:
            raise ValueError(
                "VLA still owns or may own the action/navigation handoff: "
                f"{vla_state}; wait for grasp_done and navigation_port_ready, "
                "or use the explicit Operator continue override"
            )

        # First preserve the physical stand by cancelling any stale goal and
        # asserting the normal software stop.  No controller process or NX
        # ownership is changed by this transaction.
        self.cancel_automatic_relay_transition()
        if self.cancel_pub is not None:
            self.cancel_pub.publish(Bool(data=True))
        if self.operator_enable_pub is not None:
            self.operator_enable_pub.publish(Bool(data=False))
        if self.emergency_stop_pub is not None:
            self.emergency_stop_pub.publish(Bool(data=True))
        with self.lock:
            self.goal_in_flight = False
            self.navigation_armed = False
            self.localization_approved = True

        minimum_completed_prefix = 0
        if self.reviewed_queue_start_at:
            minimum_completed_prefix = next(
                index
                for index, item in enumerate(self.reviewed_queue)
                if item["object_id"] == self.reviewed_queue_start_at
            )
        restored = reviewed_queue_completed_prefix(
            self.reviewed_queue,
            self.inspection_history_path,
            self.inspection_operator_decisions_path,
            self.reviewed_queue_progress_path,
            minimum_completed_prefix,
        )
        completed_ids = {
            str(item.get("object_id") or "") for item in restored
        }
        if (
            self.vla_handoff_enabled
            and "table_2" in completed_ids
            and vla_state not in {
                "navigation_released",
                "operator_override_released",
            }
        ):
            raise ValueError(
                "table2 is complete but VLA has not released navigation; "
                "safe recovery cannot bypass the VLA handoff"
            )
        next_index = next(
            (
                index
                for index, item in enumerate(self.reviewed_queue)
                if str(item.get("object_id") or "") not in completed_ids
            ),
            len(self.reviewed_queue),
        )
        if next_index >= len(self.reviewed_queue):
            with self.lock:
                self.reviewed_queue_history = restored
                self.reviewed_queue_state = "completed"
                self.navigation_task_state = "queue_completed"
            raise ValueError("reviewed queue is already complete")

        with self.lock:
            self.reviewed_queue_history = restored
            self.last_completed_reviewed_goal = (
                None if not restored else dict(restored[-1])
            )
            self.interrupted_navigation_task = None
            self.recovery_state = (
                "idle" if self.auto_relocalization_recovery else "disabled"
            )
            self.recovery_reason = ""
            self.recovery_seed_pose = None
            self.recovery_ready_since_monotonic = 0.0
        plan = self.plan_reviewed_queue_goal(next_index)
        self.schedule_automatic_relay_transition(
            next_index, source="operator_safe_recover"
        )
        append_jsonl(
            self.output_dir / "manual_recovery_events.jsonl",
            {
                "event": "operator_safe_recover_current_leg",
                "wall_time": time.time(),
                "queue_index": next_index,
                "target": self.reviewed_queue[next_index]["object_id"],
                "goal_xyt": plan.get("goal_xyt"),
                "restored_completed_ids": sorted(completed_ids),
                "cancelled_stale_goal": was_in_flight,
                "sonic_process_changed": False,
                "nx_controller_changed": False,
                "fresh_arm_execute_scheduled": True,
            },
        )
        return {
            "safe_recovery_scheduled": True,
            "target": self.reviewed_queue[next_index]["object_id"],
            "queue_index": next_index,
            "plan": plan,
            "gateway_token_wait_timeout_sec": float(
                self.args.relay_transition_ready_timeout_sec
            ),
            "sonic_kept_running": True,
            "nx_controller_kept_running": True,
        }

    def advance_automatic_relay_transition(self) -> None:
        """Advance a relay continuation only while all live safety gates pass."""

        with self.lock:
            next_index = getattr(
                self, "automatic_relay_transition_index", None
            )
            ready_at = getattr(
                self, "automatic_relay_transition_ready_monotonic", 0.0
            )
            deadline = getattr(
                self, "automatic_relay_transition_deadline_monotonic", 0.0
            )
            source = getattr(
                self, "automatic_relay_transition_source", ""
            )
        if next_index is None:
            return
        now = time.monotonic()
        if now < ready_at:
            return
        localization_ok, localization_reason = self.localization_ready_for_operator()
        inspection_locked, inspection_reason = self.inspection_motion_lock()
        with self.lock:
            approved = self.localization_approved
            plan_index = (self.shadow_plan or {}).get("reviewed_queue_index")
            goal_in_flight = self.goal_in_flight
            armed = self.navigation_armed
        reason = ""
        if not localization_ok or not approved:
            reason = localization_reason or "localization approval was revoked"
        elif inspection_locked:
            reason = inspection_reason
        elif goal_in_flight:
            reason = "another navigation goal is already in flight"
        elif plan_index != next_index:
            reason = "previewed queue leg changed before automatic dispatch"
        if reason:
            if (
                source == "operator_safe_recover"
                and now < deadline
                and approved
                and self.transient_input_stale_reason(reason)
            ):
                with self.lock:
                    self.reviewed_queue_state = "automatic_transition_waiting_ready"
                    self.navigation_task_state = "automatic_transition_waiting_ready"
                    self.navigation_abort_reason = (
                        "safe recovery is waiting for fresh localization input: "
                        + reason
                    )
                return
            self.block_automatic_relay_transition(reason)
            return

        if not armed:
            # Reaching a goal intentionally asserts the local software E-stop.
            # Gateway and Token therefore report not-ready until the next leg
            # is armed. Arm only this reviewed continuation first; the normal
            # interlock timer then removes the local E-stop, after which the
            # live readiness heartbeat must recover before goal publication.
            with self.lock:
                self.navigation_armed = True
                self.reviewed_queue_state = (
                    "automatic_transition_armed_waiting_ready"
                )
                self.navigation_task_state = (
                    "automatic_transition_armed_waiting_ready"
                )
                self.navigation_abort_reason = (
                    "automatic relay continuation armed; waiting for "
                    "Gateway and Token readiness"
                )
            return

        token_ready, token_reason = self.token_adapter_ready()
        with self.lock:
            gateway_ready = self.gateway_ready
            gateway_reason = str(
                self.gateway_status.get("reason")
                or self.gateway_status.get("last_rejection")
                or "navigation gateway is not ready"
            )
        ready_reason = ""
        if not gateway_ready:
            ready_reason = gateway_reason
        elif not token_ready:
            ready_reason = token_reason
        if ready_reason:
            if now < deadline:
                with self.lock:
                    self.reviewed_queue_state = "automatic_transition_waiting_ready"
                    self.navigation_task_state = "automatic_transition_waiting_ready"
                    self.navigation_abort_reason = ready_reason
                return
            self.block_automatic_relay_transition(ready_reason)
            return

        with self.lock:
            if self.shadow_plan is not None:
                self.shadow_plan["automatic_relay_transition"] = True
                self.shadow_plan["automatic_transition_source"] = source
            self.reviewed_queue_state = "automatic_transition_dispatching"
            self.navigation_task_state = "automatic_transition_dispatching"
        self.cancel_automatic_relay_transition()
        try:
            result = self.execute_shadow_goal()
            append_jsonl(
                self.output_dir / "automatic_relay_transitions.jsonl",
                {
                    "event": "automatic_relay_transition_dispatched",
                    "wall_time": time.time(),
                    "source": source,
                    "queue_index": next_index,
                    "target": (self.shadow_plan or {}).get(
                        "reviewed_object_id"
                    ),
                    "goal_xyt": result.get("goal_xyt"),
                    "localization_approved": True,
                    "gateway_ready": True,
                    "token_ready": True,
                },
            )
        except Exception as exc:
            with self.lock:
                self.reviewed_queue_state = "blocked"
                self.navigation_task_state = "automatic_transition_blocked"
                self.navigation_abort_reason = (
                    f"automatic relay dispatch failed safely: {exc}"
                )

    def block_automatic_relay_transition(self, reason: str) -> None:
        """Fail closed immediately when an automatic handoff cannot proceed."""

        self.cancel_automatic_relay_transition()
        with self.lock:
            self.navigation_armed = False
            self.goal_in_flight = False
            self.reviewed_queue_state = "blocked"
            self.navigation_task_state = "automatic_transition_blocked"
            self.navigation_abort_reason = (
                "automatic relay transition stopped safely: " + str(reason)
            )
        cancel_pub = getattr(self, "cancel_pub", None)
        operator_enable_pub = getattr(self, "operator_enable_pub", None)
        emergency_stop_pub = getattr(self, "emergency_stop_pub", None)
        if cancel_pub is not None:
            cancel_pub.publish(Bool(data=True))
        if operator_enable_pub is not None:
            operator_enable_pub.publish(Bool(data=False))
        if emergency_stop_pub is not None:
            emergency_stop_pub.publish(Bool(data=True))

    def token_adapter_ready(self) -> tuple[bool, str]:
        with self.lock:
            status = dict(self.token_adapter_status)
            age = (
                None
                if not self.token_adapter_status_time
                else time.monotonic() - self.token_adapter_status_time
            )
        if age is None or age > 0.5:
            return False, f"Token adapter status is stale: {age}"
        if status.get("ready") is not True:
            return False, f"Token adapter input is not ready: {status}"
        return True, "Token adapter input ready"

    def localization_ready_for_operator(self) -> tuple[bool, str]:
        with self.lock:
            status = dict(self.status)
            pose_age = (
                None
                if not self.accepted_pose_time
                else time.monotonic() - self.accepted_pose_time
            )
        if getattr(self, "require_source_timing", False):
            from g1_source_timing import sample_is_fresh
            stamp = getattr(self, "accepted_pose_stamp", None)
            if stamp is None or not sample_is_fresh(status.get("source_timing", {}), stamp * 1e-9, time.monotonic()):
                return False, "source acquisition time or validated timing report is stale"
        if status.get("initialized") is not True:
            return False, "localization is not committed"
        if status.get("failed_gates"):
            return False, f"localization gates failed: {status.get('failed_gates')}"
        freshness = float(getattr(
            self.args, "localization_input_freshness_sec", 0.50
        ))
        if pose_age is None or pose_age > freshness:
            return False, f"accepted pose is stale: {pose_age}"
        for key in ("odom_input_age_sec", "cloud_input_age_sec"):
            value = status.get(key)
            if value is None or float(value) > freshness:
                return False, f"{key} is stale: {value}"
        return True, "localization committed and fresh"

    @staticmethod
    def transient_input_stale_reason(reason: str) -> bool:
        return bool(
            reason.startswith("cloud_input_age_sec is stale:")
            or reason.startswith("odom_input_age_sec is stale:")
            or reason.startswith("accepted pose is stale:")
            or reason == "localization gates failed: ['sensor_fresh']"
        )

    def localization_ready_for_interlock(
        self,
    ) -> tuple[bool, str, bool]:
        """Debounce only brief pre-dispatch input-age spikes.

        A goal in flight never receives this grace. Non-fresh pose, failed
        localization gates, confidence loss and any sustained input outage
        remain fail-closed.
        """

        ready, reason = self.localization_ready_for_operator()
        now = time.monotonic()
        with self.lock:
            approved_or_armed = bool(
                self.localization_approved or self.navigation_armed
            )
            goal_in_flight = self.goal_in_flight
            grace_sec = float(
                getattr(self.args, "pre_dispatch_input_stale_grace_sec", 1.0)
            )
            stale_since = float(
                getattr(
                    self, "pre_dispatch_input_stale_since_monotonic", 0.0
                )
            )
            eligible = bool(
                not ready
                and approved_or_armed
                and not goal_in_flight
                and grace_sec > 0.0
                and self.transient_input_stale_reason(reason)
            )
            if ready:
                self.pre_dispatch_input_stale_since_monotonic = 0.0
                self.pre_dispatch_input_stale_reason = ""
                self.pre_dispatch_input_stale_grace_active = False
                return True, reason, False
            if not eligible:
                self.pre_dispatch_input_stale_since_monotonic = 0.0
                self.pre_dispatch_input_stale_reason = reason
                self.pre_dispatch_input_stale_grace_active = False
                return False, reason, False
            if not stale_since:
                self.pre_dispatch_input_stale_since_monotonic = now
            elapsed = now - self.pre_dispatch_input_stale_since_monotonic
            self.pre_dispatch_input_stale_reason = reason
            self.pre_dispatch_input_stale_grace_active = elapsed <= grace_sec
            if self.pre_dispatch_input_stale_grace_active:
                return (
                    True,
                    f"transient pre-dispatch input staleness in grace "
                    f"({elapsed:.3f}/{grace_sec:.3f}s): {reason}",
                    True,
                )
            return False, reason, False

    def begin_localization_recovery(self, reason: str) -> bool:
        if not getattr(self, "auto_relocalization_recovery", False):
            return False
        with self.lock:
            if self.interrupted_navigation_task is None:
                if self.shadow_goal is None or self.shadow_plan is None:
                    return False
                self.interrupted_navigation_task = {
                    "goal_xyt": list(self.shadow_goal),
                    "plan": dict(self.shadow_plan),
                    "queue_index": self.shadow_plan.get(
                        "reviewed_queue_index"
                    ),
                    "reviewed_object_id": self.shadow_plan.get(
                        "reviewed_object_id"
                    ),
                    "interrupted_wall_time": time.time(),
                    "reason": reason,
                }
                self.recovery_seed_pose = self.accepted_pose
                self.recovery_attempts = 0
                self.recovery_started_monotonic = time.monotonic()
                self.recovery_last_attempt_monotonic = 0.0
                self.recovery_history.append(
                    {
                        "event": "navigation_paused_for_relocalization",
                        "wall_time": time.time(),
                        "reason": reason,
                        "goal_xyt": list(self.shadow_goal),
                        "reviewed_object_id": self.shadow_plan.get(
                            "reviewed_object_id"
                        ),
                    }
                )
            self.recovery_state = "waiting_for_fresh_inputs"
            self.recovery_reason = reason
            self.recovery_ready_since_monotonic = 0.0
            self.navigation_task_state = "relocalizing"
            if (self.shadow_plan or {}).get("reviewed_queue"):
                self.reviewed_queue_state = "relocalizing"
        return True

    def publish_recovery_initial_pose(
        self, pose: tuple[float, float, float]
    ) -> None:
        message = PoseWithCovarianceStamped()
        message.header.frame_id = self.map["frame_id"]
        message.header.stamp = self.get_clock().now().to_msg()
        message.pose.pose.position.x = float(pose[0])
        message.pose.pose.position.y = float(pose[1])
        message.pose.pose.orientation.z = math.sin(float(pose[2]) / 2.0)
        message.pose.pose.orientation.w = math.cos(float(pose[2]) / 2.0)
        message.pose.covariance[0] = 0.50**2
        message.pose.covariance[7] = 0.50**2
        message.pose.covariance[35] = math.radians(25.0) ** 2
        for _ in range(3):
            self.initial_pose_pub.publish(message)

    def advance_localization_recovery(self, localization_ok: bool) -> None:
        if not getattr(self, "auto_relocalization_recovery", False):
            return
        now = time.monotonic()
        with self.lock:
            task = self.interrupted_navigation_task
            state = self.recovery_state
            status = dict(self.status)
            seed = self.recovery_seed_pose
            attempts = self.recovery_attempts
            started = self.recovery_started_monotonic
            last_attempt = self.recovery_last_attempt_monotonic
            ready_since = self.recovery_ready_since_monotonic
        if task is None or state in {"idle", "disabled"}:
            return
        if state == "recovered_review_required":
            return
        if localization_ok:
            if ready_since <= 0.0:
                with self.lock:
                    self.recovery_ready_since_monotonic = now
                    self.recovery_state = "verifying_recovered_localization"
                return
            if now - ready_since >= self.args.recovery_stable_sec:
                with self.lock:
                    self.recovery_state = "recovered_review_required"
                    self.navigation_task_state = (
                        "relocalization_recovered_review_required"
                    )
                    self.reviewed_queue_state = "recovered_review_required"
                    self.recovery_history.append(
                        {
                            "event": "relocalization_recovered",
                            "wall_time": time.time(),
                            "attempts": self.recovery_attempts,
                            "operator_review_required": True,
                        }
                    )
                return
            return
        with self.lock:
            self.recovery_ready_since_monotonic = 0.0
        sensor_fresh = True
        freshness = float(getattr(
            self.args, "localization_input_freshness_sec", 0.50
        ))
        for key in ("odom_input_age_sec", "cloud_input_age_sec"):
            value = status.get(key)
            if value is None or float(value) > freshness:
                sensor_fresh = False
        if not sensor_fresh:
            with self.lock:
                self.recovery_state = "waiting_for_fresh_inputs"
            return
        if seed is None:
            with self.lock:
                self.recovery_state = "manual_relocalization_required"
                self.navigation_task_state = "manual_relocalization_required"
                self.recovery_reason = "no last-good fixed-map pose is available"
            return
        if attempts >= self.args.recovery_maximum_attempts:
            with self.lock:
                self.recovery_state = "manual_relocalization_required"
                self.navigation_task_state = "manual_relocalization_required"
            return
        if now - started < self.args.recovery_seed_delay_sec:
            return
        if last_attempt and now - last_attempt < self.args.recovery_retry_sec:
            return
        self.publish_recovery_initial_pose(seed)
        with self.lock:
            self.recovery_attempts += 1
            self.recovery_last_attempt_monotonic = now
            self.recovery_state = "automatic_relocalizing"
            self.navigation_task_state = "relocalizing"
            self.recovery_history.append(
                {
                    "event": "automatic_relocalization_seed_published",
                    "wall_time": time.time(),
                    "attempt": self.recovery_attempts,
                    "seed_xyt": list(seed),
                    "motion_command_published": False,
                }
            )

    def restore_interrupted_navigation_after_review(self) -> dict[str, Any]:
        with self.lock:
            task = (
                None
                if self.interrupted_navigation_task is None
                else dict(self.interrupted_navigation_task)
            )
            recovery_state = self.recovery_state
        if task is None:
            raise ValueError("there is no interrupted navigation task")
        if recovery_state != "recovered_review_required":
            raise ValueError(
                "recovered localization has not completed its stable review gate"
            )
        previous_plan = dict(task.get("plan") or {})
        if previous_plan.get("map_sha256") != self.map["pgm_sha256"]:
            raise ValueError("interrupted task is bound to another map")
        if previous_plan.get("reviewed_queue"):
            index = int(task.get("queue_index"))
            plan = self.plan_reviewed_queue_goal(index)
        else:
            goal = tuple(float(value) for value in task["goal_xyt"])
            preserved_metadata = {
                key: value
                for key, value in previous_plan.items()
                if key.startswith("agent_")
                or key in {"motion_mode", "inspection_required"}
            }
            plan = self._plan_world_goal(
                goal,
                require_final_orientation=bool(
                    previous_plan.get("final_orientation_required")
                ),
                metadata={
                    **preserved_metadata,
                    "recovered_interrupted_goal": True,
                },
            )
        with self.lock:
            self.interrupted_navigation_task = None
            self.recovery_state = "idle"
            self.recovery_reason = ""
            self.recovery_seed_pose = None
            self.recovery_ready_since_monotonic = 0.0
            self.navigation_armed = False
            self.navigation_task_state = "previewed"
            self.recovery_history.append(
                {
                    "event": "interrupted_goal_restored_after_operator_review",
                    "wall_time": time.time(),
                    "fresh_arm_required": True,
                    "goal_xyt": list(plan["goal_xyt"]),
                }
            )
        return plan

    def publish_operator_interlock(self) -> None:
        if not self.args.operator_control:
            return
        (
            localization_ok,
            localization_reason,
            _pre_dispatch_grace,
        ) = self.localization_ready_for_interlock()
        token_ready, token_reason = self.token_adapter_ready()
        inspection_locked, inspection_reason = self.inspection_motion_lock()
        cancel = False
        cancel_reason = ""
        now = time.monotonic()
        with self.lock:
            token_fault = self.token_adapter_status.get("external_fault")
            if not localization_ok and (
                self.localization_approved or self.navigation_armed
            ):
                stale_before_dispatch = bool(
                    not self.goal_in_flight
                    and self.transient_input_stale_reason(
                        localization_reason
                    )
                )
                if stale_before_dispatch:
                    # Human approval records acceptance of the map alignment,
                    # not a promise that every sensor packet arrives on time.
                    # Preserve that approval through a pre-dispatch dropout,
                    # but remove Arm and assert the software stop. A queued
                    # Agent transaction will re-Arm automatically after fresh
                    # input returns.
                    was_armed = self.navigation_armed
                    self.navigation_armed = False
                    self.goal_in_flight = False
                    self.navigation_task_state = (
                        "waiting_localization_input_recovery"
                    )
                    cancel_reason = (
                        "pre-dispatch localization input unavailable; "
                        "operator approval retained: " + localization_reason
                    )
                    self.navigation_abort_reason = cancel_reason
                    cancel = bool(was_armed)
                else:
                    recovery_started = bool(
                        self.goal_in_flight
                        and self.begin_localization_recovery(
                            localization_reason
                        )
                    )
                    self.localization_approved = False
                    self.navigation_armed = False
                    cancel = True
                    self.navigation_task_state = (
                        "relocalizing" if recovery_started else "blocked"
                    )
                    self.goal_in_flight = False
                    cancel_reason = (
                        "localization input became invalid: "
                        + localization_reason
                    )
                    self.navigation_abort_reason = cancel_reason
            elif token_fault and self.navigation_armed:
                # A feedback dropout is a transaction boundary: stop and make
                # the operator explicitly Arm again after recovery.
                self.navigation_armed = False
                self.goal_in_flight = False
                self.navigation_task_state = "blocked"
                cancel = True
                cancel_reason = f"Token adapter fault: {token_fault}"
                self.navigation_abort_reason = cancel_reason
            elif self.goal_in_flight and not token_ready:
                # Execute waits for a ready Token input before dispatch. Any
                # later command/odom/status loss is therefore a hard runtime
                # fault, not a reason to wait for the no-progress watchdog.
                self.navigation_armed = False
                self.goal_in_flight = False
                self.navigation_task_state = "aborted"
                cancel = True
                cancel_reason = token_reason
                self.navigation_abort_reason = cancel_reason
            elif inspection_locked and self.navigation_armed:
                self.navigation_armed = False
                self.goal_in_flight = False
                self.navigation_task_state = "inspection_hold"
                cancel = True
                cancel_reason = inspection_reason
                self.navigation_abort_reason = cancel_reason
            elif (
                self.goal_in_flight
                and now - self.goal_dispatched_monotonic >= 0.75
                and not self.gateway_ready
            ):
                cancel_reason = str(
                    self.gateway_status.get("reason")
                    or self.gateway_status.get("last_rejection")
                    or "navigation gateway became not ready"
                )
                self.navigation_armed = False
                self.goal_in_flight = False
                gateway_localization_lost = (
                    self.gateway_status.get("localization_valid") is False
                )
                recovery_started = bool(
                    gateway_localization_lost
                    and self.begin_localization_recovery(cancel_reason)
                )
                if recovery_started:
                    self.localization_approved = False
                self.navigation_task_state = (
                    "relocalizing" if recovery_started else "aborted"
                )
                self.navigation_abort_reason = cancel_reason
                cancel = True
            elif (
                self.goal_in_flight
                and now - self.goal_dispatched_monotonic
                >= self.args.goal_timeout_sec
            ):
                cancel_reason = (
                    f"goal timeout after {self.args.goal_timeout_sec:.1f}s; "
                    f"current distance={self.goal_current_distance_m}m"
                )
                self.navigation_armed = False
                self.goal_in_flight = False
                self.navigation_task_state = "timed_out"
                self.navigation_abort_reason = cancel_reason
                cancel = True
            elif (
                self.goal_in_flight
                and self.goal_last_progress_time > 0.0
                and not (
                    self.goal_best_distance_m is not None
                    and self.goal_current_distance_m is not None
                    and self.goal_best_distance_m
                    <= float(getattr(
                        self.args,
                        "terminal_adjustment_radius_m",
                        0.40,
                    ))
                    and self.goal_current_distance_m
                    <= 2.0 * float(getattr(
                        self.args,
                        "terminal_adjustment_radius_m",
                        0.40,
                    ))
                )
                and now - self.goal_last_progress_time
                >= (
                    float(getattr(
                        self.args, "lateral_no_progress_timeout_sec", 45.0
                    ))
                    if (getattr(self, "shadow_plan", None) or {}).get("motion_mode")
                    == "lateral_path_aligned"
                    else self.args.no_progress_timeout_sec
                )
            ):
                active_no_progress_timeout = (
                    float(getattr(
                        self.args, "lateral_no_progress_timeout_sec", 45.0
                    ))
                    if (getattr(self, "shadow_plan", None) or {}).get("motion_mode")
                    == "lateral_path_aligned"
                    else self.args.no_progress_timeout_sec
                )
                cancel_reason = (
                    f"no progress for {active_no_progress_timeout:.1f}s; "
                    f"navigation_state={self.navigation_state}, "
                    f"current distance={self.goal_current_distance_m}m, "
                    f"best distance={self.goal_best_distance_m}m, "
                    f"heading_error_deg="
                    f"{None if getattr(self, 'goal_current_heading_error_rad', None) is None else math.degrees(self.goal_current_heading_error_rad)}"
                )
                self.navigation_armed = False
                self.goal_in_flight = False
                self.navigation_task_state = "stalled"
                self.navigation_abort_reason = cancel_reason
                cancel = True
            elif (
                self.goal_in_flight
                and self.goal_last_progress_time > 0.0
                and self.goal_best_distance_m is not None
                and self.goal_current_distance_m is not None
                and self.goal_best_distance_m
                <= float(getattr(
                    self.args, "terminal_adjustment_radius_m", 0.40
                ))
                and self.goal_current_distance_m
                <= 2.0 * float(getattr(
                    self.args, "terminal_adjustment_radius_m", 0.40
                ))
                and now - self.goal_last_progress_time
                >= float(getattr(
                    self.args,
                    "terminal_adjustment_no_progress_timeout_sec",
                    35.0,
                ))
            ):
                timeout = float(getattr(
                    self.args,
                    "terminal_adjustment_no_progress_timeout_sec",
                    35.0,
                ))
                cancel_reason = (
                    f"terminal pose adjustment made no progress for "
                    f"{timeout:.1f}s; navigation_state={self.navigation_state}, "
                    f"current distance={self.goal_current_distance_m}m, "
                    f"best distance={self.goal_best_distance_m}m"
                )
                self.navigation_armed = False
                self.goal_in_flight = False
                self.navigation_task_state = "terminal_adjustment_stalled"
                self.navigation_abort_reason = cancel_reason
                cancel = True
            enable = bool(
                localization_ok
                and self.localization_approved
                and self.navigation_armed
                and not token_fault
                and not inspection_locked
            )
        self.operator_enable_pub.publish(Bool(data=enable))
        self.emergency_stop_pub.publish(Bool(data=not enable))
        if cancel:
            self.cancel_pub.publish(Bool(data=True))
            if cancel_reason:
                self.get_logger().error(
                    f"Navigation transaction stopped: {cancel_reason}"
                )
        self.advance_localization_recovery(localization_ok)
        self.advance_vla_handoff()
        self.advance_automatic_relay_transition()

    def approve_localization(self) -> dict[str, Any]:
        if not self.args.operator_control:
            raise ValueError("operator control is disabled")
        ok, reason = self.localization_ready_for_operator()
        if not ok:
            raise ValueError(reason)
        with self.lock:
            self.localization_approved = True
            self.navigation_armed = False
        result: dict[str, Any] = {
            "localization_approved": True,
            "navigation_armed": False,
        }
        with self.lock:
            recovery_pending = self.interrupted_navigation_task is not None
        if recovery_pending:
            try:
                result["recovered_interrupted_goal"] = (
                    self.restore_interrupted_navigation_after_review()
                )
            except Exception:
                with self.lock:
                    self.localization_approved = False
                raise
        elif getattr(self.args, "enable_reviewed_queue", False):
            result["reviewed_queue"] = self.prepare_reviewed_queue()
        return result

    def arm_navigation(self) -> dict[str, Any]:
        if not self.args.operator_control:
            raise ValueError("operator control is disabled")
        ok, reason = self.localization_ready_for_operator()
        if not ok:
            raise ValueError(reason)
        inspection_locked, inspection_reason = self.inspection_motion_lock()
        if inspection_locked:
            raise ValueError(f"inspection navigation hold: {inspection_reason}")
        with self.lock:
            if not self.localization_approved:
                raise ValueError("approve localization before arming navigation")
            self.navigation_armed = True
            self.navigation_task_state = (
                "armed" if self.shadow_plan is None else "previewed"
            )
            if (self.shadow_plan or {}).get("reviewed_queue"):
                self.reviewed_queue_state = "armed"
        return {"navigation_armed": True, "gateway_ready": self.gateway_ready}

    def lock_navigation(self, *, preserve_recovery: bool = False) -> dict[str, Any]:
        self.cancel_automatic_relay_transition()
        with self.lock:
            if getattr(self, "vla_handoff_state", "disabled") in {
                "waiting_nav_done_subscriber",
                "waiting_grasp_done",
                "grasp_done_received",
            }:
                self.vla_handoff_state = "cancelled_by_operator"
                self.vla_failure_reason = (
                    "operator lock cancelled the active VLA handoff; "
                    "late grasp_done will be ignored"
                )
            was_in_flight = self.goal_in_flight
            self.localization_approved = False
            self.navigation_armed = False
            self.goal_in_flight = False
            self.navigation_task_state = "cancelled" if was_in_flight else "locked"
            self.navigation_abort_reason = (
                "cancelled by operator" if was_in_flight else ""
            )
            self.reviewed_queue_state = (
                "waiting_localization"
                if getattr(self.args, "enable_reviewed_queue", False)
                else "disabled"
            )
            if not preserve_recovery:
                self.interrupted_navigation_task = None
                self.recovery_state = (
                    "idle" if self.auto_relocalization_recovery else "disabled"
                )
                self.recovery_reason = ""
                self.recovery_seed_pose = None
                self.recovery_ready_since_monotonic = 0.0
        if self.cancel_pub is not None:
            self.cancel_pub.publish(Bool(data=True))
        if self.operator_enable_pub is not None:
            self.operator_enable_pub.publish(Bool(data=False))
        if self.emergency_stop_pub is not None:
            self.emergency_stop_pub.publish(Bool(data=True))
        motion_mode_pub = getattr(self, "navigation_motion_mode_pub", None)
        if motion_mode_pub is not None:
            motion_mode_pub.publish(String(data="forward_path"))
        return {"localization_approved": False, "navigation_armed": False}

    def fail_execute_before_dispatch(self, reason: str) -> None:
        """Fail closed when an armed Execute cannot safely publish its goal."""

        with self.lock:
            self.navigation_armed = False
            self.goal_in_flight = False
            self.navigation_task_state = "ready_timeout"
            self.navigation_abort_reason = reason
            if (self.shadow_plan or {}).get("reviewed_queue"):
                self.reviewed_queue_state = "blocked"
        if self.cancel_pub is not None:
            self.cancel_pub.publish(Bool(data=True))
        if self.operator_enable_pub is not None:
            self.operator_enable_pub.publish(Bool(data=False))
        if self.emergency_stop_pub is not None:
            self.emergency_stop_pub.publish(Bool(data=True))
        motion_mode_pub = getattr(self, "navigation_motion_mode_pub", None)
        if motion_mode_pub is not None:
            motion_mode_pub.publish(String(data="forward_path"))

    def execute_shadow_goal(self) -> dict[str, Any]:
        if not self.args.operator_control:
            raise ValueError("operator control is disabled")
        ok, reason = self.localization_ready_for_operator()
        if not ok:
            self.fail_execute_before_dispatch(reason)
            raise ValueError(reason)
        inspection_locked, inspection_reason = self.inspection_motion_lock()
        if inspection_locked:
            self.fail_execute_before_dispatch(inspection_reason)
            raise ValueError(f"inspection navigation hold: {inspection_reason}")
        with self.lock:
            if not self.localization_approved or not self.navigation_armed:
                raise ValueError("localization approval and navigation arm are required")
            plan = dict(self.shadow_plan or {})
            goal = self.shadow_goal
        gateway_wait_sec = float(
            getattr(self.args, "gateway_ready_wait_sec", 5.0)
        )
        deadline = time.monotonic() + gateway_wait_sec
        last_wait_reason = "navigation gateway is not ready"
        while time.monotonic() < deadline:
            localization_ok, localization_reason = (
                self.localization_ready_for_operator()
            )
            if not localization_ok:
                self.fail_execute_before_dispatch(localization_reason)
                raise ValueError(localization_reason)
            token_ready, token_reason = self.token_adapter_ready()
            with self.lock:
                still_armed = bool(
                    self.localization_approved and self.navigation_armed
                )
                gateway_ready = self.gateway_ready
                gateway_status = getattr(self, "gateway_status", {})
                gateway_reason = str(
                    gateway_status.get("reason")
                    or gateway_status.get("last_rejection")
                    or ""
                )
            if not still_armed:
                self.fail_execute_before_dispatch(
                    "navigation was disarmed while waiting for gateway"
                )
                raise ValueError("navigation was disarmed while waiting for gateway")
            inspection_locked, inspection_reason = self.inspection_motion_lock()
            if inspection_locked:
                self.fail_execute_before_dispatch(inspection_reason)
                raise ValueError(
                    f"inspection navigation hold: {inspection_reason}"
                )
            if gateway_ready and token_ready:
                break
            last_wait_reason = gateway_reason or token_reason
            time.sleep(0.05)
        else:
            failure = (
                "navigation gateway/token did not become ready within "
                f"{gateway_wait_sec:.1f}s: {last_wait_reason}"
            )
            self.fail_execute_before_dispatch(failure)
            raise ValueError(failure)
        if not plan.get("localization_committed") or goal is None:
            self.fail_execute_before_dispatch(
                "select and preview a committed-localization goal first"
            )
            raise ValueError("select and preview a committed-localization goal first")
        if plan.get("map_sha256") != self.map["pgm_sha256"]:
            self.fail_execute_before_dispatch(
                "preview goal is bound to a different map"
            )
            raise ValueError("preview goal is bound to a different map")
        message = PoseStamped()
        message.header.frame_id = self.map["frame_id"]
        message.header.stamp = self.get_clock().now().to_msg()
        message.pose.position.x = float(goal[0])
        message.pose.position.y = float(goal[1])
        orientation_required = bool(plan.get("final_orientation_required"))
        if orientation_required:
            message.pose.orientation.z = math.sin(float(goal[2]) / 2.0)
            message.pose.orientation.w = math.cos(float(goal[2]) / 2.0)
        else:
            # An ordinary map click is a position target. Leave orientation
            # unset so it cannot accidentally request a terminal Token turn.
            message.pose.orientation.x = 0.0
            message.pose.orientation.y = 0.0
            message.pose.orientation.z = 0.0
            message.pose.orientation.w = 0.0
        plan["dispatch_allowed"] = True
        plan["motion_command_published"] = False
        plan["dispatched_wall_time"] = time.time()
        now = time.monotonic()
        with self.lock:
            self.shadow_plan = plan
            self.goal_in_flight = True
            self.goal_reached = False
            self.goal_position_reached = False
            self.goal_reached_wall_time = None
            self.goal_final_yaw_error_deg = None
            self.goal_dispatched_monotonic = now
            self.goal_last_progress_time = now
            self.goal_best_heading_error_rad = None
            self.goal_current_heading_error_rad = None
            self.goal_progress_navigation_state = ""
            if self.accepted_pose is None:
                self.goal_best_distance_m = None
                self.goal_current_distance_m = None
            else:
                initial_distance = math.hypot(
                    goal[0] - self.accepted_pose[0],
                    goal[1] - self.accepted_pose[1],
                )
                self.goal_best_distance_m = initial_distance
                self.goal_current_distance_m = initial_distance
            self.navigation_abort_reason = ""
            self.navigation_task_state = "navigating"
            if plan.get("reviewed_queue"):
                self.reviewed_queue_state = "navigating"
        motion_mode = str(plan.get("motion_mode") or "forward_path")
        target_id = str(
            plan.get("reviewed_object_id")
            or plan.get("agent_target_id")
            or ""
        )
        arrival_profile = (
            "precision_table2" if target_id == "table_2" else "default"
        )
        plan["arrival_profile"] = arrival_profile
        arrival_profile_pub = getattr(
            self, "navigation_arrival_profile_pub", None
        )
        if arrival_profile_pub is not None:
            for _ in range(3):
                arrival_profile_pub.publish(String(data=arrival_profile))
        motion_mode_pub = getattr(self, "navigation_motion_mode_pub", None)
        if motion_mode_pub is not None:
            for _ in range(3):
                motion_mode_pub.publish(String(data=motion_mode))
        # Mark the transaction in flight before publishing. This also handles
        # a valid zero-distance goal whose reached acknowledgement can return
        # immediately through the local ROS graph.
        self.operator_goal_pub.publish(message)
        return {
            "goal_dispatched": True,
            "goal_xyt": list(goal),
            "path_length_m": plan.get("path_length_m"),
        }

    def world_to_pixel(self, x: float, y: float, scale: int) -> tuple[int, int]:
        ox, oy, yaw = self.map["origin"]
        dx, dy = x - ox, y - oy
        local_x = math.cos(yaw) * dx + math.sin(yaw) * dy
        local_y = -math.sin(yaw) * dx + math.cos(yaw) * dy
        column = local_x / self.map["resolution"]
        row_from_bottom = local_y / self.map["resolution"]
        return (
            int(round(column * scale)),
            int(round((self.map["height"] - 1 - row_from_bottom) * scale)),
        )

    def pixel_to_world(
        self, x: float, y: float, *, scale: int = 3, header_height: int = 210
    ) -> tuple[float, float]:
        map_y = float(y) - header_height
        local_x = float(x) / scale * self.map["resolution"]
        local_y = (
            self.map["height"] - 1 - map_y / scale
        ) * self.map["resolution"]
        ox, oy, yaw = self.map["origin"]
        return (
            ox + math.cos(yaw) * local_x - math.sin(yaw) * local_y,
            oy + math.sin(yaw) * local_x + math.cos(yaw) * local_y,
        )

    def publish_initial_pose_from_pixels(
        self, position: list[float], direction: list[float]
    ) -> dict[str, float]:
        if self.args.operator_control:
            self.lock_navigation(preserve_recovery=True)
        if len(position) != 2 or len(direction) != 2:
            raise ValueError("position and direction must be image x/y pairs")
        if math.hypot(
            float(direction[0]) - float(position[0]),
            float(direction[1]) - float(position[1]),
        ) < 10.0:
            raise ValueError("direction click is too close to position click")
        x, y = self.pixel_to_world(float(position[0]), float(position[1]))
        tx, ty = self.pixel_to_world(float(direction[0]), float(direction[1]))
        yaw = math.atan2(ty - y, tx - x)
        message = PoseWithCovarianceStamped()
        message.header.frame_id = self.map["frame_id"]
        message.header.stamp = self.get_clock().now().to_msg()
        message.pose.pose.position.x = x
        message.pose.pose.position.y = y
        message.pose.pose.orientation.z = math.sin(yaw / 2.0)
        message.pose.pose.orientation.w = math.cos(yaw / 2.0)
        message.pose.covariance[0] = 1.0
        message.pose.covariance[7] = 1.0
        message.pose.covariance[35] = math.radians(45.0) ** 2
        for _ in range(3):
            self.initial_pose_pub.publish(message)
        return {"x": x, "y": y, "yaw_deg": math.degrees(yaw)}

    def publish_pose_facing_support_from_pixel(
        self, position: list[float]
    ) -> dict[str, float]:
        if len(position) != 2:
            raise ValueError("position must be an image x/y pair")
        x, y = self.pixel_to_world(float(position[0]), float(position[1]))
        support_x, support_y = self.review["center"]
        yaw = math.atan2(support_y - y, support_x - x)
        message = PoseWithCovarianceStamped()
        message.header.frame_id = self.map["frame_id"]
        message.header.stamp = self.get_clock().now().to_msg()
        message.pose.pose.position.x = x
        message.pose.pose.position.y = y
        message.pose.pose.orientation.z = math.sin(yaw / 2.0)
        message.pose.pose.orientation.w = math.cos(yaw / 2.0)
        message.pose.covariance[0] = 1.0
        message.pose.covariance[7] = 1.0
        message.pose.covariance[35] = math.radians(45.0) ** 2
        for _ in range(3):
            self.initial_pose_pub.publish(message)
        return {"x": x, "y": y, "yaw_deg": math.degrees(yaw)}

    def world_to_cell(self, x: float, y: float) -> tuple[int, int] | None:
        ox, oy, yaw = self.map["origin"]
        dx, dy = x - ox, y - oy
        local_x = math.cos(yaw) * dx + math.sin(yaw) * dy
        local_y = -math.sin(yaw) * dx + math.cos(yaw) * dy
        column = int(math.floor(local_x / self.map["resolution"]))
        row = int(math.floor(local_y / self.map["resolution"]))
        if not (0 <= row < self.map["height"] and 0 <= column < self.map["width"]):
            return None
        return row, column

    def cell_to_world(self, row: int, column: int) -> tuple[float, float]:
        local_x = (column + 0.5) * self.map["resolution"]
        local_y = (row + 0.5) * self.map["resolution"]
        ox, oy, yaw = self.map["origin"]
        return (
            ox + math.cos(yaw) * local_x - math.sin(yaw) * local_y,
            oy + math.sin(yaw) * local_x + math.cos(yaw) * local_y,
        )

    def safe_mask(self) -> np.ndarray:
        cells = np.asarray(self.map["cells"])
        known_free = cells == 0
        radius_cells = max(
            1,
            int(math.ceil(self.args.robot_radius_m / self.map["resolution"])),
        )
        clearance = cv2.distanceTransform(
            known_free.astype(np.uint8), cv2.DIST_L2, 5
        )
        return known_free & (clearance >= float(radius_cells))

    def shortest_path(
        self, safe: np.ndarray, start: tuple[int, int], goal: tuple[int, int]
    ) -> tuple[list[tuple[int, int]], float] | None:
        height, width = safe.shape
        known_free = np.asarray(self.map["cells"]) == 0
        clearance_m = cv2.distanceTransform(
            known_free.astype(np.uint8), cv2.DIST_L2, 5
        ) * float(self.map["resolution"])
        preferred_clearance_m = float(
            getattr(self.args, "clearance_cost_radius_m", 0.50)
        )
        clearance_weight = float(
            getattr(self.args, "clearance_cost_weight", 6.0)
        )
        queue: list[tuple[float, float, int, int]] = []
        heapq.heappush(queue, (0.0, 0.0, start[0], start[1]))
        cost = {start: 0.0}
        parent: dict[tuple[int, int], tuple[int, int]] = {}
        while queue:
            _, current_cost, row, column = heapq.heappop(queue)
            current = (row, column)
            if current_cost != cost.get(current):
                continue
            if current == goal:
                path = [goal]
                while path[-1] != start:
                    path.append(parent[path[-1]])
                path.reverse()
                return path, current_cost
            for dr, dc in (
                (-1, 0), (1, 0), (0, -1), (0, 1),
                (-1, -1), (-1, 1), (1, -1), (1, 1),
            ):
                nr, nc = row + dr, column + dc
                if not (0 <= nr < height and 0 <= nc < width and safe[nr, nc]):
                    continue
                # Never cut diagonally through the corner of two obstacles.
                if dr and dc and (not safe[row + dr, column] or not safe[row, column + dc]):
                    continue
                step = math.sqrt(2.0) if dr and dc else 1.0
                proximity = (
                    max(
                        0.0,
                        (preferred_clearance_m - float(clearance_m[nr, nc]))
                        / preferred_clearance_m,
                    )
                    if preferred_clearance_m > 0.0
                    else 0.0
                )
                clearance_cost = 1.0 + clearance_weight * proximity * proximity
                new_cost = current_cost + step * clearance_cost
                neighbor = (nr, nc)
                if new_cost >= cost.get(neighbor, float("inf")):
                    continue
                cost[neighbor] = new_cost
                parent[neighbor] = current
                heuristic = math.hypot(goal[0] - nr, goal[1] - nc)
                heapq.heappush(queue, (new_cost + heuristic, new_cost, nr, nc))
        return None

    def _plan_world_goal(
        self,
        goal_xyt: tuple[float, float, float],
        *,
        require_final_orientation: bool,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            status = dict(self.status)
            robot = self.accepted_pose
        if status.get("initialized") is not True or robot is None:
            raise ValueError("committed localization is required for reviewed queue")
        start = self.world_to_cell(robot[0], robot[1])
        goal = self.world_to_cell(goal_xyt[0], goal_xyt[1])
        if start is None or goal is None:
            raise ValueError("robot or reviewed goal is outside the fixed map")
        safe = self.safe_mask()
        if not safe[start]:
            raise ValueError("localization pose is not in inflated known-free space")
        if not safe[goal]:
            raise ValueError("reviewed goal is not in inflated known-free space")
        result = self.shortest_path(safe, start, goal)
        if result is None:
            raise ValueError("no route exists to reviewed goal")
        path_cells, length_cells = result
        path_world = [self.cell_to_world(row, column) for row, column in path_cells]
        plan = {
            "schema_version": "dream/g1-fixed-map-shadow-goal/v2",
            "created_wall_time": time.time(),
            "map_sha256": self.map["pgm_sha256"],
            "pose_source": "accepted_localization",
            "localization_committed": True,
            "robot_xyt": list(robot),
            "goal_xyt": list(goal_xyt),
            "path_length_m": float(length_cells * self.map["resolution"]),
            "path_cell_count": len(path_cells),
            "known_free_inflated_route": True,
            "diagonal_corner_cutting_allowed": False,
            "clearance_cost_radius_m": float(
                getattr(self.args, "clearance_cost_radius_m", 0.50)
            ),
            "clearance_cost_weight": float(
                getattr(self.args, "clearance_cost_weight", 6.0)
            ),
            "dispatch_allowed": False,
            "motion_command_published": False,
            "final_orientation_required": bool(require_final_orientation),
            "goal_mode": (
                "inspection_pose" if require_final_orientation else "position_only"
            ),
            **dict(metadata or {}),
        }
        with self.lock:
            self.shadow_goal = goal_xyt
            self.shadow_path = path_world
            self.shadow_plan = plan
            self.goal_reached = False
            self.goal_position_reached = False
            self.goal_reached_wall_time = None
            self.goal_final_yaw_error_deg = None
            self.navigation_abort_reason = ""
            self.navigation_task_state = "previewed"
        temporary = self.output_dir / "shadow_navigation_plan_latest.json.tmp"
        temporary.write_text(
            json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(
            temporary, self.output_dir / "shadow_navigation_plan_latest.json"
        )
        return plan

    def plan_reviewed_queue_goal(self, index: int) -> dict[str, Any]:
        if not 0 <= index < len(self.reviewed_queue):
            raise ValueError("reviewed queue index is out of range")
        task = self.reviewed_queue[index]
        plan = self._plan_world_goal(
            task["goal_xyt"],
            # Relay points are corridor waypoints, not inspection poses. Their
            # recorded yaw remains useful for display/audit but must never
            # make the real robot spin in place at a narrow doorway.
            require_final_orientation=bool(
                task.get("final_orientation_required", False)
            ),
            metadata={
                "reviewed_queue": True,
                "reviewed_queue_index": index,
                "reviewed_queue_count": len(self.reviewed_queue),
                "reviewed_object_id": task["object_id"],
                "viewpoint_id": task["viewpoint_id"],
                "reviewed_task_type": task.get(
                    "task_type", "inspection"
                ),
                "inspection_required": bool(
                    task.get("inspection_required", True)
                ),
                "motion_mode": str(
                    task.get("motion_mode") or "forward_path"
                ),
            },
        )
        with self.lock:
            self.reviewed_queue_index = index
            self.reviewed_queue_state = "previewed"
        return plan

    def prepare_reviewed_queue(self) -> dict[str, Any]:
        if not self.args.enable_reviewed_queue:
            raise ValueError("reviewed queue is disabled")
        ok, reason = self.localization_ready_for_operator()
        if not ok:
            raise ValueError(reason)
        inspection_locked, inspection_reason = self.inspection_motion_lock()
        if inspection_locked:
            raise ValueError(f"inspection navigation hold: {inspection_reason}")
        with self.lock:
            if not self.localization_approved:
                raise ValueError("approve localization before loading reviewed queue")
        minimum_completed_prefix = 0
        if self.reviewed_queue_start_at:
            minimum_completed_prefix = next(
                index
                for index, item in enumerate(self.reviewed_queue)
                if item["object_id"] == self.reviewed_queue_start_at
            )
        restored = reviewed_queue_completed_prefix(
            self.reviewed_queue,
            self.inspection_history_path,
            self.inspection_operator_decisions_path,
            self.reviewed_queue_progress_path,
            minimum_completed_prefix,
        )
        with self.lock:
            self.reviewed_queue_history = restored
            self.last_completed_reviewed_goal = (
                None if not restored else dict(restored[-1])
            )
        next_index = len(restored)
        if next_index >= len(self.reviewed_queue):
            with self.lock:
                self.reviewed_queue_index = max(0, len(self.reviewed_queue) - 1)
                self.reviewed_queue_state = "completed"
                self.navigation_task_state = "queue_completed"
            return {
                "reviewed_queue_loaded": True,
                "order": [item["object_id"] for item in self.reviewed_queue],
                "restored_completed_prefix": restored,
                "queue_completed": True,
                "current_plan": None,
            }
        if (
            restored
            and restored[-1].get("object_id") == "table_2"
            and str(self.reviewed_queue[next_index].get("task_type") or "")
            == "relay"
        ):
            with self.lock:
                self.reviewed_queue_index = len(restored) - 1
                self.shadow_goal = None
                self.shadow_path = []
                self.shadow_plan = None
                self.goal_reached = True
                self.goal_position_reached = True
            if self.vla_handoff_enabled:
                self.begin_vla_handoff("table_2")
                state = "waiting_operator_or_vla"
            else:
                with self.lock:
                    self.reviewed_queue_state = "waiting_operator_confirmation"
                    self.navigation_task_state = "waiting_operator_confirmation"
                state = "waiting_operator_confirmation"
            return {
                "reviewed_queue_loaded": True,
                "order": [item["object_id"] for item in self.reviewed_queue],
                "restored_completed_prefix": restored,
                "current_plan": None,
                "post_table2_release_required": True,
                "release_state": state,
            }
        plan = self.plan_reviewed_queue_goal(next_index)
        automatic_resume = bool(
            restored
            and restored[-1].get("task_type") == "relay"
            # A relay completed in this live process transitions automatically.
            # After a web restart/relocalization, however, persisted progress
            # may only preview the next leg; real motion needs a fresh Arm and
            # Execute from the operator.
            and not restored[-1].get("restored_after_relocalization", False)
            and getattr(
                self.args, "auto_dispatch_relay_transitions", False
            )
        )
        if automatic_resume:
            self.schedule_automatic_relay_transition(
                next_index,
                source=str(restored[-1].get("object_id") or "relay"),
            )
        return {
            "reviewed_queue_loaded": True,
            "order": [item["object_id"] for item in self.reviewed_queue],
            "restored_completed_prefix": restored,
            "current_plan": plan,
            "automatic_relay_resume_scheduled": automatic_resume,
        }

    def plan_shadow_goal_from_pixel(
        self,
        pixel: list[float],
        *,
        direction_pixel: list[float] | None = None,
        require_final_orientation: bool = False,
    ) -> dict[str, Any]:
        if len(pixel) != 2:
            raise ValueError("goal must be an image x/y pair")
        goal_x, goal_y = self.pixel_to_world(float(pixel[0]), float(pixel[1]))
        with self.lock:
            status = dict(self.status)
            accepted = self.accepted_pose
        candidate = status.get("candidate_pose")
        committed = bool(status.get("initialized") is True and accepted is not None)
        if committed:
            robot = accepted
            pose_source = "accepted_localization"
        elif isinstance(candidate, list) and len(candidate) == 3:
            robot = tuple(float(value) for value in candidate)
            pose_source = "uncommitted_candidate_diagnostic_only"
        else:
            raise ValueError("no localization pose is available for route preview")
        start = self.world_to_cell(robot[0], robot[1])
        goal = self.world_to_cell(goal_x, goal_y)
        if start is None or goal is None:
            raise ValueError("robot or goal is outside the fixed map")
        safe = self.safe_mask()
        if not safe[start]:
            raise ValueError("localization pose is not in inflated known-free space")
        if not safe[goal]:
            raise ValueError("goal is not in inflated known-free space")
        result = self.shortest_path(safe, start, goal)
        if result is None:
            raise ValueError("no route exists in inflated known-free space")
        path_cells, length_cells = result
        path_world = [self.cell_to_world(row, column) for row, column in path_cells]
        if require_final_orientation:
            direction_pixel = list(direction_pixel or [])
            if len(direction_pixel) != 2:
                raise ValueError(
                    "pose goal requires a second click for facing direction"
                )
            if math.hypot(
                float(direction_pixel[0]) - float(pixel[0]),
                float(direction_pixel[1]) - float(pixel[1]),
            ) < 10.0:
                raise ValueError("goal facing-direction click is too close")
            direction_x, direction_y = self.pixel_to_world(
                float(direction_pixel[0]), float(direction_pixel[1])
            )
            final_yaw = math.atan2(
                direction_y - goal_y, direction_x - goal_x
            )
        else:
            # Retain path-end yaw only as a drawing/diagnostic value. The
            # final_orientation_required contract controls whether it is sent.
            final_yaw = (
                math.atan2(
                    path_world[-1][1] - path_world[-2][1],
                    path_world[-1][0] - path_world[-2][0],
                )
                if len(path_world) > 1 else robot[2]
            )
        plan = {
            "schema_version": "dream/g1-fixed-map-shadow-goal/v2",
            "created_wall_time": time.time(),
            "map_sha256": self.map["pgm_sha256"],
            "pose_source": pose_source,
            "localization_committed": committed,
            "robot_xyt": list(robot),
            "goal_xyt": [goal_x, goal_y, final_yaw],
            "path_length_m": float(length_cells * self.map["resolution"]),
            "path_cell_count": len(path_cells),
            "known_free_inflated_route": True,
            "diagonal_corner_cutting_allowed": False,
            "dispatch_allowed": False,
            "motion_command_published": False,
            "final_orientation_required": bool(require_final_orientation),
            "goal_mode": (
                "inspection_pose"
                if require_final_orientation else "position_only"
            ),
        }
        with self.lock:
            self.shadow_goal = (goal_x, goal_y, final_yaw)
            self.shadow_path = path_world
            self.shadow_plan = plan
            self.goal_reached = False
            self.goal_position_reached = False
            self.goal_reached_wall_time = None
            self.goal_final_yaw_error_deg = None
            self.navigation_abort_reason = ""
            self.navigation_task_state = "previewed"
        temporary = self.output_dir / "shadow_navigation_plan_latest.json.tmp"
        temporary.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
        os.replace(temporary, self.output_dir / "shadow_navigation_plan_latest.json")
        return plan

    def plan_agent_world_goal(self, value: dict[str, Any]) -> dict[str, Any]:
        """Preview an Agent-supplied map-frame pose through the normal planner.

        This endpoint deliberately only creates a shadow plan.  The caller must
        still pass the existing localization approval, Arm and Execute safety
        gates before a real goal can be published.
        """

        if str(value.get("frame_id") or self.map["frame_id"]) != self.map["frame_id"]:
            raise ValueError(
                f"agent goal frame must be {self.map['frame_id']!r}"
            )
        raw_goal = value.get("goal_xyt")
        if not isinstance(raw_goal, list) or len(raw_goal) != 3:
            raise ValueError("agent goal_xyt must be [x, y, yaw_rad]")
        goal_xyt = tuple(float(component) for component in raw_goal)
        if not all(math.isfinite(component) for component in goal_xyt):
            raise ValueError("agent goal_xyt components must be finite")
        command_id = str(value.get("command_id") or "").strip()
        if not command_id:
            raise ValueError("agent command_id is required")
        motion_mode = str(value.get("motion_mode") or "forward_path")
        if motion_mode not in {"forward_path", "lateral_path_aligned"}:
            raise ValueError(
                "agent motion_mode must be forward_path or lateral_path_aligned"
            )
        inspection_locked, inspection_reason = self.inspection_motion_lock()
        if inspection_locked:
            raise ValueError(f"inspection navigation hold: {inspection_reason}")
        with self.lock:
            if not self.localization_approved:
                raise ValueError("approve localization before accepting an agent goal")
            if self.goal_in_flight:
                raise ValueError("another navigation goal is already in flight")
            agent_prearmed = bool(
                self.navigation_armed and self.shadow_plan is None
            )
            if self.navigation_armed and not agent_prearmed:
                raise ValueError("disarm the previous navigation goal first")
        self.cancel_automatic_relay_transition()
        return self._plan_world_goal(
            goal_xyt,
            require_final_orientation=bool(
                value.get("require_final_orientation", True)
            ),
            metadata={
                "agent_command": True,
                "agent_command_id": command_id,
                "agent_task_id": str(value.get("task_id") or ""),
                "agent_target_id": str(value.get("target_id") or ""),
                "agent_leg_index": value.get("leg_index"),
                "agent_prearmed_by_operator": agent_prearmed,
                "motion_mode": motion_mode,
                "inspection_required": False,
            },
        )

    def begin_agent_inspection(self, value: dict[str, Any]) -> dict[str, Any]:
        """Bind fine inspection to the most recently reached Agent goal."""

        command_id = str(value.get("command_id") or "").strip()
        target_id = str(value.get("target_object_id") or "").strip()
        if not command_id or not target_id:
            raise ValueError("command_id and target_object_id are required")
        if not self.require_inspection_completion:
            raise ValueError("fine-inspection integration is disabled")
        with self.lock:
            plan = dict(self.shadow_plan or {})
            goal = self.shadow_goal
            reached = self.goal_reached
            in_flight = self.goal_in_flight
            armed = self.navigation_armed
            pending = self.inspection_pending_object_id
        if not plan.get("agent_command") or goal is None:
            raise ValueError("the current goal was not supplied by the Agent")
        requested_navigation_id = str(value.get("navigation_command_id") or "")
        planned_navigation_id = str(plan.get("agent_command_id") or "")
        if requested_navigation_id and requested_navigation_id != planned_navigation_id:
            raise ValueError("inspection does not match the reached Agent navigation")
        if not reached or in_flight or armed:
            raise ValueError("Agent navigation must be reached, locked and disarmed")
        if pending:
            if pending == target_id:
                return {
                    "inspection_started": True,
                    "already_pending": True,
                    "target_object_id": pending,
                }
            raise ValueError(f"fine inspection is already pending for {pending}")
        self._begin_inspection_handoff(
            {
                "object_id": target_id,
                "viewpoint_id": f"{target_id}::agent::{command_id}",
            },
            goal,
        )
        return {
            "inspection_started": True,
            "command_id": command_id,
            "navigation_command_id": planned_navigation_id,
            "target_object_id": target_id,
            "navigation_locked": True,
            "motion_command_published": False,
        }

    def draw_pose(
        self,
        image: np.ndarray,
        pose: tuple[float, float, float],
        color: tuple[int, int, int],
        label: str,
        scale: int,
        *,
        arrow_length_m: float = 0.85,
        marker_radius_px: int | None = None,
    ) -> None:
        start = self.world_to_pixel(pose[0], pose[1], scale)
        length = float(arrow_length_m)
        end = self.world_to_pixel(
            pose[0] + length * math.cos(pose[2]),
            pose[1] + length * math.sin(pose[2]),
            scale,
        )
        marker_radius = (
            max(5, 2 * scale)
            if marker_radius_px is None
            else max(3, int(marker_radius_px))
        )
        cv2.circle(
            image,
            start,
            marker_radius,
            color,
            max(2, scale),
            cv2.LINE_AA,
        )
        cv2.arrowedLine(image, start, end, color, max(2, scale), cv2.LINE_AA, 0, 0.25)
        cv2.putText(
            image,
            label,
            (start[0] + 10, start[1] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    def draw_inflation_circle(
        self,
        image: np.ndarray,
        pose: tuple[float, float, float],
        color: tuple[int, int, int],
        label: str,
        scale: int,
    ) -> None:
        center = self.world_to_pixel(pose[0], pose[1], scale)
        radius_px = max(
            1,
            int(
                round(
                    float(self.args.robot_radius_m)
                    / float(self.map["resolution"])
                    * scale
                )
            ),
        )
        cv2.circle(
            image,
            center,
            radius_px,
            color,
            max(1, scale - 1),
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            f"{label} r={self.args.robot_radius_m:.2f}m",
            (center[0] + radius_px + 4, center[1] + radius_px + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            color,
            1,
            cv2.LINE_AA,
        )

    def draw_position_goal(
        self,
        image: np.ndarray,
        pose: tuple[float, float, float],
        color: tuple[int, int, int],
        scale: int,
    ) -> None:
        center = self.world_to_pixel(pose[0], pose[1], scale)
        radius = max(10, 5 * scale)
        cv2.circle(image, center, radius, color, max(2, scale), cv2.LINE_AA)
        cv2.line(
            image,
            (center[0] - radius, center[1]),
            (center[0] + radius, center[1]),
            color,
            max(2, scale),
            cv2.LINE_AA,
        )
        cv2.line(
            image,
            (center[0], center[1] - radius),
            (center[0], center[1] + radius),
            color,
            max(2, scale),
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            "POSITION GOAL",
            (center[0] + 12, center[1] - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    def draw_review_context(self, image: np.ndarray, scale: int) -> None:
        center = np.asarray(self.review["center"], dtype=np.float64)
        half = np.asarray(self.review["size"], dtype=np.float64) / 2.0
        local = np.asarray(
            [[-half[0], -half[1]], [half[0], -half[1]], [half[0], half[1]], [-half[0], half[1]]]
        )
        yaw = self.review["yaw"]
        rotation = np.asarray(
            [[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]]
        )
        polygon = local @ rotation.T + center
        pixels = np.asarray(
            [self.world_to_pixel(float(x), float(y), scale) for x, y in polygon],
            dtype=np.int32,
        )
        cv2.polylines(image, [pixels], True, (210, 185, 0), max(2, scale), cv2.LINE_AA)
        viewpoint = self.review["viewpoint"]
        self.draw_pose(image, viewpoint, (220, 90, 20), "reviewed table2 prior", scale)

    def render(self) -> None:
        with self.lock:
            map_data = dict(self.map)
            cells = np.asarray(self.map["cells"]).copy()
            status = dict(self.status)
            accepted = self.accepted_pose
            accepted_fresh = (self.accepted_pose_time > 0 and time.monotonic() - self.accepted_pose_time <= 0.5
                              and (not getattr(self, "require_source_timing", False) or self.source_timing_is_fresh()))
            amcl_fresh = bool(
                self.amcl_pose is not None
                and time.monotonic() - self.amcl_pose_time <= 1.0
            )
            amcl_pose = self.amcl_pose if amcl_fresh else None
            amcl_covariance = (
                list(self.amcl_covariance)
                if amcl_fresh and self.amcl_covariance else None
            )
            candidate_points = self.candidate_points.copy()
            matching_points = self.matching_points.copy()
            prior_points = self.prior_points.copy()
            candidate_frame = self.candidate_frame
            matching_frame = self.matching_frame
            prior_frame = self.prior_frame
            shadow_goal = self.shadow_goal
            shadow_path = list(self.shadow_path)
            final_orientation_required = bool(
                (self.shadow_plan or {}).get("final_orientation_required")
            )
            localization_approved = self.localization_approved
            navigation_armed = self.navigation_armed
            gateway_ready = self.gateway_ready
            gateway_status = dict(self.gateway_status)
            token_adapter_status = dict(self.token_adapter_status)
            token_status_age = (
                None
                if not self.token_adapter_status_time
                else time.monotonic() - self.token_adapter_status_time
            )
            navigation_state = self.navigation_state
            navigation_task_state = self.navigation_task_state
            goal_reached = self.goal_reached
            walked_path_segments = [
                list(segment) for segment in self.walked_path_segments
            ]
            walked_path_total_distance_m = self.walked_path_total_distance_m
            reviewed_queue_state = self.reviewed_queue_state
            reviewed_queue_index = self.reviewed_queue_index
            reviewed_queue_history = list(self.reviewed_queue_history)
            last_completed_reviewed_goal = self.last_completed_reviewed_goal
            reviewed_tasks = [dict(item) for item in self.reviewed_queue]
            inspection_gate_state = self.inspection_gate_state
            inspection_pending_object_id = self.inspection_pending_object_id
            inspection_hold_status = dict(self.inspection_hold_status)
            inspection_status = dict(self.inspection_status)
            inspection_error = self.inspection_error
            recovery_state = self.recovery_state
            recovery_attempts = self.recovery_attempts
            vla_handoff_state = self.vla_handoff_state
            vla_failure_reason = self.vla_failure_reason

        scale = 3
        base = np.full((map_data["height"], map_data["width"], 3), 205, np.uint8)
        base[cells == 0] = (255, 255, 255)
        base[cells >= 50] = (0, 0, 0)
        base = np.flipud(base)
        base = cv2.resize(
            base,
            (map_data["width"] * scale, map_data["height"] * scale),
            interpolation=cv2.INTER_NEAREST,
        )
        header_height = 210
        image = np.full((base.shape[0] + header_height, base.shape[1], 3), 22, np.uint8)
        image[header_height:] = base

        def draw_cloud(points: np.ndarray, frame: str, color: tuple[int, int, int]):
            if frame != map_data["frame_id"] or not len(points):
                return
            for x, y in points:
                px, py = self.world_to_pixel(float(x), float(y), scale)
                py += header_height
                if 0 <= px < image.shape[1] and header_height <= py < image.shape[0]:
                    cv2.circle(image, (px, py), 2, color, -1)

        if status.get("requested_initial_pose") is not None:
            draw_cloud(prior_points, prior_frame, (230, 90, 30))
            draw_cloud(candidate_points, candidate_frame, (0, 145, 255))
        # A volatile accepted-cloud sample can outlive a restarted localizer
        # inside this viewer. Never draw it green while the current status is
        # uncommitted; otherwise an old success visually masks a fresh reject.
        if status.get("initialized") is True and accepted_fresh:
            draw_cloud(matching_points, matching_frame, (40, 210, 60))

        map_view = image[header_height:]
        for segment in walked_path_segments:
            if len(segment) < 2:
                continue
            pixels = np.asarray(
                [self.world_to_pixel(x, y, scale) for x, y, _yaw in segment],
                dtype=np.int32,
            )
            cv2.polylines(
                map_view,
                [pixels],
                False,
                (255, 135, 20),
                max(2, scale),
                cv2.LINE_AA,
            )
        if walked_path_segments and walked_path_segments[-1]:
            last_walked = walked_path_segments[-1][-1]
            last_pixel = self.world_to_pixel(last_walked[0], last_walked[1], scale)
            cv2.putText(
                map_view,
                f"ACTUAL WALKED PATH {walked_path_total_distance_m:.2f} m",
                (last_pixel[0] + 12, last_pixel[1] + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 135, 20),
                2,
                cv2.LINE_AA,
            )
        if shadow_path:
            pixels = np.asarray(
                [self.world_to_pixel(x, y, scale) for x, y in shadow_path],
                dtype=np.int32,
            )
            cv2.polylines(
                map_view,
                [pixels],
                False,
                (60, 210, 210),
                max(2, scale),
                cv2.LINE_AA,
            )
        if shadow_goal is not None:
            if final_orientation_required:
                self.draw_pose(
                    map_view,
                    shadow_goal,
                    (40, 40, 230),
                    "INSPECTION POSE GOAL",
                    scale,
                )
            else:
                self.draw_position_goal(
                    map_view, shadow_goal, (40, 40, 230), scale
                )
        viewpoint_colors = {
            "table_2": (190, 80, 190),
            "table_1": (220, 130, 30),
        }
        for task in reviewed_tasks:
            object_id = str(task.get("object_id") or "")
            goal = tuple(float(value) for value in task.get("goal_xyt") or ())
            if len(goal) != 3:
                continue
            color = viewpoint_colors.get(object_id, (160, 100, 220))
            self.draw_inflation_circle(
                map_view,
                goal,
                color,
                f"{object_id.upper()} VP",
                scale,
            )
            self.draw_pose(
                map_view,
                goal,
                color,
                f"{object_id.upper()} VIEWPOINT",
                scale,
                arrow_length_m=0.55,
                marker_radius_px=max(4, 2 * scale),
            )
        # Keep the currently previewed target visually dominant over the two
        # always-visible audited viewpoints.
        if shadow_goal is not None:
            if final_orientation_required:
                self.draw_pose(
                    map_view,
                    shadow_goal,
                    (40, 40, 230),
                    "CURRENT INSPECTION GOAL",
                    scale,
                )
            else:
                self.draw_position_goal(
                    map_view, shadow_goal, (40, 40, 230), scale
                )
        # Generic localization must not visually or numerically privilege an
        # inspection table. Reviewed objects remain available to later task
        # planning but are intentionally absent from this localization view.
        requested = status.get("requested_initial_pose")
        candidate = status.get("candidate_pose")
        consensus = status.get("consensus_pose")
        if isinstance(requested, list) and len(requested) == 3:
            self.draw_pose(map_view, tuple(map(float, requested)), (220, 90, 20), "initial pose", scale)
        if isinstance(candidate, list) and len(candidate) == 3:
            self.draw_pose(map_view, tuple(map(float, candidate)), (0, 145, 255), "best candidate", scale)
        if isinstance(consensus, list) and len(consensus) == 3:
            self.draw_pose(map_view, tuple(map(float, consensus)), (180, 40, 180), "robust consensus", scale)
        if amcl_pose is not None:
            self.draw_pose(map_view, amcl_pose, (210, 180, 20), "AMCL mean pose", scale)
        if accepted is not None and status.get("initialized") is True:
            self.draw_inflation_circle(
                map_view,
                accepted,
                (40, 210, 60),
                "ROBOT GLOBAL INFLATION",
                scale,
            )
            self.draw_pose(map_view, accepted, (40, 210, 60) if accepted_fresh else (0, 120, 255),
                           "ACCEPTED" if accepted_fresh else "STALE - NOT LIVE", scale)

        state = ("ACCEPTED" if accepted_fresh else "STALE") if status.get("initialized") is True else "UNCOMMITTED"
        state_color = (40, 210, 60) if state == "ACCEPTED" else (0, 145, 255)
        cv2.putText(image, f"HYBRID 2-D LOCALIZATION: {state} [{self.args.view_label}]", (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.78, state_color, 2, cv2.LINE_AA)
        metrics = (
            f"score={float(status.get('score') or 0):.3f}  "
            f"inlier={float(status.get('inlier_ratio') or 0):.3f}  "
            f"coverage={float(status.get('coverage') or 0):.3f}  "
            f"margin={float(status.get('coarse_objective_margin') or 0):.3f}"
        )
        relation = (
            f"prior_error={status.get('prior_translation_error_m')} m  "
            f"consensus={status.get('initial_consensus_count')}/"
            f"{status.get('initial_candidate_count')}  "
            f"spread=({status.get('initial_candidate_translation_spread_m')} m,"
            f"{status.get('initial_candidate_yaw_spread_deg')} deg)  "
            f"motion_yaw_span={float(status.get('initial_odom_yaw_span_deg') or 0):.2f} deg  "
            f"input_age=({status.get('odom_input_age_sec')},"
            f"{status.get('cloud_input_age_sec')}) s"
        )
        reason = str(status.get("reason") or "waiting")
        if len(reason) > 115:
            reason = reason[:112] + "..."
        cv2.putText(image, metrics, (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(image, relation, (20, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)
        control_text = (
            f"operator: approved={localization_approved} armed={navigation_armed} "
            f"gateway_ready={gateway_ready} token_ready={token_adapter_status.get('ready')} "
            f"task={navigation_task_state} nav={navigation_state} "
            f"queue={reviewed_queue_state} {reviewed_queue_index + 1}/"
            f"{len(self.reviewed_queue)} walked={walked_path_total_distance_m:.2f}m "
            f"inspection={inspection_gate_state}:{inspection_pending_object_id or '-'} "
            f"recovery={recovery_state}:{recovery_attempts} "
            f"gateway_reason={gateway_status.get('reason')}"
        )
        if len(control_text) > 140:
            control_text = control_text[:137] + "..."
        cv2.putText(
            image, control_text, (20, 186), cv2.FONT_HERSHEY_SIMPLEX,
            0.43, (80, 220, 220), 1, cv2.LINE_AA,
        )
        cv2.putText(image, reason, (20, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 210, 255), 1, cv2.LINE_AA)
        failed = status.get("failed_gates") or []
        if failed:
            failed_text = "failed gates: " + ", ".join(str(value) for value in failed)
            cv2.putText(image, failed_text[:115], (20, 166), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 190, 255), 1, cv2.LINE_AA)
        cv2.putText(
            image,
            f"map={map_data['pgm_sha256'][:12]}  frame={map_data['frame_id']}  global_inflation={self.args.robot_radius_m:.2f}m",
            (20, 204),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (160, 160, 160),
            1,
            cv2.LINE_AA,
        )

        encoded = cv2.imencode(".png", image)[1].tobytes()
        summary = {
            "state": state,
            "updated_wall_time": time.time(),
            "status": status,
            "accepted_pose": accepted,
            "amcl_pose": amcl_pose,
            "amcl_covariance": amcl_covariance,
            "map_sha256": map_data["pgm_sha256"],
            "frame_id": map_data["frame_id"],
            "shadow_navigation_plan": self.shadow_plan,
            "navigation_task_state": navigation_task_state,
            "navigation_state": navigation_state,
            "goal_reached": goal_reached,
            "goal_position_reached": self.goal_position_reached,
            "goal_final_yaw_error_deg": self.goal_final_yaw_error_deg,
            "navigation_abort_reason": self.navigation_abort_reason,
            "goal_current_distance_m": self.goal_current_distance_m,
            "goal_best_distance_m": self.goal_best_distance_m,
            "walked_path_segment_count": len(walked_path_segments),
            "walked_path_point_count": sum(
                len(segment) for segment in walked_path_segments
            ),
            "walked_path_total_distance_m": walked_path_total_distance_m,
            "reviewed_queue_state": reviewed_queue_state,
            "reviewed_queue_index": reviewed_queue_index,
            "reviewed_queue_order": [
                item["object_id"] for item in self.reviewed_queue
            ],
            "reviewed_queue_start_at": self.reviewed_queue_start_at,
            "reviewed_queue_history": reviewed_queue_history,
            "last_completed_reviewed_goal": last_completed_reviewed_goal,
            "inspection_gate_state": inspection_gate_state,
            "inspection_pending_object_id": inspection_pending_object_id,
            "inspection_hold_status": inspection_hold_status,
            "inspection_status": inspection_status,
            "inspection_error": inspection_error,
            "recovery_state": recovery_state,
            "recovery_attempts": recovery_attempts,
            "vla_handoff_enabled": self.vla_handoff_enabled,
            "vla_handoff_state": vla_handoff_state,
            "vla_failure_reason": vla_failure_reason,
            "vla_nav_done_publish_count": self.vla_nav_done_publish_count,
            "vla_nav_done_published_wall_time": (
                self.vla_nav_done_published_wall_time
            ),
            "vla_grasp_done_received_wall_time": (
                self.vla_grasp_done_received_wall_time
            ),
            "vla_navigation_port_ready": self.vla_navigation_port_ready,
            "vla_navigation_port_ready_wall_time": (
                self.vla_navigation_port_ready_wall_time
            ),
            "vla_handoff_after_navigation_only": (
                self.vla_handoff_after_navigation_only
            ),
            "viewpoint_recording_enabled": self.viewpoint_recording_enabled,
            "recorded_viewpoints": self.recorded_viewpoints(),
            "last_viewpoint_update": self.last_viewpoint_update,
            "global_inflation_radius_m": self.args.robot_radius_m,
            "auto_dispatch_relay_transitions": bool(
                getattr(self.args, "auto_dispatch_relay_transitions", False)
            ),
            "automatic_relay_transition_index": (
                self.automatic_relay_transition_index
            ),
            "automatic_transition_source": (
                self.automatic_relay_transition_source
            ),
        }
        with self.lock:
            self.latest_png = encoded
            self.updated_wall_time = summary["updated_wall_time"]
        temporary = self.output_dir / "latest.png.tmp"
        temporary.write_bytes(encoded)
        os.replace(temporary, self.output_dir / "latest.png")
        temporary_json = self.output_dir / "latest_status.json.tmp"
        temporary_json.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_json, self.output_dir / "latest_status.json")
        walked_path_payload = {
            "schema_version": "dream/g1-fixed-map-walked-path/v1",
            "map_sha256": map_data["pgm_sha256"],
            "frame_id": map_data["frame_id"],
            "total_distance_m": walked_path_total_distance_m,
            "segments": [
                [list(pose) for pose in segment]
                for segment in walked_path_segments
            ],
        }
        walked_temporary = self.output_dir / "walked_path_latest.json.tmp"
        walked_temporary.write_text(
            json.dumps(walked_path_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(
            walked_temporary, self.output_dir / "walked_path_latest.json"
        )

    def source_timing_is_fresh(self):
        from g1_source_timing import status_is_fresh
        return status_is_fresh(self.status.get("source_timing", {}), time.monotonic())

    def snapshot(self) -> tuple[bytes, dict[str, Any]]:
        with self.lock:
            return self.latest_png, {
                "updated_wall_time": self.updated_wall_time,
                "status": self.status,
                "accepted_pose": self.accepted_pose,
                "accepted_pose_age_sec": None if not self.accepted_pose_time else time.monotonic() - self.accepted_pose_time,
                "status_receipt_age_sec": None if not self.status_received_monotonic else time.monotonic() - self.status_received_monotonic,
                "source_timing_fresh": self.source_timing_is_fresh(),
                "amcl_pose": self.amcl_pose,
                "amcl_covariance": self.amcl_covariance,
                "map_sha256": self.map["pgm_sha256"],
                "shadow_navigation_plan": self.shadow_plan,
                "operator_control": bool(self.args.operator_control),
                "localization_approved": self.localization_approved,
                "navigation_armed": self.navigation_armed,
                "gateway_ready": self.gateway_ready,
                "gateway_status": self.gateway_status,
                "token_adapter_status": self.token_adapter_status,
                "token_adapter_status_age_sec": (
                    None
                    if not self.token_adapter_status_time
                    else time.monotonic() - self.token_adapter_status_time
                ),
                "navigation_task_state": self.navigation_task_state,
                "navigation_state": self.navigation_state,
                "navigation_state_age_sec": (
                    None
                    if not self.navigation_state_time
                    else time.monotonic() - self.navigation_state_time
                ),
                "goal_in_flight": self.goal_in_flight,
                "goal_reached": self.goal_reached,
                "goal_position_reached": self.goal_position_reached,
                "goal_reached_wall_time": self.goal_reached_wall_time,
                "goal_final_yaw_error_deg": self.goal_final_yaw_error_deg,
                "navigation_abort_reason": self.navigation_abort_reason,
                "pre_dispatch_input_stale_grace_active": (
                    self.pre_dispatch_input_stale_grace_active
                ),
                "pre_dispatch_input_stale_reason": (
                    self.pre_dispatch_input_stale_reason
                ),
                "pre_dispatch_input_stale_grace_sec": (
                    getattr(
                        self.args, "pre_dispatch_input_stale_grace_sec", 1.0
                    )
                ),
                "goal_current_distance_m": self.goal_current_distance_m,
                "goal_best_distance_m": self.goal_best_distance_m,
                "goal_no_progress_age_sec": (
                    None
                    if not self.goal_in_flight
                    or not self.goal_last_progress_time
                    else time.monotonic() - self.goal_last_progress_time
                ),
                "no_progress_timeout_sec": self.args.no_progress_timeout_sec,
                "goal_timeout_sec": self.args.goal_timeout_sec,
                "auto_relocalization_recovery": (
                    self.auto_relocalization_recovery
                ),
                "recovery_state": self.recovery_state,
                "recovery_reason": self.recovery_reason,
                "recovery_attempts": self.recovery_attempts,
                "recovery_maximum_attempts": (
                    self.args.recovery_maximum_attempts
                ),
                "recovery_seed_pose": self.recovery_seed_pose,
                "interrupted_navigation_task": self.interrupted_navigation_task,
                "recovery_history": list(self.recovery_history),
                "vla_handoff_enabled": self.vla_handoff_enabled,
                "vla_handoff_state": self.vla_handoff_state,
                "vla_failure_reason": self.vla_failure_reason,
                "vla_nav_done_topic": self.args.vla_nav_done_topic,
                "vla_grasp_done_topic": self.args.vla_grasp_done_topic,
                "vla_navigation_port_ready_topic": (
                    self.args.vla_navigation_port_ready_topic
                ),
                "vla_nav_done_publish_count": self.vla_nav_done_publish_count,
                "vla_nav_done_published_wall_time": (
                    self.vla_nav_done_published_wall_time
                ),
                "vla_grasp_done_received_wall_time": (
                    self.vla_grasp_done_received_wall_time
                ),
                "vla_grasp_done_ignored_count": (
                    self.vla_grasp_done_ignored_count
                ),
                "vla_navigation_port_ready": self.vla_navigation_port_ready,
                "vla_navigation_port_ready_wall_time": (
                    self.vla_navigation_port_ready_wall_time
                ),
                "vla_handoff_after_navigation_only": (
                    self.vla_handoff_after_navigation_only
                ),
                "walked_path_segment_count": len(self.walked_path_segments),
                "walked_path_point_count": sum(
                    len(segment) for segment in self.walked_path_segments
                ),
                "walked_path_total_distance_m": self.walked_path_total_distance_m,
                "reviewed_queue_state": self.reviewed_queue_state,
                "reviewed_queue_index": self.reviewed_queue_index,
                "reviewed_queue_order": [
                    item["object_id"] for item in self.reviewed_queue
                ],
                "reviewed_queue_start_at": self.reviewed_queue_start_at,
                "reviewed_queue_history": list(self.reviewed_queue_history),
                "last_completed_reviewed_goal": self.last_completed_reviewed_goal,
                "inspection_required": self.require_inspection_completion,
                "inspection_gate_state": self.inspection_gate_state,
                "inspection_pending_object_id": self.inspection_pending_object_id,
                "inspection_count_before_arrival": (
                    self.inspection_count_before_arrival
                ),
                "inspection_trigger_wall_time": self.inspection_trigger_wall_time,
                "inspection_completion_wall_time": (
                    self.inspection_completion_wall_time
                ),
                "inspection_hold_status": self.inspection_hold_status,
                "inspection_status": self.inspection_status,
                "inspection_error": self.inspection_error,
                "inspection_operator_continue_count": (
                    self.inspection_operator_continue_count
                ),
                "inspection_goal_output": (
                    None
                    if self.inspection_goal_path is None
                    else str(self.inspection_goal_path)
                ),
                "inspection_history": (
                    None
                    if self.inspection_history_path is None
                    else str(self.inspection_history_path)
                ),
                "inspection_operator_decisions": (
                    None
                    if self.inspection_operator_decisions_path is None
                    else str(self.inspection_operator_decisions_path)
                ),
                "viewpoint_recording_enabled": (
                    self.viewpoint_recording_enabled
                ),
                "viewpoints_path": str(self.viewpoints_path),
                "recorded_viewpoints": self.recorded_viewpoints(),
                "last_viewpoint_update": self.last_viewpoint_update,
                "global_inflation_radius_m": self.args.robot_radius_m,
                "auto_dispatch_relay_transitions": bool(
                    getattr(
                        self.args, "auto_dispatch_relay_transitions", False
                    )
                ),
                "automatic_relay_transition_index": (
                    self.automatic_relay_transition_index
                ),
                "automatic_transition_source": (
                    self.automatic_relay_transition_source
                ),
            }


INDEX = """<style>
body{margin:0;background:#f5f7fa;color:#17202a;font-family:sans-serif;font-size:20px}
.app{max-width:1500px;margin:auto;padding:18px 24px 40px}
h2{font-size:34px;margin:4px 0 12px}
p{line-height:1.45;margin:10px 0}
button{font-size:20px;font-weight:700;padding:11px 17px;margin:4px;border:2px solid #52616b;border-radius:8px;background:#fff;cursor:pointer}
button:hover{background:#eaf3ff}
.panels{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:14px;margin:14px 0}
.panel{background:#fff;border:2px solid #c9d3df;border-radius:12px;padding:14px 16px;box-shadow:0 2px 8px #0001}
.panel h3{font-size:24px;margin:0 0 8px;color:#173b63}
.panel p{font-size:17px;margin:7px 0}
.viewpoint-panel{border-color:#7b61b8;background:#fbf9ff}
.navigation-panel{border-color:#3b82f6;background:#f7fbff}
.safety-panel{border-color:#d97706;background:#fffaf2}
.primary{background:#e8f2ff;border-color:#2563eb}
.record{background:#f0eaff;border-color:#7b61b8}
.danger{background:#ffe8e8;border-color:#c62828;color:#8b1111}
.recover{background:#e7f6ea;border-color:#218838;color:#145c2a}
.readout{font-family:monospace;font-size:16px;background:#edf2f7;border-radius:6px;padding:8px;white-space:pre-wrap}
#goal-status{font-size:32px;font-weight:900;padding:16px 20px;margin:14px 0;border-radius:10px;text-align:center;background:#e9edf2;color:#34495e;border:3px solid #9aa7b2}
#queue-status{font-size:24px;font-weight:800;padding:12px 16px;margin:10px 0;border-radius:8px;background:#eef5ff;border:3px solid #5b8bd9}
#inspection-status{font-size:22px;font-weight:800;padding:12px 16px;margin:10px 0;border-radius:8px;background:#fff8dc;border:3px solid #d4a017}
#recovery-status{font-size:22px;font-weight:800;padding:12px 16px;margin:10px 0;border-radius:8px;background:#eef5ff;border:3px solid #5b8bd9}
#vla-status{font-size:22px;font-weight:800;padding:12px 16px;margin:10px 0;border-radius:8px;background:#eef5ff;border:3px solid #5b8bd9}
#click-state,#system-status{font-size:22px;padding:8px 12px;border-left:7px solid currentColor;background:#fff}
#frame{background:#fff}
</style>
<div class='app'>
<h2>G1 fixed-map hybrid localization review</h2>
<div class='panels'>
  <section class='panel'>
    <h3>1. 固定图定位</h3>
    <p>先点机器人位置，再点身体正前方。绿色只表示定位候选通过，运动前仍需人工审核。</p>
    <button class='primary' id='initial-mode'>Set rough position + direction</button>
    <button class='primary' id='approve-localization'>Approve localization</button>
    <div class='readout' id='current-pose'>Current accepted pose: unavailable</div>
  </section>
  <section class='panel viewpoint-panel'>
    <h3>2. 现场观测点标定</h3>
    <p>将已停止机器人的当前 Accepted 位置和朝向，覆盖为该桌唯一审核观测点。不会发布运动。</p>
    <button class='record' id='record-table2'>Record current pose → table2</button>
    <button class='record' id='record-table1'>Record current pose → table1</button>
    <div class='readout' id='viewpoint-status'>Stored viewpoints: loading</div>
  </section>
  <section class='panel navigation-panel'>
    <h3>3. 导航与审核队列</h3>
    <p>table2后可由VLA成功回执或一次人工确认放行；三个中继段自动续航。</p>
    <button id='load-reviewed-queue'>Load table2 → table1 queue</button>
    <button id='continue-reviewed-queue'>Operator continue to next point</button>
    <button class='primary' id='arm-navigation'>Arm current leg</button>
    <button class='primary' id='execute-goal'>Execute current leg</button>
    <p><button id='goal-position-mode'>Preview position goal</button> <button id='goal-pose-mode'>Preview inspection pose</button></p>
  </section>
  <section class='panel safety-panel'>
    <h3>4. 安全与诊断</h3>
    <p>任何异常先锁定；LOCK 会取消当前目标并保持软件急停。</p>
    <button class='danger' id='lock-navigation'>LOCK / CANCEL</button>
    <button class='recover' id='recover-current-leg'>安全恢复当前段（保持SONIC站立）</button>
    <button id='clear-walked-path'>Clear walked path</button>
    <p><a href='/status.json' target='_blank'>Open status JSON</a> | <a href='/frame.png' target='_blank'>Open current PNG</a></p>
  </section>
</div>
<p id='click-state' style='font-weight:bold;color:#c75b00'>Initial-pose mode: waiting for position click.</p>
<p id='system-status' style='font-weight:bold;color:#a04000'>Waiting for localization status.</p>
<div id='goal-status'>导航任务：尚未开始</div>
<div id='queue-status'>审核任务队列：等待定位批准</div>
<div id='inspection-status'>细检门：等待导航到达；细检期间导航保持锁定</div>
<div id='source-timing-status' style='font-size:20px;padding:10px'>等待传感器采集时间检查</div>
<div id='recovery-status'>定位恢复：正常</div>
<div id='vla-status'>VLA对接：默认关闭</div>
<img id='frame' src='/frame.png' style='width:100%;height:auto;border:1px solid #888;cursor:crosshair'>
<script>
const f=document.getElementById('frame'), state=document.getElementById('click-state'), systemStatus=document.getElementById('system-status'), goalStatus=document.getElementById('goal-status'), queueStatus=document.getElementById('queue-status'), inspectionStatus=document.getElementById('inspection-status'), recoveryStatus=document.getElementById('recovery-status'), vlaStatus=document.getElementById('vla-status'), currentPose=document.getElementById('current-pose'), viewpointStatus=document.getElementById('viewpoint-status');
let position=null, mode='initial';
document.getElementById('initial-mode').onclick=()=>{mode='initial';position=null;state.textContent='Initial-pose mode: waiting for position click.'};
document.getElementById('goal-position-mode').onclick=()=>{mode='goal_position';position=null;state.textContent='Position-goal mode: click one target point. Final body orientation is not required.'};
document.getElementById('goal-pose-mode').onclick=()=>{mode='goal_pose';position=null;state.textContent='Inspection-pose mode: click target position, then click its required facing direction.'};
async function postControl(path){
  const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});
  const result=await response.json();
  if(!response.ok)throw new Error(result.error||'request failed');
  return result;
}
async function recordCurrentViewpoint(objectId){
  const label=objectId.replace('_','');
  if(!confirm(`Replace the single reviewed ${label} viewpoint with the robot's CURRENT accepted position and facing? Robot must be stopped and software E-stop active.`))return;
  try{
    const response=await fetch('/record-current-viewpoint',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({object_id:objectId,confirmation:'CONFIRM_RECORD_CURRENT_ACCEPTED_POSE'})});
    const result=await response.json();
    if(!response.ok)throw new Error(result.error||'request failed');
    const p=result.navigation_goal_xyt||[];
    state.textContent=`Recorded ${label}: x=${Number(p[0]).toFixed(3)}, y=${Number(p[1]).toFixed(3)}, yaw=${Number(result.yaw_deg).toFixed(1)}°. Navigation remains locked; reload the queue when ready.`;
    await refreshSystemStatus();
  }catch(e){state.textContent=`Record ${label} failed: ${e.message}`;}
}
document.getElementById('record-table2').onclick=()=>recordCurrentViewpoint('table_2');
document.getElementById('record-table1').onclick=()=>recordCurrentViewpoint('table_1');
document.getElementById('approve-localization').onclick=async()=>{try{const r=await postControl('/approve-localization');const q=r.reviewed_queue||{}, target=((q.current_plan||{}).reviewed_object_id||'reviewed goal');state.textContent=r.recovered_interrupted_goal?'Recovered localization approved; interrupted goal re-previewed. Review the new path, then use a fresh Arm and Execute.':(q.automatic_relay_resume_scheduled?`Localization approved; verified relay progress restored. ${target} will start automatically after live safety readiness recovers.`:(r.reviewed_queue?`Localization approved; ${target} automatically previewed. Arm is still required.`:'Localization approved. Navigation remains locked.'));}catch(e){state.textContent='Approval failed: '+e.message;}};
document.getElementById('load-reviewed-queue').onclick=async()=>{try{const r=await postControl('/load-reviewed-queue');state.textContent='Reviewed queue loaded: '+(r.order||[]).join(' → ')+'. Arm is required for the current leg.';}catch(e){state.textContent='Queue load failed: '+e.message;}};
document.getElementById('continue-reviewed-queue').onclick=async()=>{if(!confirm('Confirm manual release to the next point? HOLD must be released. At table2 this starts the relay chain automatically and invalidates any late VLA success event.'))return;try{const response=await fetch('/continue-reviewed-queue',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({confirmation:'CONFIRM_CONTINUE_TO_NEXT_VIEWPOINT'})});const r=await response.json();if(!response.ok)throw new Error(r.error||'request failed');state.textContent=r.completed_queue?'Operator ended the reviewed queue.':(r.automatic_dispatch_scheduled?'Manual release accepted; relay1 will start automatically after safety readiness.':(r.already_resolved?'Inspection state changed while confirming.':'Next reviewed point previewed; Arm and Execute are required.'));}catch(e){state.textContent='Operator continue failed: '+e.message;}};
document.getElementById('arm-navigation').onclick=async()=>{if(!confirm('Confirm physical E-stop operator, clear route, and arm navigation?'))return;try{const r=await postControl('/arm-navigation');state.textContent='Navigation armed. Wait for gateway_ready=true before executing a goal.';}catch(e){state.textContent='Arm failed: '+e.message;}};
document.getElementById('execute-goal').onclick=async()=>{if(!confirm('Execute the currently previewed path on the real G1?'))return;try{const r=await postControl('/execute-shadow-goal');state.textContent=`Goal dispatched: ${r.path_length_m.toFixed(2)} m`;goalStatus.style.cssText='background:#fff3cd;color:#7a4b00;border:3px solid #ffb000';goalStatus.textContent='导航中 / NAVIGATING';}catch(e){state.textContent='Dispatch failed: '+e.message;}};
document.getElementById('lock-navigation').onclick=async()=>{try{await postControl('/lock-navigation');state.textContent='Navigation locked and active goal cancelled.';}catch(e){state.textContent='Lock failed: '+e.message;}};
document.getElementById('recover-current-leg').onclick=async()=>{if(!confirm('确认机器人当前稳定站立、现场人员已复核固定图定位和路径、物理急停人员就位？该操作不会重启/停止SONIC；它会重建当前未完成队列段，自动Arm并等待Gateway/Token后执行。'))return;try{const response=await fetch('/recover-current-leg',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({confirmation:'CONFIRM_REVIEW_LOCALIZATION_AND_RESUME_CURRENT_LEG'})});const r=await response.json();if(!response.ok)throw new Error(r.error||'request failed');state.textContent=`安全恢复已排队：${r.target}。SONIC保持站立；正在自动Arm并等待Gateway/Token（最多${Number(r.gateway_token_wait_timeout_sec).toFixed(0)}秒）。`;}catch(e){state.textContent='安全恢复失败：'+e.message;}};
document.getElementById('clear-walked-path').onclick=async()=>{try{await postControl('/clear-walked-path');state.textContent='Actual walked path cleared.';}catch(e){state.textContent='Path clear failed: '+e.message;}};
f.addEventListener('click', async e => {
  const r=f.getBoundingClientRect(), p=[(e.clientX-r.left)*f.naturalWidth/r.width,(e.clientY-r.top)*f.naturalHeight/r.height];
  if(mode==='goal_position'){
    const response=await fetch('/set-shadow-goal',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({goal_px:p})});
    const result=await response.json();
    state.textContent=response.ok?`Position-only path: ${result.path_length_m.toFixed(2)} m; no final yaw required.`:`Failed: ${result.error}`;
    return;
  }
  if(mode==='goal_pose'){
    if(position===null){position=p;state.textContent='Inspection goal position recorded. Now click the required facing direction.';f.style.outline='3px solid #e0a020';return;}
    const response=await fetch('/set-shadow-goal',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({goal_px:position,direction_px:p,require_final_orientation:true})});
    const result=await response.json();
    state.textContent=response.ok?`Inspection-pose path: ${result.path_length_m.toFixed(2)} m; final yaw=${Number(result.goal_xyt[2]*180/Math.PI).toFixed(1)} deg.`:`Failed: ${result.error}`;
    position=null;f.style.outline='none';
    return;
  }
  if(position===null){position=p;state.textContent='Position recorded. Live image continues updating. Now click the facing direction.';f.style.outline='3px solid #e0a020';return;}
  try{
    const response=await fetch('/set-initial-pose',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({position_px:position,direction_px:p})});
    const result=await response.json();
    state.textContent=response.ok?`Initial pose sent: x=${result.x.toFixed(3)}, y=${result.y.toFixed(3)}, yaw=${result.yaw_deg.toFixed(1)} deg`:`Failed: ${result.error}`;
  }catch(error){state.textContent=`Failed: ${error}`}
  position=null;f.style.outline='none';f.src='/frame.png?t='+Date.now();
});
let framePending=false;
f.addEventListener('load',()=>{framePending=false;});
f.addEventListener('error',()=>{framePending=false;});
setInterval(()=>{if(!framePending){framePending=true;f.src='/frame.png?t='+Date.now()}},500);
let statusRequestPending=false;
async function refreshSystemStatus(){
  if(statusRequestPending)return;
  statusRequestPending=true;
  try{
    const payload=await (await fetch('/status.json?t='+Date.now(),{signal:AbortSignal.timeout(2000)})).json(), s=payload.status||{}, failed=s.failed_gates||[];
    const timing=s.source_timing||{}, timingAge=Number(s.source_timing_receipt_age_sec);
    const timingOk=payload.source_timing_fresh===true && payload.status_receipt_age_sec!==null && Number(payload.status_receipt_age_sec)<=0.5 && !(s.failed_gates||[]).includes('source_fresh');
    const ageText=v=>typeof v==='number' && Number.isFinite(v)?v.toFixed(3)+' s':'无数据';
    const timingEl=document.getElementById('source-timing-status');
    timingEl.textContent=`传感器采集延迟：里程计 ${ageText(timing.odom_source_age_sec)} | 点云 ${ageText(timing.cloud_source_age_sec)} | 往返 ${ageText(timing.round_trip_sec)} | ${timingOk?'正常':'已过期或未就绪，导航禁止执行'}`;
    timingEl.style.background=timingOk?'#e7f6ea':'#fde2e2';
    const task=payload.navigation_task_state||'idle', nav=payload.navigation_state||'UNKNOWN';
    const order=payload.reviewed_queue_order||[], qi=Number(payload.reviewed_queue_index||0), qs=payload.reviewed_queue_state||'disabled', completed=(payload.reviewed_queue_history||[]).map(x=>x.object_id).join(' → ');
    const ig=payload.inspection_gate_state||'disabled', ip=payload.inspection_pending_object_id||'', ih=payload.inspection_hold_status||{}, is=payload.inspection_status||{};
    const rs=payload.recovery_state||'disabled', ra=Number(payload.recovery_attempts||0), rm=Number(payload.recovery_maximum_attempts||0);
    const vs=payload.vla_handoff_state||'disabled', ve=payload.vla_failure_reason||'', vp=Boolean(payload.vla_navigation_port_ready), vn=Boolean(payload.vla_handoff_after_navigation_only);
    const ap=payload.accepted_pose||[], rv=payload.recorded_viewpoints||{};
    currentPose.textContent=ap.length===3?`${timingOk && payload.accepted_pose_age_sec!==null && Number(payload.accepted_pose_age_sec)<=0.5?"当前位姿":"历史位姿（已过期）"}\nx=${Number(ap[0]).toFixed(3)}  y=${Number(ap[1]).toFixed(3)}  yaw=${Number(ap[2]*180/Math.PI).toFixed(1)}°\nglobal inflation radius=${Number(payload.global_inflation_radius_m||0).toFixed(2)} m`:'Current accepted pose: unavailable';
    const formatVp=(name)=>{const p=rv[name]||[];return p.length===3?`${name}: [${Number(p[0]).toFixed(3)}, ${Number(p[1]).toFixed(3)}, ${Number(p[2]*180/Math.PI).toFixed(1)}°]`:`${name}: unavailable`;};
    viewpointStatus.textContent=`${formatVp('table_2')}\n${formatVp('table_1')}\nrecording=${Boolean(payload.viewpoint_recording_enabled)}`;
    queueStatus.textContent=`审核队列：${order.join(' → ')||'disabled'} | 当前 ${Math.min(qi+1,order.length||1)}/${order.length||0} | 状态 ${qs} | 已完成 ${completed||'无'} | 实际行走 ${Number(payload.walked_path_total_distance_m||0).toFixed(2)} m`;
    inspectionStatus.textContent=vn?'相机/细检/6D：本轮VLA顺序联调已显式关闭':`细检门：${ig}${ip?' | 当前 '+ip:''}${ih.phase?' | HOLD '+ih.phase:''}${is.state?' | worker '+is.state:''}${payload.inspection_error?' | ERROR '+payload.inspection_error:''}`;
    inspectionStatus.style.cssText=(ig==='blocked'||payload.inspection_error)?'background:#fde2e2;color:#9b111e;border:4px solid #dc2626':((ip||ih.hold_position_required===true)?'background:#fff3cd;color:#7a4b00;border:4px solid #ffb000':'background:#e7f6ea;color:#146b2d;border:3px solid #43a047');
    recoveryStatus.textContent=`定位恢复：${rs} | 自动尝试 ${ra}/${rm}${payload.recovery_reason?' | '+payload.recovery_reason:''}`;
    recoveryStatus.style.cssText=(rs==='manual_relocalization_required')?'background:#fde2e2;color:#9b111e;border:4px solid #dc2626':((rs==='idle'||rs==='disabled')?'background:#e7f6ea;color:#146b2d;border:3px solid #43a047':'background:#fff3cd;color:#7a4b00;border:4px solid #ffb000');
    vlaStatus.textContent=`VLA对接：${payload.vla_handoff_enabled?'启用':'关闭'} | ${vs} | navigation_port_ready=${vp}${vn?' | camera=disabled':''}${ve?' | '+ve:''}`;
    vlaStatus.style.cssText=ve?'background:#fde2e2;color:#9b111e;border:4px solid #dc2626':((vs==='waiting_nav_done_subscriber'||vs==='waiting_grasp_done'||vs==='grasp_done_received')?'background:#fff3cd;color:#7a4b00;border:4px solid #ffb000':'background:#e7f6ea;color:#146b2d;border:3px solid #43a047');
    if(task==='inspection_hold'){goalStatus.style.cssText='background:#fff3cd;color:#7a4b00;border:4px solid #ffb000';goalStatus.textContent=`已到达，细检 HOLD：${ip||'等待 inspection_completed'}`;}
    else if(task==='inspection_completed'){goalStatus.style.cssText='background:#d8f5df;color:#08752b;border:4px solid #16a34a';goalStatus.textContent='✓ 导航与细检队列全部完成';}
    else if(task==='queue_completed_by_operator'){goalStatus.style.cssText='background:#dbeafe;color:#124a91;border:3px solid #3b82f6';goalStatus.textContent='导航队列已由操作者结束；未声明细检完成';}
    else if(task==='relocalizing'){goalStatus.style.cssText='background:#fff3cd;color:#7a4b00;border:4px solid #ffb000';goalStatus.textContent='定位退化：导航已暂停，正在自动重定位';}
    else if(task==='relocalization_recovered_review_required'){goalStatus.style.cssText='background:#dbeafe;color:#124a91;border:4px solid #3b82f6';goalStatus.textContent='重定位已稳定恢复；请人工审核并点击 Approve localization';}
    else if(task==='manual_relocalization_required'){goalStatus.style.cssText='background:#fde2e2;color:#9b111e;border:4px solid #dc2626';goalStatus.textContent='自动重定位未恢复；请重新点击粗位置和朝向';}
    else if(task==='viewpoint_recorded_locked'){goalStatus.style.cssText='background:#f0eaff;color:#4c2a85;border:4px solid #7b61b8';goalStatus.textContent='当前姿态已记录为观测点；导航保持锁定，请重新加载队列';}
    else if(payload.goal_reached===true){goalStatus.style.cssText='background:#d8f5df;color:#08752b;border:4px solid #16a34a';goalStatus.textContent='✓ 已到达目标 / GOAL REACHED（导航已自动锁定）';}
    else if(task==='position_reached_yaw_incomplete'){goalStatus.style.cssText='background:#fff3cd;color:#7a4b00;border:4px solid #ffb000';goalStatus.textContent=`位置已到达，但朝向未完成：误差 ${Number(payload.goal_final_yaw_error_deg||0).toFixed(1)}°（已锁定）`;}
    else if(task==='automatic_transition_settle'){goalStatus.style.cssText='background:#e8f2ff;color:#124a91;border:4px solid #3b82f6';goalStatus.textContent='中继点已到达；短暂停稳后将自动前往下一点（无需 Arm / Execute）';}
    else if(task==='automatic_transition_armed_waiting_ready'){goalStatus.style.cssText='background:#fff3cd;color:#7a4b00;border:4px solid #ffb000';goalStatus.textContent='中继自动续航已自动 Arm；正在解除本地软件急停并等待 Gateway / Token 就绪';}
    else if(task==='automatic_transition_waiting_ready'){goalStatus.style.cssText='background:#fff3cd;color:#7a4b00;border:4px solid #ffb000';goalStatus.textContent=`中继自动续航正在等待安全门：${payload.navigation_abort_reason||'Gateway / Token readiness'}`;}
    else if(task==='automatic_transition_dispatching'){goalStatus.style.cssText='background:#e8f2ff;color:#124a91;border:4px solid #3b82f6';goalStatus.textContent='中继安全门通过；正在自动下发下一段';}
    else if(task==='automatic_transition_blocked'){goalStatus.style.cssText='background:#fde2e2;color:#9b111e;border:4px solid #dc2626';goalStatus.textContent=`中继自动续航已安全锁定：${payload.navigation_abort_reason||'safety gate failed'}`;}
    else if(task==='waiting_operator_confirmation'){goalStatus.style.cssText='background:#dbeafe;color:#124a91;border:4px solid #3b82f6';goalStatus.textContent='table2细检/6D已完成；点击 Operator continue 后自动进入中继链';}
    else if(task==='waiting_operator_or_vla'){goalStatus.style.cssText='background:#fff3cd;color:#7a4b00;border:4px solid #ffb000';goalStatus.textContent='table2保持锁定：等待VLA握手/成功，或由操作者手动放行';}
    else if(task==='waiting_vla_grasp_done'){goalStatus.style.cssText='background:#fff3cd;color:#7a4b00;border:4px solid #ffb000';goalStatus.textContent=vn?'已发送 /nav_done=true；相机已关闭，等待VLA任务完成 /grasp_done=true':'已发送 /nav_done=true；6D持续同步，等待 /grasp_done=true';}
    else if(task==='waiting_vla_navigation_port_ready'){goalStatus.style.cssText='background:#fff3cd;color:#7a4b00;border:4px solid #ffb000';goalStatus.textContent='VLA已报告任务完成；等待194:5556归还导航转发器';}
    else if(task==='aborted'){goalStatus.style.cssText='background:#fde2e2;color:#9b111e;border:4px solid #dc2626';goalStatus.textContent=`导航中止 / ABORTED：${payload.navigation_abort_reason||'gateway rejected the active goal'}`;}
    else if(task==='ready_timeout'){goalStatus.style.cssText='background:#fde2e2;color:#9b111e;border:4px solid #dc2626';goalStatus.textContent=`执行等待超时 / READY TIMEOUT（已撤销 Arm）：${payload.navigation_abort_reason||'gateway/token not ready'}`;}
    else if(task==='stalled'){goalStatus.style.cssText='background:#fde2e2;color:#9b111e;border:4px solid #dc2626';goalStatus.textContent=`导航停滞 / NO PROGRESS：${payload.navigation_abort_reason||'10 seconds without progress'}`;}
    else if(task==='timed_out'){goalStatus.style.cssText='background:#fde2e2;color:#9b111e;border:4px solid #dc2626';goalStatus.textContent=`导航超时 / GOAL TIMEOUT（已锁定）：${payload.navigation_abort_reason||'goal timeout'}`;}
    else if(task==='navigating'){goalStatus.style.cssText='background:#fff3cd;color:#7a4b00;border:3px solid #ffb000';goalStatus.textContent=`导航中 / NAVIGATING — ${nav}`;}
    else if(task==='previewed'){goalStatus.style.cssText='background:#dbeafe;color:#124a91;border:3px solid #3b82f6';goalStatus.textContent='目标路线已预览；Arm 后可执行';}
    else if(task==='cancelled'||task==='locked'){goalStatus.style.cssText='background:#e9edf2;color:#34495e;border:3px solid #9aa7b2';goalStatus.textContent='导航已锁定 / LOCKED';}
    else{goalStatus.style.cssText='background:#e9edf2;color:#34495e;border:3px solid #9aa7b2';goalStatus.textContent=`导航任务：${task} — ${nav}`;}
    if(s.initialized===true){systemStatus.style.color='#168000';systemStatus.textContent=`LOCALIZATION ACCEPTED | score=${Number(s.score||0).toFixed(3)} | gateway_ready=${payload.gateway_ready} | token_ready=${Boolean((payload.token_adapter_status||{}).ready)} | token_status_age=${payload.token_adapter_status_age_sec}`;}
    else if(failed.length===1 && failed[0]==='motion_excitation'){
      systemStatus.style.color='#d06000';systemStatus.textContent=`GEOMETRY PASSED. ACTION REQUIRED: manually rotate 10-15 deg, stop briefly, then return. Observed yaw span=${Number(s.initial_odom_yaw_span_deg||0).toFixed(2)} deg; required >=8 deg.`;
    }else{systemStatus.style.color='#a04000';systemStatus.textContent=`UNCOMMITTED | failed_gates=${failed.join(', ')} | ${s.reason||'waiting'}`;}
  }catch(error){systemStatus.style.color='#b00020';systemStatus.textContent='状态连接中断；地图位置为最后记录：'+error;const t=document.getElementById('source-timing-status');t.textContent='定位状态不可用，禁止据此执行';t.style.background='#fde2e2';}
  finally{statusRequestPending=false;}
}
setInterval(refreshSystemStatus,1000);refreshSystemStatus();
</script>
</div>""".encode("utf-8")


def make_handler(node: LocalizationView):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            png, status = node.snapshot()
            if self.path.startswith("/frame.png"):
                payload, content_type = png, "image/png"
            elif self.path.startswith("/status.json"):
                payload = json.dumps(status, ensure_ascii=False, indent=2).encode()
                content_type = "application/json; charset=utf-8"
            elif self.path == "/" or self.path.startswith("/?"):
                payload, content_type = INDEX, "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            if self.path not in {
                "/set-initial-pose",
                "/set-facing-support-pose",
                "/set-shadow-goal",
                "/set-agent-world-goal",
                "/begin-agent-inspection",
                "/approve-localization",
                "/arm-navigation",
                "/execute-shadow-goal",
                "/lock-navigation",
                "/recover-current-leg",
                "/load-reviewed-queue",
                "/continue-reviewed-queue",
                "/record-current-viewpoint",
                "/clear-walked-path",
            }:
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 4096:
                    raise ValueError("invalid request size")
                value = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/set-initial-pose":
                    result = node.publish_initial_pose_from_pixels(
                        list(value.get("position_px") or []),
                        list(value.get("direction_px") or []),
                    )
                elif self.path == "/set-facing-support-pose":
                    result = node.publish_pose_facing_support_from_pixel(
                        list(value.get("position_px") or [])
                    )
                elif self.path == "/set-shadow-goal":
                    result = node.plan_shadow_goal_from_pixel(
                        list(value.get("goal_px") or []),
                        direction_pixel=list(value.get("direction_px") or []),
                        require_final_orientation=bool(
                            value.get("require_final_orientation", False)
                        ),
                    )
                elif self.path == "/set-agent-world-goal":
                    result = node.plan_agent_world_goal(value)
                elif self.path == "/begin-agent-inspection":
                    result = node.begin_agent_inspection(value)
                elif self.path == "/approve-localization":
                    result = node.approve_localization()
                elif self.path == "/arm-navigation":
                    result = node.arm_navigation()
                elif self.path == "/execute-shadow-goal":
                    result = node.execute_shadow_goal()
                elif self.path == "/recover-current-leg":
                    result = node.recover_current_reviewed_leg(
                        str(value.get("confirmation") or "")
                    )
                elif self.path == "/load-reviewed-queue":
                    result = node.prepare_reviewed_queue()
                elif self.path == "/continue-reviewed-queue":
                    result = node.continue_reviewed_queue_by_operator(
                        str(value.get("confirmation") or "")
                    )
                elif self.path == "/record-current-viewpoint":
                    result = node.record_current_pose_as_viewpoint(
                        str(value.get("object_id") or ""),
                        str(value.get("confirmation") or ""),
                    )
                elif self.path == "/clear-walked-path":
                    result = node.clear_walked_path()
                else:
                    result = node.lock_navigation()
                payload = json.dumps(result).encode("utf-8")
                code = 200
            except Exception as error:
                payload = json.dumps({"error": str(error)}).encode("utf-8")
                code = 400
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            return

    return Handler


def main() -> int:
    args = parse_args()
    rclpy.init()
    node = LocalizationView(args)
    server = ThreadingHTTPServer((args.bind, args.port), make_handler(node))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    print(f"Localization review: http://{args.bind}:{args.port}", flush=True)
    print(f"Latest PNG: {node.output_dir / 'latest.png'}", flush=True)
    stop_requested = threading.Event()

    def stop(*_):
        stop_requested.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        while rclpy.ok() and not stop_requested.is_set():
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        stop_requested.set()
    finally:
        server.shutdown()
        server.server_close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
