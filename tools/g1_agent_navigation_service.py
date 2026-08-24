#!/usr/bin/env python3
"""Agent-facing HTTP bridge for the reviewed G1 fixed-map workflow.

The bridge never talks to SONIC, the Token adapter, or the camera device.  It
uses the safety-reviewed 9882 API for navigation and exposes snapshots produced
by the single-owner RGB-D pipeline.  VLA topics and processes are intentionally
outside this service.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
import hashlib
import json
import math
import mimetypes
import os
from pathlib import Path
import signal
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


DOOR_APPROACH_XYT = [3.653832809989912, 6.334157606471382, 2.7083544235256447]
DOOR_EXIT_XYT = [4.18386295816721, 7.799881831115017, 2.7083544235256447]
TABLE1_XYT = [3.0873798986272165, 8.279995338440145, 1.175238157458919]
DOOR_PATH_HEADING_DEG = 70.11917060162189
DOOR_BODY_YAW_DEG = 155.17727789360652
TERMINAL_NAVIGATION_STATES = {
    "aborted",
    "blocked",
    "cancelled",
    "locked",
    "ready_timeout",
    "stalled",
    "timed_out",
}


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def load_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")


def graph_nodes(graph: dict[str, Any]) -> dict[str, dict[str, Any]]:
    nodes = graph.get("nodes")
    if isinstance(nodes, dict):
        return nodes
    converted: dict[str, dict[str, Any]] = {}
    if isinstance(nodes, list):
        for node in nodes:
            if not isinstance(node, dict):
                continue
            node_id = str(node.get("node_id") or node.get("object_id") or "")
            if node_id:
                converted[node_id] = node
    graph["nodes"] = converted
    return converted


def add_narrow_door_contract(graph: dict[str, Any]) -> dict[str, Any]:
    """Return an Agent view with a traversable door semantic node.

    The frozen reviewed graph is never modified.  The node describes a route
    affordance rather than claiming visually measured door geometry.
    """

    result = copy.deepcopy(graph)
    nodes = graph_nodes(result)
    center = [
        0.5 * (DOOR_APPROACH_XYT[0] + DOOR_EXIT_XYT[0]),
        0.5 * (DOOR_APPROACH_XYT[1] + DOOR_EXIT_XYT[1]),
        1.0,
    ]
    nodes["door_1"] = {
        "node_id": "door_1",
        "object_id": "door_1",
        "class_name": "door",
        "semantic_role": "narrow_traversable_passage",
        "parent_id": "floor_0",
        "parent_relation": "on",
        "children": [],
        "is_part": False,
        "center": center,
        "bbox_min": [center[0] - 0.45, center[1] - 0.15, 0.0],
        "bbox_max": [center[0] + 0.45, center[1] + 0.15, 2.0],
        "nav_pose": DOOR_APPROACH_XYT,
        "confidence": 1.0,
        "evidence": {
            "source": "operator_reviewed_navigation_contract",
            "geometry_is_route_annotation": True,
            "traversable": True,
            "navigation_contract": {
                "sequence": ["door_approach", "door_lateral_exit"],
                "door_approach": {
                    "goal_xyt": DOOR_APPROACH_XYT,
                    "motion_mode": "forward_path",
                    "require_final_orientation": True,
                },
                "door_lateral_exit": {
                    "goal_xyt": DOOR_EXIT_XYT,
                    "motion_mode": "lateral_path_aligned",
                    "require_final_orientation": True,
                },
                "path_heading_deg": DOOR_PATH_HEADING_DEG,
                "body_yaw_deg": DOOR_BODY_YAW_DEG,
                "after_exit_motion_mode": "forward_path",
                "one_command_per_leg": True,
            },
        },
    }
    floor = nodes.get("floor_0")
    if isinstance(floor, dict):
        children = floor.setdefault("children", [])
        if isinstance(children, list) and "door_1" not in children:
            children.append("door_1")
    edges = result.setdefault("edges", [])
    if isinstance(edges, list) and not any(
        isinstance(edge, dict) and edge.get("child_id") == "door_1"
        for edge in edges
    ):
        edges.append(
            {
                "child_id": "door_1",
                "parent_id": "floor_0",
                "relation": "on",
                "confidence": 1.0,
                "evidence": {"source": "operator_reviewed_navigation_contract"},
            }
        )
    result["agent_navigation_contract"] = {
        "schema_version": "dream/g1-agent-navigation-contract/v1",
        "map_frame": "map",
        "narrow_door_object_id": "door_1",
        "table2_to_table1": [
            {"semantic_target": "door_1", "phase": "door_approach", "motion_mode": "forward_path"},
            {"semantic_target": "door_1", "phase": "door_lateral_exit", "motion_mode": "lateral_path_aligned"},
            {"semantic_target": "table_1", "phase": "table1_approach", "motion_mode": "forward_path"},
        ],
    }
    return result


def resolve_map_image(map_yaml: Path) -> Path:
    for line in map_yaml.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("image:"):
            raw = line.split(":", 1)[1].strip().strip("'\"")
            path = Path(raw).expanduser()
            return path if path.is_absolute() else map_yaml.parent / path
    raise ValueError(f"map yaml has no image field: {map_yaml}")


def angle_error_rad(left: float, right: float) -> float:
    return abs(math.atan2(math.sin(left - right), math.cos(left - right)))


class AgentBridge:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.output_dir = args.output_dir.expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.map_yaml = args.map_yaml.expanduser().resolve()
        self.map_image = resolve_map_image(self.map_yaml).resolve()
        self.base_graph = args.base_graph.expanduser().resolve()
        self.fine_graph = args.fine_graph.expanduser().resolve()
        self.camera_rgb = args.camera_rgb.expanduser().resolve()
        self.camera_depth = args.camera_depth.expanduser().resolve()
        self.camera_intrinsics = args.camera_intrinsics.expanduser().resolve()
        raw_six_d_control_file = getattr(args, "six_d_control_file", None)
        self.six_d_control_file = (
            raw_six_d_control_file.expanduser().resolve()
            if raw_six_d_control_file is not None
            else self.output_dir / "six_d_sync_control.json"
        )
        self.lock = threading.RLock()
        self.dispatch_lock = threading.Lock()
        self.commands: dict[str, dict[str, Any]] = {}
        self.active_command_id = ""
        self.six_d_session = {
            "active": False,
            "target_object_id": "",
            "inspection_command_id": "",
            "activated_wall_time": None,
            "deactivated_wall_time": None,
            "deactivation_reason": "not_initialized",
        }
        self.stop_event = threading.Event()
        self.agent_graph_path = self.output_dir / "agent_scene_graph_latest.json"
        self.agent_map_yaml = self.output_dir / "map.yaml"
        self.map_sha256 = hashlib.sha256(self.map_image.read_bytes()).hexdigest()
        self._write_agent_map_yaml()
        self._refresh_agent_graph()
        self._persist_state()

    def _now(self) -> str:
        return datetime.now().isoformat(timespec="milliseconds")

    def _write_agent_map_yaml(self) -> None:
        lines = self.map_yaml.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if line.strip().startswith("image:"):
                prefix = line[: len(line) - len(line.lstrip())]
                lines[index] = f"{prefix}image: map.pgm"
                break
        else:
            raise ValueError(f"map yaml has no image field: {self.map_yaml}")
        self.agent_map_yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _refresh_agent_graph(self) -> dict[str, Any]:
        source = self.fine_graph if self.fine_graph.is_file() else self.base_graph
        graph = load_json(source, {})
        if not isinstance(graph, dict) or not graph.get("nodes"):
            raise ValueError(f"scene graph is unavailable or invalid: {source}")
        result = add_narrow_door_contract(graph)
        result["agent_graph_source"] = str(source)
        result["agent_graph_generated_at"] = self._now()
        atomic_json(self.agent_graph_path, result)
        return result

    def _persist_state(self) -> None:
        with self.lock:
            value = {
                "schema_version": "dream/g1-agent-bridge-state/v1",
                "updated_at": self._now(),
                "motion_authorized": bool(self.args.motion_authorized),
                "active_command_id": self.active_command_id,
                "six_d_session": copy.deepcopy(self.six_d_session),
                "commands": copy.deepcopy(self.commands),
            }
        atomic_json(self.output_dir / "state_latest.json", value)
        atomic_json(
            self.six_d_control_file,
            {
                "schema_version": "dream/object-state-session-gate/v1",
                "updated_at": self._now(),
                **copy.deepcopy(value["six_d_session"]),
                "motion_command_published": False,
            },
        )

    def _web_json(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = self.args.web_url.rstrip("/") + path
        data = None
        method = "GET"
        headers: dict[str, str] = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            method = "POST"
            headers["Content-Type"] = "application/json"
        request = Request(url, data=data, method=method, headers=headers)
        try:
            with urlopen(request, timeout=float(self.args.web_timeout_sec)) as response:
                value = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"9882 rejected {path}: HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"9882 unavailable for {path}: {exc}") from exc
        if not isinstance(value, dict):
            raise RuntimeError(f"9882 returned a non-object for {path}")
        return value

    def web_status(self) -> dict[str, Any]:
        return self._web_json("/status.json")

    def _set_command(self, command_id: str, **updates: Any) -> None:
        with self.lock:
            command = self.commands.setdefault(command_id, {"command_id": command_id})
            command.update(updates)
            command["updated_at"] = self._now()
            command["updated_wall_time"] = time.time()
        append_jsonl(
            self.output_dir / "command_events.jsonl",
            {"recorded_at": self._now(), "command_id": command_id, **updates},
        )
        self._persist_state()

    def _command_cancelled(self, command_id: str) -> bool:
        with self.lock:
            return self.commands.get(command_id, {}).get("state") == "cancelled"

    def _deactivate_six_d(self, reason: str) -> None:
        with self.lock:
            if self.six_d_session.get("active"):
                self.six_d_session["active"] = False
                self.six_d_session["deactivated_wall_time"] = time.time()
                self.six_d_session["deactivation_reason"] = reason
        self._persist_state()

    def _successful_door_phase(self, task_id: str, phase: str) -> bool:
        if not task_id:
            return False
        expected_mode = {
            "door_approach": "forward_path",
            "door_lateral_exit": "lateral_path_aligned",
        }[phase]
        expected_goal = (
            DOOR_APPROACH_XYT if phase == "door_approach" else DOOR_EXIT_XYT
        )
        with self.lock:
            return any(
                item.get("kind") == "navigation"
                and item.get("state") == "succeeded"
                and item.get("task_id") == task_id
                and item.get("target_id") == "door_1"
                and item.get("motion_mode") == expected_mode
                and str(item.get("route_phase") or phase) == phase
                and isinstance(item.get("goal_xyt"), list)
                and len(item["goal_xyt"]) == 3
                and math.hypot(
                    float(item["goal_xyt"][0]) - expected_goal[0],
                    float(item["goal_xyt"][1]) - expected_goal[1],
                ) <= 0.15
                for item in self.commands.values()
            )

    def _robot_is_before_reviewed_door_exit(self) -> bool:
        """Fail closed when the accepted pose has not crossed the reviewed door."""

        status = self.web_status()
        pose = status.get("accepted_pose")
        if not isinstance(pose, list) or len(pose) < 2:
            raise ValueError(
                "accepted map pose is unavailable; refusing direct table_1 navigation"
            )
        px, py = float(pose[0]), float(pose[1])
        dx = DOOR_EXIT_XYT[0] - DOOR_APPROACH_XYT[0]
        dy = DOOR_EXIT_XYT[1] - DOOR_APPROACH_XYT[1]
        denominator = dx * dx + dy * dy
        progress = (
            (px - DOOR_APPROACH_XYT[0]) * dx
            + (py - DOOR_APPROACH_XYT[1]) * dy
        ) / denominator
        # The exit waypoint itself is progress=1.  Requiring 0.75 tolerates
        # localization noise while still rejecting a direct path from table2
        # or the outside door-approach region.
        return progress < 0.75

    def submit_navigation(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.args.motion_authorized:
            raise ValueError("Agent motion is disabled by workflow startup policy")
        command_id = str(payload.get("command_id") or "").strip()
        if not command_id:
            raise ValueError("command_id is required")
        raw_goal = payload.get("goal_xyt")
        if not isinstance(raw_goal, list) or len(raw_goal) != 3:
            raise ValueError("goal_xyt must be [x, y, yaw_rad] in map frame")
        goal = [float(value) for value in raw_goal]
        if not all(math.isfinite(value) for value in goal):
            raise ValueError("goal_xyt components must be finite")
        motion_mode = str(payload.get("motion_mode") or "forward_path")
        if motion_mode not in {"forward_path", "lateral_path_aligned"}:
            raise ValueError("unsupported motion_mode")
        task_id = str(payload.get("task_id") or "")
        target_id = str(payload.get("target_id") or "")
        route_phase = str(payload.get("route_phase") or "")
        if route_phase not in {
            "",
            "door_approach",
            "door_lateral_exit",
            "table1_approach",
        }:
            raise ValueError("unsupported route_phase")
        if route_phase == "door_approach":
            if target_id != "door_1" or motion_mode != "forward_path":
                raise ValueError(
                    "door_approach requires door_1 with forward_path"
                )
            if math.hypot(
                goal[0] - DOOR_APPROACH_XYT[0], goal[1] - DOOR_APPROACH_XYT[1]
            ) > 0.15 or angle_error_rad(
                goal[2], DOOR_APPROACH_XYT[2]
            ) > math.radians(10.0):
                raise ValueError(
                    "door_approach goal differs from the reviewed contract"
                )
        if motion_mode == "lateral_path_aligned":
            if target_id != "door_1":
                raise ValueError("lateral mode is restricted to reviewed door_1")
            if math.hypot(
                goal[0] - DOOR_EXIT_XYT[0], goal[1] - DOOR_EXIT_XYT[1]
            ) > 0.15 or angle_error_rad(goal[2], DOOR_EXIT_XYT[2]) > math.radians(10.0):
                raise ValueError(
                    "lateral door goal differs from the reviewed door exit contract"
                )
            if not task_id:
                raise ValueError("task_id is required for the lateral door sequence")
            if route_phase not in {"", "door_lateral_exit"}:
                raise ValueError(
                    "lateral door crossing requires route_phase=door_lateral_exit"
                )
            if not self._successful_door_phase(task_id, "door_approach"):
                raise ValueError(
                    "reviewed door approach must succeed before lateral crossing"
                )
        if target_id == "table_1":
            if motion_mode != "forward_path":
                raise ValueError("table_1 approach requires forward_path")
            if route_phase not in {"", "table1_approach"}:
                raise ValueError(
                    "table_1 requires route_phase=table1_approach"
                )
            if math.hypot(
                goal[0] - TABLE1_XYT[0], goal[1] - TABLE1_XYT[1]
            ) > 0.25:
                raise ValueError(
                    "table_1 goal differs from the reviewed observation pose"
                )
            if (
                self._robot_is_before_reviewed_door_exit()
                and not self._successful_door_phase(task_id, "door_lateral_exit")
            ):
                raise ValueError(
                    "reviewed door approach and lateral crossing must succeed "
                    "under the same task_id before table_1 navigation"
                )
        with self.lock:
            prior = self.commands.get(command_id)
            if prior is not None:
                return copy.deepcopy(prior)
            if self.active_command_id:
                active = self.commands.get(self.active_command_id, {})
                if active.get("state") not in {"succeeded", "failed", "cancelled"}:
                    raise ValueError(
                        f"command {self.active_command_id} is still active"
                    )
            self.active_command_id = command_id
        self._deactivate_six_d(f"next_navigation:{command_id}")
        command = {
            "schema_version": "dream/g1-agent-command/v1",
            "kind": "navigation",
            "command_id": command_id,
            "task_id": task_id,
            "target_id": target_id,
            "route_phase": route_phase,
            "leg_index": payload.get("leg_index"),
            "goal_xyt": goal,
            "frame_id": str(payload.get("frame_id") or "map"),
            "motion_mode": motion_mode,
            "require_final_orientation": bool(
                payload.get("require_final_orientation", True)
            ),
            "state": "accepted",
            "created_at": self._now(),
            "created_wall_time": time.time(),
        }
        with self.lock:
            self.commands[command_id] = command
        self._persist_state()
        threading.Thread(
            target=self._run_navigation,
            args=(command_id,),
            daemon=True,
            name=f"agent-nav-{command_id}",
        ).start()
        return copy.deepcopy(command)

    @staticmethod
    def _token_ready(status: dict[str, Any]) -> bool:
        token = status.get("token_adapter_status")
        return bool(isinstance(token, dict) and token.get("ready") is True)

    def _run_navigation(self, command_id: str) -> None:
        try:
            with self.lock:
                command = copy.deepcopy(self.commands[command_id])
            approval_deadline = time.monotonic() + float(
                self.args.operator_approval_wait_sec
            )
            self._set_command(command_id, state="waiting_operator_approval")
            while not self.stop_event.is_set():
                if self._command_cancelled(command_id):
                    return
                status = self.web_status()
                localization = status.get("status") or {}
                if (
                    localization.get("initialized") is True
                    and status.get("localization_approved") is True
                ):
                    break
                if time.monotonic() >= approval_deadline:
                    raise RuntimeError(
                        "operator localization approval was not available within "
                        f"{self.args.operator_approval_wait_sec:.1f}s"
                    )
                time.sleep(0.25)
            plan_payload = {
                key: command.get(key)
                for key in (
                    "command_id", "task_id", "target_id", "leg_index",
                    "goal_xyt", "frame_id", "motion_mode",
                    "require_final_orientation", "route_phase",
                )
            }
            self._set_command(command_id, state="planning")
            while not self.stop_event.is_set():
                if self._command_cancelled(command_id):
                    return
                try:
                    plan = self._web_json("/set-agent-world-goal", plan_payload)
                    break
                except RuntimeError as exc:
                    retryable = any(
                        token in str(exc).lower()
                        for token in (
                            "localization",
                            "stale",
                            "approve localization",
                        )
                    )
                    if not retryable or time.monotonic() >= approval_deadline:
                        raise
                    self._set_command(
                        command_id,
                        state="waiting_localization_freshness",
                        wait_reason=str(exc),
                    )
                    time.sleep(0.25)
            self._set_command(command_id, state="arming", plan=plan)
            deadline = time.monotonic() + float(self.args.ready_wait_sec)
            arm_attempts = 0
            while not self.stop_event.is_set():
                if self._command_cancelled(command_id):
                    return
                status = self.web_status()
                localization = status.get("status") or {}
                current_plan = status.get("shadow_navigation_plan") or {}
                if str(current_plan.get("agent_command_id") or "") != command_id:
                    raise RuntimeError(
                        "9882 current plan changed while waiting to arm Agent navigation"
                    )
                localization_available = bool(
                    localization.get("initialized") is True
                    and status.get("localization_approved") is True
                )
                if localization_available and status.get("navigation_armed") is not True:
                    try:
                        with self.dispatch_lock:
                            if self._command_cancelled(command_id):
                                return
                            self._web_json("/arm-navigation", {})
                        arm_attempts += 1
                        self._set_command(
                            command_id,
                            state="waiting_safety_ready",
                            arm_attempts=arm_attempts,
                        )
                    except RuntimeError as exc:
                        self._set_command(
                            command_id,
                            state="waiting_localization_or_safety_recovery",
                            wait_reason=str(exc),
                            arm_attempts=arm_attempts,
                        )
                if (
                    localization_available
                    and status.get("navigation_armed") is True
                    and status.get("gateway_ready") is True
                    and self._token_ready(status)
                ):
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        "automatic Arm/localization/Gateway/Token did not become ready "
                        f"within {self.args.ready_wait_sec:.1f}s"
                    )
                time.sleep(0.2)
            with self.dispatch_lock:
                if self._command_cancelled(command_id):
                    return
                dispatch = self._web_json("/execute-shadow-goal", {})
            self._set_command(command_id, state="navigating", dispatch=dispatch)
            deadline = time.monotonic() + float(self.args.navigation_timeout_sec)
            while not self.stop_event.is_set():
                if self._command_cancelled(command_id):
                    return
                status = self.web_status()
                plan = status.get("shadow_navigation_plan") or {}
                if str(plan.get("agent_command_id") or "") != command_id:
                    raise RuntimeError("9882 current plan changed during Agent navigation")
                task_state = str(status.get("navigation_task_state") or "")
                if status.get("goal_reached") is True and not status.get("goal_in_flight"):
                    self._set_command(
                        command_id,
                        state="succeeded",
                        result={
                            "success": True,
                            "goal_xyt": command["goal_xyt"],
                            "accepted_pose": status.get("accepted_pose"),
                            "navigation_task_state": task_state,
                            "completed_at": self._now(),
                        },
                    )
                    return
                if task_state in TERMINAL_NAVIGATION_STATES:
                    raise RuntimeError(
                        str(status.get("navigation_abort_reason") or task_state)
                    )
                if time.monotonic() >= deadline:
                    raise RuntimeError("Agent navigation result wait timed out")
                time.sleep(0.25)
        except Exception as exc:
            if self._command_cancelled(command_id):
                return
            self._set_command(
                command_id,
                state="failed",
                error=str(exc),
                result={"success": False, "reason": str(exc)},
            )
        finally:
            with self.lock:
                if self.active_command_id == command_id:
                    self.active_command_id = ""
            self._persist_state()

    def submit_inspection(self, payload: dict[str, Any]) -> dict[str, Any]:
        command_id = str(payload.get("command_id") or "").strip()
        navigation_command_id = str(
            payload.get("navigation_command_id") or ""
        ).strip()
        target = str(payload.get("target_object_id") or "").strip()
        if not command_id or not navigation_command_id or not target:
            raise ValueError(
                "command_id, navigation_command_id and target_object_id are required"
            )
        with self.lock:
            prior = self.commands.get(command_id)
            if prior is not None:
                return copy.deepcopy(prior)
            navigation = self.commands.get(navigation_command_id)
            if not navigation or navigation.get("state") != "succeeded":
                raise ValueError("matching Agent navigation has not succeeded")
            if self.active_command_id:
                raise ValueError(f"command {self.active_command_id} is still active")
            self.active_command_id = command_id
            self.commands[command_id] = {
                "schema_version": "dream/g1-agent-command/v1",
                "kind": "inspection",
                "command_id": command_id,
                "navigation_command_id": navigation_command_id,
                "target_object_id": target,
                "state": "accepted",
                "created_at": self._now(),
                "created_wall_time": time.time(),
            }
        self._persist_state()
        threading.Thread(
            target=self._run_inspection,
            args=(command_id,),
            daemon=True,
            name=f"agent-inspection-{command_id}",
        ).start()
        return copy.deepcopy(self.commands[command_id])

    def cancel_navigation(self, payload: dict[str, Any]) -> dict[str, Any]:
        command_id = str(payload.get("command_id") or "").strip()
        if not command_id:
            raise ValueError("command_id is required")
        with self.lock:
            command = self.commands.get(command_id)
            if not command or command.get("kind") != "navigation":
                raise ValueError("unknown navigation command_id")
            if command.get("state") in {"succeeded", "failed", "cancelled"}:
                return copy.deepcopy(command)
        self._set_command(
            command_id,
            state="cancelled",
            result={
                "success": False,
                "reason": "cancelled_by_agent",
            },
        )
        with self.dispatch_lock:
            result = self._web_json("/lock-navigation", {})
        self._set_command(
            command_id,
            state="cancelled",
            result={
                "success": False,
                "reason": "cancelled_by_agent",
                "web_lock_result": result,
            },
        )
        with self.lock:
            if self.active_command_id == command_id:
                self.active_command_id = ""
        self._persist_state()
        return copy.deepcopy(self.commands[command_id])

    def _run_inspection(self, command_id: str) -> None:
        try:
            with self.lock:
                command = copy.deepcopy(self.commands[command_id])
            started = self._web_json(
                "/begin-agent-inspection",
                {
                    "command_id": command_id,
                    "navigation_command_id": command["navigation_command_id"],
                    "target_object_id": command["target_object_id"],
                },
            )
            self._set_command(command_id, state="inspecting", start=started)
            deadline = time.monotonic() + float(self.args.inspection_timeout_sec)
            while not self.stop_event.is_set():
                status = self.web_status()
                pending = str(status.get("inspection_pending_object_id") or "")
                gate = str(status.get("inspection_gate_state") or "")
                inspection_status = status.get("inspection_status") or {}
                if (
                    not pending
                    and gate == "completed"
                    and str(inspection_status.get("target_object_id") or "")
                    in {"", command["target_object_id"]}
                ):
                    graph = self._refresh_agent_graph()
                    with self.lock:
                        self.six_d_session = {
                            "active": True,
                            "target_object_id": command["target_object_id"],
                            "inspection_command_id": command_id,
                            "activated_wall_time": time.time(),
                            "deactivated_wall_time": None,
                            "deactivation_reason": "",
                        }
                    self._set_command(
                        command_id,
                        state="succeeded",
                        result={
                            "success": True,
                            "target_object_id": command["target_object_id"],
                            "relation_graph_url": "/total_scene_graph_latest.json",
                            "relation_graph_node_count": len(graph_nodes(graph)),
                            "six_d_sync_active": True,
                            "completed_at": self._now(),
                        },
                    )
                    return
                if gate == "blocked":
                    raise RuntimeError(
                        str(status.get("inspection_error") or "fine inspection blocked")
                    )
                if time.monotonic() >= deadline:
                    raise RuntimeError("fine-inspection result wait timed out")
                time.sleep(0.5)
        except Exception as exc:
            self._set_command(
                command_id,
                state="failed",
                error=str(exc),
                result={"success": False, "reason": str(exc)},
            )
        finally:
            with self.lock:
                if self.active_command_id == command_id:
                    self.active_command_id = ""
            self._persist_state()

    def status(self) -> dict[str, Any]:
        try:
            web = self.web_status()
            web_ready = True
            web_error = ""
        except Exception as exc:
            web, web_ready, web_error = {}, False, str(exc)
        graph_source = self.fine_graph if self.fine_graph.is_file() else self.base_graph
        localization_initialized = (web.get("status") or {}).get("initialized")
        localization_approved = web.get("localization_approved")
        gateway_ready = web.get("gateway_ready")
        token_ready = self._token_ready(web)
        motion_blockers: list[str] = []
        if localization_initialized is not True:
            motion_blockers.append("localization_not_initialized")
        if localization_approved is not True:
            motion_blockers.append("localization_not_approved")
        if gateway_ready is not True:
            motion_blockers.append("gateway_not_ready")
        if token_ready is not True:
            motion_blockers.append("token_not_ready")
        if not self.args.motion_authorized:
            motion_blockers.append("agent_motion_not_authorized")
        with self.lock:
            commands = copy.deepcopy(self.commands)
            six_d = copy.deepcopy(self.six_d_session)
            active = self.active_command_id
        return {
            "schema_version": "dream/g1-agent-status/v1",
            "ok": web_ready,
            "interface_online": True,
            "world_state_available": bool(
                self.map_yaml.is_file() and graph_source.is_file()
            ),
            "motion_ready": bool(web_ready and not motion_blockers),
            "motion_blockers": motion_blockers,
            "updated_at": self._now(),
            "agent_mode": True,
            "vla_mode": False,
            "motion_authorized": bool(self.args.motion_authorized),
            "web_ready": web_ready,
            "web_error": web_error,
            "localization_initialized": localization_initialized,
            "localization_approved": localization_approved,
            "gateway_ready": gateway_ready,
            "token_ready": token_ready,
            "active_command_id": active,
            "commands": commands,
            "six_d_session": six_d,
            "scene_graph_source": str(graph_source),
            "camera": self.camera_status(),
        }

    def camera_status(self) -> dict[str, Any]:
        def describe(path: Path) -> dict[str, Any]:
            if not path.is_file():
                return {"available": False, "path": str(path)}
            stat = path.stat()
            return {
                "available": True,
                "path": str(path),
                "updated_wall_time": stat.st_mtime,
                "age_sec": max(0.0, time.time() - stat.st_mtime),
                "size_bytes": stat.st_size,
            }
        return {
            "schema_version": "dream/g1-agent-camera-status/v1",
            "ownership": "single DREAM RGB-D capture; Agent HTTP is read-only",
            "rgb": describe(self.camera_rgb),
            "depth": describe(self.camera_depth),
            "intrinsics": describe(self.camera_intrinsics),
        }


def make_handler(bridge: AgentBridge):
    class Handler(BaseHTTPRequestHandler):
        server_version = "DREAMAgentBridge/1.0"

        def _authorized(self) -> bool:
            expected = str(bridge.args.api_token or "")
            if not expected:
                return True
            return self.headers.get("Authorization", "") == f"Bearer {expected}"

        def _json(self, code: int, value: Any) -> None:
            payload = json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def _file(self, path: Path, content_type: str | None = None) -> None:
            if not path.is_file():
                self.send_error(404)
                return
            payload = path.read_bytes()
            self.send_response(200)
            self.send_header(
                "Content-Type",
                content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            )
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self) -> None:
            if not self._authorized():
                self._json(401, {"error": "unauthorized"})
                return
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                if path in {"/health", "/v1/status"}:
                    self._json(200, bridge.status())
                elif path == "/v1/world":
                    self._json(
                        200,
                        {
                            "schema_version": "dream/g1-agent-world-manifest/v1",
                            "frame_id": "map",
                            "map_sha256": bridge.map_sha256,
                            "map_yaml_url": "/map.yaml",
                            "map_image_url": "/map.pgm",
                            "relation_graph_url": "/total_scene_graph_latest.json",
                            "door_object_id": "door_1",
                            "camera_status_url": "/v1/camera/status",
                            "rgb_url": "/v1/camera/rgb",
                            "depth_url": "/v1/camera/depth",
                            "intrinsics_url": "/v1/camera/intrinsics",
                        },
                    )
                elif path == "/map.yaml":
                    self._file(bridge.agent_map_yaml, "application/x-yaml; charset=utf-8")
                elif path == "/map.pgm":
                    self._file(bridge.map_image, "image/x-portable-graymap")
                elif path == "/total_scene_graph_latest.json":
                    bridge._refresh_agent_graph()
                    self._file(bridge.agent_graph_path, "application/json; charset=utf-8")
                elif path == "/v1/camera/status":
                    self._json(200, bridge.camera_status())
                elif path == "/v1/camera/rgb":
                    self._file(bridge.camera_rgb, "image/png")
                elif path == "/v1/camera/depth":
                    self._file(bridge.camera_depth, "image/png")
                elif path == "/v1/camera/intrinsics":
                    self._file(bridge.camera_intrinsics, "application/octet-stream")
                elif path.startswith("/v1/commands/"):
                    command_id = path.rsplit("/", 1)[-1]
                    with bridge.lock:
                        command = copy.deepcopy(bridge.commands.get(command_id))
                    if command is None:
                        self._json(404, {"error": "unknown command_id"})
                    else:
                        self._json(200, command)
                elif path in {"/v1/navigation/status", "/v1/inspection/status"}:
                    command_id = (parse_qs(parsed.query).get("command_id") or [""])[0]
                    with bridge.lock:
                        command = copy.deepcopy(bridge.commands.get(command_id))
                    if command is None:
                        self._json(404, {"error": "unknown command_id"})
                    else:
                        self._json(200, command)
                else:
                    self.send_error(404)
            except Exception as exc:
                self._json(500, {"error": str(exc)})

        def do_POST(self) -> None:
            if not self._authorized():
                self._json(401, {"error": "unauthorized"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 65536:
                    raise ValueError("invalid request size")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(payload, dict):
                    raise ValueError("request body must be a JSON object")
                path = urlparse(self.path).path
                if path in {"/nav", "/v1/navigation/goals"}:
                    result = bridge.submit_navigation(payload)
                elif path == "/v1/inspection":
                    result = bridge.submit_inspection(payload)
                elif path == "/v1/navigation/cancel":
                    result = bridge.cancel_navigation(payload)
                else:
                    self.send_error(404)
                    return
                self._json(202, result)
            except ValueError as exc:
                self._json(409, {"error": str(exc)})
            except Exception as exc:
                self._json(500, {"error": str(exc)})

        def log_message(self, _format: str, *_args: Any) -> None:
            return

    return Handler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--web-url", default="http://127.0.0.1:9882")
    parser.add_argument("--web-timeout-sec", type=float, default=8.0)
    parser.add_argument("--ready-wait-sec", type=float, default=300.0)
    parser.add_argument(
        "--operator-approval-wait-sec", type=float, default=1800.0
    )
    parser.add_argument("--navigation-timeout-sec", type=float, default=900.0)
    parser.add_argument("--inspection-timeout-sec", type=float, default=900.0)
    parser.add_argument("--map-yaml", required=True, type=Path)
    parser.add_argument("--base-graph", required=True, type=Path)
    parser.add_argument("--fine-graph", required=True, type=Path)
    parser.add_argument("--camera-rgb", required=True, type=Path)
    parser.add_argument("--camera-depth", required=True, type=Path)
    parser.add_argument("--camera-intrinsics", required=True, type=Path)
    parser.add_argument("--six-d-control-file", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--api-token", default="")
    parser.add_argument("--motion-authorized", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    bridge = AgentBridge(args)
    server = ThreadingHTTPServer((args.bind, args.port), make_handler(bridge))

    def stop(_signum: int, _frame: object) -> None:
        bridge.stop_event.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    print(
        f"DREAM Agent HTTP bridge: http://{args.bind}:{args.port} "
        f"motion_authorized={args.motion_authorized}",
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        bridge.stop_event.set()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
