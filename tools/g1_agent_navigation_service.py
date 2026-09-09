#!/usr/bin/env python3
"""Agent-facing HTTP bridge for the reviewed G1 fixed-map workflow.

The bridge never talks to SONIC, the Token adapter, or the camera device.  It
uses the safety-reviewed 9882 API for navigation and exposes the reviewed map
and relation graph. In fq/reception-lan/v1 navigation-only mode it never opens
the camera, calls VLA, or owns task orchestration.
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
import subprocess
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import yaml


CONTRACT_VERSION = "fq/reception-lan/v1"
DOOR_APPROACH_XYT = [3.733075988421528, 6.215369909530748, 2.718279944258407]
DOOR_EXIT_XYT = [4.185939449618811, 7.560143924693016, 2.7689146673931306]
TABLE2_XYT = [0.9948137550501258, 1.402057782965935, -0.3193204258080712]
TABLE1_XYT = [3.0873798986272165, 8.279995338440145, 1.175238157458919]
DOOR_PATH_HEADING_DEG = 71.38863388914798
DOOR_BODY_YAW_DEG = 158.6471242734965
TERMINAL_NAVIGATION_STATES = {
    "aborted",
    "blocked",
    "cancelled",
    "locked",
    "ready_timeout",
    "stalled",
    "terminal_adjustment_stalled",
    "timed_out",
}


class AgentAPIError(ValueError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        http_status: int = 409,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.http_status = int(http_status)
        self.retryable = bool(retryable)
        self.details = dict(details or {})

    def response(self) -> dict[str, Any]:
        return {
            "success": False,
            "error": {
                "code": self.code,
                "message": str(self),
                "retryable": self.retryable,
                "details": self.details,
            },
        }


def _single_reviewed_pose(document: dict[str, Any], object_id: str) -> list[float]:
    points = (document.get("viewpoints") or {}).get(object_id) or []
    if len(points) != 1:
        raise ValueError(f"exactly one reviewed viewpoint is required for {object_id}")
    pose = points[0].get("navigation_goal_xyt")
    if not isinstance(pose, list) or len(pose) != 3:
        raise ValueError(f"invalid reviewed viewpoint for {object_id}")
    return [float(value) for value in pose]


def load_reviewed_navigation_contract(
    viewpoints_path: Path, relays_path: Path
) -> dict[str, Any]:
    viewpoints = yaml.safe_load(viewpoints_path.read_text(encoding="utf-8")) or {}
    relays = yaml.safe_load(relays_path.read_text(encoding="utf-8")) or {}
    if viewpoints.get("operator_reviewed") is not True:
        raise ValueError("inspection viewpoints are not operator reviewed")
    if relays.get("operator_reviewed") is not True:
        raise ValueError("relay waypoints are not operator reviewed")
    view_digest = str(
        ((viewpoints.get("navigation_map") or {}).get("content_sha256") or "")
    )
    relay_digest = str(
        ((relays.get("navigation_map") or {}).get("content_sha256") or "")
    )
    if len(view_digest) != 64 or view_digest != relay_digest:
        raise ValueError("reviewed viewpoints and relays are bound to different maps")
    waypoints = relays.get("waypoints") or {}
    relay2 = dict(waypoints.get("relay_2") or {})
    relay3 = dict(waypoints.get("relay_3") or {})
    relay2_pose = [float(value) for value in relay2.get("navigation_goal_xyt") or []]
    relay3_pose = [float(value) for value in relay3.get("navigation_goal_xyt") or []]
    if len(relay2_pose) != 3 or len(relay3_pose) != 3:
        raise ValueError("relay2/relay3 reviewed poses are unavailable")
    if relay2.get("arrival_yaw_rad") is not None:
        relay2_pose[2] = float(relay2["arrival_yaw_rad"])
    if relay2.get("arrival_orientation_required") is not True:
        raise ValueError("relay2 must require its reviewed arrival orientation")
    if relay3.get("motion_mode") != "lateral_path_aligned":
        raise ValueError("relay3 must retain lateral_path_aligned motion mode")
    path_heading = math.atan2(
        relay3_pose[1] - relay2_pose[1], relay3_pose[0] - relay2_pose[0]
    )
    return {
        "map_sha256": view_digest,
        "table_2": _single_reviewed_pose(viewpoints, "table_2"),
        "relay_2": relay2_pose,
        "relay_3": relay3_pose,
        "table_1": _single_reviewed_pose(viewpoints, "table_1"),
        "path_heading_deg": math.degrees(path_heading),
        "body_yaw_deg": math.degrees(relay3_pose[2]),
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


def add_narrow_door_contract(
    graph: dict[str, Any],
    *,
    table2_xyt: list[float] | None = None,
    door_approach_xyt: list[float] | None = None,
    door_exit_xyt: list[float] | None = None,
    table1_xyt: list[float] | None = None,
    path_heading_deg: float | None = None,
    body_yaw_deg: float | None = None,
) -> dict[str, Any]:
    """Return an Agent view with a traversable door semantic node.

    The frozen reviewed graph is never modified.  The node describes a route
    affordance rather than claiming visually measured door geometry.
    """

    table2_xyt = list(table2_xyt or TABLE2_XYT)
    door_approach_xyt = list(door_approach_xyt or DOOR_APPROACH_XYT)
    door_exit_xyt = list(door_exit_xyt or DOOR_EXIT_XYT)
    table1_xyt = list(table1_xyt or TABLE1_XYT)
    if path_heading_deg is None:
        path_heading_deg = math.degrees(
            math.atan2(
                door_exit_xyt[1] - door_approach_xyt[1],
                door_exit_xyt[0] - door_approach_xyt[0],
            )
        )
    if body_yaw_deg is None:
        body_yaw_deg = math.degrees(door_exit_xyt[2])
    result = copy.deepcopy(graph)
    nodes = graph_nodes(result)
    center = [
        0.5 * (door_approach_xyt[0] + door_exit_xyt[0]),
        0.5 * (door_approach_xyt[1] + door_exit_xyt[1]),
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
        "nav_pose": door_approach_xyt,
        "confidence": 1.0,
        "evidence": {
            "source": "operator_reviewed_navigation_contract",
            "geometry_is_route_annotation": True,
            "traversable": True,
            "navigation_contract": {
                "sequence": ["door_approach", "door_lateral_exit"],
                "door_approach": {
                    "goal_xyt": door_approach_xyt,
                    "motion_mode": "forward_path",
                    "require_final_orientation": True,
                },
                "door_lateral_exit": {
                    "goal_xyt": door_exit_xyt,
                    "motion_mode": "lateral_path_aligned",
                    "require_final_orientation": True,
                },
                "path_heading_deg": path_heading_deg,
                "body_yaw_deg": body_yaw_deg,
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
        "schema_version": CONTRACT_VERSION,
        "contract_version": CONTRACT_VERSION,
        "frame_id": "map",
        "map_frame": "map",
        "narrow_door_object_id": "door_1",
        "legs": [
            {
                "target_id": "table_2",
                "route_phase": "",
                "leg_index": 1,
                "frame_id": "map",
                "goal_xyt": table2_xyt,
                "motion_mode": "forward_path",
                "require_final_orientation": True,
            },
            {
                "target_id": "door_1",
                "route_phase": "door_approach",
                "leg_index": 2,
                "frame_id": "map",
                "goal_xyt": door_approach_xyt,
                "motion_mode": "forward_path",
                "require_final_orientation": True,
            },
            {
                "target_id": "door_1",
                "route_phase": "door_lateral_exit",
                "leg_index": 3,
                "frame_id": "map",
                "goal_xyt": door_exit_xyt,
                "motion_mode": "lateral_path_aligned",
                "require_final_orientation": True,
            },
            {
                "target_id": "table_1",
                "route_phase": "table1_approach",
                "leg_index": 4,
                "frame_id": "map",
                "goal_xyt": table1_xyt,
                "motion_mode": "forward_path",
                "require_final_orientation": True,
            },
        ],
        "table2_to_table1": [
            {"semantic_target": "door_1", "phase": "door_approach", "motion_mode": "forward_path"},
            {"semantic_target": "door_1", "phase": "door_lateral_exit", "motion_mode": "lateral_path_aligned"},
            {"semantic_target": "table_1", "phase": "table1_approach", "motion_mode": "forward_path"},
        ],
        "table1_goal_xyt": table1_xyt,
    }
    result["frame_id"] = "map"
    result["contract_version"] = CONTRACT_VERSION
    result["objects"] = [
        {
            "id": node_id,
            "type": str(node.get("class_name") or node.get("semantic_role") or "object"),
        }
        for node_id, node in nodes.items()
        if isinstance(node, dict)
    ]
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
        self.reviewed_viewpoints = args.reviewed_viewpoints.expanduser().resolve()
        self.reviewed_relays = args.reviewed_relays.expanduser().resolve()
        self.navigation_contract = load_reviewed_navigation_contract(
            self.reviewed_viewpoints, self.reviewed_relays
        )
        self.table2_xyt = list(self.navigation_contract["table_2"])
        self.door_approach_xyt = list(self.navigation_contract["relay_2"])
        self.door_exit_xyt = list(self.navigation_contract["relay_3"])
        self.table1_xyt = list(self.navigation_contract["table_1"])
        self.navigation_only = bool(args.navigation_only)
        self.navigation_relay_host = str(args.navigation_relay_host or "")
        self.retain_command_result_sec = float(args.retain_command_result_sec)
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
        if self.map_sha256 != self.navigation_contract["map_sha256"]:
            raise ValueError("Agent navigation contract is bound to another map")
        self._write_agent_map_yaml()
        self._refresh_agent_graph()
        self._persist_state()

    def _now(self) -> str:
        return datetime.now().astimezone().isoformat(timespec="milliseconds")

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
        result = add_narrow_door_contract(
            graph,
            table2_xyt=self.table2_xyt,
            door_approach_xyt=self.door_approach_xyt,
            door_exit_xyt=self.door_exit_xyt,
            table1_xyt=self.table1_xyt,
            path_heading_deg=float(self.navigation_contract["path_heading_deg"]),
            body_yaw_deg=float(self.navigation_contract["body_yaw_deg"]),
        )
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
            next_state = str(updates.get("state") or "")
            if next_state == "navigating" and not command.get("started_at"):
                command["started_at"] = self._now()
            if next_state in {"succeeded", "failed", "cancelled"}:
                command["completed_at"] = self._now()
                command["completed_wall_time"] = time.time()
            progress_messages = {
                "waiting_operator_approval": "waiting for reviewed localization approval",
                "planning": "planning reviewed navigation leg",
                "waiting_localization_freshness": "waiting for fresh localization",
                "arming": "arming reviewed navigation transaction",
                "waiting_safety_ready": "waiting for Gateway, Token and action transport",
                "waiting_localization_or_safety_recovery": "waiting for localization or safety recovery",
                "navigating": "navigation executing",
                "succeeded": "navigation reached",
                "failed": "navigation failed; see error details",
                "cancelled": "navigation cancelled",
            }
            if next_state in progress_messages and "progress" not in updates:
                updates["progress"] = {"message": progress_messages[next_state]}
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
            self.door_approach_xyt
            if phase == "door_approach"
            else self.door_exit_xyt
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

    def _successful_table2(self, task_id: str) -> bool:
        if not task_id:
            return False
        with self.lock:
            return any(
                item.get("kind") == "navigation"
                and item.get("state") == "succeeded"
                and item.get("task_id") == task_id
                and item.get("target_id") == "table_2"
                and int(item.get("leg_index") or -1) == 1
                and item.get("motion_mode") == "forward_path"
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
        dx = self.door_exit_xyt[0] - self.door_approach_xyt[0]
        dy = self.door_exit_xyt[1] - self.door_approach_xyt[1]
        denominator = dx * dx + dy * dy
        progress = (
            (px - self.door_approach_xyt[0]) * dx
            + (py - self.door_approach_xyt[1]) * dy
        ) / denominator
        # The exit waypoint itself is progress=1.  Requiring 0.75 tolerates
        # localization noise while still rejecting a direct path from table2
        # or the outside door-approach region.
        return progress < 0.75

    def submit_navigation(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.args.motion_authorized:
            raise AgentAPIError(
                "SAFETY_NOT_READY",
                "Agent motion is disabled by workflow startup policy",
            )
        if payload.get("contract_version") != CONTRACT_VERSION:
            raise AgentAPIError(
                "UNSUPPORTED_CONTRACT_VERSION",
                f"contract_version must equal {CONTRACT_VERSION}",
            )
        required_fields = {
            "command_id", "task_id", "target_id", "route_phase", "leg_index",
            "frame_id", "goal_xyt", "motion_mode", "require_final_orientation",
        }
        missing = sorted(required_fields - set(payload))
        if missing:
            raise AgentAPIError(
                "INVALID_REQUEST",
                "required navigation fields are missing",
                details={"missing": missing},
            )
        command_id = str(payload.get("command_id") or "").strip()
        if not command_id:
            raise AgentAPIError("INVALID_REQUEST", "command_id is required")
        task_id = str(payload.get("task_id") or "").strip()
        if not task_id:
            raise AgentAPIError("INVALID_REQUEST", "task_id is required")
        raw_goal = payload.get("goal_xyt")
        if not isinstance(raw_goal, list) or len(raw_goal) != 3:
            raise AgentAPIError(
                "INVALID_GOAL_XYT",
                "goal_xyt must be [x, y, yaw_rad] in map frame",
            )
        goal = [float(value) for value in raw_goal]
        if not all(math.isfinite(value) for value in goal):
            raise AgentAPIError(
                "INVALID_GOAL_XYT", "goal_xyt components must be finite"
            )
        if str(payload.get("frame_id")) != "map":
            raise AgentAPIError("INVALID_FRAME_ID", "frame_id must equal map")
        motion_mode = str(payload.get("motion_mode") or "forward_path")
        if motion_mode not in {"forward_path", "lateral_path_aligned"}:
            raise AgentAPIError("INVALID_MOTION_MODE", "unsupported motion_mode")
        target_id = str(payload.get("target_id") or "")
        route_phase = str(payload.get("route_phase") or "")
        try:
            leg_index = int(payload.get("leg_index"))
        except (TypeError, ValueError) as exc:
            raise AgentAPIError("INVALID_LEG_ORDER", "leg_index must be 1,2,3,4") from exc
        expected_by_leg = {
            1: ("table_2", "", "forward_path", self.table2_xyt),
            2: ("door_1", "door_approach", "forward_path", self.door_approach_xyt),
            3: ("door_1", "door_lateral_exit", "lateral_path_aligned", self.door_exit_xyt),
            4: ("table_1", "table1_approach", "forward_path", self.table1_xyt),
        }
        expected = expected_by_leg.get(leg_index)
        if expected is None:
            raise AgentAPIError("INVALID_LEG_ORDER", "leg_index must be 1,2,3,4")
        expected_target, expected_phase, expected_mode, expected_goal = expected
        if target_id != expected_target or route_phase != expected_phase:
            raise AgentAPIError(
                "INVALID_ROUTE_PHASE",
                "target_id/route_phase do not match the fixed reception contract",
                details={
                    "leg_index": leg_index,
                    "expected_target_id": expected_target,
                    "expected_route_phase": expected_phase,
                },
            )
        if motion_mode != expected_mode:
            raise AgentAPIError(
                "INVALID_MOTION_MODE",
                f"leg {leg_index} requires motion_mode={expected_mode}",
            )
        if bool(payload.get("require_final_orientation")) is not True:
            raise AgentAPIError(
                "INVALID_REQUEST", "require_final_orientation must be true"
            )
        if (
            math.hypot(goal[0] - expected_goal[0], goal[1] - expected_goal[1])
            > 0.05
            or angle_error_rad(goal[2], expected_goal[2]) > math.radians(5.0)
        ):
            raise AgentAPIError(
                "INVALID_GOAL_XYT",
                "goal_xyt differs from the current reviewed navigation contract",
                details={"expected_goal_xyt": expected_goal},
            )
        if leg_index == 2 and not self._successful_table2(task_id):
            raise AgentAPIError(
                "INVALID_LEG_ORDER",
                "table2 navigation must succeed under the same task_id before relay2",
            )
        if leg_index == 3 and not self._successful_door_phase(task_id, "door_approach"):
            raise AgentAPIError(
                "INVALID_LEG_ORDER",
                "relay2/door_approach must succeed before relay3 lateral crossing",
            )
        if leg_index == 4 and not self._successful_door_phase(task_id, "door_lateral_exit"):
            raise AgentAPIError(
                "INVALID_LEG_ORDER",
                "relay3 lateral crossing must succeed before table1 navigation",
            )
        fingerprint_payload = {
            key: payload.get(key) for key in sorted(required_fields)
        }
        request_fingerprint = hashlib.sha256(
            json.dumps(
                fingerprint_payload, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()
        with self.lock:
            prior = self.commands.get(command_id)
            if prior is not None:
                if prior.get("request_fingerprint") != request_fingerprint:
                    raise AgentAPIError(
                        "COMMAND_ID_CONFLICT",
                        "the same command_id was submitted with a different request",
                    )
                return copy.deepcopy(prior)
            if not self._navigation_transport_ready():
                raise AgentAPIError(
                    "SAFETY_NOT_READY",
                    "navigation action transport is not owned by DREAM",
                    retryable=True,
                    details={"motion_blocker": "VLA_ACTION_PORT_OWNED"},
                )
            if self.active_command_id:
                active = self.commands.get(self.active_command_id, {})
                if active.get("state") not in {"succeeded", "failed", "cancelled"}:
                    raise AgentAPIError(
                        "NAVIGATION_BUSY",
                        f"command {self.active_command_id} is still active",
                        details={"active_command_id": self.active_command_id},
                    )
            self.active_command_id = command_id
        self._deactivate_six_d(f"next_navigation:{command_id}")
        command = {
            "schema_version": "dream/g1-agent-command/v1",
            "contract_version": CONTRACT_VERSION,
            "kind": "navigation",
            "command_id": command_id,
            "task_id": task_id,
            "target_id": target_id,
            "route_phase": route_phase,
            "leg_index": leg_index,
            "goal_xyt": goal,
            "frame_id": str(payload.get("frame_id") or "map"),
            "motion_mode": motion_mode,
            "require_final_orientation": bool(
                payload.get("require_final_orientation", True)
            ),
            "state": "accepted",
            "created_at": self._now(),
            "created_wall_time": time.time(),
            "accepted_at": self._now(),
            "started_at": None,
            "completed_at": None,
            "result": None,
            "progress": {"message": "navigation transaction accepted"},
            "request_fingerprint": request_fingerprint,
            "status_url": f"/v1/commands/{command_id}",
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

    def _navigation_transport_ready(self) -> bool:
        """Check that the external action arbiter currently owns TCP 5556.

        This is deliberately read-only. DREAM never starts, stops, or logs in to
        the VLA/Agent host in navigation-only mode.
        """

        if not self.navigation_relay_host:
            return True
        try:
            completed = subprocess.run(
                ["ss", "-tnH"],
                check=True,
                capture_output=True,
                text=True,
                timeout=2.0,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        for line in completed.stdout.splitlines():
            fields = line.split()
            if len(fields) < 4 or fields[0] != "ESTAB":
                continue
            endpoints = fields[-2:]
            if any(endpoint.rsplit(":", 1)[-1] == "5556" for endpoint in endpoints) and any(
                self.navigation_relay_host in endpoint for endpoint in endpoints
            ):
                return True
        return False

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
                    and self._navigation_transport_ready()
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
                            "reached": True,
                            "final_xyt": status.get("accepted_pose"),
                            "navigation_stopped": True,
                            "message": "reviewed navigation leg reached",
                            "goal_xyt": command["goal_xyt"],
                            "navigation_task_state": task_state,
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
            navigation_stopped = False
            stop_error = ""
            try:
                with self.dispatch_lock:
                    self._web_json("/lock-navigation", {})
                navigation_stopped = True
            except Exception as stop_exc:
                stop_error = str(stop_exc)
            self._set_command(
                command_id,
                state="failed",
                error={
                    "code": "NAVIGATION_EXECUTION_FAILED",
                    "message": str(exc),
                    "retryable": False,
                    "details": {"stop_error": stop_error} if stop_error else {},
                },
                result={
                    "success": False,
                    "reached": False,
                    "navigation_stopped": navigation_stopped,
                    "message": str(exc),
                },
            )
        finally:
            with self.lock:
                if self.active_command_id == command_id:
                    self.active_command_id = ""
            self._persist_state()

    def submit_inspection(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.navigation_only:
            raise AgentAPIError(
                "UNSUPPORTED_OPERATION",
                "DREAM is navigation-only; Agent must call VLA directly for perception/action",
                http_status=404,
            )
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
                raise AgentAPIError(
                    "UNKNOWN_COMMAND_ID",
                    "unknown navigation command_id",
                    http_status=404,
                )
            requested_task_id = str(payload.get("task_id") or "").strip()
            if requested_task_id and requested_task_id != command.get("task_id"):
                raise AgentAPIError(
                    "INVALID_REQUEST",
                    "task_id does not match the navigation command",
                )
            if command.get("state") in {"succeeded", "failed", "cancelled"}:
                return copy.deepcopy(command)
        self._set_command(
            command_id,
            state="cancelled",
            result={
                "success": False,
                "reached": False,
                "navigation_stopped": False,
                "message": "cancelled_by_agent",
            },
        )
        with self.dispatch_lock:
            result = self._web_json("/lock-navigation", {})
        self._set_command(
            command_id,
            state="cancelled",
            result={
                "success": False,
                "reached": False,
                "navigation_stopped": True,
                "message": "cancelled_by_agent",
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
        navigation_transport_ready = self._navigation_transport_ready()
        motion_blockers: list[str] = []
        if localization_initialized is not True:
            motion_blockers.append("WAITING_LOCALIZATION")
        if localization_approved is not True:
            motion_blockers.append("WAITING_OPERATOR_APPROVAL")
        if gateway_ready is not True:
            motion_blockers.append("GATEWAY_NOT_READY")
        if token_ready is not True:
            motion_blockers.append("TOKEN_NOT_READY")
        if not navigation_transport_ready:
            motion_blockers.append("VLA_ACTION_PORT_OWNED")
        if not self.args.motion_authorized:
            motion_blockers.append("AGENT_MOTION_NOT_AUTHORIZED")
        with self.lock:
            commands = copy.deepcopy(self.commands)
            six_d = copy.deepcopy(self.six_d_session)
            active = self.active_command_id
        return {
            "schema_version": "dream/g1-agent-status/v1",
            "contract_version": CONTRACT_VERSION,
            "service": "dream-agent-http",
            "ok": web_ready,
            "interface_online": True,
            "world_state_available": bool(
                self.map_yaml.is_file() and graph_source.is_file()
            ),
            "motion_ready": bool(web_ready and not motion_blockers),
            "motion_blockers": motion_blockers,
            "updated_at": self._now(),
            "agent_mode": {
                "enabled": True,
                "navigation_only": self.navigation_only,
                "auto_queue_enabled": False,
                "publish_nav_done_for_vla": False,
            },
            "vla_mode": {"enabled": False, "controlled_by_dream": False},
            "motion_authorized": bool(self.args.motion_authorized),
            "web_ready": web_ready,
            "web_error": web_error,
            "localization_initialized": localization_initialized,
            "localization_approved": localization_approved,
            "gateway_ready": gateway_ready,
            "token_ready": token_ready,
            "navigation_transport_ready": navigation_transport_ready,
            "navigation_relay_host": self.navigation_relay_host,
            "active_command_id": active,
            "active_command_state": (
                (commands.get(active) or {}).get("state") if active else None
            ),
            "commands": commands,
            "terminal_result_retention_sec": self.retain_command_result_sec,
            "six_d_session": six_d,
            "scene_graph_source": str(graph_source),
            "camera": self.camera_status(),
        }

    def camera_status(self) -> dict[str, Any]:
        if self.navigation_only:
            return {
                "schema_version": "dream/g1-agent-camera-status/v1",
                "driver_enabled": False,
                "external_owner": "vla",
                "rgb": {"available": False},
                "depth": {"available": False},
                "intrinsics": {"available": False},
            }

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
            "driver_enabled": True,
            "external_owner": None,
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
                if path == "/health":
                    self._json(
                        200,
                        {
                            "contract_version": CONTRACT_VERSION,
                            "service": "dream-agent-http",
                            "status": "ok",
                            "interface_online": True,
                            "time": bridge._now(),
                        },
                    )
                elif path == "/v1/status":
                    self._json(200, bridge.status())
                elif path == "/v1/world":
                    self._json(
                        200,
                        {
                            "schema_version": "dream/g1-agent-world-manifest/v1",
                            "contract_version": CONTRACT_VERSION,
                            "frame_id": "map",
                            "map_sha256": bridge.map_sha256,
                            "map_yaml_url": "/map.yaml",
                            "map_image_url": "/map.pgm",
                            "relation_graph_url": "/total_scene_graph_latest.json",
                            "door_object_id": "door_1",
                            "updated_at": bridge._now(),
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
                    if bridge.navigation_only:
                        raise AgentAPIError(
                            "UNSUPPORTED_OPERATION",
                            "DREAM does not own the camera in navigation-only mode",
                            http_status=404,
                        )
                    self._file(bridge.camera_rgb, "image/png")
                elif path == "/v1/camera/depth":
                    if bridge.navigation_only:
                        raise AgentAPIError(
                            "UNSUPPORTED_OPERATION",
                            "DREAM does not own the camera in navigation-only mode",
                            http_status=404,
                        )
                    self._file(bridge.camera_depth, "image/png")
                elif path == "/v1/camera/intrinsics":
                    if bridge.navigation_only:
                        raise AgentAPIError(
                            "UNSUPPORTED_OPERATION",
                            "DREAM does not own the camera in navigation-only mode",
                            http_status=404,
                        )
                    self._file(bridge.camera_intrinsics, "application/octet-stream")
                elif path.startswith("/v1/commands/"):
                    command_id = path.rsplit("/", 1)[-1]
                    with bridge.lock:
                        command = copy.deepcopy(bridge.commands.get(command_id))
                    if command is None:
                        self._json(
                            404,
                            AgentAPIError(
                                "UNKNOWN_COMMAND_ID",
                                "unknown command_id",
                                http_status=404,
                            ).response(),
                        )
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
            except AgentAPIError as exc:
                self._json(exc.http_status, exc.response())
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
                response = copy.deepcopy(result)
                response.setdefault("contract_version", CONTRACT_VERSION)
                if path in {"/nav", "/v1/navigation/goals"}:
                    response["accepted"] = True
                self._json(202, response)
            except AgentAPIError as exc:
                self._json(exc.http_status, exc.response())
            except (ValueError, json.JSONDecodeError) as exc:
                error = AgentAPIError("INVALID_REQUEST", str(exc))
                self._json(error.http_status, error.response())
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
    parser.add_argument("--reviewed-viewpoints", required=True, type=Path)
    parser.add_argument("--reviewed-relays", required=True, type=Path)
    parser.add_argument("--base-graph", required=True, type=Path)
    parser.add_argument("--fine-graph", required=True, type=Path)
    parser.add_argument("--camera-rgb", required=True, type=Path)
    parser.add_argument("--camera-depth", required=True, type=Path)
    parser.add_argument("--camera-intrinsics", required=True, type=Path)
    parser.add_argument("--six-d-control-file", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--api-token", default="")
    parser.add_argument("--motion-authorized", action="store_true")
    parser.add_argument("--navigation-only", action="store_true")
    parser.add_argument("--navigation-relay-host", default="")
    parser.add_argument("--retain-command-result-sec", type=float, default=3600.0)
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
