"""Navigation command arbitration for the G1 DREAM demo.

The module is deliberately independent from ROS/Nav2.  It turns DREAM handoff
files and FQPlanner-compatible ``/nav`` requests into one serial command stream
that can be forwarded to whichever navigation service owns robot motion.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


TERMINAL_STATUSES = {"SUCCEEDED", "CANCELED", "ABORTED", "REJECTED"}
ACTIVE_STATUSES = {"DISPATCHING", "ACCEPTED", "ACTIVE", "PREEMPTING"}
PRIORITIES = {"frontier": 10, "inspection": 100, "brain": 1000}


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _now() -> float:
    return time.time()


def _goal_id(command: Mapping[str, Any]) -> str:
    source = str(command.get("source") or "goal")
    task_id = str(command.get("task_id") or "")
    revision = int(command.get("revision") or 0)
    if task_id:
        return f"{source}:{task_id}:r{revision}"
    goal = command.get("goal_xyt") or []
    return f"{source}:{float(goal[0]):.3f}:{float(goal[1]):.3f}:{float(goal[2]):.3f}"


def command_from_handoff(manifest_path: str | Path) -> dict[str, Any]:
    """Load one immutable DREAM handoff as a navigation command."""

    path = Path(manifest_path).expanduser().resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    task_path = Path(str(manifest["task_yaml"])).expanduser()
    if not task_path.is_absolute():
        task_path = (path.parent / task_path).resolve()
    task = yaml.safe_load(task_path.read_text(encoding="utf-8")) or {}
    pose_stamped = (((task.get("nav2_navigate_to_pose") or {}).get("goal") or {}).get("pose") or {})
    goal = pose_stamped.get("pose") or {}
    position = goal.get("position") or {}
    frame_id = str(
        (pose_stamped.get("header") or {}).get("frame_id")
        or (task.get("frames") or {}).get("global_frame")
        or manifest.get("frame_id")
        or "map"
    ).strip()
    if not frame_id:
        raise ValueError(f"handoff has no usable goal frame: {task_path}")
    source_provenance = task.get("source_provenance") or {}
    source_navigation_goal = source_provenance.get("source_navigation_goal") or {}
    run_dir = str(source_provenance.get("run_dir") or "").strip()
    map_session_id = str(
        manifest.get("map_session_id")
        or task.get("map_session_id")
        or source_navigation_goal.get("map_session_id")
        or (Path(run_dir).name if run_dir else "")
    ).strip()
    goal_record = task.get("goal") or {}
    pose_xyt = goal_record.get("pose_xyt_rad") or []
    if len(pose_xyt) < 3:
        raise ValueError(f"handoff has no usable goal pose: {task_path}")
    mode = str(manifest.get("mode") or "")
    source = "inspection" if mode == "inspect_support_object" else "frontier"
    command = {
        "source": source,
        "priority": PRIORITIES[source],
        "task_id": str(manifest.get("task_id") or (task.get("task") or {}).get("task_id") or ""),
        "revision": int(manifest.get("revision") or (task.get("task") or {}).get("revision") or 0),
        "frame_id": frame_id,
        "map_session_id": map_session_id,
        "goal_xyt": [
            float(position.get("x", pose_xyt[0])),
            float(position.get("y", pose_xyt[1])),
            float(pose_xyt[2]),
        ],
        "mode": mode,
        "target_object": source_navigation_goal.get("target_object"),
        "handoff_manifest": str(path),
        "task_yaml": str(task_path),
        "created_at": _now(),
        "status": "QUEUED",
    }
    command["command_id"] = _goal_id(command)
    return command


def brain_command(payload: Mapping[str, Any], sequence: int) -> dict[str, Any]:
    """Normalize the existing FQPlanner ``POST /nav`` payload."""

    x = float(payload["x"])
    y = float(payload["y"])
    yaw = float(payload.get("target_yaw", payload.get("yaw", 0.0)))
    frame_id = str(payload.get("frame_id") or "map").strip()
    if not frame_id:
        raise ValueError("brain navigation frame_id must not be empty")
    command = {
        "source": "brain",
        "priority": PRIORITIES["brain"],
        "task_id": str(payload.get("task_id") or f"brain_{sequence:06d}"),
        "revision": int(payload.get("revision") or 1),
        "frame_id": frame_id,
        "map_session_id": str(payload.get("map_session_id") or "").strip(),
        "goal_xyt": [x, y, yaw],
        "mode": "brain_navigation",
        "created_at": _now(),
        "status": "QUEUED",
        "request": dict(payload),
    }
    command["command_id"] = _goal_id(command)
    return command


@dataclass
class EnqueueResult:
    command: dict[str, Any]
    inserted: bool
    preemption_required: bool


class NavigationArbiter:
    """Persistent, thread-safe priority queue with a single active goal."""

    def __init__(self, state_path: str | Path, *, brain_lease_sec: float = 30.0):
        self.state_path = Path(state_path).expanduser().resolve()
        self.brain_lease_sec = max(0.0, float(brain_lease_sec))
        self._lock = threading.RLock()
        self._state = self._load()

    def _load(self) -> dict[str, Any]:
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(state, dict):
                state.setdefault("queue", [])
                state.setdefault("history", [])
                state.setdefault("active", None)
                state.setdefault("brain_sequence", 0)
                state.setdefault("brain_override_until", 0.0)
                return state
        except (OSError, json.JSONDecodeError):
            pass
        return {
            "schema_version": "g1_dream_navigation_automation/v1",
            "queue": [],
            "active": None,
            "history": [],
            "brain_sequence": 0,
            "brain_override_until": 0.0,
        }

    def _save(self) -> None:
        self._state["updated_at"] = _now()
        _atomic_json(self.state_path, self._state)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._state))

    def enqueue(self, command: Mapping[str, Any]) -> EnqueueResult:
        with self._lock:
            item = dict(command)
            command_id = str(item.get("command_id") or _goal_id(item))
            item["command_id"] = command_id
            known = [self._state.get("active"), *self._state.get("queue", []), *self._state.get("history", [])]
            existing = next((entry for entry in known if isinstance(entry, dict) and entry.get("command_id") == command_id), None)
            if existing is not None:
                return EnqueueResult(dict(existing), False, False)
            item["status"] = "QUEUED"
            item["queued_at"] = _now()
            self._state["queue"].append(item)
            self._state["queue"].sort(key=lambda value: (-int(value.get("priority", 0)), float(value.get("queued_at", 0.0))))
            active = self._state.get("active")
            preempt = bool(
                active
                and int(item.get("priority", 0)) > int(active.get("priority", 0))
                and str(active.get("status")) in ACTIVE_STATUSES
            )
            if item.get("source") == "brain":
                self._state["brain_override_until"] = max(
                    float(self._state.get("brain_override_until", 0.0)), _now() + self.brain_lease_sec
                )
            self._save()
            return EnqueueResult(dict(item), True, preempt)

    def enqueue_handoff(self, manifest_path: str | Path) -> EnqueueResult:
        return self.enqueue(command_from_handoff(manifest_path))

    def enqueue_brain(self, payload: Mapping[str, Any]) -> EnqueueResult:
        with self._lock:
            self._state["brain_sequence"] = int(self._state.get("brain_sequence", 0)) + 1
            sequence = int(self._state["brain_sequence"])
        return self.enqueue(brain_command(payload, sequence))

    def request_preemption(self) -> dict[str, Any] | None:
        with self._lock:
            active = self._state.get("active")
            if not isinstance(active, dict) or active.get("source") == "brain":
                return None
            active["status"] = "PREEMPTING"
            active["preemption_requested_at"] = _now()
            self._save()
            return dict(active)

    def next_for_dispatch(self) -> dict[str, Any] | None:
        with self._lock:
            if isinstance(self._state.get("active"), dict):
                return None
            queue = self._state.get("queue", [])
            if not queue:
                return None
            now = _now()
            brain_pending = any(item.get("source") == "brain" for item in queue)
            if brain_pending:
                index = next(index for index, item in enumerate(queue) if item.get("source") == "brain")
            elif now < float(self._state.get("brain_override_until", 0.0)):
                return None
            else:
                index = 0
            item = queue.pop(index)
            item["status"] = "DISPATCHING"
            item["dispatch_started_at"] = now
            self._state["active"] = item
            self._save()
            return dict(item)

    def mark_active(self, command_id: str, *, response: Any = None) -> None:
        with self._lock:
            active = self._state.get("active")
            if not isinstance(active, dict) or active.get("command_id") != command_id:
                return
            active["status"] = "ACTIVE"
            active["accepted_at"] = _now()
            if response is not None:
                active["navigation_response"] = response
            self._save()

    def finish(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            active = self._state.get("active")
            command_id = str(payload.get("command_id") or "")
            task_id = str(payload.get("task_id") or "")
            if not isinstance(active, dict):
                raise ValueError("no active navigation command")
            if command_id and command_id != active.get("command_id"):
                raise ValueError("result command_id does not match active command")
            if task_id and task_id != active.get("task_id"):
                raise ValueError("result task_id does not match active command")
            status = str(payload.get("status") or "").upper()
            if status not in TERMINAL_STATUSES:
                raise ValueError(f"terminal status required, got {status!r}")
            finished = dict(active)
            finished.update(dict(payload))
            finished["status"] = status
            finished["finished_at"] = payload.get("finished_at") or _now()
            self._state["history"].append(finished)
            self._state["history"] = self._state["history"][-200:]
            self._state["active"] = None
            if finished.get("source") == "brain":
                self._state["brain_override_until"] = max(
                    float(self._state.get("brain_override_until", 0.0)), _now() + self.brain_lease_sec
                )
            self._save()
            return dict(finished)

    def force_cancel_active(self, message: str) -> dict[str, Any] | None:
        with self._lock:
            active = self._state.get("active")
            if not isinstance(active, dict):
                return None
        return self.finish({"command_id": active["command_id"], "status": "CANCELED", "message": message})

    def release_brain_override(self) -> None:
        with self._lock:
            self._state["brain_override_until"] = 0.0
            self._save()


__all__ = [
    "ACTIVE_STATUSES",
    "TERMINAL_STATUSES",
    "NavigationArbiter",
    "brain_command",
    "command_from_handoff",
]
