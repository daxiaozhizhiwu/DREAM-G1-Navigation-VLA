"""Backend-independent navigation goal execution and result reporting.

The executor owns idempotency, one-goal-at-a-time semantics, persistent status,
and terminal-result callbacks.  ROS/Nav2 is deliberately kept in the adapter
tool so this module can be exercised without robot hardware.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol


TERMINAL_STATUSES = {"SUCCEEDED", "CANCELED", "ABORTED", "REJECTED"}


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


@dataclass(frozen=True)
class NavigationGoal:
    command_id: str
    task_id: str
    x: float
    y: float
    yaw: float
    frame_id: str
    map_session_id: str
    source: str
    revision: int

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any], *, default_frame: str) -> "NavigationGoal":
        x = float(payload["x"])
        y = float(payload["y"])
        yaw = float(payload.get("target_yaw", payload.get("yaw", 0.0)))
        if not all(math.isfinite(value) for value in (x, y, yaw)):
            raise ValueError("x, y and target_yaw must be finite numbers")
        task_id = str(payload.get("task_id") or "navigation_goal")
        revision = int(payload.get("revision") or 1)
        command_id = str(
            payload.get("command_id")
            or f"{payload.get('source') or 'external'}:{task_id}:r{revision}"
        )
        frame_id = str(payload.get("frame_id") or default_frame).strip()
        if not frame_id:
            raise ValueError("frame_id must not be empty")
        return cls(
            command_id=command_id,
            task_id=task_id,
            x=x,
            y=y,
            yaw=yaw,
            frame_id=frame_id,
            map_session_id=str(payload.get("map_session_id") or "").strip(),
            source=str(payload.get("source") or "external"),
            revision=revision,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "command_id": self.command_id,
            "task_id": self.task_id,
            "x": self.x,
            "y": self.y,
            "target_yaw": self.yaw,
            "frame_id": self.frame_id,
            "map_session_id": self.map_session_id,
            "source": self.source,
            "revision": self.revision,
        }


class NavigationBackend(Protocol):
    def available(self, timeout_sec: float = 0.0) -> bool:
        """Return whether the underlying navigator can accept a goal."""

    def start(
        self,
        goal: NavigationGoal,
        done: Callable[[str, str, Mapping[str, Any] | None], None],
    ) -> bool:
        """Start a goal and invoke ``done`` exactly once for its terminal state."""

    def cancel(self, command_id: str) -> bool:
        """Request cancellation of the active goal."""


class NavigationBusyError(RuntimeError):
    """Raised when a different goal is already active."""


class NavigationExecutor:
    """Persistent single-goal executor around an arbitrary navigation backend."""

    def __init__(
        self,
        backend: NavigationBackend,
        state_path: str | Path,
        *,
        default_frame: str = "map",
        result_callback: Callable[[dict[str, Any]], None] | None = None,
        history_limit: int = 100,
    ):
        self.backend = backend
        self.state_path = Path(state_path).expanduser().resolve()
        self.default_frame = default_frame
        self.result_callback = result_callback
        self.history_limit = max(1, int(history_limit))
        self._lock = threading.RLock()
        self._state = self._load_state()

    def _load_state(self) -> dict[str, Any]:
        try:
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(state, dict):
                state.setdefault("history", [])
                active = state.get("active")
                if isinstance(active, dict):
                    interrupted = dict(active)
                    interrupted.update(
                        status="ABORTED",
                        message="adapter restarted before a terminal result was recorded",
                        finished_at=time.time(),
                    )
                    state["history"].append(interrupted)
                    state["active"] = None
                return state
        except (OSError, json.JSONDecodeError):
            pass
        return {
            "schema_version": "dream_navigation_executor/v1",
            "active": None,
            "history": [],
        }

    def _save(self) -> None:
        self._state["updated_at"] = time.time()
        _atomic_json(self.state_path, self._state)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._state))

    def health(self, timeout_sec: float = 0.0) -> dict[str, Any]:
        readiness = getattr(self.backend, "readiness", None)
        if callable(readiness):
            details = dict(readiness(timeout_sec))
            available = bool(details.get("ok", False))
        else:
            available = bool(self.backend.available(timeout_sec))
            details = {
                "ok": available,
                "navigator_available": available,
            }
        return {
            **details,
            "ok": available,
            "active": self.snapshot().get("active"),
            "state_path": str(self.state_path),
        }

    def submit(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        goal = NavigationGoal.from_payload(payload, default_frame=self.default_frame)
        with self._lock:
            active = self._state.get("active")
            if isinstance(active, dict):
                if active.get("command_id") == goal.command_id:
                    return {
                        "ok": True,
                        "accepted": True,
                        "duplicate": True,
                        "command_id": goal.command_id,
                        "status": active.get("status", "ACTIVE"),
                    }
                raise NavigationBusyError(
                    f"navigation goal {active.get('command_id')} is already active"
                )
            previous = next(
                (
                    item
                    for item in reversed(self._state.get("history", []))
                    if isinstance(item, dict) and item.get("command_id") == goal.command_id
                ),
                None,
            )
            if previous is not None:
                return {
                    "ok": True,
                    "accepted": False,
                    "duplicate": True,
                    "command_id": goal.command_id,
                    "status": previous.get("status"),
                    "message": "terminal result already exists",
                }
            if not self.backend.available(0.0):
                return {
                    "ok": False,
                    "accepted": False,
                    "command_id": goal.command_id,
                    "status": "REJECTED",
                    "message": "Nav2 NavigateToPose action server is unavailable",
                }
            record = goal.to_dict()
            record.update(status="ACCEPTED", accepted_at=time.time())
            self._state["active"] = record
            self._save()

        accepted = self.backend.start(goal, self._finish)
        if not accepted:
            self._finish("REJECTED", "navigation backend rejected the goal", None)
            return {
                "ok": False,
                "accepted": False,
                "command_id": goal.command_id,
                "status": "REJECTED",
            }
        with self._lock:
            active = self._state.get("active")
            if isinstance(active, dict) and active.get("command_id") == goal.command_id:
                active["status"] = "ACTIVE"
                active["started_at"] = time.time()
                self._save()
        return {
            "ok": True,
            "accepted": True,
            "duplicate": False,
            "command_id": goal.command_id,
            "status": "ACTIVE",
        }

    def cancel(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        request = dict(payload or {})
        with self._lock:
            active = self._state.get("active")
            if not isinstance(active, dict):
                return {"ok": True, "accepted": False, "status": "IDLE"}
            command_id = str(active["command_id"])
            requested_id = str(request.get("command_id") or "")
            if requested_id and requested_id != command_id:
                return {
                    "ok": False,
                    "accepted": False,
                    "status": "CONFLICT",
                    "message": f"active command is {command_id}",
                }
            active["status"] = "PREEMPTING"
            active["cancel_requested_at"] = time.time()
            active["cancel_reason"] = str(request.get("reason") or "external_cancel")
            self._save()
        accepted = bool(self.backend.cancel(command_id))
        if not accepted:
            with self._lock:
                active = self._state.get("active")
                if isinstance(active, dict) and active.get("command_id") == command_id:
                    active["status"] = "ACTIVE"
                    self._save()
        return {
            "ok": accepted,
            "accepted": accepted,
            "command_id": command_id,
            "status": "PREEMPTING" if accepted else "ACTIVE",
        }

    def _finish(
        self,
        status: str,
        message: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        normalized = str(status).upper()
        if normalized not in TERMINAL_STATUSES:
            normalized = "ABORTED"
            message = message or f"invalid terminal status from backend: {status}"
        with self._lock:
            active = self._state.get("active")
            if not isinstance(active, dict):
                return
            result = dict(active)
            result.update(
                status=normalized,
                message=str(message or ""),
                finished_at=time.time(),
            )
            if metadata:
                result["backend_result"] = dict(metadata)
            self._state["active"] = None
            self._state.setdefault("history", []).append(result)
            self._state["history"] = self._state["history"][-self.history_limit :]
            self._save()
        if self.result_callback is not None:
            try:
                self.result_callback(dict(result))
            except Exception as exc:
                with self._lock:
                    result["callback_error"] = repr(exc)
                    self._state["history"][-1] = result
                    self._save()


class SimulatedNavigationBackend:
    """Small deterministic backend used for offline integration testing."""

    def __init__(self, *, delay_sec: float = 0.2, terminal_status: str = "SUCCEEDED"):
        self.delay_sec = max(0.0, float(delay_sec))
        self.terminal_status = terminal_status.upper()
        self._lock = threading.Lock()
        self._active: tuple[str, threading.Event] | None = None

    def available(self, timeout_sec: float = 0.0) -> bool:
        return True

    def start(
        self,
        goal: NavigationGoal,
        done: Callable[[str, str, Mapping[str, Any] | None], None],
    ) -> bool:
        with self._lock:
            if self._active is not None:
                return False
            cancel_event = threading.Event()
            self._active = (goal.command_id, cancel_event)

        def worker() -> None:
            canceled = cancel_event.wait(self.delay_sec)
            with self._lock:
                self._active = None
            if canceled:
                done("CANCELED", "simulated navigation canceled", {"simulated": True})
            else:
                done(self.terminal_status, "simulated navigation completed", {"simulated": True})

        threading.Thread(target=worker, name=f"sim_nav_{goal.command_id}", daemon=True).start()
        return True

    def cancel(self, command_id: str) -> bool:
        with self._lock:
            if self._active is None or self._active[0] != command_id:
                return False
            self._active[1].set()
            return True


__all__ = [
    "NavigationBackend",
    "NavigationBusyError",
    "NavigationExecutor",
    "NavigationGoal",
    "SimulatedNavigationBackend",
    "TERMINAL_STATUSES",
]
