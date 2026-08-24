"""Simulator-neutral object-pool command contract and dry-run executor."""

from __future__ import annotations

import hashlib
import json
import numbers
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping

from .scene_snapshot import SceneTwinObject, SceneTwinSnapshot
from .schemas import TwinEvent, TwinEventType


OBJECT_POOL_COMMAND_SCHEMA_VERSION = "dream/twin-object-pool-command/v1"
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_PRIM_PATH = re.compile(r"^/World/TwinObjects/[A-Za-z_][A-Za-z0-9_]*$")


class ObjectPoolAction(str, Enum):
    ACTIVATE = "ACTIVATE"
    UPDATE_POSE = "UPDATE_POSE"
    UPDATE_METADATA = "UPDATE_METADATA"
    MARK_LOST = "MARK_LOST"
    ATTACH = "ATTACH"
    DETACH = "DETACH"


def prim_path_for_object(object_id: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_]", "_", object_id)
    if not token or token[0].isdigit():
        token = f"obj_{token}"
    digest = hashlib.sha1(object_id.encode("utf-8")).hexdigest()[:10]
    return f"/World/TwinObjects/{token[:48]}_{digest}"


@dataclass(frozen=True)
class ObjectPoolCommand:
    command_id: str
    seq: int
    stamp_ns: int
    action: ObjectPoolAction
    object_id: str
    prim_path: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = OBJECT_POOL_COMMAND_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != OBJECT_POOL_COMMAND_SCHEMA_VERSION:
            raise ValueError(f"unsupported object-pool schema: {self.schema_version}")
        if not isinstance(self.command_id, str) or not _SAFE_ID.fullmatch(self.command_id):
            raise ValueError("command_id must be a safe identifier")
        if not isinstance(self.object_id, str) or not _SAFE_ID.fullmatch(self.object_id):
            raise ValueError("object_id must be a safe identifier")
        for name in ("seq", "stamp_ns"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
            object.__setattr__(self, name, int(value))
        object.__setattr__(self, "action", ObjectPoolAction(self.action))
        if not _PRIM_PATH.fullmatch(self.prim_path):
            raise ValueError("prim_path must be under /World/TwinObjects")
        if not isinstance(self.payload, Mapping):
            raise ValueError("payload must be a mapping")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "command_id": self.command_id,
            "seq": self.seq,
            "stamp_ns": self.stamp_ns,
            "action": self.action.value,
            "object_id": self.object_id,
            "prim_path": self.prim_path,
            "payload": dict(self.payload),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ObjectPoolCommand":
        return cls(
            schema_version=str(
                value.get("schema_version", OBJECT_POOL_COMMAND_SCHEMA_VERSION)
            ),
            command_id=str(value["command_id"]),
            seq=value["seq"],
            stamp_ns=value["stamp_ns"],
            action=ObjectPoolAction(value["action"]),
            object_id=str(value["object_id"]),
            prim_path=str(value["prim_path"]),
            payload=value.get("payload", {}),
        )


def _activate_payload(item: SceneTwinObject, snapshot: SceneTwinSnapshot) -> dict[str, Any]:
    return {
        "pose": {
            "frame_id": snapshot.frame_id,
            "position_m": list(item.position_m),
            "quaternion_xyzw": list(item.quaternion_xyzw),
        },
        "primitive": item.proxy.to_dict(),
        "semantic_class": item.semantic_class,
        "asset_id": item.asset_id,
        "parent_id": item.parent_id,
        "parent_relation": item.parent_relation,
        "mobility": item.mobility,
        "tracking_state": item.tracking_state.value,
        "physics_mode": "kinematic_proxy",
        "collision_enabled": False,
        "source_snapshot_id": snapshot.snapshot_id,
        "asset_readiness": "proxy_only_no_registered_mesh_usd",
    }


def bootstrap_commands(
    snapshot: SceneTwinSnapshot, *, start_command_seq: int = 0
) -> list[ObjectPoolCommand]:
    commands = []
    for offset, item in enumerate(snapshot.objects):
        seq = start_command_seq + offset
        commands.append(
            ObjectPoolCommand(
                command_id=f"cmd_{seq:08d}",
                seq=seq,
                stamp_ns=snapshot.stamp_ns,
                action=ObjectPoolAction.ACTIVATE,
                object_id=item.object_id,
                prim_path=prim_path_for_object(item.object_id),
                payload=_activate_payload(item, snapshot),
            )
        )
    return commands


def event_commands(
    events: Iterable[TwinEvent], *, start_command_seq: int = 0
) -> list[ObjectPoolCommand]:
    commands: list[ObjectPoolCommand] = []
    for event in events:
        delta = dict(event.state_delta)
        action: ObjectPoolAction
        payload: dict[str, Any]
        if event.type == TwinEventType.SPAWN:
            action = ObjectPoolAction.ACTIVATE
            current = delta.get("current_object")
            if not isinstance(current, Mapping):
                raise ValueError(f"SPAWN event {event.event_id} lacks current_object")
            payload = {
                "pose": {
                    "frame_id": delta.get("frame_id"),
                    "position_m": current["position_m"],
                    "quaternion_xyzw": current["quaternion_xyzw"],
                },
                "primitive": current["proxy"],
                "semantic_class": current["semantic_class"],
                "asset_id": current["asset_id"],
                "parent_id": current.get("parent_id"),
                "parent_relation": current.get("parent_relation"),
                "mobility": current["mobility"],
                "tracking_state": current["tracking_state"],
                "physics_mode": "kinematic_proxy",
                "collision_enabled": False,
                "source_event_id": event.event_id,
                "asset_readiness": "proxy_only_no_registered_mesh_usd",
            }
        elif event.type in {TwinEventType.MOVE, TwinEventType.POSE_UPDATE}:
            action = ObjectPoolAction.UPDATE_POSE
            current = delta.get("current_object")
            if not isinstance(current, Mapping):
                raise ValueError(f"MOVE event {event.event_id} lacks current_object")
            payload = {
                "frame_id": delta.get("frame_id"),
                "position_m": current["position_m"],
                "quaternion_xyzw": current["quaternion_xyzw"],
                "primitive": current["proxy"],
                "tracking_state": current.get("tracking_state", "TRACKING"),
                "changes": delta.get("changes", []),
                "source_event_id": event.event_id,
            }
        elif event.type == TwinEventType.REPARENT:
            action = ObjectPoolAction.UPDATE_METADATA
            payload = {
                "parent_id": delta.get("current_parent_id"),
                "parent_relation": delta.get("current_parent_relation"),
                "source_event_id": event.event_id,
            }
        elif event.type in {TwinEventType.LOST, TwinEventType.OCCLUDED}:
            action = ObjectPoolAction.MARK_LOST
            payload = {
                "tracking_state": event.type.value,
                "retain_last_pose": True,
                "reason": delta.get("reason"),
                "source_event_id": event.event_id,
            }
        elif event.type == TwinEventType.ATTACH:
            action = ObjectPoolAction.ATTACH
            payload = {
                "attachment_link": delta.get("attachment_link"),
                "parent_id": delta.get("parent_id"),
                "hand_T_object": delta.get("hand_T_object"),
                "source_event_id": event.event_id,
            }
        elif event.type == TwinEventType.DETACH:
            action = ObjectPoolAction.DETACH
            current = delta.get("current_object")
            if not isinstance(current, Mapping):
                raise ValueError(f"DETACH event {event.event_id} lacks current_object")
            payload = {
                "frame_id": current.get("frame_id", "map"),
                "position_m": current["position_m"],
                "quaternion_xyzw": current["quaternion_xyzw"],
                "parent_id": delta.get("parent_id"),
                "tracking_state": "RELEASE_PENDING",
                "requires_visual_relocalization": bool(
                    delta.get("requires_visual_relocalization", True)
                ),
                "source_event_id": event.event_id,
            }
        else:
            raise ValueError(
                f"event type {event.type.value} is intentionally unsupported by proxy pool"
            )
        seq = start_command_seq + len(commands)
        commands.append(
            ObjectPoolCommand(
                command_id=f"cmd_{seq:08d}",
                seq=seq,
                stamp_ns=event.stamp_ns,
                action=action,
                object_id=event.object_id,
                prim_path=prim_path_for_object(event.object_id),
                payload=payload,
            )
        )
    return commands


class TwinObjectPoolDryRun:
    """Validate command ordering and lifecycle without importing a simulator."""

    def __init__(self) -> None:
        self._latest_seq: int | None = None
        self._objects: dict[str, dict[str, Any]] = {}

    def apply(self, command: ObjectPoolCommand) -> None:
        if self._latest_seq is not None and command.seq <= self._latest_seq:
            raise ValueError("object-pool command seq must be strictly increasing")
        existing = self._objects.get(command.object_id)
        if command.action == ObjectPoolAction.ACTIVATE:
            if existing is not None and existing["status"] == "active":
                raise ValueError(f"object {command.object_id} is already active")
            self._objects[command.object_id] = {
                "object_id": command.object_id,
                "prim_path": command.prim_path,
                "status": "active",
                "last_pose": command.payload.get("pose"),
                "metadata": dict(command.payload),
            }
        elif existing is None:
            raise ValueError(f"cannot {command.action.value} unknown object {command.object_id}")
        elif command.action == ObjectPoolAction.UPDATE_POSE:
            tracking_state = str(command.payload.get("tracking_state", "TRACKING"))
            if tracking_state in {"ATTACHED", "CARRIED"}:
                existing["status"] = "attached"
            elif tracking_state == "RELEASE_PENDING":
                existing["status"] = "release_pending"
            else:
                existing["status"] = "active"
            existing["last_pose"] = {
                "frame_id": command.payload.get("frame_id"),
                "position_m": command.payload.get("position_m"),
                "quaternion_xyzw": command.payload.get("quaternion_xyzw"),
            }
            existing["metadata"]["pose"] = existing["last_pose"]
            existing["metadata"]["tracking_state"] = tracking_state
            if "primitive" in command.payload:
                existing["metadata"]["primitive"] = command.payload["primitive"]
        elif command.action == ObjectPoolAction.UPDATE_METADATA:
            existing["metadata"].update(command.payload)
        elif command.action == ObjectPoolAction.MARK_LOST:
            existing["status"] = "lost"
            existing["metadata"]["tracking_state"] = command.payload.get(
                "tracking_state", "LOST"
            )
        elif command.action == ObjectPoolAction.ATTACH:
            existing["status"] = "attached"
            existing["metadata"].update(command.payload)
            existing["metadata"]["tracking_state"] = "ATTACHED"
        elif command.action == ObjectPoolAction.DETACH:
            existing["status"] = "release_pending"
            existing["last_pose"] = {
                "frame_id": command.payload.get("frame_id"),
                "position_m": command.payload.get("position_m"),
                "quaternion_xyzw": command.payload.get("quaternion_xyzw"),
            }
            existing["metadata"].update(command.payload)
            existing["metadata"]["tracking_state"] = "RELEASE_PENDING"
        self._latest_seq = command.seq

    def apply_all(self, commands: Iterable[ObjectPoolCommand]) -> None:
        for command in commands:
            self.apply(command)

    def report(self) -> dict[str, Any]:
        active = sum(item["status"] == "active" for item in self._objects.values())
        lost = sum(item["status"] == "lost" for item in self._objects.values())
        attached = sum(item["status"] == "attached" for item in self._objects.values())
        release_pending = sum(
            item["status"] == "release_pending" for item in self._objects.values()
        )
        return {
            "schema_version": "dream/twin-object-pool-dry-run-report/v1",
            "mode": "simulator_neutral_dry_run",
            "total_slots": len(self._objects),
            "active_slots": active,
            "lost_slots": lost,
            "attached_slots": attached,
            "release_pending_slots": release_pending,
            "latest_command_seq": self._latest_seq,
            "objects": [self._objects[key] for key in sorted(self._objects)],
            "live_simulator_applied": False,
            "performance_claim": False,
        }


def write_commands_jsonl(commands: Iterable[ObjectPoolCommand], path: Path) -> Path:
    output = Path(path)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing command stream: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for command in commands:
            stream.write(
                json.dumps(command.to_dict(), sort_keys=True, separators=(",", ":"))
            )
            stream.write("\n")
    return output


__all__ = [
    "OBJECT_POOL_COMMAND_SCHEMA_VERSION",
    "ObjectPoolAction",
    "ObjectPoolCommand",
    "TwinObjectPoolDryRun",
    "bootstrap_commands",
    "event_commands",
    "prim_path_for_object",
    "write_commands_jsonl",
]
