"""Dependency-free protocol for the S2 shadow navigation-goal handoff.

This transport is deliberately *not* a robot command protocol.  It carries a
bounded queue of high-level navigation intents from the GPU host to a laptop
sink.  The sink can only materialize ``would_execute`` audit records; this
module contains no ROS, Nav2, velocity, controller, or subprocess integration.

Every queue is bound to one acknowledged navigation-map snapshot using the
session id, map revision, map SHA-256, and global/base frames.  A canonical
JSON body is protected by both SHA-256 and CRC32.  TCP framing supplies reliable
delivery while a sequence guard rejects rollback and same-sequence conflicts.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import socket
import struct
import time
import zlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence


SCHEMA_VERSION = "dream_s2_shadow_goal_queue/v1"
ACK_SCHEMA_VERSION = "dream_s2_shadow_goal_ack/v1"
MAGIC = "S2_SHADOW_GOAL_QUEUE_V1"
ACK_MAGIC = "S2_SHADOW_GOAL_ACK_V1"
DEFAULT_PORT = 56030
DEFAULT_MAX_FRAME_BYTES = 256 * 1024
MAX_GOALS = 64

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_KINDS = frozenset(
    {
        "frontier",
        "fixture_inspection",
        "coarse_revisit",
        "fine_inspection",
        "return",
    }
)


class ShadowGoalProtocolError(ValueError):
    """Raised when a shadow-goal packet violates the frozen contract."""


@dataclass(frozen=True)
class EncodedShadowQueue:
    """One validated, framed goal queue."""

    body: dict[str, Any]
    content_sha256: str
    frame: bytes


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    try:
        return json.dumps(
            dict(value),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ShadowGoalProtocolError(
            "packet contains a non-JSON or non-finite value"
        ) from exc


def _reject_constant(value: str) -> None:
    raise ShadowGoalProtocolError(f"non-finite JSON constant is forbidden: {value}")


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ShadowGoalProtocolError(f"{name} must be a JSON object")
    return value


def _exact_keys(
    value: Mapping[str, Any],
    name: str,
    expected: set[str],
) -> None:
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ShadowGoalProtocolError(
            f"{name} fields differ from schema; missing={missing}, extra={extra}"
        )


def _safe_id(value: Any, name: str) -> str:
    result = str(value or "").strip()
    if not _SAFE_ID.fullmatch(result):
        raise ShadowGoalProtocolError(
            f"{name} must contain 1-128 safe characters "
            "([A-Za-z0-9_.:-]) and start with an alphanumeric character"
        )
    return result


def _frame(value: Any, name: str) -> str:
    result = str(value or "").strip()
    if not result or len(result) > 256 or any(char.isspace() for char in result):
        raise ShadowGoalProtocolError(
            f"{name} must be a non-empty frame without whitespace"
        )
    return result


def _sha256(value: Any, name: str) -> str:
    result = str(value or "").strip().lower()
    if not _SHA256.fullmatch(result):
        raise ShadowGoalProtocolError(f"{name} must be a lowercase SHA-256 digest")
    return result


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ShadowGoalProtocolError(f"{name} must be an integer")
    result = int(value)
    if result < minimum:
        raise ShadowGoalProtocolError(f"{name} must be >= {minimum}")
    return result


def _finite(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ShadowGoalProtocolError(f"{name} must be numeric") from exc
    if not math.isfinite(result):
        raise ShadowGoalProtocolError(f"{name} must be finite")
    return result


def _normalize_goal(value: Any, index: int) -> dict[str, Any]:
    goal = _mapping(value, f"goals[{index}]")
    expected = {
        "goal_id",
        "kind",
        "priority",
        "target",
        "fixture_id",
        "reason",
    }
    _exact_keys(goal, f"goals[{index}]", expected)
    kind = str(goal["kind"] or "").strip()
    if kind not in _ALLOWED_KINDS:
        raise ShadowGoalProtocolError(
            f"goals[{index}].kind={kind!r} is not in {sorted(_ALLOWED_KINDS)}"
        )
    priority = _integer(goal["priority"], f"goals[{index}].priority")
    if priority > 1000:
        raise ShadowGoalProtocolError(f"goals[{index}].priority must be <= 1000")
    target = _mapping(goal["target"], f"goals[{index}].target")
    _exact_keys(target, f"goals[{index}].target", {"x", "y", "yaw"})
    fixture_raw = goal["fixture_id"]
    fixture_id = None if fixture_raw is None else _safe_id(
        fixture_raw, f"goals[{index}].fixture_id"
    )
    reason = str(goal["reason"] or "").strip()
    if len(reason) > 512:
        raise ShadowGoalProtocolError(f"goals[{index}].reason is too long")
    return {
        "goal_id": _safe_id(goal["goal_id"], f"goals[{index}].goal_id"),
        "kind": kind,
        "priority": priority,
        "target": {
            "x": _finite(target["x"], f"goals[{index}].target.x"),
            "y": _finite(target["y"], f"goals[{index}].target.y"),
            "yaw": _finite(target["yaw"], f"goals[{index}].target.yaw"),
        },
        "fixture_id": fixture_id,
        "reason": reason,
    }


def normalize_queue_body(value: Any) -> dict[str, Any]:
    body = _mapping(value, "queue body")
    expected = {
        "schema_version",
        "magic",
        "shadow_only",
        "nav_session_id",
        "map_revision",
        "map_content_sha256",
        "global_frame",
        "base_frame",
        "queue_sequence",
        "issued_wall_time",
        "goals",
    }
    _exact_keys(body, "queue body", expected)
    if body["schema_version"] != SCHEMA_VERSION or body["magic"] != MAGIC:
        raise ShadowGoalProtocolError("unsupported shadow-goal queue schema")
    if body["shadow_only"] is not True:
        raise ShadowGoalProtocolError("shadow_only must be exactly true")
    goals = body["goals"]
    if isinstance(goals, (str, bytes, bytearray)) or not isinstance(goals, Sequence):
        raise ShadowGoalProtocolError("goals must be a JSON array")
    if not 1 <= len(goals) <= MAX_GOALS:
        raise ShadowGoalProtocolError(f"goals must contain 1-{MAX_GOALS} entries")
    normalized_goals = [
        _normalize_goal(goal, index) for index, goal in enumerate(goals)
    ]
    goal_ids = [goal["goal_id"] for goal in normalized_goals]
    if len(set(goal_ids)) != len(goal_ids):
        raise ShadowGoalProtocolError("goal_id values must be unique within a queue")
    return {
        "schema_version": SCHEMA_VERSION,
        "magic": MAGIC,
        "shadow_only": True,
        "nav_session_id": _safe_id(body["nav_session_id"], "nav_session_id"),
        "map_revision": _integer(body["map_revision"], "map_revision", minimum=1),
        "map_content_sha256": _sha256(
            body["map_content_sha256"], "map_content_sha256"
        ),
        "global_frame": _frame(body["global_frame"], "global_frame"),
        "base_frame": _frame(body["base_frame"], "base_frame"),
        "queue_sequence": _integer(body["queue_sequence"], "queue_sequence"),
        "issued_wall_time": _finite(body["issued_wall_time"], "issued_wall_time"),
        "goals": normalized_goals,
    }


def encode_queue(
    *,
    nav_session_id: str,
    map_revision: int,
    map_content_sha256: str,
    global_frame: str,
    base_frame: str,
    queue_sequence: int,
    goals: Sequence[Mapping[str, Any]],
    issued_wall_time: float | None = None,
) -> EncodedShadowQueue:
    body = normalize_queue_body(
        {
            "schema_version": SCHEMA_VERSION,
            "magic": MAGIC,
            "shadow_only": True,
            "nav_session_id": nav_session_id,
            "map_revision": map_revision,
            "map_content_sha256": map_content_sha256,
            "global_frame": global_frame,
            "base_frame": base_frame,
            "queue_sequence": queue_sequence,
            "issued_wall_time": (
                time.time() if issued_wall_time is None else issued_wall_time
            ),
            "goals": list(goals),
        }
    )
    canonical = _canonical_json(body)
    digest = hashlib.sha256(canonical).hexdigest()
    envelope = {
        "body": body,
        "body_crc32": f"{zlib.crc32(canonical) & 0xFFFFFFFF:08x}",
        "body_sha256": digest,
    }
    return EncodedShadowQueue(
        body=body,
        content_sha256=digest,
        frame=encode_frame(envelope),
    )


def decode_queue_frame(frame: bytes) -> EncodedShadowQueue:
    envelope = decode_frame(frame)
    _exact_keys(envelope, "queue envelope", {"body", "body_crc32", "body_sha256"})
    body = normalize_queue_body(envelope["body"])
    canonical = _canonical_json(body)
    expected_crc = f"{zlib.crc32(canonical) & 0xFFFFFFFF:08x}"
    if str(envelope["body_crc32"]).lower() != expected_crc:
        raise ShadowGoalProtocolError("queue body CRC32 mismatch")
    expected_sha = hashlib.sha256(canonical).hexdigest()
    if str(envelope["body_sha256"]).lower() != expected_sha:
        raise ShadowGoalProtocolError("queue body SHA-256 mismatch")
    return EncodedShadowQueue(
        body=body,
        content_sha256=expected_sha,
        frame=frame,
    )


def encode_ack(
    *,
    queue: EncodedShadowQueue,
    status: str,
    detail: str = "",
    accepted_goal_count: int | None = None,
) -> bytes:
    if status not in {"accepted", "duplicate", "rejected"}:
        raise ShadowGoalProtocolError("unsupported ACK status")
    count = (
        len(queue.body["goals"])
        if accepted_goal_count is None and status in {"accepted", "duplicate"}
        else (0 if accepted_goal_count is None else accepted_goal_count)
    )
    body = {
        "schema_version": ACK_SCHEMA_VERSION,
        "magic": ACK_MAGIC,
        "shadow_only": True,
        "nav_session_id": queue.body["nav_session_id"],
        "map_revision": queue.body["map_revision"],
        "map_content_sha256": queue.body["map_content_sha256"],
        "global_frame": queue.body["global_frame"],
        "base_frame": queue.body["base_frame"],
        "queue_sequence": queue.body["queue_sequence"],
        "queue_content_sha256": queue.content_sha256,
        "status": status,
        "accepted_goal_count": _integer(
            count, "accepted_goal_count", minimum=0
        ),
        "detail": str(detail)[:512],
        "ack_wall_time": time.time(),
    }
    canonical = _canonical_json(body)
    envelope = {
        "body": body,
        "body_crc32": f"{zlib.crc32(canonical) & 0xFFFFFFFF:08x}",
        "body_sha256": hashlib.sha256(canonical).hexdigest(),
    }
    return encode_frame(envelope)


def decode_ack(frame: bytes, *, queue: EncodedShadowQueue) -> dict[str, Any]:
    envelope = decode_frame(frame)
    _exact_keys(envelope, "ACK envelope", {"body", "body_crc32", "body_sha256"})
    body = _mapping(envelope["body"], "ACK body")
    expected = {
        "schema_version",
        "magic",
        "shadow_only",
        "nav_session_id",
        "map_revision",
        "map_content_sha256",
        "global_frame",
        "base_frame",
        "queue_sequence",
        "queue_content_sha256",
        "status",
        "accepted_goal_count",
        "detail",
        "ack_wall_time",
    }
    _exact_keys(body, "ACK body", expected)
    canonical = _canonical_json(body)
    if str(envelope["body_crc32"]).lower() != (
        f"{zlib.crc32(canonical) & 0xFFFFFFFF:08x}"
    ):
        raise ShadowGoalProtocolError("ACK body CRC32 mismatch")
    if str(envelope["body_sha256"]).lower() != hashlib.sha256(canonical).hexdigest():
        raise ShadowGoalProtocolError("ACK body SHA-256 mismatch")
    if body["schema_version"] != ACK_SCHEMA_VERSION or body["magic"] != ACK_MAGIC:
        raise ShadowGoalProtocolError("unsupported ACK schema")
    if body["shadow_only"] is not True:
        raise ShadowGoalProtocolError("ACK shadow_only must be exactly true")
    bindings = {
        "nav_session_id": queue.body["nav_session_id"],
        "map_revision": queue.body["map_revision"],
        "map_content_sha256": queue.body["map_content_sha256"],
        "global_frame": queue.body["global_frame"],
        "base_frame": queue.body["base_frame"],
        "queue_sequence": queue.body["queue_sequence"],
        "queue_content_sha256": queue.content_sha256,
    }
    for key, expected_value in bindings.items():
        if body[key] != expected_value:
            raise ShadowGoalProtocolError(f"ACK {key} does not match sent queue")
    if body["status"] not in {"accepted", "duplicate", "rejected"}:
        raise ShadowGoalProtocolError("unsupported ACK status")
    _integer(body["accepted_goal_count"], "ACK accepted_goal_count")
    _finite(body["ack_wall_time"], "ACK ack_wall_time")
    if len(str(body["detail"])) > 512:
        raise ShadowGoalProtocolError("ACK detail is too long")
    return dict(body)


def encode_frame(envelope: Mapping[str, Any]) -> bytes:
    payload = _canonical_json(envelope)
    if len(payload) > DEFAULT_MAX_FRAME_BYTES:
        raise ShadowGoalProtocolError("frame exceeds maximum size")
    return struct.pack(">I", len(payload)) + payload


def decode_frame(frame: bytes) -> dict[str, Any]:
    if len(frame) < 4:
        raise ShadowGoalProtocolError("truncated frame prefix")
    size = struct.unpack(">I", frame[:4])[0]
    if size <= 0 or size > DEFAULT_MAX_FRAME_BYTES:
        raise ShadowGoalProtocolError("invalid frame size")
    if len(frame) != 4 + size:
        raise ShadowGoalProtocolError("truncated or trailing frame bytes")
    try:
        decoded = json.loads(
            frame[4:].decode("utf-8"),
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ShadowGoalProtocolError("frame is not valid UTF-8 JSON") from exc
    return dict(_mapping(decoded, "frame envelope"))


def recv_frame(
    sock: socket.socket,
    *,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
) -> bytes:
    prefix = _recv_exact(sock, 4)
    size = struct.unpack(">I", prefix)[0]
    if size <= 0 or size > int(max_frame_bytes):
        raise ShadowGoalProtocolError("invalid frame size")
    return prefix + _recv_exact(sock, size)


def _recv_exact(sock: socket.socket, count: int) -> bytes:
    chunks: list[bytes] = []
    remaining = count
    while remaining:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ShadowGoalProtocolError("connection closed during frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class QueueSequenceGuard:
    """Enforce frozen map binding and monotonic queue identity."""

    def __init__(
        self,
        *,
        nav_session_id: str,
        map_revision: int,
        map_content_sha256: str,
        global_frame: str,
        base_frame: str,
    ) -> None:
        self.nav_session_id = _safe_id(nav_session_id, "nav_session_id")
        self.map_revision = _integer(map_revision, "map_revision", minimum=1)
        self.map_content_sha256 = _sha256(
            map_content_sha256, "map_content_sha256"
        )
        self.global_frame = _frame(global_frame, "global_frame")
        self.base_frame = _frame(base_frame, "base_frame")
        self.last_sequence: int | None = None
        self.last_content_sha256: str | None = None

    def accept(self, queue: EncodedShadowQueue) -> str:
        body = queue.body
        bindings = {
            "nav_session_id": self.nav_session_id,
            "map_revision": self.map_revision,
            "map_content_sha256": self.map_content_sha256,
            "global_frame": self.global_frame,
            "base_frame": self.base_frame,
        }
        for key, expected in bindings.items():
            if body[key] != expected:
                raise ShadowGoalProtocolError(
                    f"queue {key} mismatch: expected={expected!r}, "
                    f"received={body[key]!r}"
                )
        sequence = int(body["queue_sequence"])
        if self.last_sequence is None:
            self.last_sequence = sequence
            self.last_content_sha256 = queue.content_sha256
            return "accepted"
        if sequence < self.last_sequence:
            raise ShadowGoalProtocolError("queue sequence rollback")
        if sequence == self.last_sequence:
            if queue.content_sha256 != self.last_content_sha256:
                raise ShadowGoalProtocolError("same-sequence queue content conflict")
            return "duplicate"
        self.last_sequence = sequence
        self.last_content_sha256 = queue.content_sha256
        return "accepted"

