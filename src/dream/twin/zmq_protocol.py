"""Acknowledged JSON REQ/REP transport for simulator object-pool commands."""

from __future__ import annotations

import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import zmq

from .object_pool import ObjectPoolCommand


TWIN_ZMQ_REQUEST_SCHEMA_VERSION = "dream/twin-zmq-request/v1"
TWIN_ZMQ_ACK_SCHEMA_VERSION = "dream/twin-zmq-ack/v1"


@dataclass(frozen=True)
class TwinCommandRequest:
    request_id: str
    sent_ns: int
    command: ObjectPoolCommand
    schema_version: str = TWIN_ZMQ_REQUEST_SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "request_id": self.request_id,
            "sent_ns": self.sent_ns,
            "command": self.command.to_dict(),
        }

    @classmethod
    def create(cls, command: ObjectPoolCommand) -> "TwinCommandRequest":
        return cls(
            request_id=f"req_{uuid.uuid4().hex}",
            sent_ns=time.time_ns(),
            command=command,
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TwinCommandRequest":
        if value.get("schema_version") != TWIN_ZMQ_REQUEST_SCHEMA_VERSION:
            raise ValueError("unsupported twin ZMQ request schema")
        request_id = str(value["request_id"])
        if not request_id.startswith("req_"):
            raise ValueError("request_id must start with req_")
        sent_ns = int(value["sent_ns"])
        if sent_ns < 0:
            raise ValueError("sent_ns must be non-negative")
        command_value = value["command"]
        if not isinstance(command_value, Mapping):
            raise ValueError("command must be an object")
        return cls(
            request_id=request_id,
            sent_ns=sent_ns,
            command=ObjectPoolCommand.from_dict(command_value),
        )


@dataclass(frozen=True)
class TwinCommandAck:
    request_id: str
    command_id: str
    status: str
    received_ns: int
    applied_ns: int
    server_processing_ns: int
    readback: Mapping[str, Any] = field(default_factory=dict)
    error: str | None = None
    schema_version: str = TWIN_ZMQ_ACK_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.status not in {"APPLIED", "REJECTED", "TIMEOUT"}:
            raise ValueError(f"unsupported ack status: {self.status}")
        for name in ("received_ns", "applied_ns", "server_processing_ns"):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.applied_ns < self.received_ns:
            raise ValueError("applied_ns precedes received_ns")

    @property
    def applied(self) -> bool:
        return self.status == "APPLIED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "request_id": self.request_id,
            "command_id": self.command_id,
            "status": self.status,
            "received_ns": self.received_ns,
            "applied_ns": self.applied_ns,
            "server_processing_ns": self.server_processing_ns,
            "readback": dict(self.readback),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TwinCommandAck":
        if value.get("schema_version") != TWIN_ZMQ_ACK_SCHEMA_VERSION:
            raise ValueError("unsupported twin ZMQ ack schema")
        return cls(
            request_id=str(value["request_id"]),
            command_id=str(value["command_id"]),
            status=str(value["status"]),
            received_ns=int(value["received_ns"]),
            applied_ns=int(value["applied_ns"]),
            server_processing_ns=int(value["server_processing_ns"]),
            readback=value.get("readback", {}),
            error=value.get("error"),
        )


@dataclass
class _PendingRequest:
    request: TwinCommandRequest
    received_ns: int
    completed: threading.Event = field(default_factory=threading.Event)
    ack: TwinCommandAck | None = None


class QueuedTwinCommandServer:
    """Receive in a background thread and execute only when the owner drains.

    OmniGibson calls ``drain`` from its main simulation loop, avoiding unsafe
    USD/PhysX mutation in the ZMQ receiver thread.
    """

    def __init__(
        self,
        endpoint: str,
        executor: Callable[[ObjectPoolCommand], Mapping[str, Any]],
        *,
        command_timeout_sec: float = 60.0,
        queue_size: int = 256,
    ) -> None:
        self.endpoint = endpoint
        self.executor = executor
        self.command_timeout_sec = float(command_timeout_sec)
        self._queue: queue.Queue[_PendingRequest] = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._context: zmq.Context | None = None
        self._counts = {"received": 0, "applied": 0, "rejected": 0, "timeout": 0}

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("twin command server is already started")
        self._thread = threading.Thread(target=self._serve, name="twin_zmq_rep", daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        context = zmq.Context()
        self._context = context
        socket = context.socket(zmq.REP)
        socket.setsockopt(zmq.RCVTIMEO, 100)
        socket.setsockopt(zmq.LINGER, 0)
        socket.bind(self.endpoint)
        try:
            while not self._stop.is_set():
                try:
                    value = socket.recv_json()
                except zmq.Again:
                    continue
                received_ns = time.time_ns()
                try:
                    request = TwinCommandRequest.from_dict(value)
                    pending = _PendingRequest(request=request, received_ns=received_ns)
                    self._queue.put(pending, timeout=self.command_timeout_sec)
                    self._counts["received"] += 1
                    if not pending.completed.wait(self.command_timeout_sec):
                        applied_ns = time.time_ns()
                        pending.ack = TwinCommandAck(
                            request_id=request.request_id,
                            command_id=request.command.command_id,
                            status="TIMEOUT",
                            received_ns=received_ns,
                            applied_ns=applied_ns,
                            server_processing_ns=applied_ns - received_ns,
                            error="main simulation loop did not drain command before timeout",
                        )
                        self._counts["timeout"] += 1
                    socket.send_json(pending.ack.to_dict())
                except Exception as exc:
                    now = time.time_ns()
                    request_id = str(value.get("request_id", "req_invalid")) if isinstance(value, Mapping) else "req_invalid"
                    command_id = "unknown"
                    if isinstance(value, Mapping) and isinstance(value.get("command"), Mapping):
                        command_id = str(value["command"].get("command_id", "unknown"))
                    ack = TwinCommandAck(
                        request_id=request_id,
                        command_id=command_id,
                        status="REJECTED",
                        received_ns=received_ns,
                        applied_ns=now,
                        server_processing_ns=now - received_ns,
                        error=repr(exc),
                    )
                    self._counts["rejected"] += 1
                    socket.send_json(ack.to_dict())
        finally:
            socket.close(linger=0)
            context.term()

    def drain(self, max_commands: int = 32) -> int:
        drained = 0
        for _ in range(max(0, int(max_commands))):
            try:
                pending = self._queue.get_nowait()
            except queue.Empty:
                break
            started_ns = time.time_ns()
            try:
                readback = self.executor(pending.request.command)
                status = "APPLIED"
                error = None
                self._counts["applied"] += 1
            except Exception as exc:
                readback = {}
                status = "REJECTED"
                error = repr(exc)
                self._counts["rejected"] += 1
            applied_ns = time.time_ns()
            pending.ack = TwinCommandAck(
                request_id=pending.request.request_id,
                command_id=pending.request.command.command_id,
                status=status,
                received_ns=pending.received_ns,
                applied_ns=applied_ns,
                server_processing_ns=applied_ns - started_ns,
                readback=readback,
                error=error,
            )
            pending.completed.set()
            self._queue.task_done()
            drained += 1
        return drained

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def stats(self) -> dict[str, Any]:
        return {
            **self._counts,
            "queued": self._queue.qsize(),
            "endpoint": self.endpoint,
        }


class TwinCommandClient:
    def __init__(self, endpoint: str, *, timeout_ms: int = 60000) -> None:
        self.endpoint = endpoint
        self.timeout_ms = int(timeout_ms)
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.connect(endpoint)

    def send(self, command: ObjectPoolCommand) -> tuple[TwinCommandAck, int]:
        request = TwinCommandRequest.create(command)
        started_ns = time.perf_counter_ns()
        self.socket.send_json(request.to_dict())
        try:
            value = self.socket.recv_json()
        except zmq.Again as exc:
            raise TimeoutError(f"twin command timed out: {command.command_id}") from exc
        round_trip_ns = time.perf_counter_ns() - started_ns
        ack = TwinCommandAck.from_dict(value)
        if ack.request_id != request.request_id or ack.command_id != command.command_id:
            raise ValueError("twin command acknowledgement does not match request")
        return ack, round_trip_ns

    def close(self) -> None:
        self.socket.close(linger=0)
        self.context.term()


__all__ = [
    "QueuedTwinCommandServer",
    "TWIN_ZMQ_ACK_SCHEMA_VERSION",
    "TWIN_ZMQ_REQUEST_SCHEMA_VERSION",
    "TwinCommandAck",
    "TwinCommandClient",
    "TwinCommandRequest",
]
