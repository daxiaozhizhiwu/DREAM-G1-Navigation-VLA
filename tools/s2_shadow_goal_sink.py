#!/usr/bin/env python3
"""Validate S2 high-level goals and record shadow ``would_execute`` outcomes.

The laptop sink is intentionally incapable of robot execution: it imports only
standard-library networking and file APIs, creates no ROS entities, and has no
execution option.  Valid goals become JSONL audit records and a checksummed ACK.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import socket
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.s2_relay_protocol import RelayProtocolError, decode_session_state  # noqa: E402
from dream.s2_shadow_goal_protocol import (  # noqa: E402
    DEFAULT_PORT,
    QueueSequenceGuard,
    ShadowGoalProtocolError,
    decode_queue_frame,
    encode_ack,
    recv_frame,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bind",
        default="127.0.0.1",
        help="Literal laptop IPv4 bind address; safe default is loopback.",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--allowed-peer",
        action="append",
        default=[],
        help="Allowed GPU IPv4 address. Repeat if needed; defaults to loopback only.",
    )
    parser.add_argument(
        "--nav-session-state-file",
        required=True,
        help="Laptop-local GPU-ACKed nav manifest used for exact map binding.",
    )
    parser.add_argument("--audit-jsonl", required=True)
    parser.add_argument("--socket-timeout-sec", type=float, default=5.0)
    parser.add_argument(
        "--once",
        action="store_true",
        help="Exit after one accepted TCP connection (still shadow-only).",
    )
    return parser.parse_args()


def append_jsonl(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(event, sort_keys=True, ensure_ascii=False, allow_nan=False)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def load_guard(path: Path) -> QueueSequenceGuard:
    try:
        state = decode_session_state(path.read_text(encoding="utf-8"))
    except (OSError, RelayProtocolError) as exc:
        raise SystemExit(f"cannot read acknowledged nav state: {exc}") from exc
    if int(state["map_revision"]) < 1 or not state["map_content_sha256"]:
        raise SystemExit("nav state has no acknowledged materialized map")
    return QueueSequenceGuard(
        nav_session_id=str(state["session_id"]),
        map_revision=int(state["map_revision"]),
        map_content_sha256=str(state["map_content_sha256"]),
        global_frame=str(state["global_frame"]),
        base_frame=str(state["base_frame"]),
    )


def materialize_shadow_records(
    *,
    queue: Any,
    audit: Path,
    peer: str,
    status: str,
) -> None:
    append_jsonl(
        audit,
        {
            "event": "shadow_queue_materialized",
            "execution_mode": "would_execute_only",
            "wall_time": time.time(),
            "peer": peer,
            "status": status,
            "queue_content_sha256": queue.content_sha256,
            **queue.body,
        },
    )
    if status == "accepted":
        for index, goal in enumerate(queue.body["goals"]):
            append_jsonl(
                audit,
                {
                    "event": "would_execute_navigation_goal",
                    "execution_mode": "would_execute_only",
                    "wall_time": time.time(),
                    "queue_content_sha256": queue.content_sha256,
                    "nav_session_id": queue.body["nav_session_id"],
                    "map_revision": queue.body["map_revision"],
                    "map_content_sha256": queue.body["map_content_sha256"],
                    "global_frame": queue.body["global_frame"],
                    "base_frame": queue.body["base_frame"],
                    "queue_sequence": queue.body["queue_sequence"],
                    "queue_index": index,
                    **goal,
                },
            )


def serve(args: argparse.Namespace) -> None:
    try:
        bind = str(ipaddress.IPv4Address(str(args.bind)))
        allowed = {
            str(ipaddress.IPv4Address(str(peer)))
            for peer in (args.allowed_peer or ["127.0.0.1"])
        }
    except ipaddress.AddressValueError as exc:
        raise SystemExit("bind and allowed peers must be literal IPv4 addresses") from exc
    if not 1 <= int(args.port) <= 65535:
        raise SystemExit("--port must be in [1, 65535]")
    if args.socket_timeout_sec <= 0:
        raise SystemExit("--socket-timeout-sec must be positive")
    guard = load_guard(Path(args.nav_session_state_file).expanduser())
    audit = Path(args.audit_jsonl).expanduser()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((bind, int(args.port)))
        server.listen(4)
        print(
            "S2 SHADOW-ONLY goal sink listening "
            f"on {bind}:{args.port}; allowed={sorted(allowed)}"
        )
        while True:
            connection, peer_address = server.accept()
            peer = str(peer_address[0])
            with connection:
                connection.settimeout(float(args.socket_timeout_sec))
                if peer not in allowed:
                    append_jsonl(
                        audit,
                        {
                            "event": "shadow_peer_rejected",
                            "wall_time": time.time(),
                            "peer": peer,
                        },
                    )
                    if args.once:
                        return
                    continue
                queue = None
                try:
                    queue = decode_queue_frame(recv_frame(connection))
                    status = guard.accept(queue)
                    materialize_shadow_records(
                        queue=queue,
                        audit=audit,
                        peer=peer,
                        status=status,
                    )
                    connection.sendall(
                        encode_ack(
                            queue=queue,
                            status=status,
                            detail="audit-only; no ROS/Nav2/controller command emitted",
                        )
                    )
                except ShadowGoalProtocolError as exc:
                    append_jsonl(
                        audit,
                        {
                            "event": "shadow_queue_rejected",
                            "execution_mode": "would_execute_only",
                            "wall_time": time.time(),
                            "peer": peer,
                            "error": repr(exc),
                        },
                    )
                    # A fully decoded queue can receive a cryptographically bound
                    # policy-rejection ACK.  Corrupt/partial input is not trusted
                    # enough to identify and therefore receives no ACK.
                    if queue is not None:
                        try:
                            connection.sendall(
                                encode_ack(
                                    queue=queue,
                                    status="rejected",
                                    detail=str(exc),
                                    accepted_goal_count=0,
                                )
                            )
                        except OSError:
                            pass
                except OSError as exc:
                    append_jsonl(
                        audit,
                        {
                            "event": "shadow_transport_failed",
                            "execution_mode": "would_execute_only",
                            "wall_time": time.time(),
                            "peer": peer,
                            "error": repr(exc),
                        },
                    )
                if args.once:
                    return


def main() -> None:
    serve(parse_args())


if __name__ == "__main__":
    main()
