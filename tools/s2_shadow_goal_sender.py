#!/usr/bin/env python3
"""Send one high-level S2 navigation queue to the laptop shadow sink.

This is an audit-only GPU-side client.  It never imports ROS or exposes a real
execution flag.  The queue is bound to the acknowledged navigation-map
manifest and the laptop must return a checksummed shadow ACK.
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
    ShadowGoalProtocolError,
    decode_ack,
    encode_queue,
    recv_frame,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--laptop-host", required=True, help="Literal laptop IPv4 address.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--queue-file", required=True, help="JSON queue specification.")
    parser.add_argument(
        "--nav-session-state-file",
        required=True,
        help="Acknowledged nav session-state JSON exported on the GPU.",
    )
    parser.add_argument("--audit-jsonl", required=True)
    parser.add_argument("--connect-timeout-sec", type=float, default=3.0)
    parser.add_argument("--socket-timeout-sec", type=float, default=5.0)
    return parser.parse_args()


def append_jsonl(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(event, sort_keys=True, ensure_ascii=False, allow_nan=False)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def load_queue_spec(path: Path) -> tuple[int, list[dict[str, Any]]]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"cannot read queue file: {exc}") from exc
    if not isinstance(value, dict) or set(value) != {"queue_sequence", "goals"}:
        raise SystemExit("queue file must contain exactly queue_sequence and goals")
    if isinstance(value["queue_sequence"], bool) or not isinstance(
        value["queue_sequence"], int
    ):
        raise SystemExit("queue_sequence must be an integer")
    if not isinstance(value["goals"], list):
        raise SystemExit("goals must be a JSON array")
    return int(value["queue_sequence"]), list(value["goals"])


def load_nav_state(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
        value = decode_session_state(text)
    except (OSError, RelayProtocolError) as exc:
        raise SystemExit(f"cannot read acknowledged nav state: {exc}") from exc
    if int(value["map_revision"]) < 1 or not value["map_content_sha256"]:
        raise SystemExit("nav state has no acknowledged materialized map")
    return value


def run(args: argparse.Namespace) -> dict[str, Any]:
    try:
        laptop_host = str(ipaddress.IPv4Address(str(args.laptop_host)))
    except ipaddress.AddressValueError as exc:
        raise SystemExit("--laptop-host must be a literal IPv4 address") from exc
    if not 1 <= int(args.port) <= 65535:
        raise SystemExit("--port must be in [1, 65535]")
    if args.connect_timeout_sec <= 0 or args.socket_timeout_sec <= 0:
        raise SystemExit("socket timeouts must be positive")
    nav = load_nav_state(Path(args.nav_session_state_file).expanduser())
    sequence, goals = load_queue_spec(Path(args.queue_file).expanduser())
    try:
        queue = encode_queue(
            nav_session_id=str(nav["session_id"]),
            map_revision=int(nav["map_revision"]),
            map_content_sha256=str(nav["map_content_sha256"]),
            global_frame=str(nav["global_frame"]),
            base_frame=str(nav["base_frame"]),
            queue_sequence=sequence,
            goals=goals,
        )
    except ShadowGoalProtocolError as exc:
        raise SystemExit(f"invalid shadow queue: {exc}") from exc

    audit = Path(args.audit_jsonl).expanduser()
    target = (laptop_host, int(args.port))
    append_jsonl(
        audit,
        {
            "event": "shadow_queue_send_attempt",
            "wall_time": time.time(),
            "target": f"{target[0]}:{target[1]}",
            "queue_content_sha256": queue.content_sha256,
            **queue.body,
        },
    )
    try:
        with socket.create_connection(
            target, timeout=float(args.connect_timeout_sec)
        ) as sock:
            sock.settimeout(float(args.socket_timeout_sec))
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.sendall(queue.frame)
            ack = decode_ack(recv_frame(sock), queue=queue)
    except (OSError, ShadowGoalProtocolError) as exc:
        append_jsonl(
            audit,
            {
                "event": "shadow_queue_send_failed",
                "wall_time": time.time(),
                "queue_content_sha256": queue.content_sha256,
                "error": repr(exc),
            },
        )
        raise SystemExit(f"shadow queue transfer failed: {exc}") from exc
    append_jsonl(
        audit,
        {
            "event": "shadow_queue_ack",
            "wall_time": time.time(),
            **ack,
        },
    )
    if ack["status"] not in {"accepted", "duplicate"}:
        raise SystemExit(f"laptop rejected shadow queue: {ack['detail']}")
    print(
        "SHADOW-ONLY ACK "
        f"status={ack['status']} sequence={ack['queue_sequence']} "
        f"goals={ack['accepted_goal_count']} "
        f"checksum={queue.content_sha256[:12]}"
    )
    return ack


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()

