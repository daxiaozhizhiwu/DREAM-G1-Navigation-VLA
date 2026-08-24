#!/usr/bin/env python3
"""Control the G1 RGB-D relay's bounded manipulation stream."""

from __future__ import annotations

import argparse
import json
import socket
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["start", "stop", "status", "shutdown"])
    parser.add_argument("--host", default="192.168.0.240")
    parser.add_argument("--port", type=int, default=56021)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--jpeg-quality", type=int, default=80)
    parser.add_argument("--timeout-sec", type=float, default=120.0)
    parser.add_argument("--request-id", default="")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "start":
        request = {
            "command": "start_manipulation_stream",
            "fps": args.fps,
            "width": args.width,
            "height": args.height,
            "jpeg_quality": args.jpeg_quality,
            "timeout_sec": args.timeout_sec,
            "request_id": args.request_id or f"manipulation-{time.time_ns()}",
        }
    elif args.command == "stop":
        request = {"command": "stop_manipulation_stream"}
    elif args.command == "shutdown":
        request = {"command": "shutdown_relay"}
    else:
        request = {"command": "status"}
    with socket.create_connection((args.host, args.port), timeout=5.0) as connection:
        connection.sendall((json.dumps(request, separators=(",", ":")) + "\n").encode("utf-8"))
        connection.shutdown(socket.SHUT_WR)
        response = bytearray()
        while True:
            block = connection.recv(65536)
            if not block:
                break
            response.extend(block)
    value = json.loads(response.decode("utf-8"))
    print(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True))
    return 0 if value.get("ok") else 2


if __name__ == "__main__":
    raise SystemExit(main())
