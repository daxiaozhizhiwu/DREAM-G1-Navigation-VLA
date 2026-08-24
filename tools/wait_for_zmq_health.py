#!/usr/bin/env python3
"""Wait for a JSON ZMQ REP health endpoint and fail if its process exits."""

from __future__ import annotations

import argparse
import json
import os
import time

import zmq


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--timeout-sec", type=float, default=120.0)
    parser.add_argument("--process-pid", type=int, required=True)
    args = parser.parse_args()
    if args.timeout_sec <= 0.0 or args.process_pid <= 0:
        parser.error("timeout and process PID must be positive")

    context = zmq.Context()
    deadline = time.monotonic() + args.timeout_sec
    last_error = "health endpoint did not reply"
    try:
        while time.monotonic() < deadline:
            try:
                os.kill(args.process_pid, 0)
            except ProcessLookupError:
                raise RuntimeError(
                    f"health owner PID {args.process_pid} exited before readiness"
                )
            socket = context.socket(zmq.REQ)
            socket.setsockopt(zmq.LINGER, 0)
            socket.connect(args.endpoint)
            try:
                socket.send(b"health")
                if socket.poll(timeout=500, flags=zmq.POLLIN):
                    payload = socket.recv_json()
                    if isinstance(payload, dict) and payload.get("ready") is True:
                        print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
                        return 0
                    last_error = f"endpoint replied not-ready: {payload!r}"
            except (ValueError, zmq.ZMQError) as exc:
                last_error = repr(exc)
            finally:
                socket.close(linger=0)
            time.sleep(0.25)
    finally:
        context.term()
    raise TimeoutError(f"{last_error}; endpoint={args.endpoint}")


if __name__ == "__main__":
    raise SystemExit(main())
