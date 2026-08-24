#!/usr/bin/env python3
"""Gate object-twin state updates using an atomic JSON session contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import time

import zmq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-endpoint", required=True)
    parser.add_argument("--output-endpoint", required=True)
    parser.add_argument("--control-file", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    return parser.parse_args()


def active_contract(path: Path) -> tuple[bool, str, str]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False, "", "control_unavailable"
    if not isinstance(value, dict) or value.get("active") is not True:
        return False, str(value.get("target_object_id") or ""), str(
            value.get("deactivation_reason") or "inactive"
        )
    return True, str(value.get("target_object_id") or ""), "active"


def write_report(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    args = parse_args()
    context = zmq.Context.instance()
    source = context.socket(zmq.SUB)
    source.setsockopt(zmq.LINGER, 0)
    source.setsockopt(zmq.SUBSCRIBE, b"")
    source.connect(args.input_endpoint)
    output = context.socket(zmq.PUB)
    output.setsockopt(zmq.LINGER, 0)
    output.bind(args.output_endpoint)
    poller = zmq.Poller()
    poller.register(source, zmq.POLLIN)
    stopped = False

    def stop(_signum: int, _frame: object) -> None:
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    received = forwarded = suppressed = 0
    last_report = 0.0
    try:
        while not stopped:
            ready = dict(poller.poll(200))
            if source in ready:
                payload = source.recv()
                received += 1
                active, target_id, reason = active_contract(args.control_file)
                if active:
                    output.send(payload)
                    forwarded += 1
                else:
                    suppressed += 1
            now = time.monotonic()
            if now - last_report >= 0.5:
                active, target_id, reason = active_contract(args.control_file)
                write_report(
                    args.report,
                    {
                        "status": "RUNNING",
                        "active": active,
                        "target_object_id": target_id,
                        "reason": reason,
                        "received": received,
                        "forwarded": forwarded,
                        "suppressed": suppressed,
                        "motion_command_published": False,
                    },
                )
                last_report = now
    finally:
        source.close(linger=0)
        output.close(linger=0)
        write_report(
            args.report,
            {
                "status": "STOPPED",
                "received": received,
                "forwarded": forwarded,
                "suppressed": suppressed,
                "motion_command_published": False,
            },
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
