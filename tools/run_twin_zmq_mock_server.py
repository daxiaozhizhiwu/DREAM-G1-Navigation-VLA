#!/usr/bin/env python3
"""Process-level ZMQ acceptance server using the simulator-neutral dry-run pool."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.object_pool import TwinObjectPoolDryRun  # noqa: E402
from dream.twin.zmq_protocol import QueuedTwinCommandServer  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="tcp://127.0.0.1:4451")
    parser.add_argument("--max-commands", type=int, default=0)
    parser.add_argument("--idle-timeout-sec", type=float, default=5.0)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite mock server report: {args.output}")
    pool = TwinObjectPoolDryRun()
    last_apply = {"time": time.monotonic()}

    def apply(command):
        pool.apply(command)
        last_apply["time"] = time.monotonic()
        report = pool.report()
        return {
            "mode": "mock_dry_run",
            "total_slots": report["total_slots"],
            "active_slots": report["active_slots"],
            "lost_slots": report["lost_slots"],
            "live_simulator_applied": False,
        }

    server = QueuedTwinCommandServer(args.endpoint, apply)
    server.start()
    started = time.monotonic()
    try:
        while True:
            server.drain()
            stats = server.stats()
            if args.max_commands > 0 and stats["applied"] >= args.max_commands:
                break
            if args.idle_timeout_sec > 0 and time.monotonic() - last_apply["time"] >= args.idle_timeout_sec:
                break
            time.sleep(0.002)
    finally:
        server.stop()
    report = {
        "schema_version": "dream/twin-zmq-mock-server-report/v1",
        "elapsed_wall_sec": time.monotonic() - started,
        "transport": server.stats(),
        "pool": pool.report(),
        "live_simulator_applied": False,
        "performance_claim": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
