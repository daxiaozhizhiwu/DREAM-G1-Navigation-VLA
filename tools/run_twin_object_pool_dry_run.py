#!/usr/bin/env python3
"""Translate proxy snapshots/events and validate them without starting Kit."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.object_pool import (  # noqa: E402
    TwinObjectPoolDryRun,
    bootstrap_commands,
    event_commands,
    write_commands_jsonl,
)
from dream.twin.scene_diff import load_events_jsonl  # noqa: E402
from dream.twin.scene_snapshot import SceneTwinSnapshot  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument(
        "--events",
        type=Path,
        action="append",
        default=[],
        help="Event JSONL in timeline order; may be specified more than once",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report-output", required=True, type=Path)
    args = parser.parse_args()

    snapshot = SceneTwinSnapshot.load(args.snapshot)
    initial = bootstrap_commands(snapshot)
    events = [event for path in args.events for event in load_events_jsonl(path)]
    incremental = event_commands(events, start_command_seq=len(initial))
    commands = initial + incremental
    pool = TwinObjectPoolDryRun()
    pool.apply_all(commands)
    output = write_commands_jsonl(commands, args.output)
    report = pool.report()
    report.update(
        {
            "snapshot_id": snapshot.snapshot_id,
            "commands": len(commands),
            "command_actions": dict(
                sorted(Counter(command.action.value for command in commands).items())
            ),
            "source_events": len(events),
            "output": str(output.resolve()),
        }
    )
    if args.report_output.exists():
        raise FileExistsError(f"refusing to overwrite report: {args.report_output}")
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
