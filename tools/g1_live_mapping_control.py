#!/usr/bin/env python3
"""File-based control helper for tools/live_g1_dream_mapping.py."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path


DEFAULT_CONTROL_DIR = Path("/tmp/g1_dream_control")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=["pause", "resume", "snapshot", "navigation-handoff", "stop", "status", "clear"],
    )
    parser.add_argument("--control-dir", default=str(DEFAULT_CONTROL_DIR))
    return parser.parse_args()


def touch_action(control_dir: Path, name: str) -> None:
    control_dir.mkdir(parents=True, exist_ok=True)
    (control_dir / name).write_text(datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8")


def print_status(control_dir: Path) -> None:
    status_path = control_dir / "current_run.json"
    if not status_path.exists():
        print(f"[control] no current run status at {status_path}")
        return
    print(status_path.read_text(encoding="utf-8"))


def main() -> None:
    args = parse_args()
    control_dir = Path(args.control_dir).expanduser().resolve()
    if args.command == "status":
        print_status(control_dir)
        return
    if args.command == "clear":
        for name in ["STOP", "PAUSE", "RESUME", "SNAPSHOT", "NAVIGATION_HANDOFF", "PAUSED"]:
            path = control_dir / name
            if path.exists():
                path.unlink()
        print(f"[control] cleared actions in {control_dir}")
        return
    action = {
        "pause": "PAUSE",
        "resume": "RESUME",
        "snapshot": "SNAPSHOT",
        "navigation-handoff": "NAVIGATION_HANDOFF",
        "stop": "STOP",
    }[args.command]
    touch_action(control_dir, action)
    payload = {"command": args.command, "action_file": str(control_dir / action)}
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
