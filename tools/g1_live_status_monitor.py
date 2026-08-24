#!/usr/bin/env python3
"""Monitor G1 live mapping status without external command-line dependencies."""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any


def load_json(path: Path) -> tuple[dict[str, Any] | None, str]:
    if not path.exists():
        return None, "file not created yet"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"cannot read JSON: {exc}"
    if not isinstance(payload, dict):
        return None, "JSON root is not an object"
    age_sec = max(0.0, time.time() - path.stat().st_mtime)
    stamp = datetime.fromtimestamp(path.stat().st_mtime).strftime("%H:%M:%S")
    return payload, f"updated={stamp} age={age_sec:.1f}s"


def compact_navigation(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "mode": payload.get("mode"),
        "goal_xyt": payload.get("goal_xyt"),
        "target_object": payload.get("target_object"),
        "arrival": payload.get("arrival"),
        "reason": payload.get("reason"),
    }


def compact_queue(payload: dict[str, Any]) -> dict[str, Any]:
    queue = payload.get("queue")
    return {
        "selected": payload.get("selected"),
        "queue_size": len(queue) if isinstance(queue, list) else 0,
        "support_classes": payload.get("support_classes"),
        "reason": payload.get("reason"),
    }


def compact_live(payload: dict[str, Any]) -> dict[str, Any]:
    latest_frame = payload.get("latest_frame") if isinstance(payload.get("latest_frame"), dict) else {}
    return {
        "processed_keyframes": payload.get("processed_keyframes"),
        "semantic_points": payload.get("semantic_points"),
        "odom_source_topic": payload.get("odom_source_topic"),
        "ros_counts": payload.get("ros_counts"),
        "latest_metrics": payload.get("latest_metrics"),
        "latest_frame": {
            "obs_id": latest_frame.get("obs_id"),
            "rgb_stamp": latest_frame.get("rgb_stamp"),
            "depth_stamp": latest_frame.get("depth_stamp"),
            "odom_stamp": latest_frame.get("odom_stamp"),
            "sync": latest_frame.get("sync"),
        },
    }


def print_section(title: str, path: Path, selector: Any) -> None:
    payload, state = load_json(path)
    print(f"===== {title} ({state}) =====")
    if payload is not None:
        print(json.dumps(selector(payload), ensure_ascii=False, indent=2))
    else:
        print(f"path: {path}")
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=os.environ.get("OUT", ""))
    parser.add_argument("--interval-sec", type=float, default=1.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--no-clear", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.output_dir:
        raise SystemExit("Missing --output-dir and OUT is not set. Run: source /tmp/g1_dream_last_run.env")
    output_dir = Path(args.output_dir).expanduser().resolve()
    while True:
        if not args.no_clear and not args.once:
            print("\033[2J\033[H", end="")
        print(f"OUT: {output_dir}\n")
        print_section("navigation goal", output_dir / "navigation_goal_latest.json", compact_navigation)
        print_section("inspection queue", output_dir / "inspection_goal_queue_latest.json", compact_queue)
        print_section("live status", output_dir / "live_status.json", compact_live)
        if args.once:
            return
        time.sleep(max(0.1, float(args.interval_sec)))


if __name__ == "__main__":
    main()
