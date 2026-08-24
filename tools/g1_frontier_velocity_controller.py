#!/usr/bin/env python3
"""Optional slow velocity controller from DREAM frontier recommendations.

This tool is intentionally opt-in. Without --execute it only prints the
velocity command that would be sent to the Unitree high-level loco service.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
from pathlib import Path
from typing import Any


def clip(value: float, limit: float) -> float:
    return max(-float(limit), min(float(limit), float(value)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frontier-json", required=True, help="Path to frontier_latest.json.")
    parser.add_argument("--interface", default="", help="Unitree SDK network interface, for example wlan0 or eth10.")
    parser.add_argument("--execute", action="store_true", help="Actually send velocity commands. Default is dry-run.")
    parser.add_argument("--rate-hz", type=float, default=2.0)
    parser.add_argument("--max-vx", type=float, default=0.08)
    parser.add_argument("--max-vy", type=float, default=0.04)
    parser.add_argument("--max-wz", type=float, default=0.15)
    parser.add_argument("--distance-tolerance", type=float, default=0.35)
    parser.add_argument("--stale-timeout", type=float, default=3.0)
    parser.add_argument("--duration", type=float, default=0.4)
    parser.add_argument("--kx", type=float, default=0.10)
    parser.add_argument("--ky", type=float, default=0.06)
    parser.add_argument("--kyaw", type=float, default=0.18)
    return parser.parse_args()


def load_frontier(path: Path) -> tuple[dict[str, Any], float]:
    stat = path.stat()
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload, float(stat.st_mtime)


def command_from_frontier(frontier: dict[str, Any], args: argparse.Namespace) -> tuple[float, float, float, str]:
    if not frontier.get("ok"):
        return 0.0, 0.0, 0.0, f"no valid frontier: {frontier.get('reason')}"
    rel = frontier.get("relative_goal_body_xy") or [0.0, 0.0]
    x_body = float(rel[0])
    y_body = float(rel[1])
    distance = float(frontier.get("relative_goal_distance_m", math.hypot(x_body, y_body)))
    heading_error = float(frontier.get("relative_goal_heading_error_rad", math.atan2(y_body, x_body)))
    if distance <= float(args.distance_tolerance):
        return 0.0, 0.0, 0.0, f"within tolerance: {distance:.3f}m"
    vx = clip(float(args.kx) * x_body, float(args.max_vx))
    vy = clip(float(args.ky) * y_body, float(args.max_vy))
    wz = clip(float(args.kyaw) * heading_error, float(args.max_wz))
    return vx, vy, wz, f"goal_dist={distance:.3f}m heading={heading_error:.3f}rad"


def make_client(args: argparse.Namespace) -> Any:
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize
    from unitree_sdk2py.h2.loco.h2_loco_client import LocoClient

    if args.interface:
        ChannelFactoryInitialize(0, args.interface)
    else:
        ChannelFactoryInitialize(0)
    client = LocoClient()
    client.SetTimeout(2.0)
    client.Init()
    return client


def main() -> None:
    args = parse_args()
    frontier_path = Path(args.frontier_json).expanduser().resolve()
    if not frontier_path.exists():
        raise FileNotFoundError(frontier_path)

    client: Any | None = make_client(args) if args.execute else None
    stop = {"value": False}

    def request_stop(signum: int, frame: Any) -> None:
        stop["value"] = True
        if client is not None:
            try:
                client.StopMove()
                print("[g1-frontier-control] StopMove sent.")
            except Exception as exc:
                print("[g1-frontier-control] warning: StopMove failed:", repr(exc), file=sys.stderr)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    print(
        "[g1-frontier-control]",
        "EXECUTE mode" if args.execute else "dry-run mode",
        "frontier=",
        frontier_path,
    )
    period = 1.0 / max(float(args.rate_hz), 0.1)
    while not stop["value"]:
        try:
            frontier, mtime = load_frontier(frontier_path)
            age = time.time() - mtime
            if age > float(args.stale_timeout):
                vx = vy = wz = 0.0
                reason = f"stale frontier json age={age:.2f}s"
            else:
                vx, vy, wz, reason = command_from_frontier(frontier, args)
            print(f"[g1-frontier-control] vx={vx:.3f} vy={vy:.3f} wz={wz:.3f} {reason}", flush=True)
            if client is not None:
                client.SetVelocity(float(vx), float(vy), float(wz), float(args.duration))
        except Exception as exc:
            print("[g1-frontier-control] warning:", repr(exc), file=sys.stderr)
            if client is not None:
                client.StopMove()
        time.sleep(period)
    if client is not None:
        client.StopMove()


if __name__ == "__main__":
    main()
