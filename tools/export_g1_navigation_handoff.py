#!/usr/bin/env python3
"""CLI wrapper for :mod:`dream.navigation.handoff`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.navigation.handoff import (  # noqa: E402
    NavigationHandoffConfig,
    generate_navigation_handoff,
    generate_versioned_navigation_handoff,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a validated DREAM navigation handoff")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--output-dir",
        default="",
        help="Exact output directory. Omit with --versioned to use RUN/navigation_handoff/live.",
    )
    parser.add_argument("--versioned", action="store_true", help="Create a new revision and update latest.json")
    parser.add_argument("--goal-policy", choices=["active_goal", "safe_test"], default="active_goal")
    parser.add_argument("--crop-margin-m", type=float, default=2.0)
    parser.add_argument("--min-goal-distance-m", type=float, default=0.8)
    parser.add_argument("--max-goal-distance-m", type=float, default=1.5)
    parser.add_argument("--preferred-goal-distance-m", type=float, default=1.0)
    parser.add_argument("--min-active-goal-clearance-m", type=float, default=0.10)
    parser.add_argument("--position-tolerance-m", type=float, default=0.35)
    parser.add_argument("--yaw-tolerance-deg", type=float, default=25.0)
    parser.add_argument("--update-after-keyframes", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = NavigationHandoffConfig(
        goal_policy=args.goal_policy,
        crop_margin_m=args.crop_margin_m,
        min_goal_distance_m=args.min_goal_distance_m,
        max_goal_distance_m=args.max_goal_distance_m,
        preferred_goal_distance_m=args.preferred_goal_distance_m,
        min_active_goal_clearance_m=args.min_active_goal_clearance_m,
        position_tolerance_m=args.position_tolerance_m,
        yaw_tolerance_deg=args.yaw_tolerance_deg,
        update_after_keyframes=args.update_after_keyframes,
    )
    if args.versioned:
        result = generate_versioned_navigation_handoff(
            args.run_dir,
            handoff_root=args.output_dir or None,
            config=config,
        )
    else:
        if not args.output_dir:
            raise SystemExit("--output-dir is required unless --versioned is used")
        result = generate_navigation_handoff(args.run_dir, args.output_dir, config=config)
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
