#!/usr/bin/env python3
"""Validate the reviewed fixed-map queue at its operational inflation radius."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]


def load_web_module():
    path = ROOT / "tools/g1_hybrid_localization_web_view.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-yaml", required=True, type=Path)
    parser.add_argument("--viewpoints", required=True, type=Path)
    parser.add_argument("--relays", type=Path)
    parser.add_argument("--order", default="table_2,table_1")
    parser.add_argument("--robot-radius-m", type=float, default=0.15)
    args = parser.parse_args()
    if args.robot_radius_m < 0.10:
        raise ValueError("reviewed queue validation radius must not be below 0.10 m")
    order = [value.strip() for value in args.order.split(",") if value.strip()]
    expected_orders = [
        ["table_2", "relay_1", "relay_2", "relay_3", "table_1"],
        ["table_2", "relay_1", "relay_2", "relay_3", "relay_4"],
    ]
    if order not in expected_orders:
        raise ValueError(
            "operational reviewed queue must be one of: "
            + " | ".join(",".join(value) for value in expected_orders)
        )

    module = load_web_module()
    fixed_map = module.load_fixed_map(args.map_yaml, "map")
    queue, digest = module.load_reviewed_queue(
        args.viewpoints, order, args.relays
    )
    if digest != fixed_map["pgm_sha256"]:
        raise ValueError("reviewed queue is bound to another fixed-map PGM")
    view = object.__new__(module.LocalizationView)
    view.map = fixed_map
    view.args = SimpleNamespace(
        robot_radius_m=float(args.robot_radius_m),
        clearance_cost_radius_m=0.50,
        clearance_cost_weight=6.0,
    )
    safe = view.safe_mask()
    checks = []
    for item in queue:
        cell = view.world_to_cell(*item["goal_xyt"][:2])
        ok = bool(cell is not None and safe[cell])
        checks.append(
            {
                "object_id": item["object_id"],
                "viewpoint_id": item["viewpoint_id"],
                "goal_xyt": list(item["goal_xyt"]),
                "cell": None if cell is None else list(cell),
                "safe": ok,
            }
        )
    report = {
        "status": "PASS",
        "mode": "offline_no_ros_no_motion",
        "map_sha256": fixed_map["pgm_sha256"],
        "robot_radius_m": float(args.robot_radius_m),
        "order": order,
        "goals": checks,
    }
    legs = []
    for start, goal in zip(queue, queue[1:]):
        start_cell = view.world_to_cell(*start["goal_xyt"][:2])
        goal_cell = view.world_to_cell(*goal["goal_xyt"][:2])
        route = (
            None
            if start_cell is None or goal_cell is None
            else view.shortest_path(safe, start_cell, goal_cell)
        )
        legs.append(
            {
                "from": start["object_id"],
                "to": goal["object_id"],
                "route_exists": route is not None,
                "path_cells": 0 if route is None else len(route[0]),
            }
        )
    report["legs"] = legs
    by_id = {item["object_id"]: item for item in queue}
    relay2 = by_id["relay_2"]
    relay3 = by_id["relay_3"]
    lateral_heading = math.atan2(
        relay3["goal_xyt"][1] - relay2["goal_xyt"][1],
        relay3["goal_xyt"][0] - relay2["goal_xyt"][0],
    )
    lateral_alignment_error_deg = abs(math.degrees(math.atan2(
        math.sin(
            abs(relay3["goal_xyt"][2] - lateral_heading) - math.pi / 2.0
        ),
        math.cos(
            abs(relay3["goal_xyt"][2] - lateral_heading) - math.pi / 2.0
        ),
    )))
    lateral_contract = {
        "from": "relay_2",
        "to": "relay_3",
        "motion_mode": relay3.get("motion_mode"),
        "relay2_orientation_required": relay2.get(
            "final_orientation_required"
        ),
        "relay3_orientation_required": relay3.get(
            "final_orientation_required"
        ),
        "path_heading_deg": math.degrees(lateral_heading),
        "body_yaw_deg": math.degrees(relay3["goal_xyt"][2]),
        "sideways_alignment_error_deg": lateral_alignment_error_deg,
        "passed": bool(
            relay3.get("motion_mode") == "lateral_path_aligned"
            and relay2.get("final_orientation_required") is True
            and relay3.get("final_orientation_required") is True
            and lateral_alignment_error_deg <= 15.0
        ),
    }
    report["lateral_contract"] = lateral_contract
    if not all(item["safe"] for item in checks) or not all(
        item["route_exists"] for item in legs
    ) or not lateral_contract["passed"]:
        report["status"] = "FAIL"
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
