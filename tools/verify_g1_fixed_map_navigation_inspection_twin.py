#!/usr/bin/env python3
"""Fail-closed verifier for one fixed-map navigation/inspection/twin run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    root = args.run_dir.expanduser().resolve()
    semantic = root / "semantic" / root.name
    top = load(root / "complete_stack_summary.json")
    bridge = load(root / "fixed_map_navigation_bridge_status.json")
    fp = load(root / "twin/active_object/foundationpose/report.json")
    omni = load(root / "twin/active_object/twin/live/omnigibson/report.json")
    rerun = load(root / "twin/active_object/twin/live/rerun/report.json")
    acceptance = load(root / "twin/acceptance_report.json")
    graph = load(semantic / "total_scene_graph_latest.json")
    history = [
        json.loads(line)
        for line in (semantic / "fine_grained_inspection_history.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    completed = [item for item in history if item.get("event") == "inspection_completed"]
    nodes = graph.get("nodes") or {}
    node_values = nodes.values() if isinstance(nodes, dict) else nodes
    coke_nodes = [
        item
        for item in node_values
        if isinstance(item, dict)
        and any(token in str(item.get("class_name") or "").lower() for token in ("cola", "coke"))
    ]
    checks = {
        "top_completed": top.get("outcome") == "completed",
        "bridge_all_goals_completed": (
            int(bridge.get("queue_size") or 0) > 0
            and int(bridge.get("goals_completed") or 0)
            == int(bridge.get("queue_size") or -1)
        ),
        "bridge_relocalization_verified": (bridge.get("relocalization_quality") or {}).get("ok") is True,
        "fine_completed_for_each_goal": len(completed) >= int(bridge.get("queue_size") or 0),
        "scene_graph_has_coke": bool(coke_nodes),
        "foundationpose_live_6d": (
            fp.get("mode") == "foundationpose"
            and fp.get("live_g1_foundationpose_inference_claim") is True
            and int(fp.get("target_count") or 0) >= 1
            and int(fp.get("foundationpose_estimates") or 0) > 0
            and int(fp.get("map_object_twin_states") or 0) > 0
            and int(fp.get("failed_frames", -1)) == 0
        ),
        "omnigibson_sync": (
            omni.get("status") == "PASS"
            and int(omni.get("object_applied_estimates") or 0) > 0
            and int(omni.get("object_rejected_estimates", -1)) == 0
        ),
        "rerun_sync": (
            rerun.get("status") == "PASS"
            and int(rerun.get("object_estimates_visualized") or 0) > 0
            and int(rerun.get("object_estimates_rejected", -1)) == 0
        ),
        "final_acceptance": acceptance.get("status") == "PASS",
    }
    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "run_dir": str(root),
        "checks": checks,
        "inspection_completed_events": len(completed),
        "coke_nodes": len(coke_nodes),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
