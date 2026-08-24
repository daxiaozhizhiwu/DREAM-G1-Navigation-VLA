#!/usr/bin/env python3
"""Verify a no-navigation, no-relocalization session-local table fine twin."""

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
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    root = Path(args.run_dir).expanduser().resolve()
    semantic = root / "semantic" / root.name

    top = load(root / "complete_stack_summary.json")
    goal = load(semantic / "session_local_static_table_goal.json")
    hold = load(semantic / "inspection_hold_latest.json")
    graph = load(semantic / "total_scene_graph_latest.json")
    foundationpose = load(
        root / "twin" / "active_object" / "foundationpose" / "report.json"
    )
    omnigibson = load(
        root
        / "twin"
        / "active_object"
        / "twin"
        / "live"
        / "omnigibson"
        / "report.json"
    )
    rerun = load(
        root
        / "twin"
        / "active_object"
        / "twin"
        / "live"
        / "rerun"
        / "report.json"
    )
    acceptance = load(root / "twin" / "acceptance_report.json")
    target_id = str((goal.get("target_object") or {}).get("object_id") or "")

    history = [
        json.loads(line)
        for line in (
            semantic / "fine_grained_inspection_history.jsonl"
        ).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    completed = [
        item
        for item in history
        if item.get("event") == "inspection_completed"
        and item.get("target_object_id") == target_id
    ]
    fine = completed[-1] if completed else {}
    local_graph_path = Path(str(fine.get("local_scene_graph") or ""))
    local_dir = local_graph_path.parent if local_graph_path.is_file() else Path()
    vlm_usage = (
        load(local_dir / "mllm_api_usage_summary.json")
        if local_dir and (local_dir / "mllm_api_usage_summary.json").is_file()
        else {}
    )
    vlm_verification = (
        load(local_dir / "mllm_local_object_verification.json")
        if local_dir
        and (local_dir / "mllm_local_object_verification.json").is_file()
        else {}
    )
    capture_dir = Path(str(fine.get("capture_dir") or ""))
    bootstrap_dir = semantic / "foundationpose_target_updates" / capture_dir.name
    bootstrap = (
        load(bootstrap_dir / "bootstrap_report.json")
        if capture_dir.name and (bootstrap_dir / "bootstrap_report.json").is_file()
        else {}
    )
    target_config = (
        load(bootstrap_dir / "g1_coke_targets.json")
        if (bootstrap_dir / "g1_coke_targets.json").is_file()
        else {}
    )
    verified_cans = [
        item
        for item in (vlm_verification.get("reports") or [])
        if isinstance(item, dict)
        and item.get("status") == "verified"
        and item.get("answer") is True
        and any(
            name in str(item.get("corrected_label") or item.get("class_name") or "").lower()
            for name in ("can", "cola", "coke")
        )
    ]
    target_entries = target_config.get("targets") or []
    nodes = graph.get("nodes") or {}
    cans = [
        node
        for node in nodes.values()
        if isinstance(node, dict)
        and node.get("parent_id") == target_id
        and node.get("parent_relation") == "on"
        and any(
            name in str(node.get("class_name") or "").lower()
            for name in ("can", "cola", "coke")
        )
    ]
    checks = {
        "run_completed": top.get("outcome") == "completed",
        "session_local_coordinate_scope": (
            top.get("map_pose_authority")
            == "current_fast_lio_session_local_no_reviewed_map_alignment"
            and top.get("coordinate_scope")
            == "current_fast_lio_session_only_no_reviewed_global_alignment"
            and top.get("reviewed_global_assets_loaded") is False
            and not (semantic / "relocalization_result.json").exists()
        ),
        "no_navigation_or_motion": (
            top.get("autonomous_navigation") is False
            and top.get("motion_control_by_this_process") is False
            and top.get("motion_publishers") == []
        ),
        "live_table_latched": (
            bool(target_id)
            and goal.get("reviewed_map_alignment") is False
            and goal.get("motion_command_published") is False
            and goal.get("trigger_mode")
            == "startup_immediate_no_navigation_arrival"
            and "goal_xyt" not in goal
            and "goal_yaw_deg" not in goal
        ),
        "table_fine_completed": (
            bool(fine) and int(fine.get("local_objects_attached") or 0) >= 1
        ),
        "vlm_coke_verified": (
            int(vlm_usage.get("calls_with_usage") or 0) >= 1
            and bool(verified_cans)
        ),
        "depth_backprojection_and_mesh_bootstrap": (
            bootstrap.get("status") == "PASS"
            and bootstrap.get("ground_truth_consumed") is False
            and int(bootstrap.get("candidate_count") or 0) >= 1
            and all(
                float(item.get("median_depth_m") or 0.0) > 0.0
                and float(item.get("valid_depth_ratio") or 0.0) >= 0.60
                for item in (bootstrap.get("candidate_metrics") or [])
                if isinstance(item, dict) and item.get("passed") is True
            )
            and bool(target_entries)
            and all(
                item.get("asset_id") == "coke_can_v1"
                and Path(str(item.get("mesh_path") or "")).is_file()
                and Path(str(item.get("initial_mask_path") or "")).is_file()
                for item in target_entries
                if isinstance(item, dict)
            )
        ),
        "foundationpose_handshake": (
            (fine.get("foundationpose_initialization") or {}).get("ok") is True
            and (fine.get("post_foundationpose_sync_hold") or {}).get(
                "completed"
            )
            is True
        ),
        "hold_released": (
            hold.get("hold_position_required") is False
            and hold.get("phase") in {"released", "stopped"}
        ),
        "coke_on_live_table": bool(cans),
        "foundationpose_live_6d": (
            foundationpose.get("mode") == "foundationpose"
            and foundationpose.get("live_g1_foundationpose_inference_claim")
            is True
            and int(foundationpose.get("target_count") or 0) >= 1
            and int(foundationpose.get("foundationpose_estimates") or 0) > 0
            and int(foundationpose.get("map_object_twin_states") or 0) > 0
            and int(foundationpose.get("failed_frames", -1)) == 0
        ),
        "motion_profile_contract": (
            (
                foundationpose.get("human_hand_object_motion") is True
                and foundationpose.get("static_supported_objects") is False
            )
            or (
                foundationpose.get("static_supported_objects") is True
                and foundationpose.get("human_hand_object_motion") is False
                and foundationpose.get("static_supported_output_gate") is True
                and int(foundationpose.get("static_pose_latches") or 0)
                == int(foundationpose.get("target_count") or 0)
                and int(foundationpose.get("static_pose_holds") or 0) > 0
                and not foundationpose.get("static_pose_rejections")
            )
        ),
        "omnigibson_sync": (
            omnigibson.get("status") == "PASS"
            and int(omnigibson.get("object_applied_estimates") or 0) > 0
            and int(omnigibson.get("object_rejected_estimates", -1)) == 0
        ),
        "rerun_sync": (
            rerun.get("status") == "PASS"
            and int(rerun.get("object_estimates_visualized") or 0) > 0
            and int(rerun.get("object_estimates_rejected", -1)) == 0
        ),
        "final_acceptance": acceptance.get("status") == "PASS",
    }
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
