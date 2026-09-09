import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import threading

import cv2
import numpy as np
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
HANDOFF = Path(
    "/home/fq/BJHYZJ_FQ/navigation_handoff_packages/"
    "G1建图导航交接包_20260813"
)


def _load_tool(name: str):
    path = ROOT / "tools" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_workflow_preserves_human_gates_before_real_goal():
    source = (ROOT / "tools/g1_fixed_map_relocalize_navigation_workflow.sh").read_text()
    assert "First Enter" in source
    assert "remove both shoulder straps" in source
    assert "Second Enter" in source
    assert source.index("Second Enter -> enter POSE") < source.index(
        "Only then remove both shoulder straps"
    )
    assert "NAVIGATION_POSE_STABLE" in source
    assert "--operator-control" in source
    assert "fixed_map_human_reviewed_navigation_20260817.yaml" in source
    assert "--robot-radius-m 0.15" in source
    assert "use_sensor_bridge:=false" in source
    assert "require_operator:=true" in source
    assert "run_g1_active_object_twin.sh" in source
    assert "ENABLE_RGBD_POSE_TF_BRIDGE=1" in source
    assert "env -u NVBLOX_MESH_ENDPOINT -u NVBLOX_MESH_BIND_ENDPOINT" in source
    assert "REQUIRE_LIVE_NVBLOX=1" not in source
    assert "docker start" not in source
    assert "run_g1_fine_inspection_demo.sh" in source
    assert "run_g1_frozen_coarse_provider.py" in source
    assert "FOUNDATIONPOSE_REQUIRE_INITIAL_STATE=1" in source
    assert "G1_POST_INSPECTION_HOLD_SEC=10" in source
    assert 'payload.get("worker_ready") is True' in source
    assert "POSE_TF_READY_ATTEMPTS=1200" in source
    assert "--auto-relocalization-recovery" in source
    assert "--localization-input-freshness-sec 0.85" in source
    assert "--recovery-maximum-attempts 3" in source
    assert "run_g1_reviewed_relation_rerun.py" in source
    assert "http://127.0.0.1:9876" in source
    assert "TWIN_RERUN_CONNECT_URL=rerun+http://127.0.0.1:9877/proxy" in source
    assert "G1_INSPECTION_OPERATOR_DECISION_FILE" in source
    assert "--allow-viewpoint-recording" in source
    assert "REVIEWED_MAP_MESH" in source
    assert "reviewed_semantic_preview.npz" in source
    assert "--navigation-pose-topic /lidar_odometry/pose_fixed" in source
    assert "1 0 0 0 0 1 0 0 0 0 1 0.8" in source
    assert "-1 0 0 0 0 -1 0 0 0 0 1 0.8" not in source
    assert "--enable-reviewed-queue" in source
    assert 'local reviewed_queue_order="table_2,relay_1,relay_2,relay_3,table_1"' in source
    assert "--reviewed-queue-order $reviewed_queue_order" in source
    assert "G1_REVIEWED_QUEUE_START_AT" in source
    assert "--reviewed-queue-start-at" in source
    assert "--require-inspection-completion" in source
    assert "--inspection-history" in source
    assert "fine_grained_inspection_history.jsonl" in source
    assert "EXISTING_CONTROLLER_OWNERSHIP_AND_STAND_VERIFIED" in source
    assert "STOP_THIS_VALIDATED_CONTROLLER" in source
    assert "Refusing to alter any local navigation process while NX state is unknown" in source
    assert source.index("run_nx_sonic_navigation.sh\" status") < source.index(
        "cleanup_navigation_runtime.sh\" --execute"
    )
    start_workflow = source.index("start_workflow()")
    assert source.index(
        "run_nx_sonic_navigation.sh\" status", start_workflow
    ) < source.index("\n  stop_diagnostic_processes\n", start_workflow)
    assert "TOKEN_NAV_ODOM_TOPIC=/lidar_odometry/pose_fixed" in source
    assert "FOUNDATIONPOSE_STATE_DISABLE_DISCONTINUOUS_REACQUISITION=0" in source
    token_adapter = (
        HANDOFF / "runtime/g1pilot_ros/scripts/run_token_navigation_adapter.sh"
    ).read_text()
    assert 'TOKEN_NAV_ODOM_TOPIC="${TOKEN_NAV_ODOM_TOPIC:-/g1pilot/navigation_odom}"' in token_adapter
    assert '--odom-topic "$TOKEN_NAV_ODOM_TOPIC"' in token_adapter
    gateway_config = yaml.safe_load(
        (ROOT / "configs/navigation/g1_fixed_map_navigation_gateway.yaml").read_text(
            encoding="utf-8"
        )
    )["g1_map_localization_gateway"]["ros__parameters"]
    assert gateway_config["pose_timeout"] == pytest.approx(0.85)
    assert "self.declare_parameter('odom_timeout', 0.50)" in (
        HANDOFF
        / "runtime/g1pilot_ros/g1pilot/navigation/nav2point.py"
    ).read_text(encoding="utf-8")
    assert "--odom-timeout 0.5" in token_adapter
    exporter = (ROOT / "tools/export_g1_reviewed_scene_preview.py").read_text()
    twin = (ROOT / "tools/run_g1_live_twin_display.sh").read_text()
    full_twin = (ROOT / "tools/run_g1_full_twin_p4_p7.sh").read_text()
    assert "points_m=points" in exporter
    assert "colors_rgb=colors" in exporter
    assert 'CONDA_BIN="${CONDA_BIN:-/home/fq/miniforge3/bin/conda}"' in twin
    assert 'USE_POINTCLOUD_FALLBACK="${USE_POINTCLOUD_FALLBACK:-0}"' in full_twin


def test_fixed_map_object_sync_reacquires_validated_pose_jumps() -> None:
    workflow = (
        ROOT / "tools/g1_fixed_map_relocalize_navigation_workflow.sh"
    ).read_text(encoding="utf-8")
    service = (
        ROOT / "tools/run_g1_foundationpose_operation_service.py"
    ).read_text(encoding="utf-8")
    launcher = (ROOT / "tools/run_g1_active_object_twin.sh").read_text(
        encoding="utf-8"
    )
    navigation_gate = service.split(
        "navigation_pose_continuity_gate = PoseContinuityGate(", 1
    )[1].split(")", 1)[0]

    assert "allow_discontinuous_reacquisition=True" in navigation_gate
    assert "FOUNDATIONPOSE_STATE_DISABLE_DISCONTINUOUS_REACQUISITION=0" in workflow
    assert "FOUNDATIONPOSE_STATE_JUMP_CONFIRMATION_FRAMES=5" in workflow
    assert "--support-contact-from-online-surface" in launcher
    assert (
        '--support-contact-release-height-m '
        '"${FOUNDATIONPOSE_SUPPORT_CONTACT_RELEASE_HEIGHT_M:-0.06}"'
    ) in launcher
    assert (
        '--support-contact-release-rise-m '
        '"${FOUNDATIONPOSE_SUPPORT_CONTACT_RELEASE_RISE_M:-0.012}"'
    ) in launcher


def test_operator_web_requires_approval_arm_and_execute_confirmation():
    source = (ROOT / "tools/g1_hybrid_localization_web_view.py").read_text()
    assert "draw_inflation_circle" in source
    assert "global_inflation_radius_m" in source
    assert 'f"{object_id.upper()} VIEWPOINT"' in source
    for endpoint in (
        "/approve-localization",
        "/arm-navigation",
        "/execute-shadow-goal",
        "/lock-navigation",
        "/recover-current-leg",
    ):
        assert endpoint in source
    assert "安全恢复当前段（保持SONIC站立）" in source
    assert "CONFIRM_REVIEW_LOCALIZATION_AND_RESUME_CURRENT_LEG" in source
    assert "select and preview a committed-localization goal first" in source
    assert "Token adapter input is not ready" in source
    assert "/g1pilot/token_adapter_input_status" in source
    assert "/g1pilot/goal_reached" in source
    assert "/g1pilot/navigation_state" in source
    assert "已到达目标 / GOAL REACHED" in source
    assert "message.pose.orientation.w = 0.0" in source
    assert "Preview inspection pose" in source
    assert "no-progress-timeout-sec" in source
    assert "navigation_task_state = \"aborted\"" in source
    assert "position_reached_yaw_incomplete" in source
    assert "self.emergency_stop_pub.publish(Bool(data=not enable))" in source
    assert "self.cancel_pub.publish(Bool(data=True))" in source
    assert "ACTUAL WALKED PATH" in source
    assert "/clear-walked-path" in source
    assert "/load-reviewed-queue" in source
    assert "walked_path_latest.json" in source
    assert "inspection navigation hold" in source
    assert "inspection_completed" in source
    assert "/continue-reviewed-queue" in source
    assert "CONFIRM_CONTINUE_TO_NEXT_VIEWPOINT" in source
    assert "relocalization_recovered_review_required" in source
    assert "/record-current-viewpoint" in source
    assert "Record current pose → table2" in source
    assert "--enable-vla-handoff" in source
    assert 'default="/nav_done"' in source
    assert 'default="/grasp_done"' in source
    assert "waiting_vla_grasp_done" in source
    assert "waiting_vla_navigation_port_ready" in source
    assert 'default="/vla/navigation_port_ready"' in source
    assert "vla-handoff-after-navigation-only" in source
    assert "grasp_done_ignored" in source
    assert "operator_release_after_inspection_completed" in source


def test_sequential_vla_mode_disables_camera_and_requires_remote_port_return():
    source = (
        ROOT / "tools/g1_fixed_map_relocalize_navigation_workflow.sh"
    ).read_text(encoding="utf-8")
    assert "G1_VLA_SEQUENTIAL_ACTION_HANDOFF" in source
    assert "G1_VLA_CAMERA_PIPELINE" in source
    assert "sequential_navigation_action_relay.py" in source
    assert "vla_keyboard_task_adapter.py" in source
    assert "vla_topic_bridge.py" in source
    assert "NX SONIC is not currently connected" in source
    assert "--vla-handoff-after-navigation-only" in source
    assert "--vla-navigation-port-ready-topic" in source
    assert "--vla-port-ready-timeout-sec" in source
    assert "run_g1_active_scene_twin.sh" in source
    assert "disabled_external_camera_owner" in source
    assert "D435i/fine inspection/FoundationPose/6D disabled" in source
    assert "g1_vla_place_replay_handoff.py" in source
    assert "table_2,relay_1,relay_2,relay_3,relay_4" in source
    assert "g1_vla_place_replay" in source
    assert "G1_VLA_PERIPHERAL_TMUX_SOCKET" in source
    assert "VLA peripheral post-cleanup gate PASS" in source
    assert "Managed VLA peripheral session disappeared during DREAM cleanup" in source
    assert "VLA camera/LinkerHand failed the post-cleanup liveness gate" in source


def test_vla_wrapper_is_topic_only_and_never_fabricates_failure_success():
    source = (ROOT / "tools/g1_vla_topic_wrapper.py").read_text(
        encoding="utf-8"
    )
    assert "DurabilityPolicy.VOLATILE" in source
    assert "ReliabilityPolicy.RELIABLE" in source
    assert "subprocess.run(args.vla_command, check=False)" in source
    assert "if result.returncode != 0:" in source
    assert "grasp_done will not be published" in source
    assert "create_publisher(Bool, args.grasp_done_topic" in source
    for forbidden in ("cmd_vel", "auto_enable", "emergency_stop", "5556"):
        assert forbidden not in source


def test_reviewed_queue_is_bound_to_active_map_and_orders_small_then_big_table():
    module = _load_tool("g1_hybrid_localization_web_view.py")
    viewpoints = ROOT / "configs/navigation/g1_reviewed_inspection_viewpoints.yaml"
    tasks, digest = module.load_reviewed_queue(
        viewpoints, ["table_2", "table_1"]
    )
    active = module.load_fixed_map(
        ROOT / "configs/navigation/active_fixed_map/active_map.yaml", "map"
    )
    assert digest == active["pgm_sha256"]
    assert [item["object_id"] for item in tasks] == ["table_2", "table_1"]
    assert tasks[0]["goal_xyt"] == pytest.approx(
        (0.9083733639083396, 1.1619836672443717, -0.3050338025357986)
    )
    assert tasks[1]["goal_xyt"] == pytest.approx(
        (3.0873798986272165, 8.279995338440145, 1.175238157458919)
    )
    view = object.__new__(module.LocalizationView)
    view.map = active
    view.args = SimpleNamespace(robot_radius_m=0.15)
    safe = view.safe_mask()
    assert all(
        safe[view.world_to_cell(*task["goal_xyt"][:2])]
        for task in tasks
    )


def test_reviewed_queue_loads_three_noninspection_relays_between_tables():
    module = _load_tool("g1_hybrid_localization_web_view.py")
    tasks, digest = module.load_reviewed_queue(
        ROOT / "configs/navigation/g1_reviewed_inspection_viewpoints.yaml",
        ["table_2", "relay_1", "relay_2", "relay_3", "table_1"],
        ROOT / "configs/navigation/g1_reviewed_navigation_relays.yaml",
    )

    assert len(digest) == 64
    assert [item["object_id"] for item in tasks] == [
        "table_2",
        "relay_1",
        "relay_2",
        "relay_3",
        "table_1",
    ]
    assert [item["inspection_required"] for item in tasks] == [
        True,
        False,
        False,
        False,
        True,
    ]
    assert tasks[2]["final_orientation_required"] is True
    assert tasks[3]["motion_mode"] == "lateral_path_aligned"
    assert tasks[3]["final_orientation_required"] is True


def test_vla_demo_queue_ends_at_reviewed_relay4_place_point():
    module = _load_tool("g1_hybrid_localization_web_view.py")
    tasks, digest = module.load_reviewed_queue(
        ROOT / "configs/navigation/g1_reviewed_inspection_viewpoints.yaml",
        ["table_2", "relay_1", "relay_2", "relay_3", "relay_4"],
        ROOT / "configs/navigation/g1_reviewed_navigation_relays.yaml",
    )
    assert len(digest) == 64
    assert [item["object_id"] for item in tasks] == [
        "table_2", "relay_1", "relay_2", "relay_3", "relay_4"
    ]
    relay4 = tasks[-1]
    assert relay4["goal_xyt"] == pytest.approx(
        (3.1242255773308782, 8.327325602559178, 1.3364259177806999)
    )
    assert relay4["task_type"] == "relay"
    assert relay4["inspection_required"] is False
    assert relay4["final_orientation_required"] is True
    assert relay4["motion_mode"] == "forward_path"


def test_reviewed_relays_are_position_only_while_tables_keep_final_yaw():
    module = _load_tool("g1_hybrid_localization_web_view.py")
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.reviewed_queue = [
        {
            "object_id": "relay_1",
            "viewpoint_id": "relay_1::navigation_fixed_01",
            "goal_xyt": (1.0, 2.0, 1.2),
            "task_type": "relay",
            "inspection_required": False,
            "final_orientation_required": False,
            "motion_mode": "forward_path",
        },
        {
            "object_id": "table_1",
            "viewpoint_id": "table_1::navigation_fixed_01",
            "goal_xyt": (3.0, 4.0, 0.7),
            "task_type": "inspection",
            "inspection_required": True,
            "final_orientation_required": True,
            "motion_mode": "forward_path",
        },
    ]
    captured = []

    def plan(goal, *, require_final_orientation, metadata):
        captured.append((goal, require_final_orientation, metadata))
        return {**metadata, "goal_xyt": list(goal)}

    view._plan_world_goal = plan

    view.plan_reviewed_queue_goal(0)
    view.plan_reviewed_queue_goal(1)

    assert captured[0][1] is False
    assert captured[0][2]["reviewed_task_type"] == "relay"
    assert captured[1][1] is True
    assert captured[1][2]["reviewed_task_type"] == "inspection"


def test_reviewed_queue_restores_completed_table2_after_relocalization(tmp_path):
    module = _load_tool("g1_hybrid_localization_web_view.py")
    history = tmp_path / "inspection_history.jsonl"
    history.write_text(
        json.dumps(
            {
                "event": "inspection_completed",
                "target_object_id": "table_2",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    queue = [
        {"object_id": "table_2", "viewpoint_id": "table2-vp"},
        {"object_id": "table_1", "viewpoint_id": "table1-vp"},
    ]

    restored = module.reviewed_queue_completed_prefix(queue, history, None)

    assert [item["object_id"] for item in restored] == ["table_2"]
    assert restored[0]["inspection_event"] == "inspection_completed"


def test_reviewed_queue_restores_audited_relay_arrival_after_web_restart(
    tmp_path,
):
    module = _load_tool("g1_hybrid_localization_web_view.py")
    history = tmp_path / "inspection_history.jsonl"
    history.write_text(
        json.dumps(
            {
                "event": "inspection_completed",
                "target_object_id": "table_2",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    progress = tmp_path / "reviewed_queue_progress.jsonl"
    progress.write_text(
        json.dumps(
            {
                "event": "reviewed_queue_navigation_reached",
                "object_id": "relay_1",
                "viewpoint_id": "relay1-vp",
                "queue_index": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    queue = [
        {
            "object_id": "table_2",
            "viewpoint_id": "table2-vp",
            "task_type": "inspection",
            "inspection_required": True,
        },
        {
            "object_id": "relay_1",
            "viewpoint_id": "relay1-vp",
            "task_type": "relay",
            "inspection_required": False,
        },
        {
            "object_id": "relay_2",
            "viewpoint_id": "relay2-vp",
            "task_type": "relay",
            "inspection_required": False,
        },
    ]

    restored = module.reviewed_queue_completed_prefix(
        queue, history, None, progress
    )

    assert [item["object_id"] for item in restored] == [
        "table_2",
        "relay_1",
    ]
    assert restored[-1]["inspection_event"] == "navigation_reached"
    assert restored[-1]["task_type"] == "relay"


def test_navigation_only_table2_arrival_survives_approve_and_web_restart(
    tmp_path,
):
    module = _load_tool("g1_hybrid_localization_web_view.py")
    progress = tmp_path / "reviewed_queue_progress.jsonl"
    progress.write_text(
        "\n".join(
            json.dumps(item)
            for item in (
                {
                    "event": "reviewed_queue_navigation_reached",
                    "object_id": "table_2",
                    "viewpoint_id": "table2-vp",
                    "queue_index": 0,
                    "inspection_required": False,
                    "task_type": "inspection",
                },
                {
                    "event": "reviewed_queue_navigation_reached",
                    "object_id": "relay_1",
                    "viewpoint_id": "relay1-vp",
                    "queue_index": 1,
                    "inspection_required": False,
                    "task_type": "relay",
                },
                {
                    "event": "reviewed_queue_navigation_reached",
                    "object_id": "relay_2",
                    "viewpoint_id": "relay2-vp",
                    "queue_index": 2,
                    "inspection_required": False,
                    "task_type": "relay",
                },
            )
        )
        + "\n",
        encoding="utf-8",
    )
    queue = [
        {
            "object_id": "table_2",
            "viewpoint_id": "table2-vp",
            "task_type": "inspection",
            "inspection_required": True,
        },
        {
            "object_id": "relay_1",
            "viewpoint_id": "relay1-vp",
            "task_type": "relay",
            "inspection_required": False,
        },
        {
            "object_id": "relay_2",
            "viewpoint_id": "relay2-vp",
            "task_type": "relay",
            "inspection_required": False,
        },
        {
            "object_id": "relay_3",
            "viewpoint_id": "relay3-vp",
            "task_type": "relay",
            "inspection_required": False,
        },
    ]

    restored = module.reviewed_queue_completed_prefix(
        queue, None, None, progress
    )

    assert [item["object_id"] for item in restored] == [
        "table_2",
        "relay_1",
        "relay_2",
    ]
    assert restored[0]["inspection_event"] == "navigation_reached"
    assert queue[len(restored)]["object_id"] == "relay_3"


def test_reviewed_queue_start_override_is_only_a_minimum_and_keeps_later_progress(
    tmp_path,
):
    module = _load_tool("g1_hybrid_localization_web_view.py")
    progress = tmp_path / "reviewed_queue_progress.jsonl"
    progress.write_text(
        "\n".join(
            json.dumps(
                {
                    "event": "reviewed_queue_navigation_reached",
                    "object_id": object_id,
                    "viewpoint_id": f"{object_id}-vp",
                    "queue_index": index,
                }
            )
            for index, object_id in ((2, "relay_2"), (3, "relay_3"))
        )
        + "\n",
        encoding="utf-8",
    )
    queue = [
        {
            "object_id": object_id,
            "viewpoint_id": f"{object_id}-vp",
            "task_type": "inspection" if "table" in object_id else "relay",
            "inspection_required": "table" in object_id,
        }
        for object_id in (
            "table_2",
            "relay_1",
            "relay_2",
            "relay_3",
            "table_1",
        )
    ]

    restored = module.reviewed_queue_completed_prefix(
        queue,
        None,
        None,
        progress,
        minimum_completed_prefix=2,
    )

    assert [item["object_id"] for item in restored] == [
        "table_2",
        "relay_1",
        "relay_2",
        "relay_3",
    ]
    assert restored[1]["inspection_event"] == "explicit_test_start_override"
    assert restored[2]["inspection_event"] == "navigation_reached"
    assert restored[3]["inspection_event"] == "navigation_reached"


def test_walked_path_segments_reject_localization_jump_as_distance():
    module = _load_tool("g1_hybrid_localization_web_view.py")
    view = object.__new__(module.LocalizationView)
    view.lock = threading.RLock()
    view.args = SimpleNamespace(
        walked_path_min_distance_m=0.03,
        walked_path_segment_jump_m=0.75,
        walked_path_maximum_points=1000,
    )
    view.status = {"initialized": True}
    view.walked_path_segments = []
    view.walked_path_total_distance_m = 0.0
    view.walked_path_last_time = 0.0
    view._append_walked_pose((0.0, 0.0, 0.0), 1.0)
    view._append_walked_pose((0.0, 0.0, 0.0), 2.9)
    view._append_walked_pose((0.0, 0.0, 0.0), 4.8)
    view._append_walked_pose((0.10, 0.0, 0.0), 4.9)
    view._append_walked_pose((2.0, 2.0, 0.0), 5.0)
    assert len(view.walked_path_segments) == 2
    assert view.walked_path_total_distance_m == pytest.approx(0.10)


def test_web_preview_clearance_cost_prefers_corridor_center():
    module = _load_tool("g1_hybrid_localization_web_view.py")
    view = object.__new__(module.LocalizationView)
    height, width = 11, 17
    cells = np.zeros((height, width), dtype=np.int16)
    cells[0, :] = 100
    cells[-1, :] = 100
    view.map = {
        "cells": cells,
        "height": height,
        "width": width,
        "resolution": 0.10,
        "origin": (0.0, 0.0, 0.0),
    }
    view.args = SimpleNamespace(
        robot_radius_m=0.10,
        clearance_cost_radius_m=0.50,
        clearance_cost_weight=6.0,
    )
    safe = view.safe_mask()

    result = view.shortest_path(safe, (2, 1), (2, 15))

    assert result is not None
    path, _cost = result
    assert max(row for row, _column in path[2:-2]) >= 4


def test_goal_completion_explicitly_clears_nav2point_path():
    source = (
        HANDOFF
        / "runtime/g1pilot_ros/g1pilot/navigation/dijkstra_planner.py"
    ).read_text()
    callback = source[source.index("def cb_goal_reached"):source.index("def cb_cancel")]
    assert "empty=Path()" in callback
    assert "self.pub_path.publish(empty)" in callback


def test_inspection_pose_latches_position_before_bounded_final_yaw():
    nav2point = (
        HANDOFF
        / "runtime/g1pilot_ros/g1pilot/navigation/nav2point.py"
    ).read_text(encoding="utf-8")
    launch = (
        HANDOFF / "runtime/g1pilot_ros/launch/navigation_sonic.launch.py"
    ).read_text(encoding="utf-8")
    turn_gate = (
        HANDOFF
        / "runtime/g1pilot_ros/g1pilot/navigation/turn_execution_gate.py"
    ).read_text(encoding="utf-8")

    assert "'goal_trigger_tolerance': 0.20" in launch
    assert "'goal_tolerance': 0.30" in launch
    assert "'position_only_goal_trigger_tolerance': 0.20" in launch
    assert "'position_only_goal_tolerance': 0.35" in launch
    assert "'goal_yaw_trigger_tolerance': 0.1396263402" in launch
    assert "'goal_yaw_tolerance': 0.2617993878" in launch
    assert "'precision_goal_trigger_tolerance': 0.15" in launch
    assert "'precision_goal_tolerance': 0.20" in launch
    assert "'precision_goal_yaw_trigger_tolerance': 0.0872664626" in launch
    assert "'precision_goal_yaw_tolerance': 0.1396263402" in launch
    assert "navigation_arrival_profile_topic" in nav2point
    assert "def cb_arrival_profile" in nav2point
    assert "precision_table2" in nav2point
    assert "'final_yaw_minimum_turn_time': 0.35" in launch
    assert "'final_yaw_reversal_settle_time': 0.60" in launch
    assert "self.final_yaw_turn_gate.update" in nav2point
    assert "FINAL_YAW_SETTLE" in nav2point
    assert "yaw_error_rad * self.direction < 0.0" in turn_gate
    assert "take the long way around" in turn_gate


def test_gateway_keeps_independent_freshness_and_map_gates():
    config = yaml.safe_load(
        (ROOT / "configs/navigation/g1_fixed_map_navigation_gateway.yaml").read_text()
    )["g1_map_localization_gateway"]["ros__parameters"]
    assert config["confidence_threshold"] == 0.50
    assert config["confidence_exit_threshold"] == 0.30
    assert config["localization_hold_time"] == 2.0
    assert config["allow_unknown_robot_pose"] is False
    assert config["allow_unknown_goal"] is False
    assert config["input_global_pose_topic"] == "/localization/global_pose"
    localizer_source = Path(
        "/home/fq/BJHYZJ_FQ/navigation_handoff_packages/"
        "g1_hybrid_localization_handoff_20260814/src/"
        "g1_hybrid_localization/g1_hybrid_localization/hybrid_localizer.py"
    ).read_text(encoding="utf-8")
    localizer_config = yaml.safe_load(
        Path(
            "/home/fq/BJHYZJ_FQ/navigation_handoff_packages/"
            "g1_hybrid_localization_handoff_20260814/src/"
            "g1_hybrid_localization/config/hybrid_2d_localization.yaml"
        ).read_text(encoding="utf-8")
    )["/**"]["ros__parameters"]
    assert localizer_config["minimum_match_score"] == 0.50
    assert localizer_config["tracking_minimum_match_score"] == 0.30
    assert "if initializing else self.tracking_minimum_match_score" in localizer_source
    assert "tracking_score_threshold" in localizer_source


def test_fixed_pgm_is_flipped_once_into_ros_occupancy_rows():
    module = _load_tool("g1_fixed_map_contract_publisher.py")
    yaml_path = (
        ROOT / "configs/navigation/active_fixed_map/active_map.yaml"
    ).resolve()
    config = yaml.safe_load(yaml_path.read_text())
    image = cv2.imread(str((yaml_path.parent / config["image"]).resolve()), 0)
    message, _digest = module.load_map(yaml_path, "map")
    cells = np.asarray(message.data, dtype=np.int16).reshape(image.shape)

    occupancy = (255.0 - image.astype(np.float64)) / 255.0
    expected = np.full(image.shape, -1, dtype=np.int16)
    expected[occupancy > float(config["occupied_thresh"])] = 100
    expected[occupancy < float(config["free_thresh"])] = 0
    assert np.array_equal(cells, np.flipud(expected))


def test_nx_perception_has_explicit_navigation_pose_preserve_mode():
    source = (
        HANDOFF / "runtime/g1pilot_ros/scripts/run_nx_perception.sh"
    ).read_text()
    assert "NAVIGATION_POSE_STABLE" in source
    assert "[s]onic_token_navigation_controller.py.*--real" in source
    assert "/cloud_registered_world_nav" in source
    workflow = (ROOT / "tools/g1_fixed_map_relocalize_navigation_workflow.sh").read_text()
    assert "NX_PERCEPTION_MODE=navigation NX_PERCEPTION_PRESERVE_CONTROL=NAVIGATION_POSE_STABLE" in workflow
    assert "NX_PERCEPTION_MODE=mapping NX_PERCEPTION_PRESERVE_CONTROL=NAVIGATION_POSE_STABLE" not in workflow


def test_pose_feedback_is_required_after_stage2_before_strap_check():
    source = (
        HANDOFF
        / "runtime/gear_sonic/scripts/sonic_token_navigation_controller.py"
    ).read_text()
    second_enter = source.index("Second Enter: enter POSE")
    pre_pose = source[
        source.index("feedback_deadline = time.monotonic() + 20.0"):second_enter
    ]
    fresh_feedback = source.index(
        "feedback.require_fresh(args.feedback_timeout)", second_enter
    )
    ready_file = source.index("args.ready_file.touch()", second_enter)
    assert second_enter < fresh_feedback < ready_file
    assert "Keep both shoulder straps attached" in source
    assert "publisher.command(start=True, stop=False, planner=True)" in pre_pose
    assert "refusing POSE transition" in pre_pose
    assert "/g1pilot/token_adapter_input_status" in source
    assert "ReliabilityPolicy.RELIABLE" in source
    assert "latch_external_fault" in source
    assert "NX watchdog owns" in source
    assert "time.monotonic() - feedback.last_seen <= 0.25" in source


def test_fine_worker_consumes_operator_continue_without_marking_inspected(tmp_path):
    module = _load_tool("run_g1_local_inspection.py")
    decisions = tmp_path / "operator_queue_decisions.jsonl"
    decisions.write_text(
        '{"event":"operator_continue_to_next_navigation",'
        '"target_object_id":"table_2"}\n',
        encoding="utf-8",
    )
    assert module.load_operator_continue_ids(tmp_path, decisions.name) == {
        "table_2"
    }
    assert not (tmp_path / "inspection_visited_ids.txt").exists()


def test_reviewed_relation_browser_renders_frozen_graph_without_keyframes():
    module = _load_tool("run_g1_reviewed_relation_rerun.py")
    graph = json.loads(
        (
            ROOT
            / "demo_assets/g1_reviewed_coarse_20260814_mapnav153610_rev0003/"
            "coarse/scene_graph.json"
        ).read_text()
    )
    image = module.hierarchy_image(graph)
    assert image.shape == (720, 960, 3)
    markdown = module.scene_markdown(graph, Path("scene_graph.json"), {})
    assert "coarse keyframe mapping: disabled" in markdown


def test_fine_inspection_requires_sustained_current_foundationpose_tracking():
    module = _load_tool("run_g1_local_inspection.py")
    object_ids = ["coke_1"]
    transient = {
        "bootstrap_registered_object_ids": object_ids,
        "map_state_estimates_by_object": {"coke_1": 1},
        "latest_tracking_state_by_object": {"coke_1": "TRACKING"},
        "consecutive_tracking_states_by_object": {"coke_1": 1},
    }
    ready, audit = module.foundationpose_initial_health_ready(
        transient,
        object_ids,
        minimum_states=10,
        consecutive_tracking_states=5,
    )
    assert ready is False
    assert audit["coke_1"]["map_state_count"] == 1

    sustained = {
        **transient,
        "map_state_estimates_by_object": {"coke_1": 12},
        "consecutive_tracking_states_by_object": {"coke_1": 7},
    }
    ready, audit = module.foundationpose_initial_health_ready(
        sustained,
        object_ids,
        minimum_states=10,
        consecutive_tracking_states=5,
    )
    assert ready is True
    assert audit["coke_1"]["latest_tracking_state"] == "TRACKING"


def test_dynamic_foundationpose_targets_use_current_live_red_bootstrap():
    service = (
        ROOT / "tools/run_g1_foundationpose_operation_service.py"
    ).read_text(encoding="utf-8")
    dynamic = service[
        service.index("def discover_dynamic_targets()") : service.index(
            "started = time.monotonic()", service.index("def discover_dynamic_targets()")
        )
    ]
    assert "if args.bootstrap_current_red_instances" in dynamic
    assert "registered[object_id] = False" in dynamic
    assert '"confirmed_current_live_red_rgbd_frame"' in dynamic
    assert "sole_instance_recovery" in service
    assert "duplicate_instance_targeted_recovery_count" in service
    assert "horizontal_separation" in service


def test_saved_rgbd_replay_rejects_long_silent_tracking_gaps():
    module = _load_tool("replay_g1_foundationpose_saved_rgbd.py")

    def states(sequences):
        return [
            {
                "object_id": object_id,
                "seq": sequence,
                "tracking_state": "TRACKING",
                "position_m": [0.001 * sequence, offset, 0.80],
            }
            for sequence in sequences
            for object_id, offset in (("can_1", 0.0), ("can_2", 0.2))
        ]

    complete = module.evaluate_states(
        states(range(1, 101)),
        2,
        0.79,
        10.0,
        100,
    )
    assert complete["status"] == "PASS"
    assert complete["checks"]["state_coverage"] is True

    silent = module.evaluate_states(
        states([*range(1, 41), *range(90, 101)]),
        2,
        0.79,
        10.0,
        100,
    )
    assert silent["status"] == "FAIL"
    assert silent["checks"]["state_coverage"] is False
