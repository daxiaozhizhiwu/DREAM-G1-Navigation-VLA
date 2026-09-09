import importlib.util
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_module():
    path = ROOT / "tools/g1_agent_navigation_service.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def fixture_args(tmp_path: Path, *, motion_authorized: bool = False):
    map_yaml = tmp_path / "map.yaml"
    map_image = tmp_path / "map.pgm"
    map_yaml.write_text("image: map.pgm\nresolution: 0.05\n", encoding="utf-8")
    map_image.write_bytes(b"P5\n1 1\n255\n\xff")
    map_sha256 = hashlib.sha256(map_image.read_bytes()).hexdigest()
    graph = {
        "root_id": "floor_0",
        "nodes": {
            "floor_0": {
                "node_id": "floor_0",
                "class_name": "floor",
                "children": ["table_1", "table_2"],
                "center": [0, 0, 0],
            },
            "table_1": {"node_id": "table_1", "class_name": "table"},
            "table_2": {"node_id": "table_2", "class_name": "table"},
        },
        "edges": [],
    }
    base_graph = tmp_path / "base.json"
    base_graph.write_text(json.dumps(graph), encoding="utf-8")
    viewpoints = tmp_path / "viewpoints.yaml"
    viewpoints.write_text(
        json.dumps(
            {
                "operator_reviewed": True,
                "navigation_map": {"content_sha256": map_sha256},
                "viewpoints": {
                    "table_2": [{"navigation_goal_xyt": [0.9948137550501258, 1.402057782965935, -0.3193204258080712]}],
                    "table_1": [{"navigation_goal_xyt": [3.0873798986272165, 8.279995338440145, 1.175238157458919]}],
                },
            }
        ),
        encoding="utf-8",
    )
    relays = tmp_path / "relays.yaml"
    relays.write_text(
        json.dumps(
            {
                "operator_reviewed": True,
                "navigation_map": {"content_sha256": map_sha256},
                "waypoints": {
                    "relay_2": {
                        "navigation_goal_xyt": [3.733075988421528, 6.215369909530748, 2.718279944258407],
                        "arrival_yaw_rad": 2.718279944258407,
                        "arrival_orientation_required": True,
                    },
                    "relay_3": {
                        "navigation_goal_xyt": [4.185939449618811, 7.560143924693016, 2.7689146673931306],
                        "motion_mode": "lateral_path_aligned",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    return SimpleNamespace(
        output_dir=tmp_path / "agent",
        map_yaml=map_yaml,
        reviewed_viewpoints=viewpoints,
        reviewed_relays=relays,
        base_graph=base_graph,
        fine_graph=tmp_path / "fine.json",
        camera_rgb=tmp_path / "rgb.png",
        camera_depth=tmp_path / "depth.png",
        camera_intrinsics=tmp_path / "intrinsics.npy",
        web_url="http://127.0.0.1:9882",
        web_timeout_sec=1.0,
        ready_wait_sec=1.0,
        operator_approval_wait_sec=1.0,
        navigation_timeout_sec=1.0,
        inspection_timeout_sec=1.0,
        motion_authorized=motion_authorized,
        api_token="",
        six_d_control_file=None,
        navigation_only=True,
        navigation_relay_host="",
        retain_command_result_sec=3600.0,
    )


def navigation_payload(module, *, command_id, task_id="task-1", leg_index=1):
    contracts = {
        1: ("table_2", "", "forward_path", module.TABLE2_XYT),
        2: ("door_1", "door_approach", "forward_path", module.DOOR_APPROACH_XYT),
        3: ("door_1", "door_lateral_exit", "lateral_path_aligned", module.DOOR_EXIT_XYT),
        4: ("table_1", "table1_approach", "forward_path", module.TABLE1_XYT),
    }
    target_id, route_phase, motion_mode, goal_xyt = contracts[leg_index]
    return {
        "contract_version": module.CONTRACT_VERSION,
        "command_id": command_id,
        "task_id": task_id,
        "target_id": target_id,
        "route_phase": route_phase,
        "leg_index": leg_index,
        "frame_id": "map",
        "goal_xyt": list(goal_xyt),
        "motion_mode": motion_mode,
        "require_final_orientation": True,
    }


def test_door_overlay_is_agent_only_and_describes_three_leg_contract(tmp_path):
    module = load_module()
    original = {
        "root_id": "floor_0",
        "nodes": {"floor_0": {"node_id": "floor_0", "children": []}},
        "edges": [],
    }
    result = module.add_narrow_door_contract(original)
    assert "door_1" not in original["nodes"]
    door = result["nodes"]["door_1"]
    assert door["semantic_role"] == "narrow_traversable_passage"
    contract = door["evidence"]["navigation_contract"]
    assert contract["door_approach"]["motion_mode"] == "forward_path"
    assert contract["door_lateral_exit"]["motion_mode"] == "lateral_path_aligned"
    assert len(result["agent_navigation_contract"]["table2_to_table1"]) == 3
    agent_contract = result["agent_navigation_contract"]
    assert agent_contract["contract_version"] == module.CONTRACT_VERSION
    assert agent_contract["frame_id"] == "map"
    assert [leg["leg_index"] for leg in agent_contract["legs"]] == [1, 2, 3, 4]
    assert [leg["target_id"] for leg in agent_contract["legs"]] == [
        "table_2", "door_1", "door_1", "table_1"
    ]
    assert all(leg["require_final_orientation"] is True for leg in agent_contract["legs"])


def test_agent_navigation_is_fail_closed_without_startup_authorization(tmp_path):
    module = load_module()
    bridge = module.AgentBridge(fixture_args(tmp_path))
    with pytest.raises(ValueError, match="disabled by workflow startup policy"):
        bridge.submit_navigation(navigation_payload(module, command_id="nav-1"))


def test_agent_lateral_mode_is_restricted_to_reviewed_door_sequence(tmp_path):
    module = load_module()
    bridge = module.AgentBridge(
        fixture_args(tmp_path, motion_authorized=True)
    )
    invalid = navigation_payload(module, command_id="unsafe-lateral", leg_index=3)
    invalid["target_id"] = "table_1"
    with pytest.raises(module.AgentAPIError) as error:
        bridge.submit_navigation(invalid)
    assert error.value.code == "INVALID_ROUTE_PHASE"
    with pytest.raises(module.AgentAPIError) as error:
        bridge.submit_navigation(
            navigation_payload(module, command_id="premature-lateral", leg_index=3)
        )
    assert error.value.code == "INVALID_LEG_ORDER"


def test_table1_is_rejected_before_reviewed_door_sequence(tmp_path):
    module = load_module()
    bridge = module.AgentBridge(
        fixture_args(tmp_path, motion_authorized=True)
    )
    with pytest.raises(module.AgentAPIError) as error:
        bridge.submit_navigation(
            navigation_payload(
                module,
                command_id="unsafe-direct-table1",
                task_id="task-route",
                leg_index=4,
            )
        )
    assert error.value.code == "INVALID_LEG_ORDER"


def test_reviewed_route_accepts_approach_lateral_then_table1(tmp_path):
    module = load_module()
    bridge = module.AgentBridge(
        fixture_args(tmp_path, motion_authorized=True)
    )
    task_id = "task-route"
    bridge.commands["table2-ok"] = {
        "kind": "navigation",
        "state": "succeeded",
        "task_id": task_id,
        "target_id": "table_2",
        "leg_index": 1,
        "motion_mode": "forward_path",
    }
    bridge.commands["approach-ok"] = {
        "kind": "navigation",
        "state": "succeeded",
        "task_id": task_id,
        "target_id": "door_1",
        "route_phase": "door_approach",
        "motion_mode": "forward_path",
        "goal_xyt": list(module.DOOR_APPROACH_XYT),
    }
    bridge.commands["lateral-ok"] = {
        "kind": "navigation",
        "state": "succeeded",
        "task_id": task_id,
        "target_id": "door_1",
        "route_phase": "door_lateral_exit",
        "motion_mode": "lateral_path_aligned",
        "goal_xyt": list(module.DOOR_EXIT_XYT),
    }
    bridge.stop_event.set()
    table1 = bridge.submit_navigation(
        navigation_payload(
            module,
            command_id="table1-ok",
            task_id=task_id,
            leg_index=4,
        )
    )
    assert table1["target_id"] == "table_1"


def test_navigation_uses_9882_plan_arm_execute_and_reports_reached(tmp_path):
    module = load_module()
    bridge = module.AgentBridge(
        fixture_args(tmp_path, motion_authorized=True)
    )
    command_id = "nav-table2"
    bridge.commands[command_id] = {
        "kind": "navigation",
        "command_id": command_id,
        "task_id": "task-1",
        "target_id": "table_2",
        "leg_index": 1,
        "goal_xyt": [1.5, 1.0, 0.4],
        "frame_id": "map",
        "motion_mode": "forward_path",
        "require_final_orientation": True,
        "state": "accepted",
    }
    bridge.active_command_id = command_id
    calls = []

    def fake_web(path, payload=None):
        calls.append((path, payload))
        if path == "/set-agent-world-goal":
            return {"agent_command_id": command_id}
        if path in {"/arm-navigation", "/execute-shadow-goal"}:
            return {"ok": True}
        raise AssertionError(path)

    statuses = iter(
        [
            {
                "status": {"initialized": True},
                "localization_approved": True,
            },
            {
                "status": {"initialized": True},
                "localization_approved": True,
                "navigation_armed": False,
                "shadow_navigation_plan": {"agent_command_id": command_id},
                "gateway_ready": False,
                "token_adapter_status": {"ready": False},
            },
            {
                "status": {"initialized": True},
                "localization_approved": True,
                "navigation_armed": True,
                "shadow_navigation_plan": {"agent_command_id": command_id},
                "gateway_ready": True,
                "token_adapter_status": {"ready": True},
            },
            {
                "shadow_navigation_plan": {"agent_command_id": command_id},
                "navigation_task_state": "reached",
                "goal_reached": True,
                "goal_in_flight": False,
                "accepted_pose": [1.5, 1.0, 0.4],
            },
        ]
    )
    bridge._web_json = fake_web
    bridge.web_status = lambda: next(statuses)
    bridge._run_navigation(command_id)
    assert [item[0] for item in calls] == [
        "/set-agent-world-goal",
        "/arm-navigation",
        "/execute-shadow-goal",
    ]
    assert bridge.commands[command_id]["state"] == "succeeded"
    assert bridge.commands[command_id]["result"]["success"] is True


def test_terminal_adjustment_failure_is_reported_without_waiting_for_timeout(tmp_path, monkeypatch):
    module = load_module()
    bridge = module.AgentBridge(fixture_args(tmp_path, motion_authorized=True))
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    command_id = "nav-table2-stalled"
    bridge.commands[command_id] = {
        "kind": "navigation", "command_id": command_id, "task_id": "task-stalled",
        "target_id": "table_2", "leg_index": 1, "goal_xyt": [1.0, 1.4, -0.32],
        "frame_id": "map", "motion_mode": "forward_path",
        "require_final_orientation": True, "state": "accepted",
    }
    bridge.active_command_id = command_id
    reason = "terminal pose adjustment made no progress; distance=0.255m"
    statuses = iter([
        {"status": {"initialized": True}, "localization_approved": True},
        {"status": {"initialized": True}, "localization_approved": True,
         "navigation_armed": True, "gateway_ready": True,
         "token_adapter_status": {"ready": True},
         "shadow_navigation_plan": {"agent_command_id": command_id}},
        {"shadow_navigation_plan": {"agent_command_id": command_id},
         "navigation_task_state": "terminal_adjustment_stalled",
         "navigation_abort_reason": reason, "goal_reached": False,
         "goal_in_flight": False},
    ])
    bridge.web_status = lambda: next(statuses)
    bridge._navigation_transport_ready = lambda: True
    calls = []
    def fake_web(path, payload=None):
        calls.append(path)
        return {"agent_command_id": command_id}
    bridge._web_json = fake_web
    bridge._run_navigation(command_id)
    result = bridge.commands[command_id]
    assert result["state"] == "failed"
    assert "failed" in result["progress"]["message"]
    assert result["error"]["message"] == reason
    assert result["result"]["reached"] is False
    assert result["result"]["navigation_stopped"] is True
    assert bridge.active_command_id == ""
    assert calls == ["/set-agent-world-goal", "/execute-shadow-goal", "/lock-navigation"]


def test_world_graph_refresh_prefers_fine_graph_and_keeps_door(tmp_path):
    module = load_module()
    args = fixture_args(tmp_path)
    bridge = module.AgentBridge(args)
    fine = json.loads(args.base_graph.read_text(encoding="utf-8"))
    fine["nodes"]["coke_1"] = {
        "node_id": "coke_1",
        "class_name": "coke can",
    }
    args.fine_graph.write_text(json.dumps(fine), encoding="utf-8")
    result = bridge._refresh_agent_graph()
    assert "coke_1" in result["nodes"]
    assert "door_1" in result["nodes"]
    assert json.loads(bridge.agent_graph_path.read_text())["nodes"]["door_1"]


def test_navigation_only_status_exposes_external_camera_owner_and_no_auto_queue(tmp_path):
    module = load_module()
    bridge = module.AgentBridge(fixture_args(tmp_path, motion_authorized=True))
    bridge.web_status = lambda: {
        "status": {"initialized": True},
        "localization_approved": True,
        "gateway_ready": True,
        "token_adapter_status": {"ready": True},
    }
    status = bridge.status()
    assert status["contract_version"] == module.CONTRACT_VERSION
    assert status["agent_mode"]["auto_queue_enabled"] is False
    assert status["agent_mode"]["publish_nav_done_for_vla"] is False
    assert status["camera"]["driver_enabled"] is False
    assert status["camera"]["external_owner"] == "vla"
    with pytest.raises(module.AgentAPIError) as error:
        bridge.submit_inspection({})
    assert error.value.code == "UNSUPPORTED_OPERATION"


def test_command_id_is_idempotent_but_conflicting_body_is_rejected(tmp_path):
    module = load_module()
    bridge = module.AgentBridge(fixture_args(tmp_path, motion_authorized=True))
    bridge.stop_event.set()
    payload = navigation_payload(module, command_id="nav-idempotent")
    first = bridge.submit_navigation(payload)
    second = bridge.submit_navigation(payload)
    assert second["request_fingerprint"] == first["request_fingerprint"]
    conflict = dict(payload)
    conflict["goal_xyt"] = [payload["goal_xyt"][0] + 0.01, *payload["goal_xyt"][1:]]
    with pytest.raises(module.AgentAPIError) as error:
        bridge.submit_navigation(conflict)
    assert error.value.code == "COMMAND_ID_CONFLICT"


def test_six_d_session_control_fails_closed_then_activates_and_deactivates(tmp_path):
    module = load_module()
    bridge = module.AgentBridge(fixture_args(tmp_path))
    initial = json.loads(bridge.six_d_control_file.read_text(encoding="utf-8"))
    assert initial["active"] is False
    with bridge.lock:
        bridge.six_d_session = {
            "active": True,
            "target_object_id": "table_2",
            "inspection_command_id": "inspect-1",
            "activated_wall_time": 1.0,
            "deactivated_wall_time": None,
            "deactivation_reason": "",
        }
    bridge._persist_state()
    active = json.loads(bridge.six_d_control_file.read_text(encoding="utf-8"))
    assert active["active"] is True
    bridge._deactivate_six_d("next_navigation:nav-2")
    inactive = json.loads(bridge.six_d_control_file.read_text(encoding="utf-8"))
    assert inactive["active"] is False
    assert inactive["deactivation_reason"] == "next_navigation:nav-2"


def test_workflow_keeps_vla_and_agent_modes_separate_and_uses_live_rerun():
    workflow = (
        ROOT / "tools/g1_fixed_map_relocalize_navigation_workflow.sh"
    ).read_text(encoding="utf-8")
    rerun = (ROOT / "tools/run_g1_reviewed_relation_rerun.py").read_text(
        encoding="utf-8"
    )
    assert "G1_ENABLE_VLA_HANDOFF" in workflow
    assert "G1_ENABLE_AGENT_HTTP" in workflow
    assert "mutually exclusive per run" in workflow
    assert "g1_agent_navigation_service.py" in workflow
    assert "--navigation-only" in workflow
    assert "publish /nav_done" in workflow
    assert "vla_camera_pipeline=disabled" in workflow
    assert "External Agent/VLA action arbiter is not listening" in workflow
    assert "DREAM does not own or start that service" in workflow
    assert "DREAM_G1_live_mapping" in rerun
    assert "/online_world_model/relation_hierarchy" in rerun
    assert "/online_world_model/navigation_queue" in rerun
    web = (ROOT / "tools/g1_hybrid_localization_web_view.py").read_text(
        encoding="utf-8"
    )
    assert "agent_prearmed_by_operator" in web
    assert "self.navigation_armed and self.shadow_plan is None" in web
    service = (ROOT / "tools/g1_agent_navigation_service.py").read_text(
        encoding="utf-8"
    )
    assert '"interface_online": True' in service
    assert '"world_state_available"' in service
    assert '"motion_ready"' in service
    assert '"motion_blockers"' in service


def test_object_state_gate_fails_closed_without_active_contract(tmp_path):
    path = ROOT / "tools/run_object_state_session_gate.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    control = tmp_path / "control.json"
    assert module.active_contract(control) == (False, "", "control_unavailable")
    control.write_text(
        json.dumps({"active": True, "target_object_id": "table_2"}),
        encoding="utf-8",
    )
    assert module.active_contract(control) == (True, "table_2", "active")
