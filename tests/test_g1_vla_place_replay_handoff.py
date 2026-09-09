import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_module():
    path = ROOT / "tools/g1_vla_place_replay_handoff.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_place_handoff_requires_true_terminal_relay4_arrival():
    module = load_module()
    valid = {
        "last_completed_reviewed_goal": {"object_id": "relay_4"},
        "reviewed_queue_state": "completed",
        "goal_in_flight": False,
        "goal_reached": True,
        "navigation_task_state": "reached",
    }
    assert module.PlaceHandoff.relay4_reached(valid) is True
    for key, value in (
        ("reviewed_queue_state", "navigating"),
        ("goal_in_flight", True),
        ("goal_reached", False),
        ("navigation_task_state", "blocked"),
    ):
        changed = dict(valid)
        changed[key] = value
        assert module.PlaceHandoff.relay4_reached(changed) is False
    wrong_target = dict(valid)
    wrong_target["last_completed_reviewed_goal"] = {"object_id": "table_1"}
    assert module.PlaceHandoff.relay4_reached(wrong_target) is False


def test_place_handoff_uses_noninteractive_vla_contract_and_preserves_sonic():
    source = (ROOT / "tools/g1_vla_place_replay_handoff.py").read_text(
        encoding="utf-8"
    )
    assert "required_enters=0" in source
    assert "run_navigation_place_coke.sh start" in source
    assert "run_navigation_place_coke.sh check" in source
    assert "run_handoff_services.sh stop" not in source
    assert "run_staged_vla_stack.sh stop" not in source
    assert "equential_navigation_action_relay.py" in source
    assert "ros2 topic pub --once /nav_done" in source
    assert "g1/navigation-place-coke/v1" in source
    assert 'result.get("navigation_port_ready") is True' in source
    assert 'result.get("visual_verification_required") is True' in source
    assert '"nx_sonic_stopped": False' in source
    assert '"watcher_direct_sonic_connection": False' in source
    assert "succeeded_visual_verification_required" in source
