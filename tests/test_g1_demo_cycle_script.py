from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/g1_demo_cycle.sh"


def test_demo_cycle_has_physical_safety_and_ownership_gates():
    source = SCRIPT.read_text(encoding="utf-8")
    assert '[[ -f "$WORKFLOW" ]]' in source
    assert '[[ -x "$WORKFLOW" ]]' not in source
    assert "ROBOT_SUPPORTED_STRAPS_ATTACHED_PHYSICAL_ESTOP_READY" in source
    assert "START_NEW_NX_SONIC_AFTER_POWER_CYCLE" in source
    assert "/vla/task_stop_requested" in source
    assert "VLA client did not release the action port" in source
    assert "navigation_relay_opened" in source
    assert "rtc_inference.py" in source
    assert "127.0.0.1:5551" in source
    assert "NX SONIC is not connected" in source
    assert "remote_proxy_listening" in source
    assert "reusing healthy existing VLA model proxy" in source
    assert "stop_precisely_matched_unmanaged_proxy" in source
    assert "proxy_http_ready_bounded" in source
    assert "VLA model proxy probe" in source
    assert "validation failed after bounded retries" in source
    assert "place_replay_active" in source
    assert "request_active_place_replay_stop" in source
    assert "navigation_place_coke_adapter).py.*--execute" in source
    assert "kill -INT" in source
    assert "NX SONIC stand watchdog was preserved" in source


def test_demo_cycle_preserves_sonic_for_normal_restart():
    source = SCRIPT.read_text(encoding="utf-8")
    restart_section = source[source.index("main()") :]
    assert "run_nx_sonic_navigation.sh stop" not in restart_section
    assert "kill -9" not in source
    assert "pkill ssh" not in source
    assert "start_sonic_if_needed" in restart_section
    assert "reset_transaction_processes" in restart_section


def test_cold_restart_tolerates_offline_nx_and_forces_managed_peripherals():
    source = SCRIPT.read_text(encoding="utf-8")
    assert "cold_cleanup_transaction_processes" in source
    assert "NX peripheral stop could not connect; continuing cold cleanup" in source
    assert 'force_peripherals=1' in source
    assert 'start_camera_if_needed "$force_peripherals"' in source
    assert 'start_hand_if_needed "$force_peripherals"' in source
    assert "CAMERA_READY mode=dual" in source
    assert "VLA_LINKERHAND_READY" in source
    assert "camera lost process/port readiness during stabilization" in source


def test_normal_restart_also_forces_managed_camera_and_probes_frames():
    source = SCRIPT.read_text(encoding="utf-8")
    assert "local force_peripherals=1" in source
    assert "probe_camera_frames" in source
    assert "camera frame stream failed immediately before DREAM startup" in source
    probe = (ROOT / "tools/probe_g1_vla_camera_stream.py").read_text(
        encoding="utf-8"
    )
    assert 'required = {"ego_view", "left_wrist"}' in probe
    assert "consecutive >= 3" in probe
    assert "CAMERA_FRAME_STREAM_READY" in probe


def test_camera_and_hand_use_tmux_server_isolated_from_navigation_cleanup():
    source = SCRIPT.read_text(encoding="utf-8")
    assert 'PERIPHERAL_TMUX_SOCKET="g1_vla_peripherals"' in source
    assert 'tmux -L "$PERIPHERAL_TMUX_SOCKET" new-session' in source
    assert 'tmux -L "$PERIPHERAL_TMUX_SOCKET" capture-pane' in source
    assert 'tmux -L "$PERIPHERAL_TMUX_SOCKET" display-message' in source
    assert 'tmux -L "$PERIPHERAL_TMUX_SOCKET" kill-session' in source
    assert 'G1_VLA_PERIPHERAL_TMUX_SOCKET="$PERIPHERAL_TMUX_SOCKET"' in source


def test_demo_cycle_starts_dream_only_after_vla_validation():
    source = SCRIPT.read_text(encoding="utf-8")
    main = source[source.index("main()") :]
    assert main.index("prepare_vla_stack") < main.index("verify_vla_ready")
    assert main.index("verify_vla_ready") < main.index("start_dream")
    assert "G1_VLA_SEQUENTIAL_ACTION_HANDOFF=1" in source
    assert "G1_ENABLE_AGENT_HTTP=0" in source
