from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/g1_agent_vla_integrated_start.sh"
DEMO = ROOT / "tools/g1_demo_cycle.sh"


def test_help_is_local_and_lists_managed_actions():
    result = subprocess.run(
        ["bash", str(SCRIPT), "help"], cwd=ROOT,
        text=True, capture_output=True, check=True,
    )
    assert "preflight|start|resume|status|vla-console|stop" in result.stdout


def test_agent_mode_has_one_orchestrator_and_external_arbiter():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "G1_ENABLE_AGENT_HTTP=1" in text
    assert "G1_AGENT_NAVIGATION_ONLY=1" in text
    assert 'G1_ACTION_ARBITER_HOST="$VLA_HOST"' in text
    assert "G1_ENABLE_VLA_HANDOFF=0" in text
    assert "G1_VLA_SEQUENTIAL_ACTION_HANDOFF=0" in text


def test_start_order_is_relay_then_sonic_then_peripherals_then_dream():
    text = SCRIPT.read_text(encoding="utf-8")
    block = text[text.index("    start)"):text.index("    vla-console)")]
    expected = [
        "refuse_active_vla_action",
        "stop_legacy_vla_services",
        "start_proxy",
        "clear_verified_cold_start_pico_manager",
        "start_brain_vla_runtime",
        "start_sonic_if_needed",
        "start_camera_if_needed 1",
        "start_hand_if_needed 1",
        "verify_agent_vla_ready",
        "start_dream_agent_mode",
    ]
    positions = [block.index(value) for value in expected]
    assert positions == sorted(positions)


def test_resume_only_verifies_then_starts_dream():
    text = SCRIPT.read_text(encoding="utf-8")
    block = text[text.index("    resume)"):text.index("    vla-console)")]
    assert "require_restart_safety" in block
    assert "refuse_active_vla_action" in block
    assert "verify_agent_vla_ready" in block
    assert "start_dream_agent_mode" in block
    assert "start_sonic_if_needed" not in block
    assert "start_camera_if_needed" not in block
    assert "start_hand_if_needed" not in block
    assert block.index("start_proxy") < block.index("verify_agent_vla_ready")


def test_demo_cycle_can_be_sourced_without_running_its_main():
    text = DEMO.read_text(encoding="utf-8")
    assert 'if [[ "${BASH_SOURCE[0]}" == "$0" ]]' in text
    assert 'main "$@"' in text


def test_sonic_reuse_requires_persistent_controller_contract():
    text = DEMO.read_text(encoding="utf-8")
    assert "sonic_persistent_contract_ready" in text
    assert "Safety ownership: NX persistent controller ENABLED." in text
    assert "replacing incompatible legacy NX SONIC" in text
    assert "legacy NX SONIC did not stop cleanly" in text


def test_stale_pico_cleanup_is_cold_start_only_and_fail_closed():
    text = SCRIPT.read_text(encoding="utf-8")
    block = text[
        text.index("clear_verified_cold_start_pico_manager()"):
        text.index("start_brain_vla_runtime()")
    ]
    assert 'G1_DEMO_COLD_START_ACK:-' in block
    assert '== "$COLD_ACK"' in block
    assert "sonic_running && die" in block
    assert "exactly one recognized pico manager" in block
    assert "a VLA action is active" in block
    assert "refusing force-kill" in block


def test_proxy_verification_retries_and_rebuilds_before_dream_start():
    text = SCRIPT.read_text(encoding="utf-8")
    block = text[
        text.index("verify_agent_vla_ready()"):
        text.index("start_dream_agent_mode()")
    ]
    assert "proxy_http_ready_bounded 3 2" in block
    assert "start_proxy" in block
    assert "cannot reach Hugging Face after rebuild" in block
