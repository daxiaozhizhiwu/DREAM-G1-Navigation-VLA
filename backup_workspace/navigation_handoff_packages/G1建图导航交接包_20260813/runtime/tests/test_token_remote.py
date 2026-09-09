import json
import math

import numpy as np

from gear_sonic.navigation.token_remote import (
    ContinuousTokenNavigationSequencer,
    ContinuousVelocityIntentSelector,
    TokenClip,
    TokenPrimitiveSequencer,
    build_loop_plan,
    load_clips,
    select_best_clip,
    select_best_loop_clip,
    select_best_phase_matched_loop_clip,
    select_best_real_loop_clip,
    velocity_to_token_intent,
    velocity_to_continuous_token_intent,
)
from gear_sonic.scripts.token_clip_remote import (
    Publisher,
    Remote,
    should_send_stop_on_exit,
)


def test_real_remote_exit_leaves_nx_watchdog_enabled_by_default():
    assert not should_send_stop_on_exit(
        real=True,
        explicitly_requested=False,
    )


def test_explicit_stop_and_simulation_cleanup_still_send_stop():
    assert should_send_stop_on_exit(real=True, explicitly_requested=True)
    assert should_send_stop_on_exit(real=False, explicitly_requested=False)


def write_clip(
    path,
    primitive="forward_slow",
    gap=False,
    end_moving=False,
    target_yaw_deg=None,
    turn_sign=0.0,
    phase_boundaries=None,
    measured_yaw_change_deg=None,
    duration_s=None,
):
    path.mkdir()
    n = 300
    phase = np.linspace(0.0, 12.0 * np.pi, n, endpoint=False)
    envelope = np.zeros(n)
    envelope[40:260] = 1.0
    q = np.zeros((n, 29), dtype=np.float32)
    dq = np.zeros((n, 29), dtype=np.float32)
    for joint in range(12):
        q[:, joint] = envelope * np.sin(phase + joint * 0.2)
        dq[:, joint] = envelope * np.cos(phase + joint * 0.2)
    if end_moving:
        dq[-40:, :12] = 1.0
    token = np.zeros((n, 64), dtype=np.float32)
    token[:, :12] = q[:, :12]
    timestamps = np.arange(n, dtype=np.float64) / 50.0
    if gap:
        timestamps[100:] += 0.5
    base_ang_vel = np.zeros((n, 3), dtype=np.float32)
    base_ang_vel[40:260, 2] = float(turn_sign) * 1.2
    np.savez_compressed(
        path / "frames.npz",
        timestamp_unix=timestamps,
        motion_token=token,
        body_q=q,
        body_dq=dq,
        base_ang_vel=base_ang_vel,
        left_hand_joints=np.zeros((n, 7), dtype=np.float32),
        right_hand_joints=np.zeros((n, 7), dtype=np.float32),
    )
    (path / "metadata.json").write_text(
        json.dumps(
            {
                "primitive": primitive,
                "target_yaw_deg": target_yaw_deg,
                "phase_boundaries": phase_boundaries,
                "measured_yaw_change_deg": measured_yaw_change_deg,
                "duration_s": duration_s,
            }
        )
    )


def test_loop_plan_is_ordered_and_phase_matched(tmp_path):
    path = tmp_path / "clean"
    write_clip(path)
    clip = TokenClip.load(path)
    plan = build_loop_plan(clip)
    assert plan.enter_start < plan.loop_start < plan.loop_end <= plan.exit_start
    assert 25 <= plan.loop_end - plan.loop_start <= 88
    assert plan.phase_error < 0.1
    assert plan.enter_start > 0


def test_v2_loop_plan_keeps_long_recorded_steady_section(tmp_path):
    path = tmp_path / "continuous_v2"
    write_clip(
        path,
        phase_boundaries={
            "motion_start": 30,
            "loop_start": 50,
            "loop_end": 250,
            "motion_end": 275,
        },
    )
    plan = build_loop_plan(TokenClip.load(path))
    assert 50 <= plan.loop_start < 100
    assert 200 <= plan.loop_end < 250
    assert plan.loop_end - plan.loop_start >= 100


def test_run_loop_uses_short_phase_matched_cycle(tmp_path):
    path = tmp_path / "run"
    write_clip(
        path,
        primitive="forward_run",
        phase_boundaries={
            "motion_start": 30,
            "loop_start": 50,
            "loop_end": 250,
            "motion_end": 275,
        },
        measured_yaw_change_deg=1.0,
        duration_s=6.0,
    )
    _clip, plan = select_best_phase_matched_loop_clip(
        load_clips(tmp_path), "forward_run"
    )
    assert 25 <= plan.loop_end - plan.loop_start <= 88
    assert plan.phase_error < 0.1


def test_select_best_clip_rejects_gap_and_moving_tail(tmp_path):
    write_clip(tmp_path / "gap", gap=True)
    write_clip(tmp_path / "moving", end_moving=True)
    write_clip(tmp_path / "clean")
    clips = load_clips(tmp_path)
    selected = select_best_clip(clips, "forward_slow", require_loop_quality=True)
    assert selected.path.name == "clean"


def test_fixed_hands_ignore_marker_edges(tmp_path):
    path = tmp_path / "hands"
    write_clip(path)
    with np.load(path / "frames.npz") as z:
        arrays = {key: z[key].copy() for key in z.files}
    arrays["left_hand_joints"][:20] = 1.0
    arrays["left_hand_joints"][-20:] = 1.0
    np.savez_compressed(path / "frames.npz", **arrays)
    left, right = TokenClip.load(path).fixed_hands()
    np.testing.assert_allclose(left, 0.0)
    np.testing.assert_allclose(right, 0.0)


def test_loop_selection_uses_phase_continuity(tmp_path):
    write_clip(tmp_path / "clean_a")
    write_clip(tmp_path / "clean_b")
    clip, plan = select_best_loop_clip(load_clips(tmp_path), "forward_slow")
    assert clip.path.name in {"clean_a", "clean_b"}
    assert plan.phase_error < 0.1


def test_real_loop_selection_prefers_lower_measured_heading_drift(tmp_path):
    boundaries = {
        "motion_start": 30,
        "loop_start": 50,
        "loop_end": 250,
        "motion_end": 275,
    }
    write_clip(
        tmp_path / "more_drift",
        phase_boundaries=boundaries,
        measured_yaw_change_deg=6.0,
        duration_s=10.0,
    )
    write_clip(
        tmp_path / "less_drift",
        phase_boundaries=boundaries,
        measured_yaw_change_deg=1.0,
        duration_s=10.0,
    )
    clip, _ = select_best_real_loop_clip(load_clips(tmp_path), "forward_slow")
    assert clip.path.name == "less_drift"


def test_velocity_mapping_preserves_keyboard_one_primitive_contract():
    assert velocity_to_token_intent(
        forward_mps=0.3, left_mps=0.2, yaw_rate_rad_s=0.1
    ) == ("q", "30")
    assert velocity_to_token_intent(
        forward_mps=0.0,
        left_mps=0.0,
        yaw_rate_rad_s=-0.25,
        turn_error_rad=math.radians(-62.0),
    ) == ("e", "60")
    assert velocity_to_token_intent(
        forward_mps=0.3, left_mps=0.0, yaw_rate_rad_s=0.0
    ) == ("w", "slow")
    assert velocity_to_token_intent(
        forward_mps=0.8, left_mps=0.0, yaw_rate_rad_s=0.0
    ) == ("w", "normal")
    assert velocity_to_token_intent(
        forward_mps=-0.2, left_mps=0.0, yaw_rate_rad_s=0.0
    ) == ("s", "normal")
    assert velocity_to_token_intent(
        forward_mps=0.0, left_mps=-0.2, yaw_rate_rad_s=0.0
    ) == ("d", "normal")
    assert velocity_to_token_intent(
        forward_mps=0.0, left_mps=0.0, yaw_rate_rad_s=0.0
    ) is None


def test_continuous_navigation_defaults_to_normal_forward_and_staged_turns():
    assert velocity_to_continuous_token_intent(
        forward_mps=0.30, left_mps=0.0, yaw_rate_rad_s=0.0
    ) == ("w", "normal")
    assert velocity_to_continuous_token_intent(
        forward_mps=0.15, left_mps=0.0, yaw_rate_rad_s=0.0
    ) == ("w", "slow")
    assert velocity_to_continuous_token_intent(
        forward_mps=0.031, left_mps=0.0, yaw_rate_rad_s=0.0
    ) == ("w", "slow")
    assert velocity_to_continuous_token_intent(
        forward_mps=0.0,
        left_mps=0.0,
        yaw_rate_rad_s=0.25,
        turn_error_rad=math.radians(55.0),
    ) == ("q", "normal")
    assert velocity_to_continuous_token_intent(
        forward_mps=0.0,
        left_mps=0.0,
        yaw_rate_rad_s=-0.15,
        turn_error_rad=math.radians(-15.0),
    ) == ("e", "slow")


def test_continuous_navigation_caution_speed_never_becomes_stand():
    selector = ContinuousVelocityIntentSelector(
        forward_mode="normal", normal_forward_threshold_mps=0.20
    )
    assert selector.select(
        forward_mps=0.15, left_mps=0.0, yaw_rate_rad_s=0.0
    ) == ("w", "slow")
    assert selector.select(
        forward_mps=0.25, left_mps=0.0, yaw_rate_rad_s=0.0
    ) == ("w", "normal")


def test_continuous_turn_selector_has_speed_hysteresis():
    selector = ContinuousVelocityIntentSelector(
        slow_turn_threshold_deg=30.0,
        turn_speed_hysteresis_deg=5.0,
        latch_turn_variant=False,
    )
    select = lambda error_deg: selector.select(
        forward_mps=0.0,
        left_mps=0.0,
        yaw_rate_rad_s=0.20,
        turn_error_rad=math.radians(error_deg),
    )

    assert select(40.0) == ("q", "normal")
    assert select(31.0) == ("q", "normal")
    assert select(27.0) == ("q", "normal")
    assert select(24.9) == ("q", "slow")
    assert select(31.0) == ("q", "slow")
    assert select(35.0) == ("q", "normal")


def test_continuous_turn_selector_latches_entry_speed_until_turn_stops():
    selector = ContinuousVelocityIntentSelector(
        slow_turn_threshold_deg=30.0,
        turn_speed_hysteresis_deg=5.0,
    )
    select = lambda error_deg: selector.select(
        forward_mps=0.0,
        left_mps=0.0,
        yaw_rate_rad_s=0.20,
        turn_error_rad=math.radians(error_deg),
    )

    assert select(40.0) == ("q", "normal")
    assert select(20.0) == ("q", "normal")
    assert select(6.0) == ("q", "normal")
    assert selector.select(
        forward_mps=0.0,
        left_mps=0.0,
        yaw_rate_rad_s=0.0,
    ) is None
    assert select(20.0) == ("q", "slow")


def test_continuous_turn_selector_resets_after_stop_and_direction_change():
    selector = ContinuousVelocityIntentSelector()
    assert selector.select(
        forward_mps=0.0,
        left_mps=0.0,
        yaw_rate_rad_s=0.20,
        turn_error_rad=math.radians(40.0),
    ) == ("q", "normal")
    assert selector.select(
        forward_mps=0.0,
        left_mps=0.0,
        yaw_rate_rad_s=0.0,
    ) is None
    assert selector.select(
        forward_mps=0.0,
        left_mps=0.0,
        yaw_rate_rad_s=-0.20,
        turn_error_rad=math.radians(-10.0),
    ) == ("e", "slow")


def write_complete_dataset(root):
    write_clip(root / "stand", primitive="stand")
    write_clip(root / "forward_slow", primitive="forward_slow")
    write_clip(root / "forward_normal", primitive="forward_normal")
    write_clip(root / "backward", primitive="backward")
    write_clip(root / "strafe_left", primitive="strafe_left")
    write_clip(root / "strafe_right", primitive="strafe_right")
    for yaw in (30, 60, 90):
        write_clip(
            root / f"turn_left_{yaw}",
            primitive="turn_left",
            target_yaw_deg=float(yaw),
            turn_sign=1.0,
        )
        write_clip(
            root / f"turn_right_{yaw}",
            primitive="turn_right",
            target_yaw_deg=-float(yaw),
            turn_sign=-1.0,
        )


def test_sequencer_finishes_phase_matched_exit_before_idle(tmp_path):
    write_complete_dataset(tmp_path)
    sequencer = TokenPrimitiveSequencer(load_clips(tmp_path))
    sequencer.request(("w", "slow"))
    seen = set()
    for _ in range(500):
        sequencer.step()
        seen.add(sequencer.phase)
        if sequencer.phase == "loop":
            break
    assert "enter" in seen
    assert sequencer.phase == "loop"

    sequencer.request(None)
    for _ in range(500):
        sequencer.step()
        seen.add(sequencer.phase)
        if sequencer.is_idle:
            break
    assert "exit" in seen
    assert sequencer.is_idle


def test_sequencer_queues_turn_until_forward_exit(tmp_path):
    write_complete_dataset(tmp_path)
    sequencer = TokenPrimitiveSequencer(load_clips(tmp_path))
    sequencer.request(("w", "slow"))
    for _ in range(500):
        sequencer.step()
        if sequencer.phase == "loop":
            break
    sequencer.request(("q", "30"))
    states = []
    for _ in range(700):
        sequencer.step()
        states.append(sequencer.state)
        if sequencer.state.startswith("q-30:cycle"):
            break
    assert any(state.startswith("w-slow:exit") for state in states)
    assert states[-1].startswith("q-30:cycle")


def test_continuous_remote_exposes_run_and_two_turn_speeds(tmp_path):
    primitives = (
        "stand",
        "forward_slow",
        "forward_normal",
        "forward_run",
        "backward_continuous",
        "strafe_left_continuous",
        "strafe_right_continuous",
        "turn_left_continuous",
        "turn_right_continuous",
        "turn_left_normal",
        "turn_right_normal",
    )
    boundaries = {
        "motion_start": 30,
        "loop_start": 50,
        "loop_end": 250,
        "motion_end": 275,
    }
    for primitive in primitives:
        write_clip(
            tmp_path / primitive,
            primitive=primitive,
            phase_boundaries=boundaries,
        )
    publisher = Publisher("127.0.0.1", 5756, dry_run=True)
    remote = Remote(load_clips(tmp_path), publisher, rate=50.0)
    assert set(remote.motion_loops) == {
        ("w", "slow"),
        ("w", "normal"),
        ("w", "run"),
        ("s", "continuous"),
        ("a", "continuous"),
        ("d", "continuous"),
        ("q", "slow"),
        ("e", "slow"),
        ("q", "normal"),
        ("e", "normal"),
    }
    publisher.close()


def test_continuous_navigation_hold_loops_and_stop_is_bounded(tmp_path):
    primitives = (
        "stand",
        "forward_slow",
        "forward_normal",
        "backward_continuous",
        "strafe_left_continuous",
        "strafe_right_continuous",
        "turn_left_continuous",
        "turn_right_continuous",
        "turn_left_normal",
        "turn_right_normal",
    )
    boundaries = {
        "motion_start": 30,
        "loop_start": 50,
        "loop_end": 250,
        "motion_end": 275,
    }
    for primitive in primitives:
        write_clip(
            tmp_path / primitive,
            primitive=primitive,
            phase_boundaries=boundaries,
        )
    sequencer = ContinuousTokenNavigationSequencer(
        load_clips(tmp_path), rate_hz=50.0, stop_blend_s=0.30
    )
    sequencer.request(("w", "normal"))
    states = []
    for _ in range(500):
        sequencer.step()
        states.append(sequencer.state)
    assert "w-normal:enter" in states
    assert states.count("w-normal:loop") > 300

    sequencer.request(None)
    stop_states = []
    for _ in range(15):
        sequencer.step()
        stop_states.append(sequencer.state)
    assert any(state.startswith("blend-") for state in stop_states)
    assert sequencer.is_idle


def test_continuous_navigation_lateral_replays_complete_safe_cycle(tmp_path):
    primitives = (
        "stand",
        "forward_slow",
        "forward_normal",
        "backward_continuous",
        "strafe_left_continuous",
        "strafe_right_continuous",
        "turn_left_continuous",
        "turn_right_continuous",
        "turn_left_normal",
        "turn_right_normal",
    )
    boundaries = {
        "motion_start": 30,
        "loop_start": 50,
        "loop_end": 250,
        "motion_end": 275,
    }
    for primitive in primitives:
        write_clip(
            tmp_path / primitive,
            primitive=primitive,
            phase_boundaries=boundaries,
        )
    sequencer = ContinuousTokenNavigationSequencer(
        load_clips(tmp_path), rate_hz=50.0, stop_blend_s=0.30
    )
    sequencer.request(("d", "continuous"))
    cycle_length = sequencer.motion[("d", "continuous")][0].frame_count
    states = []
    for _ in range(cycle_length + 5):
        sequencer.step()
        states.append(sequencer.state)
    assert set(states) == {"d-continuous:cycle"}
    assert sequencer._index == 5

    sequencer.request(None)
    for _ in range(15):
        sequencer.step()
    assert sequencer.is_idle
