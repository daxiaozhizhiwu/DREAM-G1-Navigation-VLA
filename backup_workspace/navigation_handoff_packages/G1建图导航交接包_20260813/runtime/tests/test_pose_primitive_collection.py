import json

import numpy as np
import pytest

from gear_sonic.navigation.pose_primitive_collection import (
    DEFAULT_MICRO_TURN_ANGLES_DEG,
    CollectionState,
    GuidedCollection,
    Primitive,
    RecordingBuffer,
    build_tasks,
    micro_turn_acceptance_range_deg,
)


def test_default_tasks_include_backward_and_single_stand():
    tasks = build_tasks(repetitions=2)
    assert sum(task.primitive is Primitive.STAND for task in tasks) == 1
    assert sum(task.primitive is Primitive.FORWARD_SLOW for task in tasks) == 2
    assert sum(task.primitive is Primitive.FORWARD_NORMAL for task in tasks) == 2
    assert sum(task.primitive is Primitive.BACKWARD_CONTINUOUS for task in tasks) == 2
    assert sum(
        task.primitive is Primitive.TURN_LEFT_CONTINUOUS for task in tasks
    ) == 2
    assert sum(
        task.primitive is Primitive.TURN_RIGHT_CONTINUOUS for task in tasks
    ) == 2
    assert not any(
        task.primitive
        in {
            Primitive.BACKWARD_SLOW,
            Primitive.BACKWARD_NORMAL,
            Primitive.STRAFE_LEFT_SLOW,
            Primitive.STRAFE_LEFT_NORMAL,
            Primitive.STRAFE_RIGHT_SLOW,
            Primitive.STRAFE_RIGHT_NORMAL,
            Primitive.TURN_LEFT_CONTINUOUS_SLOW,
            Primitive.TURN_LEFT_CONTINUOUS_NORMAL,
            Primitive.TURN_RIGHT_CONTINUOUS_SLOW,
            Primitive.TURN_RIGHT_CONTINUOUS_NORMAL,
        }
        for task in tasks
    )
    assert len(tasks) == 15
    assert all(task.requires_loop for task in tasks if task.primitive is not Primitive.STAND)


def test_repetition_start_resumes_numbering_without_repeating_saved_segment():
    tasks = build_tasks(
        [Primitive.FORWARD_SLOW], repetitions=2, repetition_start=2
    )
    assert [task.filename_stem for task in tasks] == [
        "forward_slow_r02",
        "forward_slow_r03",
    ]


def test_run_and_normal_turn_profile_has_three_requested_primitives():
    tasks = build_tasks(
        [
            Primitive.FORWARD_RUN,
            Primitive.TURN_LEFT_NORMAL,
            Primitive.TURN_RIGHT_NORMAL,
        ],
        repetitions=3,
    )
    assert len(tasks) == 9
    assert {task.primitive for task in tasks} == {
        Primitive.FORWARD_RUN,
        Primitive.TURN_LEFT_NORMAL,
        Primitive.TURN_RIGHT_NORMAL,
    }
    assert all(task.requires_loop for task in tasks)


def test_micro_turn_tasks_cover_small_angles_with_direction():
    tasks = build_tasks(
        [Primitive.TURN_LEFT_MICRO, Primitive.TURN_RIGHT_MICRO],
        angle_repetitions=2,
    )
    left = [task for task in tasks if task.primitive is Primitive.TURN_LEFT_MICRO]
    right = [task for task in tasks if task.primitive is Primitive.TURN_RIGHT_MICRO]
    assert sorted({task.target_yaw_deg for task in left}) == list(
        DEFAULT_MICRO_TURN_ANGLES_DEG
    )
    assert sorted({task.target_yaw_deg for task in right}) == [
        -value for value in reversed(DEFAULT_MICRO_TURN_ANGLES_DEG)
    ]
    assert all(task.repetition in (1, 2) for task in tasks)
    assert len(tasks) == 16


def test_transition_tasks_encode_source_and_target_state():
    tasks = build_tasks(
        [Primitive.TRANSITION],
        transitions=((Primitive.FORWARD_SLOW, Primitive.STRAFE_LEFT_CONTINUOUS),),
        transition_repetitions=2,
    )
    assert [task.filename_stem for task in tasks] == [
        "transition_forward_slow_to_strafe_left_continuous_r01",
        "transition_forward_slow_to_strafe_left_continuous_r02",
    ]
    assert all(task.requires_loop for task in tasks)


def test_angle_repetitions_repeat_each_requested_angle():
    tasks = build_tasks(
        [Primitive.TURN_LEFT_CONTINUOUS_FORWARD],
        angle_repetitions=2,
        continuous_turn_angles_deg=(30, 60),
    )
    assert [(task.target_yaw_deg, task.repetition) for task in tasks] == [
        (30.0, 1),
        (30.0, 2),
        (60.0, 1),
        (60.0, 2),
    ]


def test_guided_collection_abort_retries_same_task():
    collection = GuidedCollection(build_tasks([Primitive.BACKWARD], repetitions=1))
    assert collection.toggle() == "start"
    assert collection.state is CollectionState.RECORDING
    assert collection.abort()
    assert collection.state is CollectionState.WAITING
    assert collection.current_task.primitive is Primitive.BACKWARD
    assert collection.toggle() == "start"
    assert collection.toggle() == "stop"
    assert collection.state is CollectionState.COMPLETE


def test_recording_rejects_wrong_token_dimension():
    recording = RecordingBuffer(build_tasks([Primitive.BACKWARD], 1)[0], "sonic_v1_1")
    with pytest.raises(ValueError, match="64 finite"):
        recording.add(
            {"token_state": np.zeros(63)},
            {},
            stream_mode=1,
            receive_unix=1.0,
            pose_age_s=0.01,
        )


def test_recording_atomic_save(tmp_path):
    recording = RecordingBuffer(build_tasks([Primitive.BACKWARD], 1)[0], "sonic_v1_1")
    for timestamp in (1.0, 1.1, 1.2):
        recording.add(
            {"token_state": np.arange(64, dtype=np.float32)},
            {"smpl_pose": np.zeros(63, dtype=np.float32)},
            stream_mode=1,
            receive_unix=timestamp,
            pose_age_s=0.01,
        )
    recording.validate(min_frames=3, min_duration_s=0.19)
    saved = recording.save_atomic(tmp_path, {"marker_source": "test"})
    metadata = json.loads((saved / "metadata.json").read_text())
    arrays = np.load(saved / "frames.npz")
    assert metadata["primitive"] == "backward"
    assert metadata["checkpoint"] == "sonic_v1_1"
    assert arrays["motion_token"].shape == (3, 64)
    assert arrays["smpl_pose"].shape == (3, 63)
    assert not list(tmp_path.glob("*.partial*"))


def test_turn_metadata_contains_target_and_measured_yaw(tmp_path):
    task = build_tasks([Primitive.TURN_LEFT], turn_angles_deg=(30,))[0]
    recording = RecordingBuffer(task, "sonic_v1_1")
    for timestamp, yaw_deg in ((1.0, 10.0), (1.1, 40.0)):
        half_yaw = np.deg2rad(yaw_deg) / 2.0
        recording.add(
            {
                "token_state": np.zeros(64),
                "base_quat": [np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)],
            },
            {},
            stream_mode=1,
            receive_unix=timestamp,
            pose_age_s=0.01,
        )
    recording.validate(min_frames=2, min_duration_s=0.09, max_angle_error_deg=5.0)
    saved = recording.save_atomic(tmp_path, {})
    metadata = json.loads((saved / "metadata.json").read_text())
    assert "_a030_" in saved.name
    assert metadata["target_yaw_deg"] == 30.0
    assert metadata["measured_yaw_change_deg"] == pytest.approx(30.0)


def test_turn_validation_rejects_large_angle_error():
    task = build_tasks([Primitive.TURN_LEFT], turn_angles_deg=(90,))[0]
    recording = RecordingBuffer(task, "sonic_v1_1")
    for timestamp, yaw_deg in ((1.0, 0.0), (1.1, 30.0)):
        half_yaw = np.deg2rad(yaw_deg) / 2.0
        recording.add(
            {
                "token_state": np.zeros(64),
                "base_quat": [np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)],
            },
            {},
            stream_mode=1,
            receive_unix=timestamp,
            pose_age_s=0.01,
        )
    with pytest.raises(ValueError, match="differs from target"):
        recording.validate(min_frames=2, min_duration_s=0.09, max_angle_error_deg=15.0)


def _yaw_recording(task, actual_yaw_deg):
    recording = RecordingBuffer(task, "sonic_v1_1")
    for timestamp, yaw_deg in ((1.0, 0.0), (1.1, actual_yaw_deg)):
        half_yaw = np.deg2rad(yaw_deg) / 2.0
        recording.add(
            {
                "token_state": np.zeros(64),
                "base_quat": [np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)],
            },
            {},
            stream_mode=1,
            receive_unix=timestamp,
            pose_age_s=0.01,
        )
    return recording


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        (5.0, (2.5, 8.0)),
        (10.0, (6.0, 14.0)),
        (15.0, (10.0, 20.0)),
        (90.0, (74.0, 108.0)),
        (12.0, (8.4, 15.6)),
    ],
)
def test_micro_turn_acceptance_ranges(target, expected):
    assert micro_turn_acceptance_range_deg(target) == pytest.approx(expected)


def test_micro_turn_uses_measured_yaw_as_label_and_allows_human_error(tmp_path):
    task = build_tasks(
        [Primitive.TURN_LEFT_MICRO],
        micro_turn_angles_deg=(5,),
        angle_repetitions=1,
    )[0]
    recording = _yaw_recording(task, 7.1)
    recording.validate(min_frames=2, min_duration_s=0.09, max_angle_error_deg=0.1)
    saved = recording.save_atomic(tmp_path, {})
    metadata = json.loads((saved / "metadata.json").read_text())
    assert metadata["target_yaw_deg"] == 5.0
    assert metadata["measured_yaw_change_deg"] == pytest.approx(7.1)
    assert metadata["yaw_label_basis"] == "measured_yaw_change_deg"
    assert metadata["measured_yaw_acceptance_range_deg"] == [2.5, 8.0]
    assert (
        metadata["recommended_turn_control"]
        == "slow_turn_loop_with_imu_closed_loop_stop"
    )


def test_micro_turn_rejects_outside_window_and_wrong_direction():
    left_task = build_tasks(
        [Primitive.TURN_LEFT_MICRO],
        micro_turn_angles_deg=(5,),
        angle_repetitions=1,
    )[0]
    with pytest.raises(ValueError, match="outside.*window"):
        _yaw_recording(left_task, 9.0).validate(2, 0.09)
    with pytest.raises(ValueError, match="opposite"):
        _yaw_recording(left_task, -5.0).validate(2, 0.09)


def _continuous_recording(
    task, frames=500, rate_hz=50.0, switch_frame=None, yaw_change_deg=0.0
):
    recording = RecordingBuffer(task, "sonic_v1_1")
    for index in range(frames):
        moving = 50 <= index < frames - 50
        yaw_deg = yaw_change_deg * index / max(1, frames - 1)
        half_yaw = np.deg2rad(yaw_deg) / 2.0
        body_dq = np.zeros(29, dtype=np.float32)
        body_dq[:12] = 0.8 if moving else 0.0
        recording.add(
            {
                "token_state": np.zeros(64),
                "body_dq": body_dq,
                "base_ang_vel": np.zeros(3),
                "base_trans_measured": [0.01 * index, 0.0, 0.8],
                "base_quat": [np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)],
            },
            {},
            stream_mode=1,
            receive_unix=1.0 + index / rate_hz,
            pose_age_s=0.01,
        )
        if index == switch_frame:
            recording.mark_event("transition_switch")
    return recording


def test_continuous_recording_extracts_enter_loop_exit_and_displacement(tmp_path):
    task = build_tasks([Primitive.BACKWARD_CONTINUOUS], repetitions=1)[0]
    recording = _continuous_recording(task)
    recording.validate(
        min_frames=300,
        min_duration_s=6.0,
        min_loop_duration_s=3.0,
        settle_window_s=0.6,
    )
    saved = recording.save_atomic(tmp_path, {})
    metadata = json.loads((saved / "metadata.json").read_text())
    arrays = np.load(saved / "frames.npz")
    assert metadata["format"] == "sonic_pose_primitive_v2"
    assert metadata["motion_kind"] == "continuous"
    assert metadata["phase_boundaries"]["loop_start"] < metadata["phase_boundaries"]["loop_end"]
    assert set(np.unique(arrays["collection_phase"])) == {0, 1, 2, 3, 4}
    assert metadata["measured_displacement_m"][0] == pytest.approx(4.99)


def test_forward_recollection_rejects_excessive_measured_yaw_rate():
    task = build_tasks([Primitive.FORWARD_SLOW], repetitions=1)[0]
    recording = _continuous_recording(task, yaw_change_deg=5.0)
    with pytest.raises(ValueError, match="straight-motion yaw drift"):
        recording.validate(
            300,
            6.0,
            min_loop_duration_s=3.0,
            max_straight_yaw_rate_deg_s=0.20,
        )


def test_continuous_turn_recollection_checks_direction_and_rotation():
    left = build_tasks([Primitive.TURN_LEFT_CONTINUOUS], repetitions=1)[0]
    with pytest.raises(ValueError, match="wrong direction"):
        _continuous_recording(left, yaw_change_deg=-220.0).validate(
            300,
            6.0,
            min_loop_duration_s=3.0,
            min_continuous_turn_yaw_deg=180.0,
        )
    with pytest.raises(ValueError, match="only 120.0deg"):
        _continuous_recording(left, yaw_change_deg=120.0).validate(
            300,
            6.0,
            min_loop_duration_s=3.0,
            min_continuous_turn_yaw_deg=180.0,
        )
    _continuous_recording(left, yaw_change_deg=220.0).validate(
        300,
        6.0,
        min_loop_duration_s=3.0,
        min_continuous_turn_yaw_deg=180.0,
    )


def _run_recording(*, fast_arm_raise=False):
    task = build_tasks([Primitive.FORWARD_RUN], repetitions=1)[0]
    recording = RecordingBuffer(task, "sonic_v1_1")
    frames = 700
    raise_start = 60
    raise_end = 80 if fast_arm_raise else 160
    run_start, run_end = 180, 500
    lower_start, lower_end = 520, 620
    for index in range(frames):
        body_q = np.zeros(29, dtype=np.float32)
        body_dq = np.zeros(29, dtype=np.float32)
        if raise_start <= index < raise_end:
            alpha = (index - raise_start) / (raise_end - raise_start)
            body_q[15:29] = 0.30 * alpha
            body_dq[15:29] = 0.15
        elif raise_end <= index < lower_start:
            body_q[15:29] = 0.30
        elif lower_start <= index < lower_end:
            alpha = (index - lower_start) / (lower_end - lower_start)
            body_q[15:29] = 0.30 * (1.0 - alpha)
            body_dq[15:29] = -0.15
        if run_start <= index < run_end:
            body_dq[:12] = 0.8
        yaw_deg = 0.10 * index / (frames - 1)
        half_yaw = np.deg2rad(yaw_deg) / 2.0
        recording.add(
            {
                "token_state": np.zeros(64),
                "body_q": body_q,
                "body_dq": body_dq,
                "base_ang_vel": np.zeros(3),
                "base_trans_measured": [0.01 * index, 0.0, 0.8],
                "base_quat": [np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)],
            },
            {},
            stream_mode=1,
            receive_unix=1.0 + index / 50.0,
            pose_age_s=0.01,
        )
    return recording


def test_forward_run_requires_slow_arm_transitions_and_return_to_stand(tmp_path):
    recording = _run_recording()
    recording.validate(
        500,
        10.0,
        min_loop_duration_s=3.0,
        max_straight_yaw_rate_deg_s=0.20,
    )
    saved = recording.save_atomic(tmp_path, {})
    metadata = json.loads((saved / "metadata.json").read_text())
    quality = metadata["run_transition_quality"]
    assert quality["arm_raise_duration_s"] >= 1.5
    assert quality["arm_lower_duration_s"] >= 1.5
    assert quality["raised_arm_pose_delta_rms_rad"] >= 0.15
    assert quality["final_arm_return_error_rms_rad"] <= 0.20

    with pytest.raises(ValueError, match="arm raise is only"):
        _run_recording(fast_arm_raise=True).validate(
            500,
            10.0,
            min_loop_duration_s=3.0,
            max_straight_yaw_rate_deg_s=0.20,
        )


def test_operator_trusted_collection_skips_time_phase_and_motion_quality_gates(tmp_path):
    recording = _run_recording(fast_arm_raise=True)
    recording.validate(
        min_frames=30,
        min_duration_s=999.0,
        min_loop_duration_s=999.0,
        max_straight_yaw_rate_deg_s=0.0001,
        operator_trusted=True,
    )
    saved = recording.save_atomic(tmp_path, {"operator_trusted": True})
    metadata = json.loads((saved / "metadata.json").read_text())
    assert metadata["operator_trusted"] is True
    assert metadata["phase_boundaries"] is None
    assert metadata["run_transition_quality"] is None


def test_transition_requires_and_saves_switch_marker(tmp_path):
    task = build_tasks(
        [Primitive.TRANSITION],
        transitions=((Primitive.FORWARD_SLOW, Primitive.STRAFE_LEFT_CONTINUOUS),),
        transition_repetitions=1,
    )[0]
    recording = _continuous_recording(task)
    with pytest.raises(ValueError, match="transition_switch"):
        recording.validate(300, 6.0, min_loop_duration_s=3.0)
    recording = _continuous_recording(task, switch_frame=250)
    recording.validate(300, 6.0, min_loop_duration_s=3.0)
    saved = recording.save_atomic(tmp_path, {})
    metadata = json.loads((saved / "metadata.json").read_text())
    assert metadata["initial_state"] == "stand"
    assert metadata["source_state"] == "forward_slow"
    assert metadata["target_state"] == "strafe_left_continuous"
    assert metadata["terminal_state"] == "stand"
    assert metadata["transition_sequence"] == [
        "stand",
        "forward_slow",
        "strafe_left_continuous",
        "stand",
    ]
    assert metadata["events"][0]["label"] == "transition_switch"


def test_transition_rejects_switch_without_stable_motion_on_both_sides():
    task = build_tasks(
        [Primitive.TRANSITION],
        transitions=((Primitive.FORWARD_SLOW, Primitive.STRAFE_LEFT_CONTINUOUS),),
        transition_repetitions=1,
    )[0]
    recording = _continuous_recording(task, switch_frame=55)
    with pytest.raises(ValueError, match="too close to motion start/end"):
        recording.validate(300, 6.0, min_loop_duration_s=3.0)
