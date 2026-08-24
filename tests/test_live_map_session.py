import json
import time

import numpy as np
import pytest

from dream.twin.live_map_session import LiveMapSessionContract
from dream.twin.sim_map_calibration import SimMapCalibration
from dream.twin.timestamped_map_pose import (
    TimestampedMapPose,
    TimestampedMapPoseBuffer,
    drain_ready_pose_callbacks,
)


def contract() -> LiveMapSessionContract:
    return LiveMapSessionContract(
        session_id="session_test",
        map_frame_id="map",
        base_frame_id="base_link",
        navigation_pose_topic="/lidar_odometry/pose_fixed",
        maximum_rgb_pose_delta_ms=120.0,
        created_at_ns=time.time_ns(),
        source="unit_test",
    )


def test_live_session_is_identity_by_construction_and_loads_as_sim_calibration(tmp_path):
    value = contract()
    path = tmp_path / "session.json"
    path.write_text(json.dumps(value.to_dict()), encoding="utf-8")
    loaded = LiveMapSessionContract.load(path)
    calibration = SimMapCalibration.load(path)
    assert loaded.navigation_pose_topic == "/lidar_odometry/pose_fixed"
    assert loaded.sim_alignment_policy == "identity_by_construction"
    assert calibration.readiness == "identity_by_construction"
    assert calibration.correspondence_count == 0
    np.testing.assert_allclose(calibration.sim_T_map, np.eye(4))


def test_live_session_converts_base_footprint_pose_to_pelvis_pose(tmp_path):
    base_T_pelvis = np.eye(4)
    base_T_pelvis[2, 3] = 0.8
    value = LiveMapSessionContract(
        session_id="g1_root_contract",
        map_frame_id="map",
        base_frame_id="base_footprint",
        articulation_root_frame_id="pelvis",
        base_T_articulation_root=base_T_pelvis,
        navigation_pose_topic="/lidar_odometry/pose_fixed",
        maximum_rgb_pose_delta_ms=120.0,
        created_at_ns=time.time_ns(),
        source="unit_test",
    )
    map_T_base = np.eye(4)
    map_T_base[:3, 3] = [1.0, 2.0, 0.05]
    map_T_pelvis = value.map_T_articulation_root(map_T_base)
    np.testing.assert_allclose(map_T_pelvis[:3, 3], [1.0, 2.0, 0.85])
    path = tmp_path / "g1_contract.json"
    path.write_text(json.dumps(value.to_dict()), encoding="utf-8")
    loaded = LiveMapSessionContract.load(path)
    assert loaded.articulation_root_frame_id == "pelvis"
    np.testing.assert_allclose(loaded.base_T_articulation_root, base_T_pelvis)


def test_live_session_rejects_a_nonidentity_sim_transform():
    transform = np.eye(4)
    transform[0, 3] = 0.1
    with pytest.raises(ValueError, match="sim_T_map=I"):
        LiveMapSessionContract(
            session_id="bad",
            map_frame_id="map",
            base_frame_id="base_link",
            navigation_pose_topic="/nav_pose",
            maximum_rgb_pose_delta_ms=100,
            created_at_ns=time.time_ns(),
            source="unit_test",
            sim_T_map=transform,
        )


def test_timestamped_navigation_pose_buffer_enforces_time_and_frames():
    poses = TimestampedMapPoseBuffer(maximum_samples=4)
    transform = np.eye(4)
    transform[0, 3] = 1.25
    poses.add(
        TimestampedMapPose(
            stamp_ns=1_000_000_000,
            map_T_base=transform,
            map_frame_id="map",
            base_frame_id="base_link",
            received_ns=2_000_000_000,
        )
    )
    sample, delta = poses.nearest(
        1_040_000_000,
        maximum_delta_ns=120_000_000,
        expected_map_frame_id="map",
        expected_base_frame_id="base_link",
    )
    assert delta == 40_000_000
    np.testing.assert_allclose(sample.map_T_base, transform)
    received_sample, received_delta = poses.nearest(
        2_030_000_000,
        maximum_delta_ns=120_000_000,
        expected_map_frame_id="map",
        expected_base_frame_id="base_link",
        timestamp_domain="received",
    )
    assert received_sample is sample
    assert received_delta == 30_000_000
    with pytest.raises(LookupError, match="exceeds"):
        poses.nearest(
            1_500_000_000,
            maximum_delta_ns=120_000_000,
            expected_map_frame_id="map",
            expected_base_frame_id="base_link",
        )
    with pytest.raises(ValueError, match="child frame"):
        poses.nearest(
            1_000_000_000,
            maximum_delta_ns=120_000_000,
            expected_map_frame_id="map",
            expected_base_frame_id="base_footprint",
        )


def test_live_session_roundtrips_host_receive_timestamp_policy(tmp_path):
    value = LiveMapSessionContract(
        session_id="fixed_map_cross_host",
        map_frame_id="map",
        base_frame_id="base_footprint",
        navigation_pose_topic="/lidar_odometry/pose_fixed",
        maximum_rgb_pose_delta_ms=350.0,
        created_at_ns=time.time_ns(),
        source="unit_test",
        timestamp_policy="nearest_host_receive_time_fail_closed",
    )
    path = tmp_path / "received_time_session.json"
    path.write_text(json.dumps(value.to_dict()), encoding="utf-8")
    assert LiveMapSessionContract.load(path).timestamp_policy == (
        "nearest_host_receive_time_fail_closed"
    )


def test_pose_callback_drain_consumes_backlog_before_rgb_timestamp_match():
    poses = TimestampedMapPoseBuffer(maximum_samples=8)
    queued = list(range(1, 6))
    calls = 0

    def spin_once(_node, *, timeout_sec):
        nonlocal calls
        calls += 1
        assert timeout_sec == 0.0
        if not queued:
            return
        stamp = queued.pop(0) * 100_000_000
        poses.add(
            TimestampedMapPose(
                stamp_ns=stamp,
                map_T_base=np.eye(4),
                map_frame_id="map",
                base_frame_id="base_link",
                received_ns=stamp,
            )
        )

    drained = drain_ready_pose_callbacks(spin_once, object(), poses)
    assert drained == 5
    assert calls == 6
    sample, delta = poses.nearest(
        510_000_000,
        maximum_delta_ns=120_000_000,
        expected_map_frame_id="map",
        expected_base_frame_id="base_link",
    )
    assert sample.stamp_ns == 500_000_000
    assert delta == 10_000_000
