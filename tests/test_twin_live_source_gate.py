from __future__ import annotations

import time

import pytest

from dream.twin.live_source_gate import (
    LiveSourceGate,
    SourceObservation,
    is_mock_source,
    require_live_source,
)


def test_mock_sources_are_rejected() -> None:
    assert is_mock_source("synthetic_mock")
    assert is_mock_source("diagnostic_fixture")
    assert not is_mock_source("unitree_sdk2py_read_only")
    with pytest.raises(ValueError, match="non-live"):
        require_live_source("synthetic_mock")


def test_gate_requires_all_fresh_live_channels() -> None:
    now = time.time_ns()
    gate = LiveSourceGate(
        ("g1", "rgbd"),
        maximum_age_sec=0.5,
        allowed_sources={
            "g1": {"unitree_sdk2py_read_only"},
            "rgbd": {"g1_d435i_tcp_read_only"},
        },
    )
    gate.observe(
        SourceObservation(
            channel="g1",
            source="unitree_sdk2py_read_only",
            stamp_ns=now - 10_000_000,
            received_ns=now,
        )
    )
    assert gate.report(now_ns=now)["status"] == "FAIL"
    gate.observe(
        SourceObservation(
            channel="rgbd",
            source="g1_d435i_tcp_read_only",
            stamp_ns=now - 20_000_000,
            received_ns=now,
            frame_id="g1_color_optical_frame",
        )
    )
    assert gate.report(now_ns=now)["status"] == "PASS"


def test_gate_rejects_stale_or_unknown_source() -> None:
    now = time.time_ns()
    gate = LiveSourceGate(
        ("g1",),
        maximum_age_sec=0.1,
        allowed_sources={"g1": {"unitree_sdk2py_read_only"}},
    )
    with pytest.raises(ValueError, match="allow-list"):
        gate.observe(
            SourceObservation("g1", "recorded_replay", now, now)
        )
    with pytest.raises(ValueError, match="exceeds"):
        gate.observe(
            SourceObservation(
                "g1", "unitree_sdk2py_read_only", now - 200_000_000, now
            )
        )
