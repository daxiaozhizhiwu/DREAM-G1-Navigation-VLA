from __future__ import annotations

import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import zmq


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/run_attachment_tracker.py"
CALIBRATION = ROOT / "configs/twin/sim_map_calibration.diagnostic_identity.json"


def endpoint(tmp_path: Path, name: str) -> str:
    return f"ipc://{tmp_path / (name + '.sock')}"


def object_state(seq: int, *, parent_id: str = "table_1") -> dict:
    return {
        "schema_version": "1.0",
        "seq": seq,
        "stamp_ns": time.time_ns(),
        "frame_id": "map",
        "object_id": "can_1",
        "semantic_class": "cola_can",
        "asset_id": "coke_can_v1",
        "position_m": [1.0, 0.0, 0.8],
        "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        "covariance_6x6": [0.0] * 36,
        "tracking_state": "TRACKING",
        "quality": 0.9,
        "visible_ratio": 0.8,
        "source": "foundationpose_ngc",
        "parent_id": parent_id,
        "attachment_link": None,
        "symmetry_equivalence": "axial_z",
    }


def fk(seq: int, x: float) -> dict:
    hand = {
        "link_name": "right_hand_palm_link",
        "position_m": [x, 0.0, 1.0],
        "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
    }
    return {
        "schema_version": "dream/g1-fk/v1",
        "state_seq": seq,
        "applied_ns": time.time_ns(),
        "source": "unitree_sdk2py_read_only",
        "diagnostic_root_z_offset_m": 0.0,
        "left_hand": {**hand, "link_name": "left_hand_palm_link"},
        "right_hand": hand,
    }


def receive_tracking(socket: zmq.Socket, expected: str, timeout_ms: int = 2000) -> dict:
    deadline = time.monotonic() + timeout_ms * 1.0e-3
    while time.monotonic() < deadline:
        if socket.poll(100):
            value = socket.recv_json()
            if value.get("tracking_state") == expected:
                return value
    raise AssertionError(f"did not receive tracking state {expected}")


def test_tracker_uses_live_fk_for_attach_carry_release_and_visual_repair(
    tmp_path: Path,
) -> None:
    context = zmq.Context()
    state_pub = context.socket(zmq.PUB)
    fk_pub = context.socket(zmq.PUB)
    manipulation = context.socket(zmq.PUSH)
    output = context.socket(zmq.SUB)
    output.setsockopt(zmq.SUBSCRIBE, b"")
    state_input = endpoint(tmp_path, "state_input")
    fk_input = endpoint(tmp_path, "fk_input")
    manipulation_input = endpoint(tmp_path, "manipulation")
    state_output = endpoint(tmp_path, "state_output")
    event_output = endpoint(tmp_path, "event_output")
    state_pub.bind(state_input)
    fk_pub.bind(fk_input)
    output.connect(state_output)
    process = subprocess.Popen(
        [
            sys.executable,
            str(SCRIPT),
            "--input-state-endpoint",
            state_input,
            "--manipulation-endpoint",
            manipulation_input,
            "--manipulation-transport",
            "pull",
            "--output-state-endpoint",
            state_output,
            "--output-event-endpoint",
            event_output,
            "--fk-subscribe-endpoint",
            fk_input,
            "--sim-map-calibration",
            str(CALIBRATION),
            "--require-fk",
            "--require-live-fk",
            "--output-dir",
            str(tmp_path / "report"),
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    manipulation.connect(manipulation_input)
    try:
        time.sleep(0.35)
        for _ in range(3):
            fk_pub.send_json(fk(1, 0.8))
            state_pub.send_json(object_state(1))
            time.sleep(0.05)
        receive_tracking(output, "TRACKING")
        manipulation.send_json(
            {
                "schema_version": "dream/grasp-lifecycle/v1",
                "type": "GRASP_SUCCESS",
                "stamp_ns": time.time_ns(),
                "object_id": "can_1",
                "attachment_link": "right_hand",
            }
        )
        attached = receive_tracking(output, "ATTACHED")
        assert attached["attachment_link"] == "right_hand_palm_link"
        fk_pub.send_json(fk(2, 1.2))
        carried = receive_tracking(output, "CARRIED")
        assert carried["position_m"][0] > attached["position_m"][0] + 0.3
        manipulation.send_json(
            {
                "schema_version": "dream/grasp-lifecycle/v1",
                "type": "RELEASE_SUCCESS",
                "stamp_ns": time.time_ns(),
                "object_id": "can_1",
                "attachment_link": "right_hand",
                "provisional_parent_id": "table_1",
            }
        )
        receive_tracking(output, "RELEASE_PENDING")
        state_pub.send_json(object_state(2))
        placed = receive_tracking(output, "PLACED")
        assert placed["parent_id"] == "table_1"
    finally:
        process.send_signal(signal.SIGINT)
        stdout, stderr = process.communicate(timeout=5)
        for socket in (state_pub, fk_pub, manipulation, output):
            socket.close(linger=0)
        context.term()
    assert process.returncode == 0, (stdout, stderr)
    report = json.loads((tmp_path / "report/report.json").read_text(encoding="utf-8"))
    assert report["fk_verified"] is True
    assert report["explicit_map_hand_poses_consumed"] == 0
    assert report["attach_events"] == 1
    assert report["carried_states"] >= 1
    assert report["detach_events"] == 1
    assert report["visual_relocalizations"] == 1
    assert report["support_repairs"] == 1
