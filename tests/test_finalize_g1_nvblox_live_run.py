import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "finalize_g1_nvblox_live_run.py"


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def run_finalizer(tmp_path: Path, min_source_hz: float = 8.0) -> tuple[int, dict]:
    mesh = tmp_path / "mesh.json"
    og = tmp_path / "og.json"
    rerun = tmp_path / "rerun.json"
    pose = tmp_path / "pose.json"
    receiver = tmp_path / "receiver.log"
    ply = tmp_path / "mesh.ply"
    timings = tmp_path / "timings.txt"
    rates = tmp_path / "rates.txt"
    output = tmp_path / "acceptance.json"
    write_json(
        mesh,
        {
            "status": "PASS",
            "source": "live_ros",
            "require_live": True,
            "measured_input_hz": 2.0,
            "published_updates": 20,
        },
    )
    write_json(
        og,
        {
            "status": "PASS",
            "require_live_g1": True,
            "require_live_nvblox": True,
            "live_g1_verified": True,
            "live_g1_state_consumed": True,
            "mock_state_consumed": False,
            "latest_nvblox_mesh_metadata": {"source": "live_ros", "vertices": 3},
            "nvblox_mesh_received": 4,
            "nvblox_mesh_applied": 4,
            "nvblox_mesh_rejected": 0,
            "nvblox_mesh_sequence_gaps": 0,
            "nvblox_mesh_sync_verified": True,
            "nvblox_collision_enabled": False,
            "nvblox_collision_api_prim_count": 0,
        },
    )
    write_json(
        rerun,
        {
            "status": "PASS",
            "live_g1_verified": True,
            "mock_state_consumed": False,
            "fk_received": 3,
            "state_fk_exact_seq_matches": 3,
        },
    )
    write_json(
        pose,
        {
            "status": "PASS",
            "require_live": True,
            "source": "g1_d435i_tcp_read_only",
            "rejected_packets": 0,
            "camera_extrinsic": {"physically_validated_complete_6dof": False},
        },
    )
    receiver.write_text(
        "recent=10.1Hz 9.8Mbps mapping=1 operation=50\n"
        "recent=10.3Hz 10.0Mbps mapping=2 operation=100\n",
        encoding="utf-8",
    )
    ply.write_text("ply\n", encoding="utf-8")
    timings.write_text("timings\n", encoding="utf-8")
    rates.write_text(
        "ros/depth 100 9.5\nlayer_streamer/mesh 100 2.0\n", encoding="utf-8"
    )
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--mesh-stream-report",
            str(mesh),
            "--omnigibson-report",
            str(og),
            "--rerun-report",
            str(rerun),
            "--pose-tf-report",
            str(pose),
            "--receiver-log",
            str(receiver),
            "--ply",
            str(ply),
            "--timings",
            str(timings),
            "--rates",
            str(rates),
            "--output",
            str(output),
            "--min-source-hz",
            str(min_source_hz),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.returncode, json.loads(output.read_text(encoding="utf-8"))


def test_live_finalizer_accepts_time_aligned_real_sources(tmp_path: Path) -> None:
    returncode, report = run_finalizer(tmp_path)
    assert returncode == 0
    assert report["status"] == "PASS"
    assert report["scope"]["online_nvblox_verified"] is True
    assert report["scope"]["camera_extrinsic_physically_validated"] is False


def test_live_finalizer_rejects_unmet_measured_rate(tmp_path: Path) -> None:
    returncode, report = run_finalizer(tmp_path, min_source_hz=20.0)
    assert returncode == 2
    assert report["status"] == "FAIL"
    assert "operation_rgbd_rate_measured" in report["failure_reasons"]
