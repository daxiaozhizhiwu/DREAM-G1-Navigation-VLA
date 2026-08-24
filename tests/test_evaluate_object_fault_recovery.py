from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/evaluate_object_fault_recovery.py"


def jsonl(path: Path, values: list[dict]) -> Path:
    path.write_text(
        "".join(json.dumps(value) + "\n" for value in values), encoding="utf-8"
    )
    return path


def test_requires_same_sequence_downstream_after_drop(tmp_path: Path) -> None:
    events = jsonl(
        tmp_path / "fault.jsonl",
        [
            {
                "message_index": 1,
                "object_id": "can_1",
                "source_frame_seq": 10,
                "decision": "DROP_BLACKOUT",
            },
            {
                "message_index": 2,
                "object_id": "can_1",
                "source_frame_seq": 11,
                "decision": "FORWARD",
                "forwarded_ns": 1_000_000_000,
            },
        ],
    )
    states = jsonl(
        tmp_path / "states.jsonl",
        [
            {
                "status": "APPLIED",
                "object_id": "can_1",
                "source_frame_seq": 11,
                "pool_slot": "slot_1",
                "applied_ns": 1_012_000_000,
            }
        ],
    )
    output = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--fault-events",
            str(events),
            "--omnigibson-object-states",
            str(states),
            "--output",
            str(output),
        ],
        check=False,
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert result.returncode == 0
    assert report["downstream_twin_recovery_verified"] is True
    assert report["recovery_by_object"]["can_1"]["forward_to_apply_ms"] == 12.0


def test_rejects_proxy_only_recovery_without_downstream_application(
    tmp_path: Path,
) -> None:
    events = jsonl(
        tmp_path / "fault.jsonl",
        [
            {
                "message_index": 1,
                "object_id": "can_1",
                "source_frame_seq": 10,
                "decision": "DROP_PERIODIC",
            },
            {
                "message_index": 2,
                "object_id": "can_1",
                "source_frame_seq": 11,
                "decision": "FORWARD",
                "forwarded_ns": 1_000_000_000,
            },
        ],
    )
    states = jsonl(tmp_path / "states.jsonl", [])
    output = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--fault-events",
            str(events),
            "--omnigibson-object-states",
            str(states),
            "--output",
            str(output),
        ],
        check=False,
    )
    assert result.returncode == 2
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "FAIL"
