from __future__ import annotations

import ast
import json
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.s2_shadow_goal_protocol import (  # noqa: E402
    QueueSequenceGuard,
    ShadowGoalProtocolError,
    decode_ack,
    decode_queue_frame,
    encode_ack,
    encode_queue,
    recv_frame,
)


CHECKSUM = "ab" * 32


def goals():
    return [
        {
            "goal_id": "frontier_003",
            "kind": "frontier",
            "priority": 10,
            "target": {"x": 1.2, "y": -0.4, "yaw": 0.25},
            "fixture_id": None,
            "reason": "highest reachable frontier",
        },
        {
            "goal_id": "inspect_bed_1",
            "kind": "fixture_inspection",
            "priority": 100,
            "target": {"x": 0.5, "y": 2.0, "yaw": -1.57},
            "fixture_id": "bed_1",
            "reason": "needs close confirmation",
        },
    ]


def queue(sequence: int = 0):
    return encode_queue(
        nav_session_id="s2_live_001",
        map_revision=7,
        map_content_sha256=CHECKSUM,
        global_frame="map",
        base_frame="base_link",
        queue_sequence=sequence,
        goals=goals(),
        issued_wall_time=100.0,
    )


class ShadowGoalProtocolTest(unittest.TestCase):
    def test_queue_and_ack_roundtrip(self) -> None:
        encoded = queue()
        decoded = decode_queue_frame(encoded.frame)
        self.assertEqual(encoded.content_sha256, decoded.content_sha256)
        self.assertTrue(decoded.body["shadow_only"])
        self.assertEqual(2, len(decoded.body["goals"]))
        ack = decode_ack(
            encode_ack(queue=decoded, status="accepted", detail="shadow"),
            queue=encoded,
        )
        self.assertEqual("accepted", ack["status"])
        self.assertEqual(2, ack["accepted_goal_count"])

    def test_tampered_body_is_rejected(self) -> None:
        encoded = queue()
        value = json.loads(encoded.frame[4:].decode("utf-8"))
        value["body"]["goals"][0]["target"]["x"] = 9.0
        payload = json.dumps(
            value, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        frame = len(payload).to_bytes(4, "big") + payload
        with self.assertRaisesRegex(ShadowGoalProtocolError, "CRC32"):
            decode_queue_frame(frame)

    def test_shadow_only_false_is_rejected(self) -> None:
        encoded = queue()
        value = json.loads(encoded.frame[4:].decode("utf-8"))
        value["body"]["shadow_only"] = False
        payload = json.dumps(
            value, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        frame = len(payload).to_bytes(4, "big") + payload
        with self.assertRaisesRegex(ShadowGoalProtocolError, "shadow_only"):
            decode_queue_frame(frame)

    def test_nonfinite_target_and_duplicate_ids_are_rejected(self) -> None:
        bad = goals()
        bad[0]["target"]["x"] = float("nan")
        with self.assertRaisesRegex(ShadowGoalProtocolError, "must be finite"):
            encode_queue(
                nav_session_id="s2_live_001",
                map_revision=7,
                map_content_sha256=CHECKSUM,
                global_frame="map",
                base_frame="base_link",
                queue_sequence=0,
                goals=bad,
            )
        bad = goals()
        bad[1]["goal_id"] = bad[0]["goal_id"]
        with self.assertRaisesRegex(ShadowGoalProtocolError, "unique"):
            encode_queue(
                nav_session_id="s2_live_001",
                map_revision=7,
                map_content_sha256=CHECKSUM,
                global_frame="map",
                base_frame="base_link",
                queue_sequence=0,
                goals=bad,
            )

    def test_sequence_guard_rejects_wrong_map_rollback_and_conflict(self) -> None:
        guard = QueueSequenceGuard(
            nav_session_id="s2_live_001",
            map_revision=7,
            map_content_sha256=CHECKSUM,
            global_frame="map",
            base_frame="base_link",
        )
        self.assertEqual("accepted", guard.accept(queue(3)))
        self.assertEqual("duplicate", guard.accept(queue(3)))
        self.assertEqual("accepted", guard.accept(queue(5)))
        with self.assertRaisesRegex(ShadowGoalProtocolError, "rollback"):
            guard.accept(queue(4))
        changed_goals = goals()
        changed_goals[0]["target"]["x"] = 8.0
        conflict = encode_queue(
            nav_session_id="s2_live_001",
            map_revision=7,
            map_content_sha256=CHECKSUM,
            global_frame="map",
            base_frame="base_link",
            queue_sequence=5,
            goals=changed_goals,
            issued_wall_time=100.0,
        )
        with self.assertRaisesRegex(ShadowGoalProtocolError, "content conflict"):
            guard.accept(conflict)
        wrong_map = encode_queue(
            nav_session_id="s2_live_001",
            map_revision=8,
            map_content_sha256=CHECKSUM,
            global_frame="map",
            base_frame="base_link",
            queue_sequence=6,
            goals=goals(),
        )
        with self.assertRaisesRegex(ShadowGoalProtocolError, "map_revision mismatch"):
            guard.accept(wrong_map)

    def test_socket_framing(self) -> None:
        left, right = socket.socketpair()
        try:
            encoded = queue()

            def server():
                received = decode_queue_frame(recv_frame(right))
                right.sendall(encode_ack(queue=received, status="accepted"))

            thread = threading.Thread(target=server)
            thread.start()
            left.sendall(encoded.frame)
            ack = decode_ack(recv_frame(left), queue=encoded)
            thread.join(timeout=2)
            self.assertEqual("accepted", ack["status"])
        finally:
            left.close()
            right.close()

    def test_rejected_ack_is_bound_to_original_queue(self) -> None:
        encoded = queue()
        ack = decode_ack(
            encode_ack(
                queue=encoded,
                status="rejected",
                detail="map binding mismatch",
                accepted_goal_count=0,
            ),
            queue=encoded,
        )
        self.assertEqual("rejected", ack["status"])
        self.assertEqual(0, ack["accepted_goal_count"])

    def test_cli_has_no_execution_switch_or_robot_stack_import(self) -> None:
        for relative in (
            "tools/s2_shadow_goal_sender.py",
            "tools/s2_shadow_goal_sink.py",
        ):
            path = ROOT / relative
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            imports = {
                alias.name
                for node in ast.walk(tree)
                if isinstance(node, ast.Import)
                for alias in node.names
            }
            imports.update(
                node.module or ""
                for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom)
            )
            forbidden = ("rclpy", "nav2", "geometry_msgs", "action_msgs")
            self.assertFalse(
                any(name.startswith(forbidden) for name in imports),
                f"robot-stack import found in {relative}: {imports}",
            )
            source = path.read_text(encoding="utf-8").lower()
            self.assertNotIn("--execute", source)
            self.assertNotIn("cmd_vel", source)
            self.assertNotIn("navigate_to_pose", source)

    def test_sender_sink_cli_roundtrip_writes_would_execute_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = root / "session.json"
            queue_file = root / "queue.json"
            sink_audit = root / "sink.jsonl"
            sender_audit = root / "sender.jsonl"
            session.write_text(
                json.dumps(
                    {
                        "schema_version": "dream_s2_relay_session_state/v1",
                        "session_id": "s2_live_001",
                        "status_sequence": 7,
                        "map_revision": 7,
                        "map_content_sha256": CHECKSUM,
                        "last_pose_sequence": 12,
                        "map_source_topic": "/s2_lidar_slam/map",
                        "global_odom_source_topic": "/s2_lidar_slam/odom",
                        "global_frame": "map",
                        "base_frame": "base_link",
                        "published_wall_time": 100.0,
                    }
                ),
                encoding="utf-8",
            )
            queue_file.write_text(
                json.dumps({"queue_sequence": 0, "goals": goals()}),
                encoding="utf-8",
            )
            listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            listener.close()
            sink = subprocess.Popen(
                [
                    sys.executable,
                    str(ROOT / "tools/s2_shadow_goal_sink.py"),
                    "--bind",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--allowed-peer",
                    "127.0.0.1",
                    "--nav-session-state-file",
                    str(session),
                    "--audit-jsonl",
                    str(sink_audit),
                    "--once",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                # Avoid probing the one-shot TCP port: a probe is itself a
                # connection and would correctly consume ``--once``.
                import time

                time.sleep(0.08)
                sender_result = None
                for _ in range(20):
                    sender_result = subprocess.run(
                        [
                            sys.executable,
                            str(ROOT / "tools/s2_shadow_goal_sender.py"),
                            "--laptop-host",
                            "127.0.0.1",
                            "--port",
                            str(port),
                            "--queue-file",
                            str(queue_file),
                            "--nav-session-state-file",
                            str(session),
                            "--audit-jsonl",
                            str(sender_audit),
                            "--connect-timeout-sec",
                            "0.2",
                        ],
                        capture_output=True,
                        text=True,
                    )
                    if sender_result.returncode == 0:
                        break
                    import time

                    time.sleep(0.02)
                self.assertIsNotNone(sender_result)
                self.assertEqual(0, sender_result.returncode, sender_result.stderr)
                sink_stdout, sink_stderr = sink.communicate(timeout=3)
                self.assertEqual(0, sink.returncode, sink_stderr + sink_stdout)
            finally:
                if sink.poll() is None:
                    sink.terminate()
                    sink.wait(timeout=2)
                if sink.stdout is not None:
                    sink.stdout.close()
                if sink.stderr is not None:
                    sink.stderr.close()
            records = [
                json.loads(line)
                for line in sink_audit.read_text(encoding="utf-8").splitlines()
            ]
            would_execute = [
                record
                for record in records
                if record["event"] == "would_execute_navigation_goal"
            ]
            self.assertEqual(2, len(would_execute))
            self.assertTrue(
                all(
                    record["execution_mode"] == "would_execute_only"
                    for record in would_execute
                )
            )


if __name__ == "__main__":
    unittest.main()
