from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "g1_manual_full_stack",
    ROOT / "tools/g1_manual_full_stack.py",
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class G1ManualFullStackTests(unittest.TestCase):
    def test_default_plan_is_perception_only(self) -> None:
        args = MODULE.parse_args(["dry-run", "--fine", "off"])
        stack = MODULE.ManualStack(args)
        plan = stack.plan()
        self.assertEqual("manual_teleoperation_perception_only", plan["mode"])
        self.assertEqual([], plan["motion_publishers"])
        names = [item["name"] for item in plan["local_components"]]
        self.assertEqual(["rgbd_receiver", "lidar_sync", "mapper_rerun"], names)
        MODULE.assert_motion_safe(item["argv"] for item in plan["local_components"])

    def test_fine_auto_reads_key_only_from_environment(self) -> None:
        args = MODULE.parse_args(["dry-run", "--fine", "auto"])
        with mock.patch.dict(os.environ, {"DASHSCOPE_API_KEY": "temporary-secret"}):
            plan = MODULE.ManualStack(args).plan()
        self.assertTrue(plan["fine_inspection"])
        serialized = json.dumps(plan)
        self.assertNotIn("temporary-secret", serialized)
        self.assertIn("fine_inspection", [item["name"] for item in plan["local_components"]])

    def test_state_redaction_never_persists_api_key(self) -> None:
        payload = MODULE.redact_environment(
            {
                "RUN_ID": "r1",
                "OUT": "/tmp/out",
                "DASHSCOPE_API_KEY": "must-not-be-written",
                "UNRELATED_SECRET": "also-hidden",
            }
        )
        self.assertEqual({"RUN_ID": "r1", "OUT": "/tmp/out"}, payload)
        self.assertNotIn("must-not-be-written", json.dumps(payload))

    def test_api_key_is_inherited_only_by_fine_child(self) -> None:
        args = MODULE.parse_args(["dry-run"])
        stack = MODULE.ManualStack(args)
        with mock.patch.dict(os.environ, {"DASHSCOPE_API_KEY": "ephemeral"}, clear=False):
            common = stack._child_environment({"RUN_ID": "r1"})
            fine = stack._child_environment({"RUN_ID": "r1"}, include_api_key=True)
        self.assertNotIn("DASHSCOPE_API_KEY", common)
        self.assertEqual("ephemeral", fine["DASHSCOPE_API_KEY"])

    def test_synchronous_helpers_do_not_inherit_api_key(self) -> None:
        args = MODULE.parse_args(["dry-run"])
        stack = MODULE.ManualStack(args)
        completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="")
        with (
            mock.patch.dict(os.environ, {"DASHSCOPE_API_KEY": "ephemeral"}, clear=False),
            mock.patch.object(subprocess, "run", return_value=completed) as run,
        ):
            stack._run(["true"])
        child_environment = run.call_args.kwargs["env"]
        self.assertNotIn("DASHSCOPE_API_KEY", child_environment)

    def test_interactive_helper_inherits_terminal_but_not_api_key(self) -> None:
        args = MODULE.parse_args(["dry-run"])
        stack = MODULE.ManualStack(args)
        completed = subprocess.CompletedProcess(args=[], returncode=0)
        with (
            mock.patch.dict(os.environ, {"DASHSCOPE_API_KEY": "ephemeral"}, clear=False),
            mock.patch.object(subprocess, "run", return_value=completed) as run,
        ):
            stack._run_interactive(["true"])
        child_environment = run.call_args.kwargs["env"]
        self.assertNotIn("DASHSCOPE_API_KEY", child_environment)
        self.assertNotIn("stdin", run.call_args.kwargs)
        self.assertNotIn("stdout", run.call_args.kwargs)
        self.assertNotIn("stderr", run.call_args.kwargs)

    def test_motion_capable_command_is_rejected(self) -> None:
        with self.assertRaisesRegex(MODULE.StackError, "motion-capable"):
            MODULE.assert_motion_safe((["python", "tools/g1_frontier_velocity_controller.py"],))
        with self.assertRaisesRegex(MODULE.StackError, "motion-capable"):
            MODULE.assert_motion_safe((["ros2", "topic", "pub", "/cmd_vel"],))

    def test_session_export_parser_handles_bash_percent_q(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "session.env"
            path.write_text(
                "export RUN_ID=g1_manual_1\n"
                "export OUT=/tmp/a\\ directory\n"
                "export G1_INCREMENTAL_SESSION=''\n",
                encoding="utf-8",
            )
            parsed = MODULE.parse_export_file(path)
        self.assertEqual("g1_manual_1", parsed["RUN_ID"])
        self.assertEqual("/tmp/a directory", parsed["OUT"])
        self.assertEqual("", parsed["G1_INCREMENTAL_SESSION"])

    def test_pid_identity_prevents_reused_or_invalid_pid_kill(self) -> None:
        process = subprocess.Popen(["sleep", "30"], start_new_session=True)
        try:
            ticks = MODULE.process_start_ticks(process.pid)
            self.assertIsNotNone(ticks)
            valid = {"pid": process.pid, "start_ticks": ticks}
            invalid = {"pid": process.pid, "start_ticks": int(ticks) + 1}
            self.assertTrue(MODULE.process_matches(valid))
            self.assertFalse(MODULE.process_matches(invalid))
            MODULE.terminate_group(invalid, grace_sec=0.05)
            self.assertIsNone(process.poll())
            MODULE.terminate_group(valid, grace_sec=0.2)
            process.wait(timeout=2)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=2)

    def test_atomic_state_has_owner_only_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "state.json"
            MODULE.atomic_json(path, {"status": "running"})
            self.assertEqual(0o600, path.stat().st_mode & 0o777)
            self.assertEqual({"status": "running"}, json.loads(path.read_text()))

    def test_dry_run_has_no_subprocess_or_network_side_effect(self) -> None:
        args = MODULE.parse_args(["dry-run", "--fine", "off"])
        stack = MODULE.ManualStack(args)
        with (
            mock.patch.object(stack, "_run") as run,
            mock.patch.object(MODULE, "tcp_available", return_value=True),
            mock.patch.object(MODULE, "udp_available", return_value=True),
        ):
            stack._preflight()
            plan = stack.plan()
        run.assert_not_called()
        self.assertEqual([], plan["motion_publishers"])

    def test_usb2_probe_selects_conservative_camera_profile(self) -> None:
        args = MODULE.parse_args(["dry-run"])
        stack = MODULE.ManualStack(args)
        response = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=(
                "__REALSENSE__\n"
                "USB Type Descriptor : 2.1\n"
                "__USB_TOPOLOGY__\n"
                "|__ Port 2: Dev 4, If 0, Class=Video, Driver=uvcvideo, 480M\n"
            ),
        )
        with mock.patch.object(stack, "_run", return_value=response):
            transport = stack._detect_camera_transport()
        self.assertEqual("usb2", transport["transport"])
        self.assertIn("640x360", transport["profile"])

    def test_healthy_lidar_is_reused_and_not_owned(self) -> None:
        args = MODULE.parse_args(["dry-run"])
        stack = MODULE.ManualStack(args)
        stack.state = {}
        with (
            mock.patch.object(stack, "_lidar_http_ready", return_value=True),
            mock.patch.object(stack, "_run") as run,
            mock.patch.object(stack, "_write_state"),
        ):
            stack._ensure_lidar()
        run.assert_not_called()
        self.assertFalse(stack.lidar_started)
        self.assertEqual(
            "reused_existing_healthy_service",
            stack.state["lidar_service_mode"],
        )

    def test_unhealthy_lidar_starts_through_interactive_terminal(self) -> None:
        args = MODULE.parse_args(["dry-run"])
        stack = MODULE.ManualStack(args)
        stack.state = {}
        completed = subprocess.CompletedProcess(args=[], returncode=0)
        with (
            mock.patch.object(stack, "_lidar_http_ready", return_value=False),
            mock.patch.object(stack, "_wait_for_lidar_state", return_value=True),
            mock.patch.object(stack, "_run_interactive", return_value=completed) as run,
            mock.patch.object(MODULE, "interactive_terminal_available", return_value=True),
            mock.patch.object(stack, "_write_state"),
        ):
            stack._ensure_lidar()
        self.assertTrue(stack.lidar_started)
        self.assertEqual("started_and_owned_by_this_stack", stack.state["lidar_service_mode"])
        self.assertIn("-tt", run.call_args.args[0])

    def test_unhealthy_lidar_without_terminal_reports_manual_command(self) -> None:
        args = MODULE.parse_args(["dry-run"])
        stack = MODULE.ManualStack(args)
        stack.state = {}
        with (
            mock.patch.object(stack, "_lidar_http_ready", return_value=False),
            mock.patch.object(MODULE, "interactive_terminal_available", return_value=False),
            mock.patch.object(stack, "_run_interactive") as run,
            mock.patch.object(stack, "_write_state"),
        ):
            with self.assertRaisesRegex(MODULE.StackError, "ssh -tt"):
                stack._ensure_lidar()
        run.assert_not_called()
        self.assertFalse(stack.lidar_started)

    def test_owned_lidar_stop_uses_interactive_terminal(self) -> None:
        args = MODULE.parse_args(["dry-run"])
        stack = MODULE.ManualStack(args)
        completed = subprocess.CompletedProcess(args=[], returncode=0)
        with (
            mock.patch.object(MODULE, "interactive_terminal_available", return_value=True),
            mock.patch.object(stack, "_run_interactive", return_value=completed) as run,
        ):
            output = stack._lidar_stop()
        self.assertEqual("", output)
        self.assertIn("-tt", run.call_args.args[0])
        self.assertEqual("stop", run.call_args.args[0][-1])

    def test_stop_does_not_stop_reused_lidar_service(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            state_dir = Path(temporary) / "state"
            out = Path(temporary) / "out"
            args = MODULE.parse_args(
                ["stop", "--state-dir", str(state_dir)]
            )
            stack = MODULE.ManualStack(args)
            MODULE.atomic_json(
                stack.state_path,
                {
                    "status": "running",
                    "session": {"OUT": str(out), "RUN_ID": ""},
                    "local_components": [],
                    "lidar_service_started": False,
                    "lidar_service_mode": "reused_existing_healthy_service",
                },
            )
            with (
                mock.patch.object(MODULE, "DEFAULT_CONTROL_DIR", Path(temporary) / "control"),
                mock.patch.object(stack, "_lidar_stop") as lidar_stop,
                mock.patch.object(stack, "_remote_stop") as remote_stop,
            ):
                result = stack.stop()
            lidar_stop.assert_not_called()
            remote_stop.assert_not_called()
        self.assertEqual("stopped", result["status"])


if __name__ == "__main__":
    unittest.main()
