#!/usr/bin/env python3
"""Run autonomous G1 exploration, multiview inspection, and live twin creation.

This real-motion entry point extends the validated complete shadow stack.  It
starts the four navigation terminals, performs/reuses the small-angle direction
gate, starts RGB-D/semantic/FoundationPose/nvblox/OmniGibson workers, and only
then enables DREAM's high-level frontier/inspection goal publisher.  The
operator console remains the only authority that releases E-stop and arms
motion.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from g1_complete_shadow_twin import (  # noqa: E402
    CompleteShadowTwin,
    CompleteStackError,
    read_json,
    stop_process,
)


REAL_CONTROL_ACK = "PHYSICAL_ESTOP_READY"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-sec", type=float, default=1800.0)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--navigation-ready-timeout-sec", type=float, default=1200.0)
    parser.add_argument("--full-stack-ready-timeout-sec", type=float, default=420.0)
    parser.add_argument("--operator-enable-timeout-sec", type=float, default=600.0)
    parser.add_argument("--navigation-shutdown-budget-sec", type=float, default=900.0)
    return parser.parse_args()


class CompleteActiveTwin(CompleteShadowTwin):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        self.dispatch_enable_file = (
            self.navigation_dir / "control" / "FULL_STACK_DISPATCH_ENABLE.json"
        )
        self.runtime_status_path = self.output_dir / "complete_runtime_status.json"
        self.stack_readiness: dict[str, Any] = {}
        self.motion_enabled_wall: float | None = None

    def _write_runtime_status(self, phase: str, **fields: Any) -> None:
        if not self.output_owned:
            return
        payload = {
            "schema_version": "dream/g1-complete-active-runtime/v1",
            "phase": phase,
            "wall_time": time.time(),
            "dispatch_enable_file": str(self.dispatch_enable_file),
            **fields,
        }
        temporary = self.runtime_status_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.runtime_status_path)

    def run_preflight(self) -> None:
        if os.environ.get("SONIC_REAL_CONTROL_ACK") != REAL_CONTROL_ACK:
            raise CompleteStackError(
                "real navigation requires SONIC_REAL_CONTROL_ACK="
                f"{REAL_CONTROL_ACK}; set it only after the physical E-stop "
                "operator, fall protection, and clear route are ready"
            )
        if os.environ.get("FORMAL_ACCEPTANCE", "0") == "1" and os.environ.get(
            "ALLOW_UNVALIDATED_CAMERA_EXTRINSIC", "0"
        ) != "0":
            raise CompleteStackError(
                "formal real-motion flow forbids an unvalidated camera extrinsic"
            )
        super().run_preflight()
        frozen_bundle = self.configuration.get("G1_FIXED_COARSE_BUNDLE")
        if frozen_bundle is not None:
            verification = subprocess.run(
                [
                    "/home/dream/miniforge3/envs/dream/bin/python",
                    str(ROOT / "tools" / "verify_g1_frozen_coarse_bundle.py"),
                    "--bundle",
                    str(frozen_bundle),
                    "--require-demo-ready",
                ],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
            if verification.returncode != 0:
                raise CompleteStackError(
                    "fixed-coarse autonomous demo is not ready for real motion; "
                    "table-target count and navigation-map gates must pass first:\n"
                    + verification.stdout[-4000:]
                )
        if self.dispatch_enable_file.exists():
            raise CompleteStackError(
                f"autonomous dispatch gate unexpectedly exists: {self.dispatch_enable_file}"
            )
        self._write_runtime_status("configuration_preflight_passed")

    def start_navigation(self) -> None:
        environment = os.environ.copy()
        environment.update(
            {
                "OUTPUT_DIR": str(self.navigation_dir),
                "HANDOFF_MANIFEST": str(
                    self.semantic_dir / "navigation_handoff" / "live" / "latest.json"
                ),
                "INSPECTION_HOLD_FILE": str(
                    self.semantic_dir / "inspection_hold_latest.json"
                ),
                "REQUIRE_INSPECTION_HOLD_HANDSHAKE": (
                    "1"
                    if environment.get("ENABLE_FINE_INSPECTION", "1") == "1"
                    else "0"
                ),
                "MAP_SESSION_ID": self.semantic_dir.name,
                "DISPATCH_ENABLE_FILE": str(self.dispatch_enable_file),
                "DURATION_SEC": str(
                    self.args.duration_sec + self.args.navigation_shutdown_budget_sec
                ),
            }
        )
        command = [
            "bash",
            str(ROOT / "tools" / "run_g1_navigation_two_host_active.sh"),
        ]
        print(
            "[complete-active] 启动导航终端 1/2/3/4；自主目标派发仍关闭。",
            flush=True,
        )
        self.navigation = subprocess.Popen(command, cwd=ROOT, env=environment)
        self.started_components.append("navigation_two_host_active")
        self._write_runtime_status("navigation_starting")

    def wait_navigation_ready(self) -> dict[str, Any]:
        assert self.navigation is not None
        runtime_path = self.navigation_dir / "runtime_status.json"
        bridge_path = self.navigation_dir / "active_bridge" / "summary.json"
        deadline = time.monotonic() + self.args.navigation_ready_timeout_sec
        last_phase = ""
        last_reasons: list[str] = []
        while time.monotonic() < deadline:
            returncode = self.navigation.poll()
            if returncode is not None:
                report = read_json(self.navigation_dir / "orchestrator_summary.json") or {}
                raise CompleteStackError(
                    f"active navigation exited before controller readiness "
                    f"(rc={returncode}): {report.get('error')}"
                )
            runtime = read_json(runtime_path) or {}
            bridge = read_json(bridge_path) or {}
            readiness = bridge.get("readiness", {})
            phase = str(runtime.get("phase") or "")
            if phase and phase != last_phase:
                last_phase = phase
                print(f"[complete-active] 导航阶段：{phase}", flush=True)
            if isinstance(readiness, dict):
                last_reasons = list(readiness.get("bootstrap_reasons") or [])
                if (
                    phase == "controller_ready_locked"
                    and readiness.get("bootstrap_ok") is True
                    and readiness.get("startup_locked") is True
                    and readiness.get("controller_ready") is True
                    and readiness.get("dispatch_enabled") is False
                    and int(readiness.get("nonzero_cmd_vel_while_locked_count") or 0) == 0
                ):
                    print(
                        "[complete-active] Token/SONIC 与方向复验通过；当前已重新锁定急停。",
                        flush=True,
                    )
                    self._write_runtime_status("navigation_controller_ready_locked")
                    return bridge
            time.sleep(0.5)
        raise CompleteStackError(
            "active navigation readiness timeout: phase="
            + last_phase
            + "; reasons="
            + ",".join(last_reasons)
        )

    def _process_exit_error(self) -> str | None:
        components = (
            ("navigation", self.navigation),
            ("semantic mapping", self.semantic),
            ("scene/object twin", self.twin),
            ("support surface", self.support_surface),
            ("fine inspection", self.fine_inspection),
        )
        for name, process in components:
            if process is not None and process.poll() is not None:
                return f"{name} exited during full-stack readiness (rc={process.poll()})"
        return None

    def wait_full_stack_ready(self) -> dict[str, Any]:
        semantic_status_path = self.semantic_dir / "live_status.json"
        active_object = self.twin_dir / "active_object"
        fp_health_path = active_object / "foundationpose_health.json"
        control_start_path = active_object / "control_start.json"
        pose_stream_path = active_object / "pose_tf" / "poses.jsonl"
        fine_status_path = self.semantic_dir / "fine_grained_inspection_status.json"
        deadline = time.monotonic() + self.args.full_stack_ready_timeout_sec
        latest: dict[str, Any] = {}
        while time.monotonic() < deadline:
            failure = self._process_exit_error()
            if failure:
                raise CompleteStackError(failure)
            semantic_status = read_json(semantic_status_path) or {}
            fp_health = read_json(fp_health_path) or {}
            control_start = read_json(control_start_path) or {}
            fine_status = read_json(fine_status_path) or {}
            try:
                pose_samples = sum(1 for _ in pose_stream_path.open("rb"))
            except OSError:
                pose_samples = 0
            semantic_ready = int(semantic_status.get("processed_keyframes") or 0) >= 1
            fp_ready = bool(fp_health.get("ready"))
            rgbd_ready = control_start.get("ok") is True
            pose_ready = pose_samples >= 1
            fine_ready = (
                os.environ.get("ENABLE_FINE_INSPECTION", "1") != "1"
                or fine_status.get("worker_ready") is True
                or str(fine_status.get("state") or "")
                in {
                    "waiting_for_navigation_goal",
                    "waiting_for_inspection_target",
                    "waiting_for_scripted_target",
                }
            )
            latest = {
                "semantic_mapping": semantic_ready,
                "semantic_keyframes": int(
                    semantic_status.get("processed_keyframes") or 0
                ),
                "foundationpose": fp_ready,
                "rgbd_operation_stream": rgbd_ready,
                "timestamped_map_T_camera": pose_ready,
                "timestamped_pose_samples": pose_samples,
                "fine_inspection_worker": fine_ready,
                "navigation_process": self.navigation is not None,
                "nvblox_twin_process": self.twin is not None,
            }
            if all(
                (
                    semantic_ready,
                    fp_ready,
                    rgbd_ready,
                    pose_ready,
                    fine_ready,
                )
            ):
                self.stack_readiness = latest
                print(
                    "[complete-active] 感知/语义/FoundationPose/nvblox/孪生启动门禁全部通过。",
                    flush=True,
                )
                self._write_runtime_status("full_stack_ready_locked", readiness=latest)
                return latest
            time.sleep(0.5)
        raise CompleteStackError(
            "full perception/twin readiness timeout: "
            + json.dumps(latest, ensure_ascii=False)
        )

    def _wait_navigation_locked(self, timeout_sec: float = 60.0) -> dict[str, Any]:
        path = self.navigation_dir / "active_bridge" / "summary.json"
        announced = False
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if self.navigation is not None and self.navigation.poll() is not None:
                raise CompleteStackError("navigation exited before dispatch gate opening")
            summary = read_json(path) or {}
            readiness = summary.get("readiness", {})
            if (
                isinstance(readiness, dict)
                and readiness.get("bootstrap_ok") is True
                and readiness.get("startup_locked") is True
                and int(readiness.get("nonzero_cmd_vel_while_locked_count") or 0) == 0
            ):
                return summary
            if not announced:
                print(
                    "[complete-active] 请保持/重新按下导航控制台急停；开自主派发门前必须为锁定态。",
                    flush=True,
                )
                announced = True
            time.sleep(0.5)
        raise CompleteStackError("operator console did not return to a verified locked state")

    def enable_autonomous_dispatch(self) -> None:
        bridge = self._wait_navigation_locked()
        self.dispatch_enable_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "dream/g1-autonomous-dispatch-enable/v1",
            "enabled": True,
            "wall_time": time.time(),
            "map_session_id": self.semantic_dir.name,
            "stack_readiness": self.stack_readiness,
            "navigation_readiness_before_enable": bridge.get("readiness"),
            "operator_console_still_required": True,
        }
        temporary = self.dispatch_enable_file.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.dispatch_enable_file)
        self._write_runtime_status("awaiting_operator_motion_enable")
        print(
            "\n[complete-active] 全链已就绪，自主派发门已打开。\n"
            "请在导航主机控制台依次点击“解除急停”→“解锁运动”。\n"
            "随后 DREAM 会按 inspection 优先、frontier 次优先串行发送真实 map 目标。\n"
            "现场人员须全程持实体急停；发现方向、障碍或姿态异常立即急停。",
            flush=True,
        )

    def wait_operator_motion_enable(self) -> None:
        path = self.navigation_dir / "active_bridge" / "summary.json"
        deadline = time.monotonic() + self.args.operator_enable_timeout_sec
        last_reasons: list[str] = []
        while time.monotonic() < deadline:
            failure = self._process_exit_error()
            if failure:
                raise CompleteStackError(failure)
            summary = read_json(path) or {}
            readiness = summary.get("readiness", {})
            if isinstance(readiness, dict):
                last_reasons = list(readiness.get("reasons") or [])
                if readiness.get("ok") is True:
                    self.motion_enabled_wall = time.time()
                    self._write_runtime_status(
                        "autonomous_navigation_active",
                        readiness=readiness,
                    )
                    print(
                        "[complete-active] 真实自主导航已启用；前沿探索与桌面多视角检查开始。",
                        flush=True,
                    )
                    return
            time.sleep(0.5)
        raise CompleteStackError(
            "operator did not release E-stop and arm motion before timeout: "
            + ",".join(last_reasons)
        )

    def cleanup(self) -> None:
        # Real motion is stopped before any perception producer/consumer.  The
        # navigation orchestrator removes the gate, publishes cancel/E-stop,
        # stops Token (STOP), then SONIC before terminals 2 and 1.
        if self.dispatch_enable_file.is_file():
            try:
                self.dispatch_enable_file.unlink()
            except OSError:
                pass
        # Give the child orchestrator its declared shutdown budget.  It must
        # confirm E-stop and stop Token/SONIC before this parent tears down the
        # perception producers; killing it at a shorter fixed timeout could
        # interrupt that safety sequence during a degraded network shutdown.
        stop_process(
            self.navigation,
            timeout=max(120.0, float(self.args.navigation_shutdown_budget_sec)),
        )
        stop_process(self.fine_inspection, timeout=120.0)
        stop_process(self.semantic, timeout=120.0)
        stop_process(self.support_surface)
        stop_process(self.twin)
        for attribute in (
            "semantic_log",
            "twin_log",
            "support_surface_log",
            "fine_inspection_log",
        ):
            handle = getattr(self, attribute)
            if handle is not None:
                handle.flush()
                handle.close()
                setattr(self, attribute, None)

    def write_summary(self) -> None:
        if not self.output_owned:
            return
        navigation_summary = read_json(
            self.navigation_dir / "orchestrator_summary.json"
        )
        payload = {
            "schema_version": "dream/g1-complete-active-twin/v1",
            "outcome": self.outcome,
            "error": self.error or None,
            "started_wall_time": self.started_wall,
            "finished_wall_time": time.time(),
            "motion_enabled_wall_time": self.motion_enabled_wall,
            "duration_requested_sec": self.args.duration_sec,
            "zero_motion": False,
            "navigation_mode": "real_autonomous_frontier_and_multiview_inspection",
            "map_session_id": self.semantic_dir.name,
            "operator_console_owns_estop_and_arm": True,
            "started_components": self.started_components,
            "full_stack_readiness": self.stack_readiness,
            "configuration": {
                name: str(path) for name, path in self.configuration.items()
            },
            "navigation_summary": navigation_summary,
            "navigation_active_bridge": read_json(
                self.navigation_dir / "active_bridge" / "summary.json"
            ),
            "semantic_mapping": {
                "output_dir": str(self.semantic_dir),
                "navigation_handoff": str(
                    self.semantic_dir / "navigation_handoff" / "live" / "latest.json"
                ),
                "scene_graph_dir": str(self.semantic_dir / "scene_graph"),
                "run_summary": read_json(self.semantic_dir / "run_summary.json"),
                "multiview_inspection_progress": read_json(
                    self.semantic_dir / "inspection_multiview_progress.json"
                ),
                "fine_inspection_status": read_json(
                    self.semantic_dir / "fine_grained_inspection_status.json"
                ),
            },
            "scene_object_twin": {
                "output_dir": str(self.twin_dir),
                "acceptance_report": read_json(
                    self.twin_dir / "acceptance_report.json"
                ),
            },
        }
        temporary = self.summary_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.summary_path)

    def run(self) -> int:
        try:
            self.run_preflight()
            self.start_navigation()
            self.wait_navigation_ready()
            self.start_semantic_mapping()
            self.start_support_surface_service()
            self.start_twin()
            self.start_fine_inspection()
            self.wait_full_stack_ready()
            self.enable_autonomous_dispatch()
            self.wait_operator_motion_enable()
            self.monitor()
            self.outcome = "completed"
            return 0
        except KeyboardInterrupt:
            self.outcome = "interrupted"
            self.error = "operator_interrupt"
            return 130
        except Exception as exc:
            self.outcome = "failed"
            self.error = str(exc)
            print(f"[complete-active] FAIL-CLOSED: {exc}", file=sys.stderr, flush=True)
            return 1
        finally:
            self._write_runtime_status(
                "shutdown", outcome=self.outcome, error=self.error or None
            )
            self.cleanup()
            self.write_summary()
            if self.output_owned:
                print(f"[complete-active] report: {self.summary_path}", flush=True)


def main() -> int:
    return CompleteActiveTwin(parse_args()).run()


if __name__ == "__main__":
    raise SystemExit(main())
