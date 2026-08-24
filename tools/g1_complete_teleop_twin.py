#!/usr/bin/env python3
"""Run live G1 mapping and object twins while locomotion stays manual.

This entry point replaces the navigation workstation with a read-only direct
G1 LiDAR/FAST-LIO source.  It creates frontier and multiview inspection
recommendations for the operator, but never publishes a navigation goal,
velocity command, auto-enable request, Token pose, or Unitree command.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from g1_complete_shadow_twin import (  # noqa: E402
    CompleteShadowTwin,
    CompleteStackError,
    read_json,
    start_managed_process,
    stop_process,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-sec", type=float, default=1800.0)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source-ready-timeout-sec", type=float, default=240.0)
    parser.add_argument("--full-stack-ready-timeout-sec", type=float, default=420.0)
    parser.add_argument("--source-shutdown-budget-sec", type=float, default=600.0)
    # Kept for the inherited configuration preflight API.  No navigation
    # process consumes either value in this launcher.
    parser.add_argument("--navigation-ready-timeout-sec", type=float, default=240.0)
    parser.add_argument("--navigation-shutdown-budget-sec", type=float, default=600.0)
    return parser.parse_args(argv)


def count_nvblox_mesh_updates(path: Path) -> int:
    """Count actual mesh payloads, excluding XPUB subscription events."""

    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return 0
    count = 0
    for line in lines:
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if str(payload.get("message_type") or "").startswith(
            ("INCREMENTAL", "FULL_SNAPSHOT")
        ):
            count += 1
    return count


class CompleteTeleopTwin(CompleteShadowTwin):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__(args)
        self.navigation_dir = self.output_dir / "teleop_sources"
        self.session_navigation_dir = self.output_dir / "session_navigation_branch"
        self.session_navigation: subprocess.Popen[Any] | None = None
        self.session_navigation_log: Any | None = None
        self.runtime_status_path = self.output_dir / "complete_runtime_status.json"
        self.stack_readiness: dict[str, Any] = {}

    def session_navigation_mode(self) -> str:
        mode = os.environ.get("G1_REVIEWED_SESSION_NAVIGATION_MODE", "").strip().lower()
        if not mode:
            mode = (
                "shadow"
                if os.environ.get("ENABLE_REVIEWED_SESSION_NAVIGATION_SHADOW", "0")
                == "1"
                else "off"
            )
        if mode not in {"off", "shadow", "live"}:
            raise CompleteStackError(
                "G1_REVIEWED_SESSION_NAVIGATION_MODE must be off, shadow, or live"
            )
        return mode

    def _write_runtime_status(self, phase: str, **fields: Any) -> None:
        if not self.output_owned:
            return
        payload = {
            "schema_version": "dream/g1-complete-teleop-runtime/v1",
            "phase": phase,
            "wall_time": time.time(),
            "orchestrator_pid": os.getpid(),
            "robot_motion_mode": (
                "official_navigation_host_high_level_api"
                if self.session_navigation_mode() == "live"
                else "external_manual_teleoperation"
            ),
            "motion_control_by_this_process": False,
            **fields,
        }
        temporary = self.runtime_status_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.runtime_status_path)

    def hold_relocalization_publishers(self) -> None:
        """Keep the verified transform and sensor publishers live for consumers.

        A fixed-map navigation process must never bootstrap from a successful but
        already-stopped relocalization run.  This loop refreshes a liveness lease
        while checking that both the source and semantic publisher remain alive.
        """

        assert self.navigation is not None and self.semantic is not None
        deadline = self.started_wall + float(self.args.duration_sec)
        while time.time() < deadline:
            source_rc = self.navigation.poll()
            semantic_rc = self.semantic.poll()
            if source_rc is not None:
                report = read_json(self.navigation_dir / "summary.json") or {}
                raise CompleteStackError(
                    f"teleop perception sources exited while relocalization was held "
                    f"(rc={source_rc}): {report.get('error')}"
                )
            if semantic_rc is not None:
                raise CompleteStackError(
                    f"semantic mapping exited while relocalization was held (rc={semantic_rc})"
                )
            self._write_runtime_status(
                "relocalization_holding",
                relocalization_verified=True,
                lease_valid_for_sec=3.0,
            )
            time.sleep(1.0)

    def run_preflight(self) -> None:
        if os.environ.get("FORMAL_ACCEPTANCE", "0") == "1" and os.environ.get(
            "ALLOW_UNVALIDATED_CAMERA_EXTRINSIC", "0"
        ) != "0":
            raise CompleteStackError(
                "formal flow forbids an unvalidated camera extrinsic"
            )
        if os.environ.get("MAP_REFERENCE_ALIGNMENT", "").strip():
            raise CompleteStackError(
                "teleop map-authoritative flow forbids MAP_REFERENCE_ALIGNMENT"
            )
        reviewed_incremental = os.environ.get("G1_REVIEWED_INCREMENTAL", "0") == "1"
        session_navigation_mode = self.session_navigation_mode()
        relocalization_only = os.environ.get("G1_RELOCALIZATION_ONLY", "0") == "1"
        session_local_fine_twin = os.environ.get(
            "G1_SESSION_LOCAL_FINE_TWIN", "0"
        )
        if session_local_fine_twin not in {"0", "1"}:
            raise CompleteStackError(
                "G1_SESSION_LOCAL_FINE_TWIN must be 0 or 1"
            )
        raw_full_pose_visual_yaw_correction = (
            session_local_fine_twin == "1"
            or os.environ.get("G1_RAW_FULL_POSE_VISUAL_YAW_CORRECTION", "0") == "1"
        )
        if session_local_fine_twin == "1":
            os.environ.setdefault("G1_FINE_TRIGGER_MODE", "startup_immediate")
            if os.environ["G1_FINE_TRIGGER_MODE"] != "startup_immediate":
                raise CompleteStackError(
                    "session-local fine twin requires startup-immediate fine inspection; "
                    "navigation arrival gating is forbidden"
                )
            os.environ.setdefault("ENABLE_GROUND_CONSISTENCY_GATE", "0")
            if os.environ["ENABLE_GROUND_CONSISTENCY_GATE"] != "0":
                raise CompleteStackError(
                    "session-local startup inspection faces the tabletop and "
                    "requires ENABLE_GROUND_CONSISTENCY_GATE=0; the dominant "
                    "table plane cannot be used as z=0 floor"
                )
            if reviewed_incremental:
                raise CompleteStackError(
                    "session-local fine twin forbids G1_REVIEWED_INCREMENTAL=1"
                )
            if os.environ.get("G1_FIXED_COARSE_BUNDLE", "").strip():
                raise CompleteStackError(
                    "session-local fine twin forbids G1_FIXED_COARSE_BUNDLE; "
                    "without relocalization the reviewed mesh has no valid transform"
                )
            if session_navigation_mode != "off":
                raise CompleteStackError(
                    "session-local fine twin requires session navigation mode off"
                )
            if relocalization_only:
                raise CompleteStackError(
                    "session-local fine twin is incompatible with relocalization-only mode"
                )
            if os.environ.get("ENABLE_FINE_INSPECTION", "1") != "1":
                raise CompleteStackError(
                    "session-local fine twin requires ENABLE_FINE_INSPECTION=1"
                )
        if relocalization_only:
            if not reviewed_incremental:
                raise CompleteStackError(
                    "G1_RELOCALIZATION_ONLY requires G1_REVIEWED_INCREMENTAL=1"
                )
            if session_navigation_mode != "off":
                raise CompleteStackError(
                    "G1_RELOCALIZATION_ONLY requires session navigation mode off"
                )
            if os.environ.get("ENABLE_FINE_INSPECTION", "0") != "0":
                raise CompleteStackError(
                    "G1_RELOCALIZATION_ONLY requires ENABLE_FINE_INSPECTION=0"
                )
        if session_navigation_mode != "off" and not reviewed_incremental:
            raise CompleteStackError(
                "reviewed session navigation requires G1_REVIEWED_INCREMENTAL=1"
            )
        if session_navigation_mode == "live":
            if os.environ.get("G1_REUSE_NAVIGATION_TERMINAL1", "0") != "1":
                raise CompleteStackError(
                    "live reviewed navigation must reuse an already-ready navigation terminal 1"
                )
            if os.environ.get("DREAM_NAVIGATION_LIVE_API_ACK") != (
                "OFFICIAL_HIGH_LEVEL_API_AND_PHYSICAL_ESTOP_READY"
            ):
                raise CompleteStackError(
                    "live reviewed navigation acknowledgement is missing"
                )
            dispatch_path = os.environ.get("DISPATCH_ENABLE_FILE", "").strip()
            if not dispatch_path:
                raise CompleteStackError(
                    "live reviewed navigation requires a session-specific DISPATCH_ENABLE_FILE"
                )
            if Path(dispatch_path).expanduser().exists():
                raise CompleteStackError(
                    "live navigation dispatch gate must be absent at startup"
                )
        # DREAM consumes the unmodified, full 6-DoF FAST-LIO pose.  Never use
        # the navigation bridge's global /lidar_odometry/pose_fixed topic here:
        # that bridge publishes a planar pose with a yaw convention correction.
        # If both sources share the global name, DDS legitimately interleaves
        # them and RGB-D/mesh consumers see an impossible ~pi pose flip.
        raw_teleop_pose_topic = os.environ.get(
            "G1_TELEOP_POSE_PUBLISH_TOPIC",
            "/dream/teleop/fast_lio_pose_full",
        )
        os.environ["G1_TELEOP_POSE_PUBLISH_TOPIC"] = raw_teleop_pose_topic
        if reviewed_incremental:
            # FAST-LIO is local to the current boot.  The semantic mapper is
            # the sole authority that publishes it in the reviewed map after
            # RGB-D relocalization is verified.  All twin consumers subscribe
            # only to that corrected topic.
            os.environ["RAW_MAP_POSE_TOPIC"] = raw_teleop_pose_topic
            os.environ["ALIGNED_MAP_POSE_TOPIC"] = (
                "/g1_reviewed/localization/pose_fixed"
            )
            os.environ["LIVE_MAP_POSE_TOPIC"] = os.environ[
                "ALIGNED_MAP_POSE_TOPIC"
            ]
            os.environ.setdefault("RGBD_SENDER_ODOM_TOPIC", "/dog_odom")
            os.environ.setdefault("POSE_TF_READY_ATTEMPTS", "840")
            os.environ.setdefault("GROUND_GATE_MAXIMUM_FRAMES", "1200")
            os.environ["LIVE_MAP_SESSION_SOURCE"] = (
                "reviewed_map_rgbd_relocalized_with_transient_fast_lio_navigation_session"
                if session_navigation_mode != "off"
                else "reviewed_map_rgbd_relocalized_map_T_base_with_lidar_crosscheck"
            )
        else:
            # Never share the generic navigation bridge output topic when a
            # DREAM run attaches to a terminal-1 source.
            # The navigation bridge publishes a planar, yaw+pi pose on
            # /lidar_odometry/pose_fixed, while this pipeline needs the full
            # raw FAST-LIO pose used by the calibrated RGB-D extrinsic.  Two
            # publishers on that name made downstream poses alternate by pi.
            os.environ["LIVE_MAP_POSE_TOPIC"] = raw_teleop_pose_topic
            os.environ["LIVE_MAP_SESSION_SOURCE"] = (
                "g1_session_local_fast_lio_no_reviewed_map_alignment"
                if session_local_fine_twin == "1"
                else "g1_teleop_faster_lio_full_pose_map_T_base_footprint_and_live_nvblox"
            )
        # The live navigation pose is map_T_dummy/base_footprint at the ground.
        # The pinned official G1 USD articulation root is pelvis.  Deployed TF
        # gives dummy_T_torso.z=0.844 m while the USD has
        # pelvis_T_torso.z=0.044 m, hence base_footprint_T_pelvis.z=0.800 m.
        os.environ["G1_ARTICULATION_ROOT_FRAME_ID"] = "pelvis"
        if raw_full_pose_visual_yaw_correction:
            # Current base/camera convention is opposite the imported official
            # USD's visual forward axis. Keep FAST-LIO and map data unchanged;
            # correct only base_footprint -> USD pelvis presentation.
            os.environ["G1_BASE_TO_ARTICULATION_ROOT_MATRIX"] = (
                "-1 0 0 0 0 -1 0 0 0 0 1 0.8 0 0 0 1"
            )
            os.environ["G1_ARTICULATION_FORWARD_AXIS_CORRECTION"] = (
                "yaw_180_deg_raw_full_pose_to_official_usd"
            )
        else:
            os.environ["G1_BASE_TO_ARTICULATION_ROOT_MATRIX"] = (
                "1 0 0 0 0 1 0 0 0 0 1 0.8 0 0 0 1"
            )
            os.environ.pop("G1_ARTICULATION_FORWARD_AXIS_CORRECTION", None)
        # A manual exploration may legitimately finish without observing a
        # table/can.  Runtime crashes and readiness/data gates still fail
        # closed, while the final object acceptance report remains available
        # as FAIL/NOT_OBSERVED instead of turning a healthy session into a
        # launcher failure.  Operators can set this to 1 for a target-required
        # collection run.
        os.environ.setdefault("REQUIRE_TWIN_ACCEPTANCE", "0")
        os.environ.setdefault(
            "ALLOW_EMPTY_OBJECT_STREAM",
            "1" if os.environ["REQUIRE_TWIN_ACCEPTANCE"] == "0" else "0",
        )
        # The operator-facing visualization for this workflow is the DREAM
        # semantic-map browser.  Keep the independent twin Rerun stream as an
        # RRD recording without spawning a second viewer on port 9876.
        os.environ["ENABLE_TWIN_RERUN_VIEWER"] = "0"
        os.environ["SEMANTIC_RERUN_VIEWER"] = "browser"
        os.environ.setdefault("SEMANTIC_RERUN_WEB_PORT", "9876")
        os.environ.setdefault("SEMANTIC_RERUN_GRPC_PORT", "9877")
        super().run_preflight()
        contract = read_json(self.output_dir / "live_map_session.json") or {}
        if contract.get("map_frame_id") != "map" or contract.get("base_frame_id") != "base_footprint":
            raise CompleteStackError(
                "teleop perception requires camera frames.base_frame=base_footprint "
                "and the complete, unprojected FAST-LIO map->base_footprint numeric pose"
            )
        self._write_runtime_status("configuration_preflight_passed")

    def start_session_navigation_shadow(self) -> None:
        mode = self.session_navigation_mode()
        if mode == "off":
            return
        environment = os.environ.copy()
        environment.update(
            {
                "G1_INCREMENTAL_RUN_DIR": str(self.semantic_dir),
                "G1_SESSION_NAVIGATION_OUTPUT_DIR": str(self.session_navigation_dir),
                "G1_SESSION_NAVIGATION_ID": self.semantic_dir.name,
                "DURATION_SEC": str(
                    self.args.duration_sec + self.args.source_shutdown_budget_sec
                ),
                "WATCH": "1",
            }
        )
        log_path = self.output_dir / f"session_navigation_{mode}.log"
        self.session_navigation_log = log_path.open("wb")
        launcher = (
            "run_g1_reviewed_session_navigation_live.sh"
            if mode == "live"
            else "run_g1_reviewed_session_navigation_shadow.sh"
        )
        self.session_navigation = start_managed_process(
            [
                "bash",
                str(ROOT / "tools" / launcher),
            ],
            cwd=ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=self.session_navigation_log,
            stderr=subprocess.STDOUT,
        )
        self.started_components.append(
            f"reviewed_fast_lio_session_navigation_{mode}"
        )
        startup_timeout = float(
            os.environ.get("G1_SESSION_NAVIGATION_STARTUP_TIMEOUT_SEC", "30")
        )
        deadline = time.monotonic() + max(30.0, startup_timeout)
        status_path = self.session_navigation_dir / "transport_summary.json"
        last_wait_signature = ""
        while time.monotonic() < deadline:
            if self.session_navigation.poll() is not None:
                raise CompleteStackError(
                    f"session navigation {mode} exited during startup; see "
                    + str(log_path)
                )
            status = read_json(status_path) or {}
            if status.get("phase") == "waiting_for_live_map_geometry":
                signature = json.dumps(
                    status.get("blocked_objects") or [],
                    ensure_ascii=False,
                    sort_keys=True,
                )
                if signature != last_wait_signature:
                    if mode == "live":
                        message = (
                            "[complete-teleop] 自动任务的导航地图覆盖尚不足；"
                            "保持派发关闭且不会要求人工遥操："
                        )
                    else:
                        message = (
                            "[complete-teleop] 导航地图覆盖尚不足；保持派发关闭。"
                            "人工遥操模式可扩图，系统将自动重算："
                        )
                    print(message + signature, flush=True)
                    last_wait_signature = signature
            if status.get("service_ready") is True:
                if mode == "live":
                    print(
                        "[complete-teleop] 官方高层导航接口已就绪并保持派发锁定："
                        f"任务对象 {os.environ.get('G1_INSPECTION_OBJECT_ORDER', 'table_1,table_2')}，"
                        f"table_1={os.environ.get('G1_TABLE_1_REQUIRED_VIEWS', '1')} 个视角；"
                        "未创建显式派发门前不会发送目标。",
                        flush=True,
                    )
                else:
                    print(
                        "[complete-teleop] 会话地图导航 SHADOW 支线已就绪："
                        f"目标按 {os.environ.get('G1_INSPECTION_OBJECT_ORDER', 'table_1,table_2')} 投影；"
                        "只记录 would-send，不发布 ROS/运动。",
                        flush=True,
                    )
                return
            time.sleep(0.25)
        raise CompleteStackError(f"session navigation {mode} readiness timeout")

    def start_navigation(self) -> None:
        """Start read-only localization/map sources; no navigation is started."""

        self._write_runtime_status("teleop_sources_starting")
        command = [
            "/usr/bin/python3",
            str(ROOT / "tools" / "g1_teleop_perception_sources.py"),
            "--output-dir",
            str(self.navigation_dir),
            "--semantic-dir",
            str(self.semantic_dir),
            "--duration-sec",
            str(self.args.duration_sec + self.args.source_shutdown_budget_sec),
            "--ready-timeout-sec",
            str(self.args.source_ready_timeout_sec),
            "--host-ip",
            os.environ["DREAM_HOST_IP"],
            "--g1-ip",
            os.environ.get("G1_IP", "192.168.0.240"),
            "--g1-ssh",
            os.environ.get("G1_SSH", "g1-dream"),
            "--pose-udp-port",
            os.environ.get("G1_TELEOP_POSE_UDP_PORT", "56033"),
            "--expected-map-frame-id",
            "map",
            "--expected-source-child-frame-id",
            "torso_link",
            "--expected-base-frame-id",
            "base_footprint",
            "--publish-topic",
            os.environ.get(
                "G1_TELEOP_POSE_PUBLISH_TOPIC",
                "/dream/teleop/fast_lio_pose_full",
            ),
        ]
        if os.environ.get("G1_REUSE_NAVIGATION_TERMINAL1", "0") == "1":
            command.extend(
                [
                    "--allow-navigation-terminal1-source",
                    "--map-source-profile",
                    "navigation_map_nav",
                    "--source-topic",
                    "/localization/odom_nav",
                    "--lidar-http-port",
                    os.environ.get("G1_MAP_NAV_HTTP_PORT", "8767"),
                ]
            )
            if os.environ.get("G1_ALLOW_MAPPING_SONIC_CONTROLLER", "0") == "1":
                command.append("--allow-mapping-sonic-controller")
        print(
            (
                "[complete-teleop] 复用导航终端 1 独占的 G1 LiDAR/FAST-LIO；"
                "DREAM 不重复启停容器。"
                if os.environ.get("G1_REUSE_NAVIGATION_TERMINAL1", "0") == "1"
                else "[complete-teleop] 启动 G1 只读 LiDAR/FAST-LIO 与实时 "
                "map_T_base；不连接导航主机。"
            ),
            flush=True,
        )
        self.navigation = start_managed_process(
            command, cwd=ROOT, env=os.environ.copy()
        )
        self.started_components.append("g1_read_only_lidar_and_map_pose")

    def wait_runtime_camera_config(self) -> Path:
        path = (
            self.twin_dir
            / "active_object"
            / "pose_tf"
            / "effective_camera_config.yaml"
        )
        deadline = time.monotonic() + min(
            180.0, self.args.full_stack_ready_timeout_sec
        )
        if os.environ.get("G1_SESSION_LOCAL_FINE_TWIN", "0") == "1":
            # This diagnostic mode deliberately faces a tabletop at startup,
            # so the dominant plane is not z=0 floor and runtime ground
            # refinement is disabled. An effective_camera_config.yaml is
            # therefore neither expected nor produced by the pose bridge.
            # Still require a timestamp-matched map_T_camera sample before the
            # semantic mapper consumes the configured field calibration.
            pose_stream = (
                self.twin_dir / "active_object" / "pose_tf" / "poses.jsonl"
            )
            while time.monotonic() < deadline:
                if pose_stream.is_file() and pose_stream.stat().st_size > 0:
                    original = Path(
                        self.configuration["ROBOT_CAMERA_CONFIG"]
                    ).expanduser().resolve()
                    self.configuration["ROBOT_CAMERA_CONFIG_INPUT"] = original
                    self.configuration["ROBOT_CAMERA_CONFIG"] = original
                    print(
                        "[complete-teleop] session-local 已收到时间匹配 "
                        "map_T_camera；直接使用现场 D435i 外参，不等待地面重标文件。",
                        flush=True,
                    )
                    return original
                if self.twin is not None and self.twin.poll() is not None:
                    raise CompleteStackError(
                        "scene/object twin exited before session-local camera pose "
                        f"readiness (rc={self.twin.poll()})"
                    )
                if self.navigation is not None and self.navigation.poll() is not None:
                    report = read_json(self.navigation_dir / "summary.json") or {}
                    raise CompleteStackError(
                        "teleop perception sources exited before session-local "
                        f"camera pose readiness (rc={self.navigation.poll()}): "
                        f"{report.get('error')}"
                    )
                time.sleep(0.25)
            raise CompleteStackError(
                "session-local timestamp-matched map_T_camera readiness timeout"
            )
        if os.environ.get("G1_REVIEWED_INCREMENTAL", "0") == "1":
            print(
                "[complete-teleop] 重定位已完成；请让头部相机短暂看到开阔地面，"
                "以统一校正语义建图、FoundationPose、nvblox 和 OmniGibson 外参。",
                flush=True,
            )
        else:
            print(
                "[complete-teleop] 正在用同步 RGB-D + map_T_base 完成启动地面门禁；"
                "通过后将自动打开 DREAM 建图 Rerun 浏览器。",
                flush=True,
            )
        while time.monotonic() < deadline:
            if path.is_file() and path.stat().st_size > 0:
                original = self.configuration["ROBOT_CAMERA_CONFIG"]
                self.configuration["ROBOT_CAMERA_CONFIG_INPUT"] = original
                self.configuration["ROBOT_CAMERA_CONFIG"] = path
                print(
                    "[complete-teleop] 本会话 RGB-D 地面外参已自动校正；"
                    "语义建图、FoundationPose 与 nvblox 使用同一有效外参。",
                    flush=True,
                )
                return path
            pose_report = read_json(
                self.twin_dir / "active_object" / "pose_tf" / "report.json"
            ) or {}
            ground_gate = pose_report.get("ground_consistency_gate") or {}
            if (
                isinstance(ground_gate, dict)
                and ground_gate.get("terminal_failure") is True
            ):
                raise CompleteStackError(
                    "RGB-D ground-consistency gate failed; "
                    "point the camera toward open floor (not a dominant wall/table plane) "
                    "and restart"
                )
            if self.twin is not None and self.twin.poll() is not None:
                raise CompleteStackError(
                    "scene/object twin exited before runtime camera calibration "
                    f"(rc={self.twin.poll()})"
                )
            if self.navigation is not None and self.navigation.poll() is not None:
                report = read_json(self.navigation_dir / "summary.json") or {}
                raise CompleteStackError(
                    "teleop perception sources exited before runtime camera "
                    f"calibration (rc={self.navigation.poll()}): "
                    f"{report.get('error')}"
                )
            time.sleep(0.25)
        raise CompleteStackError("runtime camera calibration readiness timeout")

    def wait_navigation_ready(self) -> dict[str, Any]:
        assert self.navigation is not None
        path = self.navigation_dir / "summary.json"
        deadline = time.monotonic() + self.args.source_ready_timeout_sec
        last_reasons: list[str] = []
        while time.monotonic() < deadline:
            returncode = self.navigation.poll()
            if returncode is not None:
                summary = read_json(path) or {}
                raise CompleteStackError(
                    f"teleop perception sources exited before readiness "
                    f"(rc={returncode}): {summary.get('error')}"
                )
            summary = read_json(path) or {}
            readiness = summary.get("readiness") or {}
            if isinstance(readiness, dict):
                last_reasons = list(readiness.get("reasons") or [])
                if (
                    readiness.get("ok") is True
                    and readiness.get("motion_publishers") == []
                    and readiness.get("autonomous_navigation_started") is False
                ):
                    print(
                        "[complete-teleop] LiDAR 图和动态 map_T_base 已就绪；"
                        "自主导航保持禁用。",
                        flush=True,
                    )
                    self._write_runtime_status(
                        "teleop_sources_ready", readiness=readiness
                    )
                    return summary
            time.sleep(0.5)
        raise CompleteStackError(
            "teleop source readiness timeout: " + ",".join(last_reasons)
        )

    def start_semantic_mapping(self) -> None:
        frozen_bundle = self.configuration.get("G1_FIXED_COARSE_BUNDLE")
        reviewed_incremental = os.environ.get("G1_REVIEWED_INCREMENTAL", "0") == "1"
        if frozen_bundle is not None and not reviewed_incremental:
            print(
                "[complete-teleop] 装载人工审核冻结语义图/关系图；"
                "不会继续粗粒度建图，也不会修改已提交版本。",
                flush=True,
            )
            super().start_semantic_mapping()
            return
        web_port = os.environ.get("SEMANTIC_RERUN_WEB_PORT", "9876")
        grpc_port = os.environ.get("SEMANTIC_RERUN_GRPC_PORT", "9877")
        encoded_connect_url = (
            "rerun%2Bhttp%3A%2F%2F127.0.0.1%3A"
            f"{grpc_port}%2Fproxy"
        )
        viewer_url = (
            f"http://127.0.0.1:{web_port}/?url={encoded_connect_url}"
        )
        if reviewed_incremental:
            pose_mode = os.environ.get(
                "G1_RESUME_POSE_MODE", "auto_relocalize"
            ).strip()
            if pose_mode == "manual_current_xyt":
                action = "审核地图标记位姿初始化（不执行在线重定位）"
            elif pose_mode == "surveyed_marker_verify":
                action = "审核地图标记位姿初始化与连续 RGB-D 一致性验证"
            else:
                action = "审核地图 RGB-D 全局重定位"
            print(
                f"[complete-teleop] 启动{action}、增量语义建图与浏览器 Rerun："
                f"{viewer_url}",
                flush=True,
            )
        else:
            if os.environ.get("G1_SESSION_LOCAL_FINE_TWIN", "0") == "1":
                print(
                    "[complete-teleop] 启动当前 FAST-LIO 会话局部语义图与浏览器 "
                    f"Rerun：{viewer_url}；不执行重定位，不装载旧审核 Mesh。",
                    flush=True,
                )
            else:
                print(
                    "[complete-teleop] 启动 DREAM 语义建图与浏览器 Rerun："
                    f"{viewer_url}",
                    flush=True,
                )
        super().start_semantic_mapping()

    def wait_reviewed_relocalization_ready(self) -> dict[str, Any]:
        if os.environ.get("G1_REVIEWED_INCREMENTAL", "0") != "1":
            return {}
        result_path = self.semantic_dir / "relocalization_result.json"
        aligned_path = self.semantic_dir / "aligned_pose_status.json"
        pose_mode = os.environ.get(
            "G1_RESUME_POSE_MODE", "auto_relocalize"
        ).strip()
        timeout = float(os.environ.get("RELOCALIZATION_READY_TIMEOUT_SEC", "420"))
        deadline = time.monotonic() + timeout
        last: dict[str, Any] = {}
        if pose_mode == "manual_current_xyt":
            wait_message = (
                "[complete-teleop] 正在以操作者确认的审核地图地面标记初始化 "
                "reviewed_map_T_odom；本轮不执行在线重定位。"
            )
        elif pose_mode == "surveyed_marker_verify":
            wait_message = (
                "[complete-teleop] 正在以审核地图地面标记为初值执行连续新 "
                "RGB-D 一致性验证。"
            )
        else:
            wait_message = (
                "[complete-teleop] 正在当前 RGB-D 视野中识别审核场景并估计 "
                "reviewed_map_T_odom。"
            )
        print(
            wait_message
            + " 提交前不会向 nvblox、FoundationPose 或 OmniGibson 发布 map_T_base。",
            flush=True,
        )
        while time.monotonic() < deadline:
            failure = self._process_exit_error()
            if failure:
                raise CompleteStackError(failure)
            result = read_json(result_path) or {}
            aligned = read_json(aligned_path) or {}
            last = {"relocalization": result, "aligned_pose": aligned}
            matrix = result.get("map_from_odom")
            planar_transform = False
            if isinstance(matrix, list) and len(matrix) == 4:
                try:
                    transform = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
                    planar_transform = bool(
                        np.isfinite(transform).all()
                        and abs(float(transform[2, 3])) <= 1.0e-3
                        and np.allclose(
                            transform[2, :3], [0.0, 0.0, 1.0], atol=1.0e-3
                        )
                        and np.allclose(
                            transform[:2, 2], [0.0, 0.0], atol=1.0e-3
                        )
                    )
                except (TypeError, ValueError):
                    planar_transform = False
            last["planar_map_from_odom_gate"] = planar_transform
            source = str(result.get("candidate_source") or "")
            crosscheck = result.get("lidar_occupancy_crosscheck") or {}
            verification_history = list(result.get("verify_history") or [])
            if pose_mode == "auto_relocalize":
                mode_gate = bool(
                    crosscheck.get("required") is True
                    and crosscheck.get("ok") is True
                )
                target_alignment = os.environ.get(
                    "RELOCALIZATION_TARGET_FROM_REVIEWED_ALIGNMENT", ""
                ).strip()
                if target_alignment:
                    alignment_path = Path(target_alignment).expanduser().resolve()
                    expected_digest = hashlib.sha256(
                        alignment_path.read_bytes()
                    ).hexdigest()
                    mode_gate = bool(
                        mode_gate
                        and crosscheck.get("target_frame") == "navigation_map"
                        and str(
                            crosscheck.get(
                                "target_from_reviewed_alignment_sha256"
                            )
                            or ""
                        )
                        == expected_digest
                    )
            elif pose_mode == "surveyed_marker_verify":
                mode_gate = bool(
                    source == "operator_surveyed_pose_rgbd_verified"
                    and crosscheck.get("required") is False
                    and int(result.get("verify_successes") or 0)
                    >= int(os.environ.get("RELOCALIZATION_VERIFY_FRAMES", "5"))
                    and len(verification_history)
                    >= int(os.environ.get("RELOCALIZATION_VERIFY_FRAMES", "5"))
                )
            elif pose_mode == "manual_current_xyt":
                mode_gate = bool(
                    source
                    == "operator_surveyed_pose_no_online_relocalization"
                    and crosscheck.get("required") is False
                    and int(result.get("verify_attempts") or 0) == 0
                )
            else:
                mode_gate = False
            last["pose_mode"] = pose_mode
            last["pose_mode_gate"] = mode_gate
            if (
                result.get("state") == "committed"
                and mode_gate
                and planar_transform
                and aligned.get("ready") is True
                and int(aligned.get("samples") or 0) >= 3
            ):
                self._write_runtime_status(
                    "reviewed_pose_committed", relocalization=last
                )
                if pose_mode == "manual_current_xyt":
                    message = (
                        "[complete-teleop] 已按操作者确认的审核地图地面标记初始化姿态；"
                        "本轮没有执行在线重定位。"
                    )
                elif pose_mode == "surveyed_marker_verify":
                    message = (
                        "[complete-teleop] 审核地图地面标记初值已通过连续新 RGB-D 验证。"
                    )
                else:
                    message = (
                        "[complete-teleop] RGB-D + 同帧 LiDAR 重定位已验证。"
                    )
                print(
                    message
                    + " reviewed map_T_base 已接管 nvblox、FoundationPose 与 OmniGibson。",
                    flush=True,
                )
                return last
            time.sleep(0.5)
        raise CompleteStackError(
            "reviewed-map pose initialization timeout: "
            + json.dumps(last, ensure_ascii=False)[-3000:]
        )

    def wait_lidar_relocalization_crosscheck(self) -> dict[str, Any]:
        if (
            os.environ.get("G1_REVIEWED_INCREMENTAL", "0") != "1"
            or os.environ.get("REQUIRE_LIDAR_RELOCALIZATION_VERIFY", "1") != "1"
        ):
            return {}
        path = self.semantic_dir / "lidar_nav_map_latest.json"
        timeout = float(os.environ.get("LIDAR_RELOCALIZATION_TIMEOUT_SEC", "420"))
        deadline = time.monotonic() + timeout
        last: dict[str, Any] = {}
        print(
            "\n[complete-teleop] 请用独立遥控器缓慢原地转动累计 ≥35°，"
            "或平移累计 ≥0.8 m；程序本身不发布运动指令。\n"
            "该动作只用于用实时 LiDAR/FAST-LIO 轨迹交叉确认 RGB-D 重定位，"
            "验证通过前不会启动可乐罐细检。",
            flush=True,
        )
        while time.monotonic() < deadline:
            failure = self._process_exit_error()
            if failure:
                raise CompleteStackError(failure)
            metadata = read_json(path) or {}
            alignment = metadata.get("semantic_alignment") or {}
            if isinstance(alignment, dict):
                last = alignment
                if alignment.get("valid") is True:
                    self._write_runtime_status(
                        "lidar_relocalization_crosscheck_passed",
                        lidar_semantic_alignment=alignment,
                    )
                    print(
                        "[complete-teleop] LiDAR/语义地图轨迹交叉验证通过；"
                        "允许生成审核桌面的增量多视角细检队列。",
                        flush=True,
                    )
                    return alignment
            time.sleep(0.5)
        raise CompleteStackError(
            "LiDAR relocalization cross-check timeout; slowly rotate >=35deg or "
            "translate >=0.8m while keeping manual control. Last state: "
            + json.dumps(last, ensure_ascii=False)[-3000:]
        )

    def _process_exit_error(self) -> str | None:
        components = (
            ("teleop perception sources", self.navigation),
            ("semantic mapping", self.semantic),
            ("reviewed session navigation", self.session_navigation),
            ("scene/object twin", self.twin),
            ("support surface", self.support_surface),
            ("fine inspection", self.fine_inspection),
        )
        failures: list[str] = []
        for name, process in components:
            if process is None or process.poll() is None:
                continue
            detail = f"{name} rc={process.poll()}"
            if name == "semantic mapping":
                semantic_summary = read_json(self.semantic_dir / "run_summary.json") or {}
                stopped_reason = str(semantic_summary.get("stopped_reason") or "").strip()
                if stopped_reason:
                    detail += f" stopped_reason={stopped_reason}"
            failures.append(detail)
        if failures:
            ground_gate = read_json(
                self.twin_dir / "active_object" / "pose_tf" / "report.json"
            ) or {}
            gate = ground_gate.get("ground_consistency_gate") or {}
            if isinstance(gate, dict) and gate.get("terminal_failure") is True:
                failures.append(
                    "upstream timestamped map_T_camera ground-consistency gate failed"
                )
            return "components exited during full-stack readiness: " + ", ".join(failures)
        return None

    def wait_full_stack_ready(self) -> dict[str, Any]:
        semantic_status_path = self.semantic_dir / "live_status.json"
        active_object = self.twin_dir / "active_object"
        fp_health_path = active_object / "foundationpose_health.json"
        control_start_path = active_object / "control_start.json"
        pose_stream_path = active_object / "pose_tf" / "poses.jsonl"
        mesh_updates_path = self.twin_dir / "nvblox" / "mesh_stream" / "updates.jsonl"
        omnigibson_runtime_path = (
            self.twin_dir
            / "active_object"
            / "twin"
            / "live"
            / "omnigibson"
            / "runtime_status.json"
        )
        fine_status_path = self.semantic_dir / "fine_grained_inspection_status.json"
        source_summary_path = self.navigation_dir / "summary.json"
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
            omnigibson_runtime = read_json(omnigibson_runtime_path) or {}
            source_summary = read_json(source_summary_path) or {}
            session_navigation_status = read_json(
                self.session_navigation_dir / "transport_summary.json"
            ) or {}
            lidar_metadata = read_json(
                self.semantic_dir / "lidar_nav_map_latest.json"
            ) or {}
            lidar_alignment = lidar_metadata.get("semantic_alignment") or {}
            lidar_crosscheck_ready = (
                os.environ.get("G1_REVIEWED_INCREMENTAL", "0") != "1"
                or os.environ.get("REQUIRE_LIDAR_RELOCALIZATION_VERIFY", "1") != "1"
                or (
                    isinstance(lidar_alignment, dict)
                    and lidar_alignment.get("valid") is True
                )
            )
            source_ready = (source_summary.get("readiness") or {}).get("ok") is True
            session_navigation_ready = (
                self.session_navigation_mode() == "off"
                or session_navigation_status.get("service_ready") is True
            )
            try:
                pose_samples = sum(1 for _ in pose_stream_path.open("rb"))
            except OSError:
                pose_samples = 0
            mesh_updates = count_nvblox_mesh_updates(mesh_updates_path)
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
                    "waiting_for_startup_support",
                    "waiting_for_scripted_target",
                }
            )
            floor_alignment_ready = (
                omnigibson_runtime.get(
                    "articulation_floor_alignment_verified"
                )
                is True
            )
            if (
                omnigibson_runtime.get(
                    "articulation_floor_alignment_verified"
                )
                is False
            ):
                raise CompleteStackError(
                    "OmniGibson G1 articulation penetrates the map floor: "
                    + json.dumps(omnigibson_runtime, ensure_ascii=False)
                )
            latest = {
                "teleop_sources": source_ready,
                "semantic_mapping": semantic_ready,
                "semantic_keyframes": int(
                    semantic_status.get("processed_keyframes") or 0
                ),
                "foundationpose": fp_ready,
                "rgbd_operation_stream": rgbd_ready,
                "timestamped_map_T_camera": pose_ready,
                "timestamped_pose_samples": pose_samples,
                "fine_inspection_worker": fine_ready,
                "omnigibson_articulation_floor_alignment": (
                    floor_alignment_ready
                ),
                "nvblox_mesh": mesh_updates >= 1,
                "nvblox_mesh_updates": mesh_updates,
                "lidar_relocalization_crosscheck": lidar_crosscheck_ready,
                "motion_publishers": [],
                "autonomous_navigation": self.session_navigation_mode() == "live",
                "session_navigation_mode": self.session_navigation_mode(),
                "session_navigation_ready": session_navigation_ready,
                "session_navigation_dispatch_ready": session_navigation_status.get(
                    "dispatch_ready"
                ),
            }
            if all(
                (
                    source_ready,
                    semantic_ready,
                    fp_ready,
                    rgbd_ready,
                    pose_ready,
                    fine_ready,
                    floor_alignment_ready,
                    mesh_updates >= 1,
                    lidar_crosscheck_ready,
                    session_navigation_ready,
                )
            ):
                self.stack_readiness = latest
                phase = (
                    "ready_for_official_navigation_dispatch"
                    if self.session_navigation_mode() == "live"
                    else "ready_for_manual_teleoperation"
                )
                self._write_runtime_status(phase, readiness=latest)
                if os.environ.get("G1_REVIEWED_INCREMENTAL", "0") == "1":
                    if self.session_navigation_mode() == "live":
                        print(
                            "\n[complete-teleop] 审核增量感知、数字孪生和官方导航接口已就绪。\n"
                            "任务顺序为 "
                            f"{os.environ.get('G1_INSPECTION_OBJECT_ORDER', 'table_1,table_2')}；"
                            f"table_1={os.environ.get('G1_TABLE_1_REQUIRED_VIEWS', '1')} 个视角，"
                            f"table_2={os.environ.get('G1_TABLE_2_REQUIRED_VIEWS', '1')} 个视角；"
                            "当前仍未放行派发。"
                            "请仅在导航终端 2/3/4、POSE、方向和急停门禁均通过后创建派发文件。\n"
                            "每次发现可乐罐后，系统会保持当前点，直到 mesh 注册且首个 "
                            "map_T_object 已发布，再推进下一点。",
                            flush=True,
                        )
                    else:
                        print(
                            "\n[complete-teleop] 审核场景增量细检全链已就绪。\n"
                            "Rerun 显示审核语义图、实时增量、关系图和人工 P100 建议；"
                            "OmniGibson 显示同步 G1、nvblox Mesh 与可乐罐 6D 位姿。\n"
                            "程序不发布运动指令；人工按配置的 table_1/table_2 视角队列到位，"
                            "看到 HOLD 释放后再移动。",
                            flush=True,
                        )
                elif self.configuration.get("G1_FIXED_COARSE_BUNDLE") is not None:
                    print(
                        "\n[complete-teleop] 冻结粗粒度场景已就绪。\n"
                        "语义图和关系图来自人工审核提交版本，运行期间保持只读；"
                        "本轮没有生成或下发新的细检点位。\n"
                        "RGB-D、nvblox Mesh 与数字孪生仍可实时更新，"
                        "但不会回写冻结粗粒度资产。",
                        flush=True,
                    )
                elif os.environ.get("G1_COARSE_REVIEW_ONLY", "0") == "1":
                    print(
                        "\n[complete-teleop] 粗粒度采集链已就绪：请开始人工遥操建图。\n"
                        "Rerun 显示三维语义图、LiDAR 图和粗粒度关系图；"
                        "本轮不执行细检、不生成 P100，也不会向 G1 下发目标或速度。",
                        flush=True,
                    )
                else:
                    print(
                        "\n[complete-teleop] 全链已就绪：请开始人工遥操建图。\n"
                        "Rerun 中 P10 是前沿建议，P100 是桌面多视角拍摄位；"
                        "程序只显示/记录建议，不会向 G1 下发目标或速度。\n"
                        "到达 P100 后保持静止，看到 HOLD 释放后再移动。",
                        flush=True,
                    )
                return latest
            time.sleep(0.5)
        raise CompleteStackError(
            "full teleop perception/twin readiness timeout: "
            + json.dumps(latest, ensure_ascii=False)
        )

    def monitor(self) -> None:
        assert self.navigation is not None and self.semantic is not None and self.twin is not None
        while True:
            source_rc = self.navigation.poll()
            semantic_rc = self.semantic.poll()
            twin_rc = self.twin.poll()
            support_rc = None if self.support_surface is None else self.support_surface.poll()
            fine_rc = None if self.fine_inspection is None else self.fine_inspection.poll()
            session_navigation_rc = (
                None
                if self.session_navigation is None
                else self.session_navigation.poll()
            )
            if source_rc is not None:
                report = read_json(self.navigation_dir / "summary.json") or {}
                raise CompleteStackError(
                    f"teleop perception sources exited while active (rc={source_rc}): "
                    f"{report.get('error')}"
                )
            if semantic_rc is not None:
                raise CompleteStackError(
                    f"semantic mapping exited while active (rc={semantic_rc})"
                )
            if twin_rc is not None:
                if twin_rc != 0:
                    raise CompleteStackError(
                        f"scene/object twin exited with rc={twin_rc}; see "
                        f"{self.output_dir / 'twin_launcher.log'}"
                    )
                return
            if support_rc is not None:
                raise CompleteStackError(
                    f"online support-surface service exited early (rc={support_rc})"
                )
            if fine_rc is not None:
                raise CompleteStackError(
                    f"fine-inspection worker exited early (rc={fine_rc})"
                )
            if session_navigation_rc is not None:
                raise CompleteStackError(
                    f"session-navigation {self.session_navigation_mode()} exited early "
                    f"(rc={session_navigation_rc})"
                )
            time.sleep(0.5)

    def cleanup(self) -> None:
        # Keep map_T_base and RGB-D producers alive while consumers flush their
        # final semantic map, multiview graph, and twin reports.
        stop_process(self.fine_inspection, timeout=120.0)
        stop_process(self.session_navigation, timeout=30.0)
        stop_process(self.semantic, timeout=120.0)
        stop_process(self.support_surface)
        stop_process(self.twin, timeout=120.0)
        if self.navigation is not None and self.navigation.poll() is None:
            stop_file = self.navigation_dir / "STOP_REQUESTED"
            try:
                stop_file.write_text("parent_cleanup\n", encoding="utf-8")
                self.navigation.wait(timeout=30.0)
            except (OSError, subprocess.TimeoutExpired):
                stop_process(
                    self.navigation,
                    timeout=max(60.0, self.args.source_shutdown_budget_sec),
                )
        for attribute in (
            "semantic_log",
            "twin_log",
            "support_surface_log",
            "fine_inspection_log",
            "session_navigation_log",
        ):
            handle = getattr(self, attribute)
            if handle is not None:
                handle.flush()
                handle.close()
                setattr(self, attribute, None)

    def write_summary(self) -> None:
        if not self.output_owned:
            return
        payload = {
            "schema_version": "dream/g1-complete-teleop-twin/v1",
            "outcome": self.outcome,
            "error": self.error or None,
            "started_wall_time": self.started_wall,
            "finished_wall_time": time.time(),
            "duration_requested_sec": self.args.duration_sec,
            "navigation_mode": "disabled_external_manual_teleoperation"
            if self.session_navigation_mode() != "live"
            else "official_navigation_host_high_level_api",
            "autonomous_navigation": self.session_navigation_mode() == "live",
            "motion_control_by_this_process": False,
            "motion_publishers": [],
            "map_pose_authority": (
                "current_fast_lio_session_local_no_reviewed_map_alignment"
                if os.environ.get("G1_SESSION_LOCAL_FINE_TWIN", "0") == "1"
                else "reviewed_map_operator_surveyed_pose_no_online_relocalization"
                if os.environ.get("G1_RESUME_POSE_MODE", "")
                == "manual_current_xyt"
                else "reviewed_map_operator_surveyed_pose_rgbd_verified"
                if os.environ.get("G1_RESUME_POSE_MODE", "")
                == "surveyed_marker_verify"
                else "reviewed_map_rgbd_relocalized_with_transient_fast_lio_navigation_session"
                if self.session_navigation_mode() != "off"
                else "reviewed_map_rgbd_relocalized_map_T_base_with_lidar_crosscheck"
                if os.environ.get("G1_REVIEWED_INCREMENTAL", "0") == "1"
                else "live_g1_faster_lio_full_pose_map_T_base_footprint"
            ),
            "sim_frame_contract": (
                "sim_equals_current_fast_lio_session_map"
                if os.environ.get("G1_SESSION_LOCAL_FINE_TWIN", "0") == "1"
                else "sim_equals_map"
            ),
            "coordinate_scope": (
                "current_fast_lio_session_only_no_reviewed_global_alignment"
                if os.environ.get("G1_SESSION_LOCAL_FINE_TWIN", "0") == "1"
                else "reviewed_or_live_map_contract"
            ),
            "articulation_forward_axis_correction": os.environ.get(
                "G1_ARTICULATION_FORWARD_AXIS_CORRECTION", "none"
            ),
            "runtime_ground_extrinsic_refinement": (
                "disabled_session_local_tabletop_view_uses_loaded_camera_extrinsic"
                if os.environ.get("G1_SESSION_LOCAL_FINE_TWIN", "0") == "1"
                and os.environ.get("ENABLE_GROUND_CONSISTENCY_GATE", "1") == "0"
                else "enabled"
            ),
            "reviewed_global_assets_loaded": bool(
                self.configuration.get("G1_FIXED_COARSE_BUNDLE")
            ),
            "map_session_id": self.semantic_dir.name,
            "started_components": self.started_components,
            "full_stack_readiness": self.stack_readiness,
            "configuration": {
                name: str(path) for name, path in self.configuration.items()
            },
            "teleop_sources": read_json(self.navigation_dir / "summary.json"),
            "semantic_mapping": {
                "output_dir": str(self.semantic_dir),
                "navigation_handoff_is_operator_advice_only": (
                    self.session_navigation_mode() != "live"
                ),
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
                "relocalization": read_json(
                    self.semantic_dir / "relocalization_result.json"
                ),
                "aligned_pose": read_json(
                    self.semantic_dir / "aligned_pose_status.json"
                ),
                "lidar_semantic_alignment": (
                    read_json(self.semantic_dir / "lidar_nav_map_latest.json")
                    or {}
                ).get("semantic_alignment"),
            },
            "session_navigation": {
                "mode": self.session_navigation_mode(),
                "enabled": self.session_navigation_mode() != "off",
                "output_dir": str(self.session_navigation_dir),
                "transport": read_json(
                    self.session_navigation_dir / "transport_summary.json"
                ),
                "contract": read_json(
                    self.session_navigation_dir
                    / "perception_navigation_contract.json"
                ),
                "queue": read_json(
                    self.session_navigation_dir
                    / "inspection_navigation_queue_latest.json"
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
            if os.environ.get("G1_RELOCALIZATION_ONLY", "0") == "1":
                self.start_semantic_mapping()
                self.wait_reviewed_relocalization_ready()
                print(
                    "[complete-teleop] 固定图重定位已通过；保持传感器和对齐位姿发布。"
                    "请另开终端运行导航-only，或 Ctrl+C 安全结束。",
                    flush=True,
                )
                self.hold_relocalization_publishers()
                self.outcome = "completed"
                return 0
            self.start_twin()
            if os.environ.get("G1_REVIEWED_INCREMENTAL", "0") == "1":
                self.start_semantic_mapping()
                self.wait_reviewed_relocalization_ready()
                self.start_session_navigation_shadow()
                self.wait_runtime_camera_config()
                self.wait_lidar_relocalization_crosscheck()
            else:
                self.wait_runtime_camera_config()
                self.start_semantic_mapping()
            self.start_support_surface_service()
            self.start_fine_inspection()
            self.wait_full_stack_ready()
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
            print(f"[complete-teleop] FAIL-CLOSED: {exc}", file=sys.stderr, flush=True)
            return 1
        finally:
            self._write_runtime_status(
                "shutdown", outcome=self.outcome, error=self.error or None
            )
            self.cleanup()
            self.write_summary()
            if self.output_owned:
                print(f"[complete-teleop] report: {self.summary_path}", flush=True)


def main() -> int:
    return CompleteTeleopTwin(parse_args()).run()


if __name__ == "__main__":
    raise SystemExit(main())
