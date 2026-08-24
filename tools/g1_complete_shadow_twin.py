#!/usr/bin/env python3
"""Run the complete live G1 perception/twin stack with shadow navigation.

The navigation side remains zero-motion: terminal 1 and terminal 2 run with
the operator interlock locked, while DREAM only records validated would-send
frontiers.  The companion stack runs real RGB-D, FoundationPose, nvblox,
OmniGibson, and Rerun after surveyed configuration passes strict preflight.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_CONFIG_ENV = (
    "ROBOT_CAMERA_CONFIG",
)


class CompleteStackError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-sec", type=float, default=1800.0)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--navigation-ready-timeout-sec", type=float, default=300.0)
    parser.add_argument("--navigation-shutdown-budget-sec", type=float, default=600.0)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    return value if isinstance(value, dict) else None


def validated_explicit_relocalization_lidar_map(
    environment: dict[str, str], frozen_bundle: Path
) -> dict[str, Any] | None:
    """Return an explicitly bound LiDAR map only after provenance checks.

    A reviewed coarse bundle intentionally keeps its RGB-D semantic occupancy
    map separate from the fixed navigation OccupancyGrid. The fixed-map
    relocalization entrypoint supplies that LiDAR map and the independently
    reviewed same-session alignment. Previously this information was
    overwritten by the semantic artifact, making the safe fixed-map path
    impossible to run.
    """
    acknowledgement = environment.get(
        "G1_EXPLICIT_FIXED_LIDAR_RELOCALIZATION_ACK", ""
    )
    if acknowledgement != "EXACT_MAP_AND_ALIGNMENT_HASHES_VERIFIED":
        return None

    names = (
        "RELOCALIZATION_REVIEWED_MAP_PGM",
        "RELOCALIZATION_REVIEWED_MAP_YAML",
        "RELOCALIZATION_TARGET_FROM_REVIEWED_ALIGNMENT",
    )
    missing = [name for name in names if not environment.get(name, "").strip()]
    if missing:
        raise CompleteStackError(
            "explicit fixed LiDAR relocalization is missing: "
            + ", ".join(missing)
        )
    pgm = Path(environment[names[0]]).expanduser().resolve()
    yaml_path = Path(environment[names[1]]).expanduser().resolve()
    alignment_path = Path(environment[names[2]]).expanduser().resolve()
    missing_files = [
        str(path) for path in (pgm, yaml_path, alignment_path) if not path.is_file()
    ]
    if missing_files:
        raise CompleteStackError(
            "explicit fixed LiDAR relocalization file missing: "
            + ", ".join(missing_files)
        )

    alignment = read_json(alignment_path) or {}
    required_true = (
        "same_session_frame_provenance_validated",
        "time_corrected_trajectory_crosscheck_passed",
        "dispatch_alignment_accepted",
    )
    if any(alignment.get(name) is not True for name in required_true):
        raise CompleteStackError(
            "explicit fixed LiDAR relocalization alignment is not accepted"
        )
    recorded_bundle = Path(
        str(alignment.get("reviewed_bundle") or "")
    ).expanduser().resolve()
    if recorded_bundle != frozen_bundle.resolve():
        raise CompleteStackError(
            "explicit fixed LiDAR relocalization bundle/alignment mismatch"
        )
    recorded_yaml = Path(
        str(alignment.get("navigation_map_yaml") or "")
    ).expanduser().resolve()
    recorded_pgm = Path(
        str(alignment.get("navigation_map_pgm") or "")
    ).expanduser().resolve()
    if recorded_yaml != yaml_path or recorded_pgm != pgm:
        raise CompleteStackError(
            "explicit fixed LiDAR relocalization map/alignment path mismatch"
        )

    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    expected_hashes = {
        yaml_path: str(alignment.get("navigation_map_yaml_sha256") or ""),
        pgm: str(alignment.get("navigation_map_sha256") or ""),
        frozen_bundle: str(alignment.get("reviewed_bundle_sha256") or ""),
    }
    for path, expected in expected_hashes.items():
        if len(expected) != 64 or digest(path) != expected:
            raise CompleteStackError(
                f"explicit fixed LiDAR relocalization hash mismatch: {path}"
            )
    transform = alignment.get("reviewed_map_T_navigation_map")
    if (
        not isinstance(transform, list)
        or len(transform) != 4
        or any(not isinstance(row, list) or len(row) != 4 for row in transform)
        or any(not math.isfinite(float(value)) for row in transform for value in row)
    ):
        raise CompleteStackError(
            "explicit fixed LiDAR relocalization alignment matrix is invalid"
        )
    return {
        "yaml": str(yaml_path),
        "pgm": str(pgm),
        "frame_id": str(alignment.get("navigation_frame_id") or "map"),
        "is_lidar_map": True,
        "purpose": "hash-bound operator-reviewed fixed LiDAR navigation map",
    }


def required_live_configuration(environment: dict[str, str]) -> dict[str, Path]:
    missing_names = [name for name in REQUIRED_CONFIG_ENV if not environment.get(name)]
    if missing_names:
        raise CompleteStackError(
            "missing required live configuration: " + ", ".join(missing_names)
        )
    result = {
        name: Path(environment[name]).expanduser().resolve()
        for name in REQUIRED_CONFIG_ENV
    }
    missing_files = [f"{name}={path}" for name, path in result.items() if not path.is_file()]
    if missing_files:
        raise CompleteStackError(
            "required live configuration file not found: " + ", ".join(missing_files)
        )
    if not environment.get("DREAM_HOST_IP"):
        raise CompleteStackError("DREAM_HOST_IP is required")
    target_config = environment.get("TARGET_CONFIG", "").strip()
    if target_config:
        target_path = Path(target_config).expanduser().resolve()
        if not target_path.is_file():
            raise CompleteStackError(
                f"required live configuration file not found: TARGET_CONFIG={target_path}"
            )
        validate_live_target_provenance(target_path)
        result["TARGET_CONFIG"] = target_path
    frozen_coarse = environment.get("G1_FIXED_COARSE_BUNDLE", "").strip()
    if frozen_coarse:
        frozen_path = Path(frozen_coarse).expanduser().resolve()
        if not frozen_path.is_file():
            raise CompleteStackError(
                f"required frozen coarse bundle not found: {frozen_path}"
            )
        verification = subprocess.run(
            [
                "/home/dream/miniforge3/envs/dream/bin/python",
                str(ROOT / "tools" / "verify_g1_frozen_coarse_bundle.py"),
                "--bundle",
                str(frozen_path),
            ],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if verification.returncode != 0:
            raise CompleteStackError(
                "frozen coarse bundle integrity verification failed: "
                + verification.stdout[-3000:]
            )
        result["G1_FIXED_COARSE_BUNDLE"] = frozen_path
    return result


def validate_live_target_provenance(target_config: Path) -> None:
    payload = json.loads(target_config.read_text(encoding="utf-8"))
    frame = payload.get("initialization_frame") if isinstance(payload, dict) else None
    if not isinstance(frame, dict):
        raise CompleteStackError("TARGET_CONFIG has no atomic initialization_frame")
    raw_header = Path(str(frame.get("relay_header_path") or "")).expanduser()
    header_path = raw_header if raw_header.is_absolute() else target_config.parent / raw_header
    header_path = header_path.resolve()
    if not header_path.is_file():
        raise CompleteStackError(
            f"TARGET_CONFIG live relay header is missing: {header_path}"
        )
    header = json.loads(header_path.read_text(encoding="utf-8"))
    if header.get("magic") != "G1RGBD_COMPRESSED_V1":
        raise CompleteStackError(
            "TARGET_CONFIG was not created from the real G1 compressed RGB-D relay"
        )
    if header.get("operation_stream_active") is not True:
        raise CompleteStackError(
            "TARGET_CONFIG was not captured from an active real operation stream"
        )
    topics = header.get("source_topics")
    if not isinstance(topics, dict) or not all(
        str(topics.get(name) or "") for name in ("rgb", "depth", "camera_info")
    ):
        raise CompleteStackError("TARGET_CONFIG relay header has no real source topics")


def stop_process(process: subprocess.Popen[Any] | None, timeout: float = 45.0) -> None:
    if process is None:
        return

    process_group = getattr(process, "_dream_process_group", None)

    def group_exists() -> bool:
        if process_group is None:
            return False
        try:
            os.killpg(process_group, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def send(sig: signal.Signals) -> None:
        try:
            if process_group is not None:
                os.killpg(process_group, sig)
            elif process.poll() is None:
                process.send_signal(sig)
        except ProcessLookupError:
            pass

    if process.poll() is not None:
        # A shell launcher can exit before one of its children.  The explicit
        # session ownership retained by start_managed_process still lets us
        # reap that abandoned subtree.
        if group_exists():
            send(signal.SIGTERM)
            time.sleep(0.1)
            if group_exists():
                send(signal.SIGKILL)
        return

    send(signal.SIGINT)
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        send(signal.SIGTERM)
        try:
            process.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            send(signal.SIGKILL)
            process.wait(timeout=5.0)

    # Normally the launcher waits for every child in its EXIT trap.  Keep a
    # final bounded group check for wrappers such as conda/OmniGibson that can
    # detach a descendant before the launcher itself exits.
    if process_group is not None and group_exists():
        deadline = time.monotonic() + 5.0
        while group_exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        if group_exists():
            send(signal.SIGTERM)
            time.sleep(0.5)
        if group_exists():
            send(signal.SIGKILL)


def start_managed_process(*args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
    """Start one stack component in an owned process group.

    The Linux parent-death signal closes the gap where the complete-stack
    orchestrator is terminated abruptly (for example, its terminal is killed)
    and therefore cannot reach its normal ``finally`` cleanup.  Direct child
    launchers receive SIGTERM and run their own bounded cleanup traps instead
    of leaving OmniGibson/nvblox/Rerun ports occupied.
    """

    expected_parent = os.getpid()
    inherited_preexec = kwargs.pop("preexec_fn", None)

    def child_setup() -> None:
        libc = ctypes.CDLL(None, use_errno=True)
        # Linux PR_SET_PDEATHSIG = 1.
        if libc.prctl(1, int(signal.SIGTERM), 0, 0, 0) != 0:
            os._exit(126)
        # Close the fork/prctl race if the parent disappeared before prctl.
        if os.getppid() != expected_parent:
            os._exit(125)
        if inherited_preexec is not None:
            inherited_preexec()

    kwargs["start_new_session"] = True
    kwargs["preexec_fn"] = child_setup
    process = subprocess.Popen(*args, **kwargs)
    process._dream_process_group = process.pid  # type: ignore[attr-defined]
    return process


class CompleteShadowTwin:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.output_dir = Path(args.output_dir).expanduser().resolve()
        self.navigation_dir = self.output_dir / "navigation"
        self.semantic_dir = self.output_dir / "semantic" / self.output_dir.name
        self.twin_dir = self.output_dir / "twin"
        self.summary_path = self.output_dir / "complete_stack_summary.json"
        self.started_wall = time.time()
        self.navigation: subprocess.Popen[Any] | None = None
        self.semantic: subprocess.Popen[Any] | None = None
        self.twin: subprocess.Popen[Any] | None = None
        self.support_surface: subprocess.Popen[Any] | None = None
        self.fine_inspection: subprocess.Popen[Any] | None = None
        self.semantic_log: Any | None = None
        self.twin_log: Any | None = None
        self.support_surface_log: Any | None = None
        self.fine_inspection_log: Any | None = None
        self.configuration: dict[str, Path] = {}
        self.outcome = "not_started"
        self.error = ""
        self.started_components: list[str] = []
        self.output_owned = False

    def run_preflight(self) -> None:
        self.configuration = required_live_configuration(os.environ)
        enable_fine = os.environ.get("ENABLE_FINE_INSPECTION", "1")
        if enable_fine not in {"0", "1"}:
            raise CompleteStackError("ENABLE_FINE_INSPECTION must be 0 or 1")
        if enable_fine == "1" and not os.environ.get("DASHSCOPE_API_KEY"):
            raise CompleteStackError(
                "DASHSCOPE_API_KEY is required when ENABLE_FINE_INSPECTION=1"
            )
        if self.args.duration_sec <= 0.0:
            raise CompleteStackError("duration-sec must be positive")
        if self.output_dir.exists():
            raise CompleteStackError(f"output directory already exists: {self.output_dir}")
        odom_port = int(os.environ.get("G1_ODOM_UDP_PORT", "56032"))
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            try:
                probe.bind(("0.0.0.0", odom_port))
            except OSError as exc:
                raise CompleteStackError(
                    f"G1 odometry UDP port {odom_port} is occupied: {exc}"
                ) from exc
        self.output_dir.mkdir(parents=True)
        self.output_owned = True
        base_frame_command = [
            "/home/dream/miniforge3/envs/dream/bin/python",
            "-c",
            (
                "import sys,yaml; value=yaml.safe_load(open(sys.argv[1],encoding='utf-8')) or {}; "
                "print((value.get('frames') or {}).get('base_frame') or 'base_footprint')"
            ),
            str(self.configuration["ROBOT_CAMERA_CONFIG"]),
        ]
        base_frame_result = subprocess.run(
            base_frame_command,
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if base_frame_result.returncode != 0 or not base_frame_result.stdout.strip():
            raise CompleteStackError(
                "failed to resolve camera-extrinsic base frame: "
                + base_frame_result.stderr[-1000:]
            )
        session_contract = self.output_dir / "live_map_session.json"
        session_command = [
            "/home/dream/miniforge3/envs/dream/bin/python",
            str(ROOT / "tools" / "create_g1_live_map_session.py"),
            "--output",
            str(session_contract),
            "--session-id",
            self.output_dir.name,
            "--base-frame",
            base_frame_result.stdout.strip(),
            "--maximum-rgb-pose-delta-ms",
            os.environ.get("MAXIMUM_RGB_NAV_POSE_DELTA_MS", "120"),
            "--navigation-pose-topic",
            os.environ.get("LIVE_MAP_POSE_TOPIC", "/lidar_odometry/pose_fixed"),
            "--source",
            os.environ.get(
                "LIVE_MAP_SESSION_SOURCE",
                "g1_navigation_domain50_and_live_nvblox",
            ),
        ]
        articulation_root_frame = os.environ.get(
            "G1_ARTICULATION_ROOT_FRAME_ID", base_frame_result.stdout.strip()
        ).strip()
        base_to_root_values = os.environ.get(
            "G1_BASE_TO_ARTICULATION_ROOT_MATRIX",
            "1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1",
        ).split()
        if len(base_to_root_values) != 16:
            raise CompleteStackError(
                "G1_BASE_TO_ARTICULATION_ROOT_MATRIX must contain 16 numbers"
            )
        session_command.extend(
            [
                "--articulation-root-frame",
                articulation_root_frame,
                "--base-to-articulation-root-matrix",
                *base_to_root_values,
            ]
        )
        completed_session = subprocess.run(
            session_command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if completed_session.returncode != 0:
            raise CompleteStackError(
                "failed to create live map-session contract: "
                + completed_session.stdout[-2000:]
            )
        self.configuration["LIVE_MAP_SESSION_CONTRACT"] = session_contract
        report = self.output_dir / "live_configuration_preflight.json"
        command = [
            "/home/dream/miniforge3/envs/dream/bin/python",
            str(ROOT / "tools" / "check_g1_mainline_readiness.py"),
            "--robot-camera-config",
            str(self.configuration["ROBOT_CAMERA_CONFIG"]),
            "--live-map-session-contract",
            str(self.configuration["LIVE_MAP_SESSION_CONTRACT"]),
            "--output",
            str(report),
            "--require-config-ready",
        ]
        if "TARGET_CONFIG" in self.configuration:
            command.extend(
                ["--target-config", str(self.configuration["TARGET_CONFIG"])]
            )
        else:
            command.append("--allow-deferred-target-bootstrap")
        if os.environ.get("ALLOW_UNVALIDATED_CAMERA_EXTRINSIC", "0") == "1":
            command.append("--allow-unvalidated-camera-extrinsic")
        support_mode = os.environ.get("SUPPORT_SURFACE_MODE", "vision").strip()
        if support_mode not in {"vision", "surveyed"}:
            raise CompleteStackError("SUPPORT_SURFACE_MODE must be vision or surveyed")
        support_surface = os.environ.get("DEPTH_RECOVERY_SUPPORT_SURFACE", "").strip()
        if support_mode == "surveyed":
            if not support_surface:
                raise CompleteStackError(
                    "surveyed support mode requires DEPTH_RECOVERY_SUPPORT_SURFACE"
                )
            support_path = Path(support_surface).expanduser().resolve()
            if not support_path.is_file():
                raise CompleteStackError(
                    f"DEPTH_RECOVERY_SUPPORT_SURFACE does not exist: {support_path}"
                )
            self.configuration["DEPTH_RECOVERY_SUPPORT_SURFACE"] = support_path
            command.extend(["--depth-recovery-support-surface", str(support_path)])
        else:
            self.configuration["DEPTH_RECOVERY_SUPPORT_SURFACE"] = (
                self.output_dir / "live_table_support.json"
            )
        with (self.output_dir / "live_configuration_preflight.log").open("w") as log:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if completed.returncode != 0:
            payload = read_json(report) or {}
            blockers = []
            required_live_checks = set(
                payload.get("configuration_required_checks") or []
            )
            for section_name in ("offline_checks", "live_only_checks"):
                section = payload.get(section_name, {})
                if not isinstance(section, dict):
                    continue
                for name, value in section.items():
                    if (
                        section_name == "live_only_checks"
                        and name not in required_live_checks
                    ):
                        continue
                    if isinstance(value, dict) and value.get("ok") is False:
                        blockers.append(f"{name}: {value.get('blocker') or value.get('detail')}")
            raise CompleteStackError(
                "live configuration preflight failed: " + "; ".join(blockers)
            )

    def start_navigation(self) -> None:
        environment = os.environ.copy()
        environment["OUTPUT_DIR"] = str(self.navigation_dir)
        environment["HANDOFF_MANIFEST"] = str(
            self.semantic_dir / "navigation_handoff" / "live" / "latest.json"
        )
        environment["MAP_SESSION_ID"] = self.semantic_dir.name
        environment["DURATION_SEC"] = str(
            self.args.duration_sec + self.args.navigation_shutdown_budget_sec
        )
        command = ["bash", str(ROOT / "tools" / "run_g1_navigation_two_host_shadow.sh")]
        print("[complete-stack] 启动 LiDAR/二维图/导航终端及零运动前沿影子链。", flush=True)
        self.navigation = start_managed_process(command, cwd=ROOT, env=environment)
        self.started_components.append("navigation_two_host_shadow")

    def wait_navigation_ready(self) -> dict[str, Any]:
        assert self.navigation is not None
        path = self.navigation_dir / "shadow" / "summary.json"
        deadline = time.monotonic() + self.args.navigation_ready_timeout_sec
        last_reasons: list[str] = []
        while time.monotonic() < deadline:
            returncode = self.navigation.poll()
            if returncode is not None:
                report = read_json(self.navigation_dir / "orchestrator_summary.json") or {}
                raise CompleteStackError(
                    f"navigation stack exited before readiness (rc={returncode}): "
                    f"{report.get('error')}"
                )
            summary = read_json(path)
            if summary is not None:
                readiness = summary.get("readiness", {})
                if isinstance(readiness, dict):
                    last_reasons = list(readiness.get("reasons") or [])
                    if (
                        readiness.get("ok") is True
                        and readiness.get("emergency_stop") is True
                        and readiness.get("auto_enable") is False
                        and int(readiness.get("nonzero_cmd_vel_while_locked_count") or 0) == 0
                    ):
                        print(
                            "[complete-stack] 导航影子就绪：急停=true、auto-enable=false。",
                            flush=True,
                        )
                        return summary
            time.sleep(0.5)
        raise CompleteStackError(
            "navigation readiness timeout: " + ",".join(last_reasons)
        )

    def start_twin(self) -> None:
        environment = os.environ.copy()
        environment.update(
            {
                "OUT": str(self.twin_dir),
                "DURATION_SEC": str(self.args.duration_sec),
                "RERUN_DURATION_SEC": str(self.args.duration_sec),
                "OPERATION_TIMEOUT_SEC": str(self.args.duration_sec + 300.0),
                "FORMAL_ACCEPTANCE": environment.get("FORMAL_ACCEPTANCE", "0"),
                "RECORD_SCREEN": environment.get("RECORD_SCREEN", "0"),
                # The live nvblox mesh owns the observed round table geometry.
                # Do not overlay the legacy rectangular breakfast-table proxy.
                "ADD_TABLE": environment.get("ADD_TABLE", "0"),
                "ROS_DOMAIN_ID": "50",
                "ROS_LOCALHOST_ONLY": "0",
                # Keep the mode selected by the top-level launcher.  Teleop
                # uses CycloneDDS for verified host-network container image
                # delivery; navigation/shadow launchers retain FastDDS by
                # leaving their inherited/default value unchanged.
                "RMW_IMPLEMENTATION": environment.get(
                    "RMW_IMPLEMENTATION", "rmw_fastrtps_cpp"
                ),
                "G1_ODOM_UDP_PORT": environment.get(
                    "G1_ODOM_UDP_PORT", "56032"
                ),
                "LIVE_MAP_SESSION_CONTRACT": str(
                    self.configuration["LIVE_MAP_SESSION_CONTRACT"]
                ),
                "SIM_MAP_CALIBRATION": str(
                    self.configuration["LIVE_MAP_SESSION_CONTRACT"]
                ),
                "SUPPORT_SURFACE_MODE": environment.get(
                    "SUPPORT_SURFACE_MODE", "vision"
                ),
                "FOUNDATIONPOSE_DYNAMIC_TARGET_DIR": str(
                    self.semantic_dir / "foundationpose_target_updates"
                ),
                "FOUNDATIONPOSE_MAXIMUM_DYNAMIC_TARGETS": environment.get(
                    "FOUNDATIONPOSE_MAXIMUM_DYNAMIC_TARGETS", "32"
                ),
                "FOUNDATIONPOSE_MAXIMUM_TARGETS_PER_FRAME": environment.get(
                    "FOUNDATIONPOSE_MAXIMUM_TARGETS_PER_FRAME", "3"
                ),
                "OBJECT_POOL_SIZE": environment.get("OBJECT_POOL_SIZE", "32"),
                "MIN_OBJECT_HZ": environment.get("MIN_OBJECT_HZ", "1"),
                # This workflow inspects and twins objects; it does not perform
                # the separate grasp/carry/release acceptance scenario.
                "REQUIRE_MANIPULATION_ACCEPTANCE": "0",
            }
        )
        if "DEPTH_RECOVERY_SUPPORT_SURFACE" in self.configuration:
            environment["DEPTH_RECOVERY_SUPPORT_SURFACE"] = str(
                self.configuration["DEPTH_RECOVERY_SUPPORT_SURFACE"]
            )
        else:
            environment.pop("DEPTH_RECOVERY_SUPPORT_SURFACE", None)
        frozen_bundle = self.configuration.get("G1_FIXED_COARSE_BUNDLE")
        if frozen_bundle is not None:
            bundle = read_json(frozen_bundle) or {}
            mesh_artifact = (bundle.get("artifacts") or {}).get(
                "reviewed_nvblox_mesh"
            ) or {}
            reviewed_mesh = Path(
                str(mesh_artifact.get("path") or "")
            ).expanduser().resolve()
            if reviewed_mesh.is_file():
                environment["REVIEWED_MAP_MESH"] = str(reviewed_mesh)
            scene_objects_artifact = (bundle.get("artifacts") or {}).get(
                "scene_objects_json"
            ) or {}
            reviewed_scene_objects = Path(
                str(scene_objects_artifact.get("path") or "")
            ).expanduser().resolve()
            if reviewed_scene_objects.is_file():
                environment["REVIEWED_SCENE_OBJECTS"] = str(
                    reviewed_scene_objects
                )
        log_path = self.output_dir / "twin_launcher.log"
        self.twin_log = log_path.open("wb")
        command = ["bash", str(ROOT / "tools" / "run_g1_full_twin_p4_p7.sh")]
        print(
            "[complete-stack] 启动 RGB-D、FoundationPose、nvblox、OmniGibson/Rerun。",
            flush=True,
        )
        self.twin = start_managed_process(
            command,
            cwd=ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=self.twin_log,
            stderr=subprocess.STDOUT,
        )
        self.started_components.append("live_scene_and_object_twin")

    def start_semantic_mapping(self) -> None:
        environment = os.environ.copy()
        environment.update(
            {
                "OUT": str(self.semantic_dir),
                "ROBOT_CAMERA_CONFIG": str(
                    self.configuration["ROBOT_CAMERA_CONFIG"]
                ),
                "LIVE_MAP_SESSION_CONTRACT": str(
                    self.configuration["LIVE_MAP_SESSION_CONTRACT"]
                ),
                "ROS_DOMAIN_ID": "50",
                "ROS_LOCALHOST_ONLY": "0",
                "RMW_IMPLEMENTATION": environment.get(
                    "RMW_IMPLEMENTATION", "rmw_fastrtps_cpp"
                ),
            }
        )
        log_path = self.output_dir / "semantic_mapping_launcher.log"
        self.semantic_log = log_path.open("wb")
        frozen_bundle = self.configuration.get("G1_FIXED_COARSE_BUNDLE")
        reviewed_incremental = (
            frozen_bundle is not None
            and environment.get("G1_REVIEWED_INCREMENTAL", "0") == "1"
        )
        if reviewed_incremental:
            bundle = read_json(frozen_bundle) or {}
            artifacts = bundle.get("artifacts") or {}
            semantic_artifact = artifacts.get("semantic_map") or {}
            graph_artifact = artifacts.get("scene_graph_json") or {}
            resume_map = Path(str(semantic_artifact.get("path") or "")).expanduser().resolve()
            fixed_graph_dir = Path(str(graph_artifact.get("path") or "")).expanduser().resolve().parent
            source_run_dir = Path(str(bundle.get("source_run_dir") or "")).expanduser().resolve()
            semantic_context_candidates = sorted(
                (source_run_dir / "semantic").glob("*/rgb_latest.png")
            )
            resume_review_context_dir = (
                semantic_context_candidates[-1].parent
                if semantic_context_candidates
                else source_run_dir / "semantic"
            )
            if not resume_map.is_file() or not (fixed_graph_dir / "scene_objects.json").is_file():
                raise CompleteStackError(
                    "reviewed incremental bundle is missing semantic map or scene graph"
                )
            # Prefer a transform from this exact still-running FAST-LIO
            # session when a previous invocation already observed a more
            # distinctive view.  Selection is read-only and independently
            # checks old/current LiDAR-map continuity plus overlap with the
            # frozen reviewed occupancy map.  The semantic mapper then still
            # verifies it against fresh RGB-D before publishing map_T_base.
            prior_path = self.semantic_dir / "relocalization_prior.json"
            reviewed_map = bundle.get("reviewed_semantic_occupancy_map") or {}
            explicit_lidar_map = validated_explicit_relocalization_lidar_map(
                environment, frozen_bundle
            )
            if explicit_lidar_map is not None:
                reviewed_map = explicit_lidar_map
            resume_pose_mode = environment.get(
                "G1_RESUME_POSE_MODE", "auto_relocalize"
            ).strip()
            allowed_pose_modes = {
                "auto_relocalize",
                "surveyed_marker_verify",
                "manual_current_xyt",
            }
            if resume_pose_mode not in allowed_pose_modes:
                raise CompleteStackError(
                    "reviewed incremental mode must use one of "
                    + ",".join(sorted(allowed_pose_modes))
                )
            if resume_pose_mode in {
                "surveyed_marker_verify",
                "manual_current_xyt",
            }:
                if environment.get("G1_SURVEYED_REVIEWED_POSE_ACK", "") != (
                    "ROBOT_BASE_IS_AT_DECLARED_REVIEWED_MAP_XYT"
                ):
                    raise CompleteStackError(
                        f"{resume_pose_mode} requires "
                        "G1_SURVEYED_REVIEWED_POSE_ACK="
                        "ROBOT_BASE_IS_AT_DECLARED_REVIEWED_MAP_XYT"
                    )
                if not environment.get("G1_RESUME_CURRENT_MAP_XYT", "").strip():
                    raise CompleteStackError(
                        f"{resume_pose_mode} requires "
                        "G1_RESUME_CURRENT_MAP_XYT=x,y,yaw_deg"
                    )
            if resume_pose_mode == "auto_relocalize" and reviewed_map.get(
                "is_lidar_map"
            ) is not True:
                raise CompleteStackError(
                    "automatic blind relocalization requires a reviewed-frame "
                    "LiDAR occupancy reference; this bundle only contains an "
                    "RGB-D semantic occupancy map (is_lidar_map=false). Use "
                    "surveyed_marker_verify for localization testing or provide "
                    "a same-frame LiDAR reference map."
                )
            if resume_pose_mode == "auto_relocalize":
                environment.update({
                    "RELOCALIZATION_LIDAR_MAP_PGM": str(
                        self.semantic_dir / "lidar_nav_map_latest.pgm"
                    ),
                    "RELOCALIZATION_LIDAR_MAP_YAML": str(
                        self.semantic_dir / "lidar_nav_map_latest.yaml"
                    ),
                    "RELOCALIZATION_REVIEWED_MAP_PGM": str(
                        Path(str(reviewed_map.get("pgm") or "")).expanduser()
                    ),
                    "RELOCALIZATION_REVIEWED_MAP_YAML": str(
                        Path(str(reviewed_map.get("yaml") or "")).expanduser()
                    ),
                })
            else:
                for name in (
                    "RELOCALIZATION_LIDAR_MAP_PGM",
                    "RELOCALIZATION_LIDAR_MAP_YAML",
                    "RELOCALIZATION_REVIEWED_MAP_PGM",
                    "RELOCALIZATION_REVIEWED_MAP_YAML",
                    "RELOCALIZATION_PRIOR_FILE",
                ):
                    environment.pop(name, None)
            prior_command = [
                "/home/dream/miniforge3/envs/dream/bin/python",
                str(ROOT / "tools/select_g1_relocalization_prior.py"),
                "--current-lidar-pgm",
                str(self.semantic_dir / "lidar_nav_map_latest.pgm"),
                "--current-lidar-yaml",
                str(self.semantic_dir / "lidar_nav_map_latest.yaml"),
                "--current-lidar-json",
                str(self.semantic_dir / "lidar_nav_map_latest.json"),
                "--reviewed-map-pgm",
                str(Path(str(reviewed_map.get("pgm") or "")).expanduser()),
                "--reviewed-map-yaml",
                str(Path(str(reviewed_map.get("yaml") or "")).expanduser()),
                "--search-root",
                str(ROOT / "debug"),
                "--output",
                str(prior_path),
            ]
            if environment.get("G1_STATIONARY_RESET_ACK", "") == (
                "ROBOT_HAS_NOT_MOVED_SINCE_FAST_LIO_SESSION_RESET"
            ):
                prior_command.append("--allow-stationary-session-reset-bridge")
            if (
                resume_pose_mode == "auto_relocalize"
                and environment.get("RELOCALIZATION_REUSE_SAME_SESSION_PRIOR", "1") == "1"
            ):
                prior_result = subprocess.run(
                    prior_command,
                    cwd=ROOT,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                (self.semantic_dir / "relocalization_prior_selection.log").write_text(
                    prior_result.stdout or "", encoding="utf-8"
                )
                prior = read_json(prior_path) or {}
                if prior_result.returncode != 0:
                    raise CompleteStackError(
                        "same-session relocalization prior selection failed: "
                        + str(prior_result.stdout or "")[-2000:]
                    )
                if prior.get("ok") is True:
                    environment["RELOCALIZATION_PRIOR_FILE"] = str(prior_path)
                    if prior.get("state") == (
                        "validated_stationary_session_reset_bridge_prior"
                    ):
                        print(
                            "[complete-stack] 已用操作者确认的静止 FAST-LIO 重置"
                            "建立跨会话 LiDAR 桥；仍将用连续新 RGB-D 验证后才发布 map_T_base。",
                            flush=True,
                        )
                    else:
                        print(
                            "[complete-stack] 已找到同一 FAST-LIO 会话的 LiDAR 交叉验证重定位；"
                            "将先用新 RGB-D 再验证，禁止沿用不一致的姿态跳变。",
                            flush=True,
                        )
            environment.update(
                {
                    "G1_RESUME_MAP": str(resume_map),
                    "G1_RESUME_POSE_MODE": resume_pose_mode,
                    "G1_FIXED_SCENE_GRAPH_DIR": str(fixed_graph_dir),
                    "G1_RESUME_REVIEW_CONTEXT_DIR": str(resume_review_context_dir),
                    "SCENE_GRAPH_OUTPUT_DIR": str(self.semantic_dir / "scene_graph"),
                    "RAW_MAP_POSE_TOPIC": environment.get(
                        "RAW_MAP_POSE_TOPIC", "/lidar_odometry/pose_fixed"
                    ),
                    "ALIGNED_MAP_POSE_TOPIC": environment.get(
                        "ALIGNED_MAP_POSE_TOPIC",
                        "/g1_reviewed/localization/pose_fixed",
                    ),
                    "RUNTIME_CAMERA_CONFIG": str(
                        self.twin_dir
                        / "active_object"
                        / "pose_tf"
                        / "effective_camera_config.yaml"
                    ),
                }
            )
            command = [
                "bash",
                str(ROOT / "tools" / "run_g1_semantic_mapping_from_operation.sh"),
            ]
            if resume_pose_mode == "manual_current_xyt":
                pose_action = (
                    "使用操作者确认的地面标记初始化 reviewed_map_T_odom；"
                    "不执行在线重定位"
                )
            elif resume_pose_mode == "surveyed_marker_verify":
                pose_action = (
                    "使用审核地图地面标记初始化 reviewed_map_T_odom，"
                    "并执行连续 RGB-D 一致性验证"
                )
            else:
                pose_action = "启动 RGB-D 全局重定位"
            print(
                "[complete-stack] 装载人工审核语义图/关系图并" + pose_action + "；"
                "审核粗图保持只读，成功后只做增量语义与细粒度更新。",
                flush=True,
            )
        elif frozen_bundle is not None:
            command = [
                "/home/dream/miniforge3/envs/dream/bin/python",
                str(ROOT / "tools" / "run_g1_frozen_coarse_provider.py"),
                "--bundle",
                str(frozen_bundle),
                "--output-dir",
                str(self.semantic_dir),
                "--duration-sec",
                str(self.args.duration_sec),
            ]
            print(
                "[complete-stack] 使用人工审核冻结语义图/关系图；"
                "在线粗粒度建图与关系图重建均不启动。",
                flush=True,
            )
        else:
            command = [
                "bash",
                str(ROOT / "tools" / "run_g1_semantic_mapping_from_operation.sh"),
            ]
            print(
                "[complete-stack] 启动语义体素、粗粒度 scene graph 和 DREAM 导航队列。",
                flush=True,
            )
        self.semantic = start_managed_process(
            command,
            cwd=ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=self.semantic_log,
            stderr=subprocess.STDOUT,
        )
        self.started_components.append(
            "reviewed_coarse_rgbd_relocalization_and_incremental_mapping"
            if reviewed_incremental
            else (
                "frozen_reviewed_coarse_scene_provider"
                if frozen_bundle is not None
                else "live_semantic_mapping_and_scene_graph"
            )
        )

    def start_support_surface_service(self) -> None:
        if os.environ.get("SUPPORT_SURFACE_MODE", "vision") != "vision":
            return
        log_path = self.output_dir / "support_surface_service.log"
        self.support_surface_log = log_path.open("wb")
        command = [
            "/home/dream/miniforge3/envs/dream/bin/python",
            str(ROOT / "tools" / "run_g1_visual_support_surface_service.py"),
            "--scene-graph-root",
            str(self.semantic_dir / "scene_graph"),
            "--output",
            str(self.configuration["DEPTH_RECOVERY_SUPPORT_SURFACE"]),
            "--shape",
            os.environ.get("ONLINE_TABLE_FOOTPRINT_SHAPE", "circle"),
            "--duration-sec",
            str(self.args.duration_sec + 300.0),
        ]
        self.support_surface = start_managed_process(
            command,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=self.support_surface_log,
            stderr=subprocess.STDOUT,
        )
        self.started_components.append("online_visual_support_surface")

    def start_fine_inspection(self) -> None:
        if os.environ.get("ENABLE_FINE_INSPECTION", "1") != "1":
            return
        environment = os.environ.copy()
        environment.update(
            {
                "OUT": str(self.semantic_dir),
                "REL": str(self.semantic_dir / "scene_graph"),
                "G1_ROBOT_IP": environment.get("G1_IP", "192.168.0.240"),
                "G1_ROBOT_CONFIG": str(
                    self.configuration["ROBOT_CAMERA_CONFIG"]
                ),
                "G1_RELAY_FRAME_DIR": str(
                    self.twin_dir / "active_object" / "rgbd_frames"
                ),
                "G1_CAPTURE_CONTROL_PORT": environment.get(
                    "RGBD_CONTROL_PORT", "56121"
                ),
                "G1_ALLOWED_PARENT_CLASSES": "table",
                "G1_FINE_CLASS_FILE": str(
                    ROOT / "configs" / "scene_graph" / "g1_coke_can_fine_classes.txt"
                ),
                "G1_FINE_KEEP_CLASSES": (
                    "cola bottle,cola can,coke can,coca cola can,drink can,can"
                ),
                "FOUNDATIONPOSE_DYNAMIC_TARGET_DIR": str(
                    self.semantic_dir / "foundationpose_target_updates"
                ),
                "FOUNDATIONPOSE_HEALTH_ENDPOINT": environment.get(
                    "FOUNDATIONPOSE_HEALTH_ENDPOINT", "tcp://127.0.0.1:56128"
                ),
                "FOUNDATIONPOSE_REQUIRE_INITIAL_STATE": "1",
            }
        )
        log_path = self.output_dir / "fine_inspection_launcher.log"
        self.fine_inspection_log = log_path.open("wb")
        self.fine_inspection = start_managed_process(
            ["bash", str(ROOT / "tools" / "run_g1_fine_inspection_demo.sh")],
            cwd=ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=self.fine_inspection_log,
            stderr=subprocess.STDOUT,
        )
        self.started_components.append("continuous_multiview_coke_can_inspection")

    def monitor(self) -> None:
        assert (
            self.navigation is not None
            and self.semantic is not None
            and self.twin is not None
        )
        while True:
            navigation_rc = self.navigation.poll()
            semantic_rc = self.semantic.poll()
            twin_rc = self.twin.poll()
            support_rc = (
                None if self.support_surface is None else self.support_surface.poll()
            )
            fine_rc = (
                None if self.fine_inspection is None else self.fine_inspection.poll()
            )
            if navigation_rc is not None:
                report = read_json(self.navigation_dir / "orchestrator_summary.json") or {}
                raise CompleteStackError(
                    f"navigation stack exited while twin was active (rc={navigation_rc}): "
                    f"{report.get('error')}"
                )
            if semantic_rc is not None:
                tail = ""
                log_path = self.output_dir / "semantic_mapping_launcher.log"
                try:
                    tail = "\n".join(log_path.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines()[-80:])
                except OSError:
                    pass
                raise CompleteStackError(
                    f"semantic mapping exited while twin was active "
                    f"(rc={semantic_rc}):\n{tail}"
                )
            if twin_rc is not None:
                if twin_rc != 0:
                    tail = ""
                    log_path = self.output_dir / "twin_launcher.log"
                    try:
                        tail = "\n".join(log_path.read_text(
                            encoding="utf-8", errors="replace"
                        ).splitlines()[-80:])
                    except OSError:
                        pass
                    raise CompleteStackError(
                        f"scene/object twin exited with rc={twin_rc}:\n{tail}"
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
            time.sleep(0.5)

    def cleanup(self) -> None:
        # Stop the semantic consumer while RGB-D/pose producers are alive so
        # its exit hooks can save the map, scene graph, and final handoff.
        stop_process(self.fine_inspection, timeout=120.0)
        stop_process(self.semantic, timeout=120.0)
        stop_process(self.support_surface)
        stop_process(self.twin)
        stop_process(self.navigation, timeout=75.0)
        if self.semantic_log is not None:
            self.semantic_log.flush()
            self.semantic_log.close()
            self.semantic_log = None
        if self.twin_log is not None:
            self.twin_log.flush()
            self.twin_log.close()
            self.twin_log = None
        if self.support_surface_log is not None:
            self.support_surface_log.flush()
            self.support_surface_log.close()
            self.support_surface_log = None
        if self.fine_inspection_log is not None:
            self.fine_inspection_log.flush()
            self.fine_inspection_log.close()
            self.fine_inspection_log = None

    def write_summary(self) -> None:
        if not self.output_owned:
            return
        payload = {
            "schema_version": "dream/g1-complete-shadow-twin/v1",
            "outcome": self.outcome,
            "error": self.error or None,
            "started_wall_time": self.started_wall,
            "finished_wall_time": time.time(),
            "duration_requested_sec": self.args.duration_sec,
            "zero_motion": True,
            "navigation_mode": "frontier_would_send_shadow_only",
            "map_session_id": self.semantic_dir.name,
            "required_safety_state": {
                "emergency_stop": True,
                "auto_enable": False,
            },
            "started_components": self.started_components,
            "configuration": {
                name: str(path) for name, path in self.configuration.items()
            },
            "navigation_summary": read_json(
                self.navigation_dir / "orchestrator_summary.json"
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
            print(f"[complete-stack] FAIL-CLOSED: {exc}", file=sys.stderr, flush=True)
            return 1
        finally:
            self.cleanup()
            self.write_summary()
            if self.output_owned:
                print(f"[complete-stack] report: {self.summary_path}", flush=True)


def main() -> int:
    return CompleteShadowTwin(parse_args()).run()


if __name__ == "__main__":
    raise SystemExit(main())
