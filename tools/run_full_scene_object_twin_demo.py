#!/usr/bin/env python3
"""Record the complete offline scene + G1 + FoundationPose twin chain.

The RGB-D source owns hidden simulation ground truth, but the estimator and
digital-twin windows receive only RGB-D / unlabeled depth proposals and the
resulting FoundationPose states.  The same RGB-D frames and simulator camera
pose feed official NVIDIA nvblox online; its incremental triangle mesh is then
displayed in OmniGibson and Rerun.  The G1 stream is explicitly labelled mock;
the same mirror is used unchanged by the live G1 launcher.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.asset_registry import AssetRegistry  # noqa: E402
from run_foundationpose_identical_triple_view_demo import unlock_active_desktop_session  # noqa: E402
from run_foundationpose_twin_triple_view_demo import (  # noqa: E402
    DEFAULT_FOUNDATIONPOSE_ROOT,
    ManagedProcess,
    arrange_windows,
    conda_environment,
    port_is_open,
    start_process,
    start_recorder,
    stop_process,
    tail,
    wait_for_port,
    wait_for_pose_health,
    wait_process,
)


NVBLOX_CONTAINER = "dream_nvblox_runtime"


def local_ephemeral_port_range() -> tuple[int, int] | None:
    path = Path("/proc/sys/net/ipv4/ip_local_port_range")
    if not path.is_file():
        return None
    values = path.read_text(encoding="utf-8").split()
    if len(values) != 2:
        return None
    return int(values[0]), int(values[1])


def nvblox_container_command(command: str, *, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "docker",
            "exec",
            "-e",
            "RMW_IMPLEMENTATION=rmw_cyclonedds_cpp",
            "-e",
            "ROS_DOMAIN_ID=0",
            NVBLOX_CONTAINER,
            "bash",
            "-lc",
            command,
        ],
        check=check,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def assert_online_nvblox_idle() -> None:
    result = nvblox_container_command(
        "ps -eo args | grep -E '[n]vblox_node|[r]un_nvblox_mesh_stream.py' || true"
    )
    active = [
        line
        for line in result.stdout.splitlines()
        if line.strip() and "<defunct>" not in line
    ]
    if active:
        raise RuntimeError(
            "dedicated nvblox container already has an active mapper/mesh bridge:\n"
            + "\n".join(active)
        )


def wait_for_nvblox_service(process: ManagedProcess, timeout_sec: float) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if process.process.poll() is not None:
            raise RuntimeError(
                f"official nvblox exited before save_ply became ready\n{tail(process.log_path)}"
            )
        result = nvblox_container_command(
            "source /opt/ros/humble/setup.bash && "
            "source /workspaces/isaac_ros-dev/install/setup.bash && "
            "ros2 service type /nvblox_node/save_ply",
            check=False,
        )
        if result.returncode == 0 and "nvblox_msgs/srv/FilePath" in result.stdout:
            return
        time.sleep(0.5)
    raise TimeoutError("official nvblox save_ply service did not become ready")


def signal_online_nvblox(pattern: str) -> None:
    nvblox_container_command(f"pkill -INT -f '{pattern}' || true", check=False)


def wait_for_file(path: Path, timeout_sec: float) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if path.is_file():
            return
        time.sleep(0.2)
    raise TimeoutError(f"timed out waiting for {path}")


def save_online_nvblox_mesh(output: Path) -> Path:
    directory = output / "nvblox"
    directory.mkdir(parents=True, exist_ok=True)
    mesh = directory / "reconstruction_mesh.ply"
    container_mesh = f"/workspaces/isaac_ros-dev/DREAM/{mesh.relative_to(ROOT)}"
    result = nvblox_container_command(
        "source /opt/ros/humble/setup.bash && "
        "source /workspaces/isaac_ros-dev/install/setup.bash && "
        "ros2 service call /nvblox_node/save_ply nvblox_msgs/srv/FilePath "
        f'"{{file_path: \'{container_mesh}\'}}"'
    )
    (directory / "save_ply.log").write_text(result.stdout, encoding="utf-8")
    if "success=True" not in result.stdout or not mesh.is_file():
        raise RuntimeError(f"official nvblox save_ply failed:\n{result.stdout}")
    return mesh


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--foundationpose-root", type=Path, default=DEFAULT_FOUNDATIONPOSE_ROOT)
    parser.add_argument(
        "--map-pointcloud",
        type=Path,
        default=ROOT / "assets/twin/scene_evidence/new_point_20260806/map_evidence_voxel_0100mm.npz",
    )
    parser.add_argument(
        "--environment-mode",
        choices=("online_nvblox", "saved_nvblox_mesh", "pointcloud"),
        default="online_nvblox",
        help=(
            "online_nvblox reconstructs the current simulator RGB-D stream with "
            "official NVIDIA nvblox and is the acceptance path. Saved mesh and "
            "pointcloud modes are explicit legacy diagnostics."
        ),
    )
    parser.add_argument(
        "--nvblox-mesh-ply",
        type=Path,
        default=(
            ROOT
            / "debug/g1_nvblox_optimized_live_20260807_1/"
            "nvblox/reconstruction_mesh.ply"
        ),
    )
    parser.add_argument("--rate-hz", type=float, default=8.0)
    parser.add_argument("--image-width", type=int, default=640)
    parser.add_argument("--image-height", type=int, default=360)
    parser.add_argument(
        "--scene-profile",
        choices=("tabletop", "room_scan"),
        default="tabletop",
        help="room_scan adds a full room and synchronizes the head camera to a broad G1 path.",
    )
    parser.add_argument("--pre-sequence-hold-sec", type=float)
    parser.add_argument("--post-hold-sec", type=float, default=3.0)
    parser.add_argument(
        "--mapping-start-delay-sec",
        type=float,
        default=8.0,
        help="Recorder-visible delay before source RGB-D starts feeding online nvblox.",
    )
    parser.add_argument("--map-reveal-sec", type=float, default=8.0)
    parser.add_argument("--viewer-render-hz", type=float, default=15.0)
    parser.add_argument("--record-framerate", type=int, default=20)
    parser.add_argument("--registration-iterations", type=int, default=4)
    parser.add_argument("--tracking-iterations", type=int, default=2)
    parser.add_argument("--recovery-registration-iterations", type=int, default=2)
    parser.add_argument(
        "--foundationpose-target-config",
        type=Path,
        help=(
            "Use the production G1 FoundationPose operation service with this "
            "2-3 instance bootstrap bundle. Omit it to retain the identity-free "
            "depth-proposal simulation estimator."
        ),
    )
    parser.add_argument(
        "--robot-camera-config",
        type=Path,
        default=ROOT / "configs/twin/g1_camera_extrinsic.simulation_identity.yaml",
        help="Camera extrinsic for production-service simulation; diagnostic by default.",
    )
    parser.add_argument(
        "--depth-recovery-support-surface",
        type=Path,
        default=ROOT / "configs/twin/coke_demo_support_surface.simulation.json",
        help="Map-frame support geometry for RGB-D drift recovery in the production service.",
    )
    parser.add_argument("--depth-reinitialize-gate-m", type=float, default=0.12)
    parser.add_argument(
        "--base-port",
        type=int,
        default=62000,
        help="Base for local ZMQ services; keep outside the Linux ephemeral port range.",
    )
    parser.add_argument("--rerun-port", type=int, default=9892)
    parser.add_argument(
        "--rerun-connect-url",
        default="",
        help="Use an existing Rerun server instead of starting a stage-local viewer.",
    )
    parser.add_argument(
        "--rerun-application-id",
        default="DREAM_G1_realtime_mirror",
        help="Application ID shared with the active-mapping stage.",
    )
    parser.add_argument(
        "--rerun-recording-id",
        default="",
        help="Recording ID shared with the active-mapping stage.",
    )
    parser.add_argument(
        "--rerun-entity-prefix",
        default="",
        help="Namespace for operation-stage entities in an integrated recording.",
    )
    parser.add_argument("--startup-timeout-sec", type=float, default=300.0)
    parser.add_argument("--no-record-video", action="store_true")
    parser.add_argument("--no-arrange-windows", action="store_true")
    args = parser.parse_args()
    if args.pre_sequence_hold_sec is None:
        args.pre_sequence_hold_sec = 48.0 if args.scene_profile == "room_scan" else 12.0
    if args.rate_hz <= 0.0 or args.rate_hz > 20.0:
        parser.error("--rate-hz must be within (0, 20]")
    if args.image_width < 320 or args.image_height < 240:
        parser.error("RGB-D dimensions must be at least 320x240")
    if args.pre_sequence_hold_sec < 5.0:
        parser.error("--pre-sequence-hold-sec must be at least 5 seconds")
    if args.scene_profile == "room_scan" and args.pre_sequence_hold_sec < 45.0:
        parser.error("room_scan requires --pre-sequence-hold-sec >= 45 seconds")
    if args.mapping_start_delay_sec < 0.0 or args.mapping_start_delay_sec > 30.0:
        parser.error("--mapping-start-delay-sec must be within [0, 30]")
    if args.depth_reinitialize_gate_m <= 0.0:
        parser.error("--depth-reinitialize-gate-m must be positive")
    if args.recovery_registration_iterations < 1:
        parser.error("--recovery-registration-iterations must be positive")
    if args.base_port < 1024 or args.base_port + 20 > 65535:
        parser.error("--base-port must keep all service ports within [1024, 65535]")
    ephemeral = local_ephemeral_port_range()
    if ephemeral is not None and any(
        ephemeral[0] <= args.base_port + offset <= ephemeral[1]
        for offset in (0, 1, 2, 3, 4, 10, 11, 20)
    ):
        parser.error(
            f"service ports overlap Linux ephemeral range {ephemeral}; "
            "choose --base-port above it (for example 62000)"
        )
    return args


def main() -> int:
    args = parse_args()
    if os.environ.get("OMNI_KIT_ACCEPT_EULA", "").upper() != "YES":
        raise RuntimeError("set OMNI_KIT_ACCEPT_EULA=YES only after accepting the NVIDIA EULA")
    fp_root = args.foundationpose_root.expanduser().resolve()
    map_path = args.map_pointcloud.expanduser().resolve()
    nvblox_mesh_path = args.nvblox_mesh_ply.expanduser().resolve()
    target_config = (
        None
        if args.foundationpose_target_config is None
        else args.foundationpose_target_config.expanduser().resolve()
    )
    robot_camera_config = args.robot_camera_config.expanduser().resolve()
    support_surface = args.depth_recovery_support_surface.expanduser().resolve()
    if not (fp_root / "estimater.py").is_file():
        raise FileNotFoundError(fp_root)
    if args.environment_mode == "pointcloud" and not map_path.is_file():
        raise FileNotFoundError(map_path)
    if args.environment_mode == "saved_nvblox_mesh" and not nvblox_mesh_path.is_file():
        raise FileNotFoundError(nvblox_mesh_path)
    if target_config is not None:
        if not target_config.is_file():
            raise FileNotFoundError(target_config)
        if not robot_camera_config.is_file():
            raise FileNotFoundError(robot_camera_config)
        if not support_surface.is_file():
            raise FileNotFoundError(support_surface)
    asset = AssetRegistry.load(ROOT / "configs/twin/assets.coke_can_demo.json").get("coke_can_v1")
    asset.require_production_ready()
    assert asset.registration_mesh is not None and asset.visual_usd is not None
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = (
        ROOT / "debug" / f"full_scene_object_twin_demo_{timestamp}"
        if args.output_dir is None
        else args.output_dir.expanduser().resolve()
    )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing non-empty output directory: {output}")
    if args.environment_mode == "online_nvblox":
        try:
            output.relative_to(ROOT)
        except ValueError as exc:
            raise ValueError(
                "online nvblox output must be inside the mounted DREAM repository"
            ) from exc
    output.mkdir(parents=True, exist_ok=True)

    conda = shutil.which("conda")
    if conda is None:
        raise RuntimeError("conda executable not found")
    base_environment = dict(os.environ)
    base_environment["OMNI_KIT_ACCEPT_EULA"] = "YES"
    base_environment.setdefault("OMNIGIBSON_DATA_PATH", "/home/dream/omnigibson_data")
    dream_environment = conda_environment(conda, "dream", base_environment)
    isaac_environment = conda_environment(conda, "isaacsim51", base_environment)
    fp_environment = conda_environment(conda, "foundationpose", base_environment)
    ros_dream_environment = dict(dream_environment)
    ros_environment_raw = subprocess.check_output(
        ["bash", "-lc", "source /opt/ros/humble/setup.bash && env -0"],
        env=dream_environment,
    )
    for item in ros_environment_raw.split(b"\0"):
        if b"=" in item:
            key, value = item.split(b"=", 1)
            ros_dream_environment[key.decode(errors="replace")] = value.decode(
                errors="replace"
            )
    fp_environment["CUDA_HOME"] = "/usr/local/cuda-12.1"
    fp_environment["LD_LIBRARY_PATH"] = "/usr/local/cuda-12.1/lib64" + (
        ":" + fp_environment["LD_LIBRARY_PATH"] if fp_environment.get("LD_LIBRARY_PATH") else ""
    )
    dream_python = str(Path(dream_environment["CONDA_PREFIX"]) / "bin/python")
    isaac_python = str(Path(isaac_environment["CONDA_PREFIX"]) / "bin/python")
    fp_python = str(Path(fp_environment["CONDA_PREFIX"]) / "bin/python")
    rerun_exe = Path(dream_python).with_name("rerun")
    if not rerun_exe.is_file():
        raise FileNotFoundError(rerun_exe)

    source_appdata = Path("/home/dream/.cache/dream_pose_validation/omnigibson_source_appdata")
    source_appdata.mkdir(parents=True, exist_ok=True)
    shared_global = Path("/home/dream/BEHAVIOR-1K/OmniGibson/appdata/global")
    source_global = source_appdata / "global"
    if not source_global.exists():
        source_global.symlink_to(shared_global, target_is_directory=True)
    source_environment = dict(isaac_environment)
    source_environment["OMNIGIBSON_APPDATA_PATH"] = str(source_appdata)

    frame_port = args.base_port
    truth_port = args.base_port + 1
    estimate_port = args.base_port + 2
    clock_port = args.base_port + 3
    health_port = args.base_port + 4
    state_port = args.base_port + 10
    fk_port = args.base_port + 11
    scene_port = args.base_port + 20
    required_ports = [frame_port, truth_port, estimate_port, clock_port, health_port, state_port, fk_port, scene_port]
    if not args.rerun_connect_url:
        required_ports.append(args.rerun_port)
    occupied = [port for port in required_ports if port_is_open(port)]
    if occupied:
        raise RuntimeError(f"required ports already in use: {occupied}")
    endpoints = {
        "frame": f"tcp://127.0.0.1:{frame_port}",
        "truth": f"tcp://127.0.0.1:{truth_port}",
        "estimate": f"tcp://127.0.0.1:{estimate_port}",
        "clock": f"tcp://127.0.0.1:{clock_port}",
        "health": f"tcp://127.0.0.1:{health_port}",
        "state": f"tcp://127.0.0.1:{state_port}",
        "fk": f"tcp://127.0.0.1:{fk_port}",
        "scene": f"tcp://127.0.0.1:{scene_port}",
    }
    nominal_duration = args.pre_sequence_hold_sec + 48.0 + args.post_hold_sec
    processes: list[ManagedProcess] = []
    recorder: ManagedProcess | None = None
    video = output / "full_scene_g1_foundationpose_twin.mp4"
    health: dict[str, Any] | None = None
    layout_applied = False
    online_node: ManagedProcess | None = None
    online_mesh_stream: ManagedProcess | None = None
    online_rgbd_bridge: ManagedProcess | None = None
    scene: ManagedProcess | None = None
    online_mesh_path: Path | None = None
    online_nvblox_cleaned = False
    started = time.monotonic()
    try:
        unlock_active_desktop_session()
        if args.rerun_connect_url:
            rerun_connect_url = args.rerun_connect_url
            print(
                "[full-scene] using shared Rerun mission recording "
                f"application_id={args.rerun_application_id} "
                f"recording_id={args.rerun_recording_id or '<auto>'} "
                f"url={rerun_connect_url}"
            )
        else:
            viewer = start_process(
                "Rerun viewer",
                [
                    str(rerun_exe), "--port", str(args.rerun_port), "--memory-limit", "3GB",
                    "--hide-welcome-screen", "--expect-data-soon", "--window-size", "640x900",
                ],
                output / "rerun_viewer.log",
                env=dream_environment,
            )
            processes.append(viewer)
            wait_for_port(viewer, args.rerun_port, 30.0)
            rerun_connect_url = f"rerun+http://127.0.0.1:{args.rerun_port}/proxy"

        if target_config is None:
            pose_name = "FoundationPose identity-free depth-proposal service"
            pose_command = [
                fp_python,
                str(ROOT / "tools/run_foundationpose_identical_multiobject_service.py"),
                "--foundationpose-root", str(fp_root),
                "--mesh", str(asset.registration_mesh),
                "--frame-subscribe-endpoint", endpoints["frame"],
                "--estimate-bind-endpoint", endpoints["estimate"],
                "--health-bind-endpoint", endpoints["health"],
                "--registration-iterations", str(args.registration_iterations),
                "--tracking-iterations", str(args.tracking_iterations),
                "--reinitialize-gate-m", str(args.depth_reinitialize_gate_m),
                "--asset-id", asset.asset_id,
                "--semantic-class", asset.semantic_class,
                "--tracking-start-source-seq",
                str(
                    int(args.pre_sequence_hold_sec * args.rate_hz)
                    if args.scene_profile == "room_scan"
                    else 0
                ),
                "--output-dir", str(output / "foundationpose"),
            ]
        else:
            pose_name = "production G1 FoundationPose operation service on simulated transport"
            pose_command = [
                fp_python,
                str(ROOT / "tools/run_g1_foundationpose_operation_service.py"),
                "--foundationpose-root", str(fp_root),
                "--target-config", str(target_config),
                "--robot-camera-config", str(robot_camera_config),
                "--allow-unvalidated-camera-extrinsic",
                "--depth-recovery-support-surface", str(support_surface),
                "--allow-diagnostic-support-surface",
                "--reinitialize-gate-m", str(args.depth_reinitialize_gate_m),
                "--recovery-registration-iterations",
                str(args.recovery_registration_iterations),
                "--frame-subscribe-endpoint", endpoints["frame"],
                "--estimate-bind-endpoint", endpoints["estimate"],
                "--health-bind-endpoint", endpoints["health"],
                "--registration-iterations", str(args.registration_iterations),
                "--tracking-iterations", str(args.tracking_iterations),
                "--expected-width", str(args.image_width),
                "--expected-height", str(args.image_height),
                "--idle-timeout-sec", str(nominal_duration + 120.0),
                "--output-dir", str(output / "foundationpose"),
            ]
        pose = start_process(
            pose_name,
            pose_command,
            output / "foundationpose.log",
            env=fp_environment,
        )
        processes.append(pose)
        health = wait_for_pose_health(pose, endpoints["health"], args.startup_timeout_sec)

        if args.scene_profile == "room_scan":
            replay_command = [
                dream_python,
                str(ROOT / "tools/run_g1_room_scan_state.py"),
                "--clock-subscribe-endpoint",
                endpoints["clock"],
                "--bind-endpoint",
                endpoints["state"],
                "--duration-sec",
                str(nominal_duration + 90.0),
                "--publish-hz",
                "30",
                "--output-dir",
                str(output / "g1_room_scan"),
            ]
            replay_name = "source-clock synchronized mock G1 room scan"
        else:
            replay_command = [
                dream_python, str(ROOT / "tools/run_g1_state_replay.py"),
                "--bind-endpoint", endpoints["state"], "--duration-sec", str(nominal_duration + 90.0),
                "--publish-hz", "30", "--root-offset-m", "-1.35", "-0.55", "0.0",
            ]
            replay_name = "mock G1 state replay"
        replay = start_process(
            replay_name,
            replay_command,
            output / "g1_replay.log",
            env=dream_environment,
        )
        processes.append(replay)

        if args.environment_mode == "online_nvblox":
            assert_online_nvblox_idle()
            online_node = start_process(
                "official online nvblox",
                [
                    "docker",
                    "exec",
                    "-e",
                    "RMW_IMPLEMENTATION=rmw_cyclonedds_cpp",
                    "-e",
                    "ROS_DOMAIN_ID=0",
                    "-e",
                    "NVBLOX_GLOBAL_FRAME=map",
                    "-e",
                    (
                        "NVBLOX_VOXEL_SIZE_M=0.05"
                        if args.scene_profile == "room_scan"
                        else "NVBLOX_VOXEL_SIZE_M=0.03"
                    ),
                    "-e",
                    (
                        "NVBLOX_MAX_INTEGRATION_DISTANCE_M=5.5"
                        if args.scene_profile == "room_scan"
                        else "NVBLOX_MAX_INTEGRATION_DISTANCE_M=4.0"
                    ),
                    "-e",
                    (
                        "NVBLOX_UPDATE_MESH_RATE_HZ=2.0"
                        if args.scene_profile == "room_scan"
                        else "NVBLOX_UPDATE_MESH_RATE_HZ=5.0"
                    ),
                    "-e",
                    "G1_RGB_TOPIC=/sim_nvblox/color/image_raw",
                    "-e",
                    "G1_DEPTH_TOPIC=/sim_nvblox/depth/image_rect_raw",
                    "-e",
                    "G1_CAMERA_INFO_TOPIC=/sim_nvblox/color/camera_info",
                    "-e",
                    "G1_DEPTH_CAMERA_INFO_TOPIC=/sim_nvblox/depth/camera_info",
                    NVBLOX_CONTAINER,
                    "bash",
                    "-lc",
                    "cd /workspaces/isaac_ros-dev/DREAM && "
                    "exec bash deploy/nvblox/run_g1_nvblox_node.sh rgbd",
                ],
                output / "nvblox_node.log",
                env=dream_environment,
            )
            processes.append(online_node)
            wait_for_nvblox_service(online_node, args.startup_timeout_sec)
            online_mesh_stream = start_process(
                "online simulated-RGBD nvblox Mesh stream",
                [
                    "docker",
                    "exec",
                    "-e",
                    "RMW_IMPLEMENTATION=rmw_cyclonedds_cpp",
                    "-e",
                    "ROS_DOMAIN_ID=0",
                    NVBLOX_CONTAINER,
                    "bash",
                    "-lc",
                    "source /opt/ros/humble/setup.bash && "
                    "source /workspaces/isaac_ros-dev/install/setup.bash && "
                    "cd /workspaces/isaac_ros-dev/DREAM && "
                    "exec python3 tools/run_nvblox_mesh_stream.py "
                    "--mesh-topic /nvblox_node/mesh "
                    f"--bind-endpoint tcp://0.0.0.0:{scene_port} "
                    "--source simulated_rgbd --accepted-frame-id map "
                    f"--full-snapshot-period-sec {'30' if args.scene_profile == 'room_scan' else '20'} "
                    f"--maximum-blocks-per-message {'128' if args.scene_profile == 'room_scan' else '32'} "
                    f"--coalesce-period-sec {'0.75' if args.scene_profile == 'room_scan' else '0.0'} "
                    f"--output-dir {output.relative_to(ROOT)}/nvblox_mesh_stream",
                ],
                output / "nvblox_mesh_stream.log",
                env=dream_environment,
            )
            processes.append(online_mesh_stream)
            wait_for_port(online_mesh_stream, scene_port, 30.0)
            scene = online_mesh_stream

        twin_command = [
                isaac_python, str(ROOT / "tools/run_g1_omnigibson_mirror.py"),
                "--state-subscribe-endpoint", endpoints["state"],
                "--fk-bind-endpoint", endpoints["fk"],
                "--sim-map-calibration", str(ROOT / "configs/twin/sim_map_calibration.diagnostic_identity.json"),
                "--allow-diagnostic-calibration", "--diagnostic-root-z-offset-m", "0.13",
                "--object-estimate-subscribe-endpoint", endpoints["estimate"],
                "--object-asset-registry", str(ROOT / "configs/twin/assets.coke_can_demo.json"),
                "--object-pool-size", "3", "--accept-diagnostic-world-frame-as-sim",
                "--table-center-x-m", "0.0", "--table-center-y-m", "0.04",
                "--table-top-z-m", "0.75", "--table-size-m", "1.20", "0.82", "0.75",
                "--fixed-viewer-camera",
                "--viewer-camera-position-m",
                *( ["5.4", "-6.2", "4.8"] if args.scene_profile == "room_scan" else ["2.1", "-2.6", "1.75"] ),
                "--viewer-camera-target-m",
                *( ["0.0", "0.0", "0.85"] if args.scene_profile == "room_scan" else ["-0.30", "0.0", "0.72"] ),
                "--include-legs", "--viewer-render-hz", str(args.viewer_render_hz),
                "--object-max-updates-per-loop", "12",
                "--nvblox-max-updates-per-loop", "1",
                "--duration-sec", str(nominal_duration + 30.0),
                "--output-dir", str(output / "omnigibson"),
        ]
        if args.scene_profile == "room_scan":
            twin_command.extend(
                [
                    "--viewer-operation-switch-g1-seq",
                    str(int(args.pre_sequence_hold_sec * 30.0)),
                    "--viewer-operation-camera-position-m",
                    "1.8",
                    "-1.9",
                    "1.70",
                    "--viewer-operation-camera-target-m",
                    "0.0",
                    "0.04",
                    "0.78",
                ]
            )
        if args.environment_mode != "online_nvblox":
            twin_command.append("--add-table")
        if args.environment_mode in {"online_nvblox", "saved_nvblox_mesh"}:
            twin_command.extend(["--nvblox-mesh-subscribe-endpoint", endpoints["scene"]])
        else:
            twin_command.extend(
                [
                    "--scene-evidence-subscribe-endpoint", endpoints["scene"],
                    "--map-pointcloud-max-points", "180000",
                    "--map-pointcloud-point-size-m", "0.012",
                ]
            )
        twin = start_process(
            "OmniGibson",
            twin_command,
            output / "omnigibson.log",
            env=isaac_environment,
        )
        processes.append(twin)
        wait_for_port(twin, fk_port, args.startup_timeout_sec)

        rerun_command = [
                dream_python, str(ROOT / "tools/run_g1_state_rerun.py"),
                "--state-subscribe-endpoint", endpoints["state"], "--fk-subscribe-endpoint", endpoints["fk"],
                "--object-estimate-subscribe-endpoint", endpoints["estimate"],
                "--sim-map-calibration", str(ROOT / "configs/twin/sim_map_calibration.diagnostic_identity.json"),
                "--accept-diagnostic-world-frame-as-sim",
                "--table-center-x-m", "0.0", "--table-center-y-m", "0.04",
                "--table-top-z-m", "0.75", "--table-size-m", "1.20", "0.82", "0.75",
                "--rerun-connect-url", rerun_connect_url,
                "--rerun-application-id", args.rerun_application_id,
                "--rerun-entity-prefix", args.rerun_entity_prefix,
                "--send-operation-blueprint",
                "--recording", str(output / "rerun/full_scene.rrd"),
                "--report", str(output / "rerun/report.json"),
                "--duration-sec", str(nominal_duration + 25.0),
                "--object-max-updates-per-loop", "12",
        ]
        if args.rerun_recording_id:
            rerun_command.extend(
                ["--rerun-recording-id", args.rerun_recording_id]
            )
        if args.environment_mode != "online_nvblox":
            rerun_command.append("--show-table")
        if args.environment_mode in {"online_nvblox", "saved_nvblox_mesh"}:
            rerun_command.extend(["--nvblox-mesh-subscribe-endpoint", endpoints["scene"]])
        else:
            rerun_command.extend(
                [
                    "--scene-evidence-subscribe-endpoint", endpoints["scene"],
                    "--map-pointcloud-point-size-m", "0.012",
                ]
            )
        rerun_bridge = start_process(
            "G1 and scene Rerun bridge",
            rerun_command,
            output / "rerun_bridge.log",
            env=dream_environment,
        )
        processes.append(rerun_bridge)

        if args.environment_mode == "saved_nvblox_mesh":
            scene = start_process(
                "saved nvblox triangle Mesh replay",
                [
                    dream_python,
                    str(ROOT / "tools/replay_saved_nvblox_mesh.py"),
                    "--mesh-ply", str(nvblox_mesh_path),
                    "--bind-endpoint", f"tcp://0.0.0.0:{scene_port}",
                    "--output-dir", str(output / "nvblox_mesh_replay"),
                    "--publish-hz", "3.0",
                    "--maximum-blocks-per-update", "2",
                    "--geometry-quality-policy", "reject-invalid",
                    "--hold-sec", str(nominal_duration + 20.0),
                ],
                output / "nvblox_mesh_replay.log",
                env=dream_environment,
            )
        elif args.environment_mode == "pointcloud":
            scene = start_process(
                "progressive scene evidence replay",
                [
                    dream_python, str(ROOT / "tools/run_scene_evidence_bridge.py"),
                    "--pcd", str(map_path), "--bind-endpoint", f"tcp://0.0.0.0:{scene_port}",
                    "--voxel-size-m", "0.10", "--maximum-points", "180000", "--publish-hz", "2",
                    "--minimum-xyz-m", "-4.0", "-4.0", "-0.2",
                    "--maximum-xyz-m", "4.0", "4.0", "2.8",
                    "--progressive-reveal-sec", str(args.map_reveal_sec),
                    "--duration-sec", str(nominal_duration + 20.0),
                    "--report", str(output / "scene_evidence_report.json"),
                ],
                output / "scene_evidence.log",
                env=dream_environment,
            )
        if scene is None:
            raise RuntimeError("scene producer was not initialized")
        if scene not in processes:
            processes.append(scene)
        if args.environment_mode == "online_nvblox":
            online_rgbd_bridge = start_process(
                "same-source simulator RGB-D to nvblox bridge",
                [
                    dream_python,
                    str(ROOT / "tools/run_sim_nvblox_rgbd_bridge.py"),
                    "--frame-subscribe-endpoint",
                    endpoints["frame"],
                    "--output-dir",
                    str(output / "nvblox_rgbd_bridge"),
                    "--idle-timeout-sec",
                    "30",
                ],
                output / "nvblox_rgbd_bridge.log",
                env=ros_dream_environment,
            )
            processes.append(online_rgbd_bridge)
        time.sleep(1.0)

        source_command = [
                isaac_python, str(ROOT / "tools/run_identical_bottle_rgbd_source.py"),
                "--frame-bind-endpoint", endpoints["frame"], "--ground-truth-bind-endpoint", endpoints["truth"],
                "--rate-hz", str(args.rate_hz), "--pre-sequence-hold-sec", str(args.pre_sequence_hold_sec),
                "--image-width", str(args.image_width), "--image-height", str(args.image_height),
                "--post-hold-sec", str(args.post_hold_sec), "--asset-profile", "coke_can_v1",
                "--scene-profile", args.scene_profile,
                "--visibility-blackout-sec", "0.0",
                "--stream-start-delay-sec", str(args.mapping_start_delay_sec),
                "--visual-usd", str(asset.visual_usd), "--output-dir", str(output / "rgbd_source"),
                "--window-title", "RGB-D Source Simulator - no pose/identity oracle to twin",
        ]
        if args.scene_profile == "room_scan":
            source_command.extend(
                ["--scan-clock-bind-endpoint", endpoints["clock"]]
            )
        source = start_process(
            "RGB-D source simulator",
            source_command,
            output / "rgbd_source.log",
            env=source_environment,
        )
        processes.append(source)
        if not args.no_arrange_windows:
            arrange_windows(min(150.0, args.startup_timeout_sec))
            # Rerun posts its desktop-ready banner only after the first data
            # arrive. Give it time to appear, then tile/dismiss overlays once
            # more before starting the recorder.
            time.sleep(2.0)
            arrange_windows(10.0)
            layout_applied = True
        if not args.no_record_video:
            unlock_active_desktop_session()
            recorder = start_recorder(video, output / "ffmpeg.log", args.record_framerate)
            time.sleep(0.5)

        source_code = wait_process(source, nominal_duration + 90.0)
        if source_code != 0:
            raise RuntimeError(f"RGB-D source failed ({source_code})\n{tail(source.log_path)}")
        # Keep all three visualization windows visible while the final nvblox
        # integration and incremental USD writes drain.
        time.sleep(min(1.0, args.post_hold_sec))
        if args.environment_mode == "online_nvblox":
            online_mesh_path = save_online_nvblox_mesh(output)
        if recorder is not None:
            stop_process(recorder)
            recorder = None
        if args.environment_mode == "online_nvblox":
            signal_online_nvblox(
                "[r]un_nvblox_mesh_stream.py.*--source simulated_rgbd"
            )
            wait_for_file(output / "nvblox_mesh_stream/report.json", 20.0)
            if online_mesh_stream is not None:
                wait_process(
                    online_mesh_stream, 20.0, allow_shutdown_signal=True
                )
            signal_online_nvblox("[n]vblox_node.*sim_nvblox")
            if online_node is not None:
                wait_process(online_node, 20.0, allow_shutdown_signal=True)
            online_nvblox_cleaned = True
        for item in (rerun_bridge, twin, replay):
            stop_process(item)
        if args.environment_mode != "online_nvblox" and scene is not None:
            stop_process(scene)
        if online_rgbd_bridge is not None:
            bridge_code = wait_process(
                online_rgbd_bridge, 20.0, allow_shutdown_signal=True
            )
            if bridge_code != 0:
                raise RuntimeError(
                    f"sim nvblox RGB-D bridge failed ({bridge_code})\n"
                    f"{tail(online_rgbd_bridge.log_path)}"
                )
        pose_code = wait_process(pose, 40.0, allow_shutdown_signal=True)
        if pose_code != 0:
            raise RuntimeError(f"FoundationPose failed ({pose_code})\n{tail(pose.log_path)}")
        if target_config is not None:
            operation_report_path = output / "foundationpose/report.json"
            wait_for_file(operation_report_path, 5.0)
            operation_report = json.loads(
                operation_report_path.read_text(encoding="utf-8")
            )
            compatibility_report = {
                **operation_report,
                "schema_version": "dream/full-scene-production-foundationpose-report/v1",
                "processed_frames": operation_report.get("operation_frames", 0),
                "estimates": operation_report.get("foundationpose_estimates", 0),
                "ground_truth_consumed": False,
                "tracking_ms_per_object": operation_report.get(
                    "foundationpose_inference_ms_by_object"
                ),
                "registration_ms": operation_report.get(
                    "bootstrap_registration_ms_by_object"
                ),
                "source_to_estimate_ms": None,
                "production_deployment_claim": (
                    "production_service_exercised_on_synthetic_g1_transport; "
                    "not_a_live_g1_or_pose_accuracy_claim"
                ),
            }
            (output / "foundationpose/service_report.json").write_text(
                json.dumps(compatibility_report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    finally:
        if recorder is not None:
            stop_process(recorder)
        if args.environment_mode == "online_nvblox" and not online_nvblox_cleaned:
            signal_online_nvblox(
                "[r]un_nvblox_mesh_stream.py.*--source simulated_rgbd"
            )
            signal_online_nvblox("[n]vblox_node.*sim_nvblox")
        for item in reversed(processes):
            stop_process(item)

    og_report_path = output / "omnigibson/report.json"
    pose_report_path = output / "foundationpose/service_report.json"
    rerun_report_path = output / "rerun/report.json"
    if args.environment_mode == "online_nvblox":
        scene_report_path = output / "nvblox_mesh_stream/report.json"
    elif args.environment_mode == "saved_nvblox_mesh":
        scene_report_path = output / "nvblox_mesh_replay/report.json"
    else:
        scene_report_path = output / "scene_evidence_report.json"
    required = [og_report_path, pose_report_path, rerun_report_path, scene_report_path]
    if args.scene_profile == "room_scan":
        required.append(output / "g1_room_scan/report.json")
    if args.environment_mode == "online_nvblox":
        required.extend(
            [
                output / "nvblox_rgbd_bridge/report.json",
                output / "nvblox/reconstruction_mesh.ply",
            ]
        )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"demo reports missing: {missing}")
    og_report = json.loads(og_report_path.read_text(encoding="utf-8"))
    pose_report = json.loads(pose_report_path.read_text(encoding="utf-8"))
    rerun_report = json.loads(rerun_report_path.read_text(encoding="utf-8"))
    scene_report = json.loads(scene_report_path.read_text(encoding="utf-8"))
    scene_quality: dict[str, Any] | None = None
    pose_accuracy: dict[str, Any] | None = None
    production_pose_evaluation: dict[str, Any] | None = None
    if args.environment_mode == "online_nvblox":
        scene_quality_path = output / "nvblox_scene_quality.json"
        quality = subprocess.run(
            [
                dream_python,
                str(ROOT / "tools/evaluate_sim_nvblox_scene.py"),
                "--mesh-ply",
                str(online_mesh_path or output / "nvblox/reconstruction_mesh.ply"),
                "--rgbd-bridge-report",
                str(output / "nvblox_rgbd_bridge/report.json"),
                "--mesh-stream-report",
                str(scene_report_path),
                "--scene-profile",
                args.scene_profile,
                "--output",
                str(scene_quality_path),
            ],
            cwd=ROOT,
            env=dream_environment,
            check=False,
        )
        if quality.returncode != 0:
            raise RuntimeError("online nvblox scene geometry/provenance audit failed")
        scene_quality = json.loads(scene_quality_path.read_text(encoding="utf-8"))
    if args.scene_profile == "room_scan" and target_config is None:
        pose_accuracy_path = output / "foundationpose_accuracy.json"
        accuracy = subprocess.run(
            [
                dream_python,
                str(ROOT / "tools/evaluate_foundationpose_identical_run.py"),
                "--ground-truth",
                str(output / "rgbd_source/ground_truth.jsonl"),
                "--estimates",
                str(output / "foundationpose/estimates.jsonl"),
                "--mesh",
                str(asset.registration_mesh),
                "--source-report",
                str(output / "rgbd_source/source_report.json"),
                "--service-report",
                str(output / "foundationpose/service_report.json"),
                "--omnigibson-object-states",
                str(output / "omnigibson/object_states.jsonl"),
                "--omnigibson-report",
                str(output / "omnigibson/report.json"),
                "--asset-profile",
                "coke_can_v1",
                "--operation-start-frame",
                str(int(args.pre_sequence_hold_sec * args.rate_hz)),
                "--output",
                str(pose_accuracy_path),
            ],
            cwd=ROOT,
            env=dream_environment,
            check=False,
        )
        if accuracy.returncode != 0:
            raise RuntimeError("FoundationPose no-oracle identity/pose audit failed")
        pose_accuracy = json.loads(pose_accuracy_path.read_text(encoding="utf-8"))
    elif args.scene_profile == "room_scan" and target_config is not None:
        evaluation_path = output / "foundationpose_simulated_evaluation.json"
        evaluation = subprocess.run(
            [
                dream_python,
                str(ROOT / "tools/evaluate_g1_foundationpose_simulated_run.py"),
                "--ground-truth",
                str(output / "rgbd_source/ground_truth.jsonl"),
                "--service-frames",
                str(output / "foundationpose/frames.jsonl"),
                "--service-report",
                str(output / "foundationpose/service_report.json"),
                "--mesh",
                str(asset.registration_mesh),
                "--motion-start-frame",
                str(int(args.pre_sequence_hold_sec * args.rate_hz)),
                "--source-rate-hz",
                str(args.rate_hz),
                "--output",
                str(evaluation_path),
            ],
            cwd=ROOT,
            env=dream_environment,
            check=False,
        )
        if evaluation.returncode != 0:
            raise RuntimeError("production-service isolated-truth protocol audit failed")
        production_pose_evaluation = json.loads(
            evaluation_path.read_text(encoding="utf-8")
        )
    summary = {
        "schema_version": "dream/full-scene-object-twin-demo-report/v1",
        "status": "PASS" if (
            og_report.get("status") == "PASS"
            and pose_report.get("estimates", 0) > 0
            and (scene_quality is None or scene_quality.get("status") == "PASS")
        ) else "FAIL",
        "scope": "offline simulation validation; G1 state is labelled synthetic_mock",
        "ground_truth_consumed_by_estimator_or_twin": False,
        "map_evidence_collision_enabled": False,
        "environment_mode": args.environment_mode,
        "scene_profile": args.scene_profile,
        "foundationpose_service_mode": (
            "production_g1_operation_service_simulated_transport"
            if target_config is not None
            else "identity_free_depth_proposal_simulation_service"
        ),
        "g1_room_scan": (
            json.loads(
                (output / "g1_room_scan/report.json").read_text(encoding="utf-8")
            )
            if args.scene_profile == "room_scan"
            else None
        ),
        "table_asset": og_report.get("table_asset"),
        "foundationpose_health": health,
        "foundationpose_estimates": pose_report.get("estimates"),
        "foundationpose_processed_frames": pose_report.get("processed_frames"),
        "foundationpose_accuracy": pose_accuracy,
        "foundationpose_simulated_evaluation": production_pose_evaluation,
        "omnigibson": {
            "applied_g1_states": og_report.get("applied_states"),
            "applied_object_estimates": og_report.get("object_applied_estimates"),
            "scene_evidence_applied": og_report.get("scene_evidence_applied"),
            "nvblox_mesh_applied": og_report.get("nvblox_mesh_applied"),
            "nvblox_mesh_written_blocks": og_report.get("nvblox_mesh_written_blocks"),
            "measured_render_fps": og_report.get("measured_render_fps"),
            "object_estimate_to_apply_ms": og_report.get("object_estimate_to_apply_ms"),
            "object_interpolation_enabled": og_report.get("object_interpolation_enabled"),
            "object_display_pose_write_hz": og_report.get("object_display_pose_write_hz"),
        },
        "rerun": {
            "fk_received": rerun_report.get("fk_received"),
            "objects_visualized": rerun_report.get("object_estimates_visualized"),
            "scene_evidence_visualized": rerun_report.get("scene_evidence_visualized"),
            "nvblox_mesh_visualized": rerun_report.get("nvblox_mesh_visualized"),
        },
        "scene": scene_report,
        "environment_visualization_action": (
            "online_nvblox_triangle_mesh_displayed"
            if args.environment_mode == "online_nvblox"
            else scene_report.get("visualization_action")
        ),
        "environment_geometry_quality": (
            scene_quality if scene_quality is not None else scene_report.get("geometry_quality")
        ),
        "layout_applied": layout_applied,
        "video": str(video) if video.is_file() else None,
        "video_bytes": video.stat().st_size if video.is_file() else 0,
        "elapsed_wall_sec": time.monotonic() - started,
    }
    (output / "report.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    acceptance_command = [
            dream_python,
            str(ROOT / "tools/finalize_full_scene_object_twin_demo.py"),
            "--run-dir",
            str(output),
            "--output",
            str(output / "acceptance_report.json"),
        ]
    if args.no_record_video:
        acceptance_command.append("--allow-missing-video")
    acceptance = subprocess.run(
        acceptance_command,
        cwd=ROOT,
        env=dream_environment,
        check=False,
    )
    return acceptance.returncode


if __name__ == "__main__":
    raise SystemExit(main())
