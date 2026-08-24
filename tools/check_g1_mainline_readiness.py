#!/usr/bin/env python3
"""Offline doctor for DREAM mapping + nvblox + G1 object-twin bring-up.

The default exit status reflects only checks that can be completed while G1 is
powered off.  ``--require-config-ready`` additionally validates all supplied
live configuration files without contacting G1.  Runtime network, clock and
independent-truth gates remain explicit blockers until a live run provides
their evidence.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.asset_registry import AssetRegistry  # noqa: E402
from dream.twin.coke_target_bootstrap import load_bootstrap_frame  # noqa: E402
from dream.twin.g1_camera import load_g1_camera_extrinsic  # noqa: E402
from dream.twin.live_map_session import LiveMapSessionContract  # noqa: E402
from dream.twin.map_reference_alignment import MapReferenceAlignment  # noqa: E402
from dream.twin.sim_map_calibration import SimMapCalibration  # noqa: E402


CONDA_ROOT = Path("/home/dream/miniforge3/envs")
DEFAULT_FP_ROOT = Path("/home/dream/.cache/dream_pose_validation/FoundationPose")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-config", type=Path)
    parser.add_argument(
        "--allow-deferred-target-bootstrap",
        action="store_true",
        help=(
            "Accept runtime fine-inspection bundles as the FoundationPose "
            "bootstrap authority instead of a pre-existing fixed-count file."
        ),
    )
    parser.add_argument("--robot-camera-config", type=Path)
    parser.add_argument("--allow-unvalidated-camera-extrinsic", action="store_true")
    parser.add_argument("--map-reference-alignment", type=Path)
    parser.add_argument("--sim-map-calibration", type=Path)
    parser.add_argument("--live-map-session-contract", type=Path)
    parser.add_argument("--depth-recovery-support-surface", type=Path)
    parser.add_argument("--foundationpose-root", type=Path, default=DEFAULT_FP_ROOT)
    parser.add_argument("--nvblox-container", default="dream_nvblox_runtime")
    parser.add_argument(
        "--session-local-fine-twin",
        action="store_true",
        help=(
            "Validate the no-relocalization startup-immediate fine/twin mode. "
            "This mode uses the current FAST-LIO frame and needs neither a "
            "reviewed map alignment nor an external sim-map calibration."
        ),
    )
    parser.add_argument("--output", type=Path)
    readiness = parser.add_mutually_exclusive_group()
    readiness.add_argument("--require-config-ready", action="store_true")
    readiness.add_argument("--require-live-ready", action="store_true")
    return parser.parse_args()


def result(ok: bool, detail: Any, *, blocker: str | None = None) -> dict[str, Any]:
    value = {"ok": bool(ok), "detail": detail}
    if blocker is not None:
        value["blocker"] = blocker
    return value


def capture_check(function: Callable[[], Any], *, blocker: str) -> dict[str, Any]:
    try:
        return result(True, function())
    except Exception as exc:  # each failed gate belongs in the report
        return result(
            False,
            {"error_type": type(exc).__name__, "error": str(exc)},
            blocker=blocker,
        )


def command_check(command: list[str], *, timeout_sec: float = 30.0) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except Exception as exc:
        return result(False, {"error_type": type(exc).__name__, "error": str(exc)})
    output = completed.stdout.strip()
    return result(
        completed.returncode == 0,
        {"returncode": completed.returncode, "output_tail": output[-2000:]},
    )


def env_probe(name: str, imports: str) -> dict[str, Any]:
    python = CONDA_ROOT / name / "bin/python"
    if not python.is_file():
        return result(False, f"missing Python: {python}")
    code = (
        f"{imports}; import torch; "
        "assert torch.cuda.is_available(); "
        "print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
    )
    return command_check([str(python), "-c", code], timeout_sec=45.0)


def check_ports(ports: list[int]) -> dict[str, Any]:
    occupied: list[int] = []
    for port in ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
            except OSError:
                occupied.append(port)
    return result(not occupied, {"checked": ports, "occupied": occupied})


def endpoint_port(environment_name: str, default: str) -> int:
    value = os.environ.get(environment_name, default).strip()
    try:
        port = int(value.rsplit(":", 1)[1])
    except (IndexError, ValueError) as exc:
        raise ValueError(f"invalid {environment_name} endpoint: {value!r}") from exc
    if not 1 <= port <= 65535:
        raise ValueError(f"invalid {environment_name} port: {port}")
    return port


def check_asset() -> dict[str, Any]:
    registry_path = ROOT / "configs/twin/assets.coke_can_demo.json"
    asset = AssetRegistry.load(registry_path).get("coke_can_v1")
    asset.require_production_ready()
    return {
        "asset_id": asset.asset_id,
        "readiness": asset.readiness,
        "registration_mesh": str(asset.registration_mesh),
        "visual_usd": str(asset.visual_usd),
        "canonical_size_m": list(asset.canonical_size_m or ()),
    }


def check_target(path: Path | None) -> Any:
    if path is None:
        raise FileNotFoundError(
            "target bundle is created from the first live operation RGB-D frame"
        )
    source = path.expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    targets = payload.get("targets") if isinstance(payload, dict) else None
    if not isinstance(targets, list) or not 1 <= len(targets) <= 32:
        raise ValueError("target bundle must contain between one and 32 targets")
    ids: list[str] = []
    for target in targets:
        object_id = str(target.get("object_id") or "")
        if not object_id:
            raise ValueError("target has no object_id")
        ids.append(object_id)
        for key in ("mesh_path", "initial_mask_path"):
            raw = Path(str(target.get(key) or "")).expanduser()
            value = raw if raw.is_absolute() else source.parent / raw
            if not value.resolve().is_file():
                raise FileNotFoundError(f"target {object_id} {key} missing: {value}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate target IDs: {ids}")
    bootstrap = load_bootstrap_frame(source, expected_width=640, expected_height=360)
    if bootstrap is None:
        raise ValueError("target bundle has no exact-frame bootstrap contract")
    return {"path": str(source), "target_count": len(ids), "object_ids": ids}


def check_camera(path: Path | None, *, allow_unvalidated: bool = False) -> Any:
    if path is None:
        raise FileNotFoundError("surveyed G1 base_T_camera YAML was not supplied")
    value = load_g1_camera_extrinsic(path, allow_unvalidated=allow_unvalidated)
    return value.to_dict()


def check_map_alignment(path: Path | None) -> Any:
    if path is None:
        raise FileNotFoundError("surveyed map_T_odom JSON was not supplied")
    value = MapReferenceAlignment.load(path.expanduser().resolve())
    if value.readiness != "surveyed":
        raise ValueError(f"map-reference readiness is {value.readiness!r}")
    return value.to_dict()


def check_sim_calibration(path: Path | None) -> Any:
    if path is None:
        raise FileNotFoundError("surveyed sim_T_map JSON was not supplied")
    value = SimMapCalibration.load(path.expanduser().resolve())
    if value.readiness not in {"surveyed", "identity_by_construction"}:
        raise ValueError(f"sim-map readiness is {value.readiness!r}")
    return value.to_dict()


def check_live_map_session(
    path: Path | None,
    camera_path: Path | None,
    *,
    allow_unvalidated_camera: bool = False,
) -> Any:
    if path is None:
        raise FileNotFoundError("live map-session contract was not supplied")
    contract = LiveMapSessionContract.load(path.expanduser().resolve())
    camera = (
        load_g1_camera_extrinsic(
            camera_path, allow_unvalidated=allow_unvalidated_camera
        )
        if camera_path
        else None
    )
    if camera is None:
        raise FileNotFoundError("camera calibration is required by the live map session")
    if camera.base_frame_id != contract.base_frame_id:
        raise ValueError(
            f"camera base frame {camera.base_frame_id!r} does not match "
            f"session base frame {contract.base_frame_id!r}"
        )
    derived_sim = SimMapCalibration.load(path.expanduser().resolve())
    if derived_sim.readiness != "identity_by_construction":
        raise ValueError("live session did not produce identity-by-construction sim alignment")
    return {
        **contract.to_dict(),
        "camera_base_frame_match": True,
        "derived_sim_alignment": derived_sim.to_dict(),
    }


def check_support_surface(path: Path | None) -> Any:
    if path is None:
        raise FileNotFoundError("surveyed map-frame table support geometry was not supplied")
    source = path.expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "dream/support-surface/v1":
        raise ValueError("unsupported support-surface schema")
    if payload.get("readiness") != "surveyed":
        raise ValueError(f"support-surface readiness is {payload.get('readiness')!r}")
    if payload.get("frame_id") != "map":
        raise ValueError("support surface must be expressed in map")
    center = payload.get("center_xy_m")
    if not isinstance(center, list) or len(center) != 2:
        raise ValueError("center_xy_m must contain two values")
    center_values = [float(value) for value in center]
    shape = str(payload.get("footprint_shape") or "rectangle")
    if shape == "circle":
        radius = float(payload["radius_m"])
        if not math.isfinite(radius) or not 0.125 <= radius <= 3.0:
            raise ValueError("circular table radius must remain within [0.125, 3.0] m")
        footprint_values = [radius]
    elif shape == "rectangle":
        size = payload.get("size_xy_m")
        if not isinstance(size, list) or len(size) != 2:
            raise ValueError("size_xy_m must contain two values")
        size_values = [float(value) for value in size]
        if any(value < 0.25 or value > 3.0 for value in size_values):
            raise ValueError("table XY size must remain within [0.25, 3.0] m")
        footprint_values = size_values
    else:
        raise ValueError(f"unsupported support footprint_shape: {shape!r}")
    surface_z = float(payload["surface_z_m"])
    maximum_height = float(payload.get("maximum_height_above_support_m", 0.75))
    if not all(
        math.isfinite(value)
        for value in center_values + footprint_values + [surface_z, maximum_height]
    ):
        raise ValueError("support geometry must contain only finite values")
    if maximum_height <= 0.0 or maximum_height > 2.0:
        raise ValueError("maximum recovery height must remain within (0, 2.0] m")
    return {"path": str(source), "surface": payload}


def main() -> int:
    args = parse_args()
    if args.session_local_fine_twin:
        runtime_ports = [
            56020,
            9876,
            9877,
            int(os.environ.get("RGBD_RELAY_PORT", "26120")),
            int(os.environ.get("RGBD_CONTROL_PORT", "26121")),
            int(os.environ.get("G1_FK_PORT", "26031")),
            endpoint_port("RGBD_FANOUT_ENDPOINT", "tcp://127.0.0.1:26122"),
            endpoint_port("FOUNDATIONPOSE_STATE_ENDPOINT", "tcp://127.0.0.1:26123"),
            endpoint_port("FOUNDATIONPOSE_DIAGNOSTIC_ENDPOINT", "tcp://127.0.0.1:26124"),
            endpoint_port("TRACKED_STATE_ENDPOINT", "tcp://127.0.0.1:26125"),
            endpoint_port("MANIPULATION_BIND_ENDPOINT", "tcp://0.0.0.0:26126"),
            endpoint_port("ATTACHMENT_EVENT_ENDPOINT", "tcp://0.0.0.0:26127"),
            endpoint_port("FOUNDATIONPOSE_HEALTH_ENDPOINT", "tcp://127.0.0.1:26128"),
            endpoint_port("FAULT_BIND_ENDPOINT", "tcp://0.0.0.0:26129"),
            endpoint_port("NVBLOX_MESH_BIND_ENDPOINT", "tcp://0.0.0.0:26050"),
        ]
    else:
        runtime_ports = [
            56020, 56022, 56023, 56024, 56025, 56031, 56050,
            56110, 56120, 56122, 56123, 56124, 56125, 56126,
            56127, 56128, 56129,
        ]
    required_files = [
        ROOT / "tools/g1_manual_full_stack.py",
        ROOT / "tools/run_g1_full_twin_p4_p7.sh",
        ROOT / "tools/run_g1_active_object_twin.sh",
        ROOT / "tools/run_g1_foundationpose_operation_service.py",
        ROOT / "tools/prepare_g1_coke_targets_from_latest_frame.py",
        ROOT / "deploy/nvblox/run_g1_nvblox_node.sh",
    ]
    offline = {
        "required_code": result(
            all(path.is_file() for path in required_files),
            {
                "present": [str(path) for path in required_files if path.is_file()],
                "missing": [str(path) for path in required_files if not path.is_file()],
            },
        ),
        "coke_asset": capture_check(
            check_asset, blocker="repair the metric Coke asset registry"
        ),
        "dream_cuda": env_probe("dream", "import cv2, zmq, rerun"),
        "dream_det_cuda": env_probe("dream_det", "import cv2, transformers"),
        "foundationpose_cuda": env_probe(
            "foundationpose", "import cv2, nvdiffrast.torch, trimesh"
        ),
        "isaacsim_packages": command_check(
            [
                str(CONDA_ROOT / "isaacsim51/bin/python"),
                "-c",
                (
                    "import importlib.util, torch; "
                    "assert importlib.util.find_spec('isaacsim'); "
                    "assert importlib.util.find_spec('omnigibson'); "
                    "assert torch.cuda.is_available(); "
                    "print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
                ),
            ],
            timeout_sec=45.0,
        ),
        "foundationpose_repository": result(
            (args.foundationpose_root / "estimater.py").is_file()
            and (args.foundationpose_root / "mycpp/build").is_dir(),
            str(args.foundationpose_root.expanduser().resolve()),
        ),
        "nvblox_container": command_check(
            [
                "docker",
                "exec",
                args.nvblox_container,
                "bash",
                "-lc",
                "test -f /workspaces/isaac_ros-dev/DREAM/deploy/nvblox/run_g1_nvblox_node.sh && nvidia-smi -L",
            ],
            timeout_sec=20.0,
        ),
        "runtime_ports_free": check_ports(sorted(set(runtime_ports))),
        "ros_humble": result(
            Path("/opt/ros/humble/setup.bash").is_file(), "/opt/ros/humble/setup.bash"
        ),
        "docker_cli": result(shutil.which("docker") is not None, shutil.which("docker")),
    }
    live = {
        "target_bootstrap": (
            result(
                True,
                {
                    "mode": "deferred_dynamic_fine_inspection",
                    "count_policy": "discover_1_to_32_without_expected_count",
                },
            )
            if args.allow_deferred_target_bootstrap
            else capture_check(
                lambda: check_target(args.target_config),
                blocker="capture one atomic 640x360 operation frame and run Coke detection",
            )
        ),
        "g1_camera_extrinsic": capture_check(
            lambda: check_camera(
                args.robot_camera_config,
                allow_unvalidated=args.allow_unvalidated_camera_extrinsic,
            ),
            blocker="physically recalibrate the moved D435i mount in complete 6DoF",
        ),
        "live_map_session": capture_check(
            lambda: check_live_map_session(
                args.live_map_session_contract,
                args.robot_camera_config,
                allow_unvalidated_camera=args.allow_unvalidated_camera_extrinsic,
            ),
            blocker=(
                "create a map-authoritative session contract and make its base "
                "frame match base_T_camera"
            ),
        ),
        "map_reference_alignment": capture_check(
            lambda: check_map_alignment(args.map_reference_alignment),
            blocker="survey map_T_odom after G1 relocalization",
        ),
        "sim_map_calibration": capture_check(
            lambda: check_sim_calibration(args.sim_map_calibration),
            blocker="survey at least three non-collinear map/simulator landmarks",
        ),
        "depth_recovery_support_surface": capture_check(
            lambda: check_support_surface(args.depth_recovery_support_surface),
            blocker=(
                "export the detected table center, XY size and top height in map "
                "for FoundationPose drift recovery"
            ),
        ),
        "g1_network_and_topics": result(
            False,
            "not checked while G1 is powered off",
            blocker="run live preflight after G1 starts",
        ),
        "source_host_clock_sync": result(
            False,
            "requires packets from both G1 and workstation",
            blocker="measure clock offset/drift during live operation stream",
        ),
        "independent_pose_truth": result(
            False,
            "not supplied",
            blocker="use a surveyed fixture, AprilTag board, or mocap for real pose accuracy",
        ),
    }
    offline_ready = all(value["ok"] for value in offline.values())
    config_keys = ["target_bootstrap", "g1_camera_extrinsic"]
    if args.session_local_fine_twin:
        pass
    elif args.live_map_session_contract is not None:
        config_keys.append("live_map_session")
    else:
        config_keys.extend(["map_reference_alignment", "sim_map_calibration"])
    if args.depth_recovery_support_surface is not None:
        config_keys.append("depth_recovery_support_surface")
    config_ready = offline_ready and all(live[key]["ok"] for key in config_keys)
    live_ready = offline_ready and all(value["ok"] for value in live.values())
    report = {
        "schema_version": "dream/g1-mainline-readiness/v1",
        "offline_ready": offline_ready,
        "configuration_ready": config_ready,
        "configuration_required_checks": config_keys,
        "live_ready": live_ready,
        "g1_contact_attempted": False,
        "validation_mode": (
            "session_local_startup_immediate_fine_twin"
            if args.session_local_fine_twin
            else "reviewed_or_map_authoritative"
        ),
        "offline_checks": offline,
        "live_only_checks": live,
        "next_action": (
            "start G1 and resolve the runtime-only gates"
            if config_ready and not live_ready
            else "supply and validate the listed live configuration files"
            if offline_ready and not config_ready
            else "repair failed workstation checks"
            if not offline_ready
            else "ready for live formal acceptance"
        ),
    }
    rendered = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if args.output is not None:
        output = args.output.expanduser().resolve()
        if output.exists():
            raise FileExistsError(f"refusing existing output: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    ready = (
        live_ready
        if args.require_live_ready
        else config_ready
        if args.require_config_ready
        else offline_ready
    )
    return 0 if ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
