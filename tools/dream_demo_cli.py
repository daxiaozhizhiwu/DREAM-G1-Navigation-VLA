#!/usr/bin/env python3
"""Unified lifecycle entry point for the DREAM baseline-to-incremental demo."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/demo/g1_s2_demo.example.yaml"
_MANAGED_PROCESSES: dict[int, subprocess.Popen[bytes]] = {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("doctor", help="Validate configuration and required local files.")

    new_session = subparsers.add_parser("new-session", help="Create one isolated incremental run.")
    new_session.add_argument("--name", default="demo")

    start = subparsers.add_parser("start", help="Create/reuse a run and start all integration services.")
    start.add_argument("--name", default="demo")
    start.add_argument("--session", default="", help="Reuse an existing incremental session directory.")
    start.add_argument("--simulate-navigation", action="store_true", help="Offline mode: do not launch Nav2 or move hardware.")

    subparsers.add_parser("status", help="Show process and HTTP endpoint status.")
    subparsers.add_parser("mapping-start", help="Ask the orchestrator to start DREAM live mapping.")
    subparsers.add_parser("mapping-stop", help="Ask the orchestrator to stop DREAM live mapping.")
    subparsers.add_parser("stop", help="Stop mapping and all managed services.")

    verify = subparsers.add_parser("verify", help="Verify the immutable baseline after a run.")
    verify.add_argument("--session", default="")
    return parser.parse_args()


def load_config(path: str | Path) -> tuple[Path, dict[str, Any]]:
    config_path = Path(path).expanduser().resolve()
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError("demo config must be a YAML mapping")
    return config_path, payload


def section(config: Mapping[str, Any], name: str) -> dict[str, Any]:
    value = config.get(name) or {}
    if not isinstance(value, dict):
        raise ValueError(f"config section {name!r} must be a mapping")
    return dict(value)


def configured_path(config: Mapping[str, Any], section_name: str, key: str) -> Path:
    value = section(config, section_name).get(key)
    if not value:
        raise ValueError(f"missing config value: {section_name}.{key}")
    return Path(str(value)).expanduser().resolve()


def runtime_state_path(config: Mapping[str, Any]) -> Path:
    return configured_path(config, "paths", "runtime_state")


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(dict(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def shell_env_line(name: str, value: str) -> str:
    return f"export {name}={shlex.quote(value)}"


def write_current_env(config: Mapping[str, Any], session: Path) -> Path:
    paths = section(config, "paths")
    robot = section(config, "robot")
    relation_dir = session / "relation_result"
    relation_dir.mkdir(parents=True, exist_ok=True)
    env_path = configured_path(config, "paths", "current_env")
    values = {
        "G1_INCREMENTAL_SESSION": str(session / "incremental_session.json"),
        "OUT": str(session),
        "REL": str(relation_dir),
        "CLASS_FILE": str(Path(str(paths["class_file"])).expanduser().resolve()),
        "G1_ROBOT_IP": str(robot.get("capture_host") or ""),
    }
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(shell_env_line(key, value) for key, value in values.items()) + "\n", encoding="utf-8")
    return env_path


def create_session(config: Mapping[str, Any], name: str) -> Path:
    baseline = configured_path(config, "paths", "baseline_package")
    runs_root = configured_path(config, "paths", "runs_root")
    session = runs_root / f"run_{datetime.now():%Y%m%d_%H%M%S_%f}_{name.strip().replace(' ', '_')}"
    command = [
        sys.executable,
        str(ROOT / "tools/prepare_g1_incremental_session.py"),
        "--baseline-package",
        str(baseline),
        "--output-dir",
        str(session),
        "--session-name",
        name,
        "--fine-grained-policy",
        "reinspect",
        "--resume-pose-mode",
        "auto_relocalize",
    ]
    subprocess.run(command, cwd=ROOT, check=True)
    env_path = write_current_env(config, session)
    print(f"[demo] incremental session: {session}")
    print(f"[demo] runtime environment: {env_path}")
    return session


def current_session(config: Mapping[str, Any], explicit: str = "") -> Path:
    if explicit:
        session = Path(explicit).expanduser().resolve()
    else:
        state_path = runtime_state_path(config)
        if not state_path.is_file():
            raise FileNotFoundError("no active demo state; pass --session or run start/new-session first")
        session = Path(str(read_json(state_path)["session_dir"])).resolve()
    if not (session / "incremental_session.json").is_file():
        raise FileNotFoundError(session / "incremental_session.json")
    return session


def http_json(url: str, payload: Mapping[str, Any] | None = None, timeout: float = 2.0) -> dict[str, Any]:
    request = Request(
        url,
        data=(json.dumps(dict(payload)).encode("utf-8") if payload is not None else None),
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    with urlopen(request, timeout=timeout) as response:
        body = response.read()
        return json.loads(body.decode("utf-8")) if body else {}


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


def start_process(name: str, command: list[str], log_path: Path, *, env: Mapping[str, str] | None = None) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("ab", buffering=0)
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        env=dict(env) if env is not None else None,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    _MANAGED_PROCESSES[process.pid] = process
    log.close()
    return {"name": name, "pid": process.pid, "command": command, "log": str(log_path)}


def real_adapter_command(config: Mapping[str, Any], session: Path) -> list[str]:
    nav = section(config, "navigation")
    source_script = ROOT / "tools/s2_nav2_source_env.sh"
    command = [
        "/usr/bin/python3",
        str(ROOT / "tools/s2_nav2_http_adapter.py"),
        "--host",
        str(nav.get("adapter_host", "127.0.0.1")),
        "--port",
        str(int(nav.get("adapter_port", 5102))),
        "--frame-id",
        str(nav.get("frame_id", "map")),
        "--action-name",
        str(nav.get("action_name", "/navigate_to_pose")),
        "--state-file",
        str(session / "navigation_automation/s2_nav2_adapter_state.json"),
        "--result-callback-url",
        str(nav.get("orchestrator_advertised_url", "http://127.0.0.1:8001")).rstrip("/")
        + "/v1/navigation/result",
    ]
    quoted = " ".join(shlex.quote(item) for item in command)
    shell = (
        f"export S2_NAV2_WS={shlex.quote(str(nav.get('nav2_workspace', '/opt/dream-workspace/nav2_ws')))}; "
        f"export S2_ROS_DOMAIN_ID={shlex.quote(str(nav.get('ros_domain_id', 0)))}; "
        f"source {shlex.quote(str(source_script))}; exec {quoted}"
    )
    return ["bash", "-lc", shell]


def start_services(config: Mapping[str, Any], session: Path, *, simulate_navigation: bool) -> dict[str, Any]:
    state_path = runtime_state_path(config)
    if state_path.is_file():
        old = read_json(state_path)
        alive = [item for item in old.get("processes", []) if process_alive(int(item.get("pid", 0)))]
        if alive:
            raise RuntimeError(f"demo services are already running: {[item['name'] for item in alive]}")
    write_current_env(config, session)
    nav = section(config, "navigation")
    world = section(config, "world_state")
    mapping = section(config, "mapping")
    lidar = section(config, "lidar_mapping")
    inspection = section(config, "inspection")
    logs = session / "logs/services"
    processes: list[dict[str, Any]] = []
    managed_lidar = False

    if not simulate_navigation and bool(lidar.get("manage_live_mapper", False)):
        lidar_env = dict(os.environ)
        lidar_env.update(
            S2_NETWORK_INTERFACE=str(lidar.get("network_interface", "eno1")),
            S2_HOST_CIDR=str(lidar.get("host_cidr", "192.168.127.100/24")),
            S2_CONTROLLER_IP=str(lidar.get("controller_ip", "192.168.127.10")),
            S2_ROS_DOMAIN_ID=str(nav.get("ros_domain_id", 0)),
            S2_CLOUD_FRAME_MODE=str(lidar.get("cloud_frame_mode", "base")),
            S2_LIDAR_OUTPUT_DIR=str(session / "overlays/navigation/s2_lidar_live"),
        )
        subprocess.run(
            ["bash", str(ROOT / "tools/s2_lidar_mapping.sh"), "start-registered-cloud"],
            cwd=ROOT,
            env=lidar_env,
            check=True,
        )
        managed_lidar = True

    if not simulate_navigation and bool(nav.get("launch_nav2_stack", True)):
        nav_env = dict(os.environ)
        nav_env.update(
            S2_NAV2_WS=str(nav.get("nav2_workspace", "/opt/dream-workspace/nav2_ws")),
            S2_ROS_DOMAIN_ID=str(nav.get("ros_domain_id", 0)),
            S2_NAV2_USE_RVIZ="true" if nav.get("nav2_use_rviz", True) else "false",
            S2_NAV2_ENABLE_MOTION="true" if nav.get("enable_motion", True) else "false",
        )
        processes.append(
            start_process(
                "s2_nav2",
                ["bash", str(ROOT / "tools/s2_nav2_navigation.sh")],
                logs / "s2_nav2.log",
                env=nav_env,
            )
        )

    orchestrator_url = str(nav.get("orchestrator_advertised_url", "http://127.0.0.1:8001")).rstrip("/")
    adapter_url = str(nav.get("adapter_advertised_url", "http://127.0.0.1:5102")).rstrip("/")
    orchestrator_command = [
        sys.executable,
        str(ROOT / "tools/g1_demo_orchestrator.py"),
        "--output-dir",
        str(session),
        "--host",
        str(nav.get("orchestrator_host", "0.0.0.0")),
        "--port",
        str(int(nav.get("orchestrator_port", 8001))),
        "--navigation-url",
        adapter_url,
        "--navigation-cancel-path",
        "/cancel",
        "--mapping-command-file",
        str(Path(str(mapping.get("command_file", ROOT / "tools/run_g1_mapping_demo.sh"))).expanduser().resolve()),
    ]
    processes.append(start_process("dream_orchestrator", orchestrator_command, logs / "orchestrator.log"))
    time.sleep(0.2)

    if simulate_navigation:
        adapter_command = [
            sys.executable,
            str(ROOT / "tools/s2_nav2_http_adapter.py"),
            "--host",
            str(nav.get("adapter_host", "127.0.0.1")),
            "--port",
            str(int(nav.get("adapter_port", 5102))),
            "--state-file",
            str(session / "navigation_automation/s2_nav2_adapter_state.json"),
            "--result-callback-url",
            orchestrator_url + "/v1/navigation/result",
            "--simulate",
        ]
    else:
        adapter_command = real_adapter_command(config, session)
    processes.append(start_process("s2_nav2_http_adapter", adapter_command, logs / "nav2_adapter.log"))

    session_manifest = read_json(session / "incremental_session.json")
    baseline_map = session_manifest.get("baseline_navigation_map") or {}
    initial_pose_path = session / "nav_map_latest.json"
    if not initial_pose_path.exists():
        write_json(
            initial_pose_path,
            {
                "schema_version": "dream_navigation_state/v1",
                "frame_id": "map",
                "map_session_id": session.name,
                "pose_valid": False,
                "robot_xyt": None,
                "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "source": "baseline_startup_without_live_localization",
            },
        )
    world_command = [
        sys.executable,
        str(ROOT / "tools/serve_fqplanner_world_state.py"),
        "--run-dir",
        str(session),
        "--host",
        str(world.get("host", "0.0.0.0")),
        "--port",
        str(int(world.get("port", 8000))),
        "--base-url",
        str(world.get("advertised_base_url", "http://127.0.0.1:8000")),
        "--nav-url",
        orchestrator_url,
        "--pose-stale-sec",
        str(float(world.get("pose_stale_sec", 2.0))),
    ]
    if baseline_map.get("yaml"):
        world_command += ["--map-yaml", str(baseline_map["yaml"])]
    if baseline_map.get("pgm"):
        world_command += ["--map-pgm", str(baseline_map["pgm"])]
    processes.append(start_process("fqplanner_world_state", world_command, logs / "world_state.log"))

    warnings: list[str] = []
    if bool(inspection.get("enabled", False)):
        inspection_command = Path(
            str(inspection.get("command_file", ROOT / "tools/run_g1_fine_inspection_demo.sh"))
        ).expanduser().resolve()
        if not os.environ.get("DASHSCOPE_API_KEY"):
            warnings.append(
                "fine inspection was not started because DASHSCOPE_API_KEY is empty; "
                "export it before `start` to include the continuous inspection worker"
            )
        else:
            processes.append(
                start_process(
                    "fine_inspection",
                    ["bash", str(inspection_command)],
                    logs / "fine_inspection.log",
                )
            )

    state = {
        "schema_version": "dream_demo_services/v1",
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "session_dir": str(session),
        "simulate_navigation": simulate_navigation,
        "orchestrator_url": orchestrator_url,
        "adapter_url": adapter_url,
        "world_state_url": str(world.get("advertised_base_url", "http://127.0.0.1:8000")).rstrip("/"),
        "managed_lidar_mapping": managed_lidar,
        "warnings": warnings,
        "processes": processes,
    }
    write_json(state_path, state)
    write_json(session / "logs/services/services_state.json", state)
    print(json.dumps(service_status(config), indent=2, ensure_ascii=False))
    return state


def endpoint_status(url: str) -> dict[str, Any]:
    try:
        payload = http_json(url, timeout=1.0)
        return {"reachable": True, "response": payload}
    except HTTPError as exc:
        return {"reachable": True, "http_status": exc.code, "error": exc.reason}
    except Exception as exc:
        return {"reachable": False, "error": repr(exc)}


def service_status(config: Mapping[str, Any]) -> dict[str, Any]:
    state_path = runtime_state_path(config)
    if not state_path.is_file():
        return {"ok": False, "message": "no runtime state", "state_file": str(state_path)}
    state = read_json(state_path)
    processes = [
        {**item, "alive": process_alive(int(item.get("pid", 0)))}
        for item in state.get("processes", [])
    ]
    endpoints = {
        "orchestrator": endpoint_status(str(state["orchestrator_url"]) + "/v1/status"),
        "navigation_adapter": endpoint_status(str(state["adapter_url"]) + "/status"),
        "world_map": endpoint_status(str(state["world_state_url"]) + "/nav_map_latest.json"),
    }
    return {
        "ok": all(item["alive"] for item in processes) and endpoints["orchestrator"]["reachable"],
        "session_dir": state.get("session_dir"),
        "simulate_navigation": state.get("simulate_navigation"),
        "processes": processes,
        "endpoints": endpoints,
    }


def stop_services(config: Mapping[str, Any]) -> dict[str, Any]:
    state_path = runtime_state_path(config)
    if not state_path.is_file():
        return {"ok": True, "message": "no managed services"}
    state = read_json(state_path)
    try:
        http_json(str(state["orchestrator_url"]) + "/v1/mapping/stop", {}, timeout=2.0)
    except Exception:
        pass
    stopped = []
    for item in reversed(state.get("processes", [])):
        pid = int(item.get("pid", 0))
        if process_alive(pid):
            try:
                os.killpg(pid, signal.SIGINT)
            except OSError:
                pass
        stopped.append({"name": item.get("name"), "pid": pid})
    deadline = time.time() + 4.0
    while time.time() < deadline and any(process_alive(item["pid"]) for item in stopped):
        time.sleep(0.1)
    for item in stopped:
        if process_alive(item["pid"]):
            try:
                os.killpg(item["pid"], signal.SIGTERM)
            except OSError:
                pass
    for item in stopped:
        process = _MANAGED_PROCESSES.pop(item["pid"], None)
        if process is not None:
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
    if state.get("managed_lidar_mapping"):
        lidar = section(config, "lidar_mapping")
        nav = section(config, "navigation")
        lidar_env = dict(os.environ)
        lidar_env.update(
            S2_NETWORK_INTERFACE=str(lidar.get("network_interface", "eno1")),
            S2_HOST_CIDR=str(lidar.get("host_cidr", "192.168.127.100/24")),
            S2_CONTROLLER_IP=str(lidar.get("controller_ip", "192.168.127.10")),
            S2_ROS_DOMAIN_ID=str(nav.get("ros_domain_id", 0)),
            S2_LIDAR_OUTPUT_DIR=str(Path(str(state["session_dir"])) / "overlays/navigation/s2_lidar_live"),
        )
        subprocess.run(
            ["bash", str(ROOT / "tools/s2_lidar_mapping.sh"), "stop"],
            cwd=ROOT,
            env=lidar_env,
            check=False,
        )
    state_path.unlink(missing_ok=True)
    return {"ok": True, "stopped": stopped}


def doctor(config: Mapping[str, Any]) -> dict[str, Any]:
    checks = {}
    for label, path in {
        "baseline_package": configured_path(config, "paths", "baseline_package"),
        "class_file": configured_path(config, "paths", "class_file"),
        "mapping_command": configured_path(config, "mapping", "command_file"),
        "nav2_workspace_setup": Path(str(section(config, "navigation").get("nav2_workspace", ""))) / "install/setup.bash",
    }.items():
        checks[label] = {"path": str(path), "exists": path.exists()}
    return {"ok": all(value["exists"] for value in checks.values()), "checks": checks}


def main() -> None:
    args = parse_args()
    _config_path, config = load_config(args.config)
    if args.command == "doctor":
        result = doctor(config)
    elif args.command == "new-session":
        result = {"ok": True, "session_dir": str(create_session(config, args.name))}
    elif args.command == "start":
        session = current_session(config, args.session) if args.session else create_session(config, args.name)
        result = start_services(config, session, simulate_navigation=args.simulate_navigation)
    elif args.command == "status":
        result = service_status(config)
    elif args.command in {"mapping-start", "mapping-stop"}:
        state = read_json(runtime_state_path(config))
        suffix = "/v1/mapping/start" if args.command == "mapping-start" else "/v1/mapping/stop"
        result = http_json(str(state["orchestrator_url"]) + suffix, {}, timeout=5.0)
    elif args.command == "stop":
        result = stop_services(config)
    elif args.command == "verify":
        session = current_session(config, args.session)
        subprocess.run(
            [sys.executable, str(ROOT / "tools/verify_incremental_session.py"), "--session-dir", str(session)],
            cwd=ROOT,
            check=True,
        )
        result = {"ok": True, "session_dir": str(session)}
    else:
        raise RuntimeError(args.command)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not result.get("ok", False):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
