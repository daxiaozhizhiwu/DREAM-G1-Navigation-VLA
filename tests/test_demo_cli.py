from __future__ import annotations

import json
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from dream.baseline import build_baseline_package  # noqa: E402
from dream_demo_cli import create_session, http_json, service_status, start_services, stop_services  # noqa: E402


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class DemoCliTest(unittest.TestCase):
    def make_config(self, root: Path) -> dict:
        source = root / "source"
        source.mkdir()
        (source / "semantic_map.pkl").write_bytes(b"semantic")
        graph = source / "total_scene_graph_latest.json"
        graph.write_text(
            json.dumps(
                {
                    "nodes": {
                        "floor_0": {"node_id": "floor_0", "class_name": "floor", "children": ["table_1"]},
                        "table_1": {
                            "node_id": "table_1",
                            "class_name": "table",
                            "parent_id": "floor_0",
                            "children": [],
                            "bbox_min": [-0.5, -0.4, 0.0],
                            "bbox_max": [0.5, 0.4, 0.8],
                        },
                    },
                    "edges": [{"parent_id": "floor_0", "child_id": "table_1"}],
                }
            ),
            encoding="utf-8",
        )
        pgm = source / "map.pgm"
        cv2.imwrite(str(pgm), np.full((80, 100), 254, np.uint8))
        map_yaml = source / "map.yaml"
        map_yaml.write_text(
            yaml.safe_dump({"image": str(pgm), "resolution": 0.05, "origin": [-2.5, -2.0, 0.0]}),
            encoding="utf-8",
        )
        baseline = root / "baseline"
        build_baseline_package(
            baseline,
            assets={
                "semantic_map": source / "semantic_map.pkl",
                "scene_graph": graph,
                "nav_map_yaml": map_yaml,
                "nav_map_pgm": pgm,
            },
        )
        orchestrator_port, adapter_port, world_port = free_port(), free_port(), free_port()
        return {
            "paths": {
                "baseline_package": str(baseline),
                "runs_root": str(root / "runs"),
                "current_env": str(root / "current.env"),
                "runtime_state": str(root / "services.json"),
                "class_file": str(ROOT / "configs/scene_graph/household_classes.txt"),
            },
            "robot": {"capture_host": "127.0.0.1"},
            "navigation": {
                "launch_nav2_stack": False,
                "adapter_host": "127.0.0.1",
                "adapter_port": adapter_port,
                "adapter_advertised_url": f"http://127.0.0.1:{adapter_port}",
                "orchestrator_host": "127.0.0.1",
                "orchestrator_port": orchestrator_port,
                "orchestrator_advertised_url": f"http://127.0.0.1:{orchestrator_port}",
            },
            "world_state": {
                "host": "127.0.0.1",
                "port": world_port,
                "advertised_base_url": f"http://127.0.0.1:{world_port}",
            },
            "mapping": {"command_file": str(ROOT / "tools/run_g1_mapping_demo.sh")},
            "inspection": {"enabled": False},
            "lidar_mapping": {"manage_live_mapper": False},
        }

    def test_simulated_services_complete_brain_goal(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config = self.make_config(Path(temporary))
            session = create_session(config, "test")
            try:
                state = start_services(config, session, simulate_navigation=True)
                deadline = time.time() + 5
                while time.time() < deadline:
                    status = service_status(config)
                    if status.get("endpoints", {}).get("orchestrator", {}).get("reachable"):
                        break
                    time.sleep(0.05)
                result = http_json(
                    state["orchestrator_url"] + "/nav",
                    {"x": 0.2, "y": 0.1, "target_yaw": 0.0, "task_id": "cli_test"},
                )
                self.assertTrue(result["accepted"])
                history = []
                deadline = time.time() + 5
                while time.time() < deadline:
                    payload = http_json(state["orchestrator_url"] + "/v1/status")
                    history = payload["navigation"]["history"]
                    if history and history[-1]["status"] == "SUCCEEDED":
                        break
                    time.sleep(0.05)
                self.assertEqual("SUCCEEDED", history[-1]["status"])
                deadline = time.time() + 8
                manifest = session / "fqplanner_export/manifest.json"
                while time.time() < deadline and not manifest.is_file():
                    time.sleep(0.05)
                self.assertTrue(manifest.is_file())
            finally:
                stopped = stop_services(config)
                self.assertTrue(stopped["ok"])


if __name__ == "__main__":
    unittest.main()
