from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.integration.fqplanner import (  # noqa: E402
    FQPlannerPublisher,
    create_compatibility_server,
    normalize_scene_graph,
    start_pose_exporter,
)


def write_pgm(path: Path, image: np.ndarray) -> None:
    height, width = image.shape
    with path.open("wb") as handle:
        handle.write(f"P5\n{width} {height}\n255\n".encode("ascii"))
        handle.write(image.astype(np.uint8).tobytes())


def graph_payload(table_id: str = "table_tmp", cup_ids: tuple[str, ...] = ()) -> dict:
    nodes = {
        "floor_0": {
            "node_id": "floor_0",
            "object_id": None,
            "class_name": "floor",
            "parent_id": None,
            "children": [table_id],
            "center": [0.0, 0.0, 0.0],
        },
        table_id: {
            "node_id": table_id,
            "object_id": table_id,
            "class_name": "table",
            "parent_id": "floor_0",
            "parent_relation": "on",
            "children": list(cup_ids),
            "center": [2.0, 1.5, 0.75],
            "bbox_min": [1.6, 1.2, 0.0],
            "bbox_max": [2.4, 1.8, 0.9],
            "confidence": 0.8,
        },
    }
    for index, cup_id in enumerate(cup_ids):
        center = [1.85 + index * 0.25, 1.5, 0.95]
        nodes[cup_id] = {
            "node_id": cup_id,
            "object_id": "cup_1",
            "class_name": "cup",
            "parent_id": table_id,
            "parent_relation": "on",
            "children": [],
            "center": center,
            "bbox_min": [center[0] - 0.03, center[1] - 0.03, center[2] - 0.05],
            "bbox_max": [center[0] + 0.03, center[1] + 0.03, center[2] + 0.05],
            "confidence": 0.7,
            "evidence": {"projection": {"method": "depth_sam2_mask_median_backprojection"}},
        }
    return {
        "graph_id": "test_graph",
        "root_id": "floor_0",
        "nodes": nodes,
        "edges": [],
    }


def add_movable_chair(graph: dict, x: float = 1.0) -> dict:
    graph["nodes"]["chair_source"] = {
        "node_id": "chair_source",
        "persistent_id": "chair_persistent_1",
        "object_id": "chair_source",
        "class_name": "chair",
        "parent_id": "floor_0",
        "center": [x, 1.0, 0.45],
        "bbox_min": [x - 0.3, 0.7, 0.0],
        "bbox_max": [x + 0.3, 1.3, 0.9],
    }
    return graph


class FQPlannerIntegrationTest(unittest.TestCase):
    def make_run(self, root: Path, cups: tuple[str, ...] = ()) -> Path:
        run_dir = root / "g1_test_session"
        run_dir.mkdir()
        image = np.full((30, 40), 254, dtype=np.uint8)
        image[[0, -1], :] = 0
        image[:, [0, -1]] = 0
        write_pgm(run_dir / "nav_map_latest.pgm", image)
        (run_dir / "nav_map_latest.yaml").write_text(
            yaml.safe_dump(
                {
                    "image": "nav_map_latest.pgm",
                    "mode": "trinary",
                    "resolution": 0.1,
                    "origin": [0.0, 0.0, 0.0],
                    "negate": 0,
                    "occupied_thresh": 0.65,
                    "free_thresh": 0.196,
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        (run_dir / "nav_map_latest.json").write_text(
            json.dumps({"robot_xyt": [1.0, 1.0, 0.2]}), encoding="utf-8"
        )
        (run_dir / "total_scene_graph_latest.json").write_text(
            json.dumps(graph_payload(cup_ids=cups)), encoding="utf-8"
        )
        return run_dir

    def publisher(self, run_dir: Path, export_dir: Path) -> FQPlannerPublisher:
        return FQPlannerPublisher(
            run_dir=run_dir,
            export_dir=export_dir,
            validation_spacing_m=0.2,
            validation_clearance_m=0.1,
            validation_min_distance_m=0.1,
            validation_max_reach_m=0.9,
            map_crop_padding_m=0.5,
        )

    def test_normalized_ids_are_unique_and_stable(self) -> None:
        registry = {
            "schema_version": "g1_fqplanner_external_id_registry/v1",
            "map_session_id": "session",
            "class_counters": {},
            "objects": [],
        }
        first, registry = normalize_scene_graph(
            graph_payload("table_source_1", ("cup_source_a", "cup_source_b")), registry
        )
        self.assertIn("table_1", first["nodes"])
        self.assertIn("cup_1", first["nodes"])
        self.assertIn("cup_2", first["nodes"])
        self.assertEqual(first["nodes"]["cup_1"]["parent_id"], "table_1")
        self.assertTrue(first["nodes"]["cup_1"]["position_valid_for_navigation"])

        second_graph = graph_payload("rebuilt_table", ("rebuilt_cup_a", "rebuilt_cup_b"))
        second_graph["nodes"]["rebuilt_table"]["center"][0] += 0.02
        second, _registry = normalize_scene_graph(second_graph, registry)
        self.assertIn("table_1", second["nodes"])
        self.assertEqual(set(second["nodes"]), set(first["nodes"]))

    def test_persistent_id_wins_over_spatial_distance(self) -> None:
        registry = {
            "schema_version": "g1_fqplanner_external_id_registry/v1",
            "map_session_id": "session",
            "class_counters": {},
            "objects": [],
        }
        first_graph = graph_payload("table_source_1")
        first_graph["nodes"]["table_source_1"]["persistent_id"] = "table_persistent_7"
        first, registry = normalize_scene_graph(first_graph, registry)
        self.assertIn("table_1", first["nodes"])

        moved_graph = graph_payload("table_rebuilt")
        moved_graph["nodes"]["table_rebuilt"]["persistent_id"] = "table_persistent_7"
        moved_graph["nodes"]["table_rebuilt"]["center"] = [8.0, 7.0, 0.75]
        moved, _registry = normalize_scene_graph(moved_graph, registry)
        self.assertIn("table_1", moved["nodes"])

    def test_publish_snapshot_and_preserve_ids_across_revisions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir = self.make_run(root, ("cup_a", "cup_b"))
            export_dir = root / "export"
            publisher = self.publisher(run_dir, export_dir)
            first = publisher.publish()
            self.assertEqual(first["world_revision"], 1)
            self.assertTrue((export_dir / "map.yaml").exists())
            self.assertTrue((export_dir / "map.pgm").read_bytes().startswith(b"P5\n"))
            self.assertEqual(yaml.safe_load((export_dir / "map.yaml").read_text())["image"], "map.pgm")
            graph1 = json.loads((export_dir / "total_scene_graph_latest.json").read_text())
            self.assertEqual(set(graph1["nodes"]), {"floor_0", "table_1", "cup_1", "cup_2"})

            for revision in range(2, 6):
                rebuilt = graph_payload(
                    f"table_rebuilt_{revision}",
                    (f"cup_rebuilt_{revision}_a", f"cup_rebuilt_{revision}_b"),
                )
                (run_dir / "total_scene_graph_latest.json").write_text(
                    json.dumps(rebuilt), encoding="utf-8"
                )
                manifest = publisher.publish()
                current = json.loads((export_dir / "total_scene_graph_latest.json").read_text())
                self.assertEqual(manifest["world_revision"], revision)
                self.assertEqual(set(current["nodes"]), set(graph1["nodes"]))
            self.assertEqual(json.loads((export_dir / "latest.json").read_text())["world_revision"], 5)

    def test_http_world_lease_keeps_map_pair_on_same_revision(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir = self.make_run(root)
            export_dir = root / "export"
            publisher = self.publisher(run_dir, export_dir)
            publisher.publish()
            revision1_pgm = (export_dir / "revisions" / "g1_test_session_r0001" / "map.pgm").read_bytes()
            server = create_compatibility_server(export_dir, host="127.0.0.1", port=0, lease_seconds=0.3)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"
            try:
                with urlopen(base + "/map.yaml") as response:
                    self.assertIn(b"image: map.pgm", response.read())
                image = np.full((30, 40), 254, dtype=np.uint8)
                image[[0, -1], :] = 0
                image[:, [0, -1]] = 0
                image[10, 10] = 0
                write_pgm(run_dir / "nav_map_latest.pgm", image)
                publisher.publish()
                with urlopen(base + "/map.pgm") as response:
                    self.assertEqual(response.read(), revision1_pgm)
                time.sleep(0.35)
                with urlopen(base + "/map.pgm") as response:
                    self.assertEqual(response.read(), (export_dir / "map.pgm").read_bytes())
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=1.0)

    def test_snapshot_rejects_stale_source_pose(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir = self.make_run(root)
            pose_path = run_dir / "nav_map_latest.json"
            old = time.time() - 10.0
            os.utime(pose_path, (old, old))
            export_dir = root / "export"
            self.publisher(run_dir, export_dir).publish()
            payload = json.loads((export_dir / "nav_map_latest.json").read_text())
            self.assertFalse(payload["pose_valid"])
            self.assertIsNone(payload["robot_xyt"])

    def test_dynamic_chair_handoff_is_versioned_and_alignment_gated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir = self.make_run(root)
            (run_dir / "total_scene_graph_latest.json").write_text(
                json.dumps(add_movable_chair(graph_payload())), encoding="utf-8"
            )
            export_dir = root / "export"
            publisher = self.publisher(run_dir, export_dir)
            first = publisher.publish()
            blocked = json.loads(
                (export_dir / "dynamic_obstacles_latest.json").read_text()
            )
            self.assertFalse(blocked["ready_for_navigation"])
            self.assertEqual("chair_persistent_1", blocked["tracks"][0]["object_id"])
            self.assertFalse(first["dynamic_obstacles_ready_for_navigation"])

            publisher = FQPlannerPublisher(
                **{
                    **publisher.__dict__,
                    "map_frame_validated": True,
                }
            )
            second = publisher.publish()
            ready = json.loads(
                (export_dir / "dynamic_obstacles_latest.json").read_text()
            )
            self.assertTrue(ready["ready_for_navigation"])
            self.assertEqual(2, ready["world_revision"])
            self.assertTrue(second["dynamic_obstacles_ready_for_navigation"])
            revision_file = (
                export_dir
                / second["revision_dir"]
                / "dynamic_obstacles_latest.json"
            )
            self.assertTrue(revision_file.is_file())

    def test_external_navigation_map_paths_are_supported(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_dir = self.make_run(root)
            external = root / "lidar"
            external.mkdir()
            image = np.full((20, 25), 254, dtype=np.uint8)
            image[[0, -1], :] = 0
            image[:, [0, -1]] = 0
            write_pgm(external / "lidar.pgm", image)
            (external / "lidar.yaml").write_text(
                yaml.safe_dump({"image": "lidar.pgm", "resolution": 0.05, "origin": [-1.0, -2.0, 0.0]}),
                encoding="utf-8",
            )
            (external / "pose.json").write_text(json.dumps({"robot_xyt": [0.0, 0.0, 0.0]}), encoding="utf-8")
            publisher = FQPlannerPublisher(
                run_dir=run_dir,
                export_dir=root / "export",
                map_yaml_path=external / "lidar.yaml",
                map_pgm_path=external / "lidar.pgm",
                pose_json_path=external / "pose.json",
                validation_clearance_m=0.1,
            )
            manifest = publisher.publish()
            self.assertEqual(manifest["source"]["map_yaml"], str(external / "lidar.yaml"))
            exported = yaml.safe_load((root / "export" / "map.yaml").read_text())
            self.assertEqual(exported["resolution"], 0.05)

    def test_pose_exporter_invalidates_stale_odom(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            export_dir = Path(temporary)
            state = {
                "value": (
                    1.0,
                    np.asarray(
                        [[1.0, 0.0, 0.0, 1.2], [0.0, 1.0, 0.0, -0.3], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                        dtype=np.float32,
                    ),
                    "udp://odom",
                )
            }
            stop, thread = start_pose_exporter(
                lambda: state["value"],
                export_dir,
                map_session_id="session",
                frequency_hz=20.0,
                stale_after_sec=0.15,
            )
            try:
                deadline = time.time() + 1.0
                payload = {}
                while time.time() < deadline:
                    pose_path = export_dir / "nav_map_latest.json"
                    if not pose_path.exists():
                        time.sleep(0.02)
                        continue
                    payload = json.loads(pose_path.read_text())
                    if payload.get("pose_valid"):
                        break
                    time.sleep(0.02)
                self.assertTrue(payload["pose_valid"])
                deadline = time.time() + 1.0
                while time.time() < deadline:
                    payload = json.loads((export_dir / "nav_map_latest.json").read_text())
                    if not payload.get("pose_valid"):
                        break
                    time.sleep(0.03)
                self.assertFalse(payload["pose_valid"])
                self.assertIsNone(payload["robot_xyt"])
            finally:
                stop.set()
                thread.join(timeout=1.0)


if __name__ == "__main__":
    unittest.main()
