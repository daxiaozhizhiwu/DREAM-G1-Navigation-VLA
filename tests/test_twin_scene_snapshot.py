from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.scene_snapshot import (  # noqa: E402
    SceneTwinSnapshot,
    scene_graph_to_snapshot,
)


def node(
    class_name: str,
    *,
    parent_id: str = "floor_0",
    confidence: float = 0.8,
    oriented: bool = True,
) -> dict:
    value = {
        "class_name": class_name,
        "parent_id": parent_id,
        "parent_relation": "on",
        "confidence": confidence,
        "bbox_min": [0.0, 1.0, 2.0],
        "bbox_max": [2.0, 3.0, 4.0],
        "evidence": {},
    }
    if oriented:
        value["evidence"] = {
            "geometry_stats": {
                "oriented_bbox_xy": {
                    "center_xy": [1.0, 2.0],
                    "major_extent_m": 2.0,
                    "minor_extent_m": 1.0,
                    "z_min_m": 2.0,
                    "z_max_m": 4.0,
                    "yaw_rad": 0.5,
                }
            }
        }
    return value


class SceneSnapshotTest(unittest.TestCase):
    def write_graph(self, directory: str, graph: dict, name: str = "graph.json") -> Path:
        path = Path(directory) / name
        path.write_text(json.dumps(graph), encoding="utf-8")
        return path

    def graph(self) -> dict:
        return {
            "graph_id": "test_graph",
            "root_id": "floor_0",
            "created_at": 123.25,
            "nodes": {
                "floor_0": node("floor", oriented=False),
                "table_1": node("table"),
                "table_1::local::can_1": node("cola can", parent_id="table_1"),
            },
        }

    def test_export_uses_obb_and_graph_key_identity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            snapshot = scene_graph_to_snapshot(
                self.write_graph(directory, self.graph()), seq=7
            )
        self.assertEqual(2, len(snapshot.objects))
        self.assertEqual(123_250_000_000, snapshot.stamp_ns)
        self.assertEqual("floor_0", snapshot.root_id)
        item = snapshot.object_map()["table_1::local::can_1"]
        self.assertEqual("cola_can", item.semantic_class)
        self.assertEqual("active_object", item.mobility)
        self.assertEqual("graph_node_key_fallback", item.identity_source)
        self.assertEqual("observed_proxy_not_asset", item.proxy.metric_status)
        self.assertEqual((2.0, 1.0, 2.0), item.proxy.size_m)
        self.assertAlmostEqual(3.0, item.position_m[2])
        self.assertEqual("root_metadata_not_spawned", snapshot.exclusions[0]["reason"])
        self.assertEqual(snapshot, SceneTwinSnapshot.from_dict(snapshot.to_dict()))

    def test_aabb_fallback_and_explicit_persistent_id(self) -> None:
        graph = self.graph()
        graph["nodes"]["table_1"]["evidence"] = {}
        graph["nodes"]["table_1"]["persistent_id"] = "persistent_table_9"
        graph["nodes"].pop("table_1::local::can_1")
        with tempfile.TemporaryDirectory() as directory:
            snapshot = scene_graph_to_snapshot(
                self.write_graph(directory, graph), seq=1
            )
        item = snapshot.objects[0]
        self.assertEqual("persistent_table_9", item.object_id)
        self.assertEqual("explicit_persistent_id", item.identity_source)
        self.assertEqual("pbd_axis_aligned_bbox", item.proxy.source)
        self.assertEqual((1.0, 2.0, 3.0), item.position_m)

    def test_scripted_metadata_is_rejected(self) -> None:
        graph = self.graph()
        graph["scripted_demo"] = {"enabled": True}
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_graph(directory, graph)
            with self.assertRaisesRegex(ValueError, "scripted/fixed"):
                scene_graph_to_snapshot(path, seq=0)

    def test_scripted_node_source_is_rejected(self) -> None:
        graph = self.graph()
        graph["nodes"]["table_1"]["source"] = "scripted_supplementary_video_fixture"
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_graph(directory, graph)
            with self.assertRaisesRegex(ValueError, "forbidden source"):
                scene_graph_to_snapshot(path, seq=0)

    def test_invalid_geometry_excludes_node_and_unsupported_child(self) -> None:
        graph = self.graph()
        graph["nodes"]["table_1"]["bbox_max"] = [0.0, 1.0, 2.0]
        graph["nodes"]["table_1"]["evidence"] = {}
        with tempfile.TemporaryDirectory() as directory:
            snapshot = scene_graph_to_snapshot(
                self.write_graph(directory, graph), seq=0
            )
        self.assertEqual((), snapshot.objects)
        reasons = [item["reason"] for item in snapshot.exclusions]
        self.assertTrue(any(reason.startswith("invalid_geometry:") for reason in reasons))
        self.assertIn("parent_not_exported:table_1", reasons)


if __name__ == "__main__":
    unittest.main()
