from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.live_pipeline import newest_admissible_snapshot  # noqa: E402


def graph(graph_id: str, table_x: float) -> dict:
    return {
        "graph_id": graph_id,
        "root_id": "floor_0",
        "created_at": time.time(),
        "nodes": {
            "floor_0": {
                "class_name": "floor",
                "bbox_min": [0.0, 0.0, 0.0],
                "bbox_max": [1.0, 1.0, 0.1],
                "confidence": 1.0,
            },
            "table_1": {
                "class_name": "table",
                "parent_id": "floor_0",
                "parent_relation": "on",
                "bbox_min": [table_x, 0.0, 0.0],
                "bbox_max": [table_x + 1.0, 1.0, 1.0],
                "confidence": 0.9,
            },
        },
    }


class LiveGraphWatcherTest(unittest.TestCase):
    def test_only_new_snapshots_are_consumed_in_forward_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            first_dir = run_dir / "relation_graph" / "auto_000001"
            first_dir.mkdir(parents=True)
            first_path = first_dir / "scene_graph.json"
            first_path.write_text(json.dumps(graph("g1", 0.0)), encoding="utf-8")
            (run_dir / "auto_scene_graph_latest.json").write_text(
                json.dumps({"scene_graph_output_dir": str(first_dir)}),
                encoding="utf-8",
            )
            seen: set[str] = set()
            first, errors = newest_admissible_snapshot(
                run_dir, seen_source_sha256=seen, previous_seq=None
            )
            self.assertEqual([], errors)
            self.assertIsNotNone(first)
            assert first is not None
            self.assertEqual(1, first.seq)
            seen.add(first.source_graph_sha256)

            duplicate, errors = newest_admissible_snapshot(
                run_dir, seen_source_sha256=seen, previous_seq=first.seq
            )
            self.assertIsNone(duplicate)
            self.assertEqual([], errors)

            second_dir = run_dir / "relation_graph" / "auto_000002"
            second_dir.mkdir(parents=True)
            second_path = second_dir / "scene_graph.json"
            second_path.write_text(json.dumps(graph("g2", 0.25)), encoding="utf-8")
            (run_dir / "auto_scene_graph_latest.json").write_text(
                json.dumps({"scene_graph_output_dir": str(second_dir)}),
                encoding="utf-8",
            )
            second, errors = newest_admissible_snapshot(
                run_dir, seen_source_sha256=seen, previous_seq=first.seq
            )
            self.assertEqual([], errors)
            self.assertIsNotNone(second)
            assert second is not None
            self.assertEqual(2, second.seq)
            self.assertGreater(
                second.object_map()["table_1"].position_m[0],
                first.object_map()["table_1"].position_m[0],
            )


if __name__ == "__main__":
    unittest.main()
