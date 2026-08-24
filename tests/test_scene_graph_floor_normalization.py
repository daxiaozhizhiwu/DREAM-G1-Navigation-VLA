from __future__ import annotations

import unittest

import numpy as np

from dream.scene_graph.relation_rules import RelationRuleConfig, build_scene_graph
from dream.scene_graph.schema import DreamSceneObject


def scene_object(object_id: str, class_name: str, center: list[float]) -> DreamSceneObject:
    center_array = np.asarray(center, dtype=np.float32)
    points = np.stack([center_array, center_array + 0.01], axis=0)
    return DreamSceneObject(
        object_id=object_id,
        class_name=class_name,
        points=points,
        bbox_min=center_array - 0.05,
        bbox_max=center_array + 0.05,
        center=center_array,
        confidence=0.8,
    )


class SceneGraphFloorNormalizationTest(unittest.TestCase):
    def test_detected_floor_clusters_do_not_become_graph_nodes(self) -> None:
        graph = build_scene_graph(
            [
                scene_object("floor_1", "floor", [1.0, 0.0, 0.0]),
                scene_object("floor_2", "ground", [2.0, 0.0, 0.0]),
                scene_object("table_1", "table", [0.0, 0.0, 0.5]),
            ],
            RelationRuleConfig(floor_height=0.0),
        )

        self.assertEqual({"floor_0", "table_1"}, set(graph.nodes))
        self.assertEqual("floor", graph.nodes["floor_0"].class_name)
        self.assertEqual("floor_0", graph.nodes["table_1"].parent_id)

    def test_floor_filter_can_be_disabled_for_legacy_debugging(self) -> None:
        graph = build_scene_graph(
            [scene_object("floor_1", "floor", [1.0, 0.0, 0.0])],
            RelationRuleConfig(drop_detected_floor_instances=False),
        )

        self.assertIn("floor_0", graph.nodes)
        self.assertIn("floor_1", graph.nodes)


if __name__ == "__main__":
    unittest.main()
