from __future__ import annotations

import unittest

import numpy as np

from tools.query_saved_dynamem_memory_with_qwen import (
    parse_json_object,
    top_observation_candidates,
)


class DynaMemSavedQueryTest(unittest.TestCase):
    def test_saved_feature_query_groups_points_by_observation(self) -> None:
        points = np.asarray(
            [[float(index), 0.0, 0.0] for index in range(8)],
            dtype=np.float32,
        )
        features = np.asarray(
            [[1.0, 0.0]] * 4 + [[0.0, 1.0]] * 4,
            dtype=np.float32,
        )
        observation_ids = np.asarray([1, 1, 1, 1, 2, 2, 2, 2])
        candidates = top_observation_candidates(
            points=points,
            features=features,
            observation_ids=observation_ids,
            text_feature=np.asarray([1.0, 0.0], dtype=np.float32),
            top_k=2,
            min_point_count=8,
        )
        self.assertEqual([1, 2], [item["observation_id"] for item in candidates])
        self.assertAlmostEqual(1.0, candidates[0]["similarity"])
        self.assertAlmostEqual(0.0, candidates[1]["similarity"])

    def test_qwen_json_parser_accepts_fenced_payload(self) -> None:
        self.assertEqual(
            {"present": True, "selected_image": 1},
            parse_json_object(
                '```json\n{"present": true, "selected_image": 1}\n```'
            ),
        )


if __name__ == "__main__":
    unittest.main()
