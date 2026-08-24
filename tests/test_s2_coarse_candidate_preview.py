from __future__ import annotations

import unittest

from dream.s2_coarse_candidate_preview import (
    build_preview_artifacts,
    build_viewer_safe_artifacts,
    select_image_plane_candidates,
)


class S2CoarseCandidatePreviewTest(unittest.TestCase):
    def test_distractor_suppresses_contained_fixture_false_positive(self) -> None:
        result = select_image_plane_candidates(
            [
                {
                    "class_name": "desk",
                    "score": 0.41,
                    "bbox_xyxy": [20, 20, 80, 80],
                },
                {
                    "class_name": "office chair",
                    "score": 0.50,
                    "bbox_xyxy": [10, 10, 100, 100],
                },
            ],
            fixture_labels=["desk"],
            distractor_labels=["office chair"],
            min_score=0.35,
        )
        self.assertEqual(result["candidates"], [])
        self.assertEqual(
            result["rejected"][0]["reason"],
            "higher_scoring_distractor_overlap",
        )

    def test_preview_never_contains_goal_or_authoritative_candidate(self) -> None:
        selection = select_image_plane_candidates(
            [
                {
                    "class_name": "cabinet",
                    "score": 0.72,
                    "bbox_xyxy": [10, 10, 120, 180],
                }
            ],
            fixture_labels=["cabinet"],
            distractor_labels=["person"],
            min_score=0.35,
        )
        graph, queue = build_preview_artifacts(
            selection,
            source_image="/tmp/real.png",
            inference={"model": "test"},
        )
        self.assertFalse(graph["formal_result"])
        self.assertFalse(graph["metric_geometry_admissible"])
        self.assertFalse(
            graph["nodes"]["image_candidate_01"]["authoritative"]
        )
        self.assertFalse(queue["motion_authorized"])
        self.assertFalse(queue["contains_navigation_commands"])
        self.assertIsNone(queue["items"][0]["navigation_goal"])

    def test_viewer_graph_excludes_candidates_but_queue_keeps_them(self) -> None:
        selection = select_image_plane_candidates(
            [
                {
                    "class_name": "cabinet",
                    "score": 0.72,
                    "bbox_xyxy": [10, 10, 120, 180],
                }
            ],
            fixture_labels=["cabinet"],
            distractor_labels=["person"],
            min_score=0.35,
        )
        graph, queue = build_viewer_safe_artifacts(
            selection,
            source_image="/tmp/real.png",
            inference={"model": "test"},
            map_binding={
                "session_id": "s2-test",
                "map_revision": 3,
                "map_content_sha256": "a" * 64,
            },
        )
        self.assertTrue(graph["authoritative_only"])
        self.assertEqual(set(graph["nodes"]), {"floor_0"})
        self.assertNotIn("image_candidate_01", graph["nodes"])
        self.assertEqual(queue["items"][0]["track_id"], "image_candidate_01")
        self.assertFalse(queue["items"][0]["authoritative"])
        self.assertIsNone(queue["items"][0]["navigation_goal"])
        self.assertFalse(queue["motion_authorized"])
        self.assertFalse(queue["contains_navigation_commands"])


if __name__ == "__main__":
    unittest.main()
