from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from dream.scene_graph.online_memory import (
    OnlineMemoryConfig,
    memory_candidates,
    observable_track_ids,
    update_online_memory,
)


def fixture_track(
    *,
    track_id: str = "table_1",
    seen_checks: int = 3,
    frame: int = 60,
) -> dict:
    return {
        "object_id": track_id,
        "class_name": "table",
        "center": [0.0, 0.0, 2.5],
        "bbox_min": [-0.4, -0.4, 2.0],
        "bbox_max": [0.4, 0.4, 3.0],
        "confidence": 0.14,
        "mean_score_margin": 0.02,
        "seen_checks": seen_checks,
        "first_seen_frame": 20,
        "last_seen_frame": frame,
        "position_history": [
            {
                "frame": frame,
                "center": [0.0, 0.0, 2.5],
                "bbox_min": [-0.4, -0.4, 2.0],
                "bbox_max": [0.4, 0.4, 3.0],
            }
        ],
    }


class OnlineMemoryTest(unittest.TestCase):
    def test_three_positive_checks_confirm_and_survive_out_of_view(self) -> None:
        track = fixture_track()
        events: list[dict] = []
        config = OnlineMemoryConfig()
        update_online_memory(
            [track],
            frame_count=60,
            observed_track_ids={"table_1"},
            observable_track_ids_set={"table_1"},
            persistent_track_ids=set(),
            min_confirmations=3,
            config=config,
            events=events,
        )
        probability = track["existence_probability"]
        self.assertEqual("confirmed", track["memory_state"])
        self.assertGreater(probability, config.confirmation_probability)

        update_online_memory(
            [track],
            frame_count=80,
            observed_track_ids=set(),
            observable_track_ids_set=set(),
            persistent_track_ids=set(),
            min_confirmations=3,
            config=config,
            events=events,
        )
        self.assertEqual(probability, track["existence_probability"])
        self.assertEqual(["table_1"], [
            item["object_id"]
            for item in memory_candidates([track], min_confirmations=3)
        ])

    def test_only_visible_misses_remove_track_and_emit_typed_event(self) -> None:
        track = fixture_track()
        events: list[dict] = []
        config = OnlineMemoryConfig(
            visible_miss_log_odds=-2.0,
            removal_probability=0.20,
            retention_probability=0.30,
            confirmation_probability=0.72,
            min_visible_misses_for_removal=2,
        )
        update_online_memory(
            [track],
            frame_count=60,
            observed_track_ids={"table_1"},
            observable_track_ids_set={"table_1"},
            persistent_track_ids=set(),
            min_confirmations=3,
            config=config,
            events=events,
        )
        for frame in (80, 100):
            update_online_memory(
                [track],
                frame_count=frame,
                observed_track_ids=set(),
                observable_track_ids_set={"table_1"},
                persistent_track_ids=set(),
                min_confirmations=3,
                config=config,
                events=events,
            )
        self.assertEqual("removed", track["memory_state"])
        self.assertEqual([], memory_candidates([track], min_confirmations=3))
        self.assertIn("remove", [item["event"] for item in events])

    def test_visible_miss_is_idempotent_per_track_and_frame(self) -> None:
        track = fixture_track()
        events: list[dict] = []
        config = OnlineMemoryConfig(visible_miss_log_odds=-0.5)
        update_kwargs = {
            "observed_track_ids": set(),
            "observable_track_ids_set": {"table_1"},
            "persistent_track_ids": set(),
            "min_confirmations": 3,
            "config": config,
            "events": events,
        }

        update_online_memory([track], frame_count=80, **update_kwargs)
        first_log_odds = track["existence_log_odds"]
        first_probability = track["existence_probability"]

        update_online_memory([track], frame_count=80, **update_kwargs)

        self.assertEqual(first_log_odds, track["existence_log_odds"])
        self.assertEqual(first_probability, track["existence_probability"])
        self.assertEqual(1, track["visible_miss_count"])
        self.assertEqual(1, track["total_visible_miss_count"])
        self.assertEqual(
            1,
            sum(item["event"] == "negative_observation" for item in events),
        )

        update_online_memory([track], frame_count=81, **update_kwargs)

        self.assertAlmostEqual(
            first_log_odds + config.visible_miss_log_odds,
            track["existence_log_odds"],
        )
        self.assertEqual(2, track["visible_miss_count"])
        self.assertEqual(2, track["total_visible_miss_count"])
        self.assertEqual(81, track["last_visible_miss_frame"])
        self.assertEqual(
            2,
            sum(item["event"] == "negative_observation" for item in events),
        )

    def test_lifecycle_pin_retains_low_probability_history(self) -> None:
        track = fixture_track()
        events: list[dict] = []
        config = OnlineMemoryConfig(visible_miss_log_odds=-3.0)
        update_online_memory(
            [track],
            frame_count=60,
            observed_track_ids={"table_1"},
            observable_track_ids_set={"table_1"},
            persistent_track_ids=set(),
            min_confirmations=3,
            config=config,
            events=events,
        )
        update_online_memory(
            [track],
            frame_count=80,
            observed_track_ids=set(),
            observable_track_ids_set={"table_1"},
            persistent_track_ids={"table_1"},
            min_confirmations=3,
            config=config,
            events=events,
        )
        self.assertEqual("persistent", track["memory_state"])
        self.assertEqual(
            "persistent_history",
            memory_candidates(
                [track],
                min_confirmations=3,
                persistent_track_ids={"table_1"},
            )[0]["online_track_state"],
        )

    def test_rgbd_occlusion_blocks_negative_evidence(self) -> None:
        track = fixture_track()
        intrinsics = np.asarray(
            [[300.0, 0.0, 320.0], [0.0, 300.0, 180.0], [0.0, 0.0, 1.0]]
        )
        visible_depth = np.full((360, 640), 2.5, dtype=np.float32)
        visible, audit = observable_track_ids(
            [track],
            depth=visible_depth,
            intrinsics=intrinsics,
            camera_pose=np.eye(4),
            config=OnlineMemoryConfig(),
        )
        self.assertEqual({"table_1"}, visible)
        self.assertTrue(audit["table_1"]["observable"])

        occluding_depth = np.full((360, 640), 0.8, dtype=np.float32)
        occluded, audit = observable_track_ids(
            [track],
            depth=occluding_depth,
            intrinsics=intrinsics,
            camera_pose=np.eye(4),
            config=OnlineMemoryConfig(),
        )
        self.assertEqual(set(), occluded)
        self.assertFalse(audit["table_1"]["observable"])


if __name__ == "__main__":
    unittest.main()
