from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from dream.scene_graph.online_fixture_verifier import (
    OnlineFixtureVerificationConfig,
    OnlineFixtureVerifierRuntime,
    authoritative_online_fixture_candidates,
    parse_online_fixture_response,
    project_fixture_bbox,
    verify_online_fixture_tracks,
)


class OnlineFixtureVerifierTest(unittest.TestCase):
    def test_parse_normalises_known_label(self) -> None:
        result = parse_online_fixture_response(
            '```json\n{"is_large_fixture":true,"is_single_fixture":true,'
            '"label":"checkout_counter",'
            '"confidence":0.91,"reason":"cash register"}\n```',
            classification_labels=("table", "checkout counter", "none"),
        )
        self.assertTrue(result["valid"])
        self.assertEqual(result["label"], "checkout counter")
        self.assertAlmostEqual(result["confidence"], 0.91)

    def test_parse_requires_single_instance_audit(self) -> None:
        missing = parse_online_fixture_response(
            '{"is_large_fixture":true,"label":"table",'
            '"confidence":0.9,"reason":"table"}',
            classification_labels=("table", "none"),
        )
        mixed = parse_online_fixture_response(
            '{"is_large_fixture":true,"is_single_fixture":false,'
            '"label":"table","confidence":0.9,"reason":"several objects"}',
            classification_labels=("table", "none"),
        )

        self.assertFalse(missing["valid"])
        self.assertTrue(mixed["valid"])
        self.assertFalse(mixed["is_single_fixture"])

    def test_project_fixture_bbox(self) -> None:
        candidate = {
            "bbox_min": [-0.5, -0.5, 2.0],
            "bbox_max": [0.5, 0.5, 3.0],
        }
        bbox = project_fixture_bbox(
            candidate,
            image_size=(640, 360),
            intrinsics=np.asarray(
                [[300.0, 0.0, 320.0], [0.0, 300.0, 180.0], [0.0, 0.0, 1.0]]
            ),
            camera_pose=np.eye(4),
        )
        self.assertIsNotNone(bbox)
        assert bbox is not None
        self.assertLess(bbox[0], 320)
        self.assertGreater(bbox[2], 320)

    def test_gate_relabels_before_authoritative_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runtime_dirs = {
                name: root / name
                for name in ("rgb", "intrinsics", "camera_pose")
            }
            for directory in runtime_dirs.values():
                directory.mkdir()
            Image.new("RGB", (640, 360), color=(128, 128, 128)).save(
                runtime_dirs["rgb"] / "000003.png"
            )
            np.save(
                runtime_dirs["intrinsics"] / "000003.npy",
                np.asarray(
                    [
                        [300.0, 0.0, 320.0],
                        [0.0, 300.0, 180.0],
                        [0.0, 0.0, 1.0],
                    ]
                ),
            )
            np.save(runtime_dirs["camera_pose"] / "000003.npy", np.eye(4))
            candidates = [
                {
                    "object_id": "checkout counter_1",
                    "class_name": "checkout counter",
                    "seen_checks": 2,
                    "source_obs_ids": [3],
                    "latest_source_obs_id": 3,
                    "bbox_min": [-0.5, -0.5, 2.0],
                    "bbox_max": [0.5, 0.5, 3.0],
                    "confidence": 0.2,
                    "mean_score_margin": 0.02,
                }
            ]
            config = OnlineFixtureVerificationConfig(
                enabled=True,
                classification_labels=(
                    "table",
                    "checkout counter",
                    "reception desk",
                    "none",
                ),
                authoritative_labels=(
                    "table",
                    "checkout counter",
                    "reception desk",
                ),
            )
            verify_online_fixture_tracks(
                candidates,
                runtime_dirs=runtime_dirs,
                config=config,
                client=lambda _message: (
                    '{"is_large_fixture":true,"is_single_fixture":true,'
                    '"label":"reception desk",'
                    '"confidence":0.89,"reason":"front desk"}'
                ),
                frame_count=40,
                min_confirmations=2,
            )
            authoritative = authoritative_online_fixture_candidates(
                candidates,
                verification_enabled=True,
            )
            self.assertEqual(len(authoritative), 1)
            self.assertEqual(authoritative[0]["class_name"], "reception desk")
            self.assertEqual(
                authoritative[0]["sensor_class_name"],
                "checkout counter",
            )

    def test_two_negative_views_reject(self) -> None:
        candidates = [
            {
                "object_id": "checkout counter_1",
                "class_name": "checkout counter",
                "online_vlm_verification": {
                    "status": "rejected",
                    "verified_class_name": "none",
                },
            }
        ]
        authoritative = authoritative_online_fixture_candidates(
            candidates,
            verification_enabled=True,
        )
        self.assertEqual(authoritative, [])

    def test_stable_sensor_consensus_bypasses_vlm(self) -> None:
        calls = []
        candidates = [
            {
                "object_id": "table_1",
                "class_name": "table",
                "seen_checks": 4,
                "confidence": 0.14,
                "mean_score_margin": 0.02,
            }
        ]
        config = OnlineFixtureVerificationConfig(
            enabled=True,
            classification_labels=("table", "none"),
            authoritative_labels=("table",),
            selective=True,
        )
        reports = verify_online_fixture_tracks(
            candidates,
            runtime_dirs={},
            config=config,
            client=lambda message: calls.append(message) or "",
            frame_count=80,
            min_confirmations=3,
        )
        self.assertEqual([], calls)
        self.assertEqual(
            "sensor_accepted",
            candidates[0]["online_vlm_verification"]["status"],
        )
        self.assertEqual(1, len(reports))
        self.assertEqual(
            1,
            len(
                authoritative_online_fixture_candidates(
                    candidates,
                    verification_enabled=True,
                )
            ),
        )

    def test_async_runtime_collects_and_caches_one_ambiguous_call(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runtime_dirs = {
                name: root / name
                for name in ("rgb", "intrinsics", "camera_pose")
            }
            for directory in runtime_dirs.values():
                directory.mkdir()
            Image.new("RGB", (640, 360), color=(128, 128, 128)).save(
                runtime_dirs["rgb"] / "000003.png"
            )
            np.save(
                runtime_dirs["intrinsics"] / "000003.npy",
                np.asarray(
                    [
                        [300.0, 0.0, 320.0],
                        [0.0, 300.0, 180.0],
                        [0.0, 0.0, 1.0],
                    ]
                ),
            )
            np.save(runtime_dirs["camera_pose"] / "000003.npy", np.eye(4))
            calls = []
            candidate = {
                "object_id": "table_1",
                "class_name": "table",
                "seen_checks": 3,
                "source_obs_ids": [3],
                "latest_source_obs_id": 3,
                "bbox_min": [-0.5, -0.5, 2.0],
                "bbox_max": [0.5, 0.5, 3.0],
                "confidence": 0.11,
                "mean_score_margin": 0.01,
            }
            config = OnlineFixtureVerificationConfig(
                enabled=True,
                classification_labels=("table", "none"),
                authoritative_labels=("table",),
                selective=True,
                max_inflight_calls=1,
            )
            runtime = OnlineFixtureVerifierRuntime(
                runtime_dirs=runtime_dirs,
                config=config,
                client=lambda _message: (
                    calls.append("called")
                    or '{"is_large_fixture":true,"is_single_fixture":true,'
                    '"label":"table",'
                    '"confidence":0.91,"reason":"four legs"}'
                ),
            )
            runtime.update(
                [candidate],
                frame_count=60,
                min_confirmations=3,
            )
            runtime.close([candidate])
            self.assertEqual(["called"], calls)
            self.assertEqual(
                "accepted",
                candidate["online_vlm_verification"]["status"],
            )


if __name__ == "__main__":
    unittest.main()
