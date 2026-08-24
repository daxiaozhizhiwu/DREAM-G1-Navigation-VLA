from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from dream.s2_relay_protocol import encode_session_state
from dream.scene_graph.online_fixture_verifier import (
    OnlineFixtureVerificationConfig,
)
from dream.scene_graph.s2_stage1_world_model import (
    S2Stage1Observation,
    S2Stage1WorldModel,
    S2Stage1WorldModelConfig,
    normalize_standardized_sparse_depth,
    observation_from_standardized_inputs,
)


def observation(
    frame: int,
    *,
    proposals: list[dict] | None = None,
    session: str = "s2_test_session",
) -> S2Stage1Observation:
    rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
    depth = np.full((64, 64), np.nan, dtype=np.float32)
    depth[26:39, 26:39] = 2.0
    relay_state = json.loads(
        encode_session_state(
            session_id=session,
            status_sequence=frame,
            map_revision=1,
            map_content_sha256="a" * 64,
            last_pose_sequence=frame,
            map_source_topic="/s2_lidar_slam/map",
            global_odom_source_topic="/s2_lidar_slam/odom",
            global_frame="map",
            base_frame="base_link",
            published_wall_time=1000.0 + frame,
        )
    )
    return S2Stage1Observation(
        frame=frame,
        capture_stamp=1000.0 + frame,
        map_session_id=session,
        map_revision=1,
        map_available=True,
        rgb=rgb,
        sparse_depth_m=depth,
        intrinsics=np.asarray(
            [[50.0, 0.0, 32.0], [0.0, 50.0, 32.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        ),
        camera_pose=np.eye(4, dtype=np.float32),
        proposals=list(proposals or []),
        source={"mode": "unit_test_standardized_capture"},
        map_metadata={
            "relay_session_state": relay_state,
            "map_content_sha256": "a" * 64,
        },
    )


def table_proposal(*, confidence: float = 0.14, margin: float = 0.02) -> dict:
    return {
        "class_name": "table",
        "center": [0.0, 0.0, 2.0],
        "bbox_min": [-0.25, -0.25, 1.75],
        "bbox_max": [0.25, 0.25, 2.25],
        "confidence": confidence,
        "mean_similarity": confidence,
        "mean_score_margin": margin,
        "num_points": 80,
    }


class S2Stage1WorldModelTest(unittest.TestCase):
    def test_standardized_adapter_uses_manifest_and_restores_unknown_depth(self) -> None:
        session_state = encode_session_state(
            session_id="s2_adapter_test",
            status_sequence=7,
            map_revision=2,
            map_content_sha256="c" * 64,
            last_pose_sequence=19,
            map_source_topic="/s2_lidar_slam/map",
            global_odom_source_topic="/s2_lidar_slam/odom",
            global_frame="map",
            base_frame="base_link",
            published_wall_time=1000.0,
        )
        bgr = np.asarray([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8)
        depth_mm = np.asarray([[0, 1250]], dtype=np.uint16)
        map_from_base = np.eye(4, dtype=np.float32)
        map_from_base[0, 3] = 2.0
        base_from_camera = np.eye(4, dtype=np.float32)
        base_from_camera[2, 3] = 0.2

        adapted = observation_from_standardized_inputs(
            frame=1,
            capture_stamp=1001.0,
            relay_session_state=session_state,
            cached_map_content_sha256="c" * 64,
            rgb=bgr,
            rgb_encoding="bgr8",
            sparse_depth=depth_mm,
            depth_encoding="16UC1",
            intrinsics=np.eye(3, dtype=np.float32),
            map_from_base=map_from_base,
            base_from_camera=base_from_camera,
        )

        self.assertEqual("s2_adapter_test", adapted.map_session_id)
        self.assertEqual(2, adapted.map_revision)
        self.assertEqual([3, 2, 1], adapted.rgb[0, 0].tolist())
        self.assertTrue(np.isnan(adapted.sparse_depth_m[0, 0]))
        self.assertAlmostEqual(1.25, float(adapted.sparse_depth_m[0, 1]))
        self.assertAlmostEqual(2.0, float(adapted.camera_pose[0, 3]))
        self.assertAlmostEqual(0.2, float(adapted.camera_pose[2, 3]))

        depth_m = normalize_standardized_sparse_depth(
            np.asarray([[0.0, np.nan, 2.0]], dtype=np.float32),
            encoding="32FC1",
        )
        self.assertTrue(np.isnan(depth_m[0, 0]))
        self.assertTrue(np.isnan(depth_m[0, 1]))
        self.assertEqual(2.0, float(depth_m[0, 2]))

    def test_three_positive_frames_publish_only_after_both_gates(self) -> None:
        model = S2Stage1WorldModel(
            config=S2Stage1WorldModelConfig(fixture_labels=("table",))
        )

        first = model.ingest(observation(1, proposals=[table_proposal()]))
        second = model.ingest(observation(2, proposals=[table_proposal()]))
        third = model.ingest(observation(3, proposals=[table_proposal()]))

        self.assertEqual(0, first["authoritative_fixture_count"])
        self.assertEqual(1, first["suggested_inspection_count"])
        self.assertEqual({"floor_0"}, set(first["relation_graph"]["nodes"]))
        self.assertEqual(0, second["authoritative_fixture_count"])
        self.assertEqual(1, third["authoritative_fixture_count"])
        self.assertEqual(0, third["suggested_inspection_count"])
        self.assertEqual(
            {"floor_0", "table_1"},
            set(third["relation_graph"]["nodes"]),
        )
        self.assertEqual(
            "sensor_accepted",
            third["relation_graph"]["nodes"]["table_1"][
                "online_vlm_verification"
            ]["status"],
        )
        self.assertIn(
            "publish_authoritative",
            [event["event"] for event in model.events],
        )

    def test_sparse_depth_never_creates_negative_evidence_or_removal(self) -> None:
        model = S2Stage1WorldModel(
            config=S2Stage1WorldModelConfig(fixture_labels=("table",))
        )
        for frame in (1, 2, 3):
            state = model.ingest(observation(frame, proposals=[table_proposal()]))
        probability = state["tracks"][0]["existence_probability"]

        for frame in range(4, 15):
            state = model.ingest(observation(frame, proposals=[]))

        self.assertEqual(1, state["authoritative_fixture_count"])
        self.assertEqual(probability, state["tracks"][0]["existence_probability"])
        self.assertFalse(state["input_health"]["negative_visibility_admissible"])
        self.assertFalse(
            any(
                event["event"] in {"negative_observation", "remove"}
                for event in model.events
            )
        )
        self.assertNotEqual("removed", state["tracks"][0]["memory_state"])

    def test_borderline_track_stays_out_of_graph_and_in_advisory_queue(self) -> None:
        model = S2Stage1WorldModel(
            config=S2Stage1WorldModelConfig(fixture_labels=("table",))
        )
        for frame in range(1, 6):
            state = model.ingest(
                observation(
                    frame,
                    proposals=[table_proposal(confidence=0.105, margin=0.004)],
                )
            )

        self.assertEqual(0, state["authoritative_fixture_count"])
        self.assertEqual({"floor_0"}, set(state["relation_graph"]["nodes"]))
        self.assertEqual(1, state["suggested_inspection_count"])
        item = state["suggested_inspection_queue"]["items"][0]
        self.assertTrue(item["advisory_only"])
        self.assertFalse(item["motion_authorized"])
        self.assertIsNone(item["navigation_goal"])

    def test_vlm_rejection_cannot_delete_but_blocks_authoritative_graph(self) -> None:
        verification = OnlineFixtureVerificationConfig(
            enabled=True,
            selective=True,
            direct_accept_min_confirmations=99,
            direct_accept_min_confidence=0.99,
            direct_accept_min_score_margin=0.99,
            max_calls_per_check=1,
            max_total_attempts_per_track=2,
            max_negative_views=2,
        )
        with tempfile.TemporaryDirectory() as temporary:
            model = S2Stage1WorldModel(
                config=S2Stage1WorldModelConfig(
                    fixture_labels=("table",),
                    verification=verification,
                ),
                output_dir=temporary,
                verification_client=lambda _message: (
                    '{"is_large_fixture":false,"is_single_fixture":false,'
                    '"label":"none","confidence":0.95,"reason":"background"}'
                ),
            )
            for frame in range(1, 5):
                state = model.ingest(
                    observation(frame, proposals=[table_proposal()])
                )

            track = state["tracks"][0]
            self.assertEqual(
                "rejected",
                track["online_vlm_verification"]["status"],
            )
            self.assertEqual(0, state["authoritative_fixture_count"])
            self.assertNotEqual("removed", track["memory_state"])
            self.assertFalse(
                any(event["event"] == "remove" for event in model.events)
            )

    def test_session_change_is_rejected_instead_of_mixing_maps(self) -> None:
        model = S2Stage1WorldModel(
            config=S2Stage1WorldModelConfig(fixture_labels=("table",))
        )
        model.ingest(observation(1, proposals=[table_proposal()]))
        with self.assertRaisesRegex(ValueError, "map session changed"):
            model.ingest(
                observation(
                    2,
                    proposals=[table_proposal()],
                    session="different_session",
                )
            )

    def test_missing_or_misaligned_relay_session_manifest_is_rejected(self) -> None:
        missing = observation(1, proposals=[table_proposal()])
        missing.map_metadata = {}
        with self.assertRaisesRegex(ValueError, "relay_session_state"):
            missing.validate()

        mismatched = observation(1, proposals=[table_proposal()])
        mismatched.map_metadata["map_content_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "checksum differs"):
            mismatched.validate()

    def test_auditable_json_outputs_contain_no_command_surface(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            model = S2Stage1WorldModel(
                config=S2Stage1WorldModelConfig(fixture_labels=("table",)),
                output_dir=output,
            )
            for frame in (1, 2, 3):
                model.ingest(observation(frame, proposals=[table_proposal()]))

            for name in (
                "state_latest.json",
                "online_memory_latest.json",
                "relation_graph_latest.json",
                "suggested_inspection_queue_latest.json",
                "events.jsonl",
                "input_contract.json",
            ):
                self.assertTrue((output / name).is_file(), name)
            contract = json.loads(
                (output / "input_contract.json").read_text(encoding="utf-8")
            )
            self.assertEqual([], contract["safety"]["ros_publishers"])
            self.assertFalse(contract["safety"]["motion_authorized"])
            queue = json.loads(
                (
                    output / "suggested_inspection_queue_latest.json"
                ).read_text(encoding="utf-8")
            )
            self.assertFalse(queue["contains_navigation_commands"])

    def test_filesystem_replay_entrypoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            capture = root / "capture"
            capture.mkdir()
            Image.fromarray(
                np.full((64, 64, 3), 128, dtype=np.uint8),
                mode="RGB",
            ).save(capture / "rgb.png")
            depth = np.full((64, 64), np.nan, dtype=np.float32)
            depth[26:39, 26:39] = 2.0
            np.save(capture / "depth.npy", depth)
            np.save(
                capture / "K.npy",
                np.asarray(
                    [
                        [50.0, 0.0, 32.0],
                        [0.0, 50.0, 32.0],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float32,
                ),
            )
            np.save(capture / "T.npy", np.eye(4, dtype=np.float32))
            input_path = root / "input.jsonl"
            records = [
                {
                    "frame": frame,
                    "capture_stamp": 1000.0 + frame,
                    "map_session_id": "s2_cli_test",
                    "map_revision": 1,
                    "map_available": True,
                    "rgb_path": "capture/rgb.png",
                    "sparse_depth_path": "capture/depth.npy",
                    "intrinsics_path": "capture/K.npy",
                    "camera_pose_path": "capture/T.npy",
                    "proposals": [table_proposal()],
                    "map_metadata": {
                        "relay_session_state": json.loads(
                            encode_session_state(
                                session_id="s2_cli_test",
                                status_sequence=frame,
                                map_revision=1,
                                map_content_sha256="a" * 64,
                                last_pose_sequence=frame,
                                map_source_topic="/s2_lidar_slam/map",
                                global_odom_source_topic="/s2_lidar_slam/odom",
                                global_frame="map",
                                base_frame="base_link",
                                published_wall_time=1000.0 + frame,
                            )
                        ),
                        "map_content_sha256": "a" * 64,
                    },
                }
                for frame in (1, 2, 3)
            ]
            input_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            output = root / "output"
            tool = (
                Path(__file__).resolve().parents[1]
                / "tools"
                / "s2_stage1_world_model.py"
            )
            completed = subprocess.run(
                [
                    sys.executable,
                    str(tool),
                    "--input-jsonl",
                    str(input_path),
                    "--output-dir",
                    str(output),
                    "--fixture-classes",
                    "table",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(0, completed.returncode, completed.stderr)
            summary = json.loads(
                (output / "run_summary.json").read_text(encoding="utf-8")
            )
            self.assertEqual(3, summary["processed_observations"])
            self.assertEqual(1, summary["authoritative_fixture_count"])
            self.assertFalse(summary["motion_authorized"])


if __name__ == "__main__":
    unittest.main()
