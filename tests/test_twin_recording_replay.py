from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.asset_registry import AssetRegistry  # noqa: E402
from dream.twin.isaac_bridge import IsaacTwinBridgeDryRun  # noqa: E402
from dream.twin.pose_backend import DiagnosticStaticPoseBackend  # noqa: E402
from dream.twin.pose_backend import JsonlPoseBackend  # noqa: E402
from dream.twin.recording import G1MappingRecording  # noqa: E402
from dream.twin.replay import replay_states  # noqa: E402


def make_recording(root: Path, frames: int = 2) -> Path:
    for directory in ("rgb", "depth", "intrinsics", "camera_pose", "base_pose"):
        (root / directory).mkdir(parents=True)
    records = []
    for index in range(frames):
        stem = f"{index:06d}"
        rgb = np.full((4, 5, 3), 10 + index, dtype=np.uint8)
        depth_mm = np.full((4, 5), 1000 + index, dtype=np.uint16)
        assert cv2.imwrite(str(root / "rgb" / f"{stem}.png"), rgb)
        assert cv2.imwrite(str(root / "depth" / f"{stem}.png"), depth_mm)
        np.save(
            root / "intrinsics" / f"{stem}.npy",
            np.asarray([[100.0, 0.0, 2.0], [0.0, 100.0, 1.5], [0.0, 0.0, 1.0]]),
        )
        map_T_camera = np.eye(4)
        map_T_camera[0, 3] = float(index)
        np.save(root / "camera_pose" / f"{stem}.npy", map_T_camera)
        np.save(root / "base_pose" / f"{stem}.npy", np.eye(4))
        records.append(
            {
                "obs_id": index,
                "rgb_stamp": 100.0 + index,
                "sync": {"matched": True, "rgb_odom_delta_sec": 0.01},
            }
        )
    (root / "frames.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    return root


class TwinRecordingReplayTest(unittest.TestCase):
    def test_recording_audit_and_depth_units(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            recording = G1MappingRecording(
                make_recording(Path(temporary) / "recording")
            )
            report = recording.audit()
            self.assertTrue(report["valid"])
            self.assertEqual(2, report["checked_frames"])
            self.assertEqual(0.001, report["depth_scale_m_per_unit"])
            self.assertEqual(1.0, report["recorded_capture_rate_hz"])
            first = next(recording.frames())
            np.testing.assert_allclose(first.load_depth_m(), 1.0)

    def test_diagnostic_replay_is_unambiguously_not_measurement(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            recording = G1MappingRecording(
                make_recording(Path(temporary) / "recording")
            )
            states, frames = replay_states(
                recording,
                DiagnosticStaticPoseBackend((0.0, 0.0, 1.0)),
                object_id="cola_can_001",
                semantic_class="cola_can",
                asset_id="coke_can_v1",
                parent_id="table_001",
            )
            self.assertEqual(2, len(states))
            self.assertEqual(2, len(frames))
            self.assertEqual("diagnostic_fixture_not_measurement", states[0].source)
            self.assertEqual(0.0, states[0].quality)
            np.testing.assert_allclose(states[0].position_m, [0.0, 0.0, 1.0])
            np.testing.assert_allclose(states[1].position_m, [1.0, 0.0, 1.0])

            asset = AssetRegistry.load(
                ROOT / "configs" / "twin" / "assets.example.json"
            ).get("coke_can_v1")
            command = IsaacTwinBridgeDryRun(np.eye(4)).prepare(states[0], asset)
            self.assertIsNotNone(command)
            assert command is not None
            self.assertEqual("mirror_kinematic", command.to_dict()["mode"])
            self.assertEqual(
                "pending_geometry", command.to_dict()["asset_readiness"]
            )

    def test_jsonl_pose_backend_requires_matching_sensor_timestamp(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            recording = G1MappingRecording(make_recording(root / "recording", frames=1))
            frame = next(recording.frames())
            payload = {
                "obs_id": 0,
                "stamp_ns": frame.stamp_ns,
                "camera_T_object": np.eye(4).tolist(),
                "quality": 0.8,
                "visible_ratio": 0.7,
                "tracking_state": "TRACKING",
                "source": "foundationpose_rgbd",
                "covariance_6x6": [0.0] * 36,
            }
            path = root / "poses.jsonl"
            path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            measurement = JsonlPoseBackend(path).measurement_for(frame)
            self.assertIsNotNone(measurement)
            payload["stamp_ns"] = frame.stamp_ns + 100_000_000
            mismatch = root / "mismatch.jsonl"
            mismatch.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "timestamp mismatch"):
                JsonlPoseBackend(mismatch).measurement_for(frame)


if __name__ == "__main__":
    unittest.main()
