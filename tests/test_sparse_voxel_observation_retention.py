import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch

from dream.mapping.voxel.voxel import Frame, SparseVoxelMap


class _SemanticMemoryStub:
    def __init__(self) -> None:
        self._obs_counts = torch.tensor([0], dtype=torch.int32)

    def get_pointcloud(self):
        return (
            torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32),
            torch.tensor([[0.25, 0.75]], dtype=torch.float32),
            torch.tensor([1.0], dtype=torch.float32),
            torch.tensor([[10, 20, 30]], dtype=torch.uint8),
        )


class SparseVoxelObservationRetentionTest(unittest.TestCase):
    def test_compact_process_does_not_compress_or_retain_dense_features(self) -> None:
        voxel_map = SparseVoxelMap.__new__(SparseVoxelMap)
        voxel_map.image_shape = None
        voxel_map.use_median_filter = False
        voxel_map.use_derivative_filter = False
        voxel_map.min_depth = 0.25
        voxel_map.max_depth = 5.0
        voxel_map.compact_observations = True
        voxel_map.compression_features = True
        voxel_map.observations = {}
        dense_features = torch.ones((2, 3, 8), dtype=torch.float32)
        voxel_map.add_to_semantic_memory = Mock(return_value=dense_features)
        voxel_map.feature_compression = Mock(
            side_effect=AssertionError("compact observations must skip feature compression")
        )

        identity = np.eye(4, dtype=np.float32)
        voxel_map.process_rgbd_images(
            rgb=np.full((2, 3, 3), 127, dtype=np.uint8),
            depth=np.full((2, 3), 1.5, dtype=np.float32),
            intrinsics=np.eye(3, dtype=np.float32),
            camera_pose=identity,
            base_pose=identity,
            tracking_in_map_pose=identity,
            camera_in_tracking_pose=identity,
            base_in_tracking_pose=identity,
            obs_id=0,
        )

        observation = voxel_map.observations[0]
        self.assertEqual(observation.rgb.dtype, torch.uint8)
        self.assertEqual(observation.depth.dtype, torch.float32)
        self.assertIsNone(observation.valid_depth)
        self.assertIsNone(observation.feats)
        voxel_map.feature_compression.assert_not_called()

    def test_periodic_pickle_can_omit_images_but_keep_camera_metadata(self) -> None:
        voxel_map = SparseVoxelMap.__new__(SparseVoxelMap)
        voxel_map.log = "/tmp/dream_sparse_voxel_retention_test"
        voxel_map.compact_observations = True
        voxel_map.semantic_memory = _SemanticMemoryStub()
        identity = torch.eye(4, dtype=torch.float32)
        voxel_map.observations = {
            0: Frame(
                camera_pose=identity,
                base_pose=identity,
                camera_K=torch.eye(3, dtype=torch.float32),
                rgb=torch.zeros((2, 3, 3), dtype=torch.uint8),
                depth=torch.ones((2, 3), dtype=torch.float32),
                valid_depth=None,
                obs_id=0,
                feats=None,
                info={"image_name": "000000.png"},
            )
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            output = Path(temporary_directory) / "checkpoint.pkl"
            voxel_map.write_to_pickle(
                str(output),
                include_observation_images=False,
            )
            with output.open("rb") as stream:
                payload = pickle.load(stream)

        self.assertEqual(payload["rgb"], [])
        self.assertEqual(payload["depth"], [])
        self.assertEqual(len(payload["camera_poses"]), 1)
        self.assertEqual(payload["image_name"], ["000000.png"])
        self.assertEqual(
            payload["observation_storage"],
            {"count": 1, "images_included": False, "compact": True},
        )
        self.assertEqual(tuple(payload["combined_feats"].shape), (1, 2))


if __name__ == "__main__":
    unittest.main()
