from __future__ import annotations

import numpy as np

from dream.twin.nvblox_ply_replay import triangle_mesh_to_blocks


def test_triangle_mesh_partition_preserves_all_faces_and_global_vertices() -> None:
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.0],
            [0.0, 0.2, 0.0],
            [1.0, 0.0, 0.0],
            [1.2, 0.0, 0.0],
            [1.0, 0.2, 0.0],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    colors = np.tile(np.array([[255, 0, 0, 255]], dtype=np.uint8), (6, 1))
    blocks = triangle_mesh_to_blocks(
        vertices,
        faces,
        block_size_m=0.5,
        vertex_colors=colors,
    )
    assert len(blocks) == 2
    assert sum(len(block.triangles) for block in blocks) == 2
    assert all(np.max(block.colors_rgba) <= 1.0 for block in blocks)
    reconstructed = np.concatenate([block.vertices_m for block in blocks])
    assert np.isclose(reconstructed[:, 0].min(), 0.0)
    assert np.isclose(reconstructed[:, 0].max(), 1.2)

