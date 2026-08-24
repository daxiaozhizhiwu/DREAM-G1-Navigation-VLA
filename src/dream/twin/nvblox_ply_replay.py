"""Convert a saved triangle mesh into nvblox-compatible spatial blocks."""

from __future__ import annotations

import numpy as np

from .nvblox_mesh import MeshBlock


def triangle_mesh_to_blocks(
    vertices_m: np.ndarray,
    faces: np.ndarray,
    *,
    block_size_m: float,
    vertex_normals: np.ndarray | None = None,
    vertex_colors: np.ndarray | None = None,
) -> tuple[MeshBlock, ...]:
    """Partition faces by centroid while preserving global map-frame vertices."""

    vertices = np.asarray(vertices_m, dtype=np.float32).reshape((-1, 3))
    triangles = np.asarray(faces, dtype=np.int64).reshape((-1, 3))
    if not np.isfinite(block_size_m) or block_size_m <= 0.0:
        raise ValueError("block_size_m must be positive")
    if not len(vertices) or not len(triangles):
        raise ValueError("saved mesh must contain vertices and triangles")
    if np.min(triangles) < 0 or np.max(triangles) >= len(vertices):
        raise ValueError("saved mesh triangle index is out of range")
    if not np.all(np.isfinite(vertices)):
        raise ValueError("saved mesh vertices contain non-finite values")

    normals = None
    if vertex_normals is not None:
        normals = np.asarray(vertex_normals, dtype=np.float32).reshape((-1, 3))
        if len(normals) != len(vertices):
            raise ValueError("vertex normals do not match vertex count")
    colors = None
    if vertex_colors is not None:
        colors = np.asarray(vertex_colors)
        if colors.ndim != 2 or colors.shape[0] != len(vertices) or colors.shape[1] not in {3, 4}:
            raise ValueError("vertex colors must be Nx3 or Nx4")
        colors = colors.astype(np.float32)
        if np.max(colors) > 1.0:
            colors /= 255.0
        colors = np.clip(colors, 0.0, 1.0)
        if colors.shape[1] == 3:
            colors = np.column_stack((colors, np.ones(len(colors), dtype=np.float32)))

    centroids = vertices[triangles].mean(axis=1)
    indices = np.floor(centroids / float(block_size_m)).astype(np.int64)
    groups: dict[tuple[int, int, int], list[int]] = {}
    for face_index, index in enumerate(indices):
        key = tuple(int(value) for value in index)
        groups.setdefault(key, []).append(face_index)

    blocks: list[MeshBlock] = []
    for index in sorted(groups):
        selected_faces = triangles[np.asarray(groups[index], dtype=np.int64)]
        used_vertices, inverse = np.unique(
            selected_faces.reshape(-1), return_inverse=True
        )
        local_faces = inverse.reshape((-1, 3)).astype(np.int32)
        blocks.append(
            MeshBlock(
                index=index,
                vertices_m=vertices[used_vertices],
                triangles=local_faces,
                normals=(
                    np.empty((0, 3), dtype=np.float32)
                    if normals is None
                    else normals[used_vertices]
                ),
                colors_rgba=(
                    np.empty((0, 4), dtype=np.float32)
                    if colors is None
                    else colors[used_vertices]
                ),
            )
        )
    return tuple(blocks)


__all__ = ["triangle_mesh_to_blocks"]

