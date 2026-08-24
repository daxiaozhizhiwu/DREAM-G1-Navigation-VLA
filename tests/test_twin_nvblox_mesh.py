from __future__ import annotations

import numpy as np
import pytest

from dream.twin.nvblox_mesh import (
    MeshBlock,
    MeshBlockChangeTracker,
    MeshChunkStore,
    NvbloxMeshUpdate,
    block_prim_name,
    chunk_incremental_mesh_update,
    decode_mesh_update,
    encode_mesh_update,
    filter_mesh_update_oriented_volumes,
    transform_normals,
    transform_vertices,
)


def cube_block(index=(0, 0, 0)) -> MeshBlock:
    return MeshBlock(
        index=index,
        vertices_m=np.asarray(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            dtype=np.float32,
        ),
        triangles=np.asarray([[0, 1, 2]], dtype=np.int32),
        normals=np.asarray([[0.0, 0.0, 1.0]] * 3, dtype=np.float32),
        colors_rgba=np.asarray([[1.0, 0.0, 0.0, 1.0]] * 3, dtype=np.float32),
    )


def update(seq: int, blocks, clear=False) -> NvbloxMeshUpdate:
    return NvbloxMeshUpdate(
        seq=seq,
        stamp_ns=100 + seq,
        frame_id="map",
        block_size_m=0.4,
        clear=clear,
        blocks=tuple(blocks),
        source="live_ros",
    )


def test_roundtrip_preserves_incremental_mesh() -> None:
    original = update(3, [cube_block((-1, 2, 0))], clear=True)
    decoded = decode_mesh_update(encode_mesh_update(original))
    assert decoded.seq == 3
    assert decoded.clear
    assert decoded.bridge_published_ns is not None
    assert decoded.blocks[0].index == (-1, 2, 0)
    np.testing.assert_allclose(decoded.blocks[0].vertices_m, original.blocks[0].vertices_m)
    np.testing.assert_array_equal(decoded.blocks[0].triangles, original.blocks[0].triangles)


def test_empty_block_deletes_and_clear_replaces_store() -> None:
    store = MeshChunkStore()
    store.apply(update(0, [cube_block((0, 0, 0)), cube_block((1, 0, 0))], clear=True))
    deletion = MeshBlock(
        index=(0, 0, 0),
        vertices_m=np.empty((0, 3)),
        triangles=np.empty((0, 3), dtype=np.int32),
        normals=np.empty((0, 3)),
        colors_rgba=np.empty((0, 4)),
    )
    result = store.apply(update(1, [deletion]))
    assert result == {"changed": 0, "removed": 1, "current": 1}
    store.apply(update(3, [cube_block((5, 0, 0))], clear=True))
    assert set(store.blocks) == {(5, 0, 0)}
    assert store.sequence_gaps == 1


def test_transform_and_usd_safe_block_name() -> None:
    transform = np.eye(4)
    transform[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    transform[:3, 3] = [2.0, 3.0, 4.0]
    points = transform_vertices(np.asarray([[1.0, 0.0, 0.0]]), transform)
    normals = transform_normals(np.asarray([[1.0, 0.0, 0.0]]), transform)
    np.testing.assert_allclose(points, [[2.0, 4.0, 4.0]])
    np.testing.assert_allclose(normals, [[0.0, 1.0, 0.0]])
    assert block_prim_name((-2, 0, 7)) == "block_m2_p0_p7"


def test_invalid_triangle_is_rejected() -> None:
    with pytest.raises(ValueError, match="outside"):
        MeshBlock(
            index=(0, 0, 0),
            vertices_m=[[0.0, 0.0, 0.0]],
            triangles=[[0, 1, 2]],
            normals=[],
            colors_rgba=[],
        )


def test_change_tracker_skips_identical_full_snapshot_and_deletes_stale_blocks() -> None:
    tracker = MeshBlockChangeTracker()
    initial = tracker.plan(
        update(0, [cube_block((0, 0, 0)), cube_block((1, 0, 0))], clear=True)
    )
    assert len(initial.changed) == 2
    assert initial.deleted == ()
    tracker.commit(initial)

    identical = tracker.plan(
        update(1, [cube_block((0, 0, 0)), cube_block((1, 0, 0))], clear=True)
    )
    assert identical.changed == ()
    assert identical.deleted == ()
    assert identical.skipped_identical == 2
    tracker.commit(identical)

    changed_block = cube_block((0, 0, 0))
    changed_block.vertices_m[0, 0] = 0.25
    replacement = tracker.plan(update(2, [changed_block], clear=True))
    assert tuple(block.index for block in replacement.changed) == ((0, 0, 0),)
    assert replacement.deleted == ((1, 0, 0),)


def test_incremental_update_chunking_preserves_order_and_clear_is_atomic() -> None:
    original = update(10, [cube_block((number, 0, 0)) for number in range(5)])
    chunks = chunk_incremental_mesh_update(original, 2)
    assert [chunk.seq for chunk in chunks] == [10, 11, 12]
    assert [len(chunk.blocks) for chunk in chunks] == [2, 2, 1]
    assert all(not chunk.clear for chunk in chunks)

    full = update(20, [cube_block((number, 0, 0)) for number in range(5)], clear=True)
    assert chunk_incremental_mesh_update(full, 2) == (full,)


def test_incremental_deletion_is_planned_once() -> None:
    tracker = MeshBlockChangeTracker()
    initial = tracker.plan(update(0, [cube_block()], clear=True))
    tracker.commit(initial)
    deletion = MeshBlock(
        index=(0, 0, 0),
        vertices_m=[],
        triangles=[],
        normals=[],
        colors_rgba=[],
    )
    planned = tracker.plan(update(1, [deletion]))
    assert planned.deleted == ((0, 0, 0),)
    tracker.commit(planned)
    assert tracker.plan(update(2, [deletion])).deleted == ()


def test_visual_table_volume_removes_only_covered_mesh_triangles() -> None:
    block = MeshBlock(
        index=(0, 0, 0),
        vertices_m=np.asarray(
            [
                [0.0, 0.0, 0.8],
                [0.2, 0.0, 0.8],
                [0.0, 0.2, 0.8],
                [2.0, 2.0, 0.8],
                [2.2, 2.0, 0.8],
                [2.0, 2.2, 0.8],
            ],
            dtype=np.float32,
        ),
        triangles=np.asarray([[0, 1, 2], [3, 4, 5]], dtype=np.int32),
        normals=np.asarray([[0.0, 0.0, 1.0]] * 6, dtype=np.float32),
        colors_rgba=np.asarray([[1.0, 1.0, 1.0, 1.0]] * 6, dtype=np.float32),
    )
    filtered, removed = filter_mesh_update_oriented_volumes(
        update(7, [block]),
        [
            {
                "center_xy_m": [0.1, 0.1],
                "size_xy_m": [0.8, 0.8],
                "yaw_rad": 0.0,
                "z_min_m": 0.1,
                "z_max_m": 1.0,
            }
        ],
    )

    assert removed == 1
    np.testing.assert_array_equal(filtered.blocks[0].triangles, [[3, 4, 5]])
