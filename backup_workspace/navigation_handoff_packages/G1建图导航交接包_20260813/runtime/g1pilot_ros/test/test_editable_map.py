import math

import numpy as np
import pytest

from g1pilot.navigation.editable_map import (
    EditableOccupancyMap,
    align_saved_map,
    apply_undo,
    editable_map_identity,
    load_editable_map,
    paint_occupancy,
    save_editable_map,
)


def sample_map():
    return EditableOccupancyMap(
        width=5,
        height=4,
        resolution=0.1,
        origin_x=-1.0,
        origin_y=2.0,
        origin_yaw=0.0,
        data=np.array([
            -1, -1, 0, 0, 0,
            0, 100, 100, 0, 0,
            0, 0, 0, 0, 0,
            100, 100, 100, 0, -1,
        ]),
        anchor_pose=(0.2, 2.4, 0.3),
    )


def test_erase_brush_only_changes_occupied_cells_and_undo_restores_them():
    editable = sample_map()
    changes = paint_occupancy(editable, -0.85, 2.15, 0.11, 0)
    assert changes
    assert editable.data[0] == -1
    assert editable.data[6] == 0
    apply_undo(editable, changes)
    assert editable.data[6] == 100
    assert editable.data[7] == 100


def test_saved_map_round_trip_preserves_grid_and_alignment_anchor(tmp_path):
    original = sample_map()
    yaml_path, pgm_path, metadata_path = save_editable_map(
        original, tmp_path / "clean_map.yaml"
    )
    assert yaml_path.is_file()
    assert pgm_path.is_file()
    assert metadata_path.is_file()
    loaded = load_editable_map(yaml_path)
    assert loaded.width == original.width
    assert loaded.height == original.height
    assert loaded.resolution == pytest.approx(original.resolution)
    assert loaded.anchor_pose == pytest.approx(original.anchor_pose)
    assert np.array_equal(loaded.data, original.data)


def test_loading_and_aligning_moves_saved_anchor_to_current_robot_pose(tmp_path):
    original = sample_map()
    yaml_path, _pgm_path, _metadata_path = save_editable_map(
        original, tmp_path / "clean_map.yaml"
    )
    current_pose = (5.0, -3.0, original.anchor_pose[2] + math.pi / 2.0)
    aligned = align_saved_map(load_editable_map(yaml_path), current_pose)
    assert aligned.origin_x == pytest.approx(5.4)
    assert aligned.origin_y == pytest.approx(-4.2)
    assert aligned.origin_yaw == pytest.approx(math.pi / 2.0)
    assert aligned.anchor_pose == pytest.approx(current_pose)


def test_save_requires_explicit_alignment_anchor(tmp_path):
    editable = sample_map()
    editable.anchor_pose = None
    with pytest.raises(ValueError, match="alignment anchor"):
        save_editable_map(editable, tmp_path / "unsafe.yaml")


def test_fixed_map_identity_is_content_stable_and_coordinate_sensitive():
    original = sample_map()
    assert editable_map_identity(original) == editable_map_identity(
        original.clone())
    moved = original.clone()
    moved.origin_x += 1.0
    assert editable_map_identity(moved) != editable_map_identity(original)
