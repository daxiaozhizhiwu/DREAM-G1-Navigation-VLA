"""Persistent, manually editable occupancy maps for supervised navigation."""

from __future__ import annotations

import json
import hashlib
import math
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import yaml

from .frame_utils import wrap_angle


@dataclass
class EditableOccupancyMap:
    width: int
    height: int
    resolution: float
    origin_x: float
    origin_y: float
    origin_yaw: float
    data: np.ndarray
    frame_id: str = "map"
    anchor_pose: tuple[float, float, float] | None = None

    def __post_init__(self):
        self.width = int(self.width)
        self.height = int(self.height)
        self.resolution = float(self.resolution)
        self.data = np.asarray(self.data, dtype=np.int16).reshape(-1)
        if self.width <= 0 or self.height <= 0 or self.resolution <= 0.0:
            raise ValueError("map dimensions and resolution must be positive")
        if self.data.size != self.width * self.height:
            raise ValueError("occupancy data size does not match dimensions")

    def clone(self):
        return replace(self, data=self.data.copy())


def editable_map_identity(editable_map, prefix="g1map"):
    """Return a stable content identity without changing map coordinates."""

    digest = hashlib.sha256()
    metadata = (
        editable_map.width,
        editable_map.height,
        editable_map.resolution,
        editable_map.origin_x,
        editable_map.origin_y,
        editable_map.origin_yaw,
        editable_map.frame_id,
    )
    digest.update(repr(metadata).encode("utf-8"))
    digest.update(np.asarray(editable_map.data, dtype=np.int16).tobytes())
    return f"{str(prefix)}-{digest.hexdigest()[:16]}"


def aligned_map_origin(
    origin_x,
    origin_y,
    origin_yaw,
    saved_anchor_pose,
    current_robot_pose,
):
    """Align a saved map so its anchor coincides with the current robot pose."""
    saved_x, saved_y, saved_yaw = map(float, saved_anchor_pose)
    current_x, current_y, current_yaw = map(float, current_robot_pose)
    rotation = wrap_angle(current_yaw - saved_yaw)
    relative_x = float(origin_x) - saved_x
    relative_y = float(origin_y) - saved_y
    cosine, sine = math.cos(rotation), math.sin(rotation)
    return (
        current_x + cosine * relative_x - sine * relative_y,
        current_y + sine * relative_x + cosine * relative_y,
        wrap_angle(float(origin_yaw) + rotation),
    )


def align_saved_map(editable_map, current_robot_pose):
    if editable_map.anchor_pose is None:
        raise ValueError("saved map does not contain an alignment anchor")
    origin = aligned_map_origin(
        editable_map.origin_x,
        editable_map.origin_y,
        editable_map.origin_yaw,
        editable_map.anchor_pose,
        current_robot_pose,
    )
    aligned = editable_map.clone()
    aligned.origin_x, aligned.origin_y, aligned.origin_yaw = origin
    aligned.anchor_pose = tuple(map(float, current_robot_pose))
    return aligned


def world_to_grid(editable_map, world_x, world_y):
    delta_x = float(world_x) - editable_map.origin_x
    delta_y = float(world_y) - editable_map.origin_y
    cosine = math.cos(editable_map.origin_yaw)
    sine = math.sin(editable_map.origin_yaw)
    local_x = cosine * delta_x + sine * delta_y
    local_y = -sine * delta_x + cosine * delta_y
    return (
        int(math.floor(local_x / editable_map.resolution)),
        int(math.floor(local_y / editable_map.resolution)),
    )


def paint_occupancy(editable_map, world_x, world_y, radius_m, value):
    """Paint a circular world-frame brush and return changed index/value pairs."""
    radius_m = float(radius_m)
    if radius_m <= 0.0:
        raise ValueError("brush radius must be positive")
    value = int(value)
    if value not in (-1, 0, 100):
        raise ValueError("paint value must be unknown, free, or occupied")
    center_x, center_y = world_to_grid(editable_map, world_x, world_y)
    radius_cells = max(1, int(math.ceil(radius_m / editable_map.resolution)))
    grid = editable_map.data.reshape(editable_map.height, editable_map.width)
    changes = []
    for row in range(
        max(0, center_y - radius_cells),
        min(editable_map.height, center_y + radius_cells + 1),
    ):
        for column in range(
            max(0, center_x - radius_cells),
            min(editable_map.width, center_x + radius_cells + 1),
        ):
            distance = math.hypot(column - center_x, row - center_y)
            if distance > radius_cells:
                continue
            old_value = int(grid[row, column])
            # Erasing false obstacles must not silently convert unknown space
            # into traversable free space.
            if value == 0 and old_value < 50:
                continue
            if old_value == value:
                continue
            index = row * editable_map.width + column
            changes.append((index, old_value, value))
            editable_map.data[index] = value
    return changes


def apply_undo(editable_map, changes):
    for index, old_value, _new_value in changes:
        editable_map.data[int(index)] = int(old_value)


def _metadata_path(yaml_path):
    return Path(yaml_path).with_suffix(".g1map.json")


def save_editable_map(editable_map, yaml_path):
    """Atomically save Nav2 PGM/YAML plus the robot alignment anchor."""
    if editable_map.anchor_pose is None:
        raise ValueError("set a robot alignment anchor before saving")
    yaml_path = Path(yaml_path).expanduser().resolve()
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    pgm_path = yaml_path.with_suffix(".pgm")
    metadata_path = _metadata_path(yaml_path)

    grid = editable_map.data.reshape(editable_map.height, editable_map.width)
    image = np.full(grid.shape, 205, dtype=np.uint8)
    image[grid == 0] = 254
    image[grid >= 50] = 0
    image = np.flipud(image)
    temporary_pgm = pgm_path.with_name(f".{pgm_path.stem}.tmp.pgm")
    if not cv2.imwrite(str(temporary_pgm), image):
        raise OSError(f"cannot write map image {temporary_pgm}")
    temporary_pgm.replace(pgm_path)

    yaml_content = (
        f'image: {pgm_path.name}\n'
        'mode: trinary\n'
        f'resolution: {editable_map.resolution:.12g}\n'
        'origin: '
        f'[{editable_map.origin_x:.12g}, {editable_map.origin_y:.12g}, '
        f'{editable_map.origin_yaw:.12g}]\n'
        'negate: 0\n'
        'occupied_thresh: 0.65\n'
        'free_thresh: 0.25\n'
    )
    temporary_yaml = yaml_path.with_name(f".{yaml_path.name}.tmp")
    temporary_yaml.write_text(yaml_content, encoding="utf-8")
    temporary_yaml.replace(yaml_path)

    metadata = {
        "format": "g1pilot-editable-map-v1",
        "frame_id": editable_map.frame_id,
        "anchor_pose": list(map(float, editable_map.anchor_pose)),
    }
    temporary_metadata = metadata_path.with_name(
        f".{metadata_path.name}.tmp"
    )
    temporary_metadata.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_metadata.replace(metadata_path)
    return yaml_path, pgm_path, metadata_path


def load_editable_map(yaml_path):
    yaml_path = Path(yaml_path).expanduser().resolve()
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    image_path = Path(config["image"])
    if not image_path.is_absolute():
        image_path = yaml_path.parent / image_path
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"cannot read occupancy image {image_path}")
    if int(config.get("negate", 0)):
        occupancy_probability = image.astype(np.float32) / 255.0
    else:
        occupancy_probability = (255.0 - image.astype(np.float32)) / 255.0
    occupied_threshold = float(config.get("occupied_thresh", 0.65))
    free_threshold = float(config.get("free_thresh", 0.25))
    grid = np.full(image.shape, -1, dtype=np.int16)
    grid[occupancy_probability > occupied_threshold] = 100
    grid[occupancy_probability < free_threshold] = 0
    # nav2_map_server writes unknown PGM pixels as 205 even when its YAML
    # reports the newer 0.25 default free threshold. Preserve that sentinel.
    if not int(config.get("negate", 0)):
        grid[image == 205] = -1
    grid = np.flipud(grid)

    origin = config.get("origin", [0.0, 0.0, 0.0])
    metadata_path = _metadata_path(yaml_path)
    anchor_pose = None
    frame_id = "map"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("format") != "g1pilot-editable-map-v1":
            raise ValueError("unsupported G1 map metadata format")
        anchor_pose = tuple(map(float, metadata["anchor_pose"]))
        frame_id = str(metadata.get("frame_id") or "map")
    return EditableOccupancyMap(
        width=image.shape[1],
        height=image.shape[0],
        resolution=float(config["resolution"]),
        origin_x=float(origin[0]),
        origin_y=float(origin[1]),
        origin_yaw=float(origin[2]),
        data=grid.reshape(-1),
        frame_id=frame_id,
        anchor_pose=anchor_pose,
    )
