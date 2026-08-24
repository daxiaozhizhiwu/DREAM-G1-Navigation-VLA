from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from dream.scene_graph.instance_extractor import (
    DreamSceneObject,
    canonical_class_name,
)


def _load_sensor_occupancy(path: Path) -> np.ndarray:
    """Load the raw LiDAR occupancy image, tolerating the legacy RGB overlay."""

    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Could not read LiDAR occupancy image: {path}")
    if image.ndim == 2:
        return image.astype(np.uint8)
    # Old episodes saved the grayscale occupancy in all three channels and
    # painted only the robot/goal markers. Treat those few colored pixels as
    # unknown so visualization overlays never become geometric evidence.
    color = image[:, :, :3].astype(np.int16)
    grayscale = np.max(color, axis=2) - np.min(color, axis=2) <= 3
    occupancy = np.full(color.shape[:2], 205, dtype=np.uint8)
    occupancy[grayscale] = np.rint(np.mean(color[grayscale], axis=1)).astype(
        np.uint8
    )
    return occupancy


def _sample_state(
    occupancy: np.ndarray,
    *,
    world_xy: np.ndarray,
    origin_xy: np.ndarray,
    resolution_m: float,
    radius_cells: int = 1,
) -> str:
    grid_xy = np.rint((world_xy - origin_xy) / resolution_m).astype(int)
    col = int(grid_xy[0])
    row = int(occupancy.shape[0] - 1 - grid_xy[1])
    if not (0 <= row < occupancy.shape[0] and 0 <= col < occupancy.shape[1]):
        return "outside"
    row_min = max(0, row - radius_cells)
    row_max = min(occupancy.shape[0], row + radius_cells + 1)
    col_min = max(0, col - radius_cells)
    col_max = min(occupancy.shape[1], col + radius_cells + 1)
    patch = occupancy[row_min:row_max, col_min:col_max]
    if np.any(patch <= 32):
        return "occupied"
    if np.any(patch >= 245):
        return "free"
    return "unknown"


def annotate_door_sensor_fusion(
    objects: list[DreamSceneObject],
    *,
    occupancy_image_path: str | Path | None,
    occupancy_metadata_path: str | Path | None,
    door_classes: Iterable[str] = ("door",),
) -> dict[str, Any]:
    """Attach sensor-only LiDAR opening evidence to door candidates.

    The open-vocabulary RGB-D score and vertical-panel OBB remain the semantic
    and geometric branches. This routine adds the independent planar-LiDAR
    branch by testing whether the panel normal crosses observed free space and
    whether its lateral endpoints have wall/frame-like occupied support.

    Insufficient LiDAR coverage is explicitly inconclusive rather than a
    rejection. The annotation is auditable and never consumes simulator GT.
    """

    image_path = (
        Path(occupancy_image_path).expanduser().resolve()
        if occupancy_image_path
        else None
    )
    metadata_path = (
        Path(occupancy_metadata_path).expanduser().resolve()
        if occupancy_metadata_path
        else None
    )
    report: dict[str, Any] = {
        "schema_version": "dream/door_sensor_fusion/v1",
        "ground_truth_used": False,
        "occupancy_image_path": str(image_path) if image_path else None,
        "occupancy_metadata_path": str(metadata_path) if metadata_path else None,
        "available": False,
        "door_classes": sorted(
            {canonical_class_name(value) for value in door_classes}
        ),
        "reports": [],
    }
    if (
        image_path is None
        or metadata_path is None
        or not image_path.exists()
        or not metadata_path.exists()
    ):
        report["reason"] = "lidar_occupancy_artifacts_missing"
        return report

    occupancy = _load_sensor_occupancy(image_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    resolution_m = float(metadata["resolution_m"])
    origin_xy = np.asarray(metadata["origin_xy"], dtype=np.float32)
    if occupancy.shape[:2] != (
        int(metadata["height"]),
        int(metadata["width"]),
    ):
        report["reason"] = "lidar_occupancy_shape_mismatch"
        report["image_shape"] = list(occupancy.shape[:2])
        report["metadata_shape"] = [
            int(metadata["height"]),
            int(metadata["width"]),
        ]
        return report

    door_class_set = set(report["door_classes"])
    for obj in objects:
        if canonical_class_name(obj.class_name) not in door_class_set:
            continue
        oriented = obj.geometry_stats.get("oriented_bbox_xy") or {}
        center_xy = np.asarray(
            oriented.get("center_xy", obj.center[:2]),
            dtype=np.float32,
        )
        major_axis = np.asarray(
            oriented.get("major_axis_xy", [1.0, 0.0]),
            dtype=np.float32,
        )
        major_norm = float(np.linalg.norm(major_axis))
        if major_norm <= 1.0e-6:
            major_axis = np.asarray([1.0, 0.0], dtype=np.float32)
        else:
            major_axis /= major_norm
        minor_axis = np.asarray([-major_axis[1], major_axis[0]], dtype=np.float32)
        major_extent = max(
            0.5,
            float(oriented.get("major_extent_m", np.max(obj.extent[:2]))),
        )

        passage_offsets = np.linspace(-0.75, 0.75, 13, dtype=np.float32)
        passage_states = [
            _sample_state(
                occupancy,
                world_xy=center_xy + offset * minor_axis,
                origin_xy=origin_xy,
                resolution_m=resolution_m,
            )
            for offset in passage_offsets
        ]
        known_passage_states = [
            value
            for value in passage_states
            if value in {"free", "occupied"}
        ]
        free_ratio = (
            sum(value == "free" for value in known_passage_states)
            / len(known_passage_states)
            if known_passage_states
            else 0.0
        )
        known_ratio = len(known_passage_states) / len(passage_states)

        endpoint_offset = float(np.clip(0.5 * major_extent, 0.45, 1.10))
        frame_states = [
            _sample_state(
                occupancy,
                world_xy=center_xy + sign * endpoint_offset * major_axis,
                origin_xy=origin_xy,
                resolution_m=resolution_m,
                radius_cells=2,
            )
            for sign in (-1.0, 1.0)
        ]
        occupied_frame_sides = sum(value == "occupied" for value in frame_states)
        sufficient_coverage = bool(known_ratio >= 0.40)
        opening_supported = bool(
            sufficient_coverage
            and (
                free_ratio >= 0.70
                or (free_ratio >= 0.45 and occupied_frame_sides >= 1)
            )
        )
        if not sufficient_coverage:
            lidar_decision = "inconclusive_insufficient_coverage"
        elif opening_supported:
            lidar_decision = "opening_supported"
        else:
            lidar_decision = "opening_not_supported"

        vertical_panel = obj.geometry_stats.get("vertical_panel_prior") or {}
        semantic_margin = float(
            obj.geometry_stats.get("semantic_score_margin", 0.0)
        )
        fusion = {
            "schema_version": "dream/door_sensor_fusion_evidence/v1",
            "ground_truth_used": False,
            "object_id": obj.object_id,
            "class_name": obj.class_name,
            "open_vocabulary_evidence": {
                "confidence": float(obj.confidence),
                "semantic_score_margin": semantic_margin,
                "visual_secondary_confirmation": (
                    "reported separately by mllm_object_verification.json "
                    "when enabled"
                ),
            },
            "vertical_panel_evidence": vertical_panel,
            "lidar_opening_evidence": {
                "decision": lidar_decision,
                "opening_supported": opening_supported,
                "sufficient_coverage": sufficient_coverage,
                "passage_known_ratio": round(float(known_ratio), 6),
                "passage_free_ratio": round(float(free_ratio), 6),
                "frame_endpoint_states": frame_states,
                "occupied_frame_sides": int(occupied_frame_sides),
                "passage_offsets_m": passage_offsets.astype(float).tolist(),
            },
            # Do not turn missing planar-LiDAR coverage into a false negative.
            # A supported opening strengthens the node; a covered conflict is
            # retained for RGB/VLM arbitration and made visible in the audit.
            "fusion_decision": (
                "retained_multimodal_support"
                if opening_supported
                else (
                    "retained_lidar_inconclusive"
                    if not sufficient_coverage
                    else "retained_for_visual_arbitration"
                )
            ),
        }
        obj.geometry_stats["door_sensor_fusion"] = fusion
        report["reports"].append(fusion)

    report["available"] = True
    report["door_count"] = len(report["reports"])
    report["opening_supported_count"] = sum(
        item["lidar_opening_evidence"]["opening_supported"]
        for item in report["reports"]
    )
    report["inconclusive_count"] = sum(
        not item["lidar_opening_evidence"]["sufficient_coverage"]
        for item in report["reports"]
    )
    return report
