"""First-frame Coke-can bootstrap and dynamic-depth exclusion helpers.

The functions in this module are deliberately independent of ROS, Isaac Sim,
and FoundationPose.  This keeps the quality gates testable with recorded RGB-D
frames and makes the live path consume the exact same evidence as replay.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .foundationpose_stream import validate_disjoint_instance_masks
from .frame_conventions import validate_rigid_transform


BOOTSTRAP_FRAME_SCHEMA_VERSION = "dream/rgbd-bootstrap-frame/v1"


def array_sha256(value: np.ndarray) -> str:
    """Hash decoded array content together with shape and dtype."""

    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(b"\0")
    digest.update(",".join(str(item) for item in array.shape).encode("ascii"))
    digest.update(b"\0")
    digest.update(array.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class CokeBootstrapCandidate:
    """One detector/SAM instance before assigning its persistent ID."""

    source_id: str
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    mask: np.ndarray
    mask_path: Path | None = None

    def __post_init__(self) -> None:
        mask = np.asarray(self.mask, dtype=bool)
        if mask.ndim != 2:
            raise ValueError("candidate mask must be two-dimensional")
        if not np.any(mask):
            raise ValueError("candidate mask must not be empty")
        bbox = tuple(float(value) for value in self.bbox_xyxy)
        if len(bbox) != 4 or not all(np.isfinite(value) for value in bbox):
            raise ValueError("candidate bbox must contain four finite values")
        confidence = float(self.confidence)
        if not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("candidate confidence must be within [0, 1]")
        object.__setattr__(self, "mask", mask)
        object.__setattr__(self, "bbox_xyxy", bbox)
        object.__setattr__(self, "confidence", confidence)

    @property
    def center_x(self) -> float:
        return 0.5 * (self.bbox_xyxy[0] + self.bbox_xyxy[2])


def _mask_border_distance(mask: np.ndarray) -> int:
    ys, xs = np.nonzero(mask)
    height, width = mask.shape
    return int(min(xs.min(), ys.min(), width - 1 - xs.max(), height - 1 - ys.max()))


def validate_coke_bootstrap(
    candidates: Sequence[CokeBootstrapCandidate],
    depth_mm: np.ndarray,
    *,
    minimum_objects: int = 1,
    maximum_objects: int = 32,
    minimum_confidence: float = 0.20,
    minimum_mask_pixels: int = 80,
    minimum_valid_depth_ratio: float = 0.60,
    minimum_depth_m: float = 0.15,
    maximum_depth_m: float = 3.0,
    border_margin_px: int = 3,
    maximum_overlap_iou: float = 0.02,
) -> dict[str, Any]:
    """Validate detector output without silently repairing bad initialization.

    The returned report is useful for both an operator-facing overlay and an
    automated acceptance gate.  A failed report never assigns persistent IDs.
    """

    depth = np.asarray(depth_mm)
    if depth.ndim != 2:
        raise ValueError("depth_mm must be a two-dimensional image")
    if depth.dtype.kind not in {"u", "i", "f"}:
        raise ValueError("depth_mm must be numeric")
    if minimum_objects < 1 or maximum_objects < minimum_objects:
        raise ValueError("invalid object-count bounds")
    if border_margin_px < 0:
        raise ValueError("border_margin_px cannot be negative")

    reasons: list[str] = []
    if not minimum_objects <= len(candidates) <= maximum_objects:
        reasons.append(
            f"expected {minimum_objects}..{maximum_objects} instances, found {len(candidates)}"
        )
    metrics: list[dict[str, Any]] = []
    masks: dict[str, np.ndarray] = {}
    for index, candidate in enumerate(candidates, start=1):
        mask = candidate.mask
        if mask.shape != depth.shape:
            reasons.append(
                f"{candidate.source_id}: mask shape {mask.shape} != depth shape {depth.shape}"
            )
            continue
        key = candidate.source_id or f"candidate_{index:03d}"
        masks[key] = mask
        pixels = int(np.count_nonzero(mask))
        values_mm = np.asarray(depth[mask], dtype=np.float64)
        valid = np.isfinite(values_mm) & (values_mm > 0.0)
        valid_ratio = float(np.count_nonzero(valid)) / max(1, pixels)
        median_depth_m = (
            None
            if not np.any(valid)
            else float(np.median(values_mm[valid]) * 0.001)
        )
        border_distance = _mask_border_distance(mask)
        candidate_reasons: list[str] = []
        if candidate.confidence < minimum_confidence:
            candidate_reasons.append(
                f"confidence {candidate.confidence:.3f} < {minimum_confidence:.3f}"
            )
        if pixels < minimum_mask_pixels:
            candidate_reasons.append(
                f"mask pixels {pixels} < {minimum_mask_pixels}"
            )
        if valid_ratio < minimum_valid_depth_ratio:
            candidate_reasons.append(
                f"valid depth ratio {valid_ratio:.3f} < {minimum_valid_depth_ratio:.3f}"
            )
        if median_depth_m is None or not minimum_depth_m <= median_depth_m <= maximum_depth_m:
            candidate_reasons.append(
                f"median depth {median_depth_m!r} outside [{minimum_depth_m}, {maximum_depth_m}] m"
            )
        if border_distance < border_margin_px:
            candidate_reasons.append(
                f"mask touches frame margin ({border_distance} px < {border_margin_px} px)"
            )
        reasons.extend(f"{key}: {reason}" for reason in candidate_reasons)
        metrics.append(
            {
                "source_id": key,
                "class_name": candidate.class_name,
                "confidence": candidate.confidence,
                "bbox_xyxy": list(candidate.bbox_xyxy),
                "mask_pixels": pixels,
                "valid_depth_ratio": valid_ratio,
                "median_depth_m": median_depth_m,
                "border_distance_px": border_distance,
                "passed": not candidate_reasons,
                "failure_reasons": candidate_reasons,
            }
        )

    pairwise_iou: dict[str, float] = {}
    if len(masks) >= 2 and all(mask.shape == depth.shape for mask in masks.values()):
        try:
            pairwise_iou = validate_disjoint_instance_masks(
                masks, maximum_overlap_iou=maximum_overlap_iou
            )
        except ValueError as exc:
            reasons.append(str(exc))
    return {
        "status": "PASS" if not reasons else "FAIL",
        "candidate_count": len(candidates),
        "expected_object_count": [minimum_objects, maximum_objects],
        "candidate_metrics": metrics,
        "pairwise_mask_iou": pairwise_iou,
        "failure_reasons": reasons,
        "persistent_id_assignment": (
            "left_to_right_in_validated_bootstrap_frame_only; subsequent identity is tracker-owned"
        ),
        "ground_truth_consumed": False,
    }


def projected_mesh_mask(
    vertices_m: np.ndarray,
    camera_T_object: np.ndarray,
    camera_K: np.ndarray,
    image_shape: tuple[int, int],
    *,
    dilation_px: int = 4,
) -> np.ndarray:
    """Render a conservative 2-D convex hull from an estimated 6-D pose."""

    vertices = np.asarray(vertices_m, dtype=np.float64).reshape((-1, 3))
    transform = validate_rigid_transform(camera_T_object, "camera_T_object")
    intrinsics = np.asarray(camera_K, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(vertices)) or not np.all(np.isfinite(intrinsics)):
        raise ValueError("mesh vertices and camera intrinsics must be finite")
    if dilation_px < 0:
        raise ValueError("dilation_px cannot be negative")
    height, width = (int(image_shape[0]), int(image_shape[1]))
    if height < 1 or width < 1:
        raise ValueError("image shape must be positive")
    camera_points = (transform[:3, :3] @ vertices.T).T + transform[:3, 3]
    in_front = camera_points[:, 2] > 1.0e-4
    camera_points = camera_points[in_front]
    mask = np.zeros((height, width), dtype=bool)
    if len(camera_points) < 3:
        return mask
    pixels_h = (intrinsics @ camera_points.T).T
    pixels = pixels_h[:, :2] / pixels_h[:, 2:3]
    finite = np.all(np.isfinite(pixels), axis=1)
    pixels = pixels[finite]
    if len(pixels) < 3:
        return mask
    pixels[:, 0] = np.clip(pixels[:, 0], 0, width - 1)
    pixels[:, 1] = np.clip(pixels[:, 1], 0, height - 1)
    hull = cv2.convexHull(np.rint(pixels).astype(np.int32))
    cv2.fillConvexPoly(mask.view(np.uint8), hull, 1)
    if dilation_px:
        size = 2 * dilation_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        mask = cv2.dilate(mask.astype(np.uint8), kernel) > 0
    return mask


def exclude_masks_from_depth(
    depth_mm: np.ndarray,
    masks: Sequence[np.ndarray],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Zero dynamic-object pixels while preserving the original depth array."""

    depth = np.asarray(depth_mm)
    if depth.ndim != 2:
        raise ValueError("depth_mm must be two-dimensional")
    union = np.zeros(depth.shape, dtype=bool)
    for mask in masks:
        value = np.asarray(mask, dtype=bool)
        if value.shape != depth.shape:
            raise ValueError("dynamic-object mask shape does not match depth")
        union |= value
    result = np.array(depth, copy=True)
    valid_before = int(np.count_nonzero(result))
    removed_valid = int(np.count_nonzero(union & (result > 0)))
    result[union] = 0
    return result, {
        "mask_count": len(masks),
        "union_pixels": int(np.count_nonzero(union)),
        "removed_valid_depth_pixels": removed_valid,
        "valid_depth_pixels_before": valid_before,
        "valid_depth_pixels_after": int(np.count_nonzero(result)),
    }


def load_bootstrap_frame(
    target_config_path: str | Path,
    *,
    expected_width: int,
    expected_height: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray] | None:
    """Load and hash-check an optional exact-frame registration bundle."""

    config_path = Path(target_config_path).expanduser().resolve()
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    contract = payload.get("initialization_frame") if isinstance(payload, dict) else None
    if contract is None:
        return None
    if not isinstance(contract, Mapping):
        raise ValueError("initialization_frame must be a JSON object")
    if contract.get("schema_version") != BOOTSTRAP_FRAME_SCHEMA_VERSION:
        raise ValueError("unsupported initialization_frame schema_version")

    def resolve(name: str) -> Path:
        raw = Path(str(contract.get(name) or "")).expanduser()
        path = raw if raw.is_absolute() else config_path.parent / raw
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"initialization frame {name} not found: {path}")
        return path

    rgb_path = resolve("rgb_path")
    depth_path = resolve("depth_path")
    intrinsics_path = resolve("intrinsics_path")
    rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    intrinsics = np.load(intrinsics_path, allow_pickle=False)
    if rgb_bgr is None or depth is None:
        raise ValueError("failed to decode initialization RGB-D frame")
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
    expected_shape = (int(expected_height), int(expected_width))
    if rgb.shape[:2] != expected_shape or depth.shape != expected_shape:
        raise ValueError(
            f"initialization RGB-D shape does not match {expected_shape}: "
            f"rgb={rgb.shape[:2]} depth={depth.shape}"
        )
    intrinsics = np.asarray(intrinsics, dtype=np.float64).reshape(3, 3)
    for name, value in (("rgb_array_sha256", rgb), ("depth_array_sha256", depth)):
        expected = str(contract.get(name) or "")
        actual = array_sha256(value)
        if not expected or actual != expected:
            raise ValueError(f"initialization frame {name} mismatch: {actual} != {expected}")
    return dict(contract), rgb, np.asarray(depth), intrinsics


__all__ = [
    "BOOTSTRAP_FRAME_SCHEMA_VERSION",
    "CokeBootstrapCandidate",
    "array_sha256",
    "exclude_masks_from_depth",
    "load_bootstrap_frame",
    "projected_mesh_mask",
    "validate_coke_bootstrap",
]
