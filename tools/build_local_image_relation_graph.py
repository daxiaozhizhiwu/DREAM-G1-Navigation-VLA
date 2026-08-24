#!/usr/bin/env python3
"""Build a local 2D relation graph from one or more RGB images.

This standalone tool is intentionally independent from the G1 live mapper. It
is used to validate fine-grained object recognition and local relation parsing
before wiring heavy detectors into the real-time loop.

Backends:
  - owl: open-vocabulary OWLv2 detector from transformers.
  - proposals: consume detector proposal JSON, e.g. from RAM+GroundingDINO+SAM2.
"""

from __future__ import annotations

import argparse
import math
import os
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.scene_graph.instance_extractor import canonical_class_name, load_name_list, merge_names  # noqa: E402
from dream.scene_graph.taxonomy import (  # noqa: E402
    is_support_self_alias,
    load_taxonomy_aliases,
)


SUPPORT_CLASSES = {
    "table",
    "desk",
    "shelf",
    "service counter",
    "counter",
    "countertop",
    "cabinet",
    "plate",
    "yellow plate",
    "green plate",
    "tray",
    "box",
}
CONTAINER_CLASSES = {
    "box",
    "basket",
    "bin",
    "drawer",
    "cabinet",
    "cup",
    "bowl",
    "plate",
    "yellow plate",
    "green plate",
}

# Parent nouns that the inventory VLM may use in its short location field.
# Only explicit support phrases (for example, "on the nightstand") are used;
# incidental mentions such as "near the bed" do not change the association.
INVENTORY_SUPPORT_ALIASES = {
    "bedside table": "nightstand",
    "night stand": "nightstand",
    "nightstand": "nightstand",
    "counter top": "countertop",
    "countertop": "countertop",
    "refrigerator": "refrigerator",
    "bookshelf": "shelf",
    "cabinet": "cabinet",
    "counter": "counter",
    "drawer": "drawer",
    "fridge": "fridge",
    "shelf": "shelf",
    "table": "table",
    "desk": "desk",
    "stand": "stand",
    "chair": "chair",
    "sofa": "sofa",
    "couch": "sofa",
    "bed": "bed",
    "basket": "basket",
    "box": "box",
    "bin": "bin",
}


def parse_name_set(text: str | None) -> set[str]:
    return {canonical_class_name(item) for item in str(text or "").split(",") if canonical_class_name(item)}


def inventory_reported_support_claims(obj: "LocalObject") -> list[set[str]]:
    """Extract explicit support claims separately for every inventory pass.

    Keeping the per-pass claims matters: a coverage-review answer may correct
    or qualify the initial inventory.  Treating their union as one certain
    claim can wrongly discard a geometrically valid object when only one pass
    names a neighbouring support.
    """

    locations = obj.attributes.get("inventory_locations")
    if not isinstance(locations, list):
        return []
    claims: list[set[str]] = []
    relation_prefix = r"(?:on(?:\s+top\s+of)?|inside|within|in)\s+(?:the\s+|a\s+|an\s+)?"
    for location in locations:
        normalized = re.sub(r"[_-]+", " ", str(location or "").strip().lower())
        reported: set[str] = set()
        for alias, canonical in sorted(
            INVENTORY_SUPPORT_ALIASES.items(), key=lambda item: len(item[0]), reverse=True
        ):
            if re.search(relation_prefix + re.escape(alias) + r"\b", normalized):
                reported.add(canonical_class_name(canonical))
        claims.append(reported)
    return claims


def inventory_reported_support_classes(obj: "LocalObject") -> set[str]:
    """Return the union of explicit support/container claims for reporting."""

    return set().union(*inventory_reported_support_claims(obj)) if obj.attributes.get(
        "inventory_locations"
    ) else set()


def inventory_has_unanimous_support_conflict(
    obj: "LocalObject", target_classes: set[str]
) -> bool:
    """Return true only when every inventory pass explicitly names another support.

    A single inventory pass remains actionable.  With multiple passes, an
    omitted or target-support claim makes the language evidence ambiguous, so
    the detector/mask geometry decides instead of hard-rejecting the object.
    """

    normalized_targets = {
        normalize_target_support_label(target)
        for target in target_classes
        if canonical_class_name(target)
    }

    def claim_matches_requested_support(claim: str) -> bool:
        normalized_claim = canonical_class_name(claim)
        return any(
            normalize_target_support_label(normalized_claim) == target
            or normalized_claim
            in TARGET_SUPPORT_CONTEXT_EQUIVALENTS.get(target, set())
            for target in normalized_targets
        )

    claims = inventory_reported_support_claims(obj)
    return bool(
        claims
        and all(
            claim
            and not any(
                claim_matches_requested_support(reported_support)
                for reported_support in claim
            )
            for claim in claims
        )
    )


def parse_roi(raw: str | None, image_size: tuple[int, int]) -> tuple[float, float, float, float] | None:
    if not raw:
        return None
    values = [float(item.strip()) for item in raw.split(",") if item.strip()]
    if len(values) != 4:
        raise ValueError("ROI must be four comma-separated values: x1,y1,x2,y2")
    width, height = image_size
    x1, y1, x2, y2 = values
    if all(0.0 <= value <= 1.0 for value in values):
        x1 *= width
        x2 *= width
        y1 *= height
        y2 *= height
    x1, x2 = sorted((max(0.0, x1), min(float(width), x2)))
    y1, y2 = sorted((max(0.0, y1), min(float(height), y2)))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid ROI after clipping: {raw}")
    return x1, y1, x2, y2


def box_intersection_area(box: list[float], roi: tuple[float, float, float, float]) -> float:
    x1 = max(float(box[0]), roi[0])
    y1 = max(float(box[1]), roi[1])
    x2 = min(float(box[2]), roi[2])
    y2 = min(float(box[3]), roi[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def filter_objects(
    objects: list["LocalObject"],
    *,
    image_paths: list[Path],
    min_confidence: float,
    class_min_confidence_overrides: dict[str, float] | None = None,
    min_box_area_ratio: float,
    max_box_area_ratio: float,
    drop_classes: set[str],
    keep_classes: set[str],
    focus_roi: str,
    require_center_in_focus_roi: bool,
    focus_min_overlap_ratio: float,
) -> tuple[list["LocalObject"], dict[str, Any]]:
    class_min_confidence_overrides = class_min_confidence_overrides or {}
    image_sizes: dict[str, tuple[int, int]] = {}
    for image_path in image_paths:
        try:
            image_sizes[str(image_path)] = Image.open(image_path).size
        except Exception:
            pass
    fallback_size = next(iter(image_sizes.values()), (1, 1))
    roi_by_image: dict[str, tuple[float, float, float, float] | None] = {}
    kept: list[LocalObject] = []
    dropped: list[dict[str, Any]] = []
    for obj in objects:
        image_size = image_sizes.get(str(Path(obj.image_path).expanduser().resolve()), fallback_size)
        image_area = max(1.0, float(image_size[0] * image_size[1]))
        area_ratio = float(obj.area / image_area)
        class_name = canonical_class_name(obj.class_name)
        reason = ""
        is_support_anchor = obj.attributes.get("proposal_group") == "support_anchor"
        # The parent anchor has already passed its dedicated geometry and VLM
        # contracts.  Fine-object keep/drop/area filters must not erase that
        # audit evidence (the anchor is excluded from graph children later).
        if is_support_anchor:
            pass
        elif keep_classes and class_name not in keep_classes:
            reason = "not_in_keep_classes"
        elif class_name in drop_classes:
            reason = "drop_class"
        effective_min_confidence = float(
            class_min_confidence_overrides.get(class_name, min_confidence)
        )
        if not reason and not is_support_anchor:
            if obj.confidence < effective_min_confidence:
                reason = "low_confidence"
            elif area_ratio < float(min_box_area_ratio):
                reason = "box_too_small"
            elif max_box_area_ratio > 0 and area_ratio > float(max_box_area_ratio):
                reason = "box_too_large"
        roi = None
        if not reason and focus_roi and not is_support_anchor:
            key = f"{image_size[0]}x{image_size[1]}::{focus_roi}"
            if key not in roi_by_image:
                roi_by_image[key] = parse_roi(focus_roi, image_size)
            roi = roi_by_image[key]
            if roi is not None:
                cx, cy = obj.center
                center_inside = roi[0] <= cx <= roi[2] and roi[1] <= cy <= roi[3]
                overlap_ratio = box_intersection_area(obj.bbox_xyxy, roi) / max(obj.area, 1e-6)
                if require_center_in_focus_roi and not center_inside:
                    reason = "center_outside_focus_roi"
                elif overlap_ratio < float(focus_min_overlap_ratio):
                    reason = "low_focus_roi_overlap"
        if reason:
            dropped.append(
                {
                    "object_id": obj.object_id,
                    "class_name": obj.class_name,
                    "confidence": float(obj.confidence),
                    "effective_min_confidence": effective_min_confidence,
                    "bbox_xyxy": [round(float(v), 2) for v in obj.bbox_xyxy],
                    "area_ratio": round(area_ratio, 6),
                    "reason": reason,
                }
            )
            continue
        kept.append(obj)
    return kept, {
        "input_count": len(objects),
        "kept_count": len(kept),
        "dropped_count": len(dropped),
        "dropped": dropped,
        "config": {
            "min_confidence": float(min_confidence),
            "class_min_confidence_overrides": dict(
                sorted(class_min_confidence_overrides.items())
            ),
            "min_box_area_ratio": float(min_box_area_ratio),
            "max_box_area_ratio": float(max_box_area_ratio),
            "drop_classes": sorted(drop_classes),
            "keep_classes": sorted(keep_classes),
            "focus_roi": focus_roi,
            "require_center_in_focus_roi": bool(require_center_in_focus_roi),
            "focus_min_overlap_ratio": float(focus_min_overlap_ratio),
        },
    }


def filter_objects_to_target_support(
    objects: list["LocalObject"],
    *,
    target_classes: set[str],
    horizontal_margin_ratio: float,
    top_margin_ratio: float,
    min_horizontal_containment: float,
) -> tuple[list["LocalObject"], dict[str, Any]]:
    if not target_classes:
        return objects, {"enabled": False, "reason": "no_target_support_class", "dropped": []}
    supports = [obj for obj in objects if canonical_class_name(obj.class_name) in target_classes]
    if not supports:
        return objects, {
            "enabled": True,
            "applied": False,
            "reason": "target_support_not_detected",
            "target_classes": sorted(target_classes),
            "dropped": [],
        }
    supports = sorted(supports, key=lambda obj: (obj.confidence, obj.area), reverse=True)
    surface_classes = {
        "table",
        "desk",
        "counter",
        "countertop",
        "shelf",
        "bed",
        "nightstand",
        "stand",
    }
    kept: list[LocalObject] = []
    dropped: list[dict[str, Any]] = []
    for obj in objects:
        if obj in supports:
            kept.append(obj)
            continue
        reported_supports = inventory_reported_support_classes(obj)
        if inventory_has_unanimous_support_conflict(obj, target_classes):
            dropped.append(
                {
                    "object_id": obj.object_id,
                    "class_name": obj.class_name,
                    "bbox_xyxy": [round(float(value), 2) for value in obj.bbox_xyxy],
                    "reason": "mllm_reports_different_support",
                    "reported_support_classes": sorted(reported_supports),
                    "target_support_classes": sorted(target_classes),
                    "inventory_locations": list(obj.attributes.get("inventory_locations") or []),
                }
            )
            continue
        matched_support: LocalObject | None = None
        evidence: dict[str, Any] = {}
        for support in supports:
            support_class = canonical_class_name(support.class_name)
            margin_x = max(4.0, support.width * max(0.0, horizontal_margin_ratio))
            margin_y = max(8.0, support.height * max(0.0, top_margin_ratio))
            if support_class in surface_classes:
                contact_x = (obj.x1 + obj.x2) * 0.5
                contact_y = obj.y2
                horizontal_match = support.x1 - margin_x <= contact_x <= support.x2 + margin_x
                horizontal_overlap = max(0.0, min(obj.x2, support.x2 + margin_x) - max(obj.x1, support.x1 - margin_x))
                horizontal_containment = horizontal_overlap / max(obj.width, 1e-6)
                horizontal_match = horizontal_match and horizontal_containment >= min_horizontal_containment
                vertical_match = support.y1 - margin_y <= contact_y <= support.y2 + margin_y
                matched = horizontal_match and vertical_match
                candidate_evidence = {
                    "mode": "surface_bottom_contact",
                    "contact_xy": [round(contact_x, 2), round(contact_y, 2)],
                    "horizontal_match": horizontal_match,
                    "horizontal_containment": round(horizontal_containment, 4),
                    "vertical_match": vertical_match,
                }
            else:
                center_x, center_y = obj.center
                matched = (
                    support.x1 - margin_x <= center_x <= support.x2 + margin_x
                    and support.y1 - margin_y <= center_y <= support.y2 + margin_y
                )
                candidate_evidence = {
                    "mode": "container_center_inside",
                    "center_xy": [round(center_x, 2), round(center_y, 2)],
                }
            if matched:
                matched_support = support
                evidence = candidate_evidence
                break
        if matched_support is None:
            dropped.append(
                {
                    "object_id": obj.object_id,
                    "class_name": obj.class_name,
                    "bbox_xyxy": [round(float(value), 2) for value in obj.bbox_xyxy],
                    "reason": "outside_target_support_region",
                }
            )
            continue
        obj.attributes["target_support_association"] = {
            "support_object_id": matched_support.object_id,
            "support_class": matched_support.class_name,
            "mllm_reported_support_classes": sorted(reported_supports),
            **evidence,
        }
        kept.append(obj)
    best_support = supports[0]
    return kept, {
        "enabled": True,
        "applied": True,
        "target_classes": sorted(target_classes),
        "selected_support": {
            "object_id": best_support.object_id,
            "class_name": best_support.class_name,
            "confidence": float(best_support.confidence),
            "bbox_xyxy": [round(float(value), 2) for value in best_support.bbox_xyxy],
            "mask_path": str(best_support.attributes.get("mask_path") or ""),
        },
        "input_count": len(objects),
        "kept_count": len(kept),
        "dropped_count": len(dropped),
        "dropped": dropped,
        "config": {
            "horizontal_margin_ratio": float(horizontal_margin_ratio),
            "top_margin_ratio": float(top_margin_ratio),
            "min_horizontal_containment": float(min_horizontal_containment),
            "explicit_mllm_support_conflict_rejection": True,
        },
    }


def filter_target_support_self_aliases(
    objects: list["LocalObject"],
    *,
    target_classes: set[str],
    class_aliases: dict[str, str] | None = None,
) -> tuple[list["LocalObject"], dict[str, Any]]:
    """Remove inventory labels that merely redescribe the inspected fixture."""

    normalized_targets = {
        normalize_target_support_label(name, class_aliases)
        for name in target_classes
        if str(name).strip()
    }
    kept: list[LocalObject] = []
    dropped: list[dict[str, Any]] = []
    for obj in objects:
        if obj.attributes.get("proposal_group") == "support_anchor":
            kept.append(obj)
            continue
        matched_parent = next(
            (
                parent
                for parent in sorted(normalized_targets)
                if is_support_self_alias(obj.class_name, parent, class_aliases)
            ),
            "",
        )
        if not matched_parent:
            kept.append(obj)
            continue
        dropped.append(
            {
                "object_id": obj.object_id,
                "class_name": obj.class_name,
                "confidence": float(obj.confidence),
                "bbox_xyxy": [round(float(value), 2) for value in obj.bbox_xyxy],
                "reason": "target_support_self_alias",
                "matched_parent_class": matched_parent,
            }
        )
    return kept, {
        "enabled": bool(normalized_targets),
        "target_classes": sorted(normalized_targets),
        "input_count": len(objects),
        "kept_count": len(kept),
        "dropped_count": len(dropped),
        "dropped": dropped,
    }


def suppress_cross_class_duplicates(objects: list["LocalObject"], iou_threshold: float) -> tuple[list["LocalObject"], list[dict[str, Any]]]:
    kept: list[LocalObject] = []
    dropped: list[dict[str, Any]] = []
    # The support anchor establishes which large fixture is being inspected.
    # A fine-class hypothesis that is nearly identical to that anchor is a
    # self/part alias (for example, a raised nightstand top called a tray), not
    # evidence that should be allowed to suppress the fixture itself.
    source_priority = {
        "support_anchor": 5,
        "inventory_confirmed": 4,
        # A fixed SOP fallback is not trusted yet (it must pass crop-VLM), but
        # it must survive long enough to receive that verification.  Give it
        # equal priority to a generic whole-image inventory label and let the
        # localization detector score select the box.  Otherwise a VLM label
        # such as "red object" suppresses the better "cola can" proposal before
        # the crop verifier is ever called.
        "sop_inventory_miss_fallback": 4,
        "priority": 3,
        "taxonomy_alias": 2,
        "ram_open": 1,
    }

    def proposal_rank(item: LocalObject) -> tuple[int, float, float]:
        source_group = str(
            item.attributes.get("proposal_group")
            or item.attributes.get("proposal_source_group")
            or ""
        )
        inventory_confidence = float(item.attributes.get("inventory_confidence") or 0.0)
        # Inventory confidence says that a class exists somewhere in the image;
        # it is not evidence that this particular box has that class. Resolve
        # overlapping localization hypotheses with the detector score first.
        return source_priority.get(source_group, 0), float(item.confidence), inventory_confidence

    for obj in sorted(objects, key=proposal_rank, reverse=True):
        duplicate_of: LocalObject | None = None
        for existing in kept:
            if bbox_iou(obj, existing) >= iou_threshold:
                duplicate_of = existing
                break
        if duplicate_of is None:
            kept.append(obj)
            continue
        if canonical_class_name(obj.class_name) != canonical_class_name(duplicate_of.class_name):
            duplicate_of.attributes.setdefault("alternative_class_hypotheses", []).append(
                {
                    "class_name": obj.class_name,
                    "detector_confidence": float(obj.confidence),
                    "inventory_confidence": float(obj.attributes.get("inventory_confidence") or 0.0),
                    "grounding_prompt": str(obj.attributes.get("grounding_prompt") or ""),
                }
            )
        dropped.append(
            {
                "object_id": obj.object_id,
                "class_name": obj.class_name,
                "confidence": float(obj.confidence),
                "duplicate_of": duplicate_of.object_id,
                "duplicate_class": duplicate_of.class_name,
                "iou": round(bbox_iou(obj, duplicate_of), 4),
                "selection_policy": (
                    "proposal_source_priority_then_detector_confidence_then_inventory_confidence"
                ),
            }
        )
    return suppress_duplicates(kept, 0.99), dropped


@dataclass
class LocalObject:
    object_id: str
    class_name: str
    confidence: float
    bbox_xyxy: list[float]
    image_path: str
    source: str = "detector"
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def x1(self) -> float:
        return float(self.bbox_xyxy[0])

    @property
    def y1(self) -> float:
        return float(self.bbox_xyxy[1])

    @property
    def x2(self) -> float:
        return float(self.bbox_xyxy[2])

    @property
    def y2(self) -> float:
        return float(self.bbox_xyxy[3])

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["bbox_xyxy"] = [round(float(v), 2) for v in self.bbox_xyxy]
        data["center_xy"] = [round(float(v), 2) for v in self.center]
        data["area"] = round(float(self.area), 2)
        return data


@dataclass
class LocalRelation:
    child_id: str
    parent_id: str
    relation: str
    confidence: float
    evidence: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "child_id": self.child_id,
            "parent_id": self.parent_id,
            "relation": self.relation,
            "confidence": round(float(self.confidence), 4),
            "evidence": self.evidence,
        }


def split_names(text: str | None) -> list[str]:
    if not text:
        return []
    return [canonical_class_name(item) for item in text.split(",") if item.strip()]


def bbox_iou(a: LocalObject, b: LocalObject) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a.area + b.area - inter
    return float(inter / union) if union > 1e-6 else 0.0


def bbox_iou_values(first: list[float], second: list[float]) -> float:
    x1 = max(float(first[0]), float(second[0]))
    y1 = max(float(first[1]), float(second[1]))
    x2 = min(float(first[2]), float(second[2]))
    y2 = min(float(first[3]), float(second[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, float(first[2]) - float(first[0])) * max(
        0.0, float(first[3]) - float(first[1])
    )
    second_area = max(0.0, float(second[2]) - float(second[0])) * max(
        0.0, float(second[3]) - float(second[1])
    )
    return intersection / max(first_area + second_area - intersection, 1e-6)


def parse_bbox_xyxy(value: str) -> list[float] | None:
    if not str(value or "").strip():
        return None
    try:
        values = [float(item.strip()) for item in str(value).split(",") if item.strip()]
    except ValueError:
        return None
    if len(values) != 4 or values[2] <= values[0] or values[3] <= values[1]:
        return None
    return values


def parse_point_uv(value: str) -> list[float] | None:
    if not str(value or "").strip():
        return None
    try:
        values = [float(item.strip()) for item in str(value).split(",") if item.strip()]
    except ValueError:
        return None
    if len(values) != 2 or not all(math.isfinite(item) for item in values):
        return None
    return values


def point_to_bbox_distance(point_uv: list[float], bbox_xyxy: list[float]) -> float:
    """Euclidean pixel distance from a point to a closed axis-aligned box."""

    u, v = (float(value) for value in point_uv[:2])
    x1, y1, x2, y2 = (float(value) for value in bbox_xyxy[:4])
    delta_u = max(x1 - u, 0.0, u - x2)
    delta_v = max(y1 - v, 0.0, v - y2)
    return float(math.hypot(delta_u, delta_v))


def target_support_anchor_metrics(
    obj: LocalObject,
    expected_bbox_xyxy: list[float] | None,
    expected_center_uv: list[float] | None,
) -> dict[str, Any]:
    """Return auditable, side-effect-free support-anchor ranking evidence."""

    center_inside: bool | None = None
    center_distance_px: float | None = None
    if expected_center_uv is not None:
        u, v = (float(value) for value in expected_center_uv[:2])
        center_inside = bool(obj.x1 <= u <= obj.x2 and obj.y1 <= v <= obj.y2)
        center_distance_px = point_to_bbox_distance(expected_center_uv, obj.bbox_xyxy)
    return {
        "target_center_available": expected_center_uv is not None,
        "target_center_inside_bbox": center_inside,
        "target_center_distance_to_bbox_px": center_distance_px,
        "projected_bbox_iou": (
            bbox_iou_values(obj.bbox_xyxy, expected_bbox_xyxy)
            if expected_bbox_xyxy is not None
            else None
        ),
        "confidence": float(obj.confidence),
        "area": float(obj.area),
    }


def target_support_anchor_rank(
    obj: LocalObject,
    expected_bbox_xyxy: list[float] | None,
    expected_center_uv: list[float] | None,
) -> tuple[float, float, float, float, float]:
    """Rank same-class anchors using immutable projected target evidence.

    When a projected center is available, containing it is the primary gate,
    followed by point-to-box distance, projected IoU, detector confidence and
    area.  Without a center, the trailing terms exactly preserve the previous
    IoU/confidence/area ordering.
    """

    metrics = target_support_anchor_metrics(
        obj, expected_bbox_xyxy, expected_center_uv
    )
    if expected_center_uv is None:
        return (
            0.0,
            0.0,
            float(metrics["projected_bbox_iou"] or 0.0),
            float(obj.confidence),
            float(obj.area),
        )
    return (
        1.0 if metrics["target_center_inside_bbox"] else 0.0,
        -float(metrics["target_center_distance_to_bbox_px"] or 0.0),
        float(metrics["projected_bbox_iou"] or 0.0),
        float(obj.confidence),
        float(obj.area),
    )


def projected_support_inventory_geometry(
    support: LocalObject,
    expected_bbox_xyxy: list[float] | None,
    expected_center_uv: list[float] | None,
    *,
    min_sufficient_projected_iou: float = 0.65,
    horizontal_uncertainty_ratio: float = 0.15,
) -> tuple[LocalObject, dict[str, Any]]:
    """Use the sensor projection for inventory when the detector found a fragment.

    GroundingDINO frequently returns a semantically correct headboard, shelf
    upright, or cabinet face instead of the complete support surface.  The
    fragment is still the evidence sent to the independent parent VLM, but it
    is an unsafe crop/filter boundary for small objects.  Once that parent
    evidence has passed, a low-IoU local detection can safely borrow the
    already available sensor-projected target envelope.  Center containment
    alone is insufficient: a foreground bench or chair can contain the
    projected center of a larger bed or table while covering only a fraction
    of its footprint.  This is generic sensor geometry, not simulator ground
    truth.
    """

    metrics = target_support_anchor_metrics(
        support,
        expected_bbox_xyxy,
        expected_center_uv,
    )
    report: dict[str, Any] = {
        "applied": False,
        "source": "detected_support_anchor",
        "detected_bbox_xyxy": list(support.bbox_xyxy),
        "projected_bbox_xyxy": expected_bbox_xyxy,
        "target_center_inside_detected_bbox": metrics[
            "target_center_inside_bbox"
        ],
        "detected_projected_bbox_iou": metrics["projected_bbox_iou"],
        "min_sufficient_projected_iou": float(min_sufficient_projected_iou),
        "horizontal_uncertainty_ratio": float(horizontal_uncertainty_ratio),
        "ground_truth_used": False,
    }
    projected_iou = metrics["projected_bbox_iou"]
    should_replace = bool(
        expected_bbox_xyxy is not None
        and projected_iou is not None
        and float(projected_iou) < float(min_sufficient_projected_iou)
    )
    if not should_replace:
        report["reason"] = "detected_anchor_geometry_is_sufficient"
        report["inventory_bbox_xyxy"] = list(support.bbox_xyxy)
        return support, report

    projected = [float(value) for value in expected_bbox_xyxy]
    if (
        len(projected) != 4
        or not all(math.isfinite(value) for value in projected)
        or projected[2] <= projected[0]
        or projected[3] <= projected[1]
    ):
        report["reason"] = "invalid_projected_support_bbox"
        report["inventory_bbox_xyxy"] = list(support.bbox_xyxy)
        return support, report

    projected_width = projected[2] - projected[0]
    horizontal_margin = max(
        0.0,
        projected_width * float(horizontal_uncertainty_ratio),
    )
    projected[0] = max(0.0, projected[0] - horizontal_margin)
    projected[2] = projected[2] + horizontal_margin
    try:
        image_width = float(Image.open(support.image_path).size[0])
    except (OSError, ValueError):
        image_width = 0.0
    if image_width > 0.0:
        projected[2] = min(image_width, projected[2])

    attributes = dict(support.attributes)
    attributes.pop("mask_path", None)
    attributes.update(
        {
            "inventory_geometry_source": (
                "sensor_projected_target_envelope_after_verified_fragment"
            ),
            "detected_anchor_bbox_xyxy": list(support.bbox_xyxy),
            "projected_support_bbox_xyxy": projected,
            "ground_truth_used": False,
        }
    )
    inventory_support = LocalObject(
        object_id=support.object_id,
        class_name=support.class_name,
        confidence=support.confidence,
        bbox_xyxy=projected,
        image_path=support.image_path,
        source=support.source,
        attributes=attributes,
    )
    report.update(
        {
            "applied": True,
            "reason": "verified_local_anchor_did_not_cover_projected_target_footprint",
            "source": attributes["inventory_geometry_source"],
            "inventory_bbox_xyxy": projected,
            "horizontal_uncertainty_margin_px": horizontal_margin,
            "detector_mask_disabled_for_projected_envelope": True,
        }
    )
    return inventory_support, report


def bbox_overlap_over_smaller(a: LocalObject, b: LocalObject) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return float(inter / max(min(a.area, b.area), 1e-6))


def containment(child: LocalObject, parent: LocalObject) -> float:
    ix1 = max(child.x1, parent.x1)
    iy1 = max(child.y1, parent.y1)
    ix2 = min(child.x2, parent.x2)
    iy2 = min(child.y2, parent.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return float(inter / max(child.area, 1e-6))


def x_overlap_ratio(a: LocalObject, b: LocalObject) -> float:
    inter = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    shorter = max(1e-6, min(a.width, b.width))
    return float(inter / shorter)


def suppress_duplicates(objects: list[LocalObject], iou_threshold: float) -> list[LocalObject]:
    kept: list[LocalObject] = []
    for obj in sorted(objects, key=lambda item: item.confidence, reverse=True):
        duplicate = False
        for existing in kept:
            same_image = Path(obj.image_path).expanduser().resolve() == Path(
                existing.image_path
            ).expanduser().resolve()
            same_class = canonical_class_name(obj.class_name) == canonical_class_name(existing.class_name)
            if same_image and same_class and (
                bbox_iou(obj, existing) >= iou_threshold or bbox_overlap_over_smaller(obj, existing) >= 0.85
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(obj)
    counts: dict[str, int] = {}
    for obj in sorted(kept, key=lambda item: (item.class_name, item.x1, item.y1)):
        if obj.attributes.get("proposal_group") == "support_anchor":
            # The selected anchor may already carry the authoritative reviewed
            # target ID (for example table_2).  Detector-local renumbering must
            # not silently turn it into table_1 before child association.
            continue
        key = canonical_class_name(obj.class_name).replace(" ", "_")
        counts[key] = counts.get(key, 0) + 1
        obj.object_id = f"{key}_{counts[key]}"
    return kept


FINE_SHAPE_CONFUSION_FAMILIES: tuple[frozenset[str], ...] = (
    # Short tissue cartons, empty drinking cups and cylindrical stationery
    # cups can be confused in a distant whole-image view. Inventory is only a
    # proposal for this family; the marked crop and visible geometry/contents
    # decide the functional class.
    frozenset({"coffee cup", "pen holder", "tissue box"}),
)


def shape_confusion_candidates(class_name: str) -> list[str]:
    normalized = canonical_class_name(class_name)
    for family in FINE_SHAPE_CONFUSION_FAMILIES:
        if normalized in family:
            return sorted(family)
    return []


def mark_qwen_first_ambiguities(
    objects: list[LocalObject],
    *,
    low_detector_confidence: float,
    competing_hypothesis_ratio: float,
) -> dict[str, Any]:
    reasons_by_id: dict[str, list[str]] = {obj.object_id: [] for obj in objects}
    by_class: dict[str, list[LocalObject]] = {}
    for obj in objects:
        by_class.setdefault(canonical_class_name(obj.class_name), []).append(obj)
        if obj.attributes.get("inventory_preferred_vocabulary") is False:
            reasons_by_id[obj.object_id].append("outside_controlled_vocabulary")
        if bool(obj.attributes.get("requires_vocabulary_verification")):
            reasons_by_id[obj.object_id].append("contextual_vocabulary_grounding")
        if bool(obj.attributes.get("inventory_miss_fallback")):
            reasons_by_id[obj.object_id].append("inventory_miss_sop_fallback")
        if shape_confusion_candidates(obj.class_name):
            reasons_by_id[obj.object_id].append("shape_confusion_family")
        if obj.confidence < float(low_detector_confidence):
            reasons_by_id[obj.object_id].append("low_grounding_confidence")
        alternatives = obj.attributes.get("alternative_class_hypotheses")
        if isinstance(alternatives, list) and alternatives:
            strongest_competitor = max(
                [float(item.get("detector_confidence") or 0.0) for item in alternatives if isinstance(item, dict)],
                default=0.0,
            )
            if strongest_competitor >= float(obj.confidence) * float(competing_hypothesis_ratio):
                reasons_by_id[obj.object_id].append("competing_semantic_hypothesis")
    for class_name, class_objects in by_class.items():
        expected = max(
            [int(obj.attributes.get("inventory_expected_count") or 1) for obj in class_objects],
            default=1,
        )
        ranked = sorted(class_objects, key=lambda obj: obj.confidence, reverse=True)
        expected = max(1, expected)
        if len(ranked) > expected:
            # Detector confidence cannot tell us which localization is the
            # inventory-backed instance.  Marking only candidates beyond the
            # expected count used to accept the highest-scoring box without a
            # crop check; a large support/background box could consequently
            # survive while the real, smaller object was the only candidate
            # verified.  The count mismatch makes the whole same-class set
            # ambiguous, so every candidate must be independently reviewed.
            for candidate in ranked:
                reasons_by_id[candidate.object_id].append(
                    "localized_count_exceeds_inventory"
                )
    ambiguous: list[dict[str, Any]] = []
    accepted: list[str] = []
    for obj in objects:
        reasons = sorted(set(reasons_by_id[obj.object_id]))
        obj.attributes["requires_mllm_verification"] = bool(reasons)
        obj.attributes["mllm_ambiguity_reasons"] = reasons
        if reasons:
            ambiguous.append({"object_id": obj.object_id, "class_name": obj.class_name, "reasons": reasons})
        else:
            accepted.append(obj.object_id)
    return {
        "ambiguous_count": len(ambiguous),
        "accepted_without_crop_count": len(accepted),
        "low_detector_confidence": float(low_detector_confidence),
        "competing_hypothesis_ratio": float(competing_hypothesis_ratio),
        "ambiguous": ambiguous,
        "accepted_without_crop": accepted,
    }


def detect_with_owl(
    *,
    image_paths: list[Path],
    class_names: list[str],
    model_name: str,
    threshold: float,
    device: str,
    nms_iou: float,
) -> list[LocalObject]:
    import torch
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    processor = Owlv2Processor.from_pretrained(model_name)
    model = Owlv2ForObjectDetection.from_pretrained(model_name).to(device)
    model.eval()
    objects: list[LocalObject] = []
    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        texts = [class_names]
        inputs = processor(text=texts, images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        target_sizes = torch.tensor([(image.height, image.width)], device=device)
        results = processor.post_process_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=threshold,
        )[0]
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"], strict=False):
            class_name = class_names[int(label)]
            objects.append(
                LocalObject(
                    object_id=f"{canonical_class_name(class_name).replace(' ', '_')}_det",
                    class_name=class_name,
                    confidence=float(score.detach().cpu()),
                    bbox_xyxy=[float(x) for x in box.detach().cpu().tolist()],
                    image_path=str(image_path),
                    source="owlv2",
                )
            )
    return suppress_duplicates(objects, nms_iou)


def detect_with_grounded_sam2(
    *,
    image_paths: list[Path],
    class_names: list[str],
    dovsg_root: Path,
    box_threshold: float,
    text_threshold: float,
    nms_threshold: float,
    device: str,
    mask_output_dir: Path | None = None,
) -> list[LocalObject]:
    import cv2

    dovsg_src = dovsg_root.expanduser().resolve()
    if str(dovsg_src) not in sys.path:
        sys.path.insert(0, str(dovsg_src))
    try:
        from dovsg.perception.models.mygroundingdinosam2 import MyGroundingDINOSAM2
    except Exception as exc:
        raise RuntimeError(
            "GroundingDINO/SAM2 backend is not available. Install DOVSG third_party "
            "GroundingDINO + SAM2 + checkpoints, then retry."
        ) from exc

    objects: list[LocalObject] = []
    old_cwd = Path.cwd()
    os.chdir(dovsg_src)
    try:
        detector = MyGroundingDINOSAM2(
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            nms_threshold=nms_threshold,
            device=device,
        )
        for image_path in image_paths:
            image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise FileNotFoundError(f"Could not read image: {image_path}")
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            detections = detector.run(image=image_rgb, classes=class_names)
            xyxy = getattr(detections, "xyxy", [])
            confidences = getattr(detections, "confidence", [])
            class_ids = getattr(detections, "class_id", [])
            masks = getattr(detections, "mask", None)
            for idx, (box, confidence, class_id) in enumerate(zip(xyxy, confidences, class_ids, strict=False)):
                if class_id is None or int(class_id) < 0 or int(class_id) >= len(class_names):
                    continue
                attributes: dict[str, Any] = {}
                if masks is not None and idx < len(masks):
                    mask = np.asarray(masks[idx], dtype=bool)
                    attributes["mask_area"] = int(mask.sum())
                    if mask_output_dir is not None:
                        mask_output_dir.mkdir(parents=True, exist_ok=True)
                        mask_name = f"{image_path.stem}_{idx:03d}_{canonical_class_name(class_names[int(class_id)]).replace(' ', '_')}.png"
                        mask_path = mask_output_dir / mask_name
                        cv2.imwrite(str(mask_path), mask.astype(np.uint8) * 255)
                        attributes["mask_path"] = str(mask_path)
                objects.append(
                    LocalObject(
                        object_id=f"{canonical_class_name(class_names[int(class_id)]).replace(' ', '_')}_det",
                        class_name=class_names[int(class_id)],
                        confidence=float(confidence),
                        bbox_xyxy=[float(x) for x in np.asarray(box).reshape(-1).tolist()],
                        image_path=str(image_path),
                        source="groundingdino_sam2",
                        attributes=attributes,
                    )
                )
    finally:
        os.chdir(old_cwd)
    return suppress_duplicates(objects, nms_threshold)


def build_inventory_metadata(reports: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for report in reports:
        if report.get("status") != "ok":
            continue
        for item in report.get("objects") or []:
            if not isinstance(item, dict):
                continue
            label = canonical_class_name(item.get("label") or "")
            if not label:
                continue
            try:
                count = max(1, int(item.get("count", 1)))
            except (TypeError, ValueError):
                count = 1
            try:
                confidence = float(item.get("confidence", 0.0))
            except (TypeError, ValueError):
                confidence = 0.0
            current = metadata.setdefault(
                label,
                {
                    "expected_count": 0,
                    "confidence": 0.0,
                    "locations": [],
                    "observed_attributes": {},
                    "preferred_vocabulary": False,
                    "raw_preferred_vocabulary": False,
                    "raw_labels": [],
                    "controlled_vocabulary_candidates": [],
                    "vocabulary_grounding_reasons": [],
                    "requires_vocabulary_verification": False,
                },
            )
            # Review passes are asked to report only missed instances. Repeated
            # labels are treated as corroboration rather than double counting.
            current["expected_count"] = max(int(current["expected_count"]), count)
            if confidence >= float(current["confidence"]):
                current["confidence"] = float(np.clip(confidence, 0.0, 1.0))
                attrs = item.get("observed_attributes")
                current["observed_attributes"] = dict(attrs) if isinstance(attrs, dict) else {}
            current["preferred_vocabulary"] = bool(
                current["preferred_vocabulary"] or item.get("preferred_vocabulary")
            )
            current["raw_preferred_vocabulary"] = bool(
                current["raw_preferred_vocabulary"] or item.get("raw_preferred_vocabulary")
            )
            raw_label = canonical_class_name(item.get("raw_label") or "")
            if raw_label and raw_label not in current["raw_labels"]:
                current["raw_labels"].append(raw_label)
            current["requires_vocabulary_verification"] = bool(
                current["requires_vocabulary_verification"]
                or item.get("requires_vocabulary_verification")
            )
            current["controlled_vocabulary_candidates"] = merge_names(
                list(current["controlled_vocabulary_candidates"])
                + list(item.get("controlled_vocabulary_candidates") or [])
            )
            grounding_reason = str(item.get("vocabulary_grounding_reason") or "").strip()
            if grounding_reason and grounding_reason not in current["vocabulary_grounding_reasons"]:
                current["vocabulary_grounding_reasons"].append(grounding_reason)
            location = str(item.get("location") or "").strip()
            if location and location not in current["locations"]:
                current["locations"].append(location[:200])
    return metadata


def inventory_grounding_specs(
    metadata: dict[str, dict[str, Any]],
    aliases: dict[str, str],
) -> list[dict[str, Any]]:
    inverse_aliases: dict[str, list[str]] = {}
    for alias, target in aliases.items():
        inverse_aliases.setdefault(canonical_class_name(target), []).append(canonical_class_name(alias))
    specs: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for semantic_label, details in metadata.items():
        prompts = [semantic_label]
        prompts.extend(
            canonical_class_name(raw_label)
            for raw_label in details.get("raw_labels") or []
            if canonical_class_name(raw_label)
        )
        observed_attributes = details.get("observed_attributes")
        if isinstance(observed_attributes, dict):
            package = canonical_class_name(observed_attributes.get("package") or "")
            if package in {"bottle", "can", "carton"}:
                prompts.append(package)
        fallback_aliases = [alias for alias in inverse_aliases.get(semantic_label, []) if alias != semantic_label]
        if fallback_aliases:
            prompts.append(min(fallback_aliases, key=lambda alias: (len(alias.split()), len(alias), alias)))
        for prompt in prompts:
            key = semantic_label, prompt
            if key in seen:
                continue
            seen.add(key)
            specs.append(
                {
                    "semantic_label": semantic_label,
                    "grounding_prompt": prompt,
                    **details,
                }
            )
    return specs


def detect_qwen_inventory_with_grounded_sam2(
    *,
    image_paths: list[Path],
    specs: list[dict[str, Any]],
    dovsg_root: Path,
    box_threshold: float,
    text_threshold: float,
    nms_threshold: float,
    device: str,
    mask_output_dir: Path,
) -> list[LocalObject]:
    import cv2

    dovsg_src = dovsg_root.expanduser().resolve()
    if str(dovsg_src) not in sys.path:
        sys.path.insert(0, str(dovsg_src))
    try:
        from dovsg.perception.models.mygroundingdinosam2 import MyGroundingDINOSAM2
    except Exception as exc:
        raise RuntimeError("GroundingDINO/SAM2 backend is unavailable for Qwen-first grounding.") from exc

    objects: list[LocalObject] = []
    old_cwd = Path.cwd()
    os.chdir(dovsg_src)
    try:
        detector = MyGroundingDINOSAM2(
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            nms_threshold=nms_threshold,
            device=device,
        )
        for image_path in image_paths:
            image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise FileNotFoundError(f"Could not read image: {image_path}")
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            for pass_index, spec in enumerate(specs):
                semantic_label = canonical_class_name(spec["semantic_label"])
                prompt = canonical_class_name(spec["grounding_prompt"])
                effective_box_threshold = float(
                    spec.get("box_threshold", box_threshold)
                )
                effective_text_threshold = float(
                    spec.get("text_threshold", text_threshold)
                )
                if not 0.0 <= effective_box_threshold <= 1.0:
                    raise ValueError(
                        f"invalid box threshold for {semantic_label}: "
                        f"{effective_box_threshold}"
                    )
                if not 0.0 <= effective_text_threshold <= 1.0:
                    raise ValueError(
                        f"invalid text threshold for {semantic_label}: "
                        f"{effective_text_threshold}"
                    )
                detector.box_threshold = effective_box_threshold
                detector.text_threshold = effective_text_threshold
                detections = detector.run(image=image_rgb, classes=[prompt])
                xyxy = getattr(detections, "xyxy", [])
                confidences = getattr(detections, "confidence", [])
                masks = getattr(detections, "mask", None)
                for idx, (box, confidence) in enumerate(zip(xyxy, confidences, strict=False)):
                    mask = None if masks is None or idx >= len(masks) else np.asarray(masks[idx], dtype=bool)
                    attributes: dict[str, Any] = {
                        "proposal_group": str(
                            spec.get("proposal_group") or "inventory_confirmed"
                        ),
                        "semantic_source": str(
                            spec.get("semantic_source")
                            or "qwen_full_image_inventory"
                        ),
                        "grounding_prompt": prompt,
                        "grounding_box_threshold": effective_box_threshold,
                        "grounding_text_threshold": effective_text_threshold,
                        "inventory_confidence": float(spec.get("confidence", 0.0)),
                        "inventory_expected_count": int(spec.get("expected_count", 1)),
                        "inventory_locations": list(spec.get("locations") or []),
                        "inventory_observed_attributes": dict(spec.get("observed_attributes") or {}),
                        "inventory_preferred_vocabulary": bool(
                            spec.get("preferred_vocabulary", False)
                        ),
                        "inventory_raw_preferred_vocabulary": bool(
                            spec.get("raw_preferred_vocabulary", False)
                        ),
                        "inventory_raw_labels": list(spec.get("raw_labels") or []),
                        "controlled_vocabulary_candidates": list(
                            spec.get("controlled_vocabulary_candidates") or []
                        ),
                        "vocabulary_grounding_reasons": list(
                            spec.get("vocabulary_grounding_reasons") or []
                        ),
                        "requires_vocabulary_verification": bool(
                            spec.get("requires_vocabulary_verification", False)
                        ),
                        "inventory_miss_fallback": bool(
                            spec.get("inventory_miss_fallback", False)
                        ),
                    }
                    for key, value in dict(spec.get("observed_attributes") or {}).items():
                        if str(value).strip():
                            attributes[str(key)] = value
                    if mask is not None:
                        attributes["mask_area"] = int(mask.sum())
                        mask_output_dir.mkdir(parents=True, exist_ok=True)
                        slug = semantic_label.replace(" ", "_")
                        mask_path = mask_output_dir / f"{image_path.stem}_q{pass_index}_{idx:03d}_{slug}.png"
                        cv2.imwrite(str(mask_path), mask.astype(np.uint8) * 255)
                        attributes["mask_path"] = str(mask_path)
                    objects.append(
                        LocalObject(
                            object_id=f"{semantic_label.replace(' ', '_')}_det",
                            class_name=semantic_label,
                            confidence=float(confidence),
                            bbox_xyxy=[float(value) for value in np.asarray(box).reshape(-1).tolist()],
                            image_path=str(image_path),
                            source=(
                                f"{attributes['proposal_group']}_groundingdino_sam2"
                            ),
                            attributes=attributes,
                        )
                    )
    finally:
        os.chdir(old_cwd)
    return suppress_duplicates(objects, nms_threshold)


def create_support_inventory_rois(
    image_paths: list[Path],
    support_objects: list[LocalObject],
    output_dir: Path,
    upward_ratio: float,
    horizontal_margin_ratio: float,
) -> tuple[list[Path], list[dict[str, Any]]]:
    import cv2

    roi_paths: list[Path] = []
    reports: list[dict[str, Any]] = []
    roi_dir = output_dir / "inventory_support_roi"
    roi_dir.mkdir(parents=True, exist_ok=True)
    for image_path in image_paths:
        image = np.asarray(Image.open(image_path).convert("RGB"))
        height, width = image.shape[:2]
        candidates = [obj for obj in support_objects if Path(obj.image_path).resolve() == image_path.resolve()]
        support = max(candidates, key=lambda obj: (obj.confidence, obj.area), default=None)
        if support is None:
            roi_path = roi_dir / f"{image_path.stem}_full.png"
            Image.fromarray(image).save(roi_path)
            roi_paths.append(roi_path)
            reports.append({"image_path": str(image_path), "roi_path": str(roi_path), "status": "fallback_full_image"})
            continue
        support_class = normalize_target_support_label(support.class_name)
        requested_upward_ratio = max(0.0, float(upward_ratio))
        # A table lamp on a short nightstand is commonly taller than the
        # support itself.  The old 0.35 crop removed the shade and left only a
        # striped base, which the VLM reasonably called a pen holder.
        class_min_upward_ratio = 1.20 if support_class == "nightstand" else 0.0
        effective_upward_ratio = max(
            requested_upward_ratio,
            class_min_upward_ratio,
        )
        support_height = max(1.0, support.height)
        margin_x = int(round(width * max(0.0, horizontal_margin_ratio)))
        x1 = max(0, int(np.floor(support.x1)) - margin_x)
        x2 = min(width, int(np.ceil(support.x2)) + margin_x)
        y1 = max(0, int(np.floor(support.y1 - support_height * effective_upward_ratio)))
        y2 = min(height, int(np.ceil(support.y2)))
        allowed = np.zeros((height, width), dtype=bool)
        mask_path = Path(str(support.attributes.get("mask_path") or "")).expanduser()
        if mask_path.exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is not None and mask.shape == allowed.shape:
                mask_bool = mask > 0
                for x in np.flatnonzero(mask_bool.any(axis=0)):
                    ys = np.flatnonzero(mask_bool[:, x])
                    top = max(0, int(ys.min() - support_height * effective_upward_ratio))
                    allowed[top : int(ys.max()) + 1, x] = True
                if margin_x > 0:
                    kernel = np.ones((1, margin_x * 2 + 1), dtype=np.uint8)
                    allowed = cv2.dilate(allowed.astype(np.uint8), kernel, iterations=1) > 0
        if not allowed.any():
            allowed[y1:y2, x1:x2] = True
        allowed[:y1] = False
        allowed[y2:] = False
        allowed[:, :x1] = False
        allowed[:, x2:] = False
        masked = image.copy()
        masked[~allowed] = np.array([224, 224, 224], dtype=np.uint8)
        crop = masked[y1:y2, x1:x2]
        roi_path = roi_dir / f"{image_path.stem}_{support.object_id}.png"
        Image.fromarray(crop).save(roi_path)
        roi_paths.append(roi_path)
        reports.append(
            {
                "image_path": str(image_path),
                "roi_path": str(roi_path),
                "status": "support_mask_vertical_extrusion",
                "support_object_id": support.object_id,
                "support_class": support.class_name,
                "normalized_support_class": support_class,
                "support_bbox_xyxy": support.bbox_xyxy,
                "roi_bbox_xyxy": [x1, y1, x2, y2],
                "requested_upward_ratio": requested_upward_ratio,
                "class_min_upward_ratio": class_min_upward_ratio,
                "effective_upward_ratio": effective_upward_ratio,
                "mask_path": str(mask_path) if mask_path.exists() else "",
            }
        )
    return roi_paths, reports


def crop_with_optional_mask(image: np.ndarray, box: np.ndarray, mask: np.ndarray | None, padding: int = 20) -> np.ndarray:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = [int(round(float(x))) for x in box]
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(width, x2 + padding)
    y2 = min(height, y2 + padding)
    crop = image[y1:y2, x1:x2].copy()
    if mask is not None and crop.size:
        mask_crop = np.asarray(mask[y1:y2, x1:x2], dtype=bool)
        crop[~mask_crop] = 0
    return crop


def crop_object_for_mllm(image_path: Path, obj: LocalObject, output_path: Path, padding: int) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    x1 = max(0, int(round(obj.x1)) - padding)
    y1 = max(0, int(round(obj.y1)) - padding)
    x2 = min(width, int(round(obj.x2)) + padding)
    y2 = min(height, int(round(obj.y2)) + padding)
    crop = image.crop((x1, y1, x2, y2))
    draw = ImageDraw.Draw(crop)
    object_width = max(1.0, float(obj.x2 - obj.x1))
    object_height = max(1.0, float(obj.y2 - obj.y1))
    clearance = max(
        4,
        min(12, int(round(0.5 * min(object_width, object_height)))),
    )
    stroke_width = 2 if min(object_width, object_height) < 30.0 else 4
    local_box = [
        max(0, int(round(obj.x1)) - x1 - clearance),
        max(0, int(round(obj.y1)) - y1 - clearance),
        min(crop.size[0] - 1, int(round(obj.x2)) - x1 + clearance),
        min(crop.size[1] - 1, int(round(obj.y2)) - y1 + clearance),
    ]
    draw.rectangle(local_box, outline=(255, 0, 0), width=stroke_width)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(output_path)
    return crop


LOCAL_MLLM_VERIFY_PROMPT = """You verify object candidates for a local tabletop scene graph.

Every review uses two images: Image 1 is the full scene context and Image 2 is
the tighter crop. The same candidate is marked by a red box in both images.
Decide whether the marked region visually matches the requested object label.

Return only compact JSON:
{
  "answer": true | false | "uncertain",
  "confidence": 0.0-1.0,
  "corrected_label": "most precise visible object label",
  "observed_attributes": {
    "brand": "visible brand or unknown",
    "package": "bottle/can/carton/other/unknown",
    "drink_type": "water/cola/beer/other/unknown",
    "fullness": "sealed_full/opened_nonempty/half_full/empty/unknown",
    "content_visibility": "liquid_visible/interior_visibly_empty/indeterminate",
    "closure_state": "sealed/open/indeterminate",
    "document_type": "book/notebook/notepad/other/unknown",
    "condition": "clean/used/crumpled/damaged/unknown",
    "power_state": "on/off/standby/unknown"
  },
  "caption": "short reason"
}

Rules:
- answer=true only when the marked region clearly contains the requested object.
- answer=false when it is clearly a different object/background.
- answer="uncertain" when the crop is blurry, occluded, too small, or ambiguous.
- Do not infer objects outside the red box.
- Use Image 1 only to resolve the marked candidate's scene context and Image 2
  for its local appearance. Both red boxes identify the same physical
  candidate; do not inventory other objects.
- The requested label is provided in the text message, not inside the image.
- The text message may also provide controlled-vocabulary candidates. When one candidate is visually
  supported, corrected_label must be that exact candidate. Use notebook only for a writable paper
  notebook/notepad, not for a clearly bound reading book.
- Distinguish bottled water from a disposable plastic bottle using visible drink type, seal/fullness,
  label/brand, and condition. An empty, used, damaged, or visibly non-water plastic bottle must not be
  corrected to bottled water.
- Clear water and transparent plastic can look white or invisible. Never infer ``empty`` merely because
  no coloured liquid is visible. Report empty only when the interior is visibly empty (for example a
  visible empty cavity/fill boundary), and otherwise use fullness=unknown and
  content_visibility=indeterminate.
- In this ontology, ``plastic bottle`` is the disposable/used-container class, not a synonym for every
  bottle made from plastic. If pixels establish a bottle but do not establish packaged water versus an
  empty/used disposable bottle, use corrected_label="drink bottle" and explain that the subtype is
  visually indeterminate. It is valid to answer=true for the bottle geometry while using that neutral label.
- A bottle hypothesis must have visible bottle geometry such as a distinct body and neck/opening. A short
  rectangular or cuboid carton with a dispensing slot/opening on its top is a tissue box, not a bottle or
  pen holder. Use corrected_label="tissue box" when that geometry is visible.
- Distinguish a coffee cup or mug from a pen holder using visible functional evidence, not silhouette
  alone. An empty cup-shaped vessel with no visible pens, pencils, or stationery is a coffee cup when
  that controlled label is available. Use pen holder only when stationery is visibly present or the
  crop provides other clear stationery-container evidence.
- If the requested label is a specific brand or product, such as "coca cola" or "pepsi cola",
  answer=true only when that exact brand/product is visually supported. A generic bottle,
  water bottle, or another brand must be answer=false.
- Report attributes only when visually supported. Use "unknown" instead of guessing.
- Judge confidence independently from the detector. The detector score is intentionally not provided.
- confidence means your confidence in this visual answer, not confidence copied from another stage.
- Return exactly one final JSON object. Do not append a revised or second answer.
"""


TARGET_SUPPORT_MLLM_VERIFY_PROMPT = """You independently verify the large fixture selected for robot inspection.

You will receive two views of the same candidate: a full image and a tighter crop.  In both
views a red box marks the candidate fixture.  The detector's proposed class is supplied only
as a hypothesis; do not trust it and do not use the inventory of small objects as evidence.
Your task is to classify the underlying large, floor-standing or load-bearing parent fixture,
not a small object placed on, attached to, or occluding it.  For example, ignore lamps, cups,
bottles, books, pillows, bedding, screens, and decorations when deciding whether the parent is
a nightstand, desk, shelf, bed, stand, table, cabinet, vanity, dresser, or other large fixture.

Return only compact JSON:
{
  "answer": true | false | "uncertain",
  "confidence": 0.0-1.0,
  "corrected_label": "exact visible fixture class, or unknown",
  "caption": "short pixel-based reason"
}

Rules:
- answer=true only when the pixels inside the red box clearly match the requested fixture class.
- answer=false when they clearly show another fixture, architecture, or background.
- answer="uncertain" when the fixture identity cannot be resolved from these views.
- The red box can be the sensor-projected footprint of the complete target
  fixture. A smaller foreground fixture may overlap part of that footprint.
  Classify the dominant load-bearing fixture that fills the projected region;
  do not replace a visible bed with a bench merely because the bench occludes
  the bed's lower edge.
- Always identify the marked fixture independently in corrected_label.  Use the requested label
  only when it is actually visible; otherwise name the visible *parent fixture* correction (for
  example countertop).  Never use a small foreground/child object such as lamp or cup as the
  corrected parent label.  If that child hides the base fixture, return answer="uncertain" and
  corrected_label="unknown".
- A flat horizontal surface alone is not proof of bed, desk, nightstand, shelf, or stand.
- Ignore all small-object inventory claims and all detector confidence scores.
- Return exactly one final JSON object.
"""


WHOLE_IMAGE_INVENTORY_PROMPT = """You inventory visible foreground objects for a robot world model.

Inspect the entire image carefully, including small, crumpled, partially occluded, and low-contrast objects.
The user provides a preferred vocabulary. Use an exact preferred label whenever it matches. You may add
a short concrete visual label only for an obvious foreground object missing from that vocabulary.

Return only compact JSON:
{
  "scene_summary": "one sentence",
  "objects": [
    {
      "label": "preferred or concrete object label",
      "preferred_label": "one exact label from the supplied preferred vocabulary, or empty string",
      "count": 1,
      "confidence": 0.0-1.0,
      "location": "short relative image location",
      "observed_attributes": {
        "brand": "visible brand or unknown",
        "package": "bottle/can/carton/other/unknown",
        "drink_type": "water/cola/beer/other/unknown",
        "fullness": "sealed_full/opened_nonempty/half_full/empty/unknown",
        "content_visibility": "liquid_visible/interior_visibly_empty/indeterminate",
        "closure_state": "sealed/open/indeterminate",
        "document_type": "book/notebook/notepad/other/unknown",
        "condition": "clean/used/crumpled/damaged/unknown",
        "power_state": "on/off/standby/unknown"
      }
    }
  ]
}

Rules:
- Include every visible instance in the preferred vocabulary, even if small or partially occluded.
- Treat the preferred vocabulary as the canonical output ontology. Set preferred_label to one exact
  supplied label whenever the pixels support it, including ordinary wording drift such as a writable
  paper notebook being described broadly as a book. Keep preferred_label empty for a genuinely different
  object such as a bound reading book.
- For containers, distinguish bottled water, cola bottle/can, disposable plastic bottle, and generic
  drink bottle/can using visible liquid/type, seal/fullness, brand, and condition. Do not call every
  plastic bottle bottled water; an empty, used, damaged, or clearly non-water bottle keeps its supported label.
- Transparent colourless water is often not directly visible. Absence of coloured liquid is not evidence
  that a transparent bottle is empty. Use fullness=unknown and content_visibility=indeterminate unless a
  liquid boundary or visibly empty interior is actually resolved.
- ``Plastic bottle`` is the disposable/used-container class in this vocabulary, not a material-only name.
  Use it only with visible empty/used/damaged evidence. When bottle geometry is clear but packaged water
  versus disposable state is not, use the neutral preferred label ``drink bottle`` rather than guessing.
- Require visible bottle geometry (body plus a distinct neck/opening) before assigning any bottle label.
  A short rectangular or cuboid carton with a top dispensing slot/opening is a tissue box rather than a
  plastic bottle or pen holder; use the preferred tissue-box label when it is available.
- Every object mentioned in scene_summary must also appear in objects with a positive count.
- Never output absent classes or zero-count entries.
- Prefer geometry-first labels such as drink can or drink bottle when brand/type is not visually certain.
- Do not label a beer or unknown-brand can as cola can merely because cola can is preferred.
- Count separate visible instances; do not count printed pictures or reflections.
- Do not call the supporting table, wall, floor, or ceiling a foreground tabletop object.
- Do not infer hidden objects, ownership, trash status, or task policy.
- Report attributes only from visual evidence; use "unknown" when uncertain.
"""


def make_mllm_client(
    *,
    prompt: str,
    provider: str,
    model: str,
    api_key: str,
    base_url: str,
    timeout_sec: int,
) -> Any:
    provider_name = provider.strip().lower()
    if provider_name == "deepseek":
        from dream.llms.openai_client import OpenaiClient

        return OpenaiClient(
            prompt=prompt,
            model=model or "deepseek-v4-pro",
            api_key=api_key or os.getenv("DEEPSEEK_API_KEY") or None,
            base_url=base_url or os.getenv("DEEPSEEK_BASE_URL") or None,
            timeout_sec=timeout_sec,
        )
    if provider_name == "openai":
        from dream.llms.openai_client import OpenaiClient

        return OpenaiClient(
            prompt=prompt,
            model=model or "gpt-5-mini",
            api_key=api_key or None,
            base_url=base_url or None,
            timeout_sec=timeout_sec,
        )
    if provider_name == "qwen":
        from dream.llms.qwen_client import QwenClient

        return QwenClient(
            prompt=prompt,
            model=model or "qwen3-vl-flash",
            api_key=api_key or None,
            base_url=base_url or None,
            timeout_sec=timeout_sec,
        )
    raise ValueError(f"Unsupported image MLLM provider: {provider}")


def parse_json_object_response(response: str) -> dict[str, Any]:
    text = str(response).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    decoder = json.JSONDecoder()
    parsed_objects: list[dict[str, Any]] = []
    cursor = 0
    while cursor < len(text):
        object_start = text.find("{", cursor)
        if object_start < 0:
            break
        try:
            parsed, consumed = decoder.raw_decode(text[object_start:])
        except json.JSONDecodeError:
            cursor = object_start + 1
            continue
        if isinstance(parsed, dict):
            parsed_objects.append(parsed)
        cursor = object_start + max(consumed, 1)
    if not parsed_objects:
        raise ValueError("Vision model response does not contain a valid JSON object")
    # Some VL models emit an initial answer followed by an explicit self-correction.
    # The last complete object is their final answer.
    return parsed_objects[-1]


def client_api_usage(client: Any) -> dict[str, Any]:
    usage = getattr(client, "last_usage", {})
    return dict(usage) if isinstance(usage, dict) else {}


def aggregate_api_usage(reports: list[dict[str, Any]]) -> dict[str, Any]:
    totals: dict[str, float | int] = {}
    calls_with_usage = 0
    for report in reports:
        usage = report.get("api_usage")
        if not isinstance(usage, dict) or not usage:
            continue
        calls_with_usage += 1
        for key, value in usage.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            totals[key] = totals.get(key, 0) + value
    return {
        "calls_with_usage": calls_with_usage,
        "totals": totals,
        "note": "DashScope usage returned by successful API responses; billing may still be covered by free quota or resource packages.",
    }


def summarize_object_stage(objects: list["LocalObject"]) -> dict[str, Any]:
    classes: dict[str, dict[str, Any]] = {}
    for obj in objects:
        class_name = canonical_class_name(obj.class_name)
        entry = classes.setdefault(class_name, {"count": 0, "max_detector_confidence": 0.0})
        entry["count"] += 1
        entry["max_detector_confidence"] = max(
            float(entry["max_detector_confidence"]),
            float(obj.confidence),
        )
    return {
        "object_count": len(objects),
        "classes": {
            key: {
                "count": int(value["count"]),
                "max_detector_confidence": round(float(value["max_detector_confidence"]), 4),
            }
            for key, value in sorted(classes.items())
        },
    }


def load_taxonomy_detection_metadata(path: str | Path | None) -> tuple[list[str], dict[str, str]]:
    if not path:
        return [], {}
    taxonomy_path = Path(path).expanduser().resolve()
    payload = yaml.safe_load(taxonomy_path.read_text(encoding="utf-8")) or {}
    prompts: list[str] = []
    categories: dict[str, str] = {}
    for entry in payload.get("fine_grained_objects") or []:
        if not isinstance(entry, dict):
            continue
        category = str(entry.get("id") or "").strip()
        for value in entry.get("detector_prompts") or []:
            prompt = canonical_class_name(value)
            if not prompt:
                continue
            prompts.append(prompt)
            if category:
                categories[prompt] = category
        for value in entry.get("aliases") or []:
            alias = canonical_class_name(value)
            if not alias:
                continue
            prompts.append(alias)
            if category:
                categories[alias] = category
    return merge_names(prompts), categories


def load_taxonomy_grounding_threshold_overrides(
    path: str | Path | None,
) -> dict[str, dict[str, float]]:
    """Load explicitly scoped detector thresholds for unusually small classes.

    Overrides are keyed by the entry's primary detector prompt, which is also
    the canonical semantic label used by Qwen-first grounding.  This keeps the
    default detector precision unchanged for every class that did not opt in.
    """

    if not path:
        return {}
    taxonomy_path = Path(path).expanduser().resolve()
    payload = yaml.safe_load(taxonomy_path.read_text(encoding="utf-8")) or {}
    overrides: dict[str, dict[str, float]] = {}
    for entry in payload.get("fine_grained_objects") or []:
        if not isinstance(entry, dict):
            continue
        prompts = merge_names(
            [canonical_class_name(value) for value in entry.get("detector_prompts") or []]
        )
        config = entry.get("grounding_threshold_override")
        if not prompts or not isinstance(config, dict):
            continue
        semantic_label = prompts[0]
        override: dict[str, float] = {}
        for key in ("box_threshold", "text_threshold"):
            if key not in config:
                continue
            value = float(config[key])
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"grounding_threshold_override {key} for {semantic_label} "
                    "must be in [0, 1]"
                )
            override[key] = value
        if override:
            overrides[semantic_label] = override
    return overrides


def load_taxonomy_local_min_confidence_overrides(
    path: str | Path | None,
) -> dict[str, float]:
    """Load class-scoped post-grounding confidence floors.

    This is separate from the GroundingDINO query thresholds because a valid
    small-class candidate can pass its class-specific detector threshold and
    then otherwise be erased by the shared local-object filter.
    """

    if not path:
        return {}
    taxonomy_path = Path(path).expanduser().resolve()
    payload = yaml.safe_load(taxonomy_path.read_text(encoding="utf-8")) or {}
    overrides: dict[str, float] = {}
    for entry in payload.get("fine_grained_objects") or []:
        if not isinstance(entry, dict) or "local_min_confidence_override" not in entry:
            continue
        prompts = merge_names(
            [canonical_class_name(value) for value in entry.get("detector_prompts") or []]
        )
        if not prompts:
            continue
        value = float(entry["local_min_confidence_override"])
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(
                f"local_min_confidence_override for {prompts[0]} must be in [0, 1]"
            )
        overrides[prompts[0]] = value
    return overrides


def apply_grounding_threshold_overrides(
    specs: list[dict[str, Any]],
    overrides: dict[str, dict[str, float]],
) -> list[dict[str, Any]]:
    """Return detector specs with taxonomy thresholds applied by class."""

    adjusted: list[dict[str, Any]] = []
    for raw_spec in specs:
        spec = dict(raw_spec)
        semantic_label = canonical_class_name(spec.get("semantic_label") or "")
        override = overrides.get(semantic_label)
        if override:
            spec.update(override)
            spec["grounding_threshold_source"] = "taxonomy_class_override"
        adjusted.append(spec)
    return adjusted


def load_taxonomy_inventory_miss_fallback_specs(
    path: str | Path | None,
    *,
    fixed_classes: list[str],
    inventory_classes: list[str],
    default_box_threshold: float,
    default_text_threshold: float,
) -> list[dict[str, Any]]:
    """Load conservative detector passes for SOP classes missed by inventory.

    Merely listing a taxonomy prompt must not run every open-vocabulary class at
    a lower threshold.  Each small class opts in explicitly, is limited to the
    fixed SOP vocabulary, and is skipped whenever the whole-image inventory has
    already reported it.  Resulting candidates remain untrusted until crop-VLM
    verification.
    """

    if not path:
        return []
    taxonomy_path = Path(path).expanduser().resolve()
    payload = yaml.safe_load(taxonomy_path.read_text(encoding="utf-8")) or {}
    allowed = {canonical_class_name(name) for name in fixed_classes}
    inventoried = {canonical_class_name(name) for name in inventory_classes}
    specs: list[dict[str, Any]] = []
    for entry in payload.get("fine_grained_objects") or []:
        if not isinstance(entry, dict):
            continue
        prompts = merge_names(
            [canonical_class_name(value) for value in entry.get("detector_prompts") or []]
        )
        if not prompts:
            continue
        aliases = merge_names(
            [canonical_class_name(value) for value in entry.get("aliases") or []]
        )
        # A taxonomy family may start with a broad label (for example
        # ``cola bottle``) while this inspection SOP explicitly requests a
        # sibling such as ``cola can``.  Anchor the fallback to the requested
        # controlled-vocabulary member rather than skipping the family.
        semantic_label = next(
            (name for name in prompts + aliases if name in allowed), prompts[0]
        )
        config = entry.get("inventory_miss_fallback")
        if config is True:
            config = {}
        if not isinstance(config, dict) or config.get("enabled", True) is not True:
            continue
        if semantic_label not in allowed or semantic_label in inventoried:
            continue
        known_prompts = set(
            merge_names(
                prompts + aliases
            )
        )
        selected_prompts = merge_names(
            [
                canonical_class_name(value)
                for value in config.get("detector_prompts") or [semantic_label]
            ]
        )
        unknown_prompts = sorted(set(selected_prompts) - known_prompts)
        if unknown_prompts:
            raise ValueError(
                f"inventory_miss_fallback for {semantic_label} contains prompts "
                f"outside its taxonomy entry: {unknown_prompts}"
            )
        box_threshold = float(config.get("box_threshold", default_box_threshold))
        text_threshold = float(config.get("text_threshold", default_text_threshold))
        if not np.isfinite(box_threshold) or not 0.0 <= box_threshold <= 1.0:
            raise ValueError(
                f"inventory_miss_fallback box_threshold for {semantic_label} "
                "must be in [0, 1]"
            )
        if not np.isfinite(text_threshold) or not 0.0 <= text_threshold <= 1.0:
            raise ValueError(
                f"inventory_miss_fallback text_threshold for {semantic_label} "
                "must be in [0, 1]"
            )
        for prompt in selected_prompts:
            specs.append(
                {
                    "semantic_label": semantic_label,
                    "grounding_prompt": prompt,
                    "expected_count": int(config.get("expected_count", 1)),
                    "confidence": 0.0,
                    "locations": [],
                    "observed_attributes": {},
                    "preferred_vocabulary": True,
                    "raw_preferred_vocabulary": True,
                    "raw_labels": [prompt],
                    "controlled_vocabulary_candidates": [semantic_label],
                    "vocabulary_grounding_reasons": [
                        "fixed_sop_inventory_miss_fallback"
                    ],
                    "requires_vocabulary_verification": True,
                    "inventory_miss_fallback": True,
                    "proposal_group": "sop_inventory_miss_fallback",
                    "semantic_source": "taxonomy_fixed_sop_inventory_miss_fallback",
                    "box_threshold": box_threshold,
                    "text_threshold": text_threshold,
                    "taxonomy_category": str(entry.get("id") or ""),
                }
            )
    return specs


def normalize_class_names(names: list[str], aliases: dict[str, str]) -> list[str]:
    return merge_names([aliases.get(canonical_class_name(name), canonical_class_name(name)) for name in names])


def _vocabulary_tokens(label: str) -> set[str]:
    """Return lightweight lexical stems for controlled-vocabulary candidate lookup."""

    tokens: set[str] = set()
    for raw_token in canonical_class_name(label).split():
        token = raw_token
        if token.endswith("ied") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("ed") and len(token) > 4:
            # bottled -> bottle, but keep ordinary roots such as used intact.
            token = token[:-1] if token.endswith("led") else token[:-2]
        elif token.endswith("s") and len(token) > 4:
            token = token[:-1]
        tokens.add(token)
    return tokens


def controlled_vocabulary_candidates(
    raw_label: str,
    normalized_label: str,
    preferred_classes: list[str],
) -> list[str]:
    """Find auditable, lexical candidates without silently changing the label."""

    raw = canonical_class_name(raw_label)
    normalized = canonical_class_name(normalized_label)
    source_tokens = _vocabulary_tokens(" ".join([raw, normalized]))
    candidates: list[str] = []
    for preferred in merge_names(preferred_classes):
        candidate = canonical_class_name(preferred)
        candidate_tokens = _vocabulary_tokens(candidate)
        substring_match = (
            min(len(raw), len(candidate)) >= 4
            and (raw in candidate or candidate in raw)
        )
        lexical_match = bool(source_tokens & candidate_tokens)
        if candidate in {raw, normalized} or substring_match or lexical_match:
            candidates.append(candidate)
    return merge_names(candidates)


def container_subtype_needs_visual_confirmation(
    label: str,
    *,
    observed_attributes: dict[str, Any],
    controlled_candidates: list[str],
) -> bool:
    """Return whether a water/disposable bottle claim lacks discriminating evidence.

    A transparent bottle's material is directly visible, but its contents often are
    not.  In particular, ``fullness=empty`` without a resolved view of the interior
    must not turn an appearance-level "plastic bottle" answer into a confident
    disposable-container state.  The result only requests a closer crop review; it
    never promotes the object to bottled water.
    """

    normalized_label = canonical_class_name(label)
    candidates = {canonical_class_name(item) for item in controlled_candidates}
    if normalized_label not in {"bottled water", "plastic bottle"}:
        return False
    if not {"bottled water", "plastic bottle"}.issubset(candidates):
        return False

    drink_type = canonical_class_name(observed_attributes.get("drink_type") or "")
    brand = canonical_class_name(observed_attributes.get("brand") or "")
    fullness = canonical_class_name(observed_attributes.get("fullness") or "")
    condition = canonical_class_name(observed_attributes.get("condition") or "")
    content_visibility = canonical_class_name(
        observed_attributes.get("content_visibility") or ""
    )
    known_water_brands = {"baisuishan", "ganten"}
    water_evidence = drink_type == "water" or brand in known_water_brands
    visibly_empty = content_visibility in {
        "interior visibly empty",
        "visibly empty",
        "empty interior visible",
    }
    disposal_evidence = condition in {"used", "crumpled", "damaged"} or (
        fullness == "empty" and visibly_empty
    )

    if normalized_label == "bottled water":
        return not water_evidence
    return not disposal_evidence


def evidence_safe_container_label(
    requested_label: str,
    corrected_label: str,
    *,
    observed_attributes: dict[str, Any],
    controlled_candidates: list[str],
    allowed_classes: set[str] | None,
) -> tuple[str, str]:
    """Conservatively ground crop-level bottle labels from visible attributes.

    The VLM's label remains evidence, but a material-only ``plastic bottle``
    answer is not enough to assert the taxonomy's empty/used disposable state.
    When that state is unresolved, retain the bottle as the neutral controlled
    class instead of either deleting it or promoting it to water.
    """

    requested = canonical_class_name(requested_label)
    corrected = canonical_class_name(corrected_label)
    chosen = corrected or requested
    allowed = {canonical_class_name(item) for item in (allowed_classes or set())}
    candidates = merge_names(controlled_candidates)
    if chosen != "plastic bottle" or "drink bottle" not in allowed:
        return chosen, "model_crop_label"

    drink_type = canonical_class_name(observed_attributes.get("drink_type") or "")
    if drink_type == "water" and "bottled water" in allowed:
        return "bottled water", "visible_water_attribute"
    if drink_type == "cola" and "cola bottle" in allowed:
        return "cola bottle", "visible_cola_attribute"
    if container_subtype_needs_visual_confirmation(
        chosen,
        observed_attributes=observed_attributes,
        controlled_candidates=candidates,
    ):
        return "drink bottle", "unresolved_container_subtype_to_neutral_label"
    return chosen, "visible_disposable_bottle_evidence"


def ground_inventory_label(
    item: dict[str, Any],
    *,
    preferred_classes: list[str],
    class_aliases: dict[str, str],
) -> dict[str, Any]:
    """Ground one open-ended VLM label into the configured controlled vocabulary.

    The resolver is intentionally contextual rather than a global alias table:
    an empty/used plastic bottle remains ``plastic bottle`` while a clean,
    sealed-full bottle can be routed to ``bottled water`` for visual confirmation.
    This keeps trash-scene bottles from being promoted indiscriminately.
    """

    preferred = merge_names(preferred_classes)
    preferred_set = set(preferred)
    raw_label = canonical_class_name(item.get("label") or item.get("class_name") or "")
    alias_label = class_aliases.get(raw_label, raw_label)
    observed_attributes = item.get("observed_attributes")
    if not isinstance(observed_attributes, dict):
        observed_attributes = {}

    model_preferred_raw = canonical_class_name(
        item.get("preferred_label") or item.get("controlled_label") or ""
    )
    model_preferred = class_aliases.get(model_preferred_raw, model_preferred_raw)
    if model_preferred not in preferred_set:
        model_preferred = ""

    label = model_preferred or alias_label
    reason = "model_preferred_label" if model_preferred else (
        "taxonomy_alias" if alias_label != raw_label else "exact_or_open_vocabulary_label"
    )
    requires_visual_confirmation = False

    brand = canonical_class_name(observed_attributes.get("brand") or "")
    drink_type = canonical_class_name(observed_attributes.get("drink_type") or "")
    fullness = canonical_class_name(observed_attributes.get("fullness") or "")
    condition = canonical_class_name(observed_attributes.get("condition") or "")
    cola_brands = {"coca cola", "coca-cola", "coke", "pepsi", "pepsi cola"}

    # Correct a known product claim when the observed brand explicitly refutes it.
    if label in {"cola can", "cola bottle"} and brand not in {"", "unknown", "unreadable"}:
        if brand not in cola_brands:
            fallback = "drink can" if label.endswith("can") else "drink bottle"
            if fallback in preferred_set:
                label = fallback
                reason = "brand_refutes_specific_product"

    candidates = controlled_vocabulary_candidates(raw_label, label, preferred)

    # A paper notebook is often described as the broader word "book" by VLMs.
    # Only apply this when book is outside the configured vocabulary and notebook
    # is the sole lexical controlled candidate; a configured book class wins.
    if (
        not model_preferred
        and raw_label == "book"
        and alias_label not in preferred_set
        and candidates == ["notebook"]
    ):
        label = "notebook"
        reason = "nonpreferred_book_to_unique_notebook_candidate"
        requires_visual_confirmation = True

    # ``plastic bottle`` is the taxonomy's disposable-container class. A clean,
    # sealed-full instance contradicts that lifecycle meaning. Route it to the
    # controlled water-bottle hypothesis only when there is no visual evidence
    # for cola/beer/another drink, and require the crop verifier to confirm it.
    non_water_evidence = drink_type in {"cola", "beer", "other"} or brand in cola_brands
    discarded_evidence = fullness in {"empty"} or condition in {
        "used",
        "crumpled",
        "damaged",
    }
    if (
        model_preferred in {"", "plastic bottle"}
        and label == "plastic bottle"
        and "bottled water" in preferred_set
        and fullness == "sealed full"
        and condition in {"", "unknown", "clean"}
        and not non_water_evidence
        and not discarded_evidence
    ):
        label = "bottled water"
        reason = "sealed_clean_bottle_to_controlled_water_hypothesis"
        requires_visual_confirmation = True
    elif label == "plastic bottle" and drink_type == "water" and "bottled water" in preferred_set:
        label = "bottled water"
        reason = "water_attribute_to_controlled_water_label"
    elif label == "plastic bottle" and drink_type == "cola" and "cola bottle" in preferred_set:
        label = "cola bottle"
        reason = "cola_attribute_to_controlled_cola_label"

    candidates = controlled_vocabulary_candidates(raw_label, label, preferred)
    if container_subtype_needs_visual_confirmation(
        label,
        observed_attributes=observed_attributes,
        controlled_candidates=candidates,
    ):
        # Keep the model's tentative label for detector localization, but do
        # not accept it into the graph without an independent crop-level look.
        # The crop verifier may retain it, choose the neutral ``drink bottle``,
        # or select another controlled label based only on visible evidence.
        requires_visual_confirmation = True
        if reason in {
            "model_preferred_label",
            "taxonomy_alias",
            "exact_or_open_vocabulary_label",
        }:
            reason = "container_subtype_requires_crop_evidence"
    is_preferred = label in preferred_set
    if not is_preferred:
        requires_visual_confirmation = True

    return {
        "label": label,
        "raw_label": raw_label,
        "raw_preferred_vocabulary": alias_label in preferred_set,
        "preferred_vocabulary": is_preferred,
        "preferred_label_from_model": model_preferred,
        "controlled_vocabulary_candidates": candidates,
        "grounding_reason": reason,
        "requires_visual_confirmation": requires_visual_confirmation,
        "observed_attributes": observed_attributes,
    }


def expand_inventory_grounding_classes(names: list[str], aliases: dict[str, str]) -> list[str]:
    expanded: list[str] = []
    inverse_aliases: dict[str, list[str]] = {}
    for alias, target in aliases.items():
        inverse_aliases.setdefault(canonical_class_name(target), []).append(canonical_class_name(alias))
    for raw_name in names:
        name = canonical_class_name(raw_name)
        if not name:
            continue
        expanded.append(name)
        fallback_aliases = [alias for alias in inverse_aliases.get(name, []) if alias != name]
        if fallback_aliases:
            # One short geometry-level synonym improves open-vocabulary localization
            # without recreating a long, competing prompt list.
            fallback = min(fallback_aliases, key=lambda alias: (len(alias.split()), len(alias), alias))
            expanded.append(fallback)
    return merge_names(expanded)


def mllm_connection_summary(provider: str, api_key: str, base_url: str) -> dict[str, str]:
    provider_name = provider.strip().lower()
    env_by_provider = {
        "deepseek": ("DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL"),
        "qwen": ("DASHSCOPE_API_KEY", "DASHSCOPE_BASE_URL"),
        "openai": ("OPENAI_API_KEY", "OPENAI_BASE_URL"),
    }
    key_env, base_env = env_by_provider.get(provider_name, ("", ""))
    resolved_key = api_key or (os.getenv(key_env, "") if key_env else "")
    resolved_base = base_url or (os.getenv(base_env, "") if base_env else "")
    return {"api_key": "<set>" if resolved_key else "", "base_url": resolved_base}


def inventory_images_with_mllm(
    image_paths: list[Path],
    *,
    preferred_classes: list[str],
    class_aliases: dict[str, str],
    provider: str,
    model: str,
    api_key: str,
    base_url: str,
    timeout_sec: int,
    max_extra_classes: int,
    review_passes: int,
) -> tuple[list[str], list[dict[str, Any]]]:
    client = make_mllm_client(
        prompt=WHOLE_IMAGE_INVENTORY_PROMPT,
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        timeout_sec=timeout_sec,
    )
    preferred = merge_names(preferred_classes)
    preferred_set = set(preferred)
    blocked = {"table", "desk", "wall", "floor", "ceiling", "room", "background", "person"}
    grounding_labels: list[str] = []
    reports: list[dict[str, Any]] = []
    extra_labels: set[str] = set()
    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        labels_seen_for_image: list[str] = []
        for pass_index in range(max(0, int(review_passes)) + 1):
            if pass_index == 0:
                request_text = (
                    "Preferred vocabulary (use these exact labels when applicable):\n"
                    + ", ".join(preferred)
                    + "\nInventory all visible foreground objects now."
                )
                pass_type = "initial_inventory"
            else:
                request_text = (
                    "Preferred vocabulary (use these exact labels when applicable):\n"
                    + ", ".join(preferred)
                    + "\nObjects already reported by earlier passes:\n"
                    + (", ".join(labels_seen_for_image) if labels_seen_for_image else "none")
                    + "\nPerform an independent visual coverage review. Return only clearly visible foreground "
                    "objects missed by the earlier passes, using the same JSON schema. Systematically rescan the "
                    "support surface at high visual attention, especially for thin writing instruments (pen, pencil, "
                    "marker), flat paper/notebooks, transparent bottles, cups, and other small, unusual, low-contrast "
                    "or partially occluded objects. A pale pen on a white tabletop may appear only as a faint narrow "
                    "line or clip. Report it only when those pixels are actually visible. Return an empty objects list "
                    "if nothing was missed."
                )
                pass_type = "coverage_review"
            response = str(client([request_text, image]))
            api_usage = client_api_usage(client)
            try:
                parsed = parse_json_object_response(response)
                raw_objects = parsed.get("objects") if isinstance(parsed.get("objects"), list) else []
                normalized_objects: list[dict[str, Any]] = []
                for item in raw_objects:
                    if not isinstance(item, dict):
                        continue
                    try:
                        count = int(item.get("count", 1))
                    except (TypeError, ValueError):
                        count = 1
                    if count <= 0:
                        continue
                    vocabulary_grounding = ground_inventory_label(
                        item,
                        preferred_classes=preferred,
                        class_aliases=class_aliases,
                    )
                    raw_label = str(vocabulary_grounding["raw_label"])
                    label = str(vocabulary_grounding["label"])
                    observed_attributes = dict(vocabulary_grounding["observed_attributes"])
                    if not label or label in blocked:
                        continue
                    is_preferred = bool(vocabulary_grounding["preferred_vocabulary"])
                    if not is_preferred:
                        if label not in extra_labels and len(extra_labels) >= max(0, int(max_extra_classes)):
                            continue
                        extra_labels.add(label)
                    try:
                        confidence = float(item.get("confidence", 0.0))
                    except (TypeError, ValueError):
                        confidence = 0.0
                    grounding_labels.append(label)
                    labels_seen_for_image.append(label)
                    normalized_objects.append(
                        {
                            "label": label,
                            "raw_label": raw_label,
                            "count": count,
                            "confidence": float(np.clip(confidence, 0.0, 1.0)),
                            "location": str(item.get("location", ""))[:200],
                            "observed_attributes": observed_attributes,
                            "preferred_vocabulary": is_preferred,
                            "raw_preferred_vocabulary": bool(
                                vocabulary_grounding["raw_preferred_vocabulary"]
                            ),
                            "preferred_label_from_model": str(
                                vocabulary_grounding["preferred_label_from_model"]
                            ),
                            "controlled_vocabulary_candidates": list(
                                vocabulary_grounding["controlled_vocabulary_candidates"]
                            ),
                            "vocabulary_grounding_reason": str(
                                vocabulary_grounding["grounding_reason"]
                            ),
                            "requires_vocabulary_verification": bool(
                                vocabulary_grounding["requires_visual_confirmation"]
                            ),
                        }
                    )
                reports.append(
                    {
                        "image_path": str(image_path),
                        "pass_index": pass_index,
                        "pass_type": pass_type,
                        "status": "ok",
                        "scene_summary": str(parsed.get("scene_summary", ""))[:500],
                        "objects": normalized_objects,
                        "api_usage": api_usage,
                        "raw_response": response,
                    }
                )
            except Exception as exc:
                reports.append(
                    {
                        "image_path": str(image_path),
                        "pass_index": pass_index,
                        "pass_type": pass_type,
                        "status": "parse_error",
                        "error": repr(exc),
                        "api_usage": api_usage,
                        "raw_response": response,
                    }
                )
    return merge_names(grounding_labels), reports


def parse_mllm_json_response(response: str) -> dict[str, Any]:
    try:
        parsed = parse_json_object_response(response)
    except (json.JSONDecodeError, ValueError):
        parsed = {}
    answer_raw = parsed.get("answer")
    if isinstance(answer_raw, bool):
        answer: bool | None = answer_raw
    elif isinstance(answer_raw, str):
        lowered = answer_raw.strip().lower()
        if lowered in {"true", "yes", "y", "1"}:
            answer = True
        elif lowered in {"false", "no", "n", "0"}:
            answer = False
        else:
            answer = None
    else:
        answer = None
    try:
        confidence = float(parsed.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    attributes = parsed.get("observed_attributes")
    if not isinstance(attributes, dict):
        attributes = {}
    allowed_attributes = {
        "brand",
        "package",
        "drink_type",
        "fullness",
        "content_visibility",
        "closure_state",
        "document_type",
        "condition",
        "power_state",
    }
    return {
        "answer": answer,
        "confidence": float(np.clip(confidence, 0.0, 1.0)),
        "corrected_label": canonical_class_name(parsed.get("corrected_label") or ""),
        "observed_attributes": {
            key: str(value).strip()[:100]
            for key, value in attributes.items()
            if key in allowed_attributes and str(value).strip()
        },
        "caption": str(parsed.get("caption", response)).strip()[:300],
        "raw_response": response,
    }


TARGET_SUPPORT_CLASS_ALIASES = {
    "bed frame": "bed",
    "bedframe": "bed",
    "bedstead": "bed",
    "bedside table": "nightstand",
    "night stand": "nightstand",
    "book shelf": "shelf",
    "bookshelf": "shelf",
    "bookcase": "shelf",
    "refrigerator": "fridge",
}

# Grounding prompts may be more specific than the canonical scene-graph class.
# Detections are converted back to the requested support class before the
# independent VLM completion gate, so these aliases supply localization
# evidence without supplying a scene-specific answer.
TARGET_SUPPORT_DETECTION_PROMPT_ALIASES = {
    "cabinet": (
        "cabinet",
        "countertop",
        "kitchen counter",
        "base cabinet",
        "wall cabinet",
    ),
    "fridge": ("fridge", "refrigerator"),
    "nightstand": ("nightstand", "bedside table"),
    "shelf": ("shelf", "bookshelf", "bookcase"),
    "table": ("table", "dining table", "breakfast table", "console table"),
}

# This is contextual rather than a global taxonomy rewrite. One experiment may
# aggregate a countertop with a cabinet assembly while another keeps it under
# a table/counter class.
TARGET_SUPPORT_CONTEXT_EQUIVALENTS = {
    "cabinet": {
        "base cabinet",
        "cabinet",
        "counter",
        "countertop",
        "kitchen cabinet",
        "kitchen counter",
        "wall cabinet",
    },
}


def target_support_detection_prompts(class_names: Iterable[str]) -> list[str]:
    prompts: list[str] = []
    for class_name in class_names:
        canonical = canonical_class_name(class_name)
        prompts.extend(TARGET_SUPPORT_DETECTION_PROMPT_ALIASES.get(canonical, (canonical,)))
    return merge_names(prompts)


# Parent-support correction uses a deliberately narrower vocabulary than the
# open-vocabulary fine-object inventory. A lamp, cup or book can dominate a
# crop while merely sitting on the requested fixture; it is not evidence that
# the underlying large fixture has another class.
TARGET_SUPPORT_PARENT_FIXTURE_CLASSES = frozenset(
    {
        "bed",
        "bench",
        "cabinet",
        "chair",
        "counter",
        "countertop",
        "couch",
        "desk",
        "dresser",
        "fridge",
        "nightstand",
        "shelf",
        "service counter",
        "sofa",
        "stand",
        "table",
        "vanity",
        "wardrobe",
    }
)


def normalize_target_support_label(
    label: str,
    class_aliases: dict[str, str] | None = None,
) -> str:
    """Normalize wording aliases without treating a different fixture as a correction."""

    normalized = canonical_class_name(label)
    normalized = TARGET_SUPPORT_CLASS_ALIASES.get(normalized, normalized)
    normalized = (class_aliases or {}).get(normalized, normalized)
    return TARGET_SUPPORT_CLASS_ALIASES.get(normalized, normalized)


def normalize_identified_support_for_requested(
    identified_label: str,
    requested_label: str,
    class_aliases: dict[str, str] | None = None,
) -> str:
    raw_identified = canonical_class_name(identified_label)
    requested = normalize_target_support_label(requested_label, class_aliases)
    if raw_identified in TARGET_SUPPORT_CONTEXT_EQUIVALENTS.get(requested, set()):
        return requested
    return normalize_target_support_label(raw_identified, class_aliases)


def annotate_object_for_mllm(
    image_path: Path,
    obj: LocalObject,
    output_path: Path,
) -> Image.Image:
    """Save a full-image context view with the selected fixture explicitly marked."""

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    object_width = max(1.0, float(obj.x2 - obj.x1))
    object_height = max(1.0, float(obj.y2 - obj.y1))
    clearance = max(
        4,
        min(12, int(round(0.5 * min(object_width, object_height)))),
    )
    stroke_width = 2 if min(object_width, object_height) < 30.0 else 6
    draw.rectangle(
        [
            max(0, int(round(obj.x1)) - clearance),
            max(0, int(round(obj.y1)) - clearance),
            min(image.size[0] - 1, int(round(obj.x2)) + clearance),
            min(image.size[1] - 1, int(round(obj.y2)) + clearance),
        ],
        outline=(255, 0, 0),
        width=stroke_width,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)
    return image


def verify_target_support_anchor_with_mllm(
    support: LocalObject,
    *,
    provider: str,
    model: str,
    api_key: str,
    base_url: str,
    timeout_sec: int,
    confidence_threshold: float,
    crop_padding: int,
    output_dir: Path,
    class_aliases: dict[str, str] | None = None,
    verification_bbox_xyxy: list[float] | None = None,
    allowed_reclassification_classes: set[str] | None = None,
    context_views: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Independently confirm the selected parent fixture before fine inspection.

    This is intentionally a separate VLM call from the small-object inventory and
    crop verification stages.  A GroundingDINO support proposal is localization
    evidence only; it cannot by itself complete an inspection of that parent.
    """

    requested_label = normalize_target_support_label(support.class_name, class_aliases)
    detected_bbox = [float(value) for value in support.bbox_xyxy]
    verification_bbox = (
        [float(value) for value in verification_bbox_xyxy]
        if verification_bbox_xyxy is not None
        else detected_bbox
    )
    verification_support = LocalObject(
        object_id=support.object_id,
        class_name=support.class_name,
        confidence=support.confidence,
        bbox_xyxy=verification_bbox,
        image_path=support.image_path,
        source=support.source,
        attributes=support.attributes,
    )
    report: dict[str, Any] = {
        "schema_version": "dream/target_support_mllm_verification/v1",
        "object_id": support.object_id,
        "requested_label": requested_label,
        "detector_label": canonical_class_name(support.class_name),
        "bbox_xyxy": [round(float(value), 2) for value in verification_bbox],
        "detected_anchor_bbox_xyxy": [
            round(float(value), 2) for value in detected_bbox
        ],
        "verification_bbox_source": (
            "sensor_projected_target_fixture"
            if verification_bbox_xyxy is not None
            else "detected_support_anchor"
        ),
        "status": "error",
        "passed": False,
        "confidence_threshold": float(confidence_threshold),
        "evidence_source": "independent_target_support_crop_and_full_image_mllm",
        "independent_of_small_object_inventory": True,
        "detector_confidence_withheld_from_vlm": True,
        "multi_angle_context_used": False,
        "multi_angle_context_count": 0,
        "fixed_base_position": True,
        "semantic_context_only": True,
        "context_geometry_fusion_used": False,
        "context_depth_backprojection_used": False,
    }
    verification_dir = output_dir / "target_support_mllm_verify"
    crop_path = verification_dir / f"{support.object_id}_crop.png"
    context_path = verification_dir / f"{support.object_id}_full.png"
    report["crop_path"] = str(crop_path)
    report["full_image_path"] = str(context_path)
    try:
        client = make_mllm_client(
            prompt=TARGET_SUPPORT_MLLM_VERIFY_PROMPT,
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
            timeout_sec=timeout_sec,
        )
        image_path = Path(support.image_path).expanduser().resolve()
        context = annotate_object_for_mllm(
            image_path, verification_support, context_path
        )
        crop = crop_object_for_mllm(
            image_path, verification_support, crop_path, crop_padding
        )
        context_items: list[Any] = []
        context_audit: list[dict[str, Any]] = []
        for index, item in enumerate((context_views or [])[:2], start=1):
            if not isinstance(item, dict):
                continue
            alternate_path = Path(
                str(item.get("rgb_path") or "")
            ).expanduser().resolve()
            alternate_bbox = parse_bbox_xyxy(
                ",".join(
                    str(value)
                    for value in (
                        item.get("projected_bbox_xyxy") or []
                    )[:4]
                )
            )
            if not alternate_path.is_file() or alternate_bbox is None:
                continue
            alternate_object = LocalObject(
                object_id=f"{support.object_id}_context_{index}",
                class_name=support.class_name,
                confidence=0.0,
                bbox_xyxy=alternate_bbox,
                image_path=str(alternate_path),
                source=(
                    "fixed_base_camera_sweep_context"
                    if bool(item.get("fixed_base_position"))
                    else "pose_varied_semantic_context"
                ),
                attributes={
                    "ground_truth_used": False,
                    "semantic_context_only": bool(
                        item.get("semantic_context_only")
                    ),
                    "geometry_fusion_allowed": False,
                },
            )
            annotated_path = (
                verification_dir
                / f"{support.object_id}_alternate_{index}.png"
            )
            annotated = annotate_object_for_mllm(
                alternate_path,
                alternate_object,
                annotated_path,
            )
            fixed_base = bool(item.get("fixed_base_position"))
            if fixed_base:
                context_label = (
                    f"Image {index + 2} - same robot base pose, "
                    f"alternate camera angle "
                    f"(yaw={float(item.get('yaw_offset_deg') or 0.0):.1f}°, "
                    f"pitch={float(item.get('pitch_offset_deg') or 0.0):.1f}°):"
                )
            else:
                context_label = (
                    f"Image {index + 2} - an earlier/later pose-varied RGB "
                    "observation of the same online fixture. Use it only to "
                    "cross-check semantic identity; do not infer shared pixel "
                    "geometry or depth across images:"
                )
            context_items.extend([context_label, annotated])
            context_audit.append(
                {
                    "candidate_id": item.get("candidate_id"),
                    "source_kind": item.get("source_kind"),
                    "yaw_offset_deg": item.get("yaw_offset_deg"),
                    "pitch_offset_deg": item.get("pitch_offset_deg"),
                    "rgb_path": str(alternate_path),
                    "annotated_path": str(annotated_path),
                    "projected_bbox_xyxy": alternate_bbox,
                    "fixed_base_position": fixed_base,
                    "semantic_context_only": bool(
                        item.get("semantic_context_only", not fixed_base)
                    ),
                    "geometry_fusion_allowed": False,
                    "depth_backprojection_allowed": False,
                    "ground_truth_used": False,
                }
            )
        report["multi_angle_context_used"] = bool(context_audit)
        report["multi_angle_context_count"] = len(context_audit)
        report["multi_angle_context_views"] = context_audit
        report["fixed_base_position"] = all(
            bool(item.get("fixed_base_position"))
            for item in context_audit
        )
        report["pose_varied_semantic_context_used"] = any(
            not bool(item.get("fixed_base_position"))
            for item in context_audit
        )
        request_text = (
            f"Requested fixture label: {requested_label}\n"
            "Image 1 is the full scene context; image 2 is the tighter crop. "
            "The same sensor-projected target footprint is marked by a red box in both. "
            "Any later images show the same online target from another sensor "
            "observation. They are semantic corroboration only: do not assume "
            "pixel, depth, or pose correspondence with images 1--2. Integrate "
            "evidence across all views for the fixture class only; ignore an "
            "individual view if its red box is occluded or slightly misaligned. "
            "Classify the dominant underlying large parent fixture across that footprint, "
            "ignoring any lamp, cup, bottle, book, bedding, screen, or decoration placed "
            "on or attached to it, as well as a smaller foreground bench/chair. "
            "If the parent is not visually recoverable, "
            'answer uncertain with corrected_label "unknown". Return one JSON object.'
        )
        response = client(
            [
                request_text,
                "Image 1 - full scene context:",
                context,
                "Image 2 - target crop:",
                crop,
                *context_items,
            ]
        )
        parsed = parse_mllm_json_response(str(response))
        answer = parsed.get("answer")
        confidence = float(parsed.get("confidence") or 0.0)
        raw_identified_label = canonical_class_name(parsed.get("corrected_label") or "")
        identified_label = normalize_identified_support_for_requested(
            raw_identified_label,
            requested_label,
            class_aliases,
        )
        label_matches = bool(identified_label and identified_label == requested_label)
        accepted_context_equivalent_correction = bool(
            answer is False
            and raw_identified_label
            and raw_identified_label != requested_label
            and label_matches
            and raw_identified_label
            in TARGET_SUPPORT_CONTEXT_EQUIVALENTS.get(requested_label, set())
        )
        alternate_fixture_evidence_eligible = bool(
            identified_label in TARGET_SUPPORT_PARENT_FIXTURE_CLASSES
        )
        allowed_reclassifications = {
            normalize_target_support_label(name, class_aliases)
            for name in (allowed_reclassification_classes or set())
            if canonical_class_name(name)
        }
        authoritative_reclassification = bool(
            answer is False
            and confidence >= float(confidence_threshold)
            and identified_label
            and identified_label != requested_label
            and alternate_fixture_evidence_eligible
            and identified_label in allowed_reclassifications
        )
        passed = bool(
            (
                (
                    (answer is True or accepted_context_equivalent_correction)
                    and label_matches
                )
                or authoritative_reclassification
            )
            and confidence >= float(confidence_threshold)
        )
        if passed:
            if authoritative_reclassification:
                status = "verified_authoritative_reclassification"
            elif accepted_context_equivalent_correction:
                status = "verified_context_equivalent_correction"
            else:
                status = "verified"
            failure_reason = ""
        elif identified_label and not label_matches and alternate_fixture_evidence_eligible:
            status = "corrected_different_fixture"
            failure_reason = "vlm_identified_different_fixture_class"
        elif identified_label and not label_matches:
            # Keep the completion gate closed, but do not promote a child object
            # to an alternate-parent observation.
            status = "nonfixture_foreground_occlusion"
            failure_reason = "vlm_named_nonfixture_instead_of_parent_fixture"
        elif answer is False and confidence >= float(confidence_threshold):
            status = "rejected"
            failure_reason = "vlm_rejected_requested_fixture_class"
        elif answer is True and not identified_label:
            status = "unresolved_fixture_label"
            failure_reason = "vlm_did_not_name_confirmed_fixture_class"
        else:
            status = "uncertain"
            failure_reason = "vlm_parent_class_not_confidently_confirmed"
        report.update(
            {
                "status": status,
                "passed": passed,
                "answer": answer,
                "confidence": confidence,
                "raw_identified_label": raw_identified_label,
                "identified_label": identified_label,
                "label_matches_requested": label_matches,
                "accepted_context_equivalent_correction": (
                    accepted_context_equivalent_correction
                ),
                "authoritative_reclassification": authoritative_reclassification,
                "allowed_reclassification_classes": sorted(
                    allowed_reclassifications
                ),
                "resolved_label": (
                    identified_label
                    if passed and identified_label
                    else requested_label
                ),
                "alternate_fixture_evidence_eligible": (
                    alternate_fixture_evidence_eligible
                ),
                "caption": str(parsed.get("caption") or ""),
                "failure_reason": failure_reason,
                "api_usage": client_api_usage(client),
                "raw_response": str(response),
            }
        )
    except Exception as exc:
        report.update(
            {
                "status": "error",
                "passed": False,
                "failure_reason": "target_support_mllm_call_or_parse_failed",
                "error": repr(exc),
            }
        )
    support.attributes["target_support_mllm_verification"] = {
        key: value for key, value in report.items() if key != "raw_response"
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "target_support_mllm_verification.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def localization_correction_policy(
    obj: LocalObject,
    corrected_label: str,
    allowed_correction_classes: set[str] | None,
) -> tuple[bool, str]:
    """Decide whether a crop-level label correction may create a graph node."""

    corrected = canonical_class_name(corrected_label)
    current = canonical_class_name(obj.class_name)
    if not corrected or corrected == current:
        return True, "same_or_empty_label"
    if allowed_correction_classes and corrected not in allowed_correction_classes:
        return False, "outside_allowed_correction_vocabulary"
    ambiguity_reasons = {
        canonical_class_name(reason)
        for reason in obj.attributes.get("mllm_ambiguity_reasons") or []
    }
    if "localized count exceeds inventory" in ambiguity_reasons:
        # The whole-image inventory did not report another instance. An excess
        # localization may still survive by verifying as the requested class,
        # but a rejected crop must not invent an unrelated extra-class node.
        return False, "excess_localization_cannot_spawn_corrected_class"
    if "inventory miss sop fallback" in ambiguity_reasons:
        # Inventory did not corroborate this class. The crop may confirm the
        # explicitly requested SOP label, but must not turn an exploratory
        # low-threshold proposal into an unrelated graph node.
        return False, "inventory_miss_fallback_cannot_spawn_corrected_class"
    return True, "allowed_controlled_vocabulary_correction"


def verify_objects_with_mllm(
    objects: list[LocalObject],
    *,
    provider: str,
    model: str,
    api_key: str,
    base_url: str,
    timeout_sec: int,
    confidence_threshold: float,
    keep_unverified: bool,
    drop_rejected: bool,
    max_objects: int,
    crop_padding: int,
    output_dir: Path,
    class_aliases: dict[str, str] | None = None,
    accept_corrections: bool = False,
    correction_confidence_threshold: float = 0.60,
    allowed_correction_classes: set[str] | None = None,
    preferred_classes: list[str] | None = None,
    ambiguous_only: bool = False,
) -> tuple[list[LocalObject], list[dict[str, Any]]]:
    client = make_mllm_client(
        prompt=LOCAL_MLLM_VERIFY_PROMPT,
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        timeout_sec=timeout_sec,
    )
    budget = max_objects if max_objects > 0 else len(objects)
    checked_count = 0
    keep: list[LocalObject] = []
    reports: list[dict[str, Any]] = []
    crop_dir = output_dir / "mllm_verify_crops"
    context_dir = output_dir / "mllm_verify_context"
    for obj in objects:
        if ambiguous_only and not bool(obj.attributes.get("requires_mllm_verification")):
            report = {
                "object_id": obj.object_id,
                "class_name": obj.class_name,
                "bbox_xyxy": [round(float(v), 2) for v in obj.bbox_xyxy],
                "status": "accepted_qwen_inventory",
                "answer": True,
                "confidence": float(obj.attributes.get("inventory_confidence") or 0.0),
                "caption": "Accepted from Qwen full-image semantics with unambiguous GroundingDINO/SAM2 localization.",
            }
            obj.attributes["mllm_verification"] = report
            reports.append(report)
            keep.append(obj)
            continue
        if checked_count >= budget:
            obj.attributes["mllm_verification"] = {"status": "skipped_budget"}
            keep.append(obj)
            continue
        checked_count += 1
        image_path = Path(obj.image_path).expanduser().resolve()
        crop_path = crop_dir / f"{obj.object_id}.png"
        try:
            crop = crop_object_for_mllm(image_path, obj, crop_path, crop_padding)
            controlled_candidates = merge_names(
                list(obj.attributes.get("controlled_vocabulary_candidates") or [])
                + shape_confusion_candidates(obj.class_name)
            )
            preferred = merge_names(preferred_classes or [])
            tentative_attributes = obj.attributes.get("inventory_observed_attributes")
            if not isinstance(tentative_attributes, dict):
                tentative_attributes = {}
            container_review = {"bottled water", "plastic bottle"}.issubset(
                set(controlled_candidates)
            )
            input_layout_text = (
                "Input layout: Image 1 is the red-boxed full scene context; "
                "Image 2 is the red-boxed tight crop of the same candidate. "
            )
            request_text = (
                f"Requested object label: {obj.class_name}\n"
                + input_layout_text
                + "Controlled-vocabulary candidates for this visual family: "
                + (", ".join(controlled_candidates) if controlled_candidates else "none")
                + "\nFull controlled vocabulary: "
                + (", ".join(preferred) if preferred else "not provided")
                + "\nTentative whole-image attributes (independently verify; do not trust them): "
                + json.dumps(tentative_attributes, ensure_ascii=False, sort_keys=True)
                + "\nSet corrected_label to the exact best controlled label when visually supported; "
                + (
                    "if water contents/product identity versus disposable/empty state cannot be resolved, "
                    "use the neutral controlled label drink bottle. "
                    if container_review
                    else "otherwise preserve the requested concrete label. "
                )
                + "Judge only from the pixels inside the red box. "
                + "Return one final JSON object and an independent visual confidence."
            )
            context_path = context_dir / f"{obj.object_id}.png"
            context = annotate_object_for_mllm(image_path, obj, context_path)
            request_content: list[Any] = [
                request_text,
                "Image 1 - full scene context:",
                context,
                "Image 2 - target crop:",
                crop,
            ]
            # Very small or low-confidence candidates are precisely where a
            # single VLM answer is least stable.  Use a fixed three-pass
            # self-consistency vote for that narrow ambiguous subset; ordinary
            # inventory-confirmed objects still require only one call.
            review_passes = (
                3
                if (
                    bool(obj.attributes.get("inventory_miss_fallback"))
                    or float(obj.confidence) < 0.20
                )
                else 1
            )
            review_results: list[dict[str, Any]] = []
            raw_responses: list[str] = []
            for review_index in range(review_passes):
                review_response = client(request_content)
                raw_responses.append(str(review_response))
                review_parsed = parse_mllm_json_response(str(review_response))
                raw_corrected = canonical_class_name(
                    review_parsed.get("corrected_label") or ""
                )
                normalized_corrected = (class_aliases or {}).get(
                    raw_corrected, raw_corrected
                )
                review_answer = review_parsed.get("answer")
                review_confidence = float(review_parsed.get("confidence") or 0.0)
                if review_confidence < float(confidence_threshold):
                    vote_label = "__uncertain__"
                elif review_answer is True:
                    vote_label = normalized_corrected or canonical_class_name(
                        obj.class_name
                    )
                elif normalized_corrected:
                    vote_label = normalized_corrected
                else:
                    vote_label = "__rejected__"
                review_results.append(
                    {
                        "index": review_index,
                        "vote_label": vote_label,
                        "answer": review_answer,
                        "confidence": review_confidence,
                        "parsed": review_parsed,
                        "api_usage": client_api_usage(client),
                    }
                )
            vote_labels = sorted({item["vote_label"] for item in review_results})
            winning_label = max(
                vote_labels,
                key=lambda label: (
                    sum(item["vote_label"] == label for item in review_results),
                    sum(
                        float(item["confidence"])
                        for item in review_results
                        if item["vote_label"] == label
                    ),
                    label,
                ),
            )
            winning_results = [
                item for item in review_results if item["vote_label"] == winning_label
            ]
            selected_review = max(
                winning_results,
                key=lambda item: (float(item["confidence"]), -int(item["index"])),
            )
            selected_index = int(selected_review["index"])
            response = raw_responses[selected_index]
            parsed = dict(selected_review["parsed"])
            numeric_usage: dict[str, float | int] = {}
            for item in review_results:
                for key, value in item["api_usage"].items():
                    if (
                        not isinstance(value, bool)
                        and isinstance(value, (int, float))
                    ):
                        numeric_usage[key] = numeric_usage.get(key, 0) + value
            api_usage = {
                **numeric_usage,
                "review_passes": review_passes,
                "per_pass": [item["api_usage"] for item in review_results],
            }
            parsed["self_consistency_review"] = {
                "enabled": review_passes > 1,
                "review_passes": review_passes,
                "policy": "majority_label_then_summed_confidence",
                "winning_label": winning_label,
                "winning_vote_count": len(winning_results),
                "selected_review_index": selected_index,
                "votes": [
                    {
                        "index": item["index"],
                        "vote_label": item["vote_label"],
                        "answer": item["answer"],
                        "confidence": item["confidence"],
                    }
                    for item in review_results
                ],
            }
            answer = parsed["answer"]
            confidence = parsed["confidence"]
            model_corrected_label = canonical_class_name(parsed.get("corrected_label") or "")
            model_corrected_label = (class_aliases or {}).get(
                model_corrected_label, model_corrected_label
            )
            corrected_label, container_grounding_reason = evidence_safe_container_label(
                obj.class_name,
                model_corrected_label,
                observed_attributes=dict(parsed.get("observed_attributes") or {}),
                controlled_candidates=controlled_candidates,
                allowed_classes=allowed_correction_classes,
            )
            if corrected_label != model_corrected_label and (
                model_corrected_label or canonical_class_name(obj.class_name) == "plastic bottle"
            ):
                parsed["model_corrected_label"] = model_corrected_label
                parsed["evidence_grounded_label"] = corrected_label
                parsed["container_grounding_reason"] = container_grounding_reason
            current_label = canonical_class_name(obj.class_name)
            correction_allowed, correction_policy_reason = localization_correction_policy(
                obj,
                corrected_label,
                allowed_correction_classes,
            )
            if answer is True and confidence >= confidence_threshold:
                status = "verified"
                should_keep = True
            elif answer is False and confidence >= confidence_threshold:
                if (
                    accept_corrections
                    and corrected_label
                    and corrected_label != canonical_class_name(obj.class_name)
                    and confidence >= correction_confidence_threshold
                    and correction_allowed
                ):
                    status = "corrected"
                    should_keep = True
                else:
                    status = "rejected"
                    should_keep = not drop_rejected
            else:
                status = "uncertain"
                should_keep = keep_unverified
            if (
                status in {"verified", "corrected"}
                and corrected_label
                and correction_allowed
            ):
                original_label = obj.class_name
                obj.class_name = corrected_label
                parsed["corrected_label"] = corrected_label
                parsed["original_detector_label"] = original_label
                obj.attributes["inventory_preferred_vocabulary"] = corrected_label in set(preferred)
                obj.attributes["final_vocabulary_grounding"] = {
                    "original_label": canonical_class_name(original_label),
                    "final_label": corrected_label,
                    "source": "crop_mllm_verification",
                }
            elif corrected_label and corrected_label != current_label and not correction_allowed:
                parsed["rejected_corrected_label"] = corrected_label
                parsed["corrected_label"] = ""
                parsed["correction_rejection_reason"] = correction_policy_reason
            report = {
                "object_id": obj.object_id,
                "class_name": obj.class_name,
                "bbox_xyxy": [round(float(v), 2) for v in obj.bbox_xyxy],
                "crop_path": str(crop_path),
                "full_image_path": str(context_path),
                "verification_view_mode": "full_context_plus_tight_crop",
                "verification_image_count": 2,
                "status": status,
                "api_usage": api_usage,
                **parsed,
            }
        except Exception as exc:
            should_keep = keep_unverified
            report = {
                "object_id": obj.object_id,
                "class_name": obj.class_name,
                "bbox_xyxy": [round(float(v), 2) for v in obj.bbox_xyxy],
                "status": "error",
                "error": repr(exc),
            }
        obj.attributes["mllm_verification"] = {k: v for k, v in report.items() if k != "raw_response"}
        reports.append(report)
        if should_keep:
            keep.append(obj)
    return suppress_duplicates(keep, 0.50), reports


def detect_with_ram_grounded_sam2(
    *,
    image_paths: list[Path],
    priority_classes: list[str],
    inventory_classes: list[str],
    taxonomy_classes: list[str],
    dovsg_root: Path,
    box_threshold: float,
    text_threshold: float,
    nms_threshold: float,
    device: str,
    ram_checkpoint: str,
    ram_bert: str,
    siglip_version: str,
    max_ram_classes: int,
    max_classes_per_grounding_pass: int,
    class_aliases: dict[str, str] | None = None,
    mask_output_dir: Path | None = None,
) -> list[LocalObject]:
    import cv2
    import torch
    from torchvision import transforms

    dovsg_src = dovsg_root.expanduser().resolve()
    if str(dovsg_src) not in sys.path:
        sys.path.insert(0, str(dovsg_src))

    remove_tokens = {
        "room",
        "kitchen",
        "office",
        "house",
        "wall",
        "floor",
        "ceiling",
        "person",
        "human",
        "image",
        "photo",
        "shadow",
    }
    objects: list[LocalObject] = []
    old_cwd = Path.cwd()
    os.chdir(dovsg_src)
    try:
        try:
            from ram import inference_ram
            from ram.models import ram
            from dovsg.perception.models.mygroundingdinosam2 import MyGroundingDINOSAM2
        except Exception as exc:
            raise RuntimeError(
                "RAM/GroundingDINO/SAM2 backend is not available. Check dream_det installation."
            ) from exc

        ram_ckpt = Path(ram_checkpoint).expanduser()
        if not ram_ckpt.is_absolute():
            ram_ckpt = dovsg_src / ram_ckpt
        if not ram_ckpt.exists():
            raise FileNotFoundError(f"Missing RAM checkpoint: {ram_ckpt}")
        if ram_ckpt.stat().st_size < 1_000_000_000:
            raise RuntimeError(
                f"RAM checkpoint looks incomplete ({ram_ckpt.stat().st_size / (1024 ** 2):.1f} MB): {ram_ckpt}. "
                "Resume the wget -c download before using --backend ram_grounded_sam2."
            )

        detector = MyGroundingDINOSAM2(
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            nms_threshold=nms_threshold,
            device=device,
        )
        tagging_model = ram(
            pretrained=str(ram_ckpt),
            image_size=384,
            vit="swin_l",
            text_encoder_type=ram_bert,
        ).eval().to(device)
        tagging_transform = transforms.Compose(
            [
                transforms.Resize((384, 384)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        from dream.perception.encoders.siglip_encoder import SiglipEncoder

        encoder = SiglipEncoder(version=siglip_version, device=device)
        for image_path in image_paths:
            image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise FileNotFoundError(f"Could not read image: {image_path}")
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(image_rgb)
            ram_input = tagging_transform(pil_image.resize((384, 384))).unsqueeze(0).to(device)
            with torch.no_grad():
                text_prompt = inference_ram(ram_input, tagging_model)[0].replace(" | ", ".")
            ram_classes = [
                canonical_class_name(item)
                for item in text_prompt.split(".")
                if item.strip()
            ]
            aliases = class_aliases or {}
            ram_classes = [
                aliases.get(name, name)
                for name in ram_classes
                if name and not any(token in name for token in remove_tokens)
            ]
            if max_ram_classes > 0:
                ram_classes = ram_classes[:max_ram_classes]
            inventory = merge_names(inventory_classes)
            inventory_set = set(inventory)
            priority = [name for name in merge_names(priority_classes) if name not in inventory_set]
            priority_set = set(priority)
            taxonomy = [
                name
                for name in merge_names(taxonomy_classes)
                if name not in inventory_set and name not in priority_set
            ]
            reserved = inventory_set | priority_set | set(taxonomy)
            ram_open = [name for name in merge_names(ram_classes) if name not in reserved]
            base_prompt_groups = [
                ("priority", priority),
                ("taxonomy_alias", taxonomy),
                ("ram_open", ram_open),
            ]
            prompt_groups: list[tuple[str, list[str]]] = [
                ("inventory_confirmed", [class_name]) for class_name in inventory
            ]
            for group_name, classes in base_prompt_groups:
                chunk_size = max(1, int(max_classes_per_grounding_pass)) if max_classes_per_grounding_pass > 0 else len(classes)
                for start in range(0, len(classes), max(1, chunk_size)):
                    prompt_groups.append((group_name, classes[start : start + chunk_size]))
            for pass_index, (group_name, classes) in enumerate(prompt_groups):
                detections = detector.run(image=image_rgb, classes=classes)
                xyxy = getattr(detections, "xyxy", [])
                confidences = getattr(detections, "confidence", [])
                class_ids = getattr(detections, "class_id", [])
                masks = getattr(detections, "mask", None)
                for idx, (box, confidence, class_id) in enumerate(zip(xyxy, confidences, class_ids, strict=False)):
                    if class_id is None or int(class_id) < 0 or int(class_id) >= len(classes):
                        continue
                    mask = None if masks is None or idx >= len(masks) else np.asarray(masks[idx], dtype=bool)
                    crop = crop_with_optional_mask(image_rgb, np.asarray(box), mask)
                    feature = None
                    if crop.size:
                        with torch.no_grad():
                            feature_tensor = encoder.encode_image(crop)
                        feature = feature_tensor.detach().cpu().numpy().reshape(-1).astype(float).round(6).tolist()
                    attributes: dict[str, Any] = {
                        "proposal_group": group_name,
                        "grounding_classes": classes,
                        "ram_open_classes": ram_open,
                        "feature_encoder": f"siglip-{siglip_version}",
                        "feature": feature,
                    }
                    if mask is not None:
                        attributes["mask_area"] = int(mask.sum())
                        if mask_output_dir is not None:
                            mask_output_dir.mkdir(parents=True, exist_ok=True)
                            class_slug = canonical_class_name(classes[int(class_id)]).replace(" ", "_")
                            mask_name = f"{image_path.stem}_g{pass_index}_{idx:03d}_{class_slug}.png"
                            mask_path = mask_output_dir / mask_name
                            cv2.imwrite(str(mask_path), mask.astype(np.uint8) * 255)
                            attributes["mask_path"] = str(mask_path)
                    objects.append(
                        LocalObject(
                            object_id=f"{canonical_class_name(classes[int(class_id)]).replace(' ', '_')}_det",
                            class_name=classes[int(class_id)],
                            confidence=float(confidence),
                            bbox_xyxy=[float(x) for x in np.asarray(box).reshape(-1).tolist()],
                            image_path=str(image_path),
                            source=f"{group_name}_groundingdino_sam2_siglip",
                            attributes=attributes,
                        )
                    )
    finally:
        os.chdir(old_cwd)
    return suppress_duplicates(objects, nms_threshold)


def load_proposals(path: Path, nms_iou: float) -> list[LocalObject]:
    data = json.loads(path.read_text(encoding="utf-8"))
    proposals = data.get("proposals", data if isinstance(data, list) else [])
    objects: list[LocalObject] = []
    for idx, item in enumerate(proposals):
        class_name = canonical_class_name(item.get("class_name") or item.get("label") or "object")
        bbox = item.get("bbox_xyxy") or item.get("bbox") or item.get("box")
        if bbox is None:
            raise ValueError(f"proposal {idx + 1} is missing bbox_xyxy/bbox/box")
        objects.append(
            LocalObject(
                object_id=str(item.get("object_id") or f"{class_name.replace(' ', '_')}_proposal_{idx + 1}"),
                class_name=class_name,
                confidence=float(item.get("confidence", item.get("score", 0.5))),
                bbox_xyxy=[float(x) for x in bbox],
                image_path=str(item.get("image_path", "")),
                source=str(item.get("source", "proposal")),
                attributes={k: v for k, v in item.items() if k not in {"object_id", "class_name", "label", "bbox_xyxy", "bbox", "box", "confidence", "score"}},
            )
        )
    return suppress_duplicates(objects, nms_iou)


def build_relations(
    objects: list[LocalObject],
    *,
    inside_threshold: float,
    on_x_overlap_threshold: float,
    on_bottom_margin_ratio: float,
) -> list[LocalRelation]:
    relations: list[LocalRelation] = []
    for child in objects:
        best_inside: LocalRelation | None = None
        best_on: LocalRelation | None = None
        for parent in objects:
            if child.object_id == parent.object_id or child.area >= parent.area:
                continue
            parent_class = canonical_class_name(parent.class_name)
            cont = containment(child, parent)
            x_overlap = x_overlap_ratio(child, parent)
            cx, cy = child.center
            center_x_in_parent = parent.x1 <= cx <= parent.x2
            if parent_class in CONTAINER_CLASSES and cont >= inside_threshold:
                rel = LocalRelation(
                    child_id=child.object_id,
                    parent_id=parent.object_id,
                    relation="inside",
                    confidence=min(1.0, cont),
                    evidence={"containment": round(cont, 4), "parent_class": parent.class_name},
                )
                if best_inside is None or rel.confidence > best_inside.confidence:
                    best_inside = rel
            bottom_margin = max(12.0, parent.height * on_bottom_margin_ratio)
            bottom_in_support_band = parent.y1 - bottom_margin <= child.y2 <= parent.y2 + bottom_margin
            child_near_or_on_parent = child.y2 >= parent.y1 - bottom_margin and cy <= parent.y2 + bottom_margin
            if (
                parent_class in SUPPORT_CLASSES
                and center_x_in_parent
                and bottom_in_support_band
                and child_near_or_on_parent
                and x_overlap >= on_x_overlap_threshold
            ):
                conf = min(1.0, 0.45 + 0.35 * x_overlap + 0.20 * cont)
                rel = LocalRelation(
                    child_id=child.object_id,
                    parent_id=parent.object_id,
                    relation="on",
                    confidence=conf,
                    evidence={
                        "x_overlap": round(x_overlap, 4),
                        "containment": round(cont, 4),
                        "parent_class": parent.class_name,
                        "note": "2D image heuristic; verify with depth for metric precision",
                    },
                )
                if best_on is None or rel.confidence > best_on.confidence:
                    best_on = rel
        if best_inside is not None:
            relations.append(best_inside)
        elif best_on is not None:
            relations.append(best_on)
    return relations


def draw_overlay(image_path: Path, objects: list[LocalObject], relations: list[LocalRelation], output_path: Path) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except Exception:
        font = ImageFont.load_default()
    by_id = {obj.object_id: obj for obj in objects}
    palette = [
        (56, 189, 248),
        (132, 204, 22),
        (251, 191, 36),
        (244, 114, 182),
        (167, 139, 250),
        (45, 212, 191),
    ]
    for idx, obj in enumerate(objects):
        color = palette[idx % len(palette)]
        draw.rectangle(obj.bbox_xyxy, outline=color, width=3)
        label = f"{obj.object_id} {obj.confidence:.2f}"
        draw.rectangle([obj.x1, max(0, obj.y1 - 20), obj.x1 + max(80, len(label) * 8), obj.y1], fill=(0, 0, 0))
        draw.text((obj.x1 + 3, max(0, obj.y1 - 18)), label, fill=color, font=font)
    for rel in relations:
        child = by_id.get(rel.child_id)
        parent = by_id.get(rel.parent_id)
        if child is None or parent is None:
            continue
        draw.line([child.center, parent.center], fill=(255, 255, 0), width=3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def write_html(image_path: Path, objects: list[LocalObject], relations: list[LocalRelation], output_path: Path) -> None:
    rel_items = "\n".join(
        f"<li><b>{rel.child_id}</b> --{rel.relation}/{rel.confidence:.2f}--&gt; <b>{rel.parent_id}</b> "
        f"<code>{json.dumps(rel.evidence, ensure_ascii=False)}</code></li>"
        for rel in relations
    )
    obj_items = "\n".join(
        f"<li><b>{obj.object_id}</b>: {obj.class_name}, conf={obj.confidence:.3f}, bbox={obj.bbox_xyxy} "
        f"<code>{json.dumps(obj.attributes.get('mllm_verification', {}), ensure_ascii=False)}</code></li>"
        for obj in objects
    )
    html = f"""<!doctype html>
<html>
<head><meta charset="utf-8"><title>Local Image Relation Graph</title></head>
<body style="font-family: sans-serif; margin: 24px;">
  <h2>Local Image Relation Graph</h2>
  <img src="{image_path.name}" style="max-width: 100%; border: 1px solid #ccc;">
  <h3>Relations</h3>
  <ul>{rel_items or "<li>No relations inferred.</li>"}</ul>
  <h3>Objects</h3>
  <ul>{obj_items}</ul>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", action="append", default=[], help="Input RGB image. Can be repeated.")
    parser.add_argument("--image-dir", default="", help="Optional directory with jpg/png images.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--backend",
        default="owl",
        choices=["owl", "grounded_sam2", "ram_grounded_sam2", "qwen_grounded_sam2", "proposals"],
    )
    parser.add_argument("--proposals-json", default="")
    parser.add_argument("--classes", default="", help="Text file with one class per line.")
    parser.add_argument("--class-names", default="", help="Comma-separated classes.")
    parser.add_argument("--taxonomy", default="", help="Optional YAML taxonomy for alias-to-detector-label normalization.")
    parser.add_argument("--target-support-class", default="", help="Expected support/container class used to reject background detections.")
    parser.add_argument(
        "--target-support-object-id",
        default="",
        help=(
            "Authoritative reviewed-map ID of the currently inspected support. "
            "Applied only to the selected support anchor."
        ),
    )
    parser.add_argument(
        "--allowed-parent-reclassification-classes",
        default="",
        help=(
            "Frozen scene ontology allowed for an independent full-image VLM "
            "to correct the requested parent fixture class."
        ),
    )
    parser.add_argument(
        "--target-support-bbox-xyxy",
        default="",
        help="Optional projected target bbox used to select one support anchor when multiple same-class fixtures are visible.",
    )
    parser.add_argument(
        "--target-support-center-uv",
        default="",
        help="Optional projected target center (u,v); center containment disambiguates same-class anchors before IoU.",
    )
    parser.add_argument("--target-support-horizontal-margin-ratio", type=float, default=0.01)
    parser.add_argument("--require-target-support-anchor", action="store_true")
    parser.add_argument(
        "--allow-sensor-projected-support-vlm-fallback",
        action="store_true",
    )
    parser.add_argument(
        "--target-support-context-json",
        default="",
        help=(
            "Optional JSON with alternate RGB views for one parent-fixture "
            "VLM decision. Pose-varied views must be explicitly marked "
            "semantic_context_only=true and geometry_fusion_allowed=false."
        ),
    )
    parser.add_argument("--target-support-min-projected-iou", type=float, default=0.10)
    parser.add_argument("--target-support-top-margin-ratio", type=float, default=0.10)
    parser.add_argument("--target-support-min-horizontal-containment", type=float, default=0.65)
    parser.add_argument("--inventory-support-upward-ratio", type=float, default=0.35)
    parser.add_argument("--inventory-support-horizontal-margin-ratio", type=float, default=0.02)
    parser.add_argument("--cross-class-nms-iou", type=float, default=0.85)
    parser.add_argument("--owl-model", default="google/owlv2-base-patch16-ensemble")
    parser.add_argument("--threshold", type=float, default=0.12)
    parser.add_argument("--dovsg-root", default="/opt/dream-workspace/dovsg/DovSG")
    parser.add_argument("--box-threshold", type=float, default=0.30)
    parser.add_argument("--text-threshold", type=float, default=0.30)
    parser.add_argument("--ram-checkpoint", default="checkpoints/recognize_anything/ram_swin_large_14m.pth")
    parser.add_argument("--ram-bert", default="bert-base-uncased")
    parser.add_argument("--siglip-version", default="base", choices=["base", "so400m"])
    parser.add_argument("--max-ram-classes", type=int, default=80)
    parser.add_argument(
        "--grounding-max-classes-per-pass",
        type=int,
        default=0,
        help="Split long GroundingDINO class lists into smaller passes; 0 disables chunking.",
    )
    parser.add_argument("--use-mllm-inventory", action="store_true", help="Use a whole-image vision model pass to add grounding labels before detection.")
    parser.add_argument("--mllm-inventory-model", default="", help="Optional model for whole-image inventory; defaults to --mllm-model.")
    parser.add_argument("--mllm-inventory-max-extra-classes", type=int, default=12)
    parser.add_argument("--mllm-inventory-review-passes", type=int, default=0)
    parser.add_argument("--use-mllm-verify", action="store_true")
    parser.add_argument("--mllm-provider", default="deepseek", choices=["deepseek", "openai", "qwen"])
    parser.add_argument("--mllm-model", default="deepseek-v4-pro")
    parser.add_argument("--mllm-api-key", default="")
    parser.add_argument("--mllm-base-url", default="")
    parser.add_argument("--mllm-timeout-sec", type=int, default=90)
    parser.add_argument("--mllm-confidence-threshold", type=float, default=0.55)
    parser.add_argument("--mllm-max-objects", type=int, default=0)
    parser.add_argument("--mllm-crop-padding", type=int, default=32)
    parser.add_argument("--mllm-drop-rejected", action="store_true")
    parser.add_argument("--mllm-drop-unverified", action="store_true")
    parser.add_argument("--mllm-accept-corrections", action="store_true")
    parser.add_argument("--mllm-correction-confidence-threshold", type=float, default=0.60)
    parser.add_argument("--mllm-verify-ambiguous-only", action="store_true")
    parser.add_argument("--mllm-ambiguity-detector-confidence", type=float, default=0.20)
    parser.add_argument("--mllm-ambiguity-competitor-ratio", type=float, default=0.80)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--nms-iou", type=float, default=0.70)
    parser.add_argument("--local-min-confidence", type=float, default=0.0, help="Drop local detections below this detector confidence before relation building.")
    parser.add_argument("--local-min-box-area-ratio", type=float, default=0.0, help="Drop boxes smaller than this fraction of the image area.")
    parser.add_argument("--local-max-box-area-ratio", type=float, default=0.0, help="Drop boxes larger than this fraction of the image area. 0 disables.")
    parser.add_argument("--local-drop-classes", default="", help="Comma-separated classes to remove from the local fine-grained graph.")
    parser.add_argument("--local-keep-classes", default="", help="If set, keep only these comma-separated classes.")
    parser.add_argument(
        "--focus-roi",
        default="",
        help="Optional local focus ROI x1,y1,x2,y2. Values in [0,1] are treated as image ratios.",
    )
    parser.add_argument("--require-center-in-focus-roi", action="store_true")
    parser.add_argument("--focus-min-overlap-ratio", type=float, default=0.0)
    parser.add_argument("--inside-threshold", type=float, default=0.72)
    parser.add_argument("--on-x-overlap-threshold", type=float, default=0.25)
    parser.add_argument("--on-bottom-margin-ratio", type=float, default=0.18)
    return parser.parse_args()


def collect_images(args: argparse.Namespace) -> list[Path]:
    images = [Path(item).expanduser().resolve() for item in args.image]
    if args.image_dir:
        image_dir = Path(args.image_dir).expanduser().resolve()
        for pattern in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            images.extend(sorted(image_dir.glob(pattern)))
    images = [path for path in images if path.exists()]
    if not images and args.backend != "proposals":
        raise FileNotFoundError("No input image found. Use --image or --image-dir.")
    return images


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = collect_images(args)
    class_aliases = load_taxonomy_aliases(args.taxonomy)
    taxonomy_prompts, taxonomy_categories = load_taxonomy_detection_metadata(args.taxonomy)
    file_classes = load_name_list(args.classes) if args.classes else []
    fixed_classes = normalize_class_names(merge_names(file_classes, split_names(args.class_names)), class_aliases)
    target_support_classes = parse_name_set(args.target_support_class)
    target_support_context_views: list[dict[str, Any]] = []
    if args.target_support_context_json:
        context_payload = json.loads(
            Path(args.target_support_context_json)
            .expanduser()
            .resolve()
            .read_text(encoding="utf-8")
        )
        raw_context_views = (
            (
                context_payload.get("views")
                or context_payload.get("camera_sweep_contexts")
            )
            if isinstance(context_payload, dict)
            else []
        )
        if isinstance(raw_context_views, list):
            target_support_context_views = [
                dict(item)
                for item in raw_context_views[:2]
                if isinstance(item, dict)
                and not bool(item.get("ground_truth_used"))
                and (
                    bool(item.get("fixed_base_position", False))
                    or (
                        bool(item.get("semantic_context_only"))
                        and item.get("geometry_fusion_allowed") is False
                        and item.get("depth_backprojection_allowed") is False
                    )
                )
            ]
    support_objects: list[LocalObject] = []
    support_roi_reports: list[dict[str, Any]] = []
    support_selection_report: dict[str, Any] = {"enabled": False}
    target_support_mllm_reports: list[dict[str, Any]] = []
    target_support_verification: dict[str, Any] = {
        "enabled": False,
        "required": False,
        "passed": None,
        "status": "not_applicable",
    }
    inventory_image_paths = image_paths
    if args.backend == "qwen_grounded_sam2":
        if not args.use_mllm_inventory:
            raise ValueError("qwen_grounded_sam2 requires --use-mllm-inventory.")
        requested_support_classes = sorted(target_support_classes or {"table"})
        support_classes = target_support_detection_prompts(requested_support_classes)
        support_objects = detect_with_grounded_sam2(
            image_paths=image_paths,
            class_names=support_classes,
            dovsg_root=Path(args.dovsg_root),
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            nms_threshold=args.nms_iou,
            device=args.device,
            mask_output_dir=output_dir / "sam2_masks",
        )
        for obj in support_objects:
            obj.attributes["detector_prompt_class_name"] = canonical_class_name(
                obj.class_name
            )
            if len(requested_support_classes) == 1:
                obj.class_name = requested_support_classes[0]
            obj.attributes["proposal_group"] = "support_anchor"
        expected_support_bbox = parse_bbox_xyxy(args.target_support_bbox_xyxy)
        expected_support_center = parse_point_uv(args.target_support_center_uv)
        if support_objects:
            if expected_support_center is not None:
                selection_method = (
                    "projected_target_center_containment_then_distance_iou_confidence_area"
                )
            elif expected_support_bbox is not None:
                selection_method = "projected_target_bbox_iou"
            else:
                selection_method = "highest_confidence_area_fallback"
            selected_support = max(
                support_objects,
                key=lambda obj: target_support_anchor_rank(
                    obj,
                    expected_support_bbox,
                    expected_support_center,
                ),
            )
            rejected_supports = [obj for obj in support_objects if obj is not selected_support]
            support_objects = [selected_support]
            detected_support_object_id = selected_support.object_id
            if str(args.target_support_object_id).strip():
                selected_support.object_id = str(
                    args.target_support_object_id
                ).strip()
                selected_support.attributes[
                    "detector_generated_object_id"
                ] = detected_support_object_id
                selected_support.attributes[
                    "reviewed_target_object_id"
                ] = selected_support.object_id
            selected_metrics = target_support_anchor_metrics(
                selected_support,
                expected_support_bbox,
                expected_support_center,
            )
            support_selection_report = {
                "enabled": True,
                "method": selection_method,
                "expected_bbox_xyxy": expected_support_bbox,
                "expected_center_uv": expected_support_center,
                "ranking_policy": (
                    [
                        "target_center_inside_bbox",
                        "minimum_target_center_distance_to_bbox_px",
                        "projected_bbox_iou",
                        "confidence",
                        "area",
                    ]
                    if expected_support_center is not None
                    else ["projected_bbox_iou", "confidence", "area"]
                ),
                "selected_object_id": selected_support.object_id,
                "detector_generated_selected_object_id": detected_support_object_id,
                "selected_bbox_xyxy": selected_support.bbox_xyxy,
                "selected_iou": selected_metrics["projected_bbox_iou"],
                "selected_target_center_inside_bbox": selected_metrics[
                    "target_center_inside_bbox"
                ],
                "selected_target_center_distance_to_bbox_px": selected_metrics[
                    "target_center_distance_to_bbox_px"
                ],
                "selected_rank_metrics": selected_metrics,
                "rejected_anchor_count": len(rejected_supports),
                "rejected_anchors": [
                    {
                        "object_id": obj.object_id,
                        "bbox_xyxy": obj.bbox_xyxy,
                        "confidence": obj.confidence,
                        "rank_metrics": target_support_anchor_metrics(
                            obj,
                            expected_support_bbox,
                            expected_support_center,
                        ),
                    }
                    for obj in rejected_supports
                ],
            }
        else:
            support_selection_report = {
                "enabled": True,
                "method": "no_support_detected",
                "expected_bbox_xyxy": expected_support_bbox,
                "expected_center_uv": expected_support_center,
            }
        selected_iou = support_selection_report.get("selected_iou")
        support_contract_passed = bool(support_objects) and (
            expected_support_bbox is None
            or (selected_iou is not None and float(selected_iou) >= float(args.target_support_min_projected_iou))
        )
        detector_support_contract_passed = support_contract_passed
        fallback_eligible = bool(
            args.allow_sensor_projected_support_vlm_fallback
            and not support_contract_passed
            and expected_support_bbox is not None
            and len(requested_support_classes) == 1
            and bool(image_paths)
        )
        if fallback_eligible:
            rejected_detector_anchors = [
                {
                    "object_id": obj.object_id,
                    "bbox_xyxy": obj.bbox_xyxy,
                    "confidence": obj.confidence,
                }
                for obj in support_objects
            ]
            fallback_class = requested_support_classes[0]
            support_objects = [
                LocalObject(
                    object_id="sensor_projected_support_1",
                    class_name=fallback_class,
                    confidence=0.0,
                    bbox_xyxy=[
                        float(value) for value in expected_support_bbox
                    ],
                    image_path=str(image_paths[0]),
                    source="online_sensor_projected_active_capture",
                    attributes={
                        "proposal_group": "support_anchor",
                        "support_anchor_localization_source": (
                            "sensor_projected_vlm_fallback"
                        ),
                        "detector_anchor_missing_or_misaligned": True,
                        "requires_independent_vlm_confirmation": True,
                        "ground_truth_used": False,
                    },
                )
            ]
            support_contract_passed = True
            support_selection_report.update(
                {
                    "method": (
                        "sensor_projected_footprint_pending_independent_vlm"
                    ),
                    "fallback_applied": True,
                    "fallback_reason": (
                        "support_localizer_missing_or_below_projected_iou"
                    ),
                    "detector_contract_passed": False,
                    "rejected_detector_anchors": rejected_detector_anchors,
                    "selected_object_id": support_objects[0].object_id,
                    "selected_bbox_xyxy": support_objects[0].bbox_xyxy,
                    "ground_truth_used": False,
                }
            )
        else:
            support_selection_report["fallback_applied"] = False
            support_selection_report["detector_contract_passed"] = bool(
                detector_support_contract_passed
            )
        support_selection_report["contract_passed"] = support_contract_passed
        support_selection_report["min_projected_iou"] = float(args.target_support_min_projected_iou)
        (output_dir / "target_support_anchor_selection.json").write_text(
            json.dumps(support_selection_report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if args.require_target_support_anchor and not support_contract_passed:
            raise RuntimeError(
                "target support anchor was not detected at the projected fixture location; "
                "request another viewpoint instead of inventorying an unrelated image region"
            )
        # GroundingDINO/SAM2 localizes the requested hypothesis, but it does not
        # independently establish the parent fixture's semantic class.  Verify
        # the selected parent in its own VLM call before the small-object
        # inventory.  Otherwise a false bed/desk proposal can be marked complete
        # merely because an unrelated inventory call happened to succeed.
        target_support_verification_required = bool(
            target_support_classes and support_objects
        )
        target_support_verification = {
            "enabled": target_support_verification_required,
            "required": target_support_verification_required,
            "passed": None,
            "status": (
                "pending" if target_support_verification_required else "not_applicable"
            ),
            "report_path": str(output_dir / "target_support_mllm_verification.json"),
            "evidence_source": "independent_target_support_crop_and_full_image_mllm",
            "small_object_inventory_is_not_parent_confirmation": True,
        }
        if target_support_verification_required:
            support_verification_report = verify_target_support_anchor_with_mllm(
                support_objects[0],
                provider=args.mllm_provider,
                model=args.mllm_model,
                api_key=args.mllm_api_key,
                base_url=args.mllm_base_url,
                timeout_sec=args.mllm_timeout_sec,
                confidence_threshold=args.mllm_confidence_threshold,
                crop_padding=args.mllm_crop_padding,
                output_dir=output_dir,
                class_aliases=class_aliases,
                verification_bbox_xyxy=expected_support_bbox,
                allowed_reclassification_classes=parse_name_set(
                    args.allowed_parent_reclassification_classes
                ),
                context_views=target_support_context_views,
            )
            target_support_mllm_reports.append(support_verification_report)
            target_support_verification.update(
                {
                    key: value
                    for key, value in support_verification_report.items()
                    if key != "raw_response"
                }
            )
            support_selection_report["mllm_verification"] = {
                key: value
                for key, value in support_verification_report.items()
                if key != "raw_response"
            }
            (output_dir / "target_support_anchor_selection.json").write_text(
                json.dumps(support_selection_report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            if support_verification_report.get(
                "authoritative_reclassification"
            ) is True:
                resolved_label = canonical_class_name(
                    support_verification_report.get("resolved_label") or ""
                )
                if resolved_label:
                    support_objects[0].class_name = resolved_label
                    target_support_classes = {resolved_label}
                    support_selection_report["authoritative_reclassification"] = {
                        "applied": True,
                        "previous_class_name": support_verification_report.get(
                            "requested_label"
                        ),
                        "resolved_class_name": resolved_label,
                        "evidence_source": support_verification_report.get(
                            "evidence_source"
                        ),
                        "ground_truth_used": False,
                    }
                    (output_dir / "target_support_anchor_selection.json").write_text(
                        json.dumps(
                            support_selection_report,
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
            if support_verification_report.get("passed") is not True:
                identified = str(
                    support_verification_report.get("identified_label") or "unknown"
                )
                raise RuntimeError(
                    "target support parent class failed independent VLM verification: "
                    f"requested={support_objects[0].class_name!r}, "
                    f"identified={identified!r}, "
                    f"status={support_verification_report.get('status')!r}; "
                    "the active inspection remains failed and must not be marked completed"
                )
        inventory_support_geometry: dict[str, Any] = {
            "applied": False,
            "reason": "target_support_not_available",
            "ground_truth_used": False,
        }
        if support_objects:
            support_objects[0], inventory_support_geometry = (
                projected_support_inventory_geometry(
                    support_objects[0],
                    expected_support_bbox,
                    expected_support_center,
                )
            )
        support_selection_report["inventory_support_geometry"] = (
            inventory_support_geometry
        )
        (output_dir / "target_support_anchor_selection.json").write_text(
            json.dumps(support_selection_report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        inventory_image_paths, support_roi_reports = create_support_inventory_rois(
            image_paths,
            support_objects,
            output_dir,
            upward_ratio=args.inventory_support_upward_ratio,
            horizontal_margin_ratio=args.inventory_support_horizontal_margin_ratio,
        )
        (output_dir / "support_inventory_roi_report.json").write_text(
            json.dumps({"reports": support_roi_reports}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    inventory_classes: list[str] = []
    inventory_reports: list[dict[str, Any]] = []
    if args.use_mllm_inventory:
        inventory_classes, inventory_reports = inventory_images_with_mllm(
            inventory_image_paths,
            preferred_classes=fixed_classes,
            class_aliases=class_aliases,
            provider=args.mllm_provider,
            model=args.mllm_inventory_model or args.mllm_model,
            api_key=args.mllm_api_key,
            base_url=args.mllm_base_url,
            timeout_sec=args.mllm_timeout_sec,
            max_extra_classes=args.mllm_inventory_max_extra_classes,
            review_passes=args.mllm_inventory_review_passes,
        )
        (output_dir / "mllm_full_image_inventory.json").write_text(
            json.dumps({"reports": inventory_reports}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    inventory_grounding_classes = expand_inventory_grounding_classes(inventory_classes, class_aliases)
    inventory_metadata = build_inventory_metadata(inventory_reports)
    qwen_grounding_specs = inventory_grounding_specs(inventory_metadata, class_aliases)
    grounding_threshold_overrides = load_taxonomy_grounding_threshold_overrides(
        args.taxonomy
    )
    local_min_confidence_overrides = (
        load_taxonomy_local_min_confidence_overrides(args.taxonomy)
    )
    qwen_grounding_specs = apply_grounding_threshold_overrides(
        qwen_grounding_specs,
        grounding_threshold_overrides,
    )
    inventory_miss_fallback_specs = (
        load_taxonomy_inventory_miss_fallback_specs(
            args.taxonomy,
            fixed_classes=fixed_classes,
            inventory_classes=inventory_classes,
            default_box_threshold=args.box_threshold,
            default_text_threshold=args.text_threshold,
        )
        if args.backend == "qwen_grounded_sam2"
        else []
    )
    qwen_detector_specs = qwen_grounding_specs + inventory_miss_fallback_specs
    class_names = merge_names(fixed_classes, taxonomy_prompts, inventory_classes, sorted(target_support_classes))
    class_merge = {
        "taxonomy_path": str(Path(args.taxonomy).expanduser().resolve()) if args.taxonomy else "",
        "fixed_sop_classes": fixed_classes,
        "mllm_inventory_classes": inventory_classes,
        "mllm_inventory_grounding_classes": inventory_grounding_classes,
        "qwen_grounding_specs": qwen_grounding_specs,
        "taxonomy_grounding_threshold_overrides": grounding_threshold_overrides,
        "taxonomy_local_min_confidence_overrides": local_min_confidence_overrides,
        "inventory_miss_fallback_specs": inventory_miss_fallback_specs,
        "qwen_detector_specs": qwen_detector_specs,
        "taxonomy_detector_prompts": taxonomy_prompts,
        "grounding_seed_classes": class_names,
        "ram_labels_added_inside_backend": args.backend == "ram_grounded_sam2",
    }
    (output_dir / "detector_class_merge.json").write_text(
        json.dumps(class_merge, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if args.backend in {"owl", "grounded_sam2"} and not class_names:
        raise ValueError(f"{args.backend} backend needs --classes or --class-names.")

    if args.backend == "owl":
        objects = detect_with_owl(
            image_paths=image_paths,
            class_names=class_names,
            model_name=args.owl_model,
            threshold=args.threshold,
            device=args.device,
            nms_iou=args.nms_iou,
        )
    elif args.backend == "grounded_sam2":
        objects = detect_with_grounded_sam2(
            image_paths=image_paths,
            class_names=class_names,
            dovsg_root=Path(args.dovsg_root),
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            nms_threshold=args.nms_iou,
            device=args.device,
            mask_output_dir=output_dir / "sam2_masks",
        )
    elif args.backend == "ram_grounded_sam2":
        objects = detect_with_ram_grounded_sam2(
            image_paths=image_paths,
            priority_classes=merge_names(fixed_classes, sorted(target_support_classes)),
            inventory_classes=inventory_grounding_classes,
            taxonomy_classes=taxonomy_prompts,
            dovsg_root=Path(args.dovsg_root),
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            nms_threshold=args.nms_iou,
            device=args.device,
            ram_checkpoint=args.ram_checkpoint,
            ram_bert=args.ram_bert,
            siglip_version=args.siglip_version,
            max_ram_classes=args.max_ram_classes,
            max_classes_per_grounding_pass=args.grounding_max_classes_per_pass,
            class_aliases=class_aliases,
            mask_output_dir=output_dir / "sam2_masks",
        )
    elif args.backend == "qwen_grounded_sam2":
        fine_objects = detect_qwen_inventory_with_grounded_sam2(
            image_paths=image_paths,
            specs=qwen_detector_specs,
            dovsg_root=Path(args.dovsg_root),
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            nms_threshold=args.nms_iou,
            device=args.device,
            mask_output_dir=output_dir / "sam2_masks",
        )
        objects = support_objects + fine_objects
    else:
        if not args.proposals_json:
            raise ValueError("--backend proposals needs --proposals-json.")
        objects = load_proposals(Path(args.proposals_json).expanduser().resolve(), args.nms_iou)
        if not image_paths:
            image_paths = sorted({Path(obj.image_path).expanduser().resolve() for obj in objects if obj.image_path})

    localized_inventory_counts: dict[str, int] = {}
    for obj in objects:
        if obj.attributes.get("proposal_group") == "inventory_confirmed":
            label = canonical_class_name(obj.class_name)
            localized_inventory_counts[label] = localized_inventory_counts.get(label, 0) + 1
    inventory_localization_report = {
        "items": [
            {
                "class_name": label,
                "expected_count": int(details.get("expected_count", 1)),
                "raw_localized_count": int(localized_inventory_counts.get(label, 0)),
                "status": "localized" if localized_inventory_counts.get(label, 0) > 0 else "inventory_only",
                "inventory_confidence": float(details.get("confidence", 0.0)),
                "locations": list(details.get("locations") or []),
                "preferred_vocabulary": bool(details.get("preferred_vocabulary", False)),
                "raw_preferred_vocabulary": bool(
                    details.get("raw_preferred_vocabulary", False)
                ),
                "raw_labels": list(details.get("raw_labels") or []),
                "controlled_vocabulary_candidates": list(
                    details.get("controlled_vocabulary_candidates") or []
                ),
                "vocabulary_grounding_reasons": list(
                    details.get("vocabulary_grounding_reasons") or []
                ),
                "requires_vocabulary_verification": bool(
                    details.get("requires_vocabulary_verification", False)
                ),
            }
            for label, details in inventory_metadata.items()
        ],
    }
    inventory_localization_report["inventory_only_classes"] = [
        item["class_name"] for item in inventory_localization_report["items"] if item["status"] == "inventory_only"
    ]
    (output_dir / "inventory_localization_report.json").write_text(
        json.dumps(inventory_localization_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    recognition_stages: dict[str, Any] = {
        "inventory": {
            "classes": inventory_classes,
            "expanded_grounding_classes": inventory_grounding_classes,
            "grounding_spec_count": len(qwen_grounding_specs),
            "api_pass_count": len(inventory_reports),
            "support_roi_reports": support_roi_reports,
            "localization_report_path": str(output_dir / "inventory_localization_report.json"),
            "inventory_only_classes": inventory_localization_report["inventory_only_classes"],
        },
        "inventory_miss_fallback": {
            "enabled": bool(inventory_miss_fallback_specs),
            "specs": inventory_miss_fallback_specs,
            "raw_candidates": summarize_object_stage(
                [
                    obj
                    for obj in objects
                    if obj.attributes.get("proposal_group")
                    == "sop_inventory_miss_fallback"
                ]
            ),
            "verification_policy": "support_geometry_then_required_crop_mllm",
        },
        "detector_raw": summarize_object_stage(objects),
    }

    for obj in objects:
        taxonomy_category = taxonomy_categories.get(canonical_class_name(obj.class_name))
        if taxonomy_category:
            obj.attributes["taxonomy_category"] = taxonomy_category

    objects, cross_class_dropped = suppress_cross_class_duplicates(objects, args.cross_class_nms_iou)
    recognition_stages["after_cross_class_nms"] = summarize_object_stage(objects)
    (output_dir / "cross_class_nms_report.json").write_text(
        json.dumps(
            {
                "iou_threshold": args.cross_class_nms_iou,
                "kept_count": len(objects),
                "dropped_count": len(cross_class_dropped),
                "dropped": cross_class_dropped,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    objects, target_support_report = filter_objects_to_target_support(
        objects,
        target_classes=target_support_classes,
        horizontal_margin_ratio=args.target_support_horizontal_margin_ratio,
        top_margin_ratio=args.target_support_top_margin_ratio,
        min_horizontal_containment=args.target_support_min_horizontal_containment,
    )
    target_support_report["anchor_selection"] = support_selection_report
    target_support_report["target_support_verification"] = {
        **target_support_verification,
        "small_object_inventory_is_not_parent_confirmation": True,
    }
    recognition_stages["after_target_support_filter"] = summarize_object_stage(objects)
    (output_dir / "target_support_filter_report.json").write_text(
        json.dumps(target_support_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    objects, target_support_self_alias_report = filter_target_support_self_aliases(
        objects,
        target_classes=target_support_classes,
        class_aliases=class_aliases,
    )
    recognition_stages["after_target_support_self_alias_filter"] = summarize_object_stage(
        objects
    )
    (output_dir / "target_support_self_alias_filter_report.json").write_text(
        json.dumps(
            target_support_self_alias_report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    objects, filter_report = filter_objects(
        objects,
        image_paths=image_paths,
        min_confidence=args.local_min_confidence,
        class_min_confidence_overrides=local_min_confidence_overrides,
        min_box_area_ratio=args.local_min_box_area_ratio,
        max_box_area_ratio=args.local_max_box_area_ratio,
        drop_classes=parse_name_set(args.local_drop_classes),
        keep_classes=parse_name_set(args.local_keep_classes),
        focus_roi=args.focus_roi,
        require_center_in_focus_roi=args.require_center_in_focus_roi,
        focus_min_overlap_ratio=args.focus_min_overlap_ratio,
    )
    recognition_stages["after_local_filter"] = summarize_object_stage(objects)
    (output_dir / "local_object_filter_report.json").write_text(
        json.dumps(filter_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    ambiguity_report: dict[str, Any] = {"enabled": False}
    if args.backend == "qwen_grounded_sam2":
        ambiguity_report = {
            "enabled": True,
            **mark_qwen_first_ambiguities(
                objects,
                low_detector_confidence=args.mllm_ambiguity_detector_confidence,
                competing_hypothesis_ratio=args.mllm_ambiguity_competitor_ratio,
            ),
        }
        (output_dir / "mllm_ambiguity_report.json").write_text(
            json.dumps(ambiguity_report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    mllm_report: list[dict[str, Any]] = []
    mllm_config: dict[str, Any] | None = None
    if args.use_mllm_verify:
        # Parent support anchors have a separate mandatory semantic contract
        # above.  They must never enter the ambiguous-only shortcut, whose
        # ``accepted_qwen_inventory`` status is valid only for localized fine
        # objects and is not parent-class evidence.
        support_anchors_before_fine_verify = [
            obj
            for obj in objects
            if obj.attributes.get("proposal_group") == "support_anchor"
        ]
        fine_objects_before_verify = [
            obj
            for obj in objects
            if obj.attributes.get("proposal_group") != "support_anchor"
        ]
        verified_fine_objects, mllm_report = verify_objects_with_mllm(
            fine_objects_before_verify,
            provider=args.mllm_provider,
            model=args.mllm_model,
            api_key=args.mllm_api_key,
            base_url=args.mllm_base_url,
            timeout_sec=args.mllm_timeout_sec,
            confidence_threshold=args.mllm_confidence_threshold,
            keep_unverified=not args.mllm_drop_unverified,
            drop_rejected=args.mllm_drop_rejected,
            max_objects=args.mllm_max_objects,
            crop_padding=args.mllm_crop_padding,
            output_dir=output_dir,
            class_aliases=class_aliases,
            accept_corrections=args.mllm_accept_corrections,
            correction_confidence_threshold=args.mllm_correction_confidence_threshold,
            allowed_correction_classes=set(fixed_classes),
            preferred_classes=fixed_classes,
            ambiguous_only=args.mllm_verify_ambiguous_only,
        )
        objects = support_anchors_before_fine_verify + verified_fine_objects
        connection = mllm_connection_summary(args.mllm_provider, args.mllm_api_key, args.mllm_base_url)
        mllm_config = {
            "provider": args.mllm_provider,
            "model": args.mllm_model,
            **connection,
            "confidence_threshold": args.mllm_confidence_threshold,
            "max_objects": args.mllm_max_objects,
            "keep_unverified": not args.mllm_drop_unverified,
            "drop_rejected": args.mllm_drop_rejected,
            "accept_corrections": args.mllm_accept_corrections,
            "correction_confidence_threshold": args.mllm_correction_confidence_threshold,
            "ambiguous_only": bool(args.mllm_verify_ambiguous_only),
            "ambiguity_report_path": str(output_dir / "mllm_ambiguity_report.json") if ambiguity_report.get("enabled") else "",
            "verification_scope": "fine_objects_only",
            "support_anchor_count_excluded": len(support_anchors_before_fine_verify),
            "support_anchor_verification_report_path": str(
                output_dir / "target_support_mllm_verification.json"
            ) if target_support_verification.get("enabled") else "",
        }
        (output_dir / "mllm_local_object_verification.json").write_text(
            json.dumps(
                {
                    "config": mllm_config,
                    "reports": mllm_report,
                    "support_anchors_excluded": True,
                    "note": (
                        "Parent fixtures are verified independently in "
                        "target_support_mllm_verification.json."
                    ),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    recognition_stages["final_after_mllm"] = summarize_object_stage(objects)
    (output_dir / "recognition_stage_report.json").write_text(
        json.dumps(recognition_stages, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    mllm_api_usage = aggregate_api_usage(
        target_support_mllm_reports + inventory_reports + mllm_report
    )
    (output_dir / "mllm_api_usage_summary.json").write_text(
        json.dumps(mllm_api_usage, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    for obj in objects:
        taxonomy_category = taxonomy_categories.get(canonical_class_name(obj.class_name))
        if taxonomy_category:
            obj.attributes["taxonomy_category"] = taxonomy_category

    # Support anchors define the ROI and association gate. They are not new
    # fine-grained children and must never be merged as bed -> bed/table -> table.
    support_anchors = [
        obj for obj in objects if obj.attributes.get("proposal_group") == "support_anchor"
    ]
    graph_objects = [
        obj for obj in objects if obj.attributes.get("proposal_group") != "support_anchor"
    ]
    recognition_stages["final_graph_objects_without_support_anchor"] = summarize_object_stage(
        graph_objects
    )
    (output_dir / "recognition_stage_report.json").write_text(
        json.dumps(recognition_stages, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    relations = build_relations(
        graph_objects,
        inside_threshold=args.inside_threshold,
        on_x_overlap_threshold=args.on_x_overlap_threshold,
        on_bottom_margin_ratio=args.on_bottom_margin_ratio,
    )

    graph = {
        "backend": args.backend,
        "images": [str(path) for path in image_paths],
        "object_count": len(graph_objects),
        "relation_count": len(relations),
        "objects": [obj.to_dict() for obj in graph_objects],
        "relations": [rel.to_dict() for rel in relations],
        "filtering": {
            "report_path": str(output_dir / "local_object_filter_report.json"),
            **filter_report,
        },
        "class_merge": {
            **class_merge,
            "report_path": str(output_dir / "detector_class_merge.json"),
        },
        "target_support_filtering": {
            **target_support_report,
            "anchor_selection": support_selection_report,
            "support_anchor_count": len(support_anchors),
            "support_anchors_excluded_from_local_graph": True,
            "report_path": str(output_dir / "target_support_filter_report.json"),
        },
        "target_support_verification": {
            **target_support_verification,
            "report_path": (
                str(output_dir / "target_support_mllm_verification.json")
                if target_support_verification.get("enabled")
                else ""
            ),
            "completion_gate": bool(target_support_verification.get("required")),
            "small_object_inventory_is_not_parent_confirmation": True,
        },
        "cross_class_nms": {
            "iou_threshold": args.cross_class_nms_iou,
            "dropped_count": len(cross_class_dropped),
            "report_path": str(output_dir / "cross_class_nms_report.json"),
        },
        "mllm_inventory": {
            "enabled": bool(args.use_mllm_inventory),
            "provider": args.mllm_provider if args.use_mllm_inventory else "",
            "model": (args.mllm_inventory_model or args.mllm_model) if args.use_mllm_inventory else "",
            "report_path": str(output_dir / "mllm_full_image_inventory.json") if args.use_mllm_inventory else "",
            "reported_image_count": len(inventory_reports),
        },
        "mllm_verification": {
            "enabled": bool(args.use_mllm_verify),
            "config": mllm_config,
            "report_path": str(output_dir / "mllm_local_object_verification.json") if args.use_mllm_verify else "",
            "checked_count": len(mllm_report),
        },
        "mllm_api_usage": {
            **mllm_api_usage,
            "report_path": str(output_dir / "mllm_api_usage_summary.json"),
        },
        "recognition_stage_audit": {
            "report_path": str(output_dir / "recognition_stage_report.json"),
            "stages": recognition_stages,
        },
        "qwen_first_semantics": {
            "enabled": args.backend == "qwen_grounded_sam2",
            "support_roi_report_path": str(output_dir / "support_inventory_roi_report.json") if support_roi_reports else "",
            "ambiguity": ambiguity_report,
            "inventory_localization_report_path": str(output_dir / "inventory_localization_report.json"),
            "inventory_only_classes": inventory_localization_report["inventory_only_classes"],
        },
        "notes": [
            "This is a local 2D relation graph for proposal validation.",
            "Use depth/camera pose to convert boxes/masks into metric 3D objects before merging into DREAM global map.",
        ],
    }
    (output_dir / "local_scene_graph.json").write_text(
        json.dumps(graph, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if image_paths:
        main_image = image_paths[0]
        overlay_path = output_dir / "local_scene_graph_overlay.png"
        write_html(overlay_path, objects, relations, output_dir / "local_scene_graph.html")
        draw_overlay(main_image, objects, relations, overlay_path)
    print(json.dumps({"output_dir": str(output_dir), "object_count": len(objects), "relation_count": len(relations)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
