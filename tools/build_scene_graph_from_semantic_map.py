#!/usr/bin/env python3
"""Build a DOVSG-style relation tree from a DREAM semantic_map.pkl."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.scene_graph.instance_extractor import (  # noqa: E402
    ObjectExtractionConfig,
    canonical_class_name,
    load_name_list,
    merge_names,
)
from dream.scene_graph.floor_alignment import FloorAlignmentConfig  # noqa: E402
from dream.scene_graph.object_verifier import (  # noqa: E402
    MllmVerificationConfig,
    ObjectVerificationConfig,
)
from dream.scene_graph.object_association import ObjectAssociationConfig  # noqa: E402
from dream.scene_graph.relation_rules import RelationRuleConfig  # noqa: E402
from dream.scene_graph.service import build_scene_graph_from_semantic_map  # noqa: E402


DEFAULT_CLASS_FILE = ROOT / "configs" / "scene_graph" / "household_classes.txt"
DEFAULT_PART_CLASS_FILE = ROOT / "configs" / "scene_graph" / "part_classes.txt"

# Configure DeepSeek with environment variables or CLI arguments. Never commit
# API keys into this file.
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "")
DEEPSEEK_MODEL = "deepseek-v4-pro"


def split_names(text: str | None) -> list[str]:
    if not text:
        return []
    return [canonical_class_name(item) for item in text.split(",") if item.strip()]


def parse_class_limits(text: str | None) -> dict[str, int]:
    limits: dict[str, int] = {}
    if not text:
        return limits
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid class limit {item!r}; expected class_name=count.")
        name, value = item.rsplit("=", 1)
        limits[canonical_class_name(name)] = int(value)
    return limits


def parse_class_float_map(text: str | None) -> dict[str, float]:
    values: dict[str, float] = {}
    if not text:
        return values
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid class float map {item!r}; expected class_name=value.")
        name, value = item.rsplit("=", 1)
        values[canonical_class_name(name)] = float(value)
    return values


def parse_class_int_map(text: str | None) -> dict[str, int]:
    values: dict[str, int] = {}
    if not text:
        return values
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid class int map {item!r}; expected class_name=value.")
        name, value = item.rsplit("=", 1)
        values[canonical_class_name(name)] = int(value)
    return values


def parse_class_prompt_aliases(
    text: str | None,
) -> dict[str, tuple[str, ...]]:
    values: dict[str, tuple[str, ...]] = {}
    if not text:
        return values
    for item in text.split(";"):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(
                f"Invalid class prompt aliases {item!r}; "
                "expected class_name=prompt|prompt."
            )
        name, raw_prompts = item.split("=", 1)
        prompts = tuple(
            dict.fromkeys(
                prompt.strip().lower()
                for prompt in raw_prompts.split("|")
                if prompt.strip()
            )
        )
        if prompts:
            values[canonical_class_name(name)] = prompts
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", required=True, help="Path to DREAM semantic_map.pkl.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory. Defaults to <semantic_map_parent>/scene_graph_mvp.",
    )
    parser.add_argument("--classes", default=str(DEFAULT_CLASS_FILE), help="Text file with one object class per line.")
    parser.add_argument(
        "--class-names",
        default="",
        help="Comma-separated extra classes or replacement classes when --no-default-classes is used.",
    )
    parser.add_argument(
        "--competition-class-names",
        default="",
        help=(
            "Comma-separated competition-only labels. They participate in "
            "competitive point assignment but are not extracted or exported."
        ),
    )
    parser.add_argument("--part-classes", default=str(DEFAULT_PART_CLASS_FILE))
    parser.add_argument("--part-class-names", default="", help="Comma-separated extra part-level classes.")
    parser.add_argument("--no-default-classes", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--lidar-occupancy-image", default="")
    parser.add_argument("--lidar-occupancy-metadata", default="")
    parser.add_argument("--lidar-door-classes", default="door")
    parser.add_argument("--encoder-version", default="so400m", choices=["base", "so400m"])
    parser.add_argument("--topk-per-class", type=int, default=5000)
    parser.add_argument("--min-similarity", type=float, default=0.12)
    parser.add_argument(
        "--class-min-similarity",
        default="",
        help='Optional per-class similarity threshold, for example "chair=0.095,towel=0.10".',
    )
    parser.add_argument(
        "--class-prompt-aliases",
        default="",
        help=(
            "Semicolon-separated canonical-class prompt ensembles, for example "
            "'table=table|cafe table;service counter=service counter|checkout counter'."
        ),
    )
    parser.add_argument(
        "--min-score-margin",
        type=float,
        default=0.0,
        help="With competitive assignment, require best class score minus second-best score to exceed this margin.",
    )
    parser.add_argument("--dbscan-eps", type=float, default=0.18)
    parser.add_argument("--dbscan-min-samples", type=int, default=12)
    parser.add_argument("--min-points-per-object", type=int, default=30)
    parser.add_argument(
        "--class-dbscan-eps",
        default="",
        help='Optional per-class DBSCAN eps, for example "television=0.45,cabinet=0.32".',
    )
    parser.add_argument(
        "--class-dbscan-min-samples",
        default="",
        help='Optional per-class DBSCAN min_samples, for example "television=8,cabinet=8".',
    )
    parser.add_argument(
        "--class-min-points-per-object",
        default="",
        help='Optional per-class minimum cluster points, for example "television=80,cabinet=60".',
    )
    parser.add_argument(
        "--class-min-height-m",
        default="",
        help='Optional per-class minimum vertical extent, for example "door=1.2,shelf=0.5".',
    )
    parser.add_argument(
        "--class-min-horizontal-span-m",
        default="",
        help='Optional per-class minimum XY span, for example "shelf=0.5".',
    )
    parser.add_argument("--class-min-horizontal-minor-span-m", default="")
    parser.add_argument("--class-max-horizontal-span-m", default="")
    parser.add_argument("--class-max-horizontal-minor-span-m", default="")
    parser.add_argument("--class-max-bbox-min-z-m", default="")
    parser.add_argument("--class-split-max-horizontal-span-m", default="")
    parser.add_argument("--class-split-min-gap-m", default="")
    parser.add_argument(
        "--horizontal-slab-classes",
        default="",
        help=(
            "Comma-separated shelf/rack-like classes allowed to use the "
            "conservative elevated horizontal-slab geometry branch."
        ),
    )
    parser.add_argument(
        "--vertical-panel-classes",
        default="",
        help=(
            "Comma-separated door/panel classes that must satisfy the "
            "multi-view direction-aware vertical-panel prior."
        ),
    )
    parser.add_argument(
        "--robust-bbox-percentile",
        type=float,
        default=2.0,
        help="Use percentile bbox to reduce outlier impact. 0 falls back to min/max bbox.",
    )
    parser.add_argument(
        "--max-clusters-per-class",
        type=int,
        default=0,
        help="Optional per-class cluster cap. 0 means no hard per-class object limit.",
    )
    parser.add_argument("--max-points-per-object", type=int, default=8000)
    parser.add_argument("--merge-iou-threshold", type=float, default=0.60)
    parser.add_argument("--merge-center-distance", type=float, default=0.08)
    parser.add_argument(
        "--large-object-merge-center-distance",
        type=float,
        default=0.0,
        help="Extra same-class merge radius for large rigid objects. 0 disables.",
    )
    parser.add_argument(
        "--pose-ghost-suppression",
        action="store_true",
        help="Suppress far duplicate large-object instances that look like pose/sync projection ghosts.",
    )
    parser.add_argument("--pose-ghost-center-distance", type=float, default=1.5)
    parser.add_argument("--pose-ghost-minor-axis-distance", type=float, default=1.25)
    parser.add_argument("--pose-ghost-vertical-overlap", type=float, default=0.55)
    parser.add_argument(
        "--pose-ghost-classes",
        default="fridge,refrigerator",
        help="Comma-separated classes eligible for far pose-ghost suppression.",
    )
    parser.add_argument(
        "--competitive-class-assignment",
        action="store_true",
        help="Assign each semantic point to only its best class before clustering.",
    )
    parser.add_argument(
        "--competitive-include-part-classes",
        action="store_true",
        help="Include handle/knob classes in competitive point assignment.",
    )
    parser.add_argument("--cross-class-nms-iou-threshold", type=float, default=0.70)
    parser.add_argument("--cross-class-nms-center-distance", type=float, default=0.12)
    parser.add_argument(
        "--max-total-objects",
        type=int,
        default=0,
        help="Optional global object cap for debugging. 0 means no hard object count limit.",
    )
    parser.add_argument(
        "--class-cluster-limits",
        default="",
        help='Optional comma-separated per-class caps for debugging, for example "bed=2,table=2".',
    )
    parser.add_argument("--floor-height", type=float, default=None)
    parser.add_argument("--stand-floor-threshold", type=float, default=0.15)
    parser.add_argument("--min-xy-overlap", type=float, default=0.08)
    parser.add_argument("--max-on-z-gap", type=float, default=0.45)
    parser.add_argument("--min-support-area-ratio", type=float, default=0.05)
    parser.add_argument("--min-bottom-contact-ratio", type=float, default=0.0)
    parser.add_argument("--bottom-slice-height", type=float, default=0.15)
    parser.add_argument("--support-z-tolerance", type=float, default=0.20)
    parser.add_argument("--max-part-parent-distance", type=float, default=0.10)
    parser.add_argument("--min-close-point-ratio", type=float, default=0.20)
    parser.add_argument("--inside-containment-threshold", type=float, default=0.70)
    parser.add_argument("--inside-bbox-margin", type=float, default=0.05)
    parser.add_argument("--container-classes", default="", help="Comma-separated extra container classes.")
    parser.add_argument(
        "--part-parent-classes",
        default="",
        help="Comma-separated extra classes that part-level objects may belong to.",
    )
    parser.add_argument(
        "--inside-excluded-child-classes",
        default="",
        help="Comma-separated classes that should not become inside children.",
    )
    parser.add_argument(
        "--non-support-parent-classes",
        default="",
        help="Comma-separated extra classes that must not support other objects.",
    )
    parser.add_argument(
        "--support-parent-classes",
        default="",
        help="Comma-separated extra classes that may support smaller objects.",
    )
    parser.add_argument(
        "--large-object-classes",
        default="",
        help="Comma-separated extra large classes that should normally attach to floor.",
    )
    parser.add_argument("--no-render-png", action="store_true", help="Skip Graphviz PNG rendering.")
    parser.add_argument("--no-debug-ply", action="store_true", help="Skip object debug PLY output.")
    parser.add_argument("--max-ply-points", type=int, default=200000)
    parser.add_argument(
        "--align-floor",
        action="store_true",
        help="Fit a semantic floor plane and rotate/translate the scene so floor becomes z=0 XOY plane.",
    )
    parser.add_argument("--floor-class-name", default="floor")
    parser.add_argument("--floor-topk-points", type=int, default=50000)
    parser.add_argument("--floor-min-similarity", type=float, default=0.06)
    parser.add_argument("--floor-min-candidate-points", type=int, default=300)
    parser.add_argument("--floor-max-ransac-points", type=int, default=50000)
    parser.add_argument("--floor-ransac-threshold", type=float, default=0.04)
    parser.add_argument("--floor-ransac-iterations", type=int, default=1200)
    parser.add_argument("--floor-min-inliers", type=int, default=200)
    parser.add_argument("--floor-random-seed", type=int, default=7)
    parser.add_argument(
        "--use-owl-verify",
        action="store_true",
        help="Verify extracted objects with OWLv2 on source RGB-D frames.",
    )
    parser.add_argument("--owl-version", default="owlv2-L-p14-ensemble")
    parser.add_argument("--owl-confidence-threshold", type=float, default=0.08)
    parser.add_argument("--owl-max-frames-per-object", type=int, default=3)
    parser.add_argument("--owl-min-verified-detections", type=int, default=1)
    parser.add_argument("--owl-bbox-margin", type=float, default=0.35)
    parser.add_argument("--owl-max-center-distance", type=float, default=0.85)
    parser.add_argument("--owl-max-depth", type=float, default=3.0)
    parser.add_argument(
        "--owl-keep-unverified",
        action="store_true",
        help="Keep objects even if OWL does not verify them; still write object_verification.json.",
    )
    parser.add_argument(
        "--owl-skip-part-objects",
        action="store_true",
        help="Do not require OWL verification for part-level classes such as handle/knob.",
    )
    parser.add_argument(
        "--use-mllm-verify",
        action="store_true",
        help="Audit extracted objects with a multimodal LLM on projected candidate crops.",
    )
    parser.add_argument("--mllm-provider", default="deepseek", choices=["deepseek", "qwen", "openai"])
    parser.add_argument(
        "--mllm-model",
        default=None,
        help="Model name. Defaults to the script DEEPSEEK_MODEL placeholder for deepseek.",
    )
    parser.add_argument(
        "--mllm-api-key",
        default=None,
        help="Optional API key override. Prefer the script placeholder or environment variables.",
    )
    parser.add_argument(
        "--mllm-base-url",
        default=None,
        help="Optional OpenAI-compatible base URL override.",
    )
    parser.add_argument(
        "--mllm-input-scope",
        default="owl_kept",
        choices=["owl_kept", "all_extracted"],
        help="Objects sent to mLLM. owl_kept audits OWL-filtered objects; all_extracted lets mLLM replace OWL filtering.",
    )
    parser.add_argument(
        "--mllm-max-objects",
        type=int,
        default=0,
        help="Optional MLLM audit budget for debugging/cost control. 0 means audit all input objects.",
    )
    parser.add_argument("--mllm-include-classes", default="")
    parser.add_argument("--mllm-max-frames-per-object", type=int, default=2)
    parser.add_argument("--mllm-min-positive-votes", type=int, default=1)
    parser.add_argument("--mllm-confidence-threshold", type=float, default=0.5)
    parser.add_argument(
        "--mllm-drop-unverified",
        action="store_true",
        help="Drop objects when mLLM cannot produce a confident answer. By default inconclusive objects are kept.",
    )
    parser.add_argument(
        "--mllm-skip-part-objects",
        action="store_true",
        help="Do not require mLLM verification for part-level classes such as handle/knob.",
    )
    parser.add_argument(
        "--mllm-max-depth",
        type=float,
        default=0.0,
        help="Only project candidate points nearer than this depth. 0 disables distance filtering.",
    )
    parser.add_argument("--mllm-min-projected-points", type=int, default=8)
    parser.add_argument("--mllm-crop-padding", type=int, default=48)
    parser.add_argument("--mllm-max-image-side", type=int, default=900)
    parser.add_argument("--mllm-timeout-sec", type=int, default=60)
    parser.add_argument(
        "--no-mllm-debug-images",
        action="store_true",
        help="Do not save the crop images sent to mLLM.",
    )
    parser.add_argument(
        "--use-object-association",
        action="store_true",
        help="Fuse same physical objects with DOVSG-style spatial/visual/text association before relation building.",
    )
    parser.add_argument("--association-spatial-weight", type=float, default=1.0)
    parser.add_argument("--association-visual-weight", type=float, default=0.35)
    parser.add_argument("--association-text-weight", type=float, default=0.15)
    parser.add_argument("--association-min-overall-similarity", type=float, default=0.35)
    parser.add_argument("--association-min-visual-similarity", type=float, default=0.55)
    parser.add_argument("--association-max-center-distance", type=float, default=0.75)
    parser.add_argument("--association-min-iou", type=float, default=0.05)
    parser.add_argument(
        "--association-large-object-long-range",
        action="store_true",
        help="Allow far same-class large objects to fuse when visual/shape evidence is strong.",
    )
    parser.add_argument(
        "--association-large-object-classes",
        default="cabinet,fridge,refrigerator,television,table,desk,door,shelf,bed",
    )
    parser.add_argument("--association-large-object-max-center-distance", type=float, default=4.5)
    parser.add_argument("--association-large-object-min-visual-similarity", type=float, default=0.82)
    parser.add_argument("--association-large-object-min-vertical-overlap", type=float, default=0.55)
    parser.add_argument("--association-large-object-min-extent-similarity", type=float, default=0.45)
    parser.add_argument("--association-fragment-merge", action="store_true")
    parser.add_argument("--association-fragment-classes", default="bed,table,desk")
    parser.add_argument("--association-fragment-max-axis-gap", type=float, default=0.55)
    parser.add_argument("--association-fragment-min-cross-axis-overlap", type=float, default=0.60)
    parser.add_argument("--association-fragment-min-vertical-overlap", type=float, default=0.10)
    parser.add_argument("--association-fragment-min-visual-similarity", type=float, default=0.75)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    map_path = Path(args.map).expanduser().resolve()
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else map_path.parent / "scene_graph_mvp"
    )

    file_classes = [] if args.no_default_classes else load_name_list(args.classes)
    class_names = merge_names(file_classes, split_names(args.class_names))
    if not class_names:
        raise ValueError("No classes were provided. Use --classes or --class-names.")

    part_class_names = set(merge_names(load_name_list(args.part_classes), split_names(args.part_class_names)))
    competition_class_names = merge_names(
        class_names,
        split_names(args.competition_class_names),
    )
    extraction_config = ObjectExtractionConfig(
        topk_per_class=args.topk_per_class,
        min_similarity=args.min_similarity,
        class_min_similarity=parse_class_float_map(args.class_min_similarity),
        class_prompt_aliases=parse_class_prompt_aliases(args.class_prompt_aliases),
        min_score_margin=args.min_score_margin,
        dbscan_eps=args.dbscan_eps,
        dbscan_min_samples=args.dbscan_min_samples,
        min_points_per_object=args.min_points_per_object,
        class_dbscan_eps=parse_class_float_map(args.class_dbscan_eps),
        class_dbscan_min_samples=parse_class_int_map(args.class_dbscan_min_samples),
        class_min_points_per_object=parse_class_int_map(args.class_min_points_per_object),
        class_min_height_m=parse_class_float_map(args.class_min_height_m),
        class_min_horizontal_span_m=parse_class_float_map(args.class_min_horizontal_span_m),
        class_min_horizontal_minor_span_m=parse_class_float_map(
            args.class_min_horizontal_minor_span_m
        ),
        class_max_horizontal_span_m=parse_class_float_map(
            args.class_max_horizontal_span_m
        ),
        class_max_horizontal_minor_span_m=parse_class_float_map(
            args.class_max_horizontal_minor_span_m
        ),
        class_max_bbox_min_z_m=parse_class_float_map(args.class_max_bbox_min_z_m),
        class_split_max_horizontal_span_m=parse_class_float_map(
            args.class_split_max_horizontal_span_m
        ),
        class_split_min_gap_m=parse_class_float_map(args.class_split_min_gap_m),
        horizontal_slab_classes=tuple(
            split_names(args.horizontal_slab_classes)
        ),
        vertical_panel_classes=tuple(
            split_names(args.vertical_panel_classes)
        ),
        robust_bbox_percentile=args.robust_bbox_percentile,
        max_clusters_per_class=args.max_clusters_per_class,
        max_points_per_object=args.max_points_per_object,
        merge_iou_threshold=args.merge_iou_threshold,
        merge_center_distance=args.merge_center_distance,
        large_object_merge_center_distance=args.large_object_merge_center_distance,
        pose_ghost_suppression=args.pose_ghost_suppression,
        pose_ghost_center_distance=args.pose_ghost_center_distance,
        pose_ghost_minor_axis_distance=args.pose_ghost_minor_axis_distance,
        pose_ghost_vertical_overlap=args.pose_ghost_vertical_overlap,
        pose_ghost_classes=tuple(split_names(args.pose_ghost_classes)),
        competitive_class_assignment=args.competitive_class_assignment,
        competitive_include_part_classes=args.competitive_include_part_classes,
        cross_class_nms_iou_threshold=args.cross_class_nms_iou_threshold,
        cross_class_nms_center_distance=args.cross_class_nms_center_distance,
        max_total_objects=args.max_total_objects,
        class_cluster_limits=parse_class_limits(args.class_cluster_limits),
    )
    floor_alignment_config = FloorAlignmentConfig(
        enabled=args.align_floor,
        floor_class_name=canonical_class_name(args.floor_class_name),
        topk_points=args.floor_topk_points,
        min_similarity=args.floor_min_similarity,
        min_candidate_points=args.floor_min_candidate_points,
        max_ransac_points=args.floor_max_ransac_points,
        ransac_threshold=args.floor_ransac_threshold,
        ransac_iterations=args.floor_ransac_iterations,
        min_inliers=args.floor_min_inliers,
        random_seed=args.floor_random_seed,
    )
    verification_config = ObjectVerificationConfig(
        enabled=args.use_owl_verify,
        method="owl",
        owl_version=args.owl_version,
        confidence_threshold=args.owl_confidence_threshold,
        max_frames_per_object=args.owl_max_frames_per_object,
        min_verified_detections=args.owl_min_verified_detections,
        bbox_margin=args.owl_bbox_margin,
        max_center_distance=args.owl_max_center_distance,
        max_depth=args.owl_max_depth,
        keep_unverified=args.owl_keep_unverified,
        verify_part_objects=not args.owl_skip_part_objects,
    )
    mllm_api_key = args.mllm_api_key
    mllm_base_url = args.mllm_base_url
    mllm_model = args.mllm_model
    if args.mllm_provider == "deepseek":
        mllm_api_key = mllm_api_key or DEEPSEEK_API_KEY or None
        mllm_base_url = mllm_base_url or DEEPSEEK_BASE_URL or None
        mllm_model = mllm_model or DEEPSEEK_MODEL or None
    use_mllm_verify = bool(args.use_mllm_verify)
    if use_mllm_verify and args.mllm_provider == "deepseek" and not mllm_api_key:
        print(
            "[mllm] warning: mLLM verification requested but no API key was provided; "
            "continuing without mLLM verification."
        )
        use_mllm_verify = False

    mllm_verification_config = MllmVerificationConfig(
        enabled=use_mllm_verify,
        provider=args.mllm_provider,
        model=mllm_model,
        api_key=mllm_api_key,
        base_url=mllm_base_url,
        input_scope=args.mllm_input_scope,
        max_objects=args.mllm_max_objects,
        include_classes=tuple(split_names(args.mllm_include_classes)),
        max_frames_per_object=args.mllm_max_frames_per_object,
        min_positive_votes=args.mllm_min_positive_votes,
        confidence_threshold=args.mllm_confidence_threshold,
        keep_unverified=not args.mllm_drop_unverified,
        verify_part_objects=not args.mllm_skip_part_objects,
        max_depth=args.mllm_max_depth,
        min_projected_points=args.mllm_min_projected_points,
        crop_padding=args.mllm_crop_padding,
        max_image_side=args.mllm_max_image_side,
        timeout_sec=args.mllm_timeout_sec,
        save_debug_images=not args.no_mllm_debug_images,
    )
    association_config = ObjectAssociationConfig(
        enabled=args.use_object_association,
        spatial_weight=args.association_spatial_weight,
        visual_weight=args.association_visual_weight,
        text_weight=args.association_text_weight,
        min_overall_similarity=args.association_min_overall_similarity,
        min_visual_similarity=args.association_min_visual_similarity,
        max_center_distance=args.association_max_center_distance,
        min_iou=args.association_min_iou,
        large_object_long_range=args.association_large_object_long_range,
        large_object_classes=tuple(split_names(args.association_large_object_classes)),
        large_object_max_center_distance=args.association_large_object_max_center_distance,
        large_object_min_visual_similarity=args.association_large_object_min_visual_similarity,
        large_object_min_vertical_overlap=args.association_large_object_min_vertical_overlap,
        large_object_min_extent_similarity=args.association_large_object_min_extent_similarity,
        fragment_merge_enabled=args.association_fragment_merge,
        fragment_merge_classes=tuple(split_names(args.association_fragment_classes)),
        fragment_max_axis_gap=args.association_fragment_max_axis_gap,
        fragment_min_cross_axis_overlap=args.association_fragment_min_cross_axis_overlap,
        fragment_min_vertical_overlap=args.association_fragment_min_vertical_overlap,
        fragment_min_visual_similarity=args.association_fragment_min_visual_similarity,
    )
    relation_config = RelationRuleConfig(
        floor_height=args.floor_height,
        stand_floor_threshold=args.stand_floor_threshold,
        min_xy_overlap=args.min_xy_overlap,
        max_on_z_gap=args.max_on_z_gap,
        min_support_area_ratio=args.min_support_area_ratio,
        min_bottom_contact_ratio=args.min_bottom_contact_ratio,
        bottom_slice_height=args.bottom_slice_height,
        support_z_tolerance=args.support_z_tolerance,
        max_part_parent_distance=args.max_part_parent_distance,
        min_close_point_ratio=args.min_close_point_ratio,
        inside_containment_threshold=args.inside_containment_threshold,
        inside_bbox_margin=args.inside_bbox_margin,
    )
    relation_config.container_classes.update(split_names(args.container_classes))
    relation_config.part_parent_classes.update(split_names(args.part_parent_classes))
    relation_config.inside_excluded_child_classes.update(split_names(args.inside_excluded_child_classes))
    relation_config.non_support_parent_classes.update(split_names(args.non_support_parent_classes))
    relation_config.general_support_parent_classes.update(split_names(args.support_parent_classes))
    relation_config.large_object_classes.update(split_names(args.large_object_classes))

    result = build_scene_graph_from_semantic_map(
        map_path=map_path,
        output_dir=output_dir,
        class_names=class_names,
        competition_class_names=competition_class_names,
        part_class_names=part_class_names,
        extraction_config=extraction_config,
        floor_alignment_config=floor_alignment_config,
        verification_config=verification_config,
        mllm_verification_config=mllm_verification_config,
        association_config=association_config,
        relation_config=relation_config,
        encoder_version=args.encoder_version,
        device=args.device,
        render_png=not args.no_render_png,
        write_debug_ply=not args.no_debug_ply,
        max_ply_points=args.max_ply_points,
        lidar_occupancy_image_path=args.lidar_occupancy_image or None,
        lidar_occupancy_metadata_path=args.lidar_occupancy_metadata or None,
        lidar_door_classes=tuple(split_names(args.lidar_door_classes)),
    )
    summary = result["summary"]
    print("[summary]")
    print(f"  objects: {summary['object_count']}")
    print(f"  nodes:   {summary['node_count']}")
    print(f"  edges:   {summary['edge_count']}")
    print(f"  output:  {summary['output_dir']}")
    for key, path in summary["paths"].items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
