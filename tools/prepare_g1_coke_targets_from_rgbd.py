#!/usr/bin/env python3
"""Detect 2-3 Coke cans in one RGB-D frame and create a strict target bundle."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.asset_registry import AssetRegistry  # noqa: E402
from dream.twin.coke_target_bootstrap import (  # noqa: E402
    BOOTSTRAP_FRAME_SCHEMA_VERSION,
    CokeBootstrapCandidate,
    array_sha256,
    validate_coke_bootstrap,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", required=True, type=Path)
    parser.add_argument("--depth", required=True, type=Path)
    parser.add_argument("--intrinsics", required=True, type=Path)
    parser.add_argument("--relay-header", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--asset-registry",
        type=Path,
        default=ROOT / "configs/twin/assets.coke_can_demo.json",
    )
    parser.add_argument("--asset-id", default="coke_can_v1")
    parser.add_argument("--parent-id", default="table_001")
    parser.add_argument("--minimum-objects", type=int, default=1)
    parser.add_argument("--maximum-objects", type=int, default=32)
    parser.add_argument("--minimum-confidence", type=float, default=0.20)
    parser.add_argument("--minimum-valid-depth-ratio", type=float, default=0.60)
    parser.add_argument("--border-margin-px", type=int, default=3)
    parser.add_argument("--prompt", default="coca cola can")
    parser.add_argument("--box-threshold", type=float, default=0.10)
    parser.add_argument("--text-threshold", type=float, default=0.10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--detector-python",
        type=Path,
        default=Path("/home/dream/miniforge3/envs/dream_det/bin/python"),
    )
    parser.add_argument(
        "--dovsg-root",
        type=Path,
        default=Path("/opt/dream-workspace/dovsg/DovSG"),
    )
    parser.add_argument(
        "--local-scene-graph",
        type=Path,
        help="Reuse an immutable detector graph instead of running GroundingDINO+SAM2.",
    )
    parser.add_argument(
        "--object-id-map-json",
        type=Path,
        help=(
            "Optional mapping from detector object_id to an already fused "
            "persistent object ID. Unmapped detections are excluded."
        ),
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing existing output directory: {args.output_dir}")
    if args.minimum_objects < 1 or args.maximum_objects < args.minimum_objects:
        parser.error("invalid object-count bounds")
    return args


def require_file(path: Path, label: str) -> Path:
    value = path.expanduser().resolve()
    if not value.is_file():
        raise FileNotFoundError(f"{label} not found: {value}")
    return value


def run_detector(args: argparse.Namespace, rgb_path: Path, detector_dir: Path) -> Path:
    detector_python = require_file(args.detector_python, "detector Python")
    dovsg_root = args.dovsg_root.expanduser().resolve()
    if not dovsg_root.is_dir():
        raise FileNotFoundError(f"DovSG root not found: {dovsg_root}")
    command = [
        str(detector_python),
        str(ROOT / "tools/build_local_image_relation_graph.py"),
        "--backend",
        "grounded_sam2",
        "--dovsg-root",
        str(dovsg_root),
        "--image",
        str(rgb_path),
        "--output-dir",
        str(detector_dir),
        "--class-names",
        args.prompt,
        "--box-threshold",
        str(args.box_threshold),
        "--text-threshold",
        str(args.text_threshold),
        "--nms-iou",
        "0.50",
        "--local-min-confidence",
        str(args.minimum_confidence),
        "--local-min-box-area-ratio",
        "0.0001",
        "--local-max-box-area-ratio",
        "0.20",
        "--local-keep-classes",
        args.prompt,
        "--device",
        args.device,
    ]
    environment = dict(os.environ)
    environment.setdefault("TRANSFORMERS_OFFLINE", "1")
    environment.setdefault("HF_HUB_OFFLINE", "1")
    completed = subprocess.run(
        command,
        cwd=ROOT,
        env=environment,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    (args.output_dir / "detector.log").write_text(completed.stdout, encoding="utf-8")
    (args.output_dir / "detector_command.json").write_text(
        json.dumps(command, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"GroundingDINO+SAM2 failed with status {completed.returncode}; "
            f"see {args.output_dir / 'detector.log'}"
        )
    graph = detector_dir / "local_scene_graph.json"
    if not graph.is_file():
        raise FileNotFoundError(f"detector graph missing: {graph}")
    return graph


def load_candidates(graph_path: Path, expected_shape: tuple[int, int]) -> list[CokeBootstrapCandidate]:
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    objects = graph.get("objects") if isinstance(graph, dict) else None
    if not isinstance(objects, list):
        raise ValueError("local detector graph has no objects list")
    result: list[CokeBootstrapCandidate] = []
    for index, value in enumerate(objects, start=1):
        if not isinstance(value, dict):
            continue
        attributes = value.get("attributes") if isinstance(value.get("attributes"), dict) else {}
        raw_mask = Path(str(attributes.get("mask_path") or "")).expanduser()
        mask_path = raw_mask if raw_mask.is_absolute() else graph_path.parent / raw_mask
        mask_path = mask_path.resolve()
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"SAM2 mask missing: {mask_path}")
        if mask.shape != expected_shape:
            raise ValueError(f"SAM2 mask shape {mask.shape} != RGB-D {expected_shape}")
        bbox = value.get("bbox_xyxy")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"detector object {index} has no four-value bbox")
        source = str(value.get("source") or "")
        if "groundingdino" not in source or "sam2" not in source:
            raise ValueError(
                f"detector object {index} has unsupported evidence source: {source!r}"
            )
        result.append(
            CokeBootstrapCandidate(
                source_id=str(value.get("object_id") or f"candidate_{index:03d}"),
                class_name=str(value.get("class_name") or ""),
                confidence=float(value.get("confidence", 0.0)),
                bbox_xyxy=tuple(float(item) for item in bbox),  # type: ignore[arg-type]
                mask=mask > 0,
                mask_path=mask_path,
            )
        )
    return result


def draw_overlay(rgb_bgr: np.ndarray, assigned: list[tuple[str, CokeBootstrapCandidate]]) -> np.ndarray:
    result = rgb_bgr.copy()
    colors = ((40, 220, 255), (90, 230, 80), (255, 120, 40))
    for index, (object_id, candidate) in enumerate(assigned):
        color = colors[index % len(colors)]
        tint = np.zeros_like(result)
        tint[:] = color
        result[candidate.mask] = (
            result[candidate.mask].astype(np.float32) * 0.55
            + tint[candidate.mask].astype(np.float32) * 0.45
        ).astype(np.uint8)
        x1, y1, x2, y2 = (int(round(item)) for item in candidate.bbox_xyxy)
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            result,
            f"{object_id} {candidate.confidence:.2f}",
            (max(0, x1), max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            1,
            cv2.LINE_AA,
        )
    return result


def main() -> int:
    args = parse_args()
    rgb_path = require_file(args.rgb, "RGB image")
    depth_path = require_file(args.depth, "depth image")
    intrinsics_path = require_file(args.intrinsics, "camera intrinsics")
    relay_path = None if args.relay_header is None else require_file(args.relay_header, "relay header")
    rgb_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    intrinsics = np.load(intrinsics_path, allow_pickle=False)
    if rgb_bgr is None or depth is None:
        raise ValueError("failed to decode RGB-D bootstrap frame")
    if rgb_bgr.shape[:2] != depth.shape:
        raise ValueError(f"RGB/depth shape mismatch: {rgb_bgr.shape[:2]} != {depth.shape}")
    if rgb_bgr.shape[:2] != (360, 640):
        raise ValueError(f"operation bootstrap must be 640x360, got {rgb_bgr.shape[1]}x{rgb_bgr.shape[0]}")
    intrinsics = np.asarray(intrinsics, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(intrinsics)):
        raise ValueError("camera intrinsics contain non-finite values")
    args.output_dir.mkdir(parents=True)
    detector_dir = args.output_dir / "detector"
    graph_path = (
        require_file(args.local_scene_graph, "local detector scene graph")
        if args.local_scene_graph is not None
        else run_detector(args, rgb_path, detector_dir)
    )
    object_id_map: dict[str, str] = {}
    if args.object_id_map_json is not None:
        raw_map = json.loads(
            require_file(args.object_id_map_json, "object ID map").read_text(
                encoding="utf-8"
            )
        )
        if not isinstance(raw_map, dict) or not raw_map:
            raise ValueError("object ID map must be a non-empty JSON object")
        object_id_map = {
            str(source_id): str(persistent_id)
            for source_id, persistent_id in raw_map.items()
            if str(source_id) and str(persistent_id)
        }
    candidates = load_candidates(graph_path, depth.shape)
    if object_id_map:
        candidates = [
            candidate
            for candidate in candidates
            if candidate.source_id in object_id_map
        ]
    report = validate_coke_bootstrap(
        candidates,
        depth,
        minimum_objects=args.minimum_objects,
        maximum_objects=args.maximum_objects,
        minimum_confidence=args.minimum_confidence,
        minimum_valid_depth_ratio=args.minimum_valid_depth_ratio,
        border_margin_px=args.border_margin_px,
    )
    report.update(
        {
            "schema_version": "dream/g1-coke-bootstrap-report/v1",
            "rgb_path": str(rgb_path),
            "depth_path": str(depth_path),
            "intrinsics_path": str(intrinsics_path),
            "detector_graph": str(graph_path),
            "detector_prompt": args.prompt,
        }
    )
    (args.output_dir / "bootstrap_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if report["status"] != "PASS":
        print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
        return 2

    # Freeze the exact decoded registration evidence inside the output bundle;
    # later tracking must not depend on mutable receiver "latest" files.
    frame_dir = args.output_dir / "initialization_frame"
    frame_dir.mkdir()
    saved_rgb_path = frame_dir / "rgb.png"
    saved_depth_path = frame_dir / "depth_mm.png"
    saved_intrinsics_path = frame_dir / "intrinsics.npy"
    if not cv2.imwrite(str(saved_rgb_path), rgb_bgr):
        raise RuntimeError(f"failed to freeze bootstrap RGB: {saved_rgb_path}")
    if not cv2.imwrite(str(saved_depth_path), depth):
        raise RuntimeError(f"failed to freeze bootstrap depth: {saved_depth_path}")
    np.save(saved_intrinsics_path, intrinsics, allow_pickle=False)

    registry = AssetRegistry.load(args.asset_registry)
    asset = registry.get(args.asset_id)
    asset.require_production_ready()
    assert asset.registration_mesh is not None
    assigned = [
        (
            object_id_map.get(candidate.source_id, f"coke_can_{index:03d}"),
            candidate,
        )
        for index, candidate in enumerate(
            sorted(candidates, key=lambda item: item.center_x), start=1
        )
    ]
    if len({object_id for object_id, _candidate in assigned}) != len(assigned):
        raise ValueError("object ID map produces duplicate persistent IDs")
    masks_dir = args.output_dir / "operation_masks"
    masks_dir.mkdir()
    nodes: list[dict[str, Any]] = []
    targets: list[dict[str, Any]] = []
    for object_id, candidate in assigned:
        mask_path = masks_dir / f"{object_id}.png"
        if not cv2.imwrite(str(mask_path), candidate.mask.astype(np.uint8) * 255):
            raise RuntimeError(f"failed to write mask: {mask_path}")
        nodes.append(
            {
                "object_id": object_id,
                "class_name": "coke can",
                "parent_id": args.parent_id,
                "bootstrap_detector_id": candidate.source_id,
                "bootstrap_confidence": candidate.confidence,
            }
        )
        targets.append(
            {
                "object_id": object_id,
                "asset_id": asset.asset_id,
                "mesh_path": str(asset.registration_mesh),
                "initial_mask_path": str(mask_path),
                "fine_detection_class": "coke can",
                "parent_id": args.parent_id,
                "initialization_source": "groundingdino_sam2_external_instance_mask",
            }
        )
    scene_graph = {
        "schema_version": "dream/g1-coke-bootstrap-scene-graph/v1",
        "nodes": nodes,
        "source_rgb": str(rgb_path),
        "ground_truth_consumed": False,
    }
    scene_graph_path = args.output_dir / "fine_scene_graph.json"
    scene_graph_path.write_text(
        json.dumps(scene_graph, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    frame_contract: dict[str, Any] = {
        "schema_version": BOOTSTRAP_FRAME_SCHEMA_VERSION,
        "rgb_path": str(saved_rgb_path),
        "depth_path": str(saved_depth_path),
        "intrinsics_path": str(saved_intrinsics_path),
        "rgb_array_sha256": array_sha256(cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)),
        "depth_array_sha256": array_sha256(depth),
        "width": int(rgb_bgr.shape[1]),
        "height": int(rgb_bgr.shape[0]),
        "registration_policy": "register_from_this_exact_saved_frame_before_live_tracking",
    }
    if relay_path is not None:
        relay = json.loads(relay_path.read_text(encoding="utf-8"))
        frame_contract.update(
            {
                "relay_header_path": str(relay_path),
                "source_seq": relay.get("seq"),
                "rgb_stamp": relay.get("rgb_stamp"),
                "depth_stamp": relay.get("depth_stamp"),
            }
        )
    target_config = {
        "schema_version": "dream/g1-foundationpose-targets/v1",
        "asset_registry": str(args.asset_registry.expanduser().resolve()),
        "source_scene_graph": str(scene_graph_path),
        "initialization_frame": frame_contract,
        "targets": targets,
        "identity_contract": (
            "left-to-right persistent IDs are assigned once from the validated bootstrap frame; "
            "FoundationPose tracker owns identity afterward"
        ),
        "ground_truth_consumed": False,
    }
    target_path = args.output_dir / "g1_coke_targets.json"
    target_path.write_text(
        json.dumps(target_config, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    overlay = draw_overlay(rgb_bgr, assigned)
    cv2.imwrite(str(args.output_dir / "bootstrap_overlay.png"), overlay)
    report["persistent_ids"] = [object_id for object_id, _candidate in assigned]
    report["target_config"] = str(target_path)
    report["scene_graph"] = str(scene_graph_path)
    report["bootstrap_overlay"] = str(args.output_dir / "bootstrap_overlay.png")
    report["exact_frame_registration_required"] = True
    (args.output_dir / "bootstrap_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
