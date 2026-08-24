#!/usr/bin/env python3
"""Run a real-RGB, image-plane-only S2 coarse-fixture preview.

The output is deliberately non-authoritative and contains no map-frame
geometry or navigation goal.  It never imports ROS navigation or command APIs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.s2_coarse_candidate_preview import (  # noqa: E402
    build_preview_artifacts,
    build_viewer_safe_artifacts,
    select_image_plane_candidates,
)
from dream.s2_relay_protocol import decode_session_state  # noqa: E402


def _names(value: str) -> list[str]:
    return [
        " ".join(item.strip().lower().replace("_", " ").split())
        for item in str(value or "").split(",")
        if item.strip()
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--fixture-classes",
        default="bed,sofa,cabinet,desk,table,shelf,door",
    )
    parser.add_argument(
        "--distractor-classes",
        default="person,office chair,trash bin,shoe,bag",
    )
    parser.add_argument(
        "--model",
        choices=("owlv2-L-p14-ensemble", "owlv2-B-p16-ensemble"),
        default="owlv2-L-p14-ensemble",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--raw-threshold", type=float, default=0.08)
    parser.add_argument("--min-score", type=float, default=0.35)
    parser.add_argument("--max-candidates", type=int, default=8)
    parser.add_argument(
        "--nav-session-state-json",
        default="",
        help=(
            "Optional captured /s2_relay/session_state JSON. It only binds "
            "viewer artifacts to a map revision and does not authorize metric "
            "candidate geometry."
        ),
    )
    return parser.parse_args()


def _json(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _annotate(
    rgb: np.ndarray,
    selection: dict[str, Any],
) -> np.ndarray:
    canvas = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    selected_ids = {
        (
            item["class_name"],
            round(float(item["score"]), 6),
            tuple(round(float(value), 2) for value in item["bbox_xyxy"]),
        )
        for item in selection["candidates"]
    }
    # Keep the evidence legible: display every accepted candidate, plus only
    # the highest-scoring rejected/distractor box per class.
    top_by_class: dict[str, dict[str, Any]] = {}
    for item in selection["normalized_detections"]:
        top_by_class.setdefault(item["class_name"], item)
    display_items = list(top_by_class.values())
    for candidate in selection["candidates"]:
        if not any(
            item["class_name"] == candidate["class_name"]
            and abs(float(item["score"]) - float(candidate["score"])) < 1e-6
            and np.allclose(item["bbox_xyxy"], candidate["bbox_xyxy"])
            for item in display_items
        ):
            display_items.append(candidate)
    for item in display_items:
        key = (
            item["class_name"],
            round(float(item["score"]), 6),
            tuple(round(float(value), 2) for value in item["bbox_xyxy"]),
        )
        if key not in selected_ids and item["score"] < 0.20:
            continue
        x1, y1, x2, y2 = [int(round(value)) for value in item["bbox_xyxy"]]
        selected = key in selected_ids
        color = (40, 190, 40) if selected else (145, 145, 145)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            canvas,
            f"{item['class_name']} {item['score']:.2f}"
            + (" CANDIDATE" if selected else ""),
            (max(0, x1), max(18, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        canvas,
        "SHADOW 2D PREVIEW - NOT AN AUTHORITATIVE MAP",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (20, 20, 230),
        1,
        cv2.LINE_AA,
    )
    return canvas


def main() -> None:
    args = parse_args()
    image_path = Path(args.image).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"failed to load image: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    fixtures = _names(args.fixture_classes)
    distractors = _names(args.distractor_classes)
    labels = list(dict.fromkeys([*fixtures, *distractors]))

    from dream.perception.detection.owl.owl_perception import OwlPerception

    started = time.perf_counter()
    detector = OwlPerception(
        version=args.model,
        device=args.device,
        confidence_threshold=float(args.raw_threshold),
    )
    result = detector.predict(
        rgb,
        labels,
        confidence_threshold=float(args.raw_threshold),
    )
    elapsed = time.perf_counter() - started
    detections = [
        {
            "class_name": labels[int(label)],
            "score": float(score),
            "bbox_xyxy": [float(value) for value in box],
        }
        for score, label, box in zip(
            result["scores"].detach().cpu().tolist(),
            result["labels"].detach().cpu().tolist(),
            result["boxes"].detach().cpu().tolist(),
        )
    ]
    selection = select_image_plane_candidates(
        detections,
        fixture_labels=fixtures,
        distractor_labels=distractors,
        min_score=float(args.min_score),
        max_candidates=int(args.max_candidates),
    )
    inference = {
        "model": args.model,
        "device": args.device,
        "elapsed_sec": elapsed,
        "raw_threshold": float(args.raw_threshold),
        "candidate_min_score": float(args.min_score),
        "fixture_classes": fixtures,
        "distractor_classes": distractors,
        "raw_detection_count": len(detections),
        "candidate_count": len(selection["candidates"]),
    }
    graph, queue = build_preview_artifacts(
        selection,
        source_image=str(image_path),
        inference=inference,
    )
    map_binding: dict[str, Any] | None = None
    if str(args.nav_session_state_json).strip():
        session_path = Path(args.nav_session_state_json).expanduser().resolve()
        map_binding = decode_session_state(
            session_path.read_text(encoding="utf-8")
        )
    viewer_graph, viewer_queue = build_viewer_safe_artifacts(
        selection,
        source_image=str(image_path),
        inference=inference,
        map_binding=map_binding,
    )
    _json(
        output_dir / "candidate_evidence.json",
        {
            "schema_version": "dream/s2-coarse-candidate-evidence/v1",
            "formal_result": False,
            "ground_truth_used": False,
            "inference": inference,
            **selection,
        },
    )
    _json(output_dir / "candidate_relation_graph_preview.json", graph)
    _json(output_dir / "candidate_inspection_queue_preview.json", queue)
    _json(output_dir / "relation_graph_latest.json", viewer_graph)
    _json(
        output_dir / "suggested_inspection_queue_latest.json",
        viewer_queue,
    )
    annotated = _annotate(rgb, selection)
    if not cv2.imwrite(str(output_dir / "candidate_evidence.png"), annotated):
        raise RuntimeError("failed to save annotated evidence image")
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                **inference,
                "candidates": selection["candidates"],
                "formal_result": False,
                "motion_authorized": False,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
