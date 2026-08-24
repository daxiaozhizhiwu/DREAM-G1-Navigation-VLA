#!/usr/bin/env python3
"""Refine official ConceptGraphs object labels with Qwen-VL representative views.

This keeps ConceptGraphs' official 3D instances and geometry unchanged.  It only
replaces the noisy per-instance RAM labels with a conservative, task-conditioned
Qwen-VL label.  The result is therefore an adapted official-backend variant, not
the paper's original LLaVA + GPT-4 configuration.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import pickle
import re
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TOOLS = ROOT / "tools"
for path in (SRC, TOOLS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from dream.llms.qwen_client import QwenClient  # noqa: E402
from import_conceptgraphs_result import CONCEPTGRAPHS_COMMIT, convert, sha256  # noqa: E402


ALLOWED_DEFAULT = ("bed", "desk", "nightstand", "shelf", "stand", "other")
_checkpoint_lock = threading.Lock()


def parse_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
    stripped = re.sub(r"\s*```$", "", stripped)
    try:
        value = json.loads(stripped)
        return value if isinstance(value, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
        if not match:
            return {}
        try:
            value = json.loads(match.group(0))
            return value if isinstance(value, dict) else {}
        except json.JSONDecodeError:
            return {}


def normalized_label(value: Any, allowed: set[str]) -> str:
    label = str(value or "").strip().lower().replace("_", " ")
    aliases = {
        "bedside table": "nightstand",
        "side table": "nightstand",
        "bookcase": "shelf",
        "bookshelf": "shelf",
        "shelving unit": "shelf",
        "other object": "other",
        "unknown": "other",
        "none": "other",
    }
    label = aliases.get(label, label)
    return label if label in allowed else "other"


def open_tag_to_label(value: Any, allowed: set[str]) -> str:
    """Map an open-vocabulary object tag to the frozen evaluation taxonomy.

    The mapper must be driven by the vocabulary supplied for the current
    experiment.  The original helper was left over from the hotel-only
    baseline and silently mapped valid tags such as ``cabinet`` and ``table``
    to ``other`` when another scene taxonomy was used.
    """

    tag = str(value or "").strip().lower().replace("_", " ")
    if not tag or tag in {"invalid", "fail", "unknown", "none"}:
        return "other"
    normalized = normalized_label(tag, allowed)
    if normalized != "other":
        return normalized

    lexical_rules = (
        ("armchair", r"\b(armchair|lounge chair|easy chair)\b"),
        ("sofa", r"\b(sofa|couch|settee)\b"),
        ("nightstand", r"\b(nightstand|bedside table|side table)\b"),
        ("shelf", r"\b(bookshelf|bookcase|shelving unit|shelf|shelves)\b"),
        ("cabinet", r"\b(cabinet|cupboard|kitchen unit|countertop|counter top)\b"),
        ("fridge", r"\b(fridge|refrigerator|freezer)\b"),
        ("table", r"\b(table|dining table|breakfast table|console table)\b"),
        ("desk", r"\bdesk\b"),
        ("bed", r"\b(bed|mattress)\b"),
        (
            "stand",
            r"\b(display stand|tv stand|television stand|plant stand|coat rack|"
            r"storage rack|freestanding stand)\b",
        ),
        (
            "coffee cup",
            r"\b(coffee cup|tea cup|teacup|mug|soda cup|drinking cup)\b",
        ),
        (
            "drink bottle",
            r"\b(drink bottle|beverage bottle|water bottle|tea bottle|"
            r"bottle of tea|plastic bottle)\b",
        ),
        ("lamp", r"\b(table lamp|floor lamp|bedside lamp|desk lamp|lamp)\b"),
        ("notebook", r"\b(notebook|notepad|exercise book|writing pad)\b"),
        (
            "tissue box",
            r"\b(tissue box|box of (?:facial )?tissues|facial tissue box)\b",
        ),
        ("pen", r"\b(pen|ballpoint|marker)\b"),
    )
    for label, pattern in lexical_rules:
        if label in allowed and re.search(pattern, tag):
            return label
    return "other"


def representative_indices(item: dict[str, Any], count: int) -> list[int]:
    paths = list(item.get("color_path") or [])
    boxes = list(item.get("xyxy") or [])
    confidences = list(item.get("conf") or [])
    frame_ids = list(item.get("image_idx") or [])
    candidates: list[tuple[float, int]] = []
    for index in range(min(len(paths), len(boxes))):
        box = np.asarray(boxes[index], dtype=float).reshape(-1)
        if box.size < 4 or not np.all(np.isfinite(box[:4])):
            continue
        area = max(1.0, box[2] - box[0]) * max(1.0, box[3] - box[1])
        confidence = float(confidences[index]) if index < len(confidences) else 0.0
        candidates.append((area * max(0.05, confidence), index))
    candidates.sort(reverse=True)
    selected: list[int] = []
    selected_frames: set[int] = set()
    for _, index in candidates:
        frame = int(frame_ids[index]) if index < len(frame_ids) else index
        if frame in selected_frames:
            continue
        selected.append(index)
        selected_frames.add(frame)
        if len(selected) >= count:
            break
    if len(selected) < count:
        for _, index in candidates:
            if index not in selected:
                selected.append(index)
            if len(selected) >= count:
                break
    return selected


def marked_context_view(item: dict[str, Any], index: int, max_width: int) -> Image.Image:
    image = Image.open(Path(item["color_path"][index])).convert("RGB")
    x1, y1, x2, y2 = np.asarray(item["xyxy"][index], dtype=float).reshape(-1)[:4]
    x1, x2 = sorted((float(x1), float(x2)))
    y1, y2 = sorted((float(y1), float(y2)))
    width = max(2.0, x2 - x1)
    height = max(2.0, y2 - y1)
    margin_x = max(24.0, 0.45 * width)
    margin_y = max(24.0, 0.45 * height)
    crop_x1 = max(0, int(np.floor(x1 - margin_x)))
    crop_y1 = max(0, int(np.floor(y1 - margin_y)))
    crop_x2 = min(image.width, int(np.ceil(x2 + margin_x)))
    crop_y2 = min(image.height, int(np.ceil(y2 + margin_y)))
    cropped = image.crop((crop_x1, crop_y1, crop_x2, crop_y2))
    draw = ImageDraw.Draw(cropped)
    rectangle = (
        int(round(x1 - crop_x1)),
        int(round(y1 - crop_y1)),
        int(round(x2 - crop_x1)),
        int(round(y2 - crop_y1)),
    )
    line_width = max(3, int(round(max(cropped.size) / 160)))
    for offset in range(line_width):
        draw.rectangle(
            (
                rectangle[0] - offset,
                rectangle[1] - offset,
                rectangle[2] + offset,
                rectangle[3] + offset,
            ),
            outline=(255, 0, 0),
            width=1,
        )
    if cropped.width > max_width:
        new_height = max(1, int(round(cropped.height * max_width / cropped.width)))
        cropped = cropped.resize((max_width, new_height), Image.Resampling.LANCZOS)
    return cropped


def raw_label_summary(item: dict[str, Any], limit: int = 8) -> list[tuple[str, int]]:
    labels = [str(value).strip().lower() for value in item.get("class_name") or [] if str(value).strip()]
    return Counter(labels).most_common(limit)


def extent_for_object(item: dict[str, Any]) -> list[float]:
    points = np.asarray(item.get("pcd_np"), dtype=np.float64).reshape(-1, 3)
    points = points[np.all(np.isfinite(points), axis=1)]
    if points.size == 0:
        return [0.0, 0.0, 0.0]
    extent = np.percentile(points, 98.0, axis=0) - np.percentile(points, 2.0, axis=0)
    return np.round(extent, 3).astype(float).tolist()


def classify_object(
    *,
    object_index: int,
    item: dict[str, Any],
    model: str,
    allowed: tuple[str, ...],
    views: int,
    max_image_width: int,
    open_vocabulary: bool,
) -> tuple[str, dict[str, Any]]:
    selected = representative_indices(item, views)
    images = [marked_context_view(item, index, max_image_width) for index in selected]
    raw_labels = raw_label_summary(item)
    extent = extent_for_object(item)
    client = QwenClient(
        prompt=(
            "You are a conservative 3D scene-graph object-label verifier. Each image "
            "shows another observation of one fused 3D instance; the red rectangle is "
            "the target. Use only visible evidence and the supplied noisy metadata. "
            "Return exactly one valid JSON object and no markdown."
        ),
        model=model,
        timeout_sec=120,
        response_format={"type": "json_object"},
    )
    if open_vocabulary:
        prompt = (
            f"Identify ConceptGraphs object {object_index} using an open indoor-object "
            "vocabulary. Every image is meant to show the same fused instance. Name only "
            "the physical object inside the red rectangle, not adjacent furniture. If the "
            "views highlight different objects, mostly background, or insufficient visual "
            "evidence, set object_tag to invalid. Use a concise common-noun phrase; do not "
            "choose from or guess any benchmark target list.\n"
            f"Robust 3D extent in metres (coordinate-axis order): {extent}\n"
            f"Number of fused detections: {int(item.get('num_detections', 0))}\n"
            'Return: {"object_tag":"concise noun phrase or invalid","confidence":0.0,'
            '"description":"short visible evidence","views_consistent":true}'
        )
    else:
        vocabulary = ", ".join(allowed)
        prompt = (
            f"Classify ConceptGraphs object {object_index}. Allowed labels: [{vocabulary}].\n"
            "Definitions: nightstand includes bedside/side tables; shelf includes bookcases "
            "and shelving units; stand means a free-standing storage/display stand or rack, "
            "not a lamp stand and not a nightstand. Use other for every non-target class "
            "(for example lamp, chair, wall, door, sink, sofa, bathtub) and whenever evidence "
            "is insufficient. Do not infer a target merely because it is nearby.\n"
            f"Noisy RAM label counts: {json.dumps(raw_labels, ensure_ascii=False)}\n"
            f"Robust 3D extent in metres (coordinate-axis order): {extent}\n"
            f"Number of fused detections: {int(item.get('num_detections', 0))}\n"
            'Return: {"label":"one allowed label","confidence":0.0,'
            '"description":"short visible evidence","views_consistent":true}'
        )
    raw_response = ""
    parsed: dict[str, Any] | None = None
    for response_attempt in range(1, 3):
        raw_response = client([*images, prompt], verbose=False)
        try:
            parsed = parse_json_object(raw_response)
            break
        except (json.JSONDecodeError, ValueError):
            if response_attempt >= 2:
                raise
    assert parsed is not None
    object_tag = str(parsed.get("object_tag", "")).strip()
    label = (
        open_tag_to_label(object_tag, set(allowed))
        if open_vocabulary
        else normalized_label(parsed.get("label"), set(allowed))
    )
    result = {
        "object_index": object_index,
        "label": label,
        "open_vocabulary_object_tag": object_tag if open_vocabulary else None,
        "confidence": float(parsed.get("confidence", 0.0) or 0.0),
        "description": str(parsed.get("description", "")),
        "views_consistent": bool(parsed.get("views_consistent", False)),
        "representative_detection_indices": selected,
        "representative_frame_indices": [
            int(item.get("image_idx", [index])[index]) for index in selected
        ],
        "raw_label_counts": raw_labels,
        "extent_m": extent,
        "num_detections": int(item.get("num_detections", 0)),
        "raw_response": raw_response,
        "usage": dict(client.last_usage),
    }
    return str(object_index), result


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    with _checkpoint_lock:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="qwen3-vl-flash")
    parser.add_argument("--vocabulary", default=",".join(ALLOWED_DEFAULT))
    parser.add_argument("--views", type=int, default=3)
    parser.add_argument("--max-image-width", type=int, default=720)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-objects", type=int, default=None)
    parser.add_argument(
        "--open-vocabulary",
        action="store_true",
        help=(
            "Request a free-form indoor object tag and map it lexically to the evaluation "
            "taxonomy. This more closely follows ConceptGraphs' caption/refine stage."
        ),
    )
    args = parser.parse_args()

    source = args.input.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    refinement_path = output_dir / "qwen_node_refinement.json"
    with gzip.open(source, "rb") as stream:
        payload = pickle.load(stream)
    objects = list(payload.get("objects") or [])
    if args.max_objects is not None:
        objects = objects[: max(0, int(args.max_objects))]
    allowed = tuple(
        label for label in (item.strip().lower() for item in args.vocabulary.split(",")) if label
    )
    if "other" not in allowed:
        raise ValueError("vocabulary must include 'other'")

    checkpoint: dict[str, Any] = {
        "schema_version": "pbd-ag/conceptgraphs-qwen-refinement/v1",
        "model": args.model,
        "vocabulary": list(allowed),
        "open_vocabulary": bool(args.open_vocabulary),
        "source": str(source),
        "source_sha256": sha256(source),
        "ground_truth_used": False,
        "objects": {},
    }
    if refinement_path.exists():
        previous = json.loads(refinement_path.read_text(encoding="utf-8"))
        if (
            previous.get("source_sha256") == checkpoint["source_sha256"]
            and bool(previous.get("open_vocabulary")) == bool(args.open_vocabulary)
        ):
            checkpoint["objects"].update(previous.get("objects") or {})

    pending = [
        (index, item)
        for index, item in enumerate(objects)
        if str(index) not in checkpoint["objects"]
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as executor:
        futures = {
            executor.submit(
                classify_object,
                object_index=index,
                item=item,
                model=args.model,
                allowed=allowed,
                views=max(1, int(args.views)),
                max_image_width=max(160, int(args.max_image_width)),
                open_vocabulary=bool(args.open_vocabulary),
            ): index
            for index, item in pending
        }
        for future in concurrent.futures.as_completed(futures):
            index = futures[future]
            try:
                key, result = future.result()
            except Exception as exc:
                result = {
                    "object_index": index,
                    "label": "other",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                key = str(index)
            checkpoint["objects"][key] = result
            save_checkpoint(refinement_path, checkpoint)
            print(
                f"[{len(checkpoint['objects'])}/{len(objects)}] object {index}: "
                f"{result.get('label')}",
                flush=True,
            )

    refined_payload = dict(payload)
    refined_objects = list(payload.get("objects") or [])
    for index, item in enumerate(refined_objects):
        result = checkpoint["objects"].get(str(index))
        if result is not None:
            item = dict(item)
            item["class_name"] = [normalized_label(result.get("label"), set(allowed))]
            refined_objects[index] = item
    refined_payload["objects"] = refined_objects
    graph = convert(refined_payload)
    for node in graph["nodes"].values():
        if node.get("source") == "conceptgraphs_official":
            node["source"] = "conceptgraphs_official_geometry_qwen_vl_label_refinement"
    graph["graph_id"] = "conceptgraphs_qwen_vl_adapted"
    prediction_path = output_dir / "scene_graph_prediction.json"
    prediction_path.write_text(
        json.dumps(graph, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    manifest = {
        "schema_version": "pbd-ag/official-baseline-run/v1",
        "method": "conceptgraphs",
        "fidelity": "adapted_official_backend",
        "variant": (
            "official_ram_grounded_sam_clip_geometry_plus_qwen_vl_open_vocab_refinement"
            if args.open_vocabulary
            else "official_ram_grounded_sam_clip_geometry_plus_qwen_vl_closed_vocab_refinement"
        ),
        "official_commit": CONCEPTGRAPHS_COMMIT,
        "original_llava_gpt4_equivalence_claimed": False,
        "official_result": str(source),
        "official_result_sha256": sha256(source),
        "qwen_model": args.model,
        "qwen_vocabulary": list(allowed),
        "qwen_open_vocabulary": bool(args.open_vocabulary),
        "qwen_refined_objects": len(checkpoint["objects"]),
        "converted_scene_graph": str(prediction_path),
        "converted_nodes": len(graph["nodes"]),
        "ground_truth_used": False,
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
