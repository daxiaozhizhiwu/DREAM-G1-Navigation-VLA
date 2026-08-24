#!/usr/bin/env python3
"""Replay canonical posed RGB-D through the pinned official DynaMem core.

Run this script inside the official stretch_ai environment with its ``src`` on
PYTHONPATH. It intentionally bypasses Stretch hardware and preserves DynaMem's
official clear/add and MaskSigLIP feature-memory implementation.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def install_unused_llm_shims() -> None:
    """Avoid importing DynaMem's optional audio/cloud stack for RGB-D replay."""

    llms = types.ModuleType("stretch.llms")
    llms.__path__ = []
    llms.OpenaiClient = type("UnusedOpenaiClient", (), {})
    prompts = types.ModuleType("stretch.llms.prompts")
    prompts.__path__ = []
    prompts.DYNAMEM_VISUAL_GROUNDING_PROMPT = ""
    qwen = types.ModuleType("stretch.llms.qwen_client")
    qwen.Qwen25VLClient = type("UnusedQwen25VLClient", (), {})
    sys.modules.setdefault("stretch.llms", llms)
    sys.modules.setdefault("stretch.llms.prompts", prompts)
    sys.modules.setdefault("stretch.llms.qwen_client", qwen)


install_unused_llm_shims()

from stretch.mapping.voxel.voxel_dynamem import SparseVoxelMap
from stretch.perception.encoders.siglip_encoder import MaskSiglipEncoder


def resolve(episode: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else episode / path


def parse_json_object(text: str) -> dict:
    cleaned = str(text).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match is None:
            raise
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("Qwen response must be a JSON object")
    return value


def observation_image(memory: SparseVoxelMap, obs_id: int, *, max_width: int) -> Image.Image:
    index = int(obs_id) - 1
    if index < 0 or index >= len(memory.observations):
        raise IndexError(f"DynaMem observation id is out of range: {obs_id}")
    rgb = memory.observations[index].rgb
    if isinstance(rgb, torch.Tensor):
        rgb = rgb.detach().cpu().numpy()
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
    if max_width > 0 and image.width > max_width:
        height = max(1, int(round(image.height * max_width / image.width)))
        image = image.resize((max_width, height), Image.Resampling.LANCZOS)
    return image


def qwen_rerank_query(
    memory: SparseVoxelMap,
    query: str,
    *,
    client,
    top_k: int,
    max_image_width: int,
) -> dict:
    obs_ids, points, similarities = memory.find_all_images(
        query,
        max_img_num=max(1, int(top_k)),
    )
    candidate_ids = [int(value) for value in obs_ids.detach().cpu().tolist()]
    candidate_points = points.detach().cpu().numpy().reshape(-1, 3)
    candidate_similarities = similarities.detach().cpu().numpy().reshape(-1)
    images = [
        observation_image(memory, obs_id, max_width=max_image_width)
        for obs_id in candidate_ids
    ]
    numbered_content: list = []
    for index, image in enumerate(images, 1):
        numbered_content.extend([f"Candidate image {index}:", image])
    numbered_content.append(
        (
            f'Target object category: "{query}". Inspect every candidate image. '
            "Select the single image that most clearly contains a real instance of the target, "
            "or select null if none contains it. Do not infer from room type alone. "
            'Return JSON only: {"present": true|false, "selected_image": 1|2|3|null, '
            '"reason": "brief visual evidence"}.'
        )
    )
    raw_response = client(numbered_content)
    parsed = parse_json_object(raw_response)
    selected = parsed.get("selected_image")
    present = bool(parsed.get("present"))
    try:
        selected_index = int(selected) - 1 if selected is not None else -1
    except (TypeError, ValueError):
        selected_index = -1
    if not present or selected_index < 0 or selected_index >= len(candidate_ids):
        selected_index = -1
        present = False
    result = {
        "present": present,
        "similarity": (
            float(candidate_similarities[selected_index])
            if selected_index >= 0
            else (
                float(np.max(candidate_similarities))
                if candidate_similarities.size
                else None
            )
        ),
        "center": (
            candidate_points[selected_index].astype(float).tolist()
            if selected_index >= 0
            else None
        ),
        "selected_observation_id": (
            candidate_ids[selected_index] if selected_index >= 0 else None
        ),
        "candidate_observation_ids": candidate_ids,
        "candidate_similarities": candidate_similarities.astype(float).tolist(),
        "qwen_decision": parsed,
        "qwen_raw_response": raw_response,
        "qwen_usage": dict(client.last_usage),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-depth", type=float, default=5.0)
    parser.add_argument(
        "--feature-height",
        type=int,
        default=270,
        help="MaskSigLIP/depth working height; defaults to a 16:9 downsample.",
    )
    parser.add_argument(
        "--feature-width",
        type=int,
        default=480,
        help="MaskSigLIP/depth working width; defaults to a 16:9 downsample.",
    )
    parser.add_argument("--queries", default="")
    parser.add_argument(
        "--query-threshold",
        type=float,
        default=0.14,
        help="Presence threshold matching the official MaskSigLIP encoder setting.",
    )
    parser.add_argument(
        "--qwen-vl-rerank",
        action="store_true",
        help=(
            "Use Qwen-VL to verify DynaMem's top-k observation images. This is an "
            "adapted official-backend variant, not the official GPT-4o configuration."
        ),
    )
    parser.add_argument("--qwen-model", default="qwen3-vl-flash")
    parser.add_argument("--qwen-top-k", type=int, default=3)
    parser.add_argument("--qwen-max-image-width", type=int, default=960)
    args = parser.parse_args()
    payload = json.loads(args.frame_manifest.expanduser().read_text(encoding="utf-8"))
    episode = Path(payload["episode_dir"])
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    encoder = MaskSiglipEncoder(version="so400m", feature_matching_threshold=0.14, device=args.device)
    memory = SparseVoxelMap(
        resolution=0.05,
        semantic_memory_resolution=0.05,
        local_radius=0.8,
        obs_min_height=0.1,
        obs_max_height=1.8,
        obs_min_density=10,
        grid_resolution=0.1,
        min_depth=0.25,
        max_depth=float(args.max_depth),
        pad_obstacles=0,
        encoder=encoder,
        image_shape=(int(args.feature_height), int(args.feature_width)),
        log=str(output / "official_log"),
    )
    processed = 0
    for frame in payload["frames"][:: max(1, int(args.stride))]:
        bgr = cv2.imread(str(resolve(episode, frame["rgb_path"])), cv2.IMREAD_COLOR)
        depth_mm = cv2.imread(str(resolve(episode, frame["depth_path"])), cv2.IMREAD_UNCHANGED)
        if bgr is None or depth_mm is None:
            raise RuntimeError(f"failed to read frame {frame['frame_index']}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        depth = np.asarray(depth_mm, dtype=np.float32) / 1000.0
        intrinsics = np.asarray(np.load(resolve(episode, frame["intrinsics_path"])), dtype=np.float32)
        pose = np.asarray(np.load(resolve(episode, frame["camera_pose_path"])), dtype=np.float32)
        memory.process_rgbd_images(rgb, depth, intrinsics, pose)
        processed += 1
    points, features, weights, rgb = memory.semantic_memory.get_pointcloud()
    if points is None:
        raise RuntimeError("DynaMem produced an empty semantic memory")
    obs_ids = memory.semantic_memory._obs_counts
    np.savez_compressed(
        output / "dynamem_semantic_memory.npz",
        points=points.detach().cpu().numpy(),
        features=features.detach().cpu().numpy(),
        weights=weights.detach().cpu().numpy(),
        rgb=rgb.detach().cpu().numpy(),
        obs_ids=(
            obs_ids.detach().cpu().numpy()
            if isinstance(obs_ids, torch.Tensor)
            else np.asarray(obs_ids)
        ),
    )
    qwen_client = None
    if args.qwen_vl_rerank:
        from dream.llms.qwen_client import QwenClient

        qwen_client = QwenClient(
            prompt=(
                "You are a conservative visual-grounding verifier. Judge only visible "
                "evidence in the supplied candidate images and return valid JSON."
            ),
            model=args.qwen_model,
            timeout_sec=120,
        )
    query_results = {}
    for query in [item.strip() for item in args.queries.split(",") if item.strip()]:
        if qwen_client is not None:
            query_results[query] = qwen_rerank_query(
                memory,
                query,
                client=qwen_client,
                top_k=args.qwen_top_k,
                max_image_width=args.qwen_max_image_width,
            )
            continue
        alignments = memory.find_alignment_over_model(query)
        if alignments is None or alignments.numel() == 0:
            query_results[query] = {
                "present": False,
                "similarity": None,
                "center": None,
            }
            continue
        flat = alignments.reshape(-1)
        best_index = int(torch.argmax(flat).item())
        similarity = float(flat[best_index].item())
        center = points[best_index].detach().cpu().numpy().reshape(3).astype(float).tolist()
        query_results[query] = {
            "present": bool(similarity >= float(args.query_threshold)),
            "similarity": similarity,
            "center": center,
        }
    manifest = {
        "method": "dynamem",
        "fidelity": (
            "adapted_official_backend"
            if args.qwen_vl_rerank
            else "official"
        ),
        "variant": (
            "official_mask_siglip_plus_qwen_vl_topk_rerank"
            if args.qwen_vl_rerank
            else "official_mask_siglip_feature_similarity"
        ),
        "official_gpt4o_equivalence_claimed": False,
        "processed_frames": processed,
        "semantic_points": int(points.shape[0]),
        "feature_image_shape": [int(args.feature_height), int(args.feature_width)],
        "query_threshold": float(args.query_threshold),
        "qwen_model": args.qwen_model if args.qwen_vl_rerank else None,
        "qwen_top_k": int(args.qwen_top_k) if args.qwen_vl_rerank else None,
        "queries": query_results,
        "ground_truth_used": False,
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
