#!/usr/bin/env python3
"""Run additional Qwen-verified queries on a saved official DynaMem memory.

The replay tool stores the official MaskSigLIP point features, per-point
observation IDs, and the corresponding observation images.  This utility adds
new queries without replaying RGB-D or changing the saved semantic memory.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.llms.qwen_client import QwenClient  # noqa: E402


def parse_json_object(text: str) -> dict[str, Any]:
    cleaned = str(text).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", cleaned)
        if match is None:
            raise
        payload = json.loads(match.group(0))
    if not isinstance(payload, dict):
        raise ValueError("Qwen response must be a JSON object")
    return payload


def top_observation_candidates(
    *,
    points: np.ndarray,
    features: np.ndarray,
    observation_ids: np.ndarray,
    text_feature: np.ndarray,
    top_k: int,
    min_point_count: int = 100,
) -> list[dict[str, Any]]:
    """Mirror DynaMem ``find_all_images`` using serialized point features."""

    feature_norm = np.linalg.norm(features, axis=1, keepdims=True)
    normalized_features = features / np.maximum(feature_norm, 1.0e-12)
    text = text_feature.reshape(-1)
    text = text / max(float(np.linalg.norm(text)), 1.0e-12)
    similarities = normalized_features @ text
    count = min(max(1, int(min_point_count)), similarities.size)
    selected_indices = np.argpartition(similarities, -count)[-count:]
    grouped: dict[int, list[int]] = {}
    flat_observation_ids = observation_ids.reshape(-1)
    for index in selected_indices:
        grouped.setdefault(int(flat_observation_ids[index]), []).append(int(index))
    candidates: list[dict[str, Any]] = []
    for observation_id, indices in grouped.items():
        if observation_id <= 0 or len(indices) <= 2:
            continue
        best_index = max(indices, key=lambda index: float(similarities[index]))
        candidates.append(
            {
                "observation_id": observation_id,
                "similarity": float(similarities[best_index]),
                "center": points[best_index].astype(float).tolist(),
                "supporting_point_count": len(indices),
            }
        )
    candidates.sort(
        key=lambda item: (-float(item["similarity"]), int(item["observation_id"]))
    )
    return candidates[: max(1, int(top_k))]


def load_observation_image(log_dir: Path, observation_id: int, max_width: int) -> Image.Image:
    jpeg = log_dir / f"rgb{observation_id}.jpg"
    array_path = log_dir / f"rgb{observation_id}.npy"
    if jpeg.is_file():
        image = Image.open(jpeg).convert("RGB")
    elif array_path.is_file():
        image = Image.fromarray(np.load(array_path).astype(np.uint8), mode="RGB")
    else:
        raise FileNotFoundError(
            f"No DynaMem observation image for ID {observation_id}: {log_dir}"
        )
    if max_width > 0 and image.width > max_width:
        height = max(1, int(round(image.height * max_width / image.width)))
        image = image.resize((max_width, height), Image.Resampling.LANCZOS)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-manifest", required=True, type=Path)
    parser.add_argument("--memory", required=True, type=Path)
    parser.add_argument("--official-log", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--model", default="qwen3-vl-flash")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-image-width", type=int, default=960)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from stretch.perception.encoders.siglip_encoder import MaskSiglipEncoder

    output = args.output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    resume_from = output if output.is_file() else args.input_manifest.expanduser()
    payload = json.loads(resume_from.read_text(encoding="utf-8"))
    saved = np.load(args.memory.expanduser())
    points = np.asarray(saved["points"], dtype=np.float32)
    features = np.asarray(saved["features"], dtype=np.float32)
    observation_ids = np.asarray(saved["obs_ids"]).reshape(-1)
    if points.shape[0] != features.shape[0] or points.shape[0] != observation_ids.shape[0]:
        raise ValueError("Saved DynaMem point, feature, and observation arrays do not align")

    encoder = MaskSiglipEncoder(
        version="so400m",
        feature_matching_threshold=0.14,
        device=args.device,
    )
    client = QwenClient(
        prompt=(
            "You are a conservative visual-grounding verifier. Judge only visible "
            "evidence in the supplied candidate images and return valid JSON."
        ),
        model=args.model,
        timeout_sec=120,
        response_format={"type": "json_object"},
    )
    added_queries: dict[str, Any] = {}
    for query in [item.strip() for item in args.queries.split(",") if item.strip()]:
        existing = (payload.get("queries") or {}).get(query)
        if isinstance(existing, dict) and existing.get("qwen_decision") is not None:
            print(f"[resume] {query}: already verified")
            continue
        text_feature = encoder.encode_text(query).detach().cpu().numpy().reshape(-1)
        candidates = top_observation_candidates(
            points=points,
            features=features,
            observation_ids=observation_ids,
            text_feature=text_feature,
            top_k=args.top_k,
        )
        content: list[Any] = []
        for index, candidate in enumerate(candidates, 1):
            content.extend(
                [
                    f"Candidate image {index}:",
                    load_observation_image(
                        args.official_log.expanduser(),
                        int(candidate["observation_id"]),
                        args.max_image_width,
                    ),
                ]
            )
        content.append(
            (
                f'Target object category: "{query}". Inspect every candidate image. '
                "Select the single image that most clearly contains a real instance of the "
                "target, or select null if none contains it. Do not infer from room type "
                'alone. Return JSON only: {"present": true|false, '
                '"selected_image": 1|2|3|null, "reason": "brief visual evidence"}.'
            )
        )
        raw_response = ""
        decision: dict[str, Any] | None = None
        for response_attempt in range(1, 3):
            raw_response = client(content)
            try:
                decision = parse_json_object(raw_response)
                break
            except (json.JSONDecodeError, ValueError) as exc:
                if response_attempt >= 2:
                    raise RuntimeError(
                        f"Qwen returned malformed JSON twice for query {query!r}"
                    ) from exc
                print(
                    f"[Qwen JSON retry] {query}: malformed response "
                    f"({type(exc).__name__}); retrying once",
                    file=sys.stderr,
                    flush=True,
                )
        assert decision is not None
        try:
            selected_index = int(decision.get("selected_image")) - 1
        except (TypeError, ValueError):
            selected_index = -1
        present = bool(decision.get("present")) and 0 <= selected_index < len(candidates)
        selected = candidates[selected_index] if present else None
        added_queries[query] = {
            "present": present,
            "similarity": selected["similarity"] if selected else None,
            "center": selected["center"] if selected else None,
            "selected_observation_id": (
                selected["observation_id"] if selected else None
            ),
            "candidate_observation_ids": [
                item["observation_id"] for item in candidates
            ],
            "candidate_similarities": [
                item["similarity"] for item in candidates
            ],
            "qwen_decision": decision,
            "qwen_raw_response": raw_response,
            "qwen_usage": dict(client.last_usage),
        }
        # Save after every query so a transient API failure never discards
        # successful, billable calls made earlier in a long query list.
        payload.setdefault("queries", {}).update({query: added_queries[query]})
        payload["fidelity"] = "adapted_official_backend"
        payload["variant"] = "official_mask_siglip_saved_memory_plus_qwen_vl_topk_rerank"
        payload["qwen_model"] = args.model
        payload["qwen_top_k"] = int(args.top_k)
        payload["saved_memory_reused_for_additional_queries"] = True
        prior_queries = set(payload.get("additional_queries") or [])
        payload["additional_queries"] = sorted(prior_queries | set(added_queries))
        payload["ground_truth_used"] = False
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(output)

    existing_queries = dict(payload.get("queries") or {})
    existing_queries.update(added_queries)
    payload["queries"] = existing_queries
    payload["fidelity"] = "adapted_official_backend"
    payload["variant"] = "official_mask_siglip_saved_memory_plus_qwen_vl_topk_rerank"
    payload["qwen_model"] = args.model
    payload["qwen_top_k"] = int(args.top_k)
    payload["saved_memory_reused_for_additional_queries"] = True
    payload["additional_queries"] = sorted(added_queries)
    payload["ground_truth_used"] = False
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    print(json.dumps(added_queries, ensure_ascii=False, indent=2))
    print(output.resolve())


if __name__ == "__main__":
    main()
