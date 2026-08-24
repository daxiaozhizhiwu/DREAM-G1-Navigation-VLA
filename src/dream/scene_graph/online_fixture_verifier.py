from __future__ import annotations

import json
import re
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from PIL import Image, ImageDraw

from dream.scene_graph.instance_extractor import canonical_class_name


ONLINE_FIXTURE_VERIFY_PROMPT = """
You are the semantic verification gate for an indoor robot's online 3D scene graph.

The image contains one red rectangle. Classify only the physical fixture covered by
that rectangle, using the surrounding scene only as context. Infer the category from
visible instance geometry and function. A generic visual cue such as a horizontal
surface, vertical plane, or repeated storage compartments is not sufficient by itself
to choose a class.

Return exactly one JSON object and no markdown:
{
  "is_large_fixture": true or false,
  "is_single_fixture": true or false,
  "label": "one label from the supplied list",
  "confidence": 0.0 to 1.0,
  "reason": "one short visual reason"
}

Set "is_single_fixture" to false when the red rectangle spans several physical
objects, a mixed wall/furniture region, or mostly background. A label is valid
only when the rectangle tightly represents one fixture instance. Classify from
visible shape and function rather than room context or class frequency.
"""


@dataclass(frozen=True)
class OnlineFixtureVerificationConfig:
    enabled: bool = False
    model: str = "qwen3-vl-flash"
    base_url: str | None = None
    classification_labels: tuple[str, ...] = ()
    authoritative_labels: tuple[str, ...] = ()
    min_confidence: float = 0.62
    min_positive_views: int = 1
    max_negative_views: int = 2
    max_calls_per_check: int = 2
    crop_padding_px: int = 36
    max_image_side: int = 960
    required_image_margin_ratio: float = 0.04
    timeout_sec: int = 60
    selective: bool = True
    direct_accept_min_confirmations: int = 4
    direct_accept_min_confidence: float = 0.12
    direct_accept_min_score_margin: float = 0.015
    max_total_attempts_per_track: int = 2
    max_inflight_calls: int = 1


def _normalise_label(value: Any) -> str:
    text = str(value or "").strip().lower().replace("_", " ").replace("-", " ")
    return canonical_class_name(re.sub(r"\s+", " ", text))


def parse_online_fixture_response(
    response: str,
    *,
    classification_labels: Iterable[str],
) -> dict[str, Any]:
    text = str(response or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    try:
        payload = json.loads(match.group(0) if match else text)
    except (json.JSONDecodeError, AttributeError):
        return {
            "valid": False,
            "is_large_fixture": None,
            "label": "none",
            "confidence": 0.0,
            "reason": "invalid_json",
        }
    if not isinstance(payload, dict):
        return {
            "valid": False,
            "is_large_fixture": None,
            "label": "none",
            "confidence": 0.0,
            "reason": "response_not_object",
        }
    raw_answer = payload.get("is_large_fixture")
    if isinstance(raw_answer, str):
        lowered = raw_answer.strip().lower()
        answer = True if lowered in {"true", "yes", "1"} else (
            False if lowered in {"false", "no", "0"} else None
        )
    else:
        answer = raw_answer if isinstance(raw_answer, bool) else None
    raw_single = payload.get("is_single_fixture")
    if isinstance(raw_single, str):
        lowered = raw_single.strip().lower()
        single_fixture = True if lowered in {"true", "yes", "1"} else (
            False if lowered in {"false", "no", "0"} else None
        )
    else:
        single_fixture = (
            raw_single if isinstance(raw_single, bool) else None
        )
    label = _normalise_label(payload.get("label"))
    allowed = {_normalise_label(value) for value in classification_labels}
    if label not in allowed:
        label = "none"
    try:
        confidence = float(payload.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = float(np.clip(confidence, 0.0, 1.0))
    return {
        "valid": answer is not None and single_fixture is not None,
        "is_large_fixture": answer,
        "is_single_fixture": single_fixture,
        "label": label,
        "confidence": confidence,
        "reason": str(payload.get("reason") or "").strip(),
    }


def _bbox_surface_samples(
    bbox_min: Iterable[float],
    bbox_max: Iterable[float],
    samples_per_axis: int = 5,
) -> np.ndarray:
    minimum = np.asarray(list(bbox_min), dtype=np.float64).reshape(3)
    maximum = np.asarray(list(bbox_max), dtype=np.float64).reshape(3)
    axes = [
        np.linspace(minimum[index], maximum[index], max(2, samples_per_axis))
        for index in range(3)
    ]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape((-1, 3))
    boundary = np.any(
        np.isclose(grid, minimum.reshape((1, 3)), atol=1e-7)
        | np.isclose(grid, maximum.reshape((1, 3)), atol=1e-7),
        axis=1,
    )
    return grid[boundary]


def project_fixture_bbox(
    candidate: dict[str, Any],
    *,
    image_size: tuple[int, int],
    intrinsics: np.ndarray,
    camera_pose: np.ndarray,
    min_projected_points: int = 4,
) -> list[int] | None:
    try:
        points = _bbox_surface_samples(
            candidate["bbox_min"],
            candidate["bbox_max"],
        )
        k = np.asarray(intrinsics, dtype=np.float64).reshape((3, 3))
        pose = np.asarray(camera_pose, dtype=np.float64).reshape((4, 4))
        camera_from_world = np.linalg.inv(pose)
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
        return None
    points_h = np.concatenate(
        [points, np.ones((points.shape[0], 1), dtype=np.float64)],
        axis=1,
    )
    camera_points = (camera_from_world @ points_h.T).T[:, :3]
    positive = camera_points[:, 2] > 1e-3
    if int(np.count_nonzero(positive)) < min_projected_points:
        return None
    camera_points = camera_points[positive]
    projected_h = (k @ camera_points.T).T
    projected = projected_h[:, :2] / camera_points[:, 2:3]
    width, height = image_size
    finite = np.isfinite(projected).all(axis=1)
    inside = (
        finite
        & (projected[:, 0] >= 0)
        & (projected[:, 0] < width)
        & (projected[:, 1] >= 0)
        & (projected[:, 1] < height)
    )
    projected = projected[inside]
    if projected.shape[0] < min_projected_points:
        return None
    x1, y1 = np.floor(projected.min(axis=0)).astype(int)
    x2, y2 = np.ceil(projected.max(axis=0)).astype(int)
    x1 = int(np.clip(x1, 0, max(0, width - 1)))
    y1 = int(np.clip(y1, 0, max(0, height - 1)))
    x2 = int(np.clip(x2, x1 + 1, width))
    y2 = int(np.clip(y2, y1 + 1, height))
    if (x2 - x1) * (y2 - y1) < 64:
        return None
    return [x1, y1, x2, y2]


def draw_fixture_verification_crop(
    image: Image.Image,
    bbox_xyxy: list[int],
    *,
    label: str,
    padding_px: int = 36,
    max_image_side: int = 960,
) -> Image.Image:
    image = image.convert("RGB")
    width, height = image.size
    x1, y1, x2, y2 = bbox_xyxy
    padding = max(0, int(padding_px))
    crop_box = (
        max(0, x1 - padding),
        max(0, y1 - padding),
        min(width, x2 + padding),
        min(height, y2 + padding),
    )
    crop = image.crop(crop_box)
    local_bbox = [
        x1 - crop_box[0],
        y1 - crop_box[1],
        x2 - crop_box[0],
        y2 - crop_box[1],
    ]
    if max_image_side > 0 and max(crop.size) > max_image_side:
        scale = float(max_image_side) / float(max(crop.size))
        crop = crop.resize(
            (
                max(1, int(round(crop.size[0] * scale))),
                max(1, int(round(crop.size[1] * scale))),
            ),
            resample=Image.Resampling.LANCZOS,
        )
        local_bbox = [int(round(value * scale)) for value in local_bbox]
    draw = ImageDraw.Draw(crop)
    thickness = max(3, max(crop.size) // 200)
    for offset in range(thickness):
        draw.rectangle(
            [
                local_bbox[0] - offset,
                local_bbox[1] - offset,
                local_bbox[2] + offset,
                local_bbox[3] + offset,
            ],
            outline=(255, 0, 0),
        )
    # Deliberately hide the upstream proposal from the independent verifier.
    # Showing "SigLIP proposal: checkout counter" produced confirmation bias
    # on visually similar retail islands.
    caption = "candidate region"
    text_bbox = draw.textbbox((0, 0), caption)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    text_x = max(0, min(local_bbox[0], crop.size[0] - text_width - 6))
    text_y = max(0, local_bbox[1] - text_height - 8)
    draw.rectangle(
        [text_x, text_y, text_x + text_width + 6, text_y + text_height + 6],
        fill=(255, 0, 0),
    )
    draw.text((text_x + 3, text_y + 3), caption, fill=(255, 255, 255))
    return crop


def draw_fixture_verification_full_frame(
    image: Image.Image,
    bbox_xyxy: list[int],
    *,
    max_image_side: int = 960,
) -> Image.Image:
    annotated = image.convert("RGB").copy()
    width, height = annotated.size
    bbox = [int(value) for value in bbox_xyxy]
    if max_image_side > 0 and max(annotated.size) > max_image_side:
        scale = float(max_image_side) / float(max(annotated.size))
        annotated = annotated.resize(
            (
                max(1, int(round(width * scale))),
                max(1, int(round(height * scale))),
            ),
            resample=Image.Resampling.LANCZOS,
        )
        bbox = [int(round(value * scale)) for value in bbox]
    draw = ImageDraw.Draw(annotated)
    thickness = max(3, max(annotated.size) // 200)
    for offset in range(thickness):
        draw.rectangle(
            [
                bbox[0] - offset,
                bbox[1] - offset,
                bbox[2] + offset,
                bbox[3] + offset,
            ],
            outline=(255, 0, 0),
        )
    caption = "candidate region"
    text_bbox = draw.textbbox((0, 0), caption)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]
    text_x = max(0, min(bbox[0], annotated.size[0] - text_width - 6))
    text_y = max(0, bbox[1] - text_height - 8)
    draw.rectangle(
        [text_x, text_y, text_x + text_width + 6, text_y + text_height + 6],
        fill=(255, 0, 0),
    )
    draw.text((text_x + 3, text_y + 3), caption, fill=(255, 255, 255))
    return annotated


def build_online_fixture_client(config: OnlineFixtureVerificationConfig):
    from dream.llms.qwen_client import QwenClient

    return QwenClient(
        prompt=ONLINE_FIXTURE_VERIFY_PROMPT,
        model=config.model,
        base_url=config.base_url,
        timeout_sec=config.timeout_sec,
        max_retries=2,
        response_format={"type": "json_object"},
    )


def _source_observation_ids(candidate: dict[str, Any]) -> list[int]:
    values = candidate.get("source_obs_ids")
    raw = values if isinstance(values, (list, tuple, set)) else []
    result: set[int] = set()
    for value in raw:
        try:
            obs_id = int(value)
        except (TypeError, ValueError):
            continue
        if obs_id >= 0:
            result.add(obs_id)
    try:
        latest = int(candidate.get("latest_source_obs_id", -1))
    except (TypeError, ValueError):
        latest = -1
    if latest >= 0:
        result.add(latest)
    return sorted(result, reverse=True)


def _load_annotated_evidence(
    candidate: dict[str, Any],
    *,
    runtime_dirs: dict[str, Path],
    config: OnlineFixtureVerificationConfig,
    newer_than_obs_id: int,
) -> tuple[int, Image.Image, Image.Image, list[int]] | None:
    for obs_id in _source_observation_ids(candidate):
        if obs_id <= int(newer_than_obs_id):
            continue
        stem = f"{obs_id:06d}"
        rgb_path = runtime_dirs["rgb"] / f"{stem}.png"
        intrinsics_path = runtime_dirs["intrinsics"] / f"{stem}.npy"
        camera_pose_path = runtime_dirs["camera_pose"] / f"{stem}.npy"
        if not (
            rgb_path.is_file()
            and intrinsics_path.is_file()
            and camera_pose_path.is_file()
        ):
            continue
        try:
            with Image.open(rgb_path) as opened:
                image = opened.convert("RGB")
            intrinsics = np.load(intrinsics_path)
            camera_pose = np.load(camera_pose_path)
        except (OSError, ValueError):
            continue
        bbox = project_fixture_bbox(
            candidate,
            image_size=image.size,
            intrinsics=intrinsics,
            camera_pose=camera_pose,
        )
        if bbox is None:
            continue
        margin_x = float(config.required_image_margin_ratio) * image.size[0]
        margin_y = float(config.required_image_margin_ratio) * image.size[1]
        if (
            bbox[0] < margin_x
            or bbox[1] < margin_y
            or bbox[2] > image.size[0] - margin_x
            or bbox[3] > image.size[1] - margin_y
        ):
            continue
        full_frame = draw_fixture_verification_full_frame(
            image,
            bbox,
            max_image_side=config.max_image_side,
        )
        crop = draw_fixture_verification_crop(
            image,
            bbox,
            label=str(candidate.get("class_name") or "fixture"),
            padding_px=config.crop_padding_px,
            max_image_side=config.max_image_side,
        )
        return obs_id, full_frame, crop, bbox
    return None


def _sensor_consensus_state(
    candidate: dict[str, Any],
    *,
    config: OnlineFixtureVerificationConfig,
    min_confirmations: int,
    frame_count: int,
) -> dict[str, Any] | None:
    """Accept only stable, well-separated sensor hypotheses without a VLM call."""

    if not config.selective:
        return None
    required_confirmations = max(
        int(min_confirmations),
        int(config.direct_accept_min_confirmations),
    )
    if int(candidate.get("seen_checks", 0)) < required_confirmations:
        return None
    if float(candidate.get("confidence", 0.0)) < float(
        config.direct_accept_min_confidence
    ):
        return None
    if float(candidate.get("mean_score_margin", 0.0)) < float(
        config.direct_accept_min_score_margin
    ):
        return None
    proposed = _normalise_label(candidate.get("class_name"))
    authoritative = {
        _normalise_label(value) for value in config.authoritative_labels
    }
    if proposed not in authoritative:
        return None
    return {
        "schema_version": "dream/online_fixture_vlm_verification/v2",
        "status": "sensor_accepted",
        "verified_class_name": proposed,
        "reason": "stable_high_confidence_sensor_consensus",
        "model": None,
        "min_confidence": float(config.min_confidence),
        "min_positive_views": int(config.min_positive_views),
        "attempt_count": 0,
        "positive_view_count": 0,
        "valid_response_count": 0,
        "negative_view_count": 0,
        "accepted_at_frame": int(frame_count),
        "sensor_consensus": {
            "seen_checks": int(candidate.get("seen_checks", 0)),
            "confidence": float(candidate.get("confidence", 0.0)),
            "mean_score_margin": float(
                candidate.get("mean_score_margin", 0.0)
            ),
            "required_confirmations": int(required_confirmations),
            "minimum_confidence": float(
                config.direct_accept_min_confidence
            ),
            "minimum_score_margin": float(
                config.direct_accept_min_score_margin
            ),
        },
        "ground_truth_used": False,
    }


def verify_online_fixture_tracks(
    candidates: list[dict[str, Any]],
    *,
    runtime_dirs: dict[str, Path],
    config: OnlineFixtureVerificationConfig,
    client: Callable[[list[Any]], str],
    frame_count: int,
    min_confirmations: int,
) -> list[dict[str, Any]]:
    """Mutate stable tracks with an auditable, cached online VLM verdict."""

    if not config.enabled:
        return []
    authoritative = {
        _normalise_label(value) for value in config.authoritative_labels
    }
    classification = tuple(
        dict.fromkeys(
            [
                *(_normalise_label(value) for value in config.classification_labels),
                "none",
            ]
        )
    )
    reports: list[dict[str, Any]] = []
    calls = 0
    ordered = sorted(
        candidates,
        key=lambda item: (
            -int(item.get("seen_checks", 0)),
            -float(item.get("mean_score_margin", 0.0)),
            -float(item.get("confidence", 0.0)),
            str(item.get("object_id") or ""),
        ),
    )
    for candidate in ordered:
        if int(candidate.get("seen_checks", 0)) < max(1, int(min_confirmations)):
            continue
        state = candidate.get("online_vlm_verification")
        state = dict(state) if isinstance(state, dict) else {}
        if state.get("status") in {
            "accepted",
            "sensor_accepted",
            "rejected",
            "exhausted",
        }:
            continue
        sensor_state = _sensor_consensus_state(
            candidate,
            config=config,
            min_confirmations=min_confirmations,
            frame_count=frame_count,
        )
        if sensor_state is not None:
            candidate["online_vlm_verification"] = sensor_state
            reports.append(
                {
                    "object_id": candidate.get("object_id"),
                    "sensor_class_name": candidate.get("class_name"),
                    **sensor_state,
                }
            )
            continue
        if calls >= max(0, int(config.max_calls_per_check)):
            break
        attempts = list(state.get("attempts") or [])
        if len(attempts) >= max(1, int(config.max_total_attempts_per_track)):
            state.update(
                {
                    "schema_version": "dream/online_fixture_vlm_verification/v2",
                    "status": "exhausted",
                    "reason": "maximum_cached_vlm_attempts_reached",
                    "attempt_count": len(attempts),
                    "ground_truth_used": False,
                }
            )
            candidate["online_vlm_verification"] = state
            reports.append(
                {
                    "object_id": candidate.get("object_id"),
                    "sensor_class_name": candidate.get("class_name"),
                    **state,
                }
            )
            continue
        last_obs_id = max(
            (
                int(item.get("source_obs_id", -1))
                for item in attempts
                if isinstance(item, dict)
            ),
            default=-1,
        )
        evidence = _load_annotated_evidence(
            candidate,
            runtime_dirs=runtime_dirs,
            config=config,
            newer_than_obs_id=last_obs_id,
        )
        if evidence is None:
            state.update(
                {
                    "status": "pending",
                    "reason": "no_new_projectable_source_view",
                    "ground_truth_used": False,
                }
            )
            candidate["online_vlm_verification"] = state
            continue
        obs_id, annotated_full, annotated_crop, bbox = evidence
        proposed = _normalise_label(candidate.get("class_name"))
        user_text = (
            f"Allowed labels: {', '.join(classification)}. "
            "Independently classify the fixture inside the red rectangle. "
            "The upstream model's proposed label is intentionally hidden. "
            "Use 'none' when it is not one of the listed fixtures."
        )
        attempt: dict[str, Any] = {
            "frame": int(frame_count),
            "source_obs_id": int(obs_id),
            "bbox_xyxy": [int(value) for value in bbox],
            "proposed_class_name": proposed,
            "ground_truth_used": False,
        }
        debug_dir = runtime_dirs["rgb"].parent / "online_fixture_vlm_debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        safe_object_id = re.sub(
            r"[^A-Za-z0-9_.-]+",
            "_",
            str(candidate.get("object_id") or "fixture"),
        )
        debug_stem = (
            f"{safe_object_id}_obs_{obs_id:06d}_attempt_{len(attempts) + 1:02d}"
        )
        debug_full_path = debug_dir / f"{debug_stem}_full.png"
        debug_crop_path = debug_dir / f"{debug_stem}_crop.png"
        annotated_full.save(debug_full_path)
        annotated_crop.save(debug_crop_path)
        attempt["debug_full_image_path"] = str(debug_full_path)
        attempt["debug_crop_image_path"] = str(debug_crop_path)
        try:
            response = client(
                [
                    annotated_full,
                    annotated_crop,
                    (
                        "First image: full-scene context. Second image: close "
                        f"crop of the same red rectangle. {user_text}"
                    ),
                ]
            )
            parsed = parse_online_fixture_response(
                str(response),
                classification_labels=classification,
            )
            attempt["result"] = parsed
            if not parsed.get("valid"):
                attempt["raw_response_excerpt"] = str(response)[:1000]
        except Exception as exc:  # network/model failures remain pending
            attempt["result"] = {
                "valid": False,
                "reason": f"{type(exc).__name__}: {exc}",
            }
        attempts.append(attempt)
        calls += 1
        valid_results = [
            item.get("result") or {}
            for item in attempts
            if isinstance(item, dict)
            and isinstance(item.get("result"), dict)
            and bool(item["result"].get("valid"))
        ]
        accepted_results = [
            result
            for result in valid_results
            if result.get("is_single_fixture") is True
            and bool(result.get("is_large_fixture"))
            and _normalise_label(result.get("label")) in authoritative
            and float(result.get("confidence", 0.0)) >= config.min_confidence
        ]
        negative_results = [
            result
            for result in valid_results
            if (
                result.get("is_single_fixture") is False
                or not bool(result.get("is_large_fixture"))
                or _normalise_label(result.get("label")) not in authoritative
            )
            and float(result.get("confidence", 0.0)) >= config.min_confidence
        ]
        if len(accepted_results) >= max(1, int(config.min_positive_views)):
            best = max(
                accepted_results,
                key=lambda result: float(result.get("confidence", 0.0)),
            )
            status = "accepted"
            verified_class = _normalise_label(best.get("label"))
            reason = "vlm_confirmed_authoritative_fixture"
        elif len(negative_results) >= max(1, int(config.max_negative_views)):
            status = "rejected"
            verified_class = "none"
            reason = "vlm_rejected_after_independent_views"
        else:
            status = "pending"
            verified_class = ""
            reason = "awaiting_additional_independent_view"
        state = {
            "schema_version": "dream/online_fixture_vlm_verification/v2",
            "status": status,
            "verified_class_name": verified_class,
            "reason": reason,
            "model": config.model,
            "min_confidence": float(config.min_confidence),
            "min_positive_views": int(config.min_positive_views),
            "attempt_count": len(attempts),
            "positive_view_count": len(accepted_results),
            "valid_response_count": len(valid_results),
            "negative_view_count": len(negative_results),
            "attempts": attempts,
            "ground_truth_used": False,
        }
        candidate["online_vlm_verification"] = state
        reports.append(
            {
                "object_id": candidate.get("object_id"),
                "sensor_class_name": candidate.get("class_name"),
                **state,
            }
        )
    return reports


class OnlineFixtureVerifierRuntime:
    """Non-blocking, bounded VLM verification with per-track result caching."""

    def __init__(
        self,
        *,
        runtime_dirs: dict[str, Path],
        config: OnlineFixtureVerificationConfig,
        client: Callable[[list[Any]], str],
    ) -> None:
        self.runtime_dirs = runtime_dirs
        self.config = config
        self.client = client
        self.executor = ThreadPoolExecutor(
            max_workers=max(1, int(config.max_inflight_calls)),
            thread_name_prefix="dream-fixture-vlm",
        )
        self.pending: dict[str, tuple[Future[list[dict[str, Any]]], dict[str, Any]]] = {}
        self.completed_cache: dict[str, dict[str, Any]] = {}
        self.closed = False

    def _collect(
        self,
        candidates_by_id: dict[str, dict[str, Any]],
        *,
        wait: bool,
    ) -> list[dict[str, Any]]:
        reports: list[dict[str, Any]] = []
        for track_id, (future, candidate_copy) in list(self.pending.items()):
            if not wait and not future.done():
                continue
            try:
                future.result(timeout=None if wait else 0.0)
                state = dict(
                    candidate_copy.get("online_vlm_verification") or {}
                )
            except Exception as exc:
                state = {
                    "schema_version": "dream/online_fixture_vlm_verification/v2",
                    "status": "pending",
                    "reason": f"async_{type(exc).__name__}: {exc}",
                    "attempt_count": int(
                        (
                            candidate_copy.get("online_vlm_verification")
                            or {}
                        ).get("attempt_count", 0)
                    ),
                    "ground_truth_used": False,
                }
            self.completed_cache[track_id] = state
            self.pending.pop(track_id, None)

        for track_id, state in list(self.completed_cache.items()):
            candidate = candidates_by_id.get(track_id)
            if candidate is None:
                continue
            candidate["online_vlm_verification"] = dict(state)
            reports.append(
                {
                    "object_id": track_id,
                    "sensor_class_name": candidate.get("class_name"),
                    **state,
                }
            )
            self.completed_cache.pop(track_id, None)
        return reports

    def update(
        self,
        candidates: list[dict[str, Any]],
        *,
        frame_count: int,
        min_confirmations: int,
    ) -> list[dict[str, Any]]:
        if self.closed or not self.config.enabled:
            return []
        candidates_by_id = {
            str(candidate.get("object_id") or ""): candidate
            for candidate in candidates
            if str(candidate.get("object_id") or "")
        }
        reports = self._collect(candidates_by_id, wait=False)

        for candidate in candidates:
            state = candidate.get("online_vlm_verification")
            state = dict(state) if isinstance(state, dict) else {}
            if state.get("status") in {
                "accepted",
                "sensor_accepted",
                "rejected",
                "exhausted",
            }:
                continue
            sensor_state = _sensor_consensus_state(
                candidate,
                config=self.config,
                min_confirmations=min_confirmations,
                frame_count=frame_count,
            )
            if sensor_state is None:
                continue
            candidate["online_vlm_verification"] = sensor_state
            reports.append(
                {
                    "object_id": candidate.get("object_id"),
                    "sensor_class_name": candidate.get("class_name"),
                    **sensor_state,
                }
            )

        capacity = max(0, int(self.config.max_inflight_calls) - len(self.pending))
        if capacity <= 0:
            return reports
        ordered = sorted(
            candidates,
            key=lambda item: (
                -int(item.get("seen_checks", 0)),
                -float(item.get("mean_score_margin", 0.0)),
                -float(item.get("confidence", 0.0)),
                str(item.get("object_id") or ""),
            ),
        )
        for candidate in ordered:
            if capacity <= 0:
                break
            track_id = str(candidate.get("object_id") or "")
            if not track_id or track_id in self.pending:
                continue
            if int(candidate.get("seen_checks", 0)) < max(
                1, int(min_confirmations)
            ):
                continue
            state = candidate.get("online_vlm_verification")
            state = dict(state) if isinstance(state, dict) else {}
            if state.get("status") in {
                "accepted",
                "sensor_accepted",
                "rejected",
                "exhausted",
                "in_flight",
            }:
                continue
            attempts = list(state.get("attempts") or [])
            if len(attempts) >= max(
                1, int(self.config.max_total_attempts_per_track)
            ):
                state.update(
                    {
                        "schema_version": (
                            "dream/online_fixture_vlm_verification/v2"
                        ),
                        "status": "exhausted",
                        "reason": "maximum_cached_vlm_attempts_reached",
                        "attempt_count": len(attempts),
                        "ground_truth_used": False,
                    }
                )
                candidate["online_vlm_verification"] = state
                reports.append(
                    {
                        "object_id": track_id,
                        "sensor_class_name": candidate.get("class_name"),
                        **state,
                    }
                )
                continue
            candidate_copy = {
                **candidate,
                "online_vlm_verification": state,
            }
            async_config = OnlineFixtureVerificationConfig(
                **{
                    **self.config.__dict__,
                    "max_calls_per_check": 1,
                    "selective": False,
                }
            )
            future = self.executor.submit(
                verify_online_fixture_tracks,
                [candidate_copy],
                runtime_dirs=self.runtime_dirs,
                config=async_config,
                client=self.client,
                frame_count=frame_count,
                min_confirmations=min_confirmations,
            )
            self.pending[track_id] = (future, candidate_copy)
            candidate["online_vlm_verification"] = {
                **state,
                "schema_version": "dream/online_fixture_vlm_verification/v2",
                "status": "in_flight",
                "reason": "asynchronous_vlm_request_submitted",
                "submitted_at_frame": int(frame_count),
                "ground_truth_used": False,
            }
            capacity -= 1
        return reports

    def close(
        self,
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if self.closed:
            return []
        candidates_by_id = {
            str(candidate.get("object_id") or ""): candidate
            for candidate in candidates
            if str(candidate.get("object_id") or "")
        }
        reports = self._collect(candidates_by_id, wait=True)
        self.executor.shutdown(wait=True, cancel_futures=False)
        self.closed = True
        return reports


def authoritative_online_fixture_candidates(
    candidates: Iterable[dict[str, Any]],
    *,
    verification_enabled: bool,
    rejected_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    rejected_ids = rejected_ids or set()
    accepted: list[dict[str, Any]] = []
    for source in candidates:
        object_id = str(source.get("object_id") or "")
        if object_id in rejected_ids:
            continue
        if not verification_enabled:
            accepted.append(dict(source))
            continue
        state = source.get("online_vlm_verification")
        if not isinstance(state, dict) or state.get("status") not in {
            "accepted",
            "sensor_accepted",
        }:
            continue
        verified_class = _normalise_label(state.get("verified_class_name"))
        if not verified_class or verified_class == "none":
            continue
        item = dict(source)
        item["sensor_class_name"] = str(source.get("class_name") or "")
        item["class_name"] = verified_class
        item["semantic_confirmation"] = {
            "method": (
                "temporal_sensor_consensus"
                if state.get("status") == "sensor_accepted"
                else "online_crop_vlm"
            ),
            "status": state.get("status"),
            "model": state.get("model"),
            "ground_truth_used": False,
        }
        accepted.append(item)

    # Suppress a second accepted track only when its same-class footprint
    # substantially overlaps a stronger track. This runs before graph/queue
    # publication, so two semantic fragments of one table cannot trigger two
    # inspections while adjacent physical tables remain independent.
    ranked = sorted(
        accepted,
        key=lambda item: (
            -int(item.get("seen_checks", 0)),
            -int(item.get("num_points", 0)),
            -float(item.get("confidence", 0.0)),
            str(item.get("object_id") or ""),
        ),
    )
    kept: list[dict[str, Any]] = []
    for item in ranked:
        try:
            item_min = np.asarray(item["bbox_min"], dtype=np.float64)[:2]
            item_max = np.asarray(item["bbox_max"], dtype=np.float64)[:2]
            item_center = np.asarray(item["center"], dtype=np.float64)[:2]
        except (KeyError, TypeError, ValueError):
            kept.append(item)
            continue
        duplicate_of: dict[str, Any] | None = None
        item_area = float(np.prod(np.maximum(item_max - item_min, 0.0)))
        for canonical in kept:
            if _normalise_label(canonical.get("class_name")) != _normalise_label(
                item.get("class_name")
            ):
                continue
            try:
                canonical_min = np.asarray(
                    canonical["bbox_min"], dtype=np.float64
                )[:2]
                canonical_max = np.asarray(
                    canonical["bbox_max"], dtype=np.float64
                )[:2]
                canonical_center = np.asarray(
                    canonical["center"], dtype=np.float64
                )[:2]
            except (KeyError, TypeError, ValueError):
                continue
            center_distance = float(np.linalg.norm(item_center - canonical_center))
            intersection = float(
                np.prod(
                    np.maximum(
                        np.minimum(item_max, canonical_max)
                        - np.maximum(item_min, canonical_min),
                        0.0,
                    )
                )
            )
            canonical_area = float(
                np.prod(np.maximum(canonical_max - canonical_min, 0.0))
            )
            minimum_coverage = intersection / max(
                min(item_area, canonical_area),
                1e-6,
            )
            union = max(item_area + canonical_area - intersection, 1e-6)
            iou = intersection / union
            if center_distance <= 0.65 and (
                minimum_coverage >= 0.45 or iou >= 0.18
            ):
                duplicate_of = canonical
                canonical.setdefault("online_duplicate_alias_ids", []).append(
                    str(item.get("object_id") or "")
                )
                canonical.setdefault(
                    "online_duplicate_suppression_evidence",
                    [],
                ).append(
                    {
                        "duplicate_id": item.get("object_id"),
                        "center_distance_m": center_distance,
                        "minimum_footprint_coverage": minimum_coverage,
                        "footprint_iou": iou,
                        "ground_truth_used": False,
                    }
                )
                break
        if duplicate_of is None:
            kept.append(item)
    return kept
