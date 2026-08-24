"""Bounded proposal-level VLM adapters with replayable evidence."""

from __future__ import annotations

import base64
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence
from urllib import error, request

import cv2
import numpy as np


@dataclass(frozen=True)
class ProposalDecision:
    proposal_id: str
    label: str
    confidence: float
    rationale: str = ""


@dataclass(frozen=True)
class VLMResult:
    ok: bool
    backend: str
    model: str
    decisions: tuple[ProposalDecision, ...]
    raw_response: Any
    usage: dict[str, Any]
    latency_sec: float
    error: str | None = None


class ProposalVLM(Protocol):
    def classify(
        self,
        *,
        capture_id: str,
        annotated_rgb: np.ndarray,
        proposals: Sequence[Mapping[str, Any]],
    ) -> VLMResult: ...


def _canonical_label(value: Any) -> str:
    normalized = " ".join(
        str(value or "").strip().lower().replace("_", " ").replace("-", " ").split()
    )
    # Negation must be handled before substring aliases such as "coke".
    if normalized in {"other", "not coke can", "non coke can", "not a coke can"}:
        return "other"
    if normalized in {"coke can", "coca cola can", "cola can", "soda can"}:
        return "coke_can"
    if "coke" in normalized or "coca cola" in normalized:
        return "coke_can"
    return "uncertain"


def _json_payload(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        return {"proposals": value}
    text = str(value or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        # Some visual models honor the schema content but still return a bare
        # JSON list despite response_format=json_object.
        list_start, list_end = str(value).find("["), str(value).rfind("]")
        if list_start < 0 or list_end <= list_start:
            raise
        parsed = json.loads(str(value)[list_start : list_end + 1])
    if isinstance(parsed, list):
        return {"proposals": parsed}
    if not isinstance(parsed, dict):
        raise ValueError("VLM response must be a JSON object or proposal list")
    return parsed


def parse_vlm_decisions(
    response: Any,
    proposal_ids: Sequence[str],
) -> tuple[ProposalDecision, ...]:
    payload = _json_payload(response)
    values = payload.get("proposals") or payload.get("objects") or []
    if not isinstance(values, list):
        raise ValueError("VLM response proposals must be a list")
    by_id: dict[str, ProposalDecision] = {}
    valid_ids = {str(value) for value in proposal_ids}
    for raw in values:
        if not isinstance(raw, Mapping):
            continue
        proposal_id = str(
            raw.get("proposal_id") or raw.get("id") or raw.get("proposal") or ""
        ).strip()
        if proposal_id not in valid_ids:
            continue
        try:
            confidence = float(raw.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        by_id[proposal_id] = ProposalDecision(
            proposal_id=proposal_id,
            label=_canonical_label(raw.get("label") or raw.get("class_name")),
            confidence=float(np.clip(confidence, 0.0, 1.0)),
            rationale=str(raw.get("rationale") or raw.get("reason") or "")[:240],
        )
    return tuple(
        by_id.get(
            proposal_id,
            ProposalDecision(proposal_id, "uncertain", 0.0, "missing_from_vlm_response"),
        )
        for proposal_id in proposal_ids
    )


class HeuristicProposalVLM:
    """Deterministic semantic stand-in for offline tests; it never reads truth IDs."""

    model = "rgb-red-cylinder-heuristic"

    def classify(
        self,
        *,
        capture_id: str,
        annotated_rgb: np.ndarray,
        proposals: Sequence[Mapping[str, Any]],
    ) -> VLMResult:
        del capture_id, annotated_rgb
        started = time.monotonic()
        decisions: list[ProposalDecision] = []
        for proposal in proposals:
            crop = np.asarray(proposal["crop_rgb"], dtype=np.uint8)
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            red = (
                ((hsv[..., 0] <= 12) | (hsv[..., 0] >= 168))
                & (hsv[..., 1] >= 90)
                & (hsv[..., 2] >= 55)
            )
            red_ratio = float(np.mean(red)) if red.size else 0.0
            x0, y0, x1, y1 = (int(value) for value in proposal["bbox_xyxy"])
            aspect = (y1 - y0 + 1) / max(1, x1 - x0 + 1)
            is_can = red_ratio >= 0.16 and aspect >= 1.05
            decisions.append(
                ProposalDecision(
                    str(proposal["proposal_id"]),
                    "coke_can" if is_can else "other",
                    float(np.clip(0.65 + red_ratio, 0.0, 0.99)) if is_can else 0.75,
                    f"offline red_ratio={red_ratio:.3f}, aspect={aspect:.3f}",
                )
            )
        return VLMResult(
            ok=True,
            backend="heuristic",
            model=self.model,
            decisions=tuple(decisions),
            raw_response={
                "proposals": [decision.__dict__ for decision in decisions]
            },
            usage={},
            latency_sec=time.monotonic() - started,
        )


class ReplayProposalVLM:
    def __init__(self, replay: Mapping[str, Any]):
        self.replay = dict(replay)

    def classify(
        self,
        *,
        capture_id: str,
        annotated_rgb: np.ndarray,
        proposals: Sequence[Mapping[str, Any]],
    ) -> VLMResult:
        del annotated_rgb
        started = time.monotonic()
        record = self.replay.get(capture_id)
        if not isinstance(record, Mapping):
            return VLMResult(
                ok=False,
                backend="replay",
                model="recorded",
                decisions=(),
                raw_response=None,
                usage={},
                latency_sec=time.monotonic() - started,
                error=f"missing replay record for {capture_id}",
            )
        raw = record.get("raw_response", record)
        try:
            decisions = parse_vlm_decisions(
                raw, [str(proposal["proposal_id"]) for proposal in proposals]
            )
        except Exception as exc:
            return VLMResult(
                ok=False,
                backend="replay",
                model=str(record.get("model") or "recorded"),
                decisions=(),
                raw_response=raw,
                usage={},
                latency_sec=time.monotonic() - started,
                error=str(exc),
            )
        return VLMResult(
            ok=True,
            backend="replay",
            model=str(record.get("model") or "recorded"),
            decisions=decisions,
            raw_response=raw,
            usage=dict(record.get("usage") or {}),
            latency_sec=time.monotonic() - started,
        )


class LiveQwenProposalVLM:
    """DashScope OpenAI-compatible client; credentials are never serialized."""

    def __init__(self, config: Mapping[str, Any], *, api_key: str | None = None):
        self.model = str(config.get("model") or "qwen3-vl-flash")
        self.endpoint = (
            str(config.get("base_url") or "https://dashscope.aliyuncs.com/compatible-mode/v1")
            .rstrip("/")
            + "/chat/completions"
        )
        self.timeout_sec = float(config.get("timeout_sec") or 75)
        self.max_retries = max(0, int(config.get("max_retries") or 0))
        self.input_width = int(config.get("input_width") or 640)
        self.input_height = int(config.get("input_height") or 360)
        self.api_key = api_key or os.environ.get("DASHSCOPE_API_KEY")
        if not self.api_key:
            raise ValueError("DASHSCOPE_API_KEY is required for live VLM mode")

    @staticmethod
    def _extract_content(payload: Mapping[str, Any]) -> Any:
        choices = payload.get("choices") or []
        if not choices:
            raise ValueError("DashScope response has no choices")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            texts = [
                str(item.get("text") or "")
                for item in content
                if isinstance(item, Mapping) and item.get("text") is not None
            ]
            content = "\n".join(texts)
        if not isinstance(content, str) or not content.strip():
            raise ValueError("DashScope response has no textual content")
        return content

    def classify(
        self,
        *,
        capture_id: str,
        annotated_rgb: np.ndarray,
        proposals: Sequence[Mapping[str, Any]],
    ) -> VLMResult:
        started = time.monotonic()
        ids = [str(proposal["proposal_id"]) for proposal in proposals]
        if not ids:
            return VLMResult(
                ok=True,
                backend="dashscope_live",
                model=self.model,
                decisions=(),
                raw_response={"proposals": []},
                usage={},
                latency_sec=0.0,
            )
        source_height, source_width = annotated_rgb.shape[:2]
        vlm_rgb = cv2.resize(
            annotated_rgb,
            (self.input_width, self.input_height),
            interpolation=cv2.INTER_AREA,
        )
        success, encoded = cv2.imencode(".jpg", vlm_rgb, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not success:
            raise RuntimeError("failed to encode annotated RGB for VLM")
        data_url = "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")
        scale_x = self.input_width / max(1, source_width)
        scale_y = self.input_height / max(1, source_height)
        proposal_summary = [
            {
                "proposal_id": str(proposal["proposal_id"]),
                "bbox_xyxy": [
                    int(round(float(proposal["bbox_xyxy"][0]) * scale_x)),
                    int(round(float(proposal["bbox_xyxy"][1]) * scale_y)),
                    int(round(float(proposal["bbox_xyxy"][2]) * scale_x)),
                    int(round(float(proposal["bbox_xyxy"][3]) * scale_y)),
                ],
            }
            for proposal in proposals
        ]
        prompt = (
            "This is an RGB image from a robot inspecting a conference tabletop. "
            "Colored rectangles labeled P1, P2, ... are metric RGB-D object proposals, "
            "not model predictions. Classify every listed proposal. A coke_can means a "
            "physical Coca-Cola/Coke/cola soda can; do not classify the wooden table or "
            "box outline as a can. Return JSON only with key proposals. Each item must "
            "contain proposal_id, label (exactly coke_can, other, or uncertain), confidence "
            "from 0 to 1, and a short rationale. Return every proposal exactly once. "
            f"Image size is {self.input_width}x{self.input_height}. "
            f"Proposals: {json.dumps(proposal_summary, ensure_ascii=False)}"
        )
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a conservative visual object verifier. Output valid JSON only.",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": prompt},
                    ],
                },
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0,
        }
        last_error: str | None = None
        for attempt in range(self.max_retries + 1):
            print(
                f"[large-table-vlm] {capture_id} attempt "
                f"{attempt + 1}/{self.max_retries + 1}: {len(ids)} proposals, "
                f"input={self.input_width}x{self.input_height}",
                flush=True,
            )
            req = request.Request(
                self.endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            try:
                with request.urlopen(req, timeout=self.timeout_sec) as response:
                    response_payload = json.loads(response.read().decode("utf-8"))
                raw_content = self._extract_content(response_payload)
                decisions = parse_vlm_decisions(raw_content, ids)
                print(
                    f"[large-table-vlm] {capture_id} OK in "
                    f"{time.monotonic() - started:.2f}s",
                    flush=True,
                )
                return VLMResult(
                    ok=True,
                    backend="dashscope_live",
                    model=self.model,
                    decisions=decisions,
                    raw_response=_json_payload(raw_content),
                    usage=dict(response_payload.get("usage") or {}),
                    latency_sec=time.monotonic() - started,
                )
            except error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:600]
                last_error = f"HTTP {exc.code}: {detail}"
                retryable = exc.code in {408, 409, 425, 429, 500, 502, 503, 504}
                if not retryable:
                    break
            except (error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            if attempt < self.max_retries:
                print(
                    f"[large-table-vlm] {capture_id} retry after: {last_error}",
                    flush=True,
                )
                time.sleep(min(1.0 * 2**attempt, 4.0))
        print(
            f"[large-table-vlm] {capture_id} FAILED: {last_error}",
            flush=True,
        )
        return VLMResult(
            ok=False,
            backend="dashscope_live",
            model=self.model,
            decisions=(),
            raw_response=None,
            usage={},
            latency_sec=time.monotonic() - started,
            error=last_error or "unknown VLM failure",
        )


__all__ = [
    "HeuristicProposalVLM",
    "LiveQwenProposalVLM",
    "ProposalDecision",
    "ProposalVLM",
    "ReplayProposalVLM",
    "VLMResult",
    "parse_vlm_decisions",
]
