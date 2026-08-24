from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class FrontierCandidate:
    x: float
    y: float
    geometry_score: float = 0.0
    language_score: float | None = None
    information_gain: float | None = None


def _stable_noise(seed: int, candidate: FrontierCandidate) -> float:
    digest = hashlib.sha256(f"{seed}:{candidate.x:.4f}:{candidate.y:.4f}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64 - 1)


def rank_frontiers(
    candidates: Iterable[FrontierCandidate],
    *,
    robot_xy: tuple[float, float],
    policy: str,
    seed: int = 0,
    language_weight: float = 0.70,
    distance_weight: float = 0.15,
    geometry_weight: float = 0.15,
) -> list[dict[str, object]]:
    """Rank a shared frontier set without changing map construction.

    VLFM-style mode follows the official policy's central comparison: frontier
    utility is supplied by a visual-language value, with distance and geometric
    terms used only as deterministic tie-breakers. The caller must obtain
    language scores from the configured official BLIP2 backend for paper runs.
    """
    policy = policy.strip().lower()
    supported = {"nearest", "random", "frontier", "geometry_only", "vlfm", "pbd_ag"}
    if policy not in supported:
        raise ValueError(f"unsupported frontier policy: {policy}")
    robot = np.asarray(robot_xy, dtype=np.float64).reshape(2)
    ranked: list[dict[str, object]] = []
    for candidate in candidates:
        distance = float(np.linalg.norm(np.asarray([candidate.x, candidate.y]) - robot))
        proximity = 1.0 / (1.0 + distance)
        if policy == "nearest":
            score = proximity
        elif policy == "random":
            score = _stable_noise(seed, candidate)
        elif policy in {"frontier", "geometry_only"}:
            score = float(candidate.geometry_score)
        elif policy == "vlfm":
            if candidate.language_score is None:
                raise ValueError("VLFM requires a language_score for every frontier")
            score = (
                language_weight * float(candidate.language_score)
                + geometry_weight * float(candidate.geometry_score)
                + distance_weight * proximity
            )
        else:
            if candidate.information_gain is None:
                raise ValueError("PBD-AG requires information_gain for every frontier")
            score = (
                0.70 * float(candidate.information_gain)
                + 0.15 * float(candidate.geometry_score)
                + 0.15 * proximity
            )
        ranked.append(
            {
                "candidate": asdict(candidate),
                "distance_m": distance,
                "score": float(score),
                "policy": policy,
            }
        )
    ranked.sort(key=lambda item: (-float(item["score"]), float(item["distance_m"]), str(item["candidate"])))
    return ranked
