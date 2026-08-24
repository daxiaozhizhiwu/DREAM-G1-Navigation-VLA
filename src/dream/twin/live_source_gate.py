"""Fail-closed source provenance checks for live digital-twin runs."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Iterable


MOCK_SOURCE_MARKERS = ("mock", "synthetic", "fixture", "oracle", "ground_truth")


def is_mock_source(source: str) -> bool:
    normalized = str(source).strip().lower()
    return not normalized or any(marker in normalized for marker in MOCK_SOURCE_MARKERS)


def require_live_source(source: str, *, allowed: Iterable[str] | None = None) -> str:
    normalized = str(source).strip()
    if is_mock_source(normalized):
        raise ValueError(f"non-live source rejected: {source!r}")
    if allowed is not None and normalized not in set(allowed):
        raise ValueError(f"source {normalized!r} is not in the live allow-list")
    return normalized


@dataclass(frozen=True)
class SourceObservation:
    channel: str
    source: str
    stamp_ns: int
    received_ns: int
    frame_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def age_sec(self) -> float:
        return max(0.0, (self.received_ns - self.stamp_ns) * 1.0e-9)


class LiveSourceGate:
    """Track required live channels without silently accepting demo fixtures."""

    def __init__(
        self,
        required_channels: Iterable[str],
        *,
        maximum_age_sec: float = 1.0,
        allowed_sources: dict[str, set[str]] | None = None,
    ) -> None:
        self.required_channels = tuple(dict.fromkeys(str(v) for v in required_channels))
        if not self.required_channels:
            raise ValueError("at least one required channel is needed")
        if maximum_age_sec <= 0.0:
            raise ValueError("maximum_age_sec must be positive")
        self.maximum_age_sec = float(maximum_age_sec)
        self.allowed_sources = allowed_sources or {}
        self.observations: dict[str, SourceObservation] = {}
        self.rejections: list[dict[str, Any]] = []

    def observe(self, observation: SourceObservation) -> None:
        if observation.channel not in self.required_channels:
            raise ValueError(f"unexpected source channel: {observation.channel!r}")
        if observation.stamp_ns <= 0 or observation.received_ns <= 0:
            raise ValueError("source timestamps must be positive")
        try:
            require_live_source(
                observation.source,
                allowed=self.allowed_sources.get(observation.channel),
            )
            if observation.age_sec > self.maximum_age_sec:
                raise ValueError(
                    f"source age {observation.age_sec:.6f}s exceeds "
                    f"{self.maximum_age_sec:.6f}s"
                )
        except ValueError as exc:
            self.rejections.append(
                {
                    "channel": observation.channel,
                    "source": observation.source,
                    "reason": str(exc),
                    "received_ns": observation.received_ns,
                }
            )
            raise
        self.observations[observation.channel] = observation

    def report(self, *, now_ns: int | None = None) -> dict[str, Any]:
        now = time.time_ns() if now_ns is None else int(now_ns)
        missing = [name for name in self.required_channels if name not in self.observations]
        stale = []
        channels: dict[str, Any] = {}
        for name, observation in self.observations.items():
            current_age = max(0.0, (now - observation.stamp_ns) * 1.0e-9)
            if current_age > self.maximum_age_sec:
                stale.append(name)
            channels[name] = {
                "source": observation.source,
                "stamp_ns": observation.stamp_ns,
                "received_ns": observation.received_ns,
                "frame_id": observation.frame_id,
                "current_age_sec": current_age,
                "metadata": observation.metadata,
            }
        return {
            "schema_version": "dream/live-source-gate-report/v1",
            "status": "PASS" if not missing and not stale and not self.rejections else "FAIL",
            "required_channels": list(self.required_channels),
            "maximum_age_sec": self.maximum_age_sec,
            "missing_channels": missing,
            "stale_channels": stale,
            "channels": channels,
            "rejections": list(self.rejections),
        }


__all__ = [
    "LiveSourceGate",
    "MOCK_SOURCE_MARKERS",
    "SourceObservation",
    "is_mock_source",
    "require_live_source",
]
