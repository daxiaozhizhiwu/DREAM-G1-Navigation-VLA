"""Deterministic, explicitly diagnostic fault schedules for twin stream tests."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ObjectStreamFaultConfig:
    drop_every_n: int = 0
    blackout_start_sec: float = 0.0
    blackout_duration_sec: float = 0.0
    blackout_object_id: str = ""
    fixed_delay_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.drop_every_n < 0:
            raise ValueError("drop_every_n must be non-negative")
        for name in ("blackout_start_sec", "blackout_duration_sec", "fixed_delay_ms"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)

    @property
    def faults_enabled(self) -> bool:
        return (
            self.drop_every_n > 0
            or self.blackout_duration_sec > 0.0
            or self.fixed_delay_ms > 0.0
        )

    def decision(
        self, *, message_index: int, elapsed_sec: float, object_id: str
    ) -> str:
        if message_index < 1:
            raise ValueError("message_index must start at one")
        target_matches = not self.blackout_object_id or (
            object_id == self.blackout_object_id
        )
        if (
            target_matches
            and self.blackout_duration_sec > 0.0
            and self.blackout_start_sec
            <= elapsed_sec
            < self.blackout_start_sec + self.blackout_duration_sec
        ):
            return "DROP_BLACKOUT"
        if self.drop_every_n > 0 and message_index % self.drop_every_n == 0:
            return "DROP_PERIODIC"
        return "FORWARD_DELAYED" if self.fixed_delay_ms > 0.0 else "FORWARD"


__all__ = ["ObjectStreamFaultConfig"]
