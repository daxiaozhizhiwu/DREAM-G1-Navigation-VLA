"""Transport-independent operator heartbeat and emergency-stop interlock."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class OperatorInterlock:
    """Decide whether autonomous motion is allowed.

    The emergency stop is fail-safe: it starts asserted.  When operator
    enable is required, a continuously refreshed true heartbeat is also
    required.
    """

    require_enable: bool
    heartbeat_timeout_s: float
    emergency_stop: bool = True
    enabled: bool = False
    last_heartbeat_s: float | None = None

    def __post_init__(self) -> None:
        if self.heartbeat_timeout_s <= 0.0:
            raise ValueError("heartbeat_timeout_s must be positive")

    def update_enable(self, enabled: bool, now_s: float) -> None:
        self.enabled = bool(enabled)
        self.last_heartbeat_s = float(now_s)

    def update_emergency_stop(self, asserted: bool) -> None:
        self.emergency_stop = bool(asserted)

    def motion_allowed(self, now_s: float) -> bool:
        if self.emergency_stop:
            return False
        if not self.require_enable:
            return True
        if not self.enabled or self.last_heartbeat_s is None:
            return False
        return float(now_s) - self.last_heartbeat_s <= self.heartbeat_timeout_s

    def reason(self, now_s: float) -> str:
        if self.emergency_stop:
            return "EMERGENCY_STOP"
        if not self.require_enable:
            return "UNGUARDED"
        if not self.enabled:
            return "DISARMED"
        if self.last_heartbeat_s is None:
            return "NO_HEARTBEAT"
        if float(now_s) - self.last_heartbeat_s > self.heartbeat_timeout_s:
            return "HEARTBEAT_TIMEOUT"
        return "ARMED"
