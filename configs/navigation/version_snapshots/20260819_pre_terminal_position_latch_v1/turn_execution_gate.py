"""Stateful turn execution gate for discrete humanoid motion primitives."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TurnDecision:
    mode: str
    direction: float = 0.0


class TurnExecutionGate:
    """Reject waist-only entry/exit yaw transients around a foot turn."""

    def __init__(
        self,
        *,
        start_threshold_rad: float,
        stop_threshold_rad: float,
        minimum_turn_time_s: float,
        settle_time_s: float,
        completion_hold_time_s: float,
    ) -> None:
        if not 0.0 < stop_threshold_rad < start_threshold_rad < math.pi:
            raise ValueError("turn thresholds must satisfy 0 < stop < start < pi")
        if (
            minimum_turn_time_s <= 0.0
            or settle_time_s <= 0.0
            or completion_hold_time_s <= 0.0
        ):
            raise ValueError("turn timing values must be positive")
        self.start_threshold_rad = float(start_threshold_rad)
        self.stop_threshold_rad = float(stop_threshold_rad)
        self.minimum_turn_time_s = float(minimum_turn_time_s)
        self.settle_time_s = float(settle_time_s)
        self.completion_hold_time_s = float(completion_hold_time_s)
        self.reset()

    def reset(self) -> None:
        self.phase = "forward"
        self.direction = 0.0
        self.phase_started_at = 0.0
        self.completion_started_at = None

    def _start_turn(self, yaw_error_rad: float, now_s: float) -> TurnDecision:
        self.phase = "turn"
        self.direction = 1.0 if yaw_error_rad > 0.0 else -1.0
        self.phase_started_at = float(now_s)
        self.completion_started_at = None
        return TurnDecision("turn", self.direction)

    def update(self, yaw_error_rad: float, now_s: float) -> TurnDecision:
        yaw_error_rad = float(yaw_error_rad)
        now_s = float(now_s)
        if not math.isfinite(yaw_error_rad) or not math.isfinite(now_s):
            raise ValueError("turn gate inputs must be finite")

        if self.phase == "forward":
            if abs(yaw_error_rad) >= self.start_threshold_rad:
                return self._start_turn(yaw_error_rad, now_s)
            return TurnDecision("forward")

        if self.phase == "turn":
            if now_s - self.phase_started_at < self.minimum_turn_time_s:
                return TurnDecision("turn", self.direction)
            # A signed comparison mistakes a large zero-crossing overshoot
            # for successful convergence.
            if abs(yaw_error_rad) <= self.stop_threshold_rad:
                if self.completion_started_at is None:
                    self.completion_started_at = now_s
                if (
                    now_s - self.completion_started_at
                    >= self.completion_hold_time_s
                ):
                    self.phase = "settle"
                    self.phase_started_at = now_s
                    self.completion_started_at = None
                    return TurnDecision("settle")
            else:
                # One IMU sample inside the completion band is not sufficient
                # on a walking humanoid. Reset the candidate and keep the same
                # continuous turn primitive without inserting stand.
                self.completion_started_at = None
            return TurnDecision("turn", self.direction)

        if self.phase == "settle":
            if now_s - self.phase_started_at < self.settle_time_s:
                return TurnDecision("settle")
            self.phase = "forward"
            self.direction = 0.0
            # Release one forward decision before another possible turn. This
            # breaks the direct turn -> overshoot -> reverse-turn chain.
            return TurnDecision("forward")

        raise RuntimeError(f"unknown turn phase: {self.phase}")
