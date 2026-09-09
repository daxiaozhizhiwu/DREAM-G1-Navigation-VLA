"""Stateful position and final-yaw confirmation for point navigation."""

from enum import Enum
import math


class ArrivalAction(Enum):
    TRACK_POSITION = "track_position"
    HOLD_POSITION = "hold_position"
    ALIGN_YAW = "align_yaw"
    HOLD_YAW = "hold_yaw"
    REACHED = "reached"


class ArrivalPhase(Enum):
    TRACK_POSITION = "track_position"
    POSITION_DWELL = "position_dwell"
    ALIGN_YAW = "align_yaw"
    YAW_DWELL = "yaw_dwell"
    COMPLETE = "complete"


def normalize_angle(angle_rad: float) -> float:
    """Wrap an angle to [-pi, pi]."""
    return math.atan2(math.sin(float(angle_rad)), math.cos(float(angle_rad)))


def same_goal_endpoint(
    current_goal,
    current_frame,
    new_goal,
    new_frame,
    tolerance_m=1.0e-3,
):
    """Return whether a replanned path still targets the same endpoint."""
    if current_goal is None or new_goal is None or current_frame != new_frame:
        return False
    return math.hypot(
        float(new_goal[0]) - float(current_goal[0]),
        float(new_goal[1]) - float(current_goal[1]),
    ) <= tolerance_m


def same_goal_pose(
    current_goal,
    current_yaw,
    current_frame,
    new_goal,
    new_yaw,
    new_frame,
    position_tolerance_m=1.0e-3,
    yaw_tolerance_rad=1.0e-3,
):
    """Return whether position, final yaw, and frame identify one goal."""
    if not same_goal_endpoint(
        current_goal,
        current_frame,
        new_goal,
        new_frame,
        tolerance_m=position_tolerance_m,
    ):
        return False
    if current_yaw is None or new_yaw is None:
        return current_yaw is None and new_yaw is None
    return abs(normalize_angle(float(new_yaw) - float(current_yaw))) <= float(
        yaw_tolerance_rad
    )


class GoalArrivalGate:
    """Confirm position first, then final yaw, with hysteretic dwell gates."""

    def __init__(
        self,
        *,
        trigger_tolerance_m: float,
        final_tolerance_m: float,
        dwell_time_s: float,
        yaw_trigger_tolerance_rad: float,
        yaw_final_tolerance_rad: float,
        yaw_dwell_time_s: float,
        yaw_alignment_timeout_s: float | None = None,
        hard_failure_tolerance_m: float | None = None,
    ):
        if trigger_tolerance_m <= 0.0:
            raise ValueError("trigger_tolerance_m must be positive")
        if final_tolerance_m < trigger_tolerance_m:
            raise ValueError(
                "final_tolerance_m must be greater than or equal to "
                "trigger_tolerance_m"
            )
        if dwell_time_s < 0.0:
            raise ValueError("dwell_time_s must be non-negative")
        if (
            hard_failure_tolerance_m is not None
            and hard_failure_tolerance_m < final_tolerance_m
        ):
            raise ValueError(
                "hard_failure_tolerance_m must be greater than or equal to "
                "final_tolerance_m"
            )
        if not 0.0 < yaw_trigger_tolerance_rad <= math.pi:
            raise ValueError(
                "yaw_trigger_tolerance_rad must be in (0, pi]"
            )
        if not yaw_trigger_tolerance_rad <= yaw_final_tolerance_rad <= math.pi:
            raise ValueError(
                "yaw_final_tolerance_rad must be in "
                "[yaw_trigger_tolerance_rad, pi]"
            )
        if yaw_dwell_time_s < 0.0:
            raise ValueError("yaw_dwell_time_s must be non-negative")
        if (
            yaw_alignment_timeout_s is not None
            and yaw_alignment_timeout_s <= 0.0
        ):
            raise ValueError("yaw_alignment_timeout_s must be positive")

        self.trigger_tolerance_m = float(trigger_tolerance_m)
        self.final_tolerance_m = float(final_tolerance_m)
        self.dwell_time_s = float(dwell_time_s)
        self.hard_failure_tolerance_m = float(
            final_tolerance_m
            if hard_failure_tolerance_m is None
            else hard_failure_tolerance_m
        )
        self.yaw_trigger_tolerance_rad = float(yaw_trigger_tolerance_rad)
        self.yaw_final_tolerance_rad = float(yaw_final_tolerance_rad)
        self.yaw_dwell_time_s = float(yaw_dwell_time_s)
        self.yaw_alignment_timeout_s = (
            None
            if yaw_alignment_timeout_s is None
            else float(yaw_alignment_timeout_s)
        )
        self.phase = ArrivalPhase.TRACK_POSITION
        self._candidate_since_s = None
        self._yaw_alignment_started_s = None
        self.yaw_alignment_timed_out = False
        self.position_latched = False

    @property
    def candidate_active(self):
        return self._candidate_since_s is not None

    def reset(self, *, preserve_yaw_alignment_budget: bool = False):
        self.phase = ArrivalPhase.TRACK_POSITION
        self._candidate_since_s = None
        self.position_latched = False
        if not preserve_yaw_alignment_budget:
            self._yaw_alignment_started_s = None
            self.yaw_alignment_timed_out = False

    def _start_phase(self, phase: ArrivalPhase, now_s: float | None = None):
        self.phase = phase
        self._candidate_since_s = None if now_s is None else float(now_s)
        if (
            phase == ArrivalPhase.ALIGN_YAW
            and self._yaw_alignment_started_s is None
            and now_s is not None
        ):
            self._yaw_alignment_started_s = float(now_s)

    def update(
        self,
        distance_m: float,
        yaw_error_rad: float,
        now_s: float,
        *,
        require_yaw: bool = True,
    ) -> ArrivalAction:
        if not math.isfinite(distance_m) or distance_m < 0.0:
            raise ValueError("distance_m must be finite and non-negative")
        if not math.isfinite(yaw_error_rad):
            raise ValueError("yaw_error_rad must be finite")
        if not math.isfinite(now_s):
            raise ValueError("now_s must be finite")

        yaw_error_abs = abs(normalize_angle(yaw_error_rad))

        if self.phase == ArrivalPhase.TRACK_POSITION:
            if distance_m > self.trigger_tolerance_m:
                return ArrivalAction.TRACK_POSITION
            self.position_latched = True
            self._start_phase(ArrivalPhase.POSITION_DWELL, now_s)

        if self.phase == ArrivalPhase.POSITION_DWELL:
            if distance_m > self.hard_failure_tolerance_m:
                self.reset()
                return ArrivalAction.TRACK_POSITION
            if distance_m > self.final_tolerance_m:
                # Preserve the position latch inside the hard-failure band.
                # Centimetre-scale localization noise must not hand control
                # back to ordinary path tracking and create a 180-degree turn.
                self._candidate_since_s = float(now_s)
                return ArrivalAction.HOLD_POSITION
            if now_s - self._candidate_since_s < self.dwell_time_s:
                return ArrivalAction.HOLD_POSITION
            if not require_yaw:
                self._start_phase(ArrivalPhase.COMPLETE)
                return ArrivalAction.REACHED
            self._start_phase(ArrivalPhase.ALIGN_YAW, now_s)

        if (
            self.phase in (ArrivalPhase.ALIGN_YAW, ArrivalPhase.YAW_DWELL)
            and self.yaw_alignment_timeout_s is not None
            and self._yaw_alignment_started_s is not None
            and now_s - self._yaw_alignment_started_s
            >= self.yaw_alignment_timeout_s
        ):
            self.yaw_alignment_timed_out = True
            self._start_phase(ArrivalPhase.COMPLETE)
            return ArrivalAction.REACHED

        if self.phase == ArrivalPhase.ALIGN_YAW:
            if distance_m > self.hard_failure_tolerance_m:
                self.reset(preserve_yaw_alignment_budget=True)
                return ArrivalAction.TRACK_POSITION
            if distance_m > self.final_tolerance_m:
                self._start_phase(ArrivalPhase.POSITION_DWELL, now_s)
                self.position_latched = True
                return ArrivalAction.HOLD_POSITION
            if yaw_error_abs > self.yaw_trigger_tolerance_rad:
                return ArrivalAction.ALIGN_YAW
            self._start_phase(ArrivalPhase.YAW_DWELL, now_s)

        if self.phase == ArrivalPhase.YAW_DWELL:
            if distance_m > self.hard_failure_tolerance_m:
                self.reset(preserve_yaw_alignment_budget=True)
                return ArrivalAction.TRACK_POSITION
            if distance_m > self.final_tolerance_m:
                self._start_phase(ArrivalPhase.POSITION_DWELL, now_s)
                self.position_latched = True
                return ArrivalAction.HOLD_POSITION
            if yaw_error_abs > self.yaw_final_tolerance_rad:
                self._start_phase(ArrivalPhase.ALIGN_YAW)
                return ArrivalAction.ALIGN_YAW
            if now_s - self._candidate_since_s < self.yaw_dwell_time_s:
                return ArrivalAction.HOLD_YAW
            self._start_phase(ArrivalPhase.COMPLETE)
            return ArrivalAction.REACHED

        if self.phase == ArrivalPhase.COMPLETE:
            # Completion is terminal for this goal. The planner clears the
            # goal after REACHED; IMU drift must not resurrect that stale goal
            # and command another position or yaw correction.
            return ArrivalAction.HOLD_YAW

        raise RuntimeError(f"unexpected arrival phase: {self.phase}")
