import math
import unittest

from g1pilot.navigation.arrival_gate import (
    ArrivalAction,
    ArrivalPhase,
    GoalArrivalGate,
    normalize_angle,
    same_goal_endpoint,
    same_goal_pose,
)


class GoalArrivalGateTest(unittest.TestCase):
    def make_gate(self):
        return GoalArrivalGate(
            trigger_tolerance_m=0.12,
            final_tolerance_m=0.18,
            dwell_time_s=1.0,
            yaw_trigger_tolerance_rad=math.radians(5.0),
            yaw_final_tolerance_rad=math.radians(7.0),
            yaw_dwell_time_s=0.5,
            yaw_alignment_timeout_s=5.0,
        )

    def test_tracks_until_position_trigger_tolerance(self):
        gate = self.make_gate()
        self.assertEqual(
            gate.update(0.13, math.radians(90), 1.0),
            ArrivalAction.TRACK_POSITION,
        )
        self.assertEqual(gate.phase, ArrivalPhase.TRACK_POSITION)

    def test_position_dwell_precedes_yaw_alignment(self):
        gate = self.make_gate()
        self.assertEqual(
            gate.update(0.11, math.radians(90), 1.0),
            ArrivalAction.HOLD_POSITION,
        )
        self.assertEqual(
            gate.update(0.15, math.radians(90), 1.9),
            ArrivalAction.HOLD_POSITION,
        )
        self.assertEqual(
            gate.update(0.15, math.radians(90), 2.0),
            ArrivalAction.ALIGN_YAW,
        )
        self.assertEqual(gate.phase, ArrivalPhase.ALIGN_YAW)

    def test_position_only_goal_completes_without_yaw_alignment(self):
        gate = self.make_gate()
        self.assertEqual(
            gate.update(0.11, math.radians(90), 1.0, require_yaw=False),
            ArrivalAction.HOLD_POSITION,
        )
        self.assertEqual(
            gate.update(0.15, math.radians(90), 2.0, require_yaw=False),
            ArrivalAction.REACHED,
        )
        self.assertEqual(gate.phase, ArrivalPhase.COMPLETE)

    def test_yaw_dwell_precedes_completion(self):
        gate = self.make_gate()
        gate.update(0.10, math.radians(30), 1.0)
        self.assertEqual(
            gate.update(0.10, math.radians(30), 2.0),
            ArrivalAction.ALIGN_YAW,
        )
        self.assertEqual(
            gate.update(0.11, math.radians(4), 2.1),
            ArrivalAction.HOLD_YAW,
        )
        self.assertEqual(
            gate.update(0.11, math.radians(6), 2.5),
            ArrivalAction.HOLD_YAW,
        )
        self.assertEqual(
            gate.update(0.11, math.radians(6), 2.6),
            ArrivalAction.REACHED,
        )
        self.assertEqual(gate.phase, ArrivalPhase.COMPLETE)
        self.assertEqual(
            gate.update(0.11, math.radians(6), 2.7),
            ArrivalAction.HOLD_YAW,
        )

    def test_complete_goal_is_terminal_after_pose_drift(self):
        gate = self.make_gate()
        gate.update(0.10, math.radians(20), 1.0)
        gate.update(0.10, math.radians(20), 2.0)
        gate.update(0.10, math.radians(4), 2.1)
        self.assertEqual(
            gate.update(0.10, math.radians(4), 2.6),
            ArrivalAction.REACHED,
        )
        self.assertEqual(
            gate.update(0.10, math.radians(8), 3.0),
            ArrivalAction.HOLD_YAW,
        )
        self.assertEqual(
            gate.update(0.19, math.radians(4), 3.1),
            ArrivalAction.HOLD_YAW,
        )

    def test_final_yaw_alignment_has_a_hard_time_limit(self):
        gate = self.make_gate()
        gate.update(0.10, math.radians(90), 1.0)
        self.assertEqual(
            gate.update(0.10, math.radians(90), 2.0),
            ArrivalAction.ALIGN_YAW,
        )
        self.assertEqual(
            gate.update(0.10, math.radians(-80), 6.9),
            ArrivalAction.ALIGN_YAW,
        )
        self.assertEqual(
            gate.update(0.10, math.radians(75), 7.0),
            ArrivalAction.REACHED,
        )
        self.assertTrue(gate.yaw_alignment_timed_out)
        self.assertEqual(gate.phase, ArrivalPhase.COMPLETE)
        self.assertEqual(
            gate.update(0.50, math.radians(120), 8.0),
            ArrivalAction.HOLD_YAW,
        )

    def test_position_drift_during_yaw_returns_to_tracking(self):
        gate = self.make_gate()
        gate.update(0.10, math.radians(20), 1.0)
        gate.update(0.10, math.radians(20), 2.0)
        self.assertEqual(
            gate.update(0.19, math.radians(4), 2.1),
            ArrivalAction.TRACK_POSITION,
        )
        self.assertEqual(gate.phase, ArrivalPhase.TRACK_POSITION)

    def test_position_drift_does_not_restart_yaw_timeout_budget(self):
        gate = self.make_gate()
        gate.update(0.10, math.radians(30), 1.0)
        gate.update(0.10, math.radians(30), 2.0)
        gate.update(0.19, math.radians(30), 3.0)
        gate.update(0.10, math.radians(30), 3.1)
        gate.update(0.10, math.radians(30), 4.1)
        self.assertEqual(
            gate.update(0.10, math.radians(30), 7.0),
            ArrivalAction.REACHED,
        )
        self.assertTrue(gate.yaw_alignment_timed_out)

    def test_position_latch_holds_between_exit_and_hard_failure_radius(self):
        gate = GoalArrivalGate(
            trigger_tolerance_m=0.10,
            final_tolerance_m=0.18,
            hard_failure_tolerance_m=0.25,
            dwell_time_s=0.5,
            yaw_trigger_tolerance_rad=math.radians(8.0),
            yaw_final_tolerance_rad=math.radians(15.0),
            yaw_dwell_time_s=0.4,
        )
        self.assertEqual(
            gate.update(0.09, 0.0, 0.0), ArrivalAction.HOLD_POSITION
        )
        self.assertTrue(gate.position_latched)
        self.assertEqual(
            gate.update(0.20, 0.0, 0.1), ArrivalAction.HOLD_POSITION
        )
        self.assertTrue(gate.position_latched)
        self.assertEqual(
            gate.update(0.26, 0.0, 0.2), ArrivalAction.TRACK_POSITION
        )
        self.assertFalse(gate.position_latched)

    def test_yaw_drift_restarts_yaw_alignment_and_dwell(self):
        gate = self.make_gate()
        gate.update(0.10, math.radians(20), 1.0)
        gate.update(0.10, math.radians(20), 2.0)
        gate.update(0.10, math.radians(4), 2.1)
        self.assertEqual(
            gate.update(0.10, math.radians(8), 2.4),
            ArrivalAction.ALIGN_YAW,
        )
        self.assertEqual(
            gate.update(0.10, math.radians(4), 2.5),
            ArrivalAction.HOLD_YAW,
        )
        self.assertEqual(
            gate.update(0.10, math.radians(4), 2.9),
            ArrivalAction.HOLD_YAW,
        )
        self.assertEqual(
            gate.update(0.10, math.radians(4), 3.0),
            ArrivalAction.REACHED,
        )

    def test_invalid_thresholds_are_rejected(self):
        with self.assertRaises(ValueError):
            GoalArrivalGate(
                trigger_tolerance_m=0.2,
                final_tolerance_m=0.1,
                dwell_time_s=1.0,
                yaw_trigger_tolerance_rad=0.1,
                yaw_final_tolerance_rad=0.2,
                yaw_dwell_time_s=0.5,
            )
        with self.assertRaises(ValueError):
            GoalArrivalGate(
                trigger_tolerance_m=0.1,
                final_tolerance_m=0.2,
                dwell_time_s=1.0,
                yaw_trigger_tolerance_rad=0.2,
                yaw_final_tolerance_rad=0.1,
                yaw_dwell_time_s=0.5,
            )

    def test_same_replanned_goal_preserves_identity(self):
        self.assertTrue(
            same_goal_endpoint((1.0, 2.0), "map", (1.0005, 2.0), "map")
        )
        self.assertTrue(
            same_goal_pose(
                (1.0, 2.0),
                math.pi - 0.0002,
                "map",
                (1.0005, 2.0),
                -math.pi + 0.0002,
                "map",
            )
        )
        self.assertFalse(
            same_goal_pose(
                (1.0, 2.0), 0.0, "map", (1.0, 2.0), 0.1, "map"
            )
        )
        self.assertFalse(
            same_goal_endpoint((1.0, 2.0), "map", (1.0, 2.0), "odom")
        )

    def test_normalize_angle_wraps(self):
        self.assertAlmostEqual(normalize_angle(3.0 * math.pi), math.pi)
        self.assertAlmostEqual(normalize_angle(-3.0 * math.pi), -math.pi)


if __name__ == "__main__":
    unittest.main()
