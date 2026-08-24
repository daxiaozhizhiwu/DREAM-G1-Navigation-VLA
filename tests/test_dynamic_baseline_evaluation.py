from __future__ import annotations

import unittest

from dream.paper_baselines.dynamic_evaluation import evaluate_dynamic_timeline


def state(label: str, x: float, *, present: bool = True, parent: str = "table_1") -> dict:
    return {
        "class_name": label,
        "center": [x, 0.0, 0.8],
        "present": present,
        "parent_id": parent,
    }


class DynamicBaselineEvaluationTest(unittest.TestCase):
    def test_perfect_timeline_has_perfect_identity_and_zero_latency(self) -> None:
        timeline = {
            "frames": [
                {"frame": 0, "objects": {"cup_gt": state("cup", 0.0)}},
                {"frame": 10, "objects": {"cup_gt": state("cup", 1.0, parent="table_2")}},
                {"frame": 20, "objects": {"cup_gt": state("cup", 1.0, present=False, parent="table_2")}},
            ]
        }
        prediction = {
            "frames": [
                {"frame": 0, "objects": {"cup_track": state("cup", 0.0)}},
                {"frame": 10, "objects": {"cup_track": state("cup", 1.0, parent="table_2")}},
                {"frame": 20, "objects": {"cup_track": state("cup", 1.0, present=False, parent="table_2")}},
            ]
        }
        metrics = evaluate_dynamic_timeline(prediction, timeline)
        self.assertEqual(1.0, metrics["identity"]["idf1"])
        self.assertEqual(0, metrics["identity"]["id_switches"])
        self.assertEqual(1.0, metrics["presence_state"]["f1"])
        self.assertEqual(0.0, metrics["change_detection_latency"]["reparent"]["mean_frames"])
        self.assertEqual(0.0, metrics["change_detection_latency"]["disappear"]["mean_frames"])
        self.assertEqual(1.0, metrics["event_detection"]["micro_detected_rate"])
        self.assertEqual(1.0, metrics["event_detection"]["macro_detected_rate"])
        self.assertEqual(0, metrics["event_detection"]["undetected"])

    def test_track_replacement_counts_as_id_switch_and_lowers_idf1(self) -> None:
        ground_truth = {
            "frames": [
                {"frame": 0, "objects": {"cup_gt": state("cup", 0.0)}},
                {"frame": 10, "objects": {"cup_gt": state("cup", 0.1)}},
            ]
        }
        prediction = {
            "frames": [
                {"frame": 0, "objects": {"track_a": state("cup", 0.0)}},
                {"frame": 10, "objects": {"track_b": state("cup", 0.1)}},
            ]
        }
        metrics = evaluate_dynamic_timeline(prediction, ground_truth)
        self.assertEqual(1, metrics["identity"]["id_switches"])
        self.assertLess(metrics["identity"]["idf1"], 1.0)

    def test_class_separator_variants_are_canonicalized(self) -> None:
        ground_truth = {
            "frames": [
                {"frame": 0, "objects": {"bottle_gt": state("water_bottle", 0.0)}}
            ]
        }
        prediction = {
            "frames": [
                {"frame": 0, "objects": {"bottle_track": state("water bottle", 0.0)}}
            ]
        }
        metrics = evaluate_dynamic_timeline(prediction, ground_truth)
        self.assertEqual(1.0, metrics["identity"]["idf1"])
        self.assertEqual(1.0, metrics["presence_state"]["f1"])

    def test_latency_uses_source_event_frame_between_checkpoints(self) -> None:
        before = state("cup", 0.0, present=False)
        after = state("cup", 0.0)
        after.update({"last_event": "appear", "last_event_frame": 5})
        ground_truth = {
            "frames": [
                {"frame": 0, "objects": {"cup_gt": before}},
                {"frame": 10, "objects": {"cup_gt": after}},
            ]
        }
        prediction = {
            "frames": [
                {"frame": 0, "objects": {}},
                {"frame": 10, "objects": {"cup_track": state("cup", 0.0)}},
            ]
        }
        metrics = evaluate_dynamic_timeline(prediction, ground_truth)
        event = metrics["events"][0]
        self.assertEqual(5, event["frame"])
        self.assertEqual(10, event["first_evaluation_checkpoint"])
        self.assertEqual(5, event["latency_frames"])

    def test_never_observed_object_does_not_count_as_disappearance_detection(self) -> None:
        ground_truth = {
            "frames": [
                {"frame": 0, "objects": {"cup_gt": state("cup", 0.0)}},
                {"frame": 10, "objects": {"cup_gt": state("cup", 0.0, present=False)}},
            ]
        }
        prediction = {
            "frames": [
                {"frame": 0, "objects": {}},
                {"frame": 10, "objects": {}},
            ]
        }
        metrics = evaluate_dynamic_timeline(prediction, ground_truth)
        self.assertEqual(0, metrics["change_detection_latency"]["disappear"]["detected"])
        self.assertEqual(0.0, metrics["change_detection_latency"]["disappear"]["detected_rate"])
        self.assertEqual(0, metrics["change_detection_latency"]["disappear"]["eligible_events"])
        self.assertIsNone(
            metrics["change_detection_latency"]["disappear"]["eligible_detected_rate"]
        )
        self.assertIsNone(metrics["events"][0]["detected_frame"])

    def test_event_detection_is_capped_before_the_next_ground_truth_event(self) -> None:
        ground_truth = {
            "frames": [
                {"frame": 0, "objects": {"cup_gt": state("cup", 0.0)}},
                {"frame": 10, "objects": {"cup_gt": state("cup", 1.0)}},
                {"frame": 20, "objects": {"cup_gt": state("cup", 2.0)}},
            ]
        }
        prediction = {
            "frames": [
                {"frame": 0, "objects": {"cup_track": state("cup", 0.0)}},
                {"frame": 10, "objects": {"cup_track": state("cup", 0.0)}},
                {"frame": 20, "objects": {"cup_track": state("cup", 2.0)}},
            ]
        }
        metrics = evaluate_dynamic_timeline(
            prediction,
            ground_truth,
            max_center_distance_m=0.25,
        )
        moves = [item for item in metrics["events"] if item["event"] == "move"]
        self.assertEqual(2, len(moves))
        self.assertIsNone(moves[0]["detected_frame"])
        self.assertEqual(20, moves[0]["next_event_checkpoint_exclusive"])
        # The second move is also ineligible because the identity was not
        # acquired at its preceding checkpoint.  Crucially, frame 20 must not
        # be retrospectively credited to the first move.
        self.assertIsNone(moves[1]["detected_frame"])
        self.assertEqual(0.0, metrics["change_detection_latency"]["move"]["detected_rate"])

    def test_stale_retention_reports_resolution_and_elapsed_frames(self) -> None:
        disappeared = state("cup", 0.0, present=False)
        disappeared.update({"last_event": "disappear", "last_event_frame": 5})
        ground_truth = {
            "frames": [
                {"frame": 0, "objects": {"cup_gt": state("cup", 0.0)}},
                {"frame": 10, "objects": {"cup_gt": disappeared}},
                {"frame": 20, "objects": {"cup_gt": disappeared}},
            ]
        }
        prediction = {
            "frames": [
                {"frame": 0, "objects": {"cup_track": state("cup", 0.0)}},
                {"frame": 10, "objects": {"cup_track": state("cup", 0.0)}},
                {"frame": 20, "objects": {}},
            ]
        }
        metrics = evaluate_dynamic_timeline(prediction, ground_truth)
        stale = metrics["stale_retention"]
        self.assertEqual(1, stale["eligible_events"])
        self.assertEqual(1, stale["resolved_events"])
        self.assertEqual(0, stale["censored_events"])
        self.assertEqual(1.0, stale["resolution_rate"])
        self.assertEqual(15.0, stale["mean_frames_resolved"])
        self.assertEqual(1, stale["stale_checkpoints"])

    def test_unresolved_stale_retention_is_right_censored_at_next_event(self) -> None:
        disappeared = state("cup", 0.0, present=False)
        disappeared.update({"last_event": "disappear", "last_event_frame": 5})
        reappeared = state("cup", 1.0)
        reappeared.update({"last_event": "appear", "last_event_frame": 15})
        ground_truth = {
            "frames": [
                {"frame": 0, "objects": {"cup_gt": state("cup", 0.0)}},
                {"frame": 10, "objects": {"cup_gt": disappeared}},
                {"frame": 20, "objects": {"cup_gt": reappeared}},
            ]
        }
        prediction = {
            "frames": [
                {"frame": 0, "objects": {"cup_track": state("cup", 0.0)}},
                {"frame": 10, "objects": {"cup_track": state("cup", 0.0)}},
                {"frame": 20, "objects": {"cup_track": state("cup", 1.0)}},
            ]
        }
        metrics = evaluate_dynamic_timeline(prediction, ground_truth)
        stale = metrics["stale_retention"]
        disappearance = next(
            item for item in metrics["events"] if item["event"] == "disappear"
        )
        self.assertIsNone(disappearance["detected_frame"])
        self.assertEqual(20, disappearance["next_event_checkpoint_exclusive"])
        self.assertTrue(disappearance["stale_retention_censored"])
        self.assertEqual(5, disappearance["stale_retention_lower_bound_frames"])
        self.assertEqual(1, stale["censored_events"])
        self.assertEqual(0.0, stale["resolution_rate"])

    def test_false_absence_is_counted_only_after_first_acquisition(self) -> None:
        ground_truth = {
            "frames": [
                {"frame": 0, "objects": {"cup_gt": state("cup", 0.0)}},
                {"frame": 10, "objects": {"cup_gt": state("cup", 0.0)}},
                {"frame": 20, "objects": {"cup_gt": state("cup", 0.0)}},
                {"frame": 30, "objects": {"cup_gt": state("cup", 0.0)}},
            ]
        }
        prediction = {
            "frames": [
                {"frame": 0, "objects": {}},
                {"frame": 10, "objects": {"cup_track": state("cup", 0.0)}},
                {"frame": 20, "objects": {}},
                {"frame": 30, "objects": {"cup_track": state("cup", 0.0)}},
            ]
        }
        metrics = evaluate_dynamic_timeline(prediction, ground_truth)
        absence = metrics["post_acquisition_false_absence"]
        self.assertEqual(3, absence["eligible_gt_present_checkpoints"])
        self.assertEqual(1, absence["false_absence_checkpoints"])
        self.assertAlmostEqual(1.0 / 3.0, absence["false_absence_rate"])
        self.assertEqual(1, absence["episodes"])
        self.assertFalse(absence["internal_delete_event_observable"])

    def test_existing_state_defaults_to_present_when_flag_is_omitted(self) -> None:
        gt_state = state("cup", 0.0)
        prediction_state = state("cup", 0.0)
        del gt_state["present"]
        del prediction_state["present"]
        ground_truth = {
            "frames": [{"frame": 0, "objects": {"cup_gt": gt_state}}]
        }
        prediction = {
            "frames": [{"frame": 0, "objects": {"cup_track": prediction_state}}]
        }
        metrics = evaluate_dynamic_timeline(prediction, ground_truth)
        self.assertEqual(1.0, metrics["presence_state"]["f1"])


if __name__ == "__main__":
    unittest.main()
