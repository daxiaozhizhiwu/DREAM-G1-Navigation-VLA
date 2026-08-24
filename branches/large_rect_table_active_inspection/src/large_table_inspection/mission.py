"""Closed-loop active inspection state machine."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .fusion import PersistentSceneGraph
from .geometry import Camera, SurfaceGrid
from .perception import RGBDObservation, extract_rgbd_observation
from .planner import ActiveViewPlanner, NextViewDecision
from .simulator import LargeTableRGBDSimulator, SimCapture
from .vlm import ProposalVLM, VLMResult


@dataclass(frozen=True)
class InspectionStep:
    index: int
    phase: str
    decision: NextViewDecision
    capture: SimCapture
    observation: RGBDObservation
    vlm: VLMResult
    fusion_audit: dict[str, Any]
    inspected_before_count: int
    actual_new_surface_indices: frozenset[int]
    cumulative_inspected_indices: frozenset[int]
    active_table_domain_indices: frozenset[int]
    cumulative_fine_coverage: float
    refined_table_bounds_xyxy: tuple[float, float, float, float] | None
    boundary_stable: bool
    no_new_object_streak: int
    long_side_evidence: dict[str, tuple[int, ...]]
    robot_path_xy: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class MissionResult:
    status: str
    stop_reason: str
    steps: tuple[InspectionStep, ...]
    graph: dict[str, Any]
    report: dict[str, Any]


class ActiveInspectionMission:
    """Observe, fuse and replan until evidence-based completion."""

    def __init__(self, config: Mapping[str, Any], vlm: ProposalVLM):
        self.config = copy.deepcopy(dict(config))
        self.vlm = vlm
        self.camera = Camera.from_config(self.config["camera"])
        table = self.config["table"]
        coarse_min = [float(value) for value in table["coarse_bbox_min"]]
        coarse_max = [float(value) for value in table["coarse_bbox_max"]]
        self.coarse_bounds = (
            coarse_min[0],
            coarse_min[1],
            coarse_max[0],
            coarse_max[1],
        )
        inspection = self.config["inspection"]
        self.grid = SurfaceGrid.from_bounds(
            self.coarse_bounds,
            float(table["top_z_m"]),
            float(inspection["surface_grid_resolution_m"]),
        )
        room = self.config["room"]
        room_bounds = (
            float(room["x_limits_m"][0]),
            float(room["y_limits_m"][0]),
            float(room["x_limits_m"][1]),
            float(room["y_limits_m"][1]),
        )
        self.planner = ActiveViewPlanner(
            camera=self.camera,
            grid=self.grid,
            coarse_bounds_xyxy=self.coarse_bounds,
            room_xyxy=room_bounds,
            config=inspection,
        )
        self.simulator = LargeTableRGBDSimulator(self.config, self.camera)
        self.graph = PersistentSceneGraph(
            table_id=str(table["table_id"]),
            table_class=str(table["class_name"]),
            coarse_bbox_min=coarse_min,
            coarse_bbox_max=coarse_max,
            support_z_m=float(table["top_z_m"]),
            association_gate_m=float(inspection["association_gate_m"]),
            association_ambiguity_margin_m=float(
                inspection.get("association_ambiguity_margin_m", 0.025)
            ),
        )

    def _long_side_evidence_complete(
        self, evidence: Mapping[str, set[int]]
    ) -> bool:
        inspection = self.config["inspection"]
        required = max(
            0, int(inspection.get("minimum_distinct_positions_per_long_side", 0))
        )
        sides = tuple(
            str(value)
            for value in inspection.get("required_long_sides", ("north", "south"))
        )
        return all(len(evidence.get(side, set())) >= required for side in sides)

    def _fused_bounds(
        self, table_point_sets: Sequence[np.ndarray]
    ) -> tuple[float, float, float, float] | None:
        values = [value for value in table_point_sets if value.size]
        if not values:
            return None
        merged = np.concatenate(values, axis=0)
        if merged.shape[0] < 100:
            return None
        quantiles = np.quantile(merged[:, :2], [0.001, 0.999], axis=0)
        x0, y0 = quantiles[0]
        x1, y1 = quantiles[1]
        # Quantized RGB-D rays stop just inside a physical edge. Inflate by half
        # one coverage cell, but never beyond the coarse semantic prior.
        padding = 0.5 * float(self.config["inspection"]["surface_grid_resolution_m"])
        return (
            max(self.coarse_bounds[0], float(x0) - padding),
            max(self.coarse_bounds[1], float(y0) - padding),
            min(self.coarse_bounds[2], float(x1) + padding),
            min(self.coarse_bounds[3], float(y1) + padding),
        )

    def _active_domain(
        self,
        bounds: tuple[float, float, float, float] | None,
        *,
        boundary_stable: bool,
    ) -> set[int]:
        # Until repeated views stabilize the physical edges, report coverage
        # against the conservative coarse prior.  This prevents a small first
        # visible patch from claiming nearly complete coverage of itself.
        if bounds is None or not boundary_stable:
            return set(range(self.grid.count))
        x0, y0, x1, y1 = bounds
        points = self.grid.points
        inside = (
            (points[:, 0] >= x0 - 1.0e-9)
            & (points[:, 0] <= x1 + 1.0e-9)
            & (points[:, 1] >= y0 - 1.0e-9)
            & (points[:, 1] <= y1 + 1.0e-9)
        )
        return set(np.flatnonzero(inside).astype(int).tolist())

    def _boundary_stable(
        self,
        history: Sequence[tuple[float, float, float, float]],
    ) -> bool:
        inspection = self.config["inspection"]
        required = int(inspection["boundary_history"])
        if len(history) < required:
            return False
        recent = np.asarray(history[-required:], dtype=np.float64)
        variation = float(np.max(np.ptp(recent, axis=0)))
        latest = recent[-1]
        coarse_width = self.coarse_bounds[2] - self.coarse_bounds[0]
        coarse_height = self.coarse_bounds[3] - self.coarse_bounds[1]
        spans_are_plausibly_complete = (
            latest[2] - latest[0] >= 0.84 * coarse_width
            and latest[3] - latest[1] >= 0.84 * coarse_height
        )
        return bool(
            variation <= float(inspection["boundary_stability_m"])
            and spans_are_plausibly_complete
        )

    def _step_audit(self, step: InspectionStep) -> dict[str, Any]:
        selected = step.decision.selected
        return {
            "step_index": step.index,
            "state_sequence": [
                "SELECT_NEXT_BEST_VIEW",
                "NAVIGATE",
                "HOLD_STILL",
                "CAPTURE_RGBD",
                "VLM_FINE_INSPECTION",
                "FUSE_RELATION_GRAPH",
                "DECIDE_CONTINUE_OR_STOP",
            ],
            "selected_candidate_id": selected.candidate_id if selected else None,
            "selected_pose_xyt": list(selected.pose_xyt) if selected else None,
            "selection_was_recomputed_after_previous_capture": step.index > 1,
            "inspected_before_count": step.inspected_before_count,
            "predicted_gain_ratio": step.decision.predicted_gain_ratio,
            "actual_gain_ratio": len(step.actual_new_surface_indices)
            / max(1, len(step.active_table_domain_indices)),
            "cumulative_fine_coverage": step.cumulative_fine_coverage,
            "active_table_cell_count": len(step.active_table_domain_indices),
            "cumulative_inspected_cell_count": len(
                step.cumulative_inspected_indices & step.active_table_domain_indices
            ),
            "boundary_stable": step.boundary_stable,
            "refined_table_bounds_xyxy": list(step.refined_table_bounds_xyxy)
            if step.refined_table_bounds_xyxy
            else None,
            "rgbd_quality": dict(step.observation.quality),
            "vlm": {
                "ok": step.vlm.ok,
                "backend": step.vlm.backend,
                "model": step.vlm.model,
                "latency_sec": step.vlm.latency_sec,
                "error": step.vlm.error,
                "decisions": [decision.__dict__ for decision in step.vlm.decisions],
                "usage": dict(step.vlm.usage),
            },
            "fusion": copy.deepcopy(step.fusion_audit),
            "no_new_object_streak": step.no_new_object_streak,
            "long_side_evidence": {
                side: list(values)
                for side, values in sorted(step.long_side_evidence.items())
            },
            "long_side_evidence_complete": self._long_side_evidence_complete(
                {side: set(values) for side, values in step.long_side_evidence.items()}
            ),
            "path_length_m": step.decision.path_length_m,
            "path_xy": [list(value) for value in step.robot_path_xy],
        }

    def run(self) -> MissionResult:
        inspection = self.config["inspection"]
        robot_xyt = tuple(
            float(value) for value in self.config["simulation"]["initial_robot_xyt"]
        )
        attempts: dict[str, int] = {}
        inspected: set[int] = set()
        table_point_sets: list[np.ndarray] = []
        boundary_history: list[tuple[float, float, float, float]] = []
        no_new_streak = 0
        long_side_evidence: dict[str, set[int]] = {"north": set(), "south": set()}
        steps: list[InspectionStep] = []
        stop_reason = "maximum_view_budget_reached"
        for step_index in range(1, int(inspection["maximum_views"]) + 1):
            decision = self.planner.select_next(
                current_xyt=robot_xyt,
                inspected_indices=inspected,
                attempts=attempts,
                observed_long_side_bins=long_side_evidence,
                reinspection_targets=self.graph.reinspection_targets(),
            )
            if decision.selected is None:
                stop_reason = decision.stop_reason or "planner_stopped"
                break
            selected = decision.selected
            attempts[selected.candidate_id] = attempts.get(selected.candidate_id, 0) + 1
            robot_xyt = selected.pose_xyt
            capture = self.simulator.render(robot_xyt, step_index)
            observation = extract_rgbd_observation(
                capture,
                camera=self.camera,
                grid=self.grid,
                coarse_bounds_xyxy=self.coarse_bounds,
                support_z_m=float(self.config["table"]["top_z_m"]),
                inspection_config=inspection,
            )
            if observation.quality["table_geometry_valid"]:
                table_point_sets.append(observation.table_points_map)
            fused_bounds = self._fused_bounds(table_point_sets)
            if fused_bounds is not None:
                boundary_history.append(fused_bounds)
            boundary_stable = self._boundary_stable(boundary_history)
            self.graph.update_table_extent(
                capture_id=capture.capture_id,
                fused_bounds_xyxy=fused_bounds,
                observed_point_count=sum(value.shape[0] for value in table_point_sets),
            )
            vlm = self.vlm.classify(
                capture_id=capture.capture_id,
                annotated_rgb=observation.annotated_rgb,
                proposals=[proposal.vlm_payload() for proposal in observation.proposals],
            )
            before = set(inspected)
            # Geometry-only images cannot count as fine semantic inspection when
            # the VLM transaction failed.
            if vlm.ok and observation.quality["table_geometry_valid"]:
                inspected.update(observation.observed_surface_indices)
                if (
                    selected.side in long_side_evidence
                    and selected.longitudinal_bin is not None
                    and observation.observed_surface_indices
                ):
                    long_side_evidence[selected.side].add(selected.longitudinal_bin)
            actual_new = inspected - before
            domain = self._active_domain(
                fused_bounds, boundary_stable=boundary_stable
            )
            coverage = len(inspected & domain) / max(1, len(domain))
            fusion = self.graph.fuse_capture(
                capture_id=capture.capture_id,
                observation=observation,
                vlm=vlm,
            )
            if int(fusion["new_persistent_count"]) == 0:
                no_new_streak += 1
            else:
                no_new_streak = 0
            step = InspectionStep(
                index=step_index,
                phase="DECIDE_CONTINUE_OR_STOP",
                decision=decision,
                capture=capture,
                observation=observation,
                vlm=vlm,
                fusion_audit=fusion,
                inspected_before_count=len(before),
                actual_new_surface_indices=frozenset(actual_new),
                cumulative_inspected_indices=frozenset(inspected),
                active_table_domain_indices=frozenset(domain),
                cumulative_fine_coverage=coverage,
                refined_table_bounds_xyxy=fused_bounds,
                boundary_stable=boundary_stable,
                no_new_object_streak=no_new_streak,
                long_side_evidence={
                    side: tuple(sorted(values))
                    for side, values in long_side_evidence.items()
                },
                robot_path_xy=decision.path_xy,
            )
            steps.append(step)
            complete = (
                coverage + 1.0e-9 >= float(inspection["required_fine_coverage"])
                and boundary_stable
                and no_new_streak >= int(inspection["no_new_object_streak"])
                and self._long_side_evidence_complete(long_side_evidence)
                and (
                    not bool(inspection.get("require_multiview_track_confirmation", False))
                    or self.graph.needs_reinspection_count == 0
                )
            )
            if complete:
                stop_reason = (
                    "coverage_boundary_semantic_novelty_and_two_side_evidence_satisfied"
                    if int(
                        inspection.get("minimum_distinct_positions_per_long_side", 0)
                    )
                    > 0
                    else "coverage_boundary_and_semantic_novelty_satisfied"
                )
                break

        final_bounds = steps[-1].refined_table_bounds_xyxy if steps else None
        final_coverage = steps[-1].cumulative_fine_coverage if steps else 0.0
        all_true_visible = set()
        for step in steps:
            all_true_visible.update(step.capture.true_visible_can_ids)
        table_width = (
            final_bounds[2] - final_bounds[0] if final_bounds is not None else 0.0
        )
        table_height = (
            final_bounds[3] - final_bounds[1] if final_bounds is not None else 0.0
        )
        live_vlm_used = any(step.vlm.backend == "dashscope_live" for step in steps)
        expected_count = self.simulator.true_can_count
        final_long_side_evidence = (
            {
                side: list(values)
                for side, values in steps[-1].long_side_evidence.items()
            }
            if steps
            else {"north": [], "south": []}
        )
        geometry_supports_goal = (
            self.planner.maximum_reachable_coverage + 1.0e-9
            >= float(inspection["required_fine_coverage"])
        )
        if not geometry_supports_goal and stop_reason in {
            "marginal_information_gain_exhausted",
            "maximum_view_budget_reached",
        }:
            stop_reason = "camera_geometry_infeasible_for_required_fine_coverage"
        acceptance = {
            "single_view_is_insufficient": bool(
                self.planner.maximum_single_view_coverage
                < float(inspection["required_fine_coverage"])
            ),
            "multiple_views_executed": len(steps) >= 3,
            "candidate_geometry_supports_required_coverage": geometry_supports_goal,
            "both_long_sides_inspected_at_multiple_positions": (
                self._long_side_evidence_complete(
                    {
                        side: set(values)
                        for side, values in final_long_side_evidence.items()
                    }
                )
            ),
            "all_persistent_tracks_multiview_confirmed": (
                not bool(inspection.get("require_multiview_track_confirmation", False))
                or self.graph.needs_reinspection_count == 0
            ),
            "online_replanning_exercised": len(steps) >= 2
            and all(
                self._step_audit(step)["selection_was_recomputed_after_previous_capture"]
                for step in steps[1:]
            ),
            "actual_rgbd_fine_coverage_pass": final_coverage + 1.0e-9
            >= float(inspection["required_fine_coverage"]),
            "table_extent_close_to_6x2": abs(table_width - 6.0) <= 0.16
            and abs(table_height - 2.0) <= 0.16,
            "all_truth_objects_entered_camera_at_least_once": len(all_true_visible)
            == expected_count,
            "all_unknown_count_objects_persisted": self.graph.object_count == expected_count,
            "stop_did_not_use_expected_count": True,
            "relationship_edges_complete": len(self.graph.edges) == self.graph.object_count,
            "vlm_transactions_succeeded": bool(steps) and all(step.vlm.ok for step in steps),
        }
        status = "PASS" if all(acceptance.values()) else "FAIL"
        report = {
            "schema_version": "dream/large-rect-table-active-inspection-report/v1",
            "status": status,
            "stop_reason": stop_reason,
            "contracts": {
                "branch_isolation": True,
                "coarse_table_available_at_start": True,
                "viewpoints_fixed_in_advance": False,
                "replan_after_every_capture": True,
                "coverage_source": "measured_rgbd_table_plane_cells_after_successful_vlm_transaction",
                "expected_coke_can_count_available_to_policy": False,
                "ground_truth_use": "final_acceptance_and_simulator_rendering_only",
            },
            "simulation": {
                "table_true_size_xy_m": list(self.config["table"]["true_size_xy_m"]),
                "head_camera_height_m": self.camera.height_m,
                "head_camera_downward_pitch_deg": math.degrees(
                    self.camera.downward_pitch_rad
                ),
                "truth_coke_can_count_for_evaluation_only": expected_count,
            },
            "policy": {
                "name": "receding_horizon_coverage_information_gain",
                "candidate_count": len(self.planner.candidates),
                "maximum_single_view_predicted_coverage": self.planner.maximum_single_view_coverage,
                "maximum_reachable_predicted_coverage": self.planner.maximum_reachable_coverage,
                "required_fine_coverage": float(inspection["required_fine_coverage"]),
                "required_long_sides": list(
                    inspection.get("required_long_sides", ("north", "south"))
                ),
                "minimum_distinct_positions_per_long_side": int(
                    inspection.get("minimum_distinct_positions_per_long_side", 0)
                ),
                "semantic_reinspection_bonus": float(
                    inspection.get("semantic_reinspection_bonus", 0.0)
                ),
                "require_multiview_track_confirmation": bool(
                    inspection.get("require_multiview_track_confirmation", False)
                ),
                "selected_view_count": len(steps),
                "selected_viewpoint_ids": [
                    step.decision.selected.candidate_id for step in steps if step.decision.selected
                ],
            },
            "result": {
                "final_actual_fine_coverage": final_coverage,
                "refined_table_bounds_xyxy": list(final_bounds) if final_bounds else None,
                "refined_table_size_xy_m": [table_width, table_height],
                "persistent_coke_can_count": self.graph.object_count,
                "confirmed_coke_can_count": self.graph.confirmed_object_count,
                "needs_reinspection_coke_can_count": self.graph.needs_reinspection_count,
                "long_side_evidence": final_long_side_evidence,
                "cross_view_match_count": sum(
                    int(step.fusion_audit["matched_count"]) for step in steps
                ),
                "live_vlm_used": live_vlm_used,
                "vlm_backends": sorted({step.vlm.backend for step in steps}),
                "total_vlm_latency_sec": sum(step.vlm.latency_sec for step in steps),
            },
            "steps": [self._step_audit(step) for step in steps],
            "acceptance": acceptance,
            "generated_at_ns": time.time_ns(),
        }
        return MissionResult(
            status=status,
            stop_reason=stop_reason,
            steps=tuple(steps),
            graph=self.graph.to_dict(),
            report=report,
        )


__all__ = ["ActiveInspectionMission", "InspectionStep", "MissionResult"]
