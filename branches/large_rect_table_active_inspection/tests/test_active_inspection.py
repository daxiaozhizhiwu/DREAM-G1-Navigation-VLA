from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import yaml


BRANCH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BRANCH_ROOT / "src"))

from large_table_inspection import ActiveInspectionMission, HeuristicProposalVLM  # noqa: E402
from large_table_inspection.fusion import PersistentSceneGraph  # noqa: E402
from large_table_inspection.geometry import Camera, SurfaceGrid  # noqa: E402
from large_table_inspection.perception import (  # noqa: E402
    ObjectProposal,
    RGBDObservation,
    split_metric_component_indices,
)
from large_table_inspection.planner import ActiveViewPlanner  # noqa: E402
from large_table_inspection.vlm import (  # noqa: E402
    ProposalDecision,
    VLMResult,
    parse_vlm_decisions,
)


def config() -> dict:
    return yaml.safe_load(
        (BRANCH_ROOT / "config" / "large_table_6x2.yaml").read_text(
            encoding="utf-8"
        )
    )


def fixed45_config() -> dict:
    return yaml.safe_load(
        (BRANCH_ROOT / "config" / "large_table_6x2_g1_fixed45.yaml").read_text(
            encoding="utf-8"
        )
    )


def test_single_view_cannot_cover_large_table() -> None:
    payload = config()
    camera = Camera.from_config(payload["camera"])
    table = payload["table"]
    bounds = (
        table["coarse_bbox_min"][0],
        table["coarse_bbox_min"][1],
        table["coarse_bbox_max"][0],
        table["coarse_bbox_max"][1],
    )
    grid = SurfaceGrid.from_bounds(
        bounds,
        table["top_z_m"],
        payload["inspection"]["surface_grid_resolution_m"],
    )
    room = payload["room"]
    planner = ActiveViewPlanner(
        camera=camera,
        grid=grid,
        coarse_bounds_xyxy=bounds,
        room_xyxy=(
            room["x_limits_m"][0],
            room["y_limits_m"][0],
            room["x_limits_m"][1],
            room["y_limits_m"][1],
        ),
        config=payload["inspection"],
    )
    assert planner.maximum_single_view_coverage < payload["inspection"][
        "required_fine_coverage"
    ]
    assert len(planner.candidates) >= 20


def test_next_view_is_recomputed_from_measured_coverage() -> None:
    payload = config()
    mission = ActiveInspectionMission(payload, HeuristicProposalVLM())
    initial = tuple(payload["simulation"]["initial_robot_xyt"])
    first = mission.planner.select_next(
        current_xyt=initial, inspected_indices=set(), attempts={}
    )
    assert first.selected is not None
    second = mission.planner.select_next(
        current_xyt=first.selected.pose_xyt,
        inspected_indices=set(first.predicted_gain_indices),
        attempts={first.selected.candidate_id: 1},
    )
    assert second.selected is not None
    assert second.selected.candidate_id != first.selected.candidate_id
    assert set(second.predicted_gain_indices).isdisjoint(first.predicted_gain_indices)


def _proposal(proposal_id: str, center: tuple[float, float, float]) -> ObjectProposal:
    center_array = np.asarray(center, dtype=np.float64)
    return ObjectProposal(
        proposal_id=proposal_id,
        bbox_xyxy=(10, 10, 30, 70),
        center_map=center,
        bbox_min_map=tuple((center_array - [0.03, 0.03, 0.06]).tolist()),
        bbox_max_map=tuple((center_array + [0.03, 0.03, 0.06]).tolist()),
        point_count=120,
        crop_rgb=np.zeros((64, 32, 3), dtype=np.uint8),
    )


def _observation(capture_id: str, proposals: tuple[ObjectProposal, ...]) -> RGBDObservation:
    return RGBDObservation(
        capture_id=capture_id,
        table_points_map=np.empty((0, 3), dtype=np.float64),
        observed_surface_indices=frozenset(),
        table_bounds_xyxy=None,
        proposals=proposals,
        annotated_rgb=np.zeros((100, 100, 3), dtype=np.uint8),
        quality={},
    )


def _vlm(*proposal_ids: str) -> VLMResult:
    return VLMResult(
        ok=True,
        backend="test",
        model="test",
        decisions=tuple(
            ProposalDecision(proposal_id, "coke_can", 0.95) for proposal_id in proposal_ids
        ),
        raw_response={},
        usage={},
        latency_sec=0.0,
    )


def _vlm_labels(*values: tuple[str, str, float]) -> VLMResult:
    return VLMResult(
        ok=True,
        backend="test",
        model="test",
        decisions=tuple(
            ProposalDecision(proposal_id, label, confidence)
            for proposal_id, label, confidence in values
        ),
        raw_response={},
        usage={},
        latency_sec=0.0,
    )


def test_hungarian_association_preserves_two_close_same_view_instances() -> None:
    graph = PersistentSceneGraph(
        table_id="table",
        table_class="conference table",
        coarse_bbox_min=(-3.2, -1.1, 0.65),
        coarse_bbox_max=(3.2, 1.1, 0.82),
        support_z_m=0.76,
        association_gate_m=0.14,
    )
    first = _observation(
        "capture_01",
        (_proposal("P1", (0.00, 0.00, 0.82)), _proposal("P2", (0.10, 0.00, 0.82))),
    )
    audit = graph.fuse_capture(
        capture_id="capture_01", observation=first, vlm=_vlm("P1", "P2")
    )
    assert audit["new_persistent_count"] == 2
    assert graph.object_count == 2
    second = _observation(
        "capture_02",
        (_proposal("P1", (0.01, 0.00, 0.82)), _proposal("P2", (0.11, 0.00, 0.82))),
    )
    audit = graph.fuse_capture(
        capture_id="capture_02", observation=second, vlm=_vlm("P1", "P2")
    )
    assert audit["matched_count"] == 2
    assert audit["new_persistent_count"] == 0
    assert graph.object_count == 2


def test_vlm_parser_returns_every_proposal_and_normalizes_labels() -> None:
    response = """```json
    {"proposals":[
      {"proposal_id":"P1","label":"Coca-Cola can","confidence":0.91},
      {"proposal_id":"P2","label":"other","confidence":0.88}
    ]}
    ```"""
    decisions = parse_vlm_decisions(response, ["P1", "P2", "P3"])
    assert [decision.label for decision in decisions] == [
        "coke_can",
        "other",
        "uncertain",
    ]
    assert decisions[2].rationale == "missing_from_vlm_response"


def test_vlm_parser_respects_negative_coke_label() -> None:
    decisions = parse_vlm_decisions(
        '{"proposals":[{"proposal_id":"P1","label":"not a Coke can","confidence":0.9}]}',
        ["P1"],
    )
    assert decisions[0].label == "other"


def test_single_conflicting_view_does_not_flip_persistent_class() -> None:
    graph = PersistentSceneGraph(
        table_id="table",
        table_class="conference table",
        coarse_bbox_min=(-3.2, -1.1, 0.65),
        coarse_bbox_max=(3.2, 1.1, 0.82),
        support_z_m=0.76,
        association_gate_m=0.10,
        association_ambiguity_margin_m=0.025,
    )
    first = _observation("capture_01", (_proposal("P1", (0.0, 0.0, 0.82)),))
    graph.fuse_capture(
        capture_id="capture_01",
        observation=first,
        vlm=_vlm_labels(("P1", "coke_can", 0.95)),
    )
    second = _observation("capture_02", (_proposal("P1", (0.01, 0.0, 0.82)),))
    audit = graph.fuse_capture(
        capture_id="capture_02",
        observation=second,
        vlm=_vlm_labels(("P1", "other", 0.90)),
    )
    assert graph.object_count == 1
    assert audit["new_persistent_count"] == 0
    assert audit["conflicting_semantic_match_count"] == 1
    node = next(node for key, node in graph.nodes.items() if key != "table")
    assert node["class_name"] == "coke can"
    assert node["semantic_status"] == "needs_reinspection"
    assert node["semantic_conflict_count"] == 1


def test_ambiguous_midpoint_detection_cannot_merge_two_close_tracks() -> None:
    graph = PersistentSceneGraph(
        table_id="table",
        table_class="conference table",
        coarse_bbox_min=(-3.2, -1.1, 0.65),
        coarse_bbox_max=(3.2, 1.1, 0.82),
        support_z_m=0.76,
        association_gate_m=0.10,
        association_ambiguity_margin_m=0.025,
    )
    first = _observation(
        "capture_01",
        (_proposal("P1", (0.00, 0.00, 0.82)), _proposal("P2", (0.10, 0.00, 0.82))),
    )
    graph.fuse_capture(
        capture_id="capture_01", observation=first, vlm=_vlm("P1", "P2")
    )
    ambiguous = _observation(
        "capture_02", (_proposal("P1", (0.05, 0.00, 0.82)),)
    )
    audit = graph.fuse_capture(
        capture_id="capture_02", observation=ambiguous, vlm=_vlm("P1")
    )
    assert graph.object_count == 2
    assert audit["matched_count"] == 0
    assert audit["new_persistent_count"] == 0
    assert audit["ambiguous_detection_count"] == 1


def test_metric_clustering_splits_image_connected_nearby_instances() -> None:
    rng = np.random.default_rng(7)
    first = rng.normal((0.00, 0.00, 0.82), (0.003, 0.003, 0.01), (80, 3))
    second = rng.normal((0.08, 0.00, 0.82), (0.003, 0.003, 0.01), (80, 3))
    clusters = split_metric_component_indices(
        np.concatenate((first, second), axis=0),
        neighbor_radius_m=0.012,
        minimum_points=28,
    )
    assert len(clusters) == 2
    assert sorted(len(cluster) for cluster in clusters) == [80, 80]


def test_fixed45_policy_requires_both_long_sides_and_reports_geometry_ceiling() -> None:
    payload = fixed45_config()
    mission = ActiveInspectionMission(payload, HeuristicProposalVLM())
    result = mission.run()
    evidence = result.report["result"]["long_side_evidence"]
    assert len(evidence["north"]) >= 4
    assert len(evidence["south"]) >= 4
    assert result.report["acceptance"][
        "both_long_sides_inspected_at_multiple_positions"
    ] is True
    assert mission.planner.maximum_reachable_coverage < payload["inspection"][
        "required_fine_coverage"
    ]
    assert result.report["acceptance"][
        "candidate_geometry_supports_required_coverage"
    ] is False
    assert result.status == "FAIL"


def test_end_to_end_6x2_table_closed_loop_and_graph() -> None:
    result = ActiveInspectionMission(config(), HeuristicProposalVLM()).run()
    assert result.status == "PASS"
    assert result.stop_reason == "coverage_boundary_and_semantic_novelty_satisfied"
    assert 3 <= len(result.steps) <= 12
    assert len({step.decision.selected.candidate_id for step in result.steps}) >= 3
    assert result.steps[0].cumulative_fine_coverage < 0.60
    assert result.report["result"]["final_actual_fine_coverage"] >= 0.92
    width, height = result.report["result"]["refined_table_size_xy_m"]
    assert abs(width - 6.0) <= 0.16
    assert abs(height - 2.0) <= 0.16
    assert result.report["contracts"]["expected_coke_can_count_available_to_policy"] is False
    assert result.report["acceptance"]["all_unknown_count_objects_persisted"] is True
    assert all(
        edge["relation"] == "on" and edge["parent_id"] == "meeting_table_001"
        for edge in result.graph["edges"]
    )


class _FailFirstVLM:
    def __init__(self) -> None:
        self.delegate = HeuristicProposalVLM()
        self.calls = 0

    def classify(self, **kwargs) -> VLMResult:
        self.calls += 1
        if self.calls == 1:
            return VLMResult(
                ok=False,
                backend="failure-injection",
                model="test",
                decisions=(),
                raw_response=None,
                usage={},
                latency_sec=0.0,
                error="injected timeout",
            )
        return self.delegate.classify(**kwargs)


def test_failed_vlm_capture_does_not_claim_fine_coverage() -> None:
    payload = config()
    payload = copy.deepcopy(payload)
    payload["inspection"]["maximum_views"] = 12
    vlm = _FailFirstVLM()
    result = ActiveInspectionMission(payload, vlm).run()
    assert result.steps[0].vlm.ok is False
    assert result.steps[0].cumulative_fine_coverage == 0.0
    assert len(result.steps[0].actual_new_surface_indices) == 0
    assert vlm.calls >= 2
