from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dream.scene_graph.manual_review import (
    ReviewSession,
    add_object,
    commit_review,
    prepare_review_workspace,
    set_object_review_status,
    update_object,
    validate_review_state,
)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def make_run(tmp_path: Path) -> Path:
    run = tmp_path / "g1_complete_teleop_twin_test"
    semantic = run / "semantic" / "session"
    graph_dir = semantic / "scene_graph"
    graph_dir.mkdir(parents=True)
    xyz = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.2, 0.0, 0.2],
            [0.4, 0.2, 0.4],
            [1.0, 1.0, 0.0],
            [1.1, 1.0, 0.3],
            [1.2, 1.1, 0.6],
            [2.0, 1.0, 0.0],
            [2.1, 1.1, 0.5],
        ],
        dtype=np.float32,
    )
    with (semantic / "semantic_map.pkl").open("wb") as handle:
        pickle.dump(
            {
                "combined_xyz": xyz,
                "combined_rgb": np.full((len(xyz), 3), 0.5, dtype=np.float32),
                "combined_feats": np.ones((len(xyz), 4), dtype=np.float32),
                "combined_weights": np.ones(len(xyz), dtype=np.float32),
            },
            handle,
        )
    objects = [
        {
            "object_id": "table_1",
            "class_name": "table",
            "bbox_min": [-0.4, -0.4, -0.1],
            "bbox_max": [0.6, 0.5, 0.8],
            "bbox_extent": [1.0, 0.9, 0.9],
            "center": [0.1, 0.05, 0.35],
            "confidence": 0.2,
            "semantic_score_mean": 0.15,
            "num_points": 3,
            "source_obs_ids": [1, 2],
            "geometry_stats": {},
        },
        {
            "object_id": "chair_1",
            "class_name": "chair",
            "bbox_min": [0.8, 0.8, -0.1],
            "bbox_max": [1.4, 1.3, 0.9],
            "bbox_extent": [0.6, 0.5, 1.0],
            "center": [1.1, 1.05, 0.4],
            "confidence": 0.18,
            "semantic_score_mean": 0.14,
            "num_points": 3,
            "source_obs_ids": [2],
            "geometry_stats": {},
        },
    ]
    write_json(graph_dir / "scene_objects.json", {"object_count": 2, "objects": objects})
    nodes = {
        "floor_0": {
            "node_id": "floor_0",
            "class_name": "floor",
            "center": [0.0, 0.0, -0.1],
            "evidence": {"floor_height": -0.1},
        }
    }
    for obj in objects:
        nodes[obj["object_id"]] = {
            "node_id": obj["object_id"],
            "class_name": obj["class_name"],
            "parent_id": "floor_0",
            "parent_relation": "on",
            "center": obj["center"],
            "bbox_min": obj["bbox_min"],
            "bbox_max": obj["bbox_max"],
        }
    write_json(
        graph_dir / "scene_graph.json",
        {
            "graph_id": "fixture",
            "root_id": "floor_0",
            "nodes": nodes,
            "edges": [
                {"parent_id": "floor_0", "child_id": obj["object_id"], "relation": "on"}
                for obj in objects
            ],
        },
    )
    write_json(graph_dir / "persistent_scene_objects.json", {"objects": objects})
    Image.fromarray(np.full((80, 100), 205, dtype=np.uint8)).save(
        semantic / "nav_map_latest.pgm"
    )
    write_json(
        semantic / "nav_map_latest.json",
        {
            "exported_resolution_m_per_pixel": 0.05,
            "origin_xy_m": [-1.0, -1.0],
        },
    )
    (semantic / "nav_map_latest.yaml").write_text(
        "image: nav_map_latest.pgm\nresolution: 0.05\norigin: [-1.0, -1.0, 0.0]\n",
        encoding="utf-8",
    )
    write_json(
        semantic / "run_summary.json",
        {"processed_keyframes": 120, "stopped_reason": "ctrl_c_graceful_stop"},
    )
    write_json(run / "complete_stack_summary.json", {"outcome": "interrupted"})
    write_json(
        run / "twin/nvblox/mesh_stream/report.json",
        {"status": "PASS", "vertices": 100, "triangles": 50, "rejected_updates": 0},
    )
    write_json(
        run / "twin/active_object/pose_tf/report.json",
        {
            "received_packets": 100,
            "published_transforms": 100,
            "rejected_packets": 0,
            "ground_consistency_gate": {"opened": True},
        },
    )
    write_json(
        run / "twin/active_object/twin/live/omnigibson/report.json",
        {"status": "PASS", "articulation_floor_alignment_verified": True},
    )
    return run


def accept_all(artifacts: dict[str, Path], state: dict) -> dict:
    for obj in list(state["objects"]):
        state = set_object_review_status(artifacts, state, obj["object_id"], "accepted")
    return state


def test_review_crud_is_non_destructive_and_audited(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    source = run / "semantic/session/scene_graph/scene_objects.json"
    original = source.read_bytes()
    prepared = prepare_review_workspace(run)
    artifacts, state = prepared["artifacts"], prepared["state"]
    state = update_object(
        artifacts,
        state,
        "chair_1",
        class_name="fridge",
        center=[1.2, 1.0, 0.5],
        size=[0.7, 0.7, 1.2],
        yaw_deg=10.0,
        parent_id="floor_0",
        relation="on",
        review_status="accepted",
        notes="manual relabel",
    )
    state, added = add_object(
        artifacts,
        state,
        class_name="chair",
        center=[2.0, 1.0, 0.4],
        size=[0.6, 0.6, 0.8],
    )
    state = set_object_review_status(artifacts, state, "table_1", "deleted")
    assert added == "manual_chair_001"
    assert not validate_review_state(state)
    assert source.read_bytes() == original
    audit = (run / "manual_review/audit_log.jsonl").read_text(encoding="utf-8")
    assert "update_object" in audit
    assert "add_object" in audit
    assert "set_review_status" in audit


def test_review_commit_synchronizes_graph_semantic_map_and_2d_products(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    prepared = prepare_review_workspace(run)
    artifacts, state = prepared["artifacts"], prepared["state"]
    state = accept_all(artifacts, state)
    bundle = commit_review(
        artifacts,
        state,
        require_all_reviewed=True,
        materialize_semantic_map=True,
    )
    revision = run / "manual_review/revisions/rev_0001"
    assert bundle["revision"] == 1
    assert (revision / "scene_objects.json").exists()
    assert (revision / "scene_objects.pkl").exists()
    assert (revision / "scene_graph.json").exists()
    assert (revision / "scene_graph.html").exists()
    assert (revision / "scene_graph_spatial.html").exists()
    assert (revision / "debug_objects.ply").exists()
    assert (revision / "nav_map_reviewed.pgm").exists()
    assert (revision / "nav_map_reviewed_overlay.png").exists()
    assert (revision / "semantic_objects_2d.png").exists()
    reviewed_map = run / "manual_review/materialized/semantic_map_reviewed.pkl"
    with reviewed_map.open("rb") as handle:
        payload = pickle.load(handle)
    assert payload["manual_review"]["revision"] == 1
    assert payload["manual_object_index"].shape == (8,)
    assert payload["manual_class_index"].shape == (8,)
    graph = json.loads((revision / "scene_graph.json").read_text(encoding="utf-8"))
    assert set(graph["nodes"]) == {"floor_0", "table_1", "chair_1"}
    assert all(edge["parent_id"] == "floor_0" for edge in graph["edges"])
    latest = json.loads((run / "manual_review/latest_review.json").read_text())
    assert latest["revision"] == 1


def test_real_review_session_contract_can_build_dash_app(tmp_path: Path) -> None:
    run = make_run(tmp_path)
    session = ReviewSession(run)
    assert session.quality["capture"]["semantic_points"] == 8
    assert session.quality["timing_and_mesh"]["nvblox_status"] == "PASS"
    from tools.g1_scene_review_app import (
        create_app,
        height_highlight_summary,
        make_3d_figure,
        parse_geometry_form_values,
    )

    args = type("Args", (), {"max_cloud_points": 100})()
    app = create_app(session, args)
    assert app.title == "DREAM 粗粒度场景人工核查"

    def component_by_id(component: object, component_id: str) -> object | None:
        if getattr(component, "id", None) == component_id:
            return component
        children = getattr(component, "children", None)
        if children is None:
            return None
        if not isinstance(children, (list, tuple)):
            children = [children]
        for child in children:
            found = component_by_id(child, component_id)
            if found is not None:
                return found
        return None

    # Source boxes carry four decimal places.  The inputs must accept those
    # values, otherwise the browser reports untouched fields as None when the
    # operator edits only one center coordinate.
    for component_id in ("center-x", "center-y", "center-z", "size-x", "size-y", "size-z"):
        component = component_by_id(app.layout, component_id)
        assert component is not None
        assert component.step == 0.0001
    assert component_by_id(app.layout, "yaw-deg").step == 0.001

    center, size, yaw = parse_geometry_form_values(
        -2.879, 1.0449, 0.177, 0.7269, 0.4632, 0.5363, 28
    )
    assert center == [-2.879, 1.0449, 0.177]
    assert size == [0.7269, 0.4632, 0.5363]
    assert yaw == 28.0
    with pytest.raises(ValueError, match="尺寸 W"):
        parse_geometry_form_values(-2.879, 1.0449, 0.177, 0.7269, None, 0.5363, 28)

    mode = component_by_id(app.layout, "cloud-display-mode")
    threshold = component_by_id(app.layout, "above-ground-threshold")
    assert mode is not None and mode.value == "height"
    assert threshold is not None and threshold.value == 0.05
    highlighted = make_3d_figure(
        session,
        session.state,
        "chair_1",
        100,
        display_mode="height",
        above_ground_threshold_m=0.15,
    )
    trace_names = [trace.name for trace in highlighted.data]
    assert any(str(name).startswith("高于地面") for name in trace_names)
    assert any(str(name).startswith("地面/阈值以下") for name in trace_names)
    elevated_trace = next(
        trace for trace in highlighted.data if str(trace.name).startswith("高于地面")
    )
    ground_trace = next(
        trace for trace in highlighted.data if str(trace.name).startswith("地面/阈值以下")
    )
    assert elevated_trace.marker.color == "#d6dde1"
    assert elevated_trace.marker.colorscale is None
    assert elevated_trace.marker.showscale is None
    assert ground_trace.marker.color == "#6c747a"
    assert not any(trace.type == "surface" for trace in highlighted.data)
    assert "高于地面 0.15 m" in height_highlight_summary(session, session.state, 0.15)

    rgb = make_3d_figure(
        session,
        session.state,
        None,
        100,
        display_mode="rgb",
    )
    assert rgb.data[0].name == "原始 RGB 点云"
