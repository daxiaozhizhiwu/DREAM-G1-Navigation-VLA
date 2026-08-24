from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "tools" / "finalize_multiview_fine_graph.py"
)
SPEC = importlib.util.spec_from_file_location("finalize_multiview_fine_graph", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def observation(class_name: str, center: list[float], confidence: float = 0.8) -> dict:
    return {
        "class_name": class_name,
        "center": center,
        "confidence": confidence,
        "capture": "capture",
    }


def support(surface_z: float, lower: list[float], upper: list[float]) -> dict:
    return {
        "class_name": "cabinet",
        "support_surface_z": surface_z,
        "bbox_min": lower,
        "bbox_max": upper,
    }


def config() -> dict:
    return {
        "support_classes": ["cabinet", "table"],
        "min_center_above_support_m": -0.04,
        "max_center_above_support_m": 0.17,
        "max_horizontal_support_distance_m": 0.2,
    }


def test_same_class_clustering_keeps_nearby_support_levels_separate() -> None:
    observations = [
        observation("coffee cup", [1.0, 2.0, 1.02]),
        observation("coffee cup", [1.02, 2.01, 1.03]),
        observation("coffee cup", [1.0, 2.0, 1.30]),
    ]
    instances = MODULE.cluster_instances(observations, 0.18)
    assert len(instances) == 2
    assert sorted(len(item["observations"]) for item in instances) == [1, 2]


def test_group_assignment_prefers_support_compatible_with_more_members() -> None:
    instances = [
        {
            "class_name": "pen",
            "center": [1.0, 2.0, 1.10],
            "observations": [],
        },
        {
            "class_name": "notebook",
            "center": [1.2, 2.0, 1.12],
            "observations": [],
        },
        {
            "class_name": "tissue box",
            "center": [1.4, 2.0, 1.13],
            "observations": [],
        },
    ]
    nodes = {
        "upper": support(1.05, [0.8, 1.8, 0.0], [1.5, 2.2, 1.3]),
        "lower": support(0.90, [0.8, 1.8, 0.0], [1.5, 2.2, 1.1]),
    }
    assignments, audit = MODULE.choose_supports(
        instances, [[0, 1, 2]], nodes, config()
    )
    assert assignments == {0: "upper", 1: "upper", 2: "upper"}
    assert audit[0]["parent_id"] == "upper"


def test_inspection_target_breaks_geometric_support_tie() -> None:
    instances = [
        {
            "class_name": "pen",
            "center": [1.0, 2.0, 1.10],
            "observations": [{"capture_target": "observed_surface"}],
        }
    ]
    nodes = {
        "unobserved_cabinet": support(1.09, [0.8, 1.8, 0.0], [1.5, 2.2, 1.3]),
        "observed_surface": support(1.05, [0.8, 1.8, 0.0], [1.5, 2.2, 1.3]),
    }
    assignments, _ = MODULE.choose_supports(instances, [[0]], nodes, config())
    assert assignments == {0: "observed_surface"}


def test_no_compatible_observed_parent_drops_group() -> None:
    instances = [{"class_name": "pen", "center": [5.0, 5.0, 1.1]}]
    nodes = {"far": support(1.0, [0.0, 0.0, 0.0], [1.0, 1.0, 1.2])}
    assignments, audit = MODULE.choose_supports(instances, [[0]], nodes, config())
    assert assignments == {}
    assert audit[0]["status"] == "dropped_no_compatible_observed_coarse_support"


def test_finalized_surface_objects_use_on_relation() -> None:
    coarse = {
        "nodes": {"cabinet": support(1.0, [0, 0, 0], [1, 1, 1.2])},
        "edges": [],
    }
    instances = [
        {
            "class_name": "pen",
            "center": [0.5, 0.5, 1.05],
            "confidence": 0.8,
            "observations": [],
        }
    ]
    build_config = {
        "schema_version": "test",
        "default_fine_object_extent_m": [0.1, 0.1, 0.1],
        "fine_object_extents_m": {},
    }
    graph = MODULE.build_final_graph(coarse, instances, {0: "cabinet"}, build_config)
    local_nodes = [
        node for node_id, node in graph["nodes"].items() if "::local::" in node_id
    ]
    assert local_nodes[0]["parent_relation"] == "on"
    assert graph["edges"][0]["relation"] == "on"
