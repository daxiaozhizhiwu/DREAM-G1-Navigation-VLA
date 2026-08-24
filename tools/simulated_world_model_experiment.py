#!/usr/bin/env python3
"""Prepare and finalize reproducible DREAM simulation experiment episodes."""

from __future__ import annotations

import argparse
import copy
import hashlib
import html
import json
import math
import os
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.baseline import build_baseline_package  # noqa: E402
from dream.scene_graph import sanitize_fine_scene_graph  # noqa: E402
from dream.scene_graph.fine_graph import refresh_global_parent_geometry  # noqa: E402
from dream.scene_graph.taxonomy import load_taxonomy_aliases  # noqa: E402
from dream.simulation import (  # noqa: E402
    build_fine_grained_ground_truth,
    build_ground_truth_scene_graph,
    evaluate_fine_grained_scene_graph,
    evaluate_navigation_occupancy,
    evaluate_scene_graph,
    frustum_exposed_node_ids,
    observable_ground_truth_node_ids,
    write_navigation_ground_truth,
    load_experiment_config,
    serialize_camera_sweep_offsets_degrees,
    serialize_class_depth_consistency_ratios,
    serialize_class_projected_area_ratios,
)
from dream.navigation.viewpoint import (  # noqa: E402
    serialize_inspection_support_focus_classes,
    serialize_inspection_support_focus_height_offsets,
)


DEFAULT_CONFIG = ROOT / "configs/simulation/hotel_suite_large_world_model.yaml"
LAST_ENV = Path("/tmp/dream_sim_last_episode.env")


def load_yaml(path: Path) -> dict[str, Any]:
    return load_experiment_config(path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def freeze_dynamic_object_schedule(
    config: dict[str, Any],
    episode: Path,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Copy the configured fine-object schedule into the immutable episode."""

    frozen_config = copy.deepcopy(config)
    evaluation = frozen_config.get("evaluation") or {}
    configured_schedule = evaluation.get("dynamic_object_schedule")
    if not configured_schedule:
        return frozen_config, None

    source = Path(str(configured_schedule)).expanduser()
    if not source.is_absolute():
        source = ROOT / source
    source = source.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"dynamic object schedule does not exist: {source}")

    frozen_path = episode / "frozen_inputs" / "dynamic_object_schedule.json"
    frozen_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, frozen_path)
    source_sha256 = file_sha256(source)
    frozen_sha256 = file_sha256(frozen_path)
    if frozen_sha256 != source_sha256:
        raise RuntimeError(
            "dynamic object schedule snapshot hash mismatch immediately after copy: "
            f"source={source}, frozen={frozen_path}"
        )

    frozen_config.setdefault("evaluation", {})[
        "dynamic_object_schedule"
    ] = str(frozen_path)
    return frozen_config, {
        "source_path": str(source),
        "snapshot_path": str(frozen_path),
        "sha256": frozen_sha256,
    }


def verify_frozen_dynamic_object_schedule(
    config: dict[str, Any],
    manifest: dict[str, Any],
) -> None:
    """Verify the schedule snapshot recorded by a prepared episode."""

    record = (manifest.get("frozen_inputs") or {}).get(
        "dynamic_object_schedule"
    )
    if not record:
        return
    frozen_path = Path(str(record.get("snapshot_path") or "")).expanduser()
    expected_sha256 = str(record.get("sha256") or "").strip()
    if not frozen_path.is_file() or not expected_sha256:
        raise RuntimeError(
            "episode dynamic object schedule snapshot is missing or has no SHA256: "
            f"{frozen_path}"
        )
    actual_sha256 = file_sha256(frozen_path)
    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            "episode dynamic object schedule snapshot hash mismatch: "
            f"expected={expected_sha256}, actual={actual_sha256}, path={frozen_path}"
        )

    configured = (config.get("evaluation") or {}).get(
        "dynamic_object_schedule"
    )
    configured_path = Path(str(configured or "")).expanduser()
    if not configured_path.is_absolute():
        configured_path = ROOT / configured_path
    if configured_path.resolve() != frozen_path.resolve():
        raise RuntimeError(
            "episode config does not reference its frozen dynamic object "
            f"schedule: configured={configured_path}, frozen={frozen_path}"
        )


def load_episode_config(
    episode: Path,
    manifest: dict[str, Any],
) -> tuple[dict[str, Any], Path]:
    """Load the immutable resolved config captured when the episode started."""

    configured_snapshot = manifest.get("config_snapshot_path")
    snapshot = (
        Path(str(configured_snapshot)).expanduser().resolve()
        if configured_snapshot
        else episode / "config_snapshot.yaml"
    )
    if snapshot.is_file():
        expected_sha256 = str(manifest.get("config_snapshot_sha256") or "").strip()
        actual_sha256 = file_sha256(snapshot)
        if expected_sha256 and actual_sha256 != expected_sha256:
            raise RuntimeError(
                "episode config snapshot hash mismatch: "
                f"expected={expected_sha256}, actual={actual_sha256}, path={snapshot}"
            )
        config = load_yaml(snapshot)
        verify_frozen_dynamic_object_schedule(config, manifest)
        return config, snapshot

    # Compatibility for episodes created before resolved snapshots were
    # recorded in the manifest.
    source = Path(str(manifest["config_path"])).expanduser().resolve()
    return load_yaml(source), source


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    return result if math.isfinite(result) else float(default)


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def split_names(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def fine_inspection_mode_executed_vlm(value: Any) -> bool:
    """Return whether a fine-inspection summary represents real VLM execution.

    Online execution is reconciled against the finalized coarse graph without
    making more API calls, so both the pre- and post-reconciliation modes must
    retain their execution semantics in the final audit.
    """

    return str(value or "") in {
        "execute",
        "online_execute",
        "online_execute_reconciled",
    }


def load_class_file(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def successful_active_inspection_parent_ids(
    fine_inspection_summary: dict[str, Any] | None,
) -> list[str]:
    """Return predicted fixture IDs backed by a completed active capture.

    This reads algorithm-produced execution records only. The returned IDs are
    mapped to coarse GT parents later, inside final evaluation.
    """

    parent_ids: set[str] = set()
    for record in (fine_inspection_summary or {}).get("records") or []:
        if not isinstance(record, dict) or str(record.get("status")) != "completed":
            continue
        result = record.get("result") if isinstance(record.get("result"), dict) else {}
        if str(result.get("state")) != "inspection_completed":
            continue
        active_match = (
            record.get("active_capture_match")
            if isinstance(record.get("active_capture_match"), dict)
            else {}
        )
        selected = (
            record.get("selected_observation")
            if isinstance(record.get("selected_observation"), dict)
            else {}
        )
        contract = (
            selected.get("support_view_contract")
            if isinstance(selected.get("support_view_contract"), dict)
            else {}
        )
        if not active_match.get("capture_id"):
            continue
        if str(selected.get("selection_source")) != "active_arrival_highres_capture":
            continue
        if contract.get("passed") is not True:
            continue
        parent_id = str(record.get("target_id") or result.get("target_object_id") or "")
        if parent_id:
            parent_ids.add(parent_id)
    return sorted(parent_ids)


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _graph_node_rows(graph: dict[str, Any]) -> list[dict[str, Any]]:
    nodes = graph.get("nodes") or {}
    values = nodes.values() if isinstance(nodes, dict) else nodes
    rows = []
    for node in values:
        if not isinstance(node, dict):
            continue
        evidence = node.get("evidence") or {}
        rows.append(
            {
                "node_id": node.get("node_id") or node.get("object_id"),
                "class_name": node.get("class_name"),
                "source_class_name": evidence.get("source_class_name"),
                "source_name": evidence.get("source_name"),
                "center": node.get("center"),
                "parent_id": node.get("parent_id"),
                "parent_relation": node.get("parent_relation"),
                "confidence": node.get("confidence"),
            }
        )
    return rows


def _class_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        name = str(row.get("class_name") or "unknown")
        counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items()))


def write_world_model_audit(
    path: Path,
    *,
    config: dict[str, Any],
    object_summary: dict[str, Any],
    ground_truth: dict[str, Any],
    predicted: dict[str, Any] | None,
    evaluation: dict[str, Any] | None,
    fine_inspection: dict[str, Any] | None,
    inspection_capture_index: dict[str, Any] | None,
    visited_fixtures: dict[str, Any] | None,
    requested_pipeline: dict[str, Any] | None = None,
) -> dict[str, Any]:
    taxonomy = config.get("taxonomy") or {}
    mapping = config.get("mapping") or {}
    exploration = config.get("exploration") or {}
    inspection = config.get("inspection") or {}
    raw_counts: dict[str, int] = {}
    for record in object_summary.get("objects", []):
        if not isinstance(record, dict):
            continue
        name = " ".join(
            str(record.get("category") or record.get("class_name") or "unknown")
            .replace("_", " ")
            .split()
        )
        raw_counts[name] = raw_counts.get(name, 0) + 1
    gt_rows = _graph_node_rows(ground_truth)
    pred_rows = _graph_node_rows(predicted or {})
    fine = fine_inspection or {}
    capture_records = list((inspection_capture_index or {}).get("captures") or [])
    completed = int(fine.get("targets_completed") or 0)
    fine_records = list(fine.get("records") or [])
    verified_vlm_count = sum(
        bool((record.get("vlm_execution_evidence") or {}).get("passed"))
        for record in fine_records
        if isinstance(record, dict)
    )
    requested_inspection_mode = str(
        (requested_pipeline or {}).get("inspection_mode") or "unknown"
    )
    audit = {
        "schema_version": "pbd-ag/world-model-audit/v1",
        "ground_truth_provenance": {
            "source": "OmniGibson object registry, poses, AABBs and explicit support relations",
            "availability": "withheld until mapping and scene-graph inference finish",
            "used_by_mapping_navigation_or_recognition": False,
            "raw_simulator_object_count": len(object_summary.get("objects", [])),
            "raw_simulator_class_counts": dict(sorted(raw_counts.items())),
        },
        "class_protocol": {
            "mapping_queries": split_names(mapping.get("queries")),
            "fixture_classes": split_names(taxonomy.get("fixture_classes")),
            "inspection_target_fixture_classes": split_names(
                inspection.get("target_fixture_classes")
                or taxonomy.get("fixture_classes")
            ),
            "evaluated_classes": split_names(taxonomy.get("evaluated_classes")),
            "class_aliases": taxonomy.get("class_aliases") or {},
            "mapping_thresholds": {
                "class_min_similarity": mapping.get("class_min_similarity"),
                "class_prompt_aliases": mapping.get("class_prompt_aliases"),
                "class_min_points_per_object": mapping.get("class_min_points_per_object"),
                "class_min_height_m": mapping.get("class_min_height_m"),
                "class_min_horizontal_span_m": mapping.get("class_min_horizontal_span_m"),
                "horizontal_slab_classes": mapping.get(
                    "horizontal_slab_classes"
                ),
            },
            "online_fixture_thresholds": {
                "class_min_similarity": exploration.get("fixture_class_min_similarity"),
                "class_prompt_aliases": exploration.get(
                    "fixture_class_prompt_aliases"
                ),
                "class_min_cluster_points": exploration.get(
                    "fixture_class_min_cluster_points"
                ),
                "horizontal_slab_classes": exploration.get(
                    "fixture_horizontal_slab_classes"
                ),
            },
        },
        "ground_truth": {
            "class_counts": _class_counts(gt_rows),
            "nodes": gt_rows,
            "edges": ground_truth.get("edges") or [],
            "metadata": ground_truth.get("metadata") or {},
        },
        "prediction": {
            "available": predicted is not None,
            "class_counts": _class_counts(pred_rows),
            "nodes": pred_rows,
            "metrics": evaluation,
        },
        "fine_inspection_execution": {
            "configured": bool(
                split_names(
                    inspection.get("target_fixture_classes")
                    or taxonomy.get("fixture_classes")
                )
            ),
            "requested_mode": requested_inspection_mode,
            "mode": fine.get("mode"),
            "targets_requested": int(fine.get("targets_requested") or 0),
            "targets_prepared": int(fine.get("targets_prepared") or 0),
            "targets_completed": completed,
            "targets_failed": int(fine.get("targets_failed") or 0),
            "targets_with_verified_vlm_execution": verified_vlm_count,
            "vlm_actually_completed": bool(
                requested_inspection_mode == "execute"
                and fine_inspection_mode_executed_vlm(fine.get("mode"))
                and completed > 0
                and verified_vlm_count == completed
            ),
            "active_capture_count": len(capture_records),
            "capture_records": capture_records,
            "visited_fixtures": list((visited_fixtures or {}).get("visited") or []),
            "summary": fine_inspection,
        },
    }
    atomic_json(path, audit)
    rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(row.get('node_id')))}</td>"
        f"<td>{html.escape(str(row.get('class_name')))}</td>"
        f"<td>{html.escape(str(row.get('source_class_name') or ''))}</td>"
        f"<td>{html.escape(str(row.get('center')))}</td>"
        f"<td>{html.escape(str(row.get('parent_id') or ''))}</td>"
        "</tr>"
        for row in gt_rows
    )
    html_path = path.with_suffix(".html")
    html_path.write_text(
        "<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"
        "<title>世界模型类别与 Ground Truth 审计</title>"
        "<style>body{font:14px sans-serif;max-width:1400px;margin:24px auto;line-height:1.6}"
        "table{border-collapse:collapse;width:100%}th,td{border:1px solid #bbb;padding:6px;text-align:left}"
        "code,pre{background:#f4f4f4;padding:2px 4px}pre{white-space:pre-wrap}</style>"
        "<h1>世界模型类别、Ground Truth 与检查执行审计</h1>"
        "<p>GT 来自仿真器对象注册表，仅在算法结束后用于评测；不会输入建图、导航或识别。</p>"
        f"<h2>类别协议</h2><pre>{html.escape(json.dumps(audit['class_protocol'], ensure_ascii=False, indent=2))}</pre>"
        f"<h2>计数对照</h2><pre>GT: {html.escape(json.dumps(audit['ground_truth']['class_counts'], ensure_ascii=False))}\n"
        f"预测: {html.escape(json.dumps(audit['prediction']['class_counts'], ensure_ascii=False))}</pre>"
        f"<h2>细粒度检查是否真正执行</h2><pre>{html.escape(json.dumps(audit['fine_inspection_execution'], ensure_ascii=False, indent=2))}</pre>"
        "<h2>GT 节点明细</h2><table><tr><th>ID</th><th>评测类别</th><th>仿真原始类别</th>"
        f"<th>中心</th><th>父节点</th></tr>{rows}</table></html>",
        encoding="utf-8",
    )
    return audit


def evaluate_prefix_scene_graphs(
    *,
    prefix_root: Path,
    ground_truth_graph: dict[str, Any],
    capture_frames: list[dict[str, Any]],
    classes: list[str],
    max_center_distance_m: float,
    observable_gt_config: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    records = []
    for graph_path in sorted(prefix_root.glob("frame_*/scene_graph.json")):
        match = re.search(r"frame_(\d+)", graph_path.parent.name)
        if match is None:
            continue
        frame_count = int(match.group(1))
        predicted = json.loads(graph_path.read_text(encoding="utf-8"))
        prefix_frames = capture_frames[:frame_count]
        exposed_ids, exposure = frustum_exposed_node_ids(ground_truth_graph, prefix_frames)
        observable_ids, observable_metadata = observable_ground_truth_node_ids(
            ground_truth_graph,
            prefix_frames,
            **dict(observable_gt_config or {}),
        )
        full_scene = evaluate_scene_graph(
            predicted,
            ground_truth_graph,
            classes=classes,
            max_center_distance_m=max_center_distance_m,
        )
        exposed = evaluate_scene_graph(
            predicted,
            ground_truth_graph,
            classes=classes,
            max_center_distance_m=max_center_distance_m,
            ground_truth_ids=exposed_ids,
        )
        observable = evaluate_scene_graph(
            predicted,
            ground_truth_graph,
            classes=classes,
            max_center_distance_m=max_center_distance_m,
            ground_truth_ids=observable_ids,
        )
        records.append(
            {
                "frames": frame_count,
                "scene_graph": str(graph_path),
                "full_scene": full_scene,
                "frustum_exposed": exposed,
                "observable_gt": observable,
                "exposed_ground_truth_nodes": len(exposed_ids),
                "observable_ground_truth_nodes": len(observable_ids),
                "valid_exposure_frames": exposure.get("valid_frames", 0),
                "observable_gt_metadata": observable_metadata,
            }
        )
    if not records:
        return None
    return {
        "protocol": "offline_prefix_evaluation_after_capture",
        "ground_truth_used_for_navigation_or_stopping": False,
        "purpose": "sample-efficiency curve and oracle quality-threshold analysis only",
        "checkpoints": records,
    }


def write_evaluation_html(
    path: Path,
    *,
    manifest: dict[str, Any],
    summary: dict[str, Any],
    prefix_metrics: dict[str, Any] | None,
) -> None:
    metrics = summary.get("metrics") or {}
    detection = metrics.get("node_detection") or {}
    exposed = (metrics.get("frustum_exposed") or {}).get("node_detection") or {}
    observable = (metrics.get("observable_gt") or {}).get("node_detection") or {}
    center = metrics.get("center_error_m") or {}
    relation = metrics.get("parent_relation") or {}
    capture = summary.get("capture") or {}
    mapping = summary.get("mapping") or {}
    trajectory = capture.get("trajectory_quality") or {}
    fine = summary.get("fine_inspection") or {}
    fine_metrics = summary.get("fine_grained_metrics") or {}
    fine_detection = fine_metrics.get("node_detection") or {}
    navigation = summary.get("navigation_metrics") or {}
    occupied_surface = navigation.get("occupied_surface") or {}
    revised_detection = (
        (summary.get("revised_parameter_scene_graph_metrics") or {}).get("node_detection")
        or {}
    )
    stop = mapping.get("algorithmic_stop") or capture.get("stop_payload") or {}
    step_distance = trajectory.get("step_distance_m") or {}
    rows = []
    for record in (prefix_metrics or {}).get("checkpoints", []):
        full = (record.get("full_scene") or {}).get("node_detection") or {}
        visible = (record.get("frustum_exposed") or {}).get("node_detection") or {}
        observable_prefix = (record.get("observable_gt") or {}).get("node_detection") or {}
        rows.append(
            "<tr>"
            f"<td>{safe_int(record.get('frames'))}</td>"
            f"<td>{safe_float(full.get('precision')):.3f}</td>"
            f"<td>{safe_float(full.get('recall')):.3f}</td>"
            f"<td>{safe_float(full.get('f1')):.3f}</td>"
            f"<td>{safe_float(visible.get('f1')):.3f}</td>"
            f"<td>{safe_float(observable_prefix.get('f1')):.3f}</td>"
            f"<td>{safe_int(record.get('exposed_ground_truth_nodes'))}</td>"
            f"<td>{safe_int(record.get('observable_ground_truth_nodes'))}</td>"
            "</tr>"
        )
    prefix_table = (
        "<table><thead><tr><th>Frames</th><th>Precision</th><th>Recall</th>"
        "<th>Full F1</th><th>Frustum F1</th><th>Observable F1</th>"
        "<th>Frustum GT</th><th>Observable GT</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
        if rows
        else "<p>No prefix benchmark was requested.</p>"
    )
    document = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>DREAM simulation evaluation</title>
<style>body{{font-family:Arial,sans-serif;margin:32px;max-width:1200px;color:#202124}}
.grid{{display:grid;grid-template-columns:repeat(4,minmax(160px,1fr));gap:12px}}
.metric{{border:1px solid #ccd0d5;padding:14px;border-radius:6px}}table{{border-collapse:collapse;width:100%}}
th,td{{border:1px solid #ccd0d5;padding:8px;text-align:right}}th:first-child,td:first-child{{text-align:left}}
code{{background:#f1f3f4;padding:2px 5px}}</style></head><body>
<h1>DREAM simulation evaluation</h1>
<p>Episode <code>{html.escape(str(manifest.get('episode_id')))}</code>, scene
<code>{html.escape(str(manifest.get('scene')))}</code>. Ground truth is evaluation-only.</p>
<div class="grid">
<div class="metric"><b>Full-scene F1</b><br>{safe_float(detection.get('f1')):.3f}</div>
<div class="metric"><b>Frustum-region F1</b><br>{safe_float(exposed.get('f1')):.3f}</div>
<div class="metric"><b>Occlusion-aware observable F1</b><br>{safe_float(observable.get('f1')):.3f}</div>
<div class="metric"><b>Mean center error</b><br>{safe_float(center.get('mean')):.3f} m</div>
<div class="metric"><b>Relation accuracy</b><br>{safe_float(relation.get('relation_accuracy')):.3f}</div>
</div>
<h2>Closed-loop provenance</h2>
<table><tbody>
<tr><th>Captured / processed frames</th><td>{safe_int(capture.get('num_frames'))} / {safe_int(mapping.get('processed_frames'))}</td></tr>
<tr><th>Trajectory policy</th><td>{html.escape(str(capture.get('trajectory_mode', 'unknown')))}</td></tr>
<tr><th>Mean / max adjacent keyframe step</th><td>{safe_float(step_distance.get('mean')):.3f} / {safe_float(step_distance.get('max')):.3f} m</td></tr>
<tr><th>Fixture-priority commands</th><td>{safe_int(trajectory.get('fixture_priority_steps'))}</td></tr>
<tr><th>Oracle-navigation fallbacks</th><td>{safe_int(trajectory.get('oracle_random_fallback_steps'))}</td></tr>
<tr><th>Algorithmic stop</th><td>{html.escape(str(stop.get('reason', 'frame_budget_or_not_triggered')))}</td></tr>
<tr><th>Lidar navigation map</th><td>{html.escape(str(summary.get('navigation_map_source', 'unavailable')))}</td></tr>
<tr><th>Strict known / free-space coverage</th><td>{safe_float(navigation.get('known_coverage')):.3f} / {safe_float(navigation.get('free_space_coverage')):.3f}</td></tr>
<tr><th>Free IoU / obstacle-surface F1</th><td>{safe_float((navigation.get('free') or {}).get('iou')):.3f} / {safe_float(occupied_surface.get('f1')):.3f}</td></tr>
<tr><th>Revised geometry-filter precision / recall / F1</th><td>{safe_float(revised_detection.get('precision')):.3f} / {safe_float(revised_detection.get('recall')):.3f} / {safe_float(revised_detection.get('f1')):.3f}</td></tr>
<tr><th>Fine inspections completed</th><td>{safe_int(fine.get('targets_completed'))}</td></tr>
<tr><th>Fine object precision / recall / F1</th><td>{safe_float(fine_detection.get('precision')):.3f} / {safe_float(fine_detection.get('recall')):.3f} / {safe_float(fine_detection.get('f1')):.3f}</td></tr>
</tbody></table>
<h2>Prefix sample efficiency</h2>{prefix_table}
<h2>Interpretation</h2><p>The online stopping rule jointly requires normalized map/frontier
convergence, consecutive fixture-graph stability, and an auditable inspection state. Unresolved
or abandoned inspections can only terminate as a partial failure. Prefix GT metrics are computed
after data collection and must not be fed back to the exploration policy.</p>
</body></html>"""
    path.write_text(document, encoding="utf-8")


def episode_layout(config: dict[str, Any], episode_id: str) -> dict[str, Path]:
    experiment = config.get("experiment") or {}
    scene = str((config.get("simulation") or {}).get("scene") or "scene")
    output_root = Path(str(experiment.get("output_root") or ROOT / "simulated experiments")).expanduser().resolve()
    root = output_root / scene / episode_id
    return {
        "episode": root,
        "capture": root / "01_capture",
        "mapping": root / "02_mapping",
        "scene_graph": root / "03_scene_graph",
        "ground_truth": root / "04_ground_truth",
        "baseline": root / "05_baseline_package",
        "evaluation": root / "06_evaluation",
        "incremental_runs": root / "07_incremental_runs",
        "control": root / "runtime_control",
        "logs": root / "logs",
    }


def write_env(layout: dict[str, Path], config_path: Path, config: dict[str, Any]) -> None:
    simulation = config.get("simulation") or {}
    sensor = config.get("sensor") or {}
    mapping = config.get("mapping") or {}
    evaluation = config.get("evaluation") or {}
    exploration = config.get("exploration") or {}
    inspection = config.get("inspection") or {}
    pipeline = config.get("pipeline") or {}
    taxonomy = config.get("taxonomy") or {}
    fixture_classes = split_names(taxonomy.get("fixture_classes"))
    lidar = sensor.get("lidar") or {}
    dynamic_memory = config.get("dynamic_memory") or {}
    long_term_memory = config.get("long_term_memory") or {}
    class_file = Path(str(taxonomy.get("class_file") or "configs/scene_graph/household_classes.txt"))
    if not class_file.is_absolute():
        class_file = ROOT / class_file

    def config_path_value(value: Any, default: Path) -> Path:
        path = Path(str(value or default)).expanduser()
        return path.resolve() if path.is_absolute() else (ROOT / path).resolve()

    values = {
        "SIM_EPISODE_DIR": layout["episode"],
        "SIM_CAPTURE_DIR": layout["capture"],
        "SIM_MAPPING_DIR": layout["mapping"],
        "SIM_SCENE_GRAPH_DIR": layout["scene_graph"],
        "SIM_GT_DIR": layout["ground_truth"],
        "SIM_BASELINE_DIR": layout["baseline"],
        "SIM_EVAL_DIR": layout["evaluation"],
        "SIM_INCREMENTAL_RUNS_DIR": layout["incremental_runs"],
        "SIM_LOG_DIR": layout["logs"],
        "SIM_CONFIG": config_path,
        "SIM_SCENE": simulation.get("scene", "hotel_suite_large"),
        "SIM_ROBOT_MODEL": simulation.get("robot_model", "fetch"),
        "SIM_TRAV_MAP_WITH_OBJECTS": int(
            bool(simulation.get("trav_map_with_objects", True))
        ),
        "SIM_OPEN_DOORS_ON_START": int(
            bool(simulation.get("open_doors_on_start", False))
        ),
        "SIM_VISUAL_ROBOT_ENABLED": int(bool(simulation.get("visual_robot_enabled", False))),
        "SIM_S2_URDF": simulation.get(
            "s2_urdf", "/opt/dream-workspace/S2_3DURDF/urdf/S2_3DURDF.urdf"
        ),
        "SIM_LANSI_URDF": simulation.get(
            "lansi_urdf",
            "/opt/dream-workspace/LANSI_urdf/蓝思/URDF/urdf/lens_dual_arm_description.urdf",
        ),
        "SIM_VISUAL_ROBOT_MOUNT_XYZ": simulation.get("visual_robot_mount_xyz", "0,0,0.42"),
        "SIM_VISUAL_ROBOT_MOUNT_RPY": simulation.get("visual_robot_mount_rpy", "0,0,0"),
        "SIM_TRAJECTORY_MODE": simulation.get("trajectory_mode", "robot_explore"),
        "SIM_QUICK_LOAD": int(bool(simulation.get("quick_load", False))),
        "SIM_SEED": simulation.get("seed", 7),
        "SIM_NUM_FRAMES": simulation.get("num_frames", 80),
        "SIM_EXPLORE_NUM_GOALS": simulation.get("explore_num_goals", 10),
        "SIM_EXPLORE_GOAL_CANDIDATES": simulation.get("explore_goal_candidates", 32),
        "SIM_EXPLORE_MIN_GOAL_DISTANCE": simulation.get("explore_min_goal_distance_m", 2.0),
        "SIM_INITIAL_POSE_POLICY": simulation.get("initial_pose_policy", "largest_component"),
        "SIM_INITIAL_POSE_XY": simulation.get("initial_pose_xy", ""),
        "SIM_INITIAL_YAW_DEG": simulation.get("initial_yaw_deg", 0.0),
        "SIM_INITIAL_POSE_MIN_CLEARANCE": simulation.get(
            "initial_pose_min_clearance_m", 0.35
        ),
        "SIM_IMAGE_WIDTH": sensor.get("width", 640),
        "SIM_IMAGE_HEIGHT": sensor.get("height", 480),
        "SIM_ANTI_ALIASING_MODE": sensor.get("anti_aliasing_mode", "fxaa"),
        "SIM_SENSOR_PROFILE": sensor.get("profile", "simulated_d435i_640x480x6"),
        "SIM_CAMERA_HEIGHT": sensor.get("camera_height_m", 1.25),
        "SIM_CAMERA_FORWARD_OFFSET": sensor.get("camera_forward_offset_m", 0.65),
        "SIM_CAMERA_LOOK_AHEAD": sensor.get("camera_look_ahead_m", 2.0),
        "SIM_PITCH_DEG": sensor.get("pitch_deg", -12.0),
        "SIM_MAX_DEPTH": sensor.get("max_depth_m", 5.0),
        "SIM_SEMANTIC_VOXEL_RESOLUTION": mapping.get("voxel_resolution_m", 0.05),
        "SIM_SEMANTIC_GRID_RESOLUTION": mapping.get("grid_resolution_m", 0.10),
        "SIM_SEMANTIC_GROUND_MAX_HEIGHT": mapping.get("ground_max_height_m", 0.12),
        "SIM_SEMANTIC_OBS_MIN_HEIGHT": mapping.get("obstacle_min_height_m", 0.20),
        "SIM_SEMANTIC_OBS_MAX_HEIGHT": mapping.get("obstacle_max_height_m", 1.50),
        "SIM_SEMANTIC_OBS_MIN_DENSITY": mapping.get("obstacle_min_density", 3),
        "SIM_SEMANTIC_PAD_OBSTACLES": mapping.get("obstacle_padding_m", 0.20),
        "SIM_SEMANTIC_CHECKPOINT_EVERY": mapping.get(
            "semantic_checkpoint_every_frames", 20
        ),
        "SIM_HIDE_PROXY_ROBOT": int(bool(simulation.get("hide_proxy_robot", True))),
        "SIM_ENABLE_LIDAR": int(bool(lidar.get("enabled", True))),
        "SIM_LIDAR_HEIGHT": lidar.get("height_m", 0.42),
        "SIM_LIDAR_MIN_RANGE": lidar.get("min_range_m", 0.10),
        "SIM_LIDAR_MAX_RANGE": lidar.get("max_range_m", 12.0),
        "SIM_LIDAR_HORIZONTAL_RESOLUTION": lidar.get("horizontal_resolution_deg", 0.5),
        "SIM_LIDAR_NAV_RESOLUTION": lidar.get("occupancy_resolution_m", 0.05),
        "SIM_LIDAR_NAV_PADDING": lidar.get("occupancy_padding_m", 1.0),
        "SIM_LIDAR_NAV_RAY_STRIDE": lidar.get("occupancy_ray_stride", 1),
        "SIM_LIDAR_NAV_MIN_HITS": lidar.get("occupancy_min_hits", 2),
        "SIM_LIDAR_LIVE_RAY_STRIDE": lidar.get("live_ray_stride", 2),
        "SIM_LIDAR_NAVIGATION_WARMUP_FRAMES": lidar.get(
            "navigation_warmup_frames", 3
        ),
        "SIM_LIDAR_PLANNING_INFLATION": lidar.get("planning_obstacle_inflation_m", 0.18),
        "SIM_LIDAR_FUSE_RGBD_VERTICAL_OBSTACLES": int(
            bool(lidar.get("fuse_rgbd_vertical_obstacles", False))
        ),
        "SIM_EXPLORATION_CONTROL_DIR": layout["control"],
        "SIM_FRONTIER_STEP_M": exploration.get("navigation_step_m", 0.35),
        "SIM_FRONTIER_ARRIVAL_DISTANCE_M": exploration.get("navigation_arrival_distance_m", 0.20),
        "SIM_INSPECTION_NAVIGATION_ARRIVAL_DISTANCE_M": exploration.get(
            "inspection_navigation_arrival_distance_m", 0.10
        ),
        "SIM_FRONTIER_COMMAND_TIMEOUT": exploration.get("command_timeout_sec", 30.0),
        "SIM_NAVIGATION_STALL_WINDOW_FRAMES": exploration.get(
            "navigation_stall_window_frames", 8
        ),
        "SIM_NAVIGATION_STALL_MIN_PATH_PROGRESS": exploration.get(
            "navigation_stall_min_path_progress_m", 0.08
        ),
        "SIM_NAVIGATION_STALL_MIN_NET_DISPLACEMENT": exploration.get(
            "navigation_stall_min_net_displacement_m", 0.12
        ),
        "SIM_NAVIGATION_STALL_MAX_OSCILLATION_RATIO": exploration.get(
            "navigation_stall_max_oscillation_ratio", 0.25
        ),
        "SIM_NAVIGATION_MAX_EXECUTOR_SNAP": exploration.get(
            "navigation_max_executor_snap_m", 0.50
        ),
        "SIM_NAVIGATION_MAX_DEFERRED_FINAL_SNAP": exploration.get(
            "navigation_max_deferred_final_snap_m", 0.45
        ),
        "SIM_NAVIGATION_FAILED_GOAL_EXCLUSION_RADIUS": exploration.get(
            "navigation_failed_goal_exclusion_radius_m", 0.75
        ),
        "SIM_NAVIGATION_FAILED_GOAL_COOLDOWN_FRAMES": exploration.get(
            "navigation_failed_goal_cooldown_frames", 80
        ),
        "SIM_FRONTIER_EVERY": exploration.get("frontier_every_frames", 1),
        "SIM_FRONTIER_MAX_DISTANCE_M": exploration.get(
            "frontier_max_distance_m", 8.0
        ),
        "SIM_FRONTIER_GOAL_MIN_HOLD_FRAMES": exploration.get(
            "frontier_goal_min_hold_frames", 12
        ),
        "SIM_FRONTIER_SELECTION_POLICY": exploration.get("baseline_policy", "dream"),
        "SIM_FIXTURE_TARGET_SELECTION_POLICY": exploration.get(
            "fixture_target_policy",
            exploration.get("baseline_policy", "dream"),
        ),
        "SIM_FRONTIER_RANDOM_SEED": exploration.get(
            "baseline_random_seed", simulation.get("seed", 7)
        ),
        "SIM_FRONTIER_GRAPH_GUIDANCE_WEIGHT": exploration.get(
            "frontier_graph_guidance_weight", 0.0
        ),
        "SIM_FRONTIER_GRAPH_GUIDANCE_RADIUS_M": exploration.get(
            "frontier_graph_influence_radius_m", 2.5
        ),
        "SIM_VLFM_TARGET_TEXT": exploration.get("vlfm_target_text", ""),
        "SIM_VLFM_BLIP2_URL": exploration.get(
            "vlfm_blip2_url", "http://127.0.0.1:12182/blip2itm"
        ),
        "SIM_VLFM_TIMEOUT_SEC": exploration.get("vlfm_timeout_sec", 30.0),
        "SIM_MAX_VLFM_CALLS": exploration.get("max_vlfm_calls", 0),
        "SIM_MAX_PATH_LENGTH_M": exploration.get("max_path_length_m", 0.0),
        "SIM_FIXTURE_PRIORITY": int(bool(exploration.get("fixture_priority_enabled", True))),
        "SIM_FIXTURE_CHECK_EVERY": exploration.get("fixture_check_every_frames", 20),
        "SIM_FIXTURE_MIN_FRAMES": exploration.get("fixture_min_frames", 20),
        "SIM_FIXTURE_MIN_SIMILARITY": exploration.get("fixture_min_similarity", 0.12),
        "SIM_FIXTURE_CLASS_MIN_SIMILARITY": exploration.get("fixture_class_min_similarity", ""),
        "SIM_FIXTURE_CLASS_PROMPT_ALIASES": exploration.get(
            "fixture_class_prompt_aliases", ""
        ),
        "SIM_FIXTURE_MIN_SCORE_MARGIN": exploration.get("fixture_min_score_margin", 0.005),
        "SIM_FIXTURE_DBSCAN_EPS": exploration.get("fixture_dbscan_eps_m", 0.45),
        "SIM_FIXTURE_DBSCAN_MIN_SAMPLES": exploration.get(
            "fixture_dbscan_min_samples", mapping.get("dbscan_min_samples", 12)
        ),
        "SIM_FIXTURE_MIN_CLUSTER_POINTS": exploration.get("fixture_min_cluster_points", 20),
        "SIM_FIXTURE_CLASS_DBSCAN_EPS": exploration.get("fixture_class_dbscan_eps_m", ""),
        "SIM_FIXTURE_CLASS_DBSCAN_MIN_SAMPLES": exploration.get(
            "fixture_class_dbscan_min_samples",
            mapping.get("class_dbscan_min_samples", ""),
        ),
        "SIM_FIXTURE_CLASS_MIN_CLUSTER_POINTS": exploration.get(
            "fixture_class_min_cluster_points", ""
        ),
        "SIM_FIXTURE_CLASS_MIN_HEIGHT": exploration.get("fixture_class_min_height_m", ""),
        "SIM_FIXTURE_CLASS_MIN_HORIZONTAL_MINOR_SPAN": exploration.get(
            "fixture_class_min_horizontal_minor_span_m", ""
        ),
        "SIM_FIXTURE_CLASS_MAX_HORIZONTAL_SPAN": exploration.get(
            "fixture_class_max_horizontal_span_m", ""
        ),
        "SIM_FIXTURE_CLASS_MAX_HORIZONTAL_MINOR_SPAN": exploration.get(
            "fixture_class_max_horizontal_minor_span_m", ""
        ),
        "SIM_FIXTURE_CLASS_MAX_BBOX_MIN_Z": exploration.get(
            "fixture_class_max_bbox_min_z_m", ""
        ),
        "SIM_FIXTURE_CLASS_SPLIT_MAX_HORIZONTAL_SPAN": exploration.get(
            "fixture_class_split_max_horizontal_span_m", ""
        ),
        "SIM_FIXTURE_CLASS_SPLIT_MIN_GAP": exploration.get(
            "fixture_class_split_min_gap_m", ""
        ),
        "SIM_FIXTURE_HORIZONTAL_SLAB_CLASSES": exploration.get(
            "fixture_horizontal_slab_classes", ""
        ),
        "SIM_FIXTURE_CLASS_MIN_HORIZONTAL_SPAN": exploration.get(
            "fixture_class_min_horizontal_span_m", ""
        ),
        "SIM_FIXTURE_ASSOCIATION_DISTANCE": exploration.get("fixture_association_distance_m", 0.70),
        "SIM_FIXTURE_REVISIT_MERGE_CLASSES": exploration.get(
            "fixture_revisit_merge_classes", "table"
        ),
        "SIM_FIXTURE_REVISIT_MERGE_MIN_BIRTH_GAP": exploration.get(
            "fixture_revisit_merge_min_birth_gap_frames", 60
        ),
        "SIM_FIXTURE_REVISIT_MERGE_MAX_CENTER_DISTANCE": exploration.get(
            "fixture_revisit_merge_max_center_distance_m", 0.85
        ),
        "SIM_FIXTURE_REVISIT_MERGE_MIN_IOU_3D": exploration.get(
            "fixture_revisit_merge_min_iou_3d", 0.25
        ),
        "SIM_FIXTURE_REVISIT_MERGE_MIN_FOOTPRINT_OVERLAP": exploration.get(
            "fixture_revisit_merge_min_footprint_overlap", 0.65
        ),
        "SIM_FIXTURE_REVISIT_MERGE_MIN_SOURCE_JACCARD": exploration.get(
            "fixture_revisit_merge_min_source_jaccard", 0.25
        ),
        "SIM_FIXTURE_REVISIT_MERGE_MAX_HISTORY_DISTANCE": exploration.get(
            "fixture_revisit_merge_max_history_distance_m", 0.45
        ),
        "SIM_FIXTURE_MIN_CONFIRMATIONS": exploration.get("fixture_min_confirmations", 3),
        "SIM_FIXTURE_MAX_MISSED_CHECKS": exploration.get("fixture_max_missed_checks", 3),
        "SIM_ONLINE_MEMORY_ENABLED": int(
            bool(long_term_memory.get("enabled", True))
        ),
        "SIM_ONLINE_MEMORY_PRIOR_EXISTENCE": long_term_memory.get(
            "prior_existence_probability", 0.35
        ),
        "SIM_ONLINE_MEMORY_POSITIVE_LOG_ODDS": long_term_memory.get(
            "positive_log_odds", 1.0
        ),
        "SIM_ONLINE_MEMORY_VISIBLE_MISS_LOG_ODDS": long_term_memory.get(
            "visible_miss_log_odds", -0.70
        ),
        "SIM_ONLINE_MEMORY_VLM_POSITIVE_LOG_ODDS": long_term_memory.get(
            "vlm_positive_log_odds", 1.80
        ),
        "SIM_ONLINE_MEMORY_VLM_NEGATIVE_LOG_ODDS": long_term_memory.get(
            "vlm_negative_log_odds", -2.20
        ),
        "SIM_ONLINE_MEMORY_CONFIRMATION_PROBABILITY": long_term_memory.get(
            "confirmation_probability", 0.72
        ),
        "SIM_ONLINE_MEMORY_RETENTION_PROBABILITY": long_term_memory.get(
            "retention_probability", 0.30
        ),
        "SIM_ONLINE_MEMORY_REMOVAL_PROBABILITY": long_term_memory.get(
            "removal_probability", 0.12
        ),
        "SIM_ONLINE_MEMORY_MIN_VISIBLE_MISSES": long_term_memory.get(
            "min_visible_misses_for_removal", 3
        ),
        "SIM_ONLINE_MEMORY_OCCLUSION_TOLERANCE": long_term_memory.get(
            "occlusion_tolerance_m", 0.15
        ),
        "SIM_ONLINE_MEMORY_MIN_VISIBLE_SAMPLES": long_term_memory.get(
            "min_visible_samples", 2
        ),
        "SIM_ONLINE_MEMORY_MOVE_THRESHOLD": long_term_memory.get(
            "move_threshold_m", 0.35
        ),
        "SIM_FIXTURE_ONLINE_VLM_VERIFY": int(
            bool(exploration.get("online_fixture_vlm_verify", False))
        ),
        "SIM_FIXTURE_ONLINE_VLM_MODEL": exploration.get(
            "online_fixture_vlm_model",
            mapping.get("mllm_model", "qwen3-vl-flash"),
        ),
        "SIM_FIXTURE_ONLINE_VLM_BASE_URL": exploration.get(
            "online_fixture_vlm_base_url",
            mapping.get(
                "mllm_base_url",
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
            ),
        ),
        "SIM_FIXTURE_ONLINE_VLM_CLASSIFICATION_LABELS": exploration.get(
            "online_fixture_vlm_classification_labels",
            mapping.get("queries", ",".join(fixture_classes)),
        ),
        "SIM_FIXTURE_ONLINE_VLM_MIN_CONFIDENCE": exploration.get(
            "online_fixture_vlm_min_confidence", 0.62
        ),
        "SIM_FIXTURE_ONLINE_VLM_MIN_POSITIVE_VIEWS": exploration.get(
            "online_fixture_vlm_min_positive_views", 1
        ),
        "SIM_FIXTURE_ONLINE_VLM_MAX_NEGATIVE_VIEWS": exploration.get(
            "online_fixture_vlm_max_negative_views", 2
        ),
        "SIM_FIXTURE_ONLINE_VLM_MAX_CALLS_PER_CHECK": exploration.get(
            "online_fixture_vlm_max_calls_per_check", 1
        ),
        "SIM_FIXTURE_ONLINE_VLM_SELECTIVE": int(
            bool(exploration.get("online_fixture_vlm_selective", True))
        ),
        "SIM_FIXTURE_ONLINE_VLM_DIRECT_MIN_CONFIRMATIONS": exploration.get(
            "online_fixture_vlm_direct_min_confirmations", 4
        ),
        "SIM_FIXTURE_ONLINE_VLM_DIRECT_MIN_CONFIDENCE": exploration.get(
            "online_fixture_vlm_direct_min_confidence", 0.12
        ),
        "SIM_FIXTURE_ONLINE_VLM_DIRECT_MIN_SCORE_MARGIN": exploration.get(
            "online_fixture_vlm_direct_min_score_margin", 0.015
        ),
        "SIM_FIXTURE_ONLINE_VLM_MAX_TOTAL_ATTEMPTS": exploration.get(
            "online_fixture_vlm_max_total_attempts", 2
        ),
        "SIM_FIXTURE_ONLINE_VLM_MAX_INFLIGHT_CALLS": exploration.get(
            "online_fixture_vlm_max_inflight_calls", 1
        ),
        "SIM_FIXTURE_ONLINE_VLM_CROP_PADDING_PX": exploration.get(
            "online_fixture_vlm_crop_padding_px", 36
        ),
        "SIM_FIXTURE_ONLINE_VLM_TIMEOUT_SEC": exploration.get(
            "online_fixture_vlm_timeout_sec", 60
        ),
        "SIM_FIXTURE_STANDOFF": exploration.get("fixture_standoff_m", 0.85),
        "SIM_FIXTURE_MIN_STANDOFF": exploration.get("fixture_min_standoff_m", 0.55),
        "SIM_FIXTURE_MAX_STANDOFF": exploration.get("fixture_max_standoff_m", 1.30),
        "SIM_FIXTURE_ARRIVAL_DISTANCE": exploration.get("fixture_arrival_distance_m", 0.50),
        "SIM_FIXTURE_REQUIRED_SURFACE_COVERAGE": exploration.get(
            "fixture_required_surface_coverage", 0.85
        ),
        # Planning and arrival capture must enforce the same projected-area
        # contract.  Depth consistency remains an arrival-only measurement.
        "SIM_FIXTURE_MIN_PROJECTED_SUPPORT_AREA_RATIO": inspection.get(
            "min_projected_support_area_ratio", 0.08
        ),
        "SIM_FIXTURE_CLASS_MIN_PROJECTED_SUPPORT_AREA_RATIO": (
            serialize_class_projected_area_ratios(
                inspection.get(
                    "class_min_projected_support_area_ratio", ""
                )
            )
        ),
        "SIM_FIXTURE_IMAGE_MARGIN_RATIO": exploration.get(
            "fixture_image_margin_ratio", 0.08
        ),
        "SIM_FIXTURE_GOAL_STALL_FRAMES": exploration.get("fixture_goal_stall_frames", 10),
        "SIM_FIXTURE_GOAL_MIN_PROGRESS": exploration.get("fixture_goal_min_progress_m", 0.05),
        "SIM_FIXTURE_GOAL_EXCLUSION_RADIUS": exploration.get(
            "fixture_goal_exclusion_radius_m", 0.45
        ),
        "SIM_FIXTURE_GOAL_MAX_VIEWPOINT_ATTEMPTS": exploration.get(
            "fixture_goal_max_viewpoint_attempts", 3
        ),
        "SIM_FIXTURE_GOAL_MAX_TOTAL_FAILURES": exploration.get(
            "fixture_goal_max_total_failures", 6
        ),
        "SIM_FIXTURE_GOAL_RETRY_COOLDOWN": exploration.get(
            "fixture_goal_retry_cooldown_frames", 40
        ),
        "SIM_FIXTURE_GOAL_MAX_EXECUTOR_SNAP": exploration.get(
            "fixture_goal_max_executor_snap_m",
            exploration.get("navigation_max_executor_snap_m", 0.50),
        ),
        "SIM_AUTO_STOP": int(bool(exploration.get("auto_stop", True))),
        "SIM_AUTO_STOP_MIN_FRAMES": exploration.get("auto_stop_min_frames", 60),
        "SIM_AUTO_STOP_WINDOW": exploration.get("auto_stop_window_frames", 20),
        "SIM_AUTO_STOP_MAX_FRONTIER_DENSITY": exploration.get(
            "auto_stop_max_frontier_density", 0.01
        ),
        "SIM_AUTO_STOP_NO_VALID_FRONTIER_FRAMES": exploration.get(
            "auto_stop_no_valid_frontier_frames", 30
        ),
        "SIM_AUTO_STOP_SETTLED_EXPLORATION_FRAMES": exploration.get(
            "auto_stop_settled_exploration_frames", 60
        ),
        "SIM_AUTO_STOP_FIXTURE_GRAPH_STABLE_INTERVALS": exploration.get(
            "auto_stop_fixture_graph_stable_intervals", 3
        ),
        "SIM_AUTO_STOP_FIXTURE_GRAPH_MAX_STEP_CENTER_SHIFT": exploration.get(
            "auto_stop_fixture_graph_max_step_center_shift_m", 0.25
        ),
        "SIM_AUTO_STOP_FIXTURE_GRAPH_MAX_TOTAL_CENTER_SHIFT": exploration.get(
            "auto_stop_fixture_graph_max_total_center_shift_m", 0.30
        ),
        "SIM_AUTO_STOP_MAX_EXPLORED_GROWTH": exploration.get("auto_stop_max_explored_growth_ratio", 0.01),
        "SIM_AUTO_STOP_MAX_SEMANTIC_GROWTH": exploration.get("auto_stop_max_semantic_growth_ratio", 0.05),
        "SIM_STALLED_NAVIGATION_STOP_FRAMES": exploration.get("stalled_navigation_stop_frames", 60),
        "SIM_QUERIES": mapping.get("queries", "floor,table,fridge"),
        "SIM_COMPETITION_CLASS_NAMES": mapping.get(
            "competition_class_names",
            mapping.get("queries", "floor,table,fridge"),
        ),
        "SIM_CLASS_FILE": class_file,
        "SIM_FIXTURE_CLASSES": ",".join(fixture_classes),
        "SIM_DYNAMIC_MEMORY_CLASSES": ",".join(split_names(dynamic_memory.get("classes"))),
        "SIM_DYNAMIC_MEMORY_CHECK_EVERY": dynamic_memory.get("check_every_frames", 20),
        "SIM_DYNAMIC_MEMORY_MIN_SIMILARITY": dynamic_memory.get("min_similarity", 0.09),
        "SIM_DYNAMIC_MEMORY_CLASS_MIN_SIMILARITY": dynamic_memory.get(
            "class_min_similarity", ""
        ),
        "SIM_DYNAMIC_MEMORY_DBSCAN_EPS": dynamic_memory.get("dbscan_eps_m", 0.16),
        "SIM_DYNAMIC_MEMORY_MIN_CLUSTER_POINTS": dynamic_memory.get("min_cluster_points", 8),
        "SIM_DYNAMIC_MEMORY_ASSOCIATION_DISTANCE": dynamic_memory.get(
            "association_distance_m", 0.35
        ),
        "SIM_MIN_SIMILARITY": mapping.get("min_similarity", 0.09),
        "SIM_CLASS_MIN_SIMILARITY": mapping.get("class_min_similarity", ""),
        "SIM_CLASS_PROMPT_ALIASES": mapping.get("class_prompt_aliases", ""),
        "SIM_MIN_POINTS_PER_OBJECT": mapping.get("min_points_per_object", 25),
        "SIM_DBSCAN_EPS": mapping.get("dbscan_eps", 0.24),
        "SIM_COMPETITIVE_CLASS_ASSIGNMENT": int(bool(mapping.get("competitive_class_assignment", True))),
        "SIM_MIN_SCORE_MARGIN": mapping.get("min_score_margin", 0.005),
        "SIM_CLASS_DBSCAN_EPS": mapping.get("class_dbscan_eps", ""),
        "SIM_CLASS_DBSCAN_MIN_SAMPLES": mapping.get("class_dbscan_min_samples", ""),
        "SIM_CLASS_MIN_POINTS_PER_OBJECT": mapping.get("class_min_points_per_object", ""),
        "SIM_CLASS_MIN_HEIGHT": mapping.get("class_min_height_m", ""),
        "SIM_CLASS_MIN_HORIZONTAL_SPAN": mapping.get("class_min_horizontal_span_m", ""),
        "SIM_CLASS_MIN_HORIZONTAL_MINOR_SPAN": mapping.get(
            "class_min_horizontal_minor_span_m", ""
        ),
        "SIM_CLASS_MAX_HORIZONTAL_SPAN": mapping.get(
            "class_max_horizontal_span_m", ""
        ),
        "SIM_CLASS_MAX_HORIZONTAL_MINOR_SPAN": mapping.get(
            "class_max_horizontal_minor_span_m", ""
        ),
        "SIM_CLASS_MAX_BBOX_MIN_Z": mapping.get("class_max_bbox_min_z_m", ""),
        "SIM_CLASS_SPLIT_MAX_HORIZONTAL_SPAN": mapping.get(
            "class_split_max_horizontal_span_m", ""
        ),
        "SIM_CLASS_SPLIT_MIN_GAP": mapping.get("class_split_min_gap_m", ""),
        "SIM_HORIZONTAL_SLAB_CLASSES": mapping.get(
            "horizontal_slab_classes", ""
        ),
        "SIM_VERTICAL_PANEL_CLASSES": mapping.get(
            "vertical_panel_classes", ""
        ),
        "SIM_ASSOCIATION_MAX_CENTER_DISTANCE": mapping.get("association_max_center_distance_m", 0.75),
        "SIM_ASSOCIATION_LARGE_MAX_CENTER_DISTANCE": mapping.get(
            "association_large_object_max_center_distance_m", 1.6
        ),
        "SIM_ASSOCIATION_FRAGMENT_MERGE": int(mapping.get("association_fragment_merge", False)),
        "SIM_RETAIN_UNMATCHED_BATCH_FIXTURES": int(
            mapping.get("retain_unmatched_batch_fixtures", False)
        ),
        "SIM_ASSOCIATION_FRAGMENT_CLASSES": mapping.get(
            "association_fragment_classes", "bed,table,desk"
        ),
        "SIM_SCENE_GRAPH_USE_MLLM_VERIFY": int(
            bool(mapping.get("use_mllm_verify_when_available", False))
        ),
        "SIM_SCENE_GRAPH_MLLM_PROVIDER": mapping.get("mllm_provider", "qwen"),
        "SIM_SCENE_GRAPH_MLLM_MODEL": mapping.get("mllm_model", "qwen3-vl-flash"),
        "SIM_SCENE_GRAPH_MLLM_BASE_URL": mapping.get(
            "mllm_base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ),
        "SIM_SCENE_GRAPH_MLLM_INCLUDE_CLASSES": mapping.get(
            "mllm_include_classes", ",".join(fixture_classes)
        ),
        "SIM_MAX_UNPROCESSED_FRAMES": pipeline.get("max_unprocessed_frames", 3),
        "SIM_BACKPRESSURE_POLL_SEC": pipeline.get("backpressure_poll_sec", 0.10),
        "SIM_BACKPRESSURE_TIMEOUT_SEC": pipeline.get("backpressure_timeout_sec", 600.0),
        "SIM_SAFE_FINALIZE_ON_INTERRUPT": int(bool(pipeline.get("safe_finalize_on_interrupt", True))),
        "SIM_GT_MODALITIES": evaluation.get(
            "ground_truth_modalities",
            "seg_semantic,seg_instance,seg_instance_id,bbox_2d_tight,bbox_3d",
        ),
        "SIM_DYNAMIC_OBJECT_SCHEDULE": config_path_value(
            evaluation.get("dynamic_object_schedule"), ROOT / "configs/simulation/empty_dynamic_schedule.json"
        ) if evaluation.get("dynamic_object_schedule") else "",
        "SIM_CONTROLLED_NAVIGATION_SCRIPT": config_path_value(
            evaluation.get("controlled_navigation_script"),
            ROOT / "configs/simulation/empty_navigation_script.json",
        ) if evaluation.get("controlled_navigation_script") else "",
        "SIM_POSE_PROTOCOL": evaluation.get("pose_protocol", "oracle"),
        "SIM_POSE_SEED": evaluation.get("pose_seed", simulation.get("seed", 7)),
        "SIM_POSE_TRANSLATION_NOISE_STD": evaluation.get("translation_noise_std_m", 0.0),
        "SIM_POSE_YAW_NOISE_STD_DEG": evaluation.get("yaw_noise_std_deg", 0.0),
        "SIM_POSE_TRANSLATION_DRIFT_PER_M": evaluation.get("translation_drift_m_per_m", 0.0),
        "SIM_POSE_YAW_DRIFT_DEG_PER_M": evaluation.get("yaw_drift_deg_per_m", 0.0),
        "SIM_PREFIX_BENCHMARK": int(bool(evaluation.get("prefix_benchmark", False))),
        "SIM_INSPECTION_DOVSG_ROOT": config_path_value(
            inspection.get("dovsg_root"), ROOT.parent / "dovsg/DovSG"
        ),
        "SIM_INSPECTION_CLASS_FILE": config_path_value(
            inspection.get("class_file"), ROOT / "configs/scene_graph/july_demo_fine_grained_classes.txt"
        ),
        "SIM_INSPECTION_TAXONOMY": config_path_value(
            inspection.get("taxonomy"), ROOT / "configs/scene_graph/july_demo_keyword_taxonomy.yaml"
        ),
        "SIM_INSPECTION_INVENTORY_MODEL": inspection.get("inventory_model", "qwen3-vl-flash"),
        "SIM_INSPECTION_CROP_MODEL": inspection.get("crop_model", "qwen3-vl-flash"),
        "SIM_INSPECTION_BASE_URL": inspection.get(
            "base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ),
        "SIM_INSPECTION_NO_PROXY_HOSTS": inspection.get(
            "no_proxy_hosts", "dashscope.aliyuncs.com"
        ),
        "SIM_INSPECTION_REVIEW_PASSES": inspection.get("inventory_review_passes", 1),
        "SIM_INSPECTION_BOX_THRESHOLD": inspection.get("box_threshold", 0.18),
        "SIM_INSPECTION_TEXT_THRESHOLD": inspection.get("text_threshold", 0.18),
        "SIM_INSPECTION_MIN_CONFIDENCE": inspection.get("local_min_confidence", 0.12),
        "SIM_INSPECTION_MAX_TARGETS": inspection.get("max_targets", 0),
        "SIM_INSPECTION_CAPTURE_WIDTH": inspection.get("capture_width", 1920),
        "SIM_INSPECTION_CAPTURE_HEIGHT": inspection.get("capture_height", 1080),
        "SIM_INSPECTION_CAPTURE_BURST_COUNT": inspection.get("capture_burst_count", 5),
        "SIM_INSPECTION_CAPTURE_RENDER_STEPS": inspection.get("capture_render_steps", 2),
        "SIM_INSPECTION_CAMERA_SWEEP_ENABLED": int(
            bool(inspection.get("camera_sweep_enabled", True))
        ),
        "SIM_INSPECTION_CAMERA_SWEEP_YAW_OFFSETS_DEG": (
            serialize_camera_sweep_offsets_degrees(
                inspection.get("camera_sweep_yaw_offsets_deg", [-10.0, 0.0, 10.0])
            )
        ),
        "SIM_INSPECTION_CAMERA_SWEEP_PITCH_OFFSETS_DEG": (
            serialize_camera_sweep_offsets_degrees(
                inspection.get("camera_sweep_pitch_offsets_deg", [-8.0, 0.0, 8.0])
            )
        ),
        "SIM_INSPECTION_CAMERA_SWEEP_VLM_FALLBACK_MAX_CANDIDATES": (
            inspection.get("camera_sweep_vlm_fallback_max_candidates", 3)
        ),
        "SIM_INSPECTION_MIN_PROJECTED_SUPPORT_AREA_RATIO": inspection.get(
            "min_projected_support_area_ratio", 0.08
        ),
        "SIM_INSPECTION_CLASS_MIN_PROJECTED_SUPPORT_AREA_RATIO": (
            serialize_class_projected_area_ratios(
                inspection.get(
                    "class_min_projected_support_area_ratio", ""
                )
            )
        ),
        "SIM_INSPECTION_MIN_PROJECTED_SURFACE_COVERAGE": inspection.get(
            "min_projected_surface_coverage", 0.85
        ),
        # Use the exact same margin for planning and the high-resolution
        # arrival audit; an implicit exporter default previously weakened
        # 0.08 to 0.05.
        "SIM_INSPECTION_IMAGE_MARGIN_RATIO": exploration.get(
            "fixture_image_margin_ratio", 0.08
        ),
        "SIM_INSPECTION_MIN_DEPTH_CONSISTENT_SURFACE_RATIO": inspection.get(
            "min_depth_consistent_surface_ratio", 0.35
        ),
        "SIM_INSPECTION_CLASS_MIN_DEPTH_CONSISTENT_SURFACE_RATIO": (
            serialize_class_depth_consistency_ratios(
                inspection.get("class_min_depth_consistent_surface_ratio", "")
            )
        ),
        # These two serialized values are passed unchanged to both mapper and
        # simulator so planned and captured camera orientations cannot drift.
        "SIM_INSPECTION_SUPPORT_FOCUS_CLASSES": (
            serialize_inspection_support_focus_classes(
                inspection.get("support_focus_classes")
            )
        ),
        "SIM_INSPECTION_SUPPORT_FOCUS_HEIGHT_OFFSETS_M": (
            serialize_inspection_support_focus_height_offsets(
                inspection.get("support_focus_height_offsets_m")
            )
        ),
        "SIM_INSPECTION_TARGET_FIXTURE_CLASSES": ",".join(
            split_names(inspection.get("target_fixture_classes") or fixture_classes)
        ),
        "SIM_INSPECTION_REQUIRE_ACTIVE_CAPTURE": int(
            bool(inspection.get("require_active_capture", True))
        ),
        "SIM_INSPECTION_REQUIRE_SUPPORT_VIEW_CONTRACT": int(
            bool(inspection.get("require_support_view_contract", True))
        ),
        "SIM_INSPECTION_CAPTURE_MATCH_DISTANCE": inspection.get(
            "capture_match_max_center_distance_m", 1.0
        ),
        "SIM_INSPECTION_CAPTURE_MATCH_MIN_BBOX_OVERLAP": inspection.get(
            "capture_match_min_bbox_overlap_ratio", 0.25
        ),
    }
    LAST_ENV.write_text(
        "".join(
            f"export {key}={json.dumps(str(value), ensure_ascii=False)}\n"
            for key, value in values.items()
        ),
        encoding="utf-8",
    )


def prepare(args: argparse.Namespace) -> None:
    config_path = Path(args.config).expanduser().resolve()
    config = load_yaml(config_path)
    episode_id = args.episode_id or datetime.now().strftime("episode_%Y%m%d_%H%M%S")
    layout = episode_layout(config, episode_id)
    if layout["episode"].exists():
        raise FileExistsError(f"episode already exists and will not be overwritten: {layout['episode']}")
    for path in layout.values():
        path.mkdir(parents=True, exist_ok=True)
    config, frozen_schedule = freeze_dynamic_object_schedule(
        config, layout["episode"]
    )
    simulation = config.get("simulation") or {}
    taxonomy = config.get("taxonomy") or {}
    snapshot_path = layout["episode"] / "config_snapshot.yaml"
    snapshot_path.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    requested_gt_modalities = split_names(
        (config.get("evaluation") or {}).get("ground_truth_modalities")
    )
    manifest = {
        "schema_version": 1,
        "episode_id": episode_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": "prepared",
        "config_path": str(config_path),
        "config_snapshot_path": str(snapshot_path),
        "config_snapshot_sha256": file_sha256(snapshot_path),
        "frozen_inputs": {
            "dynamic_object_schedule": frozen_schedule,
        }
        if frozen_schedule
        else {},
        "requested_pipeline": {
            "inspection_mode": str(args.inspection_mode),
            "scene_graph_enabled": not bool(args.skip_scene_graph),
        },
        "scene": simulation.get("scene"),
        "seed": simulation.get("seed"),
        "robot_model": simulation.get("robot_model"),
        "embodiment_claim": simulation.get(
            "embodiment_claim",
            "proxy_robot_with_demo_matched_sensor_extrinsics",
        ),
        "fixture_classes": split_names(taxonomy.get("fixture_classes")),
        "inspection_target_fixture_classes": split_names(
            (config.get("inspection") or {}).get("target_fixture_classes")
            or taxonomy.get("fixture_classes")
        ),
        "evaluated_classes": split_names(taxonomy.get("evaluated_classes")),
        "class_aliases": taxonomy.get("class_aliases") or {},
        "algorithm_inputs": ["rgb", "depth_linear", "camera_intrinsics", "configured_pose_stream"],
        "sensor_contract": {
            "rgb_depth": "rendered VisionSensor observations; no semantic labels",
            "lidar": "rendered ScanSensor observations; ray-updated occupancy drives frontier and fixture-viewpoint planning",
            "pose": "simulator world pose transformed by configured pose protocol",
            "navigation_execution": "DREAM selects goals from sensor maps; simulator traversability executes adjacent steps as the Nav2 proxy",
            "fine_inspection": "arrival-triggered 1920x1080 RGB-D burst; Qwen/GroundingDINO/SAM2 never reads simulator labels",
        },
        "navigation_arrival_contract": {
            "frontier_exploration_m": float(
                (config.get("exploration") or {}).get(
                    "navigation_arrival_distance_m", 0.20
                )
            ),
            "inspect_support_object_m": float(
                (config.get("exploration") or {}).get(
                    "inspection_navigation_arrival_distance_m", 0.10
                )
            ),
            "capture_gate": (
                "active_goal_reached_after_step is true only after the "
                "command-specific executed-goal radius passes"
            ),
        },
        "withheld_evaluation_only": requested_gt_modalities + [
            "simulator_object_pose_aabb",
            "simulator_object_relations",
            "simulator_traversability",
        ],
        "pose_protocol": (config.get("evaluation") or {}).get("pose_protocol", "oracle"),
        "requested_ground_truth_modalities": requested_gt_modalities,
        "paths": {key: str(value) for key, value in layout.items()},
        "immutability": "Every run creates a new episode. Ground truth is never an algorithm input.",
    }
    atomic_json(layout["episode"] / "episode_manifest.json", manifest)
    write_env(layout, snapshot_path, config)
    print(json.dumps({"ok": True, "episode": str(layout["episode"]), "env": str(LAST_ENV)}, indent=2))


def finalize(args: argparse.Namespace) -> None:
    episode = Path(args.episode_dir).expanduser().resolve()
    manifest_path = episode / "episode_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config, config_used = load_episode_config(episode, manifest)
    manifest["config_used_for_finalize"] = str(config_used)
    paths = {key: Path(value) for key, value in manifest["paths"].items()}
    capture = paths["capture"]
    gt_dir = paths["ground_truth"]
    taxonomy = config.get("taxonomy") or {}
    fixture_classes = split_names(taxonomy.get("fixture_classes"))
    evaluated_classes = split_names(taxonomy.get("evaluated_classes"))
    class_aliases = {
        str(source): str(target)
        for source, target in (taxonomy.get("class_aliases") or {}).items()
    }

    def optional_json(path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None

    capture_summary = optional_json(capture / "summary.json") or {}
    mapping_summary = optional_json(paths["mapping"] / "run_summary.json") or {}
    graph_summary = optional_json(paths["scene_graph"] / "build_summary.json") or {}
    lidar_navigation_metadata = optional_json(
        paths["mapping"] / "navigation/lidar_occupancy_metadata.json"
    )
    fine_inspection_summary = optional_json(
        paths["incremental_runs"] / "fine_inspection/simulated_fine_inspection_summary.json"
    )
    algorithmic_stop = optional_json(paths["mapping"] / "algorithmic_stop.json")
    capture_report = {
        key: capture_summary.get(key)
        for key in (
            "scene",
            "num_frames",
            "image_width",
            "image_height",
            "trajectory_mode",
            "robot_model",
            "sensor_profile",
            "stop_requested",
            "stop_payload",
            "sensor_provenance",
            "trajectory_quality",
            "lidar_enabled",
            "hide_proxy_robot",
            "inspection_capture",
        )
        if key in capture_summary
    }
    mapping_report = {
        key: mapping_summary.get(key)
        for key in (
            "processed_frames",
            "semantic_points",
            "obstacle_cells",
            "explored_cells",
            "pose_protocol",
            "stop_reason",
            "fixture_classes",
            "fixture_inspection_classes",
            "visited_fixtures",
            "seconds_total",
        )
        if key in mapping_summary
    }
    mapping_report["algorithmic_stop"] = algorithmic_stop
    graph_report = {
        key: graph_summary.get(key)
        for key in (
            "point_count",
            "feature_dim",
            "object_count",
            "node_count",
            "edge_count",
            "relation_counts",
            "floor_instance_normalization",
        )
        if key in graph_summary
    }

    object_summary_path = capture / "omnigibson_objects.json"
    object_summary = json.loads(object_summary_path.read_text(encoding="utf-8"))
    evaluation_config = config.get("evaluation") or {}
    gt_graph = build_ground_truth_scene_graph(
        object_summary,
        fixture_classes=fixture_classes,
        evaluated_classes=evaluated_classes,
        graph_id=f"{manifest['episode_id']}::ground_truth",
        aggregate_fixture_classes=split_names(
            evaluation_config.get("ground_truth_aggregate_fixture_classes")
        ),
        fixture_assembly_xy_gap_m=float(
            evaluation_config.get("ground_truth_fixture_assembly_xy_gap_m", 0.15)
        ),
        fixture_assembly_max_yaw_difference_deg=float(
            evaluation_config.get(
                "ground_truth_fixture_assembly_max_yaw_difference_deg",
                20.0,
            )
        ),
        max_fixture_horizontal_span_m=(
            float(evaluation_config["ground_truth_max_fixture_horizontal_span_m"])
            if evaluation_config.get("ground_truth_max_fixture_horizontal_span_m") is not None
            else None
        ),
        class_aliases=class_aliases,
    )
    gt_graph_path = gt_dir / "scene_graph_gt.json"
    atomic_json(gt_graph_path, gt_graph)
    dynamic_ground_truth = optional_json(capture / "ground_truth/dynamic_object_timeline.json")
    if dynamic_ground_truth is not None:
        atomic_json(gt_dir / "dynamic_object_timeline.json", dynamic_ground_truth)

    nav_source = json.loads((capture / "ground_truth/navigation_source.json").read_text(encoding="utf-8"))
    nav_metadata = write_navigation_ground_truth(
        np.load(capture / "ground_truth/traversability.npy"),
        resolution_m=float(nav_source["resolution_m"]),
        output_dir=gt_dir / "navigation",
    )
    lidar_navigation_yaml = paths["mapping"] / "navigation/map.yaml"
    navigation_evaluation = None
    if lidar_navigation_yaml.is_file():
        navigation_evaluation = evaluate_navigation_occupancy(
            lidar_navigation_yaml,
            Path(nav_metadata["map_yaml"]),
            obstacle_tolerance_m=float(
                evaluation_config.get("navigation_obstacle_tolerance_m", 0.15)
            ),
        )
        atomic_json(paths["evaluation"] / "navigation_map_metrics.json", navigation_evaluation)

    predicted_graph_path = (
        Path(args.predicted_scene_graph).expanduser().resolve()
        if args.predicted_scene_graph
        else paths["scene_graph"] / "scene_graph.json"
    )
    capture_frames_payload = json.loads((capture / "frames.json").read_text(encoding="utf-8"))
    capture_frames = (
        capture_frames_payload.get("frames", [])
        if isinstance(capture_frames_payload, dict)
        else capture_frames_payload
    )
    evaluation = None
    predicted: dict[str, Any] | None = None
    if predicted_graph_path.is_file():
        predicted = json.loads(predicted_graph_path.read_text(encoding="utf-8"))
        evaluation = evaluate_scene_graph(
            predicted,
            gt_graph,
            classes=evaluated_classes,
            max_center_distance_m=float(evaluation_config.get("max_center_distance_m", 1.0)),
        )
        exposed_ids, exposure_metadata = frustum_exposed_node_ids(gt_graph, capture_frames)
        evaluation["frustum_exposed"] = evaluate_scene_graph(
            predicted,
            gt_graph,
            classes=evaluated_classes,
            max_center_distance_m=float(evaluation_config.get("max_center_distance_m", 1.0)),
            ground_truth_ids=exposed_ids,
        )
        evaluation["frustum_exposure_metadata"] = exposure_metadata
        observable_gt_config = {
            "depth_scale": float(
                evaluation_config.get(
                    "observable_gt_depth_scale",
                    (config.get("sensor") or {}).get("depth_scale", 1000.0),
                )
            ),
            "depth_tolerance_m": float(
                evaluation_config.get(
                    "observable_gt_depth_tolerance_m",
                    0.18,
                )
            ),
            "samples_per_axis": int(
                evaluation_config.get(
                    "observable_gt_samples_per_axis",
                    4,
                )
            ),
            "min_visible_samples": int(
                evaluation_config.get(
                    "observable_gt_min_visible_samples",
                    2,
                )
            ),
            "min_visible_ratio": float(
                evaluation_config.get(
                    "observable_gt_min_visible_ratio",
                    0.05,
                )
            ),
            "frame_stride": int(
                evaluation_config.get(
                    "observable_gt_frame_stride",
                    1,
                )
            ),
            "depth_neighborhood_radius_px": int(
                evaluation_config.get(
                    "observable_gt_depth_neighborhood_radius_px",
                    1,
                )
            ),
        }
        observable_ids, observable_metadata = observable_ground_truth_node_ids(
            gt_graph,
            capture_frames,
            **observable_gt_config,
        )
        observable_payload = {
            **observable_metadata,
            "episode_id": manifest["episode_id"],
            "scene": manifest["scene"],
            "evaluated_classes": evaluated_classes,
        }
        observable_payload["protocol_sha256"] = hashlib.sha256(
            json.dumps(
                {
                    "scene": manifest["scene"],
                    "evaluated_classes": evaluated_classes,
                    "observable_node_ids": sorted(observable_ids),
                    "policy": observable_metadata.get("policy"),
                },
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        atomic_json(
            gt_dir / "observable_ground_truth_protocol.json",
            observable_payload,
        )
        evaluation["observable_gt"] = evaluate_scene_graph(
            predicted,
            gt_graph,
            classes=evaluated_classes,
            max_center_distance_m=float(
                evaluation_config.get("max_center_distance_m", 1.0)
            ),
            ground_truth_ids=observable_ids,
        )
        evaluation["observable_gt_metadata"] = observable_payload
        finalized_fixture_metrics = evaluate_scene_graph(
            predicted,
            gt_graph,
            classes=fixture_classes,
            max_center_distance_m=float(
                evaluation_config.get("max_center_distance_m", 1.0)
            ),
        )
        finalized_fixture_metrics["observable_gt"] = evaluate_scene_graph(
            predicted,
            gt_graph,
            classes=fixture_classes,
            max_center_distance_m=float(
                evaluation_config.get("max_center_distance_m", 1.0)
            ),
            ground_truth_ids=observable_ids,
        )
        online_graph_path = (
            paths["mapping"] / "fixture_scene_graph_latest.json"
        )
        online_fixture_metrics = None
        if online_graph_path.is_file():
            online_graph = json.loads(
                online_graph_path.read_text(encoding="utf-8")
            )
            online_fixture_metrics = evaluate_scene_graph(
                online_graph,
                gt_graph,
                classes=fixture_classes,
                max_center_distance_m=float(
                    evaluation_config.get("max_center_distance_m", 1.0)
                ),
            )
            online_fixture_metrics["observable_gt"] = evaluate_scene_graph(
                online_graph,
                gt_graph,
                classes=fixture_classes,
                max_center_distance_m=float(
                    evaluation_config.get("max_center_distance_m", 1.0)
                ),
                ground_truth_ids=observable_ids,
            )
        graph_stage_metrics = {
            "schema_version": "dream/online_finalized_graph_metrics/v1",
            "ground_truth_used_for_algorithm": False,
            "comparison_classes": fixture_classes,
            "online": online_fixture_metrics,
            "finalized": finalized_fixture_metrics,
            "online_graph_path": (
                str(online_graph_path)
                if online_graph_path.is_file()
                else None
            ),
            "finalized_graph_path": str(predicted_graph_path),
            "final_reconciliation_is_method_stage": True,
        }
        evaluation["graph_stages"] = graph_stage_metrics
        atomic_json(
            paths["evaluation"] / "online_finalized_graph_metrics.json",
            graph_stage_metrics,
        )
        atomic_json(
            paths["evaluation"] / "scene_graph_metrics_finalized.json",
            evaluation,
        )
        atomic_json(paths["evaluation"] / "scene_graph_metrics.json", evaluation)

    prefix_metrics = evaluate_prefix_scene_graphs(
        prefix_root=paths["scene_graph"] / "checkpoints",
        ground_truth_graph=gt_graph,
        capture_frames=capture_frames,
        classes=evaluated_classes,
        max_center_distance_m=float(evaluation_config.get("max_center_distance_m", 1.0)),
        observable_gt_config={
            "depth_scale": float(
                evaluation_config.get(
                    "observable_gt_depth_scale",
                    (config.get("sensor") or {}).get("depth_scale", 1000.0),
                )
            ),
            "depth_tolerance_m": float(
                evaluation_config.get(
                    "observable_gt_depth_tolerance_m",
                    0.18,
                )
            ),
            "samples_per_axis": int(
                evaluation_config.get("observable_gt_samples_per_axis", 4)
            ),
            "min_visible_samples": int(
                evaluation_config.get(
                    "observable_gt_min_visible_samples",
                    2,
                )
            ),
            "min_visible_ratio": float(
                evaluation_config.get(
                    "observable_gt_min_visible_ratio",
                    0.05,
                )
            ),
            "frame_stride": int(
                evaluation_config.get(
                    "observable_gt_prefix_frame_stride",
                    evaluation_config.get("observable_gt_frame_stride", 1),
                )
            ),
            "depth_neighborhood_radius_px": int(
                evaluation_config.get(
                    "observable_gt_depth_neighborhood_radius_px",
                    1,
                )
            ),
        },
    )
    if prefix_metrics is not None:
        atomic_json(paths["evaluation"] / "prefix_scene_graph_metrics.json", prefix_metrics)

    revised_parameter_evaluation = optional_json(
        paths["evaluation"] / "scene_graph_metrics_revised_geometry.json"
    )

    inspection_class_path = Path(
        str((config.get("inspection") or {}).get("class_file", ""))
    ).expanduser()
    if not inspection_class_path.is_absolute():
        inspection_class_path = ROOT / inspection_class_path
    inspection_taxonomy_path = Path(
        str((config.get("inspection") or {}).get("taxonomy", ""))
    ).expanduser()
    if not inspection_taxonomy_path.is_absolute():
        inspection_taxonomy_path = ROOT / inspection_taxonomy_path
    inspection_class_aliases = (
        load_taxonomy_aliases(inspection_taxonomy_path.resolve())
        if inspection_taxonomy_path.is_file()
        else {}
    )
    fine_gt_graph = build_fine_grained_ground_truth(
        object_summary,
        gt_graph,
        fixture_classes=fixture_classes,
        evaluated_classes=load_class_file(inspection_class_path.resolve()),
        class_aliases=inspection_class_aliases,
        horizontal_margin_m=float(evaluation_config.get("fine_support_horizontal_margin_m", 0.08)),
        support_contact_tolerance_m=float(
            evaluation_config.get("fine_support_contact_tolerance_m", 0.18)
        ),
        graph_id=f"{manifest['episode_id']}::fine_ground_truth",
    )
    fine_gt_path = gt_dir / "fine_scene_graph_gt.json"
    atomic_json(fine_gt_path, fine_gt_graph)
    fine_evaluation = None
    fine_inspection_subset_evaluation = None
    cumulative_fine_graph_path = (
        paths["incremental_runs"] / "fine_inspection/total_scene_graph_latest.json"
    )
    if not cumulative_fine_graph_path.is_file():
        # Online execution keeps its mutable cumulative graph in a dedicated
        # runtime directory.  Each inspection snapshot remains immutable, but
        # final evaluation must use this latest-parent-geometry view so pending
        # depth-localized fine objects can be revalidated after the coarse
        # fixture footprint matures.
        online_runtime_fine_graph = (
            paths["incremental_runs"]
            / "fine_inspection/online_runtime/total_scene_graph_latest.json"
        )
        if online_runtime_fine_graph.is_file():
            cumulative_fine_graph_path = online_runtime_fine_graph
    if cumulative_fine_graph_path.is_file() and evaluation is not None:
        cumulative_fine_graph = json.loads(cumulative_fine_graph_path.read_text(encoding="utf-8"))
        finalized_parent_refresh = None
        if isinstance(predicted, dict):
            cumulative_fine_graph, finalized_parent_refresh = (
                refresh_global_parent_geometry(
                    cumulative_fine_graph,
                    predicted,
                )
            )
        cumulative_fine_graph, fine_sanitization = sanitize_fine_scene_graph(
            cumulative_fine_graph
        )
        if finalized_parent_refresh is not None:
            fine_sanitization["finalized_parent_geometry_refresh"] = (
                finalized_parent_refresh
            )
        sanitized_fine_graph_path = (
            paths["incremental_runs"]
            / "fine_inspection/total_scene_graph_sanitized.json"
        )
        atomic_json(sanitized_fine_graph_path, cumulative_fine_graph)
        successful_inspection_parent_ids = successful_active_inspection_parent_ids(
            fine_inspection_summary
        )
        fine_evaluation = evaluate_fine_grained_scene_graph(
            cumulative_fine_graph,
            fine_gt_graph,
            coarse_matches=evaluation.get("matches") or [],
            inspected_predicted_parent_ids=None,
            class_aliases=inspection_class_aliases,
            max_center_distance_m=float(
                evaluation_config.get("fine_max_center_distance_m", 0.50)
            ),
        )
        fine_evaluation["sanitization"] = fine_sanitization
        fine_evaluation["evaluated_graph"] = str(sanitized_fine_graph_path)
        atomic_json(paths["evaluation"] / "fine_grained_metrics.json", fine_evaluation)
        fine_inspection_subset_evaluation = evaluate_fine_grained_scene_graph(
            cumulative_fine_graph,
            fine_gt_graph,
            coarse_matches=evaluation.get("matches") or [],
            inspected_predicted_parent_ids=successful_inspection_parent_ids,
            class_aliases=inspection_class_aliases,
            max_center_distance_m=float(
                evaluation_config.get("fine_max_center_distance_m", 0.50)
            ),
        )
        fine_inspection_subset_evaluation["sanitization"] = fine_sanitization
        fine_inspection_subset_evaluation["evaluated_graph"] = str(
            sanitized_fine_graph_path
        )
        atomic_json(
            paths["evaluation"]
            / "fine_grained_metrics_successful_inspection_subset.json",
            fine_inspection_subset_evaluation,
        )

    semantic_map = paths["mapping"] / "semantic_map.pkl"
    if not semantic_map.is_file():
        semantic_map = paths["mapping"] / "semantic_map_live.pkl"
    existing_baseline = manifest.get("artifacts", {}).get("baseline_package")
    baseline_built = bool(existing_baseline and Path(existing_baseline).is_dir())
    if args.build_baseline and not baseline_built and predicted_graph_path.is_file() and semantic_map.is_file():
        if paths["baseline"].exists() and any(paths["baseline"].iterdir()):
            raise FileExistsError(f"baseline output is not empty: {paths['baseline']}")
        paths["baseline"].rmdir()
        sensor_nav_yaml = paths["mapping"] / "navigation/map.yaml"
        sensor_nav_pgm = paths["mapping"] / "navigation/map.pgm"
        if sensor_nav_yaml.is_file() and sensor_nav_pgm.is_file():
            baseline_nav_yaml = sensor_nav_yaml
            baseline_nav_pgm = sensor_nav_pgm
            baseline_nav_source = "simulated_lidar_scan_occupancy"
        else:
            baseline_nav_yaml = Path(nav_metadata["map_yaml"])
            baseline_nav_pgm = Path(nav_metadata["map_pgm"])
            baseline_nav_source = "simulator_ground_truth_traversability_fallback"
        build_baseline_package(
            paths["baseline"],
            assets={
                "semantic_map": semantic_map,
                "scene_graph": predicted_graph_path,
                "nav_map_yaml": baseline_nav_yaml,
                "nav_map_pgm": baseline_nav_pgm,
            },
            source_metadata={
                "source": "omnigibson",
                "scene": manifest.get("scene"),
                "episode_id": manifest.get("episode_id"),
                "pose_protocol": manifest.get("pose_protocol"),
                "navigation_map": baseline_nav_source,
            },
        )
        baseline_built = True

    inspection_capture_index = optional_json(capture / "inspection_captures/index.json")
    visited_fixtures = optional_json(paths["mapping"] / "visited_fixtures.json")
    audit_path = paths["evaluation"] / "world_model_audit.json"
    world_model_audit = write_world_model_audit(
        audit_path,
        config=config,
        object_summary=object_summary,
        ground_truth=gt_graph,
        predicted=predicted,
        evaluation=evaluation,
        fine_inspection=fine_inspection_summary,
        inspection_capture_index=inspection_capture_index,
        visited_fixtures=visited_fixtures,
        requested_pipeline=manifest.get("requested_pipeline"),
    )

    manifest["status"] = "finalized"
    manifest["finalized_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    manifest["artifacts"] = {
        "ground_truth_scene_graph": str(gt_graph_path),
        "ground_truth_fine_scene_graph": str(fine_gt_path),
        "ground_truth_navigation": nav_metadata,
        "predicted_scene_graph": str(predicted_graph_path) if predicted_graph_path.is_file() else None,
        "scene_graph_metrics": str(paths["evaluation"] / "scene_graph_metrics.json") if evaluation else None,
        "prefix_scene_graph_metrics": (
            str(paths["evaluation"] / "prefix_scene_graph_metrics.json")
            if prefix_metrics is not None
            else None
        ),
        "evaluation_report": str(paths["evaluation"] / "evaluation_report.html"),
        "baseline_package": str(paths["baseline"]) if baseline_built else None,
        "sensor_lidar_navigation": (
            str(paths["mapping"] / "navigation/map.yaml") if lidar_navigation_metadata else None
        ),
        "fine_inspection_summary": (
            str(paths["incremental_runs"] / "fine_inspection/simulated_fine_inspection_summary.json")
            if fine_inspection_summary
            else None
        ),
        "fine_grained_metrics": (
            str(paths["evaluation"] / "fine_grained_metrics.json")
            if fine_evaluation is not None
            else None
        ),
        "fine_grained_metrics_successful_inspection_subset": (
            str(
                paths["evaluation"]
                / "fine_grained_metrics_successful_inspection_subset.json"
            )
            if fine_inspection_subset_evaluation is not None
            else None
        ),
        "sanitized_fine_scene_graph": (
            str(
                paths["incremental_runs"]
                / "fine_inspection/total_scene_graph_sanitized.json"
            )
            if fine_evaluation is not None
            else None
        ),
        "navigation_map_metrics": (
            str(paths["evaluation"] / "navigation_map_metrics.json")
            if navigation_evaluation
            else None
        ),
        "world_model_audit": str(audit_path),
        "world_model_audit_html": str(audit_path.with_suffix(".html")),
    }
    summary = {
        "ok": True,
        "episode": str(episode),
        "ground_truth_nodes": len(gt_graph.get("nodes", {})),
        "ground_truth_edges": len(gt_graph.get("edges", [])),
        "evaluation_available": evaluation is not None,
        "baseline_built": baseline_built,
        "metrics": evaluation,
        "prefix_metrics": prefix_metrics,
        "capture": capture_report,
        "mapping": mapping_report,
        "scene_graph_build": graph_report,
        "navigation_map_source": (
            "simulated_lidar_scan_occupancy"
            if lidar_navigation_metadata
            else "simulator_ground_truth_traversability_fallback"
        ),
        "lidar_navigation": lidar_navigation_metadata,
        "navigation_metrics": navigation_evaluation,
        "fine_inspection": fine_inspection_summary,
        "fine_grained_metrics": fine_evaluation,
        "fine_grained_metrics_successful_inspection_subset": (
            fine_inspection_subset_evaluation
        ),
        "revised_parameter_scene_graph_metrics": revised_parameter_evaluation,
        "audit": {
            "class_protocol": world_model_audit["class_protocol"],
            "ground_truth_class_counts": world_model_audit["ground_truth"]["class_counts"],
            "predicted_class_counts": world_model_audit["prediction"]["class_counts"],
            "fine_inspection_execution": world_model_audit["fine_inspection_execution"],
            "report": str(audit_path.with_suffix(".html")),
        },
    }
    atomic_json(paths["evaluation"] / "experiment_summary.json", summary)
    write_evaluation_html(
        paths["evaluation"] / "evaluation_report.html",
        manifest=manifest,
        summary=summary,
        prefix_metrics=prefix_metrics,
    )
    # Publish the terminal state only after every required report has been
    # written successfully. An exception above therefore remains recoverable
    # instead of leaving a misleading finalized manifest.
    atomic_json(manifest_path, manifest)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def mark_failed(args: argparse.Namespace) -> None:
    episode = Path(args.episode_dir).expanduser().resolve()
    manifest_path = episode / "episode_manifest.json"
    if not manifest_path.is_file():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") == "finalized":
        return
    manifest["status"] = "failed"
    manifest["failed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    manifest["failure_reason"] = str(args.reason)
    atomic_json(manifest_path, manifest)


def inspect_episode(args: argparse.Namespace) -> None:
    episode = Path(args.episode_dir).expanduser().resolve()
    manifest = json.loads((episode / "episode_manifest.json").read_text(encoding="utf-8"))
    paths = {key: Path(value) for key, value in manifest.get("paths", {}).items()}

    def optional_json(path: Path) -> dict[str, Any] | None:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    capture = optional_json(paths.get("capture", episode) / "summary.json")
    mapping = optional_json(paths.get("mapping", episode) / "run_summary.json")
    evaluation = optional_json(paths.get("evaluation", episode) / "experiment_summary.json")
    capture_index = optional_json(paths.get("capture", episode) / "inspection_captures/index.json")
    fine_summary = optional_json(
        paths.get("incremental_runs", episode)
        / "fine_inspection/simulated_fine_inspection_summary.json"
    )
    config, config_used = load_episode_config(episode, manifest)
    inspection_config = config.get("inspection") or {}
    expected_capture_resolution = [
        int(inspection_config.get("capture_width", 1920)),
        int(inspection_config.get("capture_height", 1080)),
    ]
    active_capture_records = (capture_index or {}).get("captures") or []
    valid_active_capture_records = [
        record
        for record in active_capture_records
        if (
            list(record.get("actual_resolution") or [])[:2]
            == expected_capture_resolution
            and record.get("ground_truth_used") is False
            and bool((record.get("support_view_contract") or {}).get("passed"))
        )
    ]
    capture_contract_pass = bool(valid_active_capture_records)
    predicted_path = paths.get("scene_graph", episode) / "scene_graph.json"
    ground_truth_path = paths.get("ground_truth", episode) / "scene_graph_gt.json"
    predicted = optional_json(predicted_path)
    ground_truth = optional_json(ground_truth_path)
    scene_metrics = (evaluation or {}).get("metrics") or {}
    navigation_metrics = (evaluation or {}).get("navigation_metrics") or {}
    fine_metrics = (evaluation or {}).get("fine_grained_metrics") or {}
    revised_scene_metrics = optional_json(
        paths.get("evaluation", episode) / "scene_graph_metrics_revised_geometry.json"
    ) or {}
    trajectory_quality = (capture or {}).get("trajectory_quality") or {}
    report = {
        "episode_id": manifest.get("episode_id"),
        "status": manifest.get("status"),
        "failure_reason": manifest.get("failure_reason"),
        "scene": manifest.get("scene"),
        "pose_protocol": manifest.get("pose_protocol"),
        "config_used": str(config_used),
        "requested_pipeline": manifest.get("requested_pipeline"),
        "capture_frames": capture.get("num_frames") if capture else None,
        "processed_frames": mapping.get("processed_frames") if mapping else None,
        "semantic_points": mapping.get("semantic_points") if mapping else None,
        "predicted_nodes": len((predicted or {}).get("nodes", {})) if predicted else None,
        "ground_truth_nodes": len((ground_truth or {}).get("nodes", {})) if ground_truth else None,
        "evaluation_available": evaluation.get("evaluation_available") if evaluation else False,
        "trajectory": {
            "step_distance_m": trajectory_quality.get("step_distance_m"),
            "keyframe_spacing_pass": trajectory_quality.get("keyframe_spacing_pass"),
            "fallback_ratio": trajectory_quality.get("oracle_random_fallback_ratio"),
        },
        "active_inspection_capture": {
            "expected_resolution": expected_capture_resolution,
            "configured_burst_count": int(inspection_config.get("capture_burst_count", 5)),
            "require_active_capture": bool(inspection_config.get("require_active_capture", True)),
            "capture_count": len(active_capture_records),
            "contract_pass_count": len(valid_active_capture_records),
            "contract_failed_count": len(active_capture_records) - len(valid_active_capture_records),
            "contract_pass": capture_contract_pass,
            "records": [
                {
                    "capture_id": record.get("capture_id"),
                    "target_object_id": record.get("target_object_id"),
                    "actual_resolution": record.get("actual_resolution"),
                    "burst_count": record.get("burst_count"),
                    "ground_truth_used": record.get("ground_truth_used"),
                    "support_view_contract_pass": bool(
                        (record.get("support_view_contract") or {}).get("passed")
                    ),
                    "support_view_contract": record.get("support_view_contract") or {},
                }
                for record in active_capture_records
            ],
        },
        "fine_inspection": {
            "requested_mode": (manifest.get("requested_pipeline") or {}).get(
                "inspection_mode"
            ),
            "mode": (fine_summary or {}).get("mode"),
            "status": (fine_summary or {}).get("status"),
            "targets_requested": (fine_summary or {}).get("targets_requested"),
            "targets_with_active_1080p_capture": (fine_summary or {}).get(
                "targets_with_active_1080p_capture"
            ),
            "targets_completed": (fine_summary or {}).get("targets_completed"),
            "targets_failed": (fine_summary or {}).get("targets_failed"),
            "targets_with_verified_vlm_execution": (fine_summary or {}).get(
                "targets_with_verified_vlm_execution"
            ),
        },
        "scene_graph_metrics": {
            "full_scene_node_detection": scene_metrics.get("node_detection"),
            "frustum_exposed_node_detection": (scene_metrics.get("frustum_exposed") or {}).get("node_detection"),
            "center_error_m": scene_metrics.get("center_error_m"),
            "parent_relation": scene_metrics.get("parent_relation"),
        },
        "revised_parameter_scene_graph_metrics": {
            "node_detection": revised_scene_metrics.get("node_detection"),
            "center_error_m": revised_scene_metrics.get("center_error_m"),
            "unmatched_ground_truth": revised_scene_metrics.get("unmatched_ground_truth"),
            "unmatched_predictions": revised_scene_metrics.get("unmatched_predictions"),
        }
        if revised_scene_metrics
        else None,
        "navigation_metrics": {
            "known_coverage": navigation_metrics.get("known_coverage"),
            "free_space_coverage": navigation_metrics.get("free_space_coverage"),
            "known_cell_accuracy": navigation_metrics.get("known_cell_accuracy"),
            "free_iou": (navigation_metrics.get("free") or {}).get("iou"),
            "obstacle_surface": navigation_metrics.get("occupied_surface"),
            "strict_global_occupied": navigation_metrics.get("occupied_strict_global"),
            "recommended_metric": navigation_metrics.get(
                "recommended_obstacle_quality_metric"
            ),
        },
        "fine_grained_metrics": {
            "node_detection": fine_metrics.get("node_detection"),
            "center_error_m": fine_metrics.get("center_error_m"),
            "parent_relation": fine_metrics.get("parent_relation"),
            "sanitization": fine_metrics.get("sanitization"),
        },
        "episode_dir": str(episode),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    prepare_parser.add_argument("--episode-id", default="")
    prepare_parser.add_argument(
        "--inspection-mode",
        choices=("none", "prepare", "execute"),
        default="none",
    )
    prepare_parser.add_argument("--skip-scene-graph", action="store_true")
    prepare_parser.set_defaults(func=prepare)

    finalize_parser = subparsers.add_parser("finalize")
    finalize_parser.add_argument("--episode-dir", required=True)
    finalize_parser.add_argument("--predicted-scene-graph", default="")
    finalize_parser.add_argument("--build-baseline", action="store_true")
    finalize_parser.set_defaults(func=finalize)

    failed_parser = subparsers.add_parser("mark-failed")
    failed_parser.add_argument("--episode-dir", required=True)
    failed_parser.add_argument("--reason", default="experiment_process_failed")
    failed_parser.set_defaults(func=mark_failed)

    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("--episode-dir", required=True)
    inspect_parser.set_defaults(func=inspect_episode)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
