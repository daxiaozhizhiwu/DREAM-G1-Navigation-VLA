#!/usr/bin/env python3
"""Build a read-only evidence funnel for simulated fine inspection episodes.

The audit deliberately distinguishes what can be checked from static placement
metadata from what needs evidence produced by navigation, rendering, fine
inspection, and evaluation.  In particular, an AABB-valid placement is *not*
reported as visually observable: object-level render visibility requires
rendered instance evidence that the current episode format does not preserve.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "dream/fine_inspection_funnel_audit/v1"


def _read_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _first_existing(candidates: Iterable[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _find_named_file(episode_dir: Path, name: str) -> Path | None:
    matches = sorted(episode_dir.rglob(name), key=lambda path: (len(path.parts), str(path)))
    return matches[0] if matches else None


def _artifact_path(manifest: dict[str, Any], *keys: str) -> Path | None:
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        return None
    for key in keys:
        value = artifacts.get(key)
        if isinstance(value, str) and value.strip():
            return Path(value).expanduser()
    return None


def _schedule_from_config_snapshot(config_path: Path | None) -> Path | None:
    if config_path is None or not config_path.is_file():
        return None
    pattern = re.compile(r"^\s*dynamic_object_schedule\s*:\s*(.*?)\s*(?:#.*)?$")
    for line in config_path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if not match:
            continue
        raw = match.group(1).strip().strip("'\"")
        if not raw or raw.lower() in {"null", "none", '""', "''"}:
            return None
        path = Path(raw).expanduser()
        if path.is_absolute():
            return path
        for base in (config_path.parent, ROOT):
            candidate = (base / path).resolve()
            if candidate.is_file():
                return candidate
        return (ROOT / path).resolve()
    return None


def _resolve_schedule(
    episode_dir: Path,
    manifest: dict[str, Any],
    explicit_schedule: Path | None,
) -> tuple[Path | None, str, bool]:
    if explicit_schedule is not None:
        return explicit_schedule.expanduser().resolve(), "explicit_cli", False

    artifact = _artifact_path(
        manifest,
        "dynamic_object_schedule",
        "fine_object_schedule",
        "frozen_dynamic_object_schedule",
    )
    candidates = [
        episode_dir / "frozen_inputs" / "dynamic_object_schedule.json",
        episode_dir / "inputs" / "dynamic_object_schedule.json",
        episode_dir / "dynamic_object_schedule.json",
    ]
    if artifact is not None:
        candidates.insert(0, artifact)
    frozen = _first_existing(candidates)
    if frozen is not None:
        try:
            frozen.relative_to(episode_dir)
            inside_episode = True
        except ValueError:
            inside_episode = False
        return frozen, "episode_artifact", inside_episode

    config_value = manifest.get("config_snapshot_path")
    config_path = (
        Path(config_value).expanduser()
        if isinstance(config_value, str) and config_value.strip()
        else episode_dir / "config_snapshot.yaml"
    )
    schedule = _schedule_from_config_snapshot(config_path)
    return schedule, "config_snapshot_reference", False


def _records(payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not payload:
        return []
    records = payload.get("records")
    if isinstance(records, dict):
        return [item for item in records.values() if isinstance(item, dict)]
    if isinstance(records, list):
        return [item for item in records if isinstance(item, dict)]
    return []


def _target_id(record: dict[str, Any]) -> str:
    value = record.get("target_id")
    if isinstance(value, str) and value:
        return value
    result = record.get("result")
    if isinstance(result, dict):
        value = result.get("target_object_id")
        if isinstance(value, str):
            return value
    return ""


def _record_has_reached_contract_view(record: dict[str, Any]) -> bool:
    """Return true only for arrival-bound captures whose support view passed."""
    active_match = record.get("active_capture_match")
    selected = record.get("selected_observation")
    if not isinstance(active_match, dict) or not isinstance(selected, dict):
        return False
    contract = selected.get("support_view_contract")
    return isinstance(contract, dict) and contract.get("passed") is True


def _record_is_successful_inspection(record: dict[str, Any]) -> bool:
    if record.get("status") != "completed":
        return False
    result = record.get("result")
    execution = record.get("vlm_execution_evidence")
    if not isinstance(result, dict) or not isinstance(execution, dict):
        return False
    verification = result.get("parent_fixture_verification")
    return (
        result.get("state") == "inspection_completed"
        and execution.get("passed") is True
        and isinstance(verification, dict)
        and verification.get("passed") is True
    )


def _stage(
    key: str,
    label: str,
    count: int | None,
    unit: str,
    source: Path | None,
    *,
    denominator: int | None = None,
    definition: str,
) -> dict[str, Any]:
    rate = None
    if count is not None and denominator not in (None, 0):
        rate = count / denominator
    return {
        "key": key,
        "label": label,
        "count": count,
        "unit": unit,
        "denominator": denominator,
        "rate": rate,
        "available": count is not None,
        "source": str(source) if source is not None else None,
        "definition": definition,
    }


def build_funnel_audit(
    episode_dir: Path,
    *,
    schedule_path: Path | None = None,
) -> dict[str, Any]:
    """Read episode artifacts and return a machine-readable audit."""
    episode_dir = episode_dir.expanduser().resolve()
    manifest_path = episode_dir / "episode_manifest.json"
    manifest = _read_json(manifest_path) or {}

    placement_path = _first_existing(
        [
            episode_dir / "01_capture" / "surface_placement_manifest.json",
            episode_dir
            / "01_capture"
            / "dynamic_object_schedule_placement_manifest.json",
        ]
    ) or _find_named_file(
        episode_dir, "surface_placement_manifest.json"
    ) or _find_named_file(
        episode_dir, "dynamic_object_schedule_placement_manifest.json"
    )
    fine_gt_path = _first_existing(
        [episode_dir / "04_ground_truth" / "fine_scene_graph_gt.json"]
    ) or _artifact_path(manifest, "ground_truth_fine_scene_graph")
    coarse_gt_path = _first_existing(
        [episode_dir / "04_ground_truth" / "scene_graph_gt.json"]
    ) or _artifact_path(manifest, "ground_truth_scene_graph")
    inspection_state_path = _first_existing(
        [
            episode_dir
            / "07_incremental_runs"
            / "fine_inspection"
            / "online_fine_inspection_state.json",
            episode_dir
            / "07_incremental_runs"
            / "fine_inspection"
            / "simulated_fine_inspection_summary.json",
        ]
    ) or _find_named_file(
        episode_dir, "online_fine_inspection_state.json"
    ) or _find_named_file(
        episode_dir, "simulated_fine_inspection_summary.json"
    )
    metrics_path = _first_existing(
        [episode_dir / "06_evaluation" / "fine_grained_metrics.json"]
    ) or _artifact_path(manifest, "fine_grained_metrics")

    resolved_schedule, schedule_source, schedule_frozen = _resolve_schedule(
        episode_dir, manifest, schedule_path
    )
    schedule = _read_json(resolved_schedule)
    placement = _read_json(placement_path)
    fine_gt = _read_json(fine_gt_path)
    coarse_gt = _read_json(coarse_gt_path)
    inspection_state = _read_json(inspection_state_path)
    metrics = _read_json(metrics_path)

    schedule_objects = schedule.get("objects") if schedule else None
    configured_items: list[tuple[str, dict[str, Any]]] = []
    if isinstance(schedule_objects, dict):
        for object_id, item in schedule_objects.items():
            if not isinstance(item, dict):
                continue
            initial = item.get("initial")
            if isinstance(initial, dict) and initial.get("present") is False:
                continue
            configured_items.append((str(object_id), item))
    configured_count = len(configured_items) if schedule is not None else None
    configured_names = {
        str(item.get("name"))
        for _, item in configured_items
        if isinstance(item.get("name"), str) and item.get("name")
    }

    placements = placement.get("placements") if placement else None
    placement_items = (
        [item for item in placements if isinstance(item, dict)]
        if isinstance(placements, list)
        else []
    )
    valid_placements = [
        item for item in placement_items if item.get("placement_valid") is True
    ]
    valid_count = len(valid_placements) if placement is not None else None
    valid_names = {
        str(item.get("simulator_name"))
        for item in valid_placements
        if isinstance(item.get("simulator_name"), str) and item.get("simulator_name")
    }
    invalid_placements = [
        {
            "object_id": item.get("object_id"),
            "simulator_name": item.get("simulator_name"),
            "parent_id": item.get("parent_id"),
            "overlap_with": item.get("overlap_with") or [],
            "footprint_within_parent_aabb": item.get("footprint_within_parent_aabb"),
            "bottom_gap_m": item.get("bottom_gap_m"),
        }
        for item in placement_items
        if item.get("placement_valid") is not True
    ]

    fine_nodes = fine_gt.get("nodes") if fine_gt else None
    fine_nodes = fine_nodes if isinstance(fine_nodes, dict) else {}
    fine_metadata = fine_gt.get("metadata") if fine_gt else None
    fine_metadata = fine_metadata if isinstance(fine_metadata, dict) else {}
    fine_ids_value = fine_metadata.get("fine_grained_node_ids")
    fine_ids = (
        [str(value) for value in fine_ids_value]
        if isinstance(fine_ids_value, list)
        else []
    )
    if fine_gt is not None and not fine_ids:
        coarse_nodes_for_fallback = (
            coarse_gt.get("nodes")
            if isinstance(coarse_gt, dict)
            and isinstance(coarse_gt.get("nodes"), dict)
            else {}
        )
        fine_ids = [
            str(node_id)
            for node_id in fine_nodes
            if node_id not in coarse_nodes_for_fallback
        ]
    fine_count = len(fine_ids) if fine_gt is not None else None
    fine_parent_by_id = {
        fine_id: str(fine_nodes[fine_id].get("parent_id"))
        for fine_id in fine_ids
        if fine_id in fine_nodes
        and isinstance(fine_nodes[fine_id], dict)
        and fine_nodes[fine_id].get("parent_id")
    }
    fine_parent_ids = set(fine_parent_by_id.values())

    coarse_nodes = coarse_gt.get("nodes") if coarse_gt else None
    coarse_nodes = coarse_nodes if isinstance(coarse_nodes, dict) else {}
    coarse_gt_parent_ids = {
        parent_id for parent_id in fine_parent_ids if parent_id in coarse_nodes
    }
    coarse_parent_count = (
        len(coarse_gt_parent_ids) if fine_gt is not None and coarse_gt is not None else None
    )

    records = _records(inspection_state)
    reached_target_ids = {
        _target_id(record)
        for record in records
        if _target_id(record) and _record_has_reached_contract_view(record)
    }
    successful_target_ids = {
        _target_id(record)
        for record in records
        if _target_id(record) and _record_is_successful_inspection(record)
    }
    reached_count = len(reached_target_ids) if inspection_state is not None else None
    successful_count = (
        len(successful_target_ids) if inspection_state is not None else None
    )

    node_detection = metrics.get("node_detection") if metrics else None
    node_detection = node_detection if isinstance(node_detection, dict) else {}
    predicted_count = (
        int(node_detection["predicted"])
        if isinstance(node_detection.get("predicted"), (int, float))
        else None
    )
    true_positive_count = (
        int(node_detection["true_positive"])
        if isinstance(node_detection.get("true_positive"), (int, float))
        else None
    )

    settings = metrics.get("settings") if metrics else None
    settings = settings if isinstance(settings, dict) else {}
    confirmed_gt_value = settings.get("matched_inspected_ground_truth_parent_ids")
    confirmed_gt_ids = (
        {str(value) for value in confirmed_gt_value}
        if isinstance(confirmed_gt_value, list)
        else set()
    )
    confirmed_relevant_parent_ids = confirmed_gt_ids & fine_parent_ids
    confirmed_parent_count = (
        len(confirmed_relevant_parent_ids)
        if metrics is not None and isinstance(confirmed_gt_value, list)
        else None
    )

    matches = metrics.get("matches") if metrics else None
    matches = (
        [item for item in matches if isinstance(item, dict)]
        if isinstance(matches, list)
        else []
    )
    true_positive_by_parent = Counter(
        str(item.get("parent_ground_truth_id"))
        for item in matches
        if item.get("parent_ground_truth_id")
    )
    fine_count_by_parent = Counter(fine_parent_by_id.values())
    per_parent = []
    for parent_id in sorted(fine_parent_ids):
        node = coarse_nodes.get(parent_id)
        node = node if isinstance(node, dict) else {}
        per_parent.append(
            {
                "ground_truth_parent_id": parent_id,
                "class_name": node.get("class_name"),
                "fine_gt_count": fine_count_by_parent[parent_id],
                "present_in_coarse_gt": parent_id in coarse_gt_parent_ids,
                "confirmed_by_successful_inspection_match": (
                    parent_id in confirmed_relevant_parent_ids
                ),
                "fine_true_positive_count": true_positive_by_parent[parent_id],
            }
        )

    configured_in_fine_gt = configured_names & set(fine_ids)
    valid_in_fine_gt = valid_names & set(fine_ids)
    native_fine_ids = set(fine_ids) - configured_names if configured_names else set()

    stages = [
        _stage(
            "configured_fine_objects",
            "Configured fine objects",
            configured_count,
            "fine_objects",
            resolved_schedule,
            definition="Schedule objects initially requested as present.",
        ),
        _stage(
            "valid_placements",
            "AABB-valid placements",
            valid_count,
            "fine_objects",
            placement_path,
            denominator=configured_count,
            definition=(
                "Placements explicitly marked placement_valid; this checks AABB "
                "support/overlap geometry, not rendered visibility."
            ),
        ),
        _stage(
            "fine_ground_truth",
            "Fine ground-truth objects",
            fine_count,
            "fine_objects",
            fine_gt_path,
            definition=(
                "Nodes listed by metadata.fine_grained_node_ids, including native "
                "fine objects when the benchmark includes them."
            ),
        ),
        _stage(
            "coarse_gt_support_parents",
            "Fine-support parents in coarse GT",
            coarse_parent_count,
            "support_parents",
            coarse_gt_path,
            denominator=len(fine_parent_ids) if fine_gt is not None else None,
            definition="Unique fine-GT parent IDs also present in the frozen coarse GT.",
        ),
        _stage(
            "confirmed_support_parents",
            "Confirmed fine-support parents",
            confirmed_parent_count,
            "support_parents",
            metrics_path,
            denominator=coarse_parent_count,
            definition=(
                "Fine-support coarse-GT parents matched to predicted parents that "
                "completed active inspection."
            ),
        ),
        _stage(
            "reachable_contract_viewpoints",
            "Reached contract-passing viewpoints",
            reached_count,
            "support_parents",
            inspection_state_path,
            definition=(
                "Unique online targets with an arrival-bound active capture and a "
                "passed support-view contract."
            ),
        ),
        _stage(
            "successful_fine_inspections",
            "Successful fine inspections",
            successful_count,
            "support_parents",
            inspection_state_path,
            denominator=reached_count,
            definition=(
                "Unique targets completed with parent verification and explicit "
                "VLM execution evidence."
            ),
        ),
        _stage(
            "fine_predictions",
            "Final fine predictions",
            predicted_count,
            "fine_objects",
            metrics_path,
            definition="Predicted fine nodes inside the finalized evaluation scope.",
        ),
        _stage(
            "fine_true_positives",
            "Matched fine true positives",
            true_positive_count,
            "fine_objects",
            metrics_path,
            denominator=predicted_count,
            definition="Class- and coarse-parent-constrained fine-node matches.",
        ),
    ]

    warnings: list[str] = [
        (
            "Stage units change from fine objects to support parents and back; "
            "adjacent counts across a unit boundary are not a retention rate."
        ),
        (
            "Render-level fine-object visibility/occlusion is unavailable from "
            "static placement AABBs. A reliable pre-run check requires rendered "
            "instance masks (or an equivalent per-object visibility artifact) "
            "from candidate reachable viewpoints."
        ),
    ]
    if resolved_schedule is None or schedule is None:
        warnings.append("The configured fine-object schedule could not be resolved.")
    elif not schedule_frozen:
        warnings.append(
            "The schedule was read outside the episode directory; its current "
            "contents are not proof of the exact schedule used by this episode."
        )
    if invalid_placements:
        warnings.append(
            f"{len(invalid_placements)} placement(s) were not explicitly valid."
        )
    if configured_names and configured_in_fine_gt != configured_names:
        warnings.append(
            f"{len(configured_names - configured_in_fine_gt)} configured object(s) "
            "do not appear in fine GT."
        )
    missing_artifacts = [
        stage["key"] for stage in stages if not stage["available"]
    ]
    if missing_artifacts:
        warnings.append(
            "Unavailable stages: " + ", ".join(missing_artifacts) + "."
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "episode_dir": str(episode_dir),
        "episode_id": manifest.get("episode_id") or episode_dir.name,
        "scene": manifest.get("scene"),
        "seed": manifest.get("seed"),
        "artifact_completeness": (
            "complete" if not missing_artifacts else "partial"
        ),
        "schedule_provenance": {
            "path": str(resolved_schedule) if resolved_schedule else None,
            "source": schedule_source,
            "frozen_inside_episode": schedule_frozen,
        },
        "stages": stages,
        "placement_audit": {
            "configured_object_ids": [object_id for object_id, _ in configured_items],
            "manifest_placement_count": len(placement_items) if placement else None,
            "all_placements_valid_claim": (
                placement.get("all_placements_valid") if placement else None
            ),
            "invalid_placements": invalid_placements,
            "configured_names_in_fine_gt_count": len(configured_in_fine_gt),
            "valid_placement_names_in_fine_gt_count": len(valid_in_fine_gt),
            "native_fine_gt_count": len(native_fine_ids) if configured_names else None,
        },
        "inspection_evidence": {
            "record_count": len(records) if inspection_state is not None else None,
            "reached_target_ids": sorted(reached_target_ids),
            "successful_target_ids": sorted(successful_target_ids),
            "confirmed_fine_support_ground_truth_parent_ids": sorted(
                confirmed_relevant_parent_ids
            ),
        },
        "per_parent": per_parent,
        "visibility_preflight": {
            "aabb_placement_proxy_available": placement is not None,
            "rendered_object_visibility_available": False,
            "navigation_reachability_is_post_run_evidence": True,
            "required_future_artifact": (
                "For every configured fine object and candidate inspection pose: "
                "instance ID, projected pixel count/ratio, depth-consistent visible "
                "pixel count/ratio, occlusion ratio, and navigation reachability."
            ),
        },
        "warnings": warnings,
    }


def render_markdown(audit: dict[str, Any]) -> str:
    lines = [
        f"# Fine-inspection funnel: {audit['episode_id']}",
        "",
        "| Stage | Count | Unit | Denominator | Rate |",
        "|---|---:|---|---:|---:|",
    ]
    for stage in audit["stages"]:
        count = stage["count"] if stage["count"] is not None else "—"
        denominator = (
            stage["denominator"] if stage["denominator"] is not None else "—"
        )
        rate = f"{stage['rate']:.3f}" if stage["rate"] is not None else "—"
        lines.append(
            f"| {stage['label']} | {count} | {stage['unit']} | "
            f"{denominator} | {rate} |"
        )
    lines.extend(["", "## Evidence boundary", ""])
    lines.append(
        "- Static placement validation is an AABB geometry proxy; it does not "
        "establish rendered fine-object visibility."
    )
    lines.append(
        "- Reached viewpoints and successful inspections are post-run evidence "
        "from arrival-bound active captures."
    )
    lines.extend(["", "## Warnings", ""])
    lines.extend(f"- {warning}" for warning in audit.get("warnings", []))
    return "\n".join(lines) + "\n"


def _write(path: Path, text: str) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_dir", type=Path)
    parser.add_argument("--schedule", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-markdown", type=Path, default=None)
    parser.add_argument(
        "--fail-on-invalid-placement",
        action="store_true",
        help="Return exit code 2 when any placement is not explicitly valid.",
    )
    args = parser.parse_args()

    audit = build_funnel_audit(args.episode_dir, schedule_path=args.schedule)
    markdown = render_markdown(audit)
    print(markdown, end="")
    if args.output_json is not None:
        _write(
            args.output_json,
            json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        )
    if args.output_markdown is not None:
        _write(args.output_markdown, markdown)
    if (
        args.fail_on_invalid_placement
        and audit["placement_audit"]["invalid_placements"]
    ):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
