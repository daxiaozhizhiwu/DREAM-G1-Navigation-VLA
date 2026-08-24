#!/usr/bin/env python3
"""Aggregate paper baseline outputs without mixing incompatible protocols."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.expanduser().read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def static_row(method: str, path: Path, *, fidelity: str, note: str = "") -> dict[str, Any]:
    metrics = read_json(path)
    detection = metrics.get("node_detection") or {}
    center = metrics.get("center_error_m") or {}
    return {
        "protocol": "shared_posed_rgbd_static_replay",
        "method": method,
        "fidelity": fidelity,
        "precision": detection.get("precision"),
        "recall": detection.get("recall"),
        "f1": detection.get("f1"),
        "center_error_mean_m": center.get("mean"),
        "center_error_median_m": center.get("median"),
        "count_mae": metrics.get("count_mae"),
        "source": str(path.expanduser().resolve()),
        "note": note,
    }


def active_row(method: str, episode: Path, *, fidelity: str, note: str = "") -> dict[str, Any]:
    episode = episode.expanduser().resolve()
    metrics_path = episode / "06_evaluation" / "scene_graph_metrics.json"
    summary_path = episode / "02_mapping" / "run_summary.json"
    metrics = read_json(metrics_path)
    summary = read_json(summary_path)
    detection = metrics.get("node_detection") or {}
    center = metrics.get("center_error_m") or {}
    goal_count = 0
    previous_goal: tuple[float, ...] | None = None
    for frame in summary.get("frame_logs") or summary.get("frames") or []:
        command = (frame or {}).get("navigation_command") or {}
        raw_goal = command.get("goal_xyt")
        if not isinstance(raw_goal, list) or len(raw_goal) < 2:
            continue
        goal = tuple(round(float(value), 4) for value in raw_goal[:3])
        if goal != previous_goal:
            goal_count += 1
            previous_goal = goal
    return {
        "protocol": "fresh_active_rollout",
        "method": method,
        "fidelity": fidelity,
        "precision": detection.get("precision"),
        "recall": detection.get("recall"),
        "f1": detection.get("f1"),
        "center_error_mean_m": center.get("mean"),
        "center_error_median_m": center.get("median"),
        "processed_frames": summary.get("processed_frames"),
        "path_length_m": summary.get("path_length_m"),
        "navigation_goals": summary.get("navigation_goals"),
        "navigation_goal_recommendation_changes": goal_count,
        "vlm_calls": summary.get("vlfm_call_count", summary.get("vlm_calls")),
        "source": str(episode),
        "note": note,
    }


def dynamic_rows(path: Path) -> list[dict[str, Any]]:
    payload = read_json(path)
    rows: list[dict[str, Any]] = []
    for method, item in sorted((payload.get("methods") or {}).items()):
        rows.append(
            {
                "protocol": "shared_dynamic_observation_stream",
                "method": method,
                "fidelity": item.get("fidelity"),
                "idf1": item.get("idf1"),
                "presence_f1": item.get("presence_f1"),
                "id_switches": item.get("id_switches"),
                "source": str(path.expanduser().resolve()),
                "note": "Mechanism-level ablation; not an official end-to-end baseline run.",
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conceptgraphs-metrics", type=Path)
    parser.add_argument("--dynamem-metrics", type=Path)
    parser.add_argument("--vlfm-episode", type=Path)
    parser.add_argument("--dynamic-summary", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    rows: list[dict[str, Any]] = []
    if args.conceptgraphs_metrics:
        rows.append(static_row("ConceptGraphs", args.conceptgraphs_metrics, fidelity="official"))
    if args.dynamem_metrics:
        rows.append(
            static_row(
                "DynaMem",
                args.dynamem_metrics,
                fidelity="official",
                note="Official query localization reports one best location per class; it is not instance enumeration.",
            )
        )
    if args.vlfm_episode:
        rows.append(
            active_row(
                "VLFM",
                args.vlfm_episode,
                fidelity="adapted_official_backend",
                note="Official BLIP2-ITM and VLFM frontier scoring semantics with the shared simulator navigator.",
            )
        )
    if args.dynamic_summary:
        rows.extend(dynamic_rows(args.dynamic_summary))
    if not rows:
        raise ValueError("at least one result source is required")

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["protocol"]), []).append(row)
    payload = {
        "schema_version": "pbd-ag/paper-baseline-summary/v1",
        "comparability_warning": (
            "Compare methods only within the same protocol. Static replay, fresh active rollout, "
            "and shared dynamic-stream ablations answer different questions."
        ),
        "protocols": grouped,
    }
    json_path = output / "paper_baseline_summary.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fieldnames = sorted({key for row in rows for key in row})
    csv_path = output / "paper_baseline_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"json": str(json_path), "csv": str(csv_path), "rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
