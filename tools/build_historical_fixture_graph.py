#!/usr/bin/env python3
"""Build a GT-free fixture graph from an episode's complete online history.

The live graph is intentionally optimized for navigation and therefore may
drop a static track after late negative observations or keep a weak track that
was pinned early.  Paper finalization needs a deterministic, episode-level
view instead:

* keep current tracks with at least ``min_positive_updates`` updates;
* recover absent static tracks that were persistent and repeatedly updated;
* also recover tracks that were confirmed more than once and repeatedly seen;
* use the highest-point historical observation as the representative geometry.

No ground-truth files are read.  Duplicate instances are still handled by the
normal online/batch reconciliation stage after this graph is produced.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mapping-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--min-positive-updates", type=int, default=3)
    parser.add_argument("--recover-persistent-min-updates", type=int, default=3)
    parser.add_argument("--recover-confirm-count", type=int, default=2)
    parser.add_argument("--recover-confirmed-min-updates", type=int, default=4)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def main() -> None:
    args = parse_args()
    mapping_dir = args.mapping_dir.expanduser().resolve()
    output = args.output.expanduser().resolve()
    latest_path = mapping_dir / "fixture_scene_graph_latest.json"
    events_path = mapping_dir / "online_memory_events.jsonl"
    latest = load_json(latest_path)

    event_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for raw_line in events_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        event = json.loads(raw_line)
        track_id = str(event.get("track_id") or "")
        event_name = str(event.get("event") or "")
        if track_id and event_name:
            event_counts[track_id][event_name] += 1

    observations: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for graph_path in sorted(mapping_dir.glob("fixture_scene_graph_frame_*.json")):
        graph = load_json(graph_path)
        frame = int(graph.get("frame") or 0)
        for track_id, node in (graph.get("nodes") or {}).items():
            if track_id == str(graph.get("root_id") or "floor_0"):
                continue
            if isinstance(node, dict):
                observations[str(track_id)].append((frame, node))

    latest_nodes = latest.get("nodes") or {}
    root_id = str(latest.get("root_id") or "floor_0")
    current_ids = {str(node_id) for node_id in latest_nodes if str(node_id) != root_id}
    selected_ids: set[str] = set()
    decisions: dict[str, dict[str, Any]] = {}
    all_track_ids = sorted(set(observations) | current_ids)
    for track_id in all_track_ids:
        counts = event_counts.get(track_id, Counter())
        updates = int(counts.get("update", 0))
        persistent = int(counts.get("pin", 0)) > 0
        confirm_count = int(counts.get("confirm", 0))
        vlm_confirmed = int(counts.get("vlm_confirm", 0)) > 0
        current = track_id in current_ids
        keep_current = current and (
            updates >= int(args.min_positive_updates) or vlm_confirmed
        )
        recover_persistent = (
            not current
            and persistent
            and updates >= int(args.recover_persistent_min_updates)
        )
        recover_reconfirmed = (
            not current
            and confirm_count >= int(args.recover_confirm_count)
            and updates >= int(args.recover_confirmed_min_updates)
        )
        keep = keep_current or recover_persistent or recover_reconfirmed
        if keep:
            selected_ids.add(track_id)
        decisions[track_id] = {
            "current": current,
            "selected": keep,
            "selection_basis": (
                "current_supported"
                if keep_current
                else "historical_persistent"
                if recover_persistent
                else "historical_reconfirmed"
                if recover_reconfirmed
                else "insufficient_positive_support"
            ),
            "event_counts": dict(sorted(counts.items())),
        }

    output_nodes: dict[str, dict[str, Any]] = {}
    root_node = copy.deepcopy(latest_nodes.get(root_id) or {
        "node_id": root_id,
        "object_id": root_id,
        "class_name": "floor",
        "parent_id": None,
        "parent_relation": None,
        "source": "canonical_root",
    })
    root_node["children"] = sorted(selected_ids)
    output_nodes[root_id] = root_node

    geometry_sources: dict[str, dict[str, Any]] = {}
    for track_id in sorted(selected_ids):
        candidates = observations.get(track_id) or []
        if not candidates:
            node = copy.deepcopy(latest_nodes[track_id])
            representative_frame = int(latest.get("frame") or 0)
        else:
            representative_frame, representative = max(
                candidates,
                key=lambda item: (
                    int(item[1].get("num_points") or 0),
                    len(item[1].get("source_obs_ids") or []),
                    item[0],
                ),
            )
            node = copy.deepcopy(representative)
        node["node_id"] = track_id
        node["object_id"] = track_id
        node["parent_id"] = root_id
        node["parent_relation"] = "on"
        node["children"] = list(node.get("children") or [])
        output_nodes[track_id] = node
        geometry_sources[track_id] = {
            "representative_frame": representative_frame,
            "num_points": int(node.get("num_points") or 0),
            "source_observation_count": len(node.get("source_obs_ids") or []),
        }

    output_graph = copy.deepcopy(latest)
    output_graph["schema_version"] = "dream/historical_fixture_scene_graph/v1"
    output_graph["graph_id"] = f"{latest.get('graph_id', 'fixture_graph')}_historical_finalized"
    output_graph["nodes"] = output_nodes
    output_graph["edges"] = [
        {
            "source": root_id,
            "target": track_id,
            "relation": "on",
            "confidence": 1.0,
        }
        for track_id in sorted(selected_ids)
    ]
    output_graph["historical_finalization"] = {
        "ground_truth_used": False,
        "policy": {
            "min_positive_updates": int(args.min_positive_updates),
            "recover_persistent_min_updates": int(args.recover_persistent_min_updates),
            "recover_confirm_count": int(args.recover_confirm_count),
            "recover_confirmed_min_updates": int(args.recover_confirmed_min_updates),
            "representative_geometry": "max_num_points_then_observation_count_then_frame",
        },
        "latest_graph": str(latest_path),
        "event_log": str(events_path),
        "selected_track_ids": sorted(selected_ids),
        "recovered_track_ids": sorted(selected_ids - current_ids),
        "dropped_current_track_ids": sorted(current_ids - selected_ids),
        "decisions": decisions,
        "geometry_sources": geometry_sources,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(output_graph, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output)
    summary = output_graph["historical_finalization"]
    print(
        json.dumps(
            {
                "selected": len(selected_ids),
                "recovered": summary["recovered_track_ids"],
                "dropped_current": summary["dropped_current_track_ids"],
                "output": str(output),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
