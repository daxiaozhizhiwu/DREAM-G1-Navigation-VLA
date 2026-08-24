#!/usr/bin/env python3
"""Run the selected nine-run strict shared-proposal fixture replay.

The three compared methods consume the exact same serialized fixture-proposal
stream.  PBD-AG is recomputed from that stream with the production coarse
association functions.  Its full variant also consumes the coarse-stage
verification records frozen during the original rollout; these records contain
no evaluation labels and trigger no new model calls.  A sensor-only PBD-AG
variant removes those records while keeping every other gate unchanged.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Iterable

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
TOOLS = REPO_ROOT / "tools"
for search_path in (SRC, TOOLS):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

from dream.paper_baselines.evaluation import evaluate_prediction  # noqa: E402
from dream.paper_baselines.memory import run_memory_baseline  # noqa: E402
from dream.scene_graph.online_fixture_verifier import (  # noqa: E402
    OnlineFixtureVerificationConfig,
    _sensor_consensus_state,
    authoritative_online_fixture_candidates,
)
from live_simulated_dream_mapping import (  # noqa: E402
    associate_fixture_tracks,
    online_fixture_graph,
)


DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiment_matrices"
    / "aaai27_strict_symmetric_replay_20260730_v1"
)

METHODS = (
    "pbd_ag_strict",
    "pbd_ag_sensor_only",
    "dynamem",
    "conceptgraphs",
    "pbd_ag_native_reference",
)

STRICT_TABLE_METHODS = (
    "pbd_ag_strict",
    "dynamem",
    "conceptgraphs",
)

DISPLAY_NAMES = {
    "pbd_ag_strict": "PBD-AG strict replay",
    "pbd_ag_sensor_only": "PBD-AG sensor-only",
    "dynamem": "DynaMem-adapted",
    "conceptgraphs": "ConceptGraphs-adapted",
    "pbd_ag_native_reference": "PBD-AG native reference",
}

METRICS = ("precision", "recall", "f1", "center_error_m", "count_mae")


def episode_path(scene: str, episode: str) -> Path:
    return REPO_ROOT / "simulated experiments" / scene / episode


SELECTED_RUNS: tuple[dict[str, Any], ...] = (
    *(
        {
            "scene": "gates_bedroom",
            "scene_label": "Gates",
            "seed": seed,
            "run_id": f"gates_bedroom_seed{seed:03d}",
            "episode": episode_path(
                "gates_bedroom",
                (
                    f"gates_bedroom_ours_seed{seed:03d}_aaai27_"
                    "frozen_v11_600cap_full_vlm"
                ),
            ),
        }
        for seed in (7, 17, 27)
    ),
    {
        "scene": "hotel_suite_large",
        "scene_label": "Hotel",
        "seed": 7,
        "run_id": "hotel_suite_seed007",
        "episode": episode_path(
            "hotel_suite_large",
            "hotel_suite_large_ours_seed007_aaai27_frozen_v11_600cap_full_vlm",
        ),
    },
    {
        "scene": "hotel_suite_large",
        "scene_label": "Hotel",
        "seed": 17,
        "run_id": "hotel_suite_seed017",
        "episode": episode_path(
            "hotel_suite_large",
            "hotel_suite_large_ours_seed017_aaai27_v11_600cap_full_vlm_rerun01",
        ),
    },
    {
        "scene": "hotel_suite_large",
        "scene_label": "Hotel",
        "seed": 27,
        "run_id": "hotel_suite_seed027",
        "episode": episode_path(
            "hotel_suite_large",
            "hotel_suite_large_ours_seed027_aaai27_frozen_v11_600cap_full_vlm",
        ),
    },
    *(
        {
            "scene": "Benevolence_1_int",
            "scene_label": "Benevolence",
            "seed": seed,
            "run_id": f"benevolence_seed{seed:03d}",
            "episode": episode_path(
                "Benevolence_1_int",
                (
                    f"Benevolence_1_int_ours_seed{seed:03d}_aaai27_"
                    "scene_frozen_v12_600cap_full_vlm"
                ),
            ),
        }
        for seed in (7, 17, 27)
    ),
)


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_names(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def parse_number_map(value: Any) -> dict[str, float]:
    result: dict[str, float] = {}
    for item in split_names(value):
        if "=" not in item:
            continue
        key, raw = item.split("=", 1)
        result[key.strip()] = float(raw)
    return result


def verification_signature(state: dict[str, Any]) -> str:
    return "|".join(
        (
            str(state.get("status") or ""),
            str(state.get("verified_class_name") or ""),
            str(state.get("attempt_count") or 0),
            str(state.get("positive_view_count") or 0),
            str(state.get("negative_view_count") or 0),
        )
    )


def public_verification_state(state: dict[str, Any]) -> dict[str, Any]:
    """Remove machine-local debug paths while retaining verification evidence."""

    def sanitize(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: sanitize(item)
                for key, item in value.items()
                if key not in {
                    "debug_full_image_path",
                    "debug_crop_image_path",
                }
            }
        if isinstance(value, list):
            return [sanitize(item) for item in value]
        return copy.deepcopy(value)

    result = sanitize(state)
    if not isinstance(result, dict):
        raise TypeError("verification state must remain a JSON object")
    return result


def serialize_shared_stream(
    episode: Path,
    destination: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Serialize proposals and cached coarse-verification events once."""

    batches: list[dict[str, Any]] = []
    previous_verification: dict[str, str] = {}
    proposal_count = 0
    verification_event_count = 0
    source_files = sorted(
        (episode / "02_mapping").glob("fixture_candidates_frame_*.json")
    )
    if not source_files:
        raise FileNotFoundError(f"no fixture candidate snapshots: {episode}")

    for source_path in source_files:
        payload = read_json(source_path)
        frame_count = int(source_path.stem.rsplit("_", 1)[1])
        observations: list[dict[str, Any]] = []
        for index, source in enumerate(payload.get("observed_candidates") or []):
            observation = copy.deepcopy(source)
            observation.update(
                {
                    "source_node_id": (
                        f"frame_{frame_count:06d}_proposal_{index:04d}"
                    ),
                    "parent_id": "floor_0",
                    "parent_relation": "on",
                }
            )
            observations.append(observation)

        verification_events: list[dict[str, Any]] = []
        for candidate in payload.get("authoritative_candidates") or []:
            object_id = str(candidate.get("object_id") or "")
            state = candidate.get("online_vlm_verification")
            if not object_id or not isinstance(state, dict):
                continue
            signature = verification_signature(state)
            if not signature or previous_verification.get(object_id) == signature:
                continue
            previous_verification[object_id] = signature
            verification_events.append(
                {
                    "object_id": object_id,
                    "state": public_verification_state(state),
                    "ground_truth_used": False,
                }
            )

        batch = {
            "frame": frame_count,
            "source_frame": int(payload.get("frame", frame_count - 1)),
            "observations": observations,
            "coarse_verification_events": verification_events,
            "ground_truth_used": False,
        }
        batches.append(batch)
        proposal_count += len(observations)
        verification_event_count += len(verification_events)

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        "".join(
            json.dumps(batch, ensure_ascii=False, sort_keys=True) + "\n"
            for batch in batches
        ),
        encoding="utf-8",
    )
    stats = {
        "schema_version": "pbd-ag/strict-shared-proposal-stream/v1",
        "batches": len(batches),
        "proposals": proposal_count,
        "coarse_verification_events": verification_event_count,
        "fixture_observations_sha256": sha256(destination),
        "ground_truth_used": False,
        "new_model_calls": 0,
    }
    return batches, stats


def replay_pbd(
    batches: list[dict[str, Any]],
    *,
    exploration: dict[str, Any],
    fixture_classes: list[str],
    sensor_only: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Recompute the PBD coarse front end from the common proposal stream."""

    tracks: list[dict[str, Any]] = []
    aliases: dict[str, str] = {}
    alias_audit: list[dict[str, Any]] = []
    split_prior_classes = {
        class_name
        for class_name, maximum_span in parse_number_map(
            exploration.get("fixture_class_split_max_horizontal_span_m")
        ).items()
        if float(maximum_span) > 0.0
    }
    revisit_classes = set(
        split_names(exploration.get("fixture_revisit_merge_classes"))
    )
    association_distance = float(
        exploration.get("fixture_association_distance_m", 0.8)
    )

    for batch in batches:
        frame = int(batch["frame"])
        associate_fixture_tracks(
            copy.deepcopy(batch["observations"]),
            tracks,
            association_distance,
            frame_count=frame,
            center_update_alpha=0.35,
            single_candidate_per_track_classes=split_prior_classes,
            aliases=aliases,
            alias_audit=alias_audit,
            revisit_merge_classes=revisit_classes,
            revisit_merge_min_birth_gap_frames=int(
                exploration.get(
                    "fixture_revisit_merge_min_birth_gap_frames",
                    60,
                )
            ),
            revisit_merge_max_center_distance_m=float(
                exploration.get(
                    "fixture_revisit_merge_max_center_distance_m",
                    0.85,
                )
            ),
            revisit_merge_min_iou_3d=float(
                exploration.get("fixture_revisit_merge_min_iou_3d", 0.25)
            ),
            revisit_merge_min_footprint_overlap=float(
                exploration.get(
                    "fixture_revisit_merge_min_footprint_overlap",
                    0.65,
                )
            ),
            revisit_merge_min_source_jaccard=float(
                exploration.get(
                    "fixture_revisit_merge_min_source_jaccard",
                    0.25,
                )
            ),
            revisit_merge_max_history_distance_m=float(
                exploration.get(
                    "fixture_revisit_merge_max_history_distance_m",
                    0.45,
                )
            ),
        )
        if not sensor_only:
            by_id = {
                str(track.get("object_id") or ""): track for track in tracks
            }
            for event in batch.get("coarse_verification_events") or []:
                track = by_id.get(str(event.get("object_id") or ""))
                state = event.get("state")
                if track is not None and isinstance(state, dict):
                    track["online_vlm_verification"] = copy.deepcopy(state)

    minimum_confirmations = int(
        exploration.get("fixture_min_confirmations", 3)
    )
    final_frame = int(batches[-1]["frame"]) if batches else -1
    if sensor_only:
        verification_config = OnlineFixtureVerificationConfig(
            enabled=True,
            classification_labels=tuple(fixture_classes),
            authoritative_labels=tuple(fixture_classes),
            selective=True,
            direct_accept_min_confirmations=int(
                exploration.get(
                    "online_fixture_vlm_direct_min_confirmations",
                    minimum_confirmations,
                )
            ),
            direct_accept_min_confidence=float(
                exploration.get(
                    "online_fixture_vlm_direct_min_confidence",
                    0.12,
                )
            ),
            direct_accept_min_score_margin=float(
                exploration.get(
                    "online_fixture_vlm_direct_min_score_margin",
                    0.015,
                )
            ),
            max_calls_per_check=0,
            max_total_attempts_per_track=0,
        )
        for track in tracks:
            state = _sensor_consensus_state(
                track,
                config=verification_config,
                min_confirmations=minimum_confirmations,
                frame_count=final_frame,
            )
            if state is not None:
                track["online_vlm_verification"] = state

    mature_tracks = [
        track
        for track in tracks
        if int(track.get("seen_checks", 0)) >= minimum_confirmations
    ]
    authoritative = authoritative_online_fixture_candidates(
        mature_tracks,
        verification_enabled=True,
    )
    graph = online_fixture_graph(authoritative, final_frame)
    manifest = {
        "schema_version": "pbd-ag/strict-pbd-replay/v1",
        "method": (
            "pbd_ag_sensor_only" if sensor_only else "pbd_ag_strict"
        ),
        "backend": (
            "production coarse association and authoritative fixture gate"
        ),
        "proposal_stream_shared": True,
        "cached_coarse_verification_used": not sensor_only,
        "new_model_calls": 0,
        "ground_truth_used": False,
        "association_distance_m": association_distance,
        "center_update_alpha": 0.35,
        "minimum_confirmations": minimum_confirmations,
        "input_batches": len(batches),
        "input_proposals": sum(
            len(batch.get("observations") or []) for batch in batches
        ),
        "tracks_before_publication": len(tracks),
        "mature_tracks": len(mature_tracks),
        "published_tracks": len(authoritative),
        "track_aliases": dict(sorted(aliases.items())),
        "track_alias_event_count": len(alias_audit),
    }
    return graph, manifest


def metric_row(
    *,
    selected: dict[str, Any],
    method: str,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    detection = metrics["node_detection"]
    return {
        "scene": selected["scene"],
        "scene_label": selected["scene_label"],
        "seed": int(selected["seed"]),
        "run_id": selected["run_id"],
        "method": method,
        "display_name": DISPLAY_NAMES[method],
        "precision": float(detection["precision"]),
        "recall": float(detection["recall"]),
        "f1": float(detection["f1"]),
        "center_error_m": float(metrics["center_error_m"]["mean"]),
        "count_mae": float(metrics["count_mae"]),
        "true_positive": int(detection["true_positive"]),
        "predicted": int(detection["predicted"]),
        "expected": int(detection["expected"]),
    }


def aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["method"])].append(row)
    aggregate: list[dict[str, Any]] = []
    for method in METHODS:
        method_rows = grouped[method]
        if len(method_rows) != 9:
            raise ValueError(f"{method}: expected 9 runs, got {len(method_rows)}")
        item: dict[str, Any] = {
            "method": method,
            "display_name": DISPLAY_NAMES[method],
            "runs": len(method_rows),
        }
        for metric in METRICS:
            values = [float(row[metric]) for row in method_rows]
            item[f"{metric}_mean"] = mean(values)
            item[f"{metric}_std"] = stdev(values)
        aggregate.append(item)
    return aggregate


def by_scene_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["scene_label"]), str(row["method"]))].append(
            float(row["f1"])
        )
    output: list[dict[str, Any]] = []
    for scene in ("Gates", "Hotel", "Benevolence"):
        for method in METHODS:
            values = grouped[(scene, method)]
            output.append(
                {
                    "scene": scene,
                    "method": method,
                    "display_name": DISPLAY_NAMES[method],
                    "runs": len(values),
                    "f1_mean": mean(values),
                    "f1_std": stdev(values),
                }
            )
    return output


def paired_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_run_method = {
        (str(row["run_id"]), str(row["method"])): row for row in rows
    }
    output: list[dict[str, Any]] = []
    for pbd_method in ("pbd_ag_strict", "pbd_ag_sensor_only"):
        for control in ("dynamem", "conceptgraphs"):
            differences: list[float] = []
            for selected in SELECTED_RUNS:
                run_id = str(selected["run_id"])
                differences.append(
                    float(by_run_method[(run_id, pbd_method)]["f1"])
                    - float(by_run_method[(run_id, control)]["f1"])
                )
            tolerance = 1e-12
            output.append(
                {
                    "method": pbd_method,
                    "control": control,
                    "runs": len(differences),
                    "mean_paired_f1_difference": mean(differences),
                    "wins": sum(value > tolerance for value in differences),
                    "ties": sum(abs(value) <= tolerance for value in differences),
                    "losses": sum(value < -tolerance for value in differences),
                }
            )
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tex_value(value: float, deviation: float) -> str:
    return (
        f"{value:.3f}".lstrip("0")
        + r"$\pm$"
        + f"{deviation:.3f}".lstrip("0")
    )


def write_latex(path: Path, aggregate: list[dict[str, Any]]) -> None:
    by_method = {str(item["method"]): item for item in aggregate}
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{\textbf{Strict shared-proposal replay.} All methods consume "
        r"the same serialized proposal stream and are evaluated over the same "
        r"frozen coarse-fixture classes. Values are mean$\pm$sample standard "
        r"deviation over nine runs.}",
        r"\label{tab:strict_symmetric_replay}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Method & P$\uparrow$ & R$\uparrow$ & F1$\uparrow$\\",
        r"\midrule",
    ]
    for method in STRICT_TABLE_METHODS:
        item = by_method[method]
        display = DISPLAY_NAMES[method]
        if method == "pbd_ag_strict":
            display = rf"\textbf{{{display}}}"
        lines.append(
            "{} & {} & {} & {}\\\\".format(
                display,
                tex_value(
                    float(item["precision_mean"]),
                    float(item["precision_std"]),
                ),
                tex_value(
                    float(item["recall_mean"]),
                    float(item["recall_std"]),
                ),
                tex_value(float(item["f1_mean"]), float(item["f1_std"])),
            )
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def output_hashes(root: Path, *, exclude: Iterable[Path] = ()) -> dict[str, str]:
    excluded = {path.resolve() for path in exclude}
    return {
        str(path.relative_to(root)): sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.resolve() not in excluded
    }


def run_selected(output_dir: Path) -> dict[str, Any]:
    output = output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    agreement_rows: list[dict[str, Any]] = []
    public_inputs: list[dict[str, Any]] = []

    for selected in SELECTED_RUNS:
        episode = Path(selected["episode"]).resolve()
        run_dir = output / "runs" / str(selected["run_id"])
        stream_path = run_dir / "protocol" / "fixture_observations.jsonl"
        batches, stream_stats = serialize_shared_stream(episode, stream_path)
        config_path = episode / "config_snapshot.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError(f"invalid configuration: {config_path}")
        exploration = dict(config.get("exploration") or {})
        taxonomy = dict(config.get("taxonomy") or {})
        fixture_classes = split_names(taxonomy.get("fixture_classes"))
        if not fixture_classes:
            raise ValueError(f"no fixture classes: {config_path}")
        ground_truth_path = episode / "04_ground_truth" / "scene_graph_gt.json"
        ground_truth = read_json(ground_truth_path)

        method_payloads: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        for sensor_only in (False, True):
            graph, manifest = replay_pbd(
                batches,
                exploration=exploration,
                fixture_classes=fixture_classes,
                sensor_only=sensor_only,
            )
            method = (
                "pbd_ag_sensor_only" if sensor_only else "pbd_ag_strict"
            )
            method_payloads[method] = (graph, manifest)

        association_distance = float(
            exploration.get("fixture_association_distance_m", 0.8)
        )
        for method in ("dynamem", "conceptgraphs"):
            graph, manifest = run_memory_baseline(
                method,
                stream_path,
                association_distance_m=association_distance,
            )
            manifest.update(
                {
                    "schema_version": "pbd-ag/strict-control-replay/v1",
                    "proposal_stream_shared": True,
                    "cached_coarse_verification_used": False,
                    "new_model_calls": 0,
                    "ground_truth_used": False,
                }
            )
            method_payloads[method] = (graph, manifest)

        native_graph = read_json(episode / "03_scene_graph" / "scene_graph.json")
        method_payloads["pbd_ag_native_reference"] = (
            native_graph,
            {
                "schema_version": "pbd-ag/native-reference/v1",
                "method": "pbd_ag_native_reference",
                "role": "agreement and geometry-reference check",
                "ground_truth_used": False,
            },
        )

        run_summary: dict[str, Any] = {
            "schema_version": "pbd-ag/strict-symmetric-run/v1",
            "run_id": selected["run_id"],
            "scene": selected["scene"],
            "scene_label": selected["scene_label"],
            "seed": int(selected["seed"]),
            "evaluated_fixture_classes": fixture_classes,
            "max_center_distance_m": 1.0,
            "shared_stream": stream_stats,
            "methods": {},
            "ground_truth_used_by_methods": False,
        }
        for method in METHODS:
            graph, manifest = method_payloads[method]
            method_dir = run_dir / method
            prediction_path = method_dir / "scene_graph_prediction.json"
            metrics_path = method_dir / "metrics.json"
            manifest_path = method_dir / "run_manifest.json"
            metrics = evaluate_prediction(
                graph,
                ground_truth,
                classes=fixture_classes,
                max_center_distance_m=1.0,
            )
            atomic_json(prediction_path, graph)
            atomic_json(metrics_path, metrics)
            manifest.update(
                {
                    "run_id": selected["run_id"],
                    "scene": selected["scene"],
                    "seed": int(selected["seed"]),
                    "input_stream": "../protocol/fixture_observations.jsonl",
                    "input_stream_sha256": stream_stats[
                        "fixture_observations_sha256"
                    ],
                    "evaluated_fixture_classes": fixture_classes,
                    "max_center_distance_m": 1.0,
                }
            )
            atomic_json(manifest_path, manifest)
            row = metric_row(
                selected=selected,
                method=method,
                metrics=metrics,
            )
            rows.append(row)
            run_summary["methods"][method] = row

        strict_graph = method_payloads["pbd_ag_strict"][0]
        agreement = evaluate_prediction(
            strict_graph,
            native_graph,
            classes=fixture_classes,
            max_center_distance_m=1.0,
        )
        agreement_detection = agreement["node_detection"]
        agreement_rows.append(
            {
                "scene": selected["scene"],
                "scene_label": selected["scene_label"],
                "seed": int(selected["seed"]),
                "run_id": selected["run_id"],
                "precision": float(agreement_detection["precision"]),
                "recall": float(agreement_detection["recall"]),
                "f1": float(agreement_detection["f1"]),
                "center_error_m": float(
                    agreement["center_error_m"]["mean"]
                ),
                "true_positive": int(agreement_detection["true_positive"]),
                "strict_replay_nodes": int(
                    agreement_detection["predicted"]
                ),
                "native_reference_nodes": int(
                    agreement_detection["expected"]
                ),
            }
        )
        atomic_json(run_dir / "run_summary.json", run_summary)
        public_inputs.append(
            {
                "run_id": selected["run_id"],
                "scene": selected["scene"],
                "seed": int(selected["seed"]),
                "config_snapshot_sha256": sha256(config_path),
                "ground_truth_sha256": sha256(ground_truth_path),
                "fixture_observations_sha256": stream_stats[
                    "fixture_observations_sha256"
                ],
                "proposal_batches": stream_stats["batches"],
                "proposal_count": stream_stats["proposals"],
                "coarse_verification_event_count": stream_stats[
                    "coarse_verification_events"
                ],
            }
        )

    aggregate = aggregate_rows(rows)
    scenes = by_scene_rows(rows)
    paired = paired_rows(rows)
    summary_dir = output / "summary"
    write_csv(summary_dir / "strict_replay_per_run.csv", rows)
    write_csv(summary_dir / "strict_replay_aggregate.csv", aggregate)
    write_csv(summary_dir / "strict_replay_by_scene.csv", scenes)
    write_csv(summary_dir / "strict_replay_paired.csv", paired)
    write_csv(summary_dir / "native_replay_agreement.csv", agreement_rows)
    write_latex(summary_dir / "strict_replay_table.tex", aggregate)

    agreement_f1 = [float(row["f1"]) for row in agreement_rows]
    summary_payload = {
        "schema_version": "pbd-ag/strict-symmetric-replay-summary/v1",
        "runs": 9,
        "scenes": 3,
        "seeds": [7, 17, 27],
        "strict_comparison_methods": list(STRICT_TABLE_METHODS),
        "aggregate": aggregate,
        "paired": paired,
        "native_replay_agreement": {
            "f1_mean": mean(agreement_f1),
            "f1_std": stdev(agreement_f1),
            "per_run": agreement_rows,
        },
        "protocol": {
            "exact_same_serialized_proposal_stream": True,
            "same_evaluated_fixture_classes": True,
            "same_ground_truth_and_evaluator": True,
            "ground_truth_used_by_methods": False,
            "pbd_cached_coarse_verification_records": True,
            "new_model_calls": 0,
            "sensor_only_sensitivity_included": True,
        },
    }
    atomic_json(summary_dir / "strict_replay_summary.json", summary_payload)

    aggregate_by_method = {
        str(item["method"]): item for item in aggregate
    }
    paired_by_key = {
        (str(item["method"]), str(item["control"])): item for item in paired
    }
    evidence_lines = [
        "# Strict Shared-Proposal Replay",
        "",
        (
            "All three primary methods consume the exact same serialized "
            "fixture-proposal stream and are scored on the same frozen coarse-"
            "fixture classes, GT, matcher, and 1.0 m center gate."
        ),
        (
            "PBD-AG strict replay uses the frozen coarse-stage verification "
            "records already produced during the rollout. No new model call or "
            "evaluation label is used. The sensor-only sensitivity removes "
            "those records while retaining the production association gates."
        ),
        "",
        "| Method | Precision | Recall | F1 |",
        "|---|---:|---:|---:|",
    ]
    for method in (
        "pbd_ag_strict",
        "dynamem",
        "conceptgraphs",
        "pbd_ag_sensor_only",
    ):
        item = aggregate_by_method[method]
        evidence_lines.append(
            "| {} | {:.3f}±{:.3f} | {:.3f}±{:.3f} | {:.3f}±{:.3f} |".format(
                DISPLAY_NAMES[method],
                float(item["precision_mean"]),
                float(item["precision_std"]),
                float(item["recall_mean"]),
                float(item["recall_std"]),
                float(item["f1_mean"]),
                float(item["f1_std"]),
            )
        )
    evidence_lines.extend(
        [
            "",
            (
                "- Paired against DynaMem-adapted: mean F1 difference "
                "{:+.3f}, {} wins / {} tie(s) / {} losses.".format(
                    float(
                        paired_by_key[
                            ("pbd_ag_strict", "dynamem")
                        ]["mean_paired_f1_difference"]
                    ),
                    int(
                        paired_by_key[
                            ("pbd_ag_strict", "dynamem")
                        ]["wins"]
                    ),
                    int(
                        paired_by_key[
                            ("pbd_ag_strict", "dynamem")
                        ]["ties"]
                    ),
                    int(
                        paired_by_key[
                            ("pbd_ag_strict", "dynamem")
                        ]["losses"]
                    ),
                )
            ),
            (
                "- Paired against ConceptGraphs-adapted: mean F1 difference "
                "{:+.3f}, {} wins / {} tie(s) / {} losses.".format(
                    float(
                        paired_by_key[
                            ("pbd_ag_strict", "conceptgraphs")
                        ]["mean_paired_f1_difference"]
                    ),
                    int(
                        paired_by_key[
                            ("pbd_ag_strict", "conceptgraphs")
                        ]["wins"]
                    ),
                    int(
                        paired_by_key[
                            ("pbd_ag_strict", "conceptgraphs")
                        ]["ties"]
                    ),
                    int(
                        paired_by_key[
                            ("pbd_ag_strict", "conceptgraphs")
                        ]["losses"]
                    ),
                )
            ),
            (
                "- Strict-replay/native node agreement F1: "
                "{:.3f}±{:.3f} over nine runs.".format(
                    mean(agreement_f1),
                    stdev(agreement_f1),
                )
            ),
            "",
        ]
    )
    (summary_dir / "EVIDENCE_SUMMARY.md").write_text(
        "\n".join(evidence_lines),
        encoding="utf-8",
    )

    (summary_dir / "FROZEN_RESULT.md").write_text(
        "\n".join(
            [
                "# Frozen Result: Strict Shared-Proposal Replay",
                "",
                "- Version: `aaai27_strict_symmetric_replay_20260730_v1`",
                "- Scenes: Gates, Hotel, Benevolence",
                "- Seeds: 7, 17, 27",
                "- Primary runs: 9",
                "- Shared input: serialized fixture proposals",
                "- Evaluator center gate: 1.0 m",
                "- Ground truth used by methods: no",
                "- New model calls: 0",
                "",
                "See `strict_replay_summary.json` and `EVIDENCE_SUMMARY.md`.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    manifest_path = summary_dir / "reproducibility_manifest.json"
    manifest = {
        "schema_version": "pbd-ag/strict-replay-manifest/v1",
        "created_date": "2026-07-30",
        "selected_inputs": public_inputs,
        "method_code_sha256": {
            "driver": sha256(Path(__file__).resolve()),
            "production_coarse_front_end": sha256(
                REPO_ROOT / "tools" / "live_simulated_dream_mapping.py"
            ),
            "online_fixture_gate": sha256(
                REPO_ROOT
                / "src"
                / "dream"
                / "scene_graph"
                / "online_fixture_verifier.py"
            ),
            "adapted_memory_controls": sha256(
                REPO_ROOT
                / "src"
                / "dream"
                / "paper_baselines"
                / "memory.py"
            ),
            "evaluator": sha256(
                REPO_ROOT
                / "src"
                / "dream"
                / "paper_baselines"
                / "evaluation.py"
            ),
        },
        "output_sha256": output_hashes(output, exclude=(manifest_path,)),
    }
    atomic_json(manifest_path, manifest)
    return summary_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = run_selected(args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
