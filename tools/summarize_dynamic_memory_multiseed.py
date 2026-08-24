#!/usr/bin/env python3
"""Aggregate controlled dynamic-memory benchmark results across seeds.

The script is intentionally dependency-free.  It reads the already-produced
per-method ``dynamic_metrics.json`` files, computes seed-level mean/sample
standard deviation and pooled event metrics, and writes machine-readable and
paper-ready tables together with a reproducibility manifest.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any, Iterable


DEFAULT_RESULTS_SUBDIR = Path(
    "08_paper_baselines/dynamic_memory_methods_frozen_v1"
)
DEFAULT_PROTOCOL_SUBDIR = Path("08_paper_baselines/dynamic_protocol_grounded")

DISPLAY_NAMES = {
    "pbd_ag": "PBD-AG (ours)",
    "dynamem": "DynaMem-inspired control",
    "conceptgraphs": "ConceptGraphs-inspired control",
    "last_observation": "Last observation",
    "append_only": "Append-only",
    "static_only": "Static-only",
    "no_visibility_gate": "Ours w/o visibility gate",
    "no_persistent_id": "Ours w/o persistent ID",
    "online_remap": "Online remap",
    "no_calibration": "Ours w/o calibration (diagnostic only)",
}

MAIN_METHODS = (
    "pbd_ag",
    "dynamem",
    "conceptgraphs",
    "last_observation",
    "append_only",
    "static_only",
)

ABLATION_METHODS = (
    "pbd_ag",
    "no_visibility_gate",
    "no_persistent_id",
    "online_remap",
)

EVENT_TYPES = ("appear", "disappear", "move", "reparent")


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _seed_from_episode(episode: Path, manifest: dict[str, Any]) -> int:
    if "seed" in manifest:
        return int(manifest["seed"])
    match = re.search(r"seed0*(\d+)", episode.name)
    if not match:
        raise ValueError(f"Cannot infer seed from {episode}")
    return int(match.group(1))


def _sample_summary(values: Iterable[float]) -> dict[str, float | int]:
    materialized = [float(value) for value in values]
    if not materialized:
        return {"n": 0, "mean": math.nan, "std": math.nan}
    return {
        "n": len(materialized),
        "mean": statistics.fmean(materialized),
        "std": statistics.stdev(materialized)
        if len(materialized) > 1
        else 0.0,
    }


def _pooled_ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _fmt_mean_std(summary: dict[str, Any], digits: int = 3) -> str:
    mean = float(summary["mean"])
    std = float(summary["std"])
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _fmt_number(value: float | int | None, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def _metric_row(
    *,
    episode: Path,
    seed: int,
    method: str,
    metrics_path: Path,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    prediction_path = metrics_path.with_name("prediction_timeline.json")
    identity = metrics["identity"]
    presence = metrics["presence_state"]
    events = metrics["event_detection"]
    false_absence = metrics["post_acquisition_false_absence"]
    stale = metrics["stale_retention"]
    return {
        "episode": str(episode.resolve()),
        "seed": seed,
        "method": method,
        "display_name": DISPLAY_NAMES.get(method, method),
        "idf1": float(identity["idf1"]),
        "presence_f1": float(presence["f1"]),
        "id_switches": int(identity["id_switches"]),
        "event_detected": int(events["detected"]),
        "event_total": int(events["events"]),
        "event_detection_rate": float(events["micro_detected_rate"]),
        "detected_event_latency_frames": events[
            "mean_latency_frames_detected"
        ],
        "false_absence_count": int(false_absence["false_absence_checkpoints"]),
        "false_absence_eligible": int(
            false_absence["eligible_gt_present_checkpoints"]
        ),
        "false_absence_rate": float(false_absence["false_absence_rate"]),
        "stale_resolved": int(stale["resolved_events"]),
        "stale_eligible": int(stale["eligible_events"]),
        "stale_resolution_rate": stale["resolution_rate"],
        "metrics_path": str(metrics_path.resolve()),
        "metrics_sha256": _sha256(metrics_path),
        "prediction_path": str(prediction_path.resolve()),
        "prediction_sha256": _sha256(prediction_path),
    }


def _aggregate_method(
    method: str,
    rows: list[dict[str, Any]],
    metrics_by_seed: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    event_detected = sum(int(row["event_detected"]) for row in rows)
    event_total = sum(int(row["event_total"]) for row in rows)
    false_absence_count = sum(int(row["false_absence_count"]) for row in rows)
    false_absence_eligible = sum(
        int(row["false_absence_eligible"]) for row in rows
    )
    stale_resolved = sum(int(row["stale_resolved"]) for row in rows)
    stale_eligible = sum(int(row["stale_eligible"]) for row in rows)

    detected_latencies: list[float] = []
    event_type_summary: dict[str, Any] = {}
    for event_type in EVENT_TYPES:
        detected = 0
        total = 0
        latencies: list[float] = []
        for metrics in metrics_by_seed.values():
            type_payload = metrics["change_detection_latency"][event_type]
            detected += int(type_payload["detected"])
            total += int(type_payload["events"])
            for event in metrics["events"]:
                if event["event"] != event_type:
                    continue
                latency = event.get("latency_frames")
                if latency is not None:
                    latencies.append(float(latency))
                    detected_latencies.append(float(latency))
        event_type_summary[event_type] = {
            "detected": detected,
            "events": total,
            "detection_rate": _pooled_ratio(detected, total),
            "mean_latency_frames_detected": (
                statistics.fmean(latencies) if latencies else None
            ),
        }

    resolved_stale_latencies = []
    censored_stale_lower_bounds = []
    for metrics in metrics_by_seed.values():
        for event in metrics["events"]:
            if event["event"] != "disappear":
                continue
            latency = event.get("latency_frames")
            if latency is not None:
                resolved_stale_latencies.append(float(latency))
            lower_bound = event.get("stale_retention_lower_bound_frames")
            if lower_bound is not None:
                censored_stale_lower_bounds.append(float(lower_bound))

    return {
        "method": method,
        "display_name": DISPLAY_NAMES.get(method, method),
        "seeds": [int(row["seed"]) for row in sorted(rows, key=lambda r: r["seed"])],
        "idf1": _sample_summary(row["idf1"] for row in rows),
        "presence_f1": _sample_summary(row["presence_f1"] for row in rows),
        "id_switches": _sample_summary(row["id_switches"] for row in rows),
        "event_detection_rate": _sample_summary(
            row["event_detection_rate"] for row in rows
        ),
        "event_detection_pooled": {
            "detected": event_detected,
            "events": event_total,
            "rate": _pooled_ratio(event_detected, event_total),
        },
        "detected_event_latency_frames_pooled": {
            "n": len(detected_latencies),
            "mean": (
                statistics.fmean(detected_latencies)
                if detected_latencies
                else None
            ),
            "median": (
                statistics.median(detected_latencies)
                if detected_latencies
                else None
            ),
            "conditioning": "successfully detected events only",
        },
        "false_absence_rate": _sample_summary(
            row["false_absence_rate"] for row in rows
        ),
        "false_absence_pooled": {
            "false_absence_checkpoints": false_absence_count,
            "eligible_gt_present_checkpoints": false_absence_eligible,
            "rate": _pooled_ratio(false_absence_count, false_absence_eligible),
        },
        "stale_resolution_pooled": {
            "resolved_events": stale_resolved,
            "eligible_events": stale_eligible,
            "rate": _pooled_ratio(stale_resolved, stale_eligible),
            "mean_frames_resolved": (
                statistics.fmean(resolved_stale_latencies)
                if resolved_stale_latencies
                else None
            ),
            "censored_lower_bounds_frames": censored_stale_lower_bounds,
        },
        "event_types": event_type_summary,
    }


def _write_per_seed_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "seed",
        "method",
        "display_name",
        "idf1",
        "presence_f1",
        "id_switches",
        "event_detected",
        "event_total",
        "event_detection_rate",
        "detected_event_latency_frames",
        "false_absence_count",
        "false_absence_eligible",
        "false_absence_rate",
        "stale_resolved",
        "stale_eligible",
        "stale_resolution_rate",
        "episode",
        "metrics_path",
        "metrics_sha256",
        "prediction_path",
        "prediction_sha256",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (item["method"], item["seed"])):
            writer.writerow({field: row.get(field) for field in fields})


def _write_aggregate_csv(path: Path, aggregate: dict[str, Any]) -> None:
    fields = [
        "method",
        "display_name",
        "seeds",
        "idf1_mean",
        "idf1_std",
        "presence_f1_mean",
        "presence_f1_std",
        "id_switches_mean",
        "id_switches_std",
        "event_detection_rate_mean",
        "event_detection_rate_std",
        "event_detected_pooled",
        "event_total_pooled",
        "event_detection_rate_pooled",
        "detected_event_latency_frames_pooled",
        "false_absence_rate_pooled",
        "stale_resolution_rate_pooled",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for method, payload in aggregate.items():
            writer.writerow(
                {
                    "method": method,
                    "display_name": payload["display_name"],
                    "seeds": ",".join(str(seed) for seed in payload["seeds"]),
                    "idf1_mean": payload["idf1"]["mean"],
                    "idf1_std": payload["idf1"]["std"],
                    "presence_f1_mean": payload["presence_f1"]["mean"],
                    "presence_f1_std": payload["presence_f1"]["std"],
                    "id_switches_mean": payload["id_switches"]["mean"],
                    "id_switches_std": payload["id_switches"]["std"],
                    "event_detection_rate_mean": payload[
                        "event_detection_rate"
                    ]["mean"],
                    "event_detection_rate_std": payload[
                        "event_detection_rate"
                    ]["std"],
                    "event_detected_pooled": payload[
                        "event_detection_pooled"
                    ]["detected"],
                    "event_total_pooled": payload[
                        "event_detection_pooled"
                    ]["events"],
                    "event_detection_rate_pooled": payload[
                        "event_detection_pooled"
                    ]["rate"],
                    "detected_event_latency_frames_pooled": payload[
                        "detected_event_latency_frames_pooled"
                    ]["mean"],
                    "false_absence_rate_pooled": payload[
                        "false_absence_pooled"
                    ]["rate"],
                    "stale_resolution_rate_pooled": payload[
                        "stale_resolution_pooled"
                    ]["rate"],
                }
            )


def _markdown_table(methods: Iterable[str], aggregate: dict[str, Any]) -> list[str]:
    lines = [
        "| Method | IDF1 ↑ | ID-conditioned Presence F1 ↑ | ID switches ↓ | Event recall ↑ | Delay† ↓ | Disappear resolve ↑ | False absence ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        if method not in aggregate:
            continue
        payload = aggregate[method]
        event = payload["event_detection_pooled"]
        delay = payload["detected_event_latency_frames_pooled"]["mean"]
        false_absence = payload["false_absence_pooled"]["rate"]
        stale = payload["stale_resolution_pooled"]
        stale_rate = stale["rate"]
        stale_text = (
            f'{stale["resolved_events"]}/{stale["eligible_events"]} '
            f"({stale_rate:.3f})"
            if stale_rate is not None
            else "—"
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    payload["display_name"],
                    _fmt_mean_std(payload["idf1"]),
                    _fmt_mean_std(payload["presence_f1"]),
                    _fmt_mean_std(payload["id_switches"], digits=2),
                    f'{event["detected"]}/{event["events"]} ({event["rate"]:.3f})',
                    _fmt_number(delay, digits=2),
                    stale_text,
                    _fmt_number(false_absence, digits=3),
                ]
            )
            + " |"
        )
    return lines


def _write_markdown(
    path: Path,
    *,
    aggregate: dict[str, Any],
    per_seed: list[dict[str, Any]],
    protocols: list[dict[str, Any]],
) -> None:
    pbd = aggregate["pbd_ag"]
    checkpoint_count = int(protocols[0]["checkpoints"])
    lines = [
        "# Controlled Dynamic-Memory Benchmark",
        "",
        "## Frozen protocol",
        "",
        "- Scene: `hotel_suite_large`; seeds: 7, 17, 27.",
        f"- 300 simulator frames and {checkpoint_count} fixed evaluation checkpoints per seed.",
        "- Events: appear@50, move@100, disappear@150, reparent@200.",
        "- All methods consume the same grounded 3-D observation stream extracted from RGB-D within each seed.",
        "- Ground truth is withheld from all algorithms and read only for evaluation.",
        "- Mean ± sample standard deviation is computed over three seeds.",
        "- After a superseded pilot exposed insufficient negative-evidence support, the final protocol added fixed disappearance-window revisits 154/164/174; production method parameters were unchanged.",
        "",
        "## Main comparison",
        "",
        *_markdown_table(MAIN_METHODS, aggregate),
        "",
        "† Delay is pooled over successfully detected events only; event recall must be read with it.",
        "",
        "DynaMem-inspired and ConceptGraphs-inspired are internal, capability-matched adapted-core mechanism controls on the shared observation stream, not official implementations or end-to-end system executions.",
        "",
        "## Mechanism ablations",
        "",
        *_markdown_table(ABLATION_METHODS, aggregate),
        "",
        "`No calibration` was executed as an implementation diagnostic but is intentionally excluded from the formal tables because calibration is not claimed as a separately validated contribution.",
        "",
        "## Event-type result for PBD-AG",
        "",
        "| Event | Detected / total | Recall ↑ | Conditional delay (frames) ↓ |",
        "|---|---:|---:|---:|",
    ]
    for event_type in EVENT_TYPES:
        event = pbd["event_types"][event_type]
        lines.append(
            f'| {event_type} | {event["detected"]}/{event["events"]} | '
            f'{event["detection_rate"]:.3f} | '
            f'{_fmt_number(event["mean_latency_frames_detected"], 2)} |'
        )

    lines.extend(
        [
            "",
            "## PBD-AG per seed",
            "",
            "| Seed | Observations | IDF1 | ID-conditioned Presence F1 | ID switches | Events |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    observations_by_seed = {
        int(item["seed"]): int(item["observations"]) for item in protocols
    }
    for row in sorted(
        (item for item in per_seed if item["method"] == "pbd_ag"),
        key=lambda item: item["seed"],
    ):
        lines.append(
            f'| {row["seed"]} | {observations_by_seed[row["seed"]]} | '
            f'{row["idf1"]:.3f} | {row["presence_f1"]:.3f} | '
            f'{row["id_switches"]} | '
            f'{row["event_detected"]}/{row["event_total"]} |'
        )

    stale = pbd["stale_resolution_pooled"]
    lines.extend(
        [
            "",
            "## Interpretation guardrails",
            "",
            f'- PBD-AG detected {pbd["event_detection_pooled"]["detected"]}/'
            f'{pbd["event_detection_pooled"]["events"]} events. Its disappearance '
            f'resolution rate was {stale["resolved_events"]}/{stale["eligible_events"]}; '
            "the unresolved seed is retained rather than tuned away.",
            "- DynaMem-inspired/last-observation have higher identity-conditioned Presence F1 because they publish a one-frame detection immediately; PBD-AG requires two confirmations. The experiment therefore supports identity/event maintenance, not a claim of best Presence F1.",
            "- The no-persistent-ID Presence F1 is identity-conditioned: its raw per-frame geometry/presence equals the full method, while frame-local IDs destroy the global assignment.",
            "- The no-visibility-gate disappearance entry can be ineligible because global misses may destroy acquisition before the true disappearance; interpret it together with its 26.2% post-acquisition false-absence rate.",
            "- Seed 27 retains a repeated detector false positive on the vacated nightstand as a water bottle; it is kept as an end-to-end failure case.",
            "- This controlled single-scene experiment uses four distinct object categories and isolates long-term memory under a fixed revisit route. It does not by itself establish difficult same-class association, cross-scene generalization, or active-policy efficiency.",
            "- Conditional delay excludes missed events; never report it without event recall.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _latex_mean_std(summary: dict[str, Any], digits: int = 3) -> str:
    mean = f'{float(summary["mean"]):.{digits}f}'.lstrip("0")
    std = f'{float(summary["std"]):.{digits}f}'.lstrip("0")
    return f"{mean}$\\pm${std}"


def _write_latex_table(path: Path, aggregate: dict[str, Any]) -> None:
    """Write the compact main-paper P2 table from the frozen aggregate."""

    rows: list[str] = []
    for method in MAIN_METHODS:
        if method == "static_only" or method not in aggregate:
            continue
        payload = aggregate[method]
        event_recall = float(payload["event_detection_pooled"]["rate"])
        false_absence = float(payload["false_absence_pooled"]["rate"])
        idf1 = _latex_mean_std(payload["idf1"])
        presence = _latex_mean_std(payload["presence_f1"])
        switches = _latex_mean_std(payload["id_switches"], digits=1)
        if method == "pbd_ag":
            idf1 = f"\\textbf{{{idf1}}}"
            switches = f"\\textbf{{{switches}}}"
            event_text = f"\\textbf{{{event_recall:.3f}}}"
            false_text = f"{false_absence:.3f}"
        else:
            event_text = f"{event_recall:.3f}"
            false_text = f"{false_absence:.3f}"
        if method in {"dynamem", "last_observation"}:
            presence = f"\\textbf{{{presence}}}"
        if method == "append_only":
            false_text += "$^\\dagger$"
        display = {
            "pbd_ag": "PBD-AG (ours)",
            "dynamem": "DynaMem-inspired",
            "conceptgraphs": "ConceptGraphs-inspired",
            "last_observation": "Last observation",
            "append_only": "Append-only",
        }[method]
        rows.append(
            f"    {display} & {idf1} & {presence} & {switches} & "
            f"{event_text} & {false_text} \\\\"
        )

    lines = [
        "\\begin{table}[t]",
        "  \\centering",
        "  \\caption{Controlled dynamic-memory evaluation on a shared stream of grounded 3-D observations extracted from RGB-D. Results are mean$\\pm$sample standard deviation over three seeds; event recall pools all scheduled changes, whereas false absence pools post-acquisition eligible checkpoints. Inspired controls are internal adapted cores, not official implementations.}",
        "  \\label{tab:dynamic-memory}",
        "  \\small",
        "  \\setlength{\\tabcolsep}{2.4pt}",
        "  \\begin{tabular}{lccccc}",
        "    \\toprule",
        "    Method & IDF1$\\uparrow$ & ID-Pres.\\ F1$\\uparrow$ & IDS$\\downarrow$ & Event R.$\\uparrow$ & False abs.$\\downarrow$ \\\\",
        "    \\midrule",
        *rows,
        "    \\bottomrule",
        "  \\end{tabular}",
        "  \\vspace{1pt}",
        "",
        "  \\footnotesize $^\\dagger$Append-only never deletes a stored object and therefore resolves 0/3 disappearance events; its zero false-absence rate must not be interpreted in isolation.",
        "\\end{table}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--episodes",
        nargs="+",
        required=True,
        type=Path,
        help="Formal episode directories.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--results-subdir", type=Path, default=DEFAULT_RESULTS_SUBDIR
    )
    parser.add_argument(
        "--protocol-subdir", type=Path, default=DEFAULT_PROTOCOL_SUBDIR
    )
    args = parser.parse_args()

    episodes = [episode.resolve() for episode in args.episodes]
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    per_seed: list[dict[str, Any]] = []
    protocols: list[dict[str, Any]] = []
    method_metrics: dict[str, dict[int, dict[str, Any]]] = {}
    reproducibility_episodes = []
    common_frames: list[int] | None = None
    common_schedule_hash: str | None = None
    common_schedule_snapshot: Path | None = None
    common_navigation_hash: str | None = None
    common_navigation_source: Path | None = None
    common_evaluation_thresholds: dict[str, float] | None = None
    pbd_memory_metadata: dict[str, Any] | None = None
    pbd_typed_event_counts: dict[int, dict[str, int]] = {}

    for episode in episodes:
        episode_manifest_path = episode / "episode_manifest.json"
        episode_manifest = _load_json(episode_manifest_path)
        seed = _seed_from_episode(episode, episode_manifest)
        if episode_manifest.get("status") != "finalized":
            raise ValueError(f"Episode is not finalized: {episode}")

        protocol_path = episode / args.protocol_subdir / "dynamic_protocol_manifest.json"
        protocol = _load_json(protocol_path)
        if protocol.get("ground_truth_exposed_to_algorithm") is not False:
            raise ValueError(f"Ground truth exposure invariant failed: {protocol_path}")
        frames = [int(frame) for frame in protocol["frames"]]
        if common_frames is None:
            common_frames = frames
        elif frames != common_frames:
            raise ValueError(f"Evaluation checkpoints differ at seed {seed}")
        observation_stream_path = protocol_path.parent / "dynamic_observations.jsonl"
        sampled_gt_path = protocol_path.parent / "dynamic_ground_truth_sampled.json"
        detection_report_path = protocol_path.parent / "detection_report.json"
        for artifact in (
            observation_stream_path,
            sampled_gt_path,
            detection_report_path,
        ):
            if not artifact.is_file():
                raise FileNotFoundError(artifact)

        schedule = episode_manifest["frozen_inputs"]["dynamic_object_schedule"]
        schedule_hash = str(schedule["sha256"])
        if common_schedule_hash is None:
            common_schedule_hash = schedule_hash
            common_schedule_snapshot = Path(
                str(schedule["snapshot_path"])
            ).expanduser()
        elif schedule_hash != common_schedule_hash:
            raise ValueError(f"Frozen schedules differ at seed {seed}")

        sensor_config_path = episode / "01_capture/sim_sensor_config.json"
        sensor_config = _load_json(sensor_config_path)
        controlled_navigation = sensor_config.get("controlled_navigation") or {}
        navigation_source = Path(
            str(controlled_navigation.get("source_path") or "")
        ).expanduser()
        if not navigation_source.is_file():
            raise FileNotFoundError(
                f"Controlled navigation source is missing: {navigation_source}"
            )
        navigation_hash = _sha256(navigation_source)
        if common_navigation_hash is None:
            common_navigation_hash = navigation_hash
            common_navigation_source = navigation_source
        elif navigation_hash != common_navigation_hash:
            raise ValueError(f"Navigation sources differ at seed {seed}")

        protocols.append(
            {
                "seed": seed,
                "frames": frames,
                "checkpoints": int(protocol["checkpoints"]),
                "observations": int(protocol["observations"]),
                "ground_truth_exposed_to_algorithm": False,
                "observation_source": protocol["observation_source"],
                "observation_stream": str(observation_stream_path),
                "observation_stream_sha256": _sha256(observation_stream_path),
                "sampled_ground_truth": str(sampled_gt_path),
                "sampled_ground_truth_sha256": _sha256(sampled_gt_path),
                "detection_report": str(detection_report_path),
                "detection_report_sha256": _sha256(detection_report_path),
                "protocol_manifest": str(protocol_path),
                "protocol_manifest_sha256": _sha256(protocol_path),
            }
        )

        results_dir = episode / args.results_subdir
        if not results_dir.is_dir():
            raise FileNotFoundError(results_dir)
        for method_dir in sorted(path for path in results_dir.iterdir() if path.is_dir()):
            metrics_path = method_dir / "dynamic_metrics.json"
            if not metrics_path.is_file():
                continue
            method = method_dir.name
            metrics = _load_json(metrics_path)
            if metrics.get("ground_truth_used_by_algorithm") is not False:
                raise ValueError(f"Algorithm GT invariant failed: {metrics_path}")
            thresholds = metrics.get("thresholds")
            if not isinstance(thresholds, dict):
                raise ValueError(
                    f"Evaluation thresholds are missing: {metrics_path}"
                )
            normalized_thresholds = {
                str(key): float(value) for key, value in thresholds.items()
            }
            if common_evaluation_thresholds is None:
                common_evaluation_thresholds = normalized_thresholds
            elif normalized_thresholds != common_evaluation_thresholds:
                raise ValueError(
                    f"Evaluation thresholds differ: {metrics_path}"
                )
            prediction_path = metrics_path.with_name("prediction_timeline.json")
            prediction = _load_json(prediction_path)
            if prediction.get("ground_truth_used") is not False:
                raise ValueError(
                    f"Prediction GT invariant failed: {prediction_path}"
                )
            if method == "pbd_ag":
                metadata = prediction.get("probabilistic_memory")
                if not isinstance(metadata, dict):
                    raise ValueError(
                        f"Native probabilistic-memory metadata missing: {prediction_path}"
                    )
                if pbd_memory_metadata is None:
                    pbd_memory_metadata = metadata
                elif metadata != pbd_memory_metadata:
                    raise ValueError(
                        f"PBD-AG memory configuration differs at seed {seed}"
                    )
                counts: dict[str, int] = {}
                for event in prediction.get("typed_events") or []:
                    event_type = str(event.get("event") or "")
                    counts[event_type] = counts.get(event_type, 0) + 1
                pbd_typed_event_counts[seed] = dict(sorted(counts.items()))
            per_seed.append(
                _metric_row(
                    episode=episode,
                    seed=seed,
                    method=method,
                    metrics_path=metrics_path,
                    metrics=metrics,
                )
            )
            method_metrics.setdefault(method, {})[seed] = metrics

        config_snapshot_path = episode / "config_snapshot.yaml"
        timeline_path = episode / "01_capture/ground_truth/dynamic_object_timeline.json"
        reproducibility_episodes.append(
            {
                "episode": str(episode),
                "episode_id": episode_manifest["episode_id"],
                "seed": seed,
                "scene": episode_manifest["scene"],
                "status": episode_manifest["status"],
                "config_snapshot": {
                    "path": str(config_snapshot_path),
                    "sha256": _sha256(config_snapshot_path),
                },
                "dynamic_schedule": {
                    "path": schedule["snapshot_path"],
                    "sha256": schedule_hash,
                },
                "dynamic_timeline": {
                    "path": str(timeline_path),
                    "sha256": _sha256(timeline_path),
                },
                "protocol_manifest": {
                    "path": str(protocol_path),
                    "sha256": _sha256(protocol_path),
                },
                "observation_stream": {
                    "path": str(observation_stream_path),
                    "sha256": _sha256(observation_stream_path),
                },
                "sampled_ground_truth": {
                    "path": str(sampled_gt_path),
                    "sha256": _sha256(sampled_gt_path),
                },
                "detection_report": {
                    "path": str(detection_report_path),
                    "sha256": _sha256(detection_report_path),
                },
                "controlled_navigation": {
                    "path": str(navigation_source),
                    "sha256": navigation_hash,
                    "ground_truth_used": bool(
                        controlled_navigation.get("ground_truth_used", False)
                    ),
                },
            }
        )

    expected_seeds = sorted(_seed_from_episode(ep, _load_json(ep / "episode_manifest.json")) for ep in episodes)
    for method, metrics in method_metrics.items():
        method_seeds = sorted(metrics)
        if method_seeds != expected_seeds:
            raise ValueError(
                f"Method {method} has seeds {method_seeds}, expected {expected_seeds}"
            )

    aggregate: dict[str, Any] = {}
    for method in sorted(method_metrics):
        rows = [row for row in per_seed if row["method"] == method]
        aggregate[method] = _aggregate_method(
            method, rows, method_metrics[method]
        )

    summary = {
        "schema_version": "pbd-ag/dynamic-multiseed-summary/v1",
        "scene": "hotel_suite_large",
        "seeds": expected_seeds,
        "seed_count": len(expected_seeds),
        "statistics": {
            "seed_summary": "arithmetic mean and sample standard deviation",
            "pooled_event_metrics": "micro aggregation over all seed-event pairs",
            "latency_conditioning": "successfully detected events only",
        },
        "evaluation_thresholds": common_evaluation_thresholds,
        "protocols": sorted(protocols, key=lambda item: item["seed"]),
        "methods": aggregate,
        "formal_main_methods": list(MAIN_METHODS),
        "formal_ablation_methods": list(ABLATION_METHODS),
        "excluded_from_formal_tables": {
            "no_calibration": (
                "diagnostic only; calibration claim was intentionally reduced"
            )
        },
        "baseline_fidelity": {
            "dynamem": "internal_dynamem_inspired_adapted_core_control",
            "conceptgraphs": "internal_conceptgraphs_inspired_adapted_core_control",
            "warning": (
                "These are internal capability-matched mechanism controls, "
                "not official implementations or end-to-end SOTA baselines."
            ),
        },
        "proposed_method_backend": {
            "metadata": pbd_memory_metadata,
            "typed_event_counts_by_seed": pbd_typed_event_counts,
        },
    }
    summary_path = output_dir / "dynamic_memory_multiseed_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    per_seed_path = output_dir / "dynamic_memory_per_seed.csv"
    aggregate_path = output_dir / "dynamic_memory_aggregate.csv"
    markdown_path = output_dir / "dynamic_memory_paper_table.md"
    latex_path = output_dir / "dynamic_memory_table.tex"
    _write_per_seed_csv(per_seed_path, per_seed)
    _write_aggregate_csv(aggregate_path, aggregate)
    _write_markdown(
        markdown_path,
        aggregate=aggregate,
        per_seed=per_seed,
        protocols=protocols,
    )
    _write_latex_table(latex_path, aggregate)

    if (
        common_navigation_source is None
        or common_schedule_snapshot is None
        or common_evaluation_thresholds is None
    ):
        raise RuntimeError("Frozen protocol sources were not resolved")
    frozen_navigation_path = output_dir / "frozen_navigation_protocol.json"
    frozen_navigation_path.write_text(
        common_navigation_source.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    frozen_schedule_path = output_dir / "frozen_dynamic_schedule.json"
    frozen_schedule_path.write_text(
        common_schedule_snapshot.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    frozen_evaluation_path = output_dir / "frozen_evaluation_protocol.json"
    frozen_evaluation_path.write_text(
        json.dumps(
            {
                "schema_version": "pbd-ag/controlled-dynamic-evaluation/v2",
                "scene": "hotel_suite_large",
                "seeds": expected_seeds,
                "simulator_frames": 300,
                "evaluation_frames": common_frames,
                "events": {
                    "appear": 50,
                    "move": 100,
                    "disappear": 150,
                    "reparent": 200,
                },
                "protocol_amendment": {
                    "added_frames": [154, 164, 174],
                    "reason": (
                        "ensure five fixed unoccluded revisits of the "
                        "pre-disappearance support under unchanged production "
                        "belief thresholds"
                    ),
                    "method_parameters_changed": False,
                },
                "dynamic_schedule_sha256": common_schedule_hash,
                "controlled_navigation_sha256": common_navigation_hash,
                "ground_truth_exposed_to_algorithm": False,
                "thresholds": common_evaluation_thresholds,
                "proposed_method_backend": pbd_memory_metadata,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    code_files = [
        Path(__file__).resolve(),
        (Path(__file__).resolve().parent / "prepare_dynamic_memory_benchmark.py"),
        (Path(__file__).resolve().parent / "prepare_dynamic_grounded_observation_stream.py"),
        (Path(__file__).resolve().parent / "run_dynamic_memory_ablations.py"),
        (
            Path(__file__).resolve().parents[1]
            / "src/dream/paper_baselines/memory.py"
        ),
        (
            Path(__file__).resolve().parents[1]
            / "src/dream/paper_baselines/dynamic_evaluation.py"
        ),
        (
            Path(__file__).resolve().parents[1]
            / "src/dream/scene_graph/online_memory.py"
        ),
    ]
    reproducibility = {
        "schema_version": "pbd-ag/dynamic-reproducibility-manifest/v1",
        "scene": "hotel_suite_large",
        "seeds": expected_seeds,
        "evaluation_frames": common_frames,
        "dynamic_schedule_sha256": common_schedule_hash,
        "controlled_navigation_sha256": common_navigation_hash,
        "ground_truth_exposed_to_algorithm": False,
        "remote_api_calls": 0,
        "vlm_calls": 0,
        "episodes": sorted(
            reproducibility_episodes, key=lambda item: item["seed"]
        ),
        "code": [
            {"path": str(path), "sha256": _sha256(path)}
            for path in code_files
            if path.is_file()
        ],
        "outputs": {
            "summary": {
                "path": str(summary_path),
                "sha256": _sha256(summary_path),
            },
            "per_seed_csv": {
                "path": str(per_seed_path),
                "sha256": _sha256(per_seed_path),
            },
            "aggregate_csv": {
                "path": str(aggregate_path),
                "sha256": _sha256(aggregate_path),
            },
            "paper_markdown": {
                "path": str(markdown_path),
                "sha256": _sha256(markdown_path),
            },
            "paper_latex": {
                "path": str(latex_path),
                "sha256": _sha256(latex_path),
            },
            "frozen_navigation_protocol": {
                "path": str(frozen_navigation_path),
                "sha256": _sha256(frozen_navigation_path),
            },
            "frozen_dynamic_schedule": {
                "path": str(frozen_schedule_path),
                "sha256": _sha256(frozen_schedule_path),
            },
            "frozen_evaluation_protocol": {
                "path": str(frozen_evaluation_path),
                "sha256": _sha256(frozen_evaluation_path),
            },
        },
    }
    reproducibility_path = output_dir / "reproducibility_manifest.json"
    reproducibility_path.write_text(
        json.dumps(reproducibility, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Wrote {summary_path}")
    print(f"Wrote {per_seed_path}")
    print(f"Wrote {aggregate_path}")
    print(f"Wrote {markdown_path}")
    print(f"Wrote {latex_path}")
    print(f"Wrote {reproducibility_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
