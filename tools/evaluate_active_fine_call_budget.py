#!/usr/bin/env python3
"""Audit active-inspection policies at equal fine-model call budgets.

The online ledger is replayed transaction by transaction.  A transaction
commits only when all of its recorded model calls fit within the requested
budget; failed transactions consume calls but never update the graph.  Stored
local scene graphs are then reconciled against the finalized coarse graph by
the same zero-API path used by the formal experiment.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import hashlib
import io
import json
import math
import os
import shutil
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from dream.scene_graph.fine_graph import (  # noqa: E402
    refresh_global_parent_geometry,
    sanitize_fine_scene_graph,
)
from dream.scene_graph.taxonomy import load_taxonomy_aliases  # noqa: E402
from dream.simulation.ground_truth import evaluate_fine_grained_scene_graph  # noqa: E402
import run_simulated_fine_inspection as replay  # noqa: E402


DEFAULT_FORMAL_CSV = (
    ROOT
    / "experiment_matrices/aaai27_supp_active_inspection_20260730_v1"
    / "summary/formal_per_run.csv"
)
DEFAULT_OUTPUT_DIR = (
    ROOT
    / "experiment_matrices/aaai27_supp_active_inspection_20260730_v1"
    / "call_budget_audit"
)
DEFAULT_BUDGETS = (15, 20, 25, 30)
ACTIVE_POLICIES = ("combined", "uncertainty_only", "proximity_only")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_budgets(raw: str) -> tuple[int, ...]:
    values = sorted(
        {
            int(item.strip())
            for item in str(raw).split(",")
            if item.strip()
        }
    )
    if not values or values[0] <= 0:
        raise ValueError("budgets must be positive comma-separated integers")
    return tuple(values)


def audit_capture_name(path: str) -> str:
    parts = Path(path).parts
    for part in reversed(parts):
        if part.startswith("online_capture_"):
            return part
    return ""


def load_call_ledger(row: dict[str, str]) -> dict[str, int]:
    entries = json.loads(row.get("fine_vlm_call_audit") or "[]")
    calls: dict[str, int] = defaultdict(int)
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        name = audit_capture_name(str(entry.get("path") or ""))
        if not name:
            raise RuntimeError(
                f"cannot map call audit path to an online capture: {entry!r}"
            )
        calls[name] += int(entry.get("calls_with_usage") or 0)
    expected = int(row.get("fine_inventory_verification_vlm_calls") or 0)
    actual = sum(calls.values())
    if actual != expected:
        raise RuntimeError(
            f"{row['episode_id']}: call audit sums to {actual}, expected {expected}"
        )
    return dict(calls)


def ordered_transactions(
    state: dict[str, Any],
    calls_by_capture: dict[str, int],
) -> list[dict[str, Any]]:
    records = state.get("records")
    if not isinstance(records, dict):
        raise RuntimeError("online state has no records mapping")
    ordered: list[dict[str, Any]] = []
    seen_capture_names: set[str] = set()
    for ledger_id, source in records.items():
        if not isinstance(source, dict):
            continue
        record = copy.deepcopy(source)
        capture_dir = Path(str(record.get("capture_dir") or ""))
        capture_name = capture_dir.name
        if not capture_name:
            capture_name = f"online_{str(ledger_id)}"
        if capture_name in seen_capture_names:
            raise RuntimeError(f"duplicate capture directory in ledger: {capture_name}")
        seen_capture_names.add(capture_name)
        record["_ledger_id"] = str(ledger_id)
        record["_capture_name"] = capture_name
        record["_calls"] = int(calls_by_capture.get(capture_name, 0))
        ordered.append(record)
    unused = set(calls_by_capture) - seen_capture_names
    if unused:
        raise RuntimeError(f"call-audit captures absent from online state: {sorted(unused)}")
    ordered.sort(
        key=lambda item: (
            int(item.get("source_frame", -1)),
            str(item["_ledger_id"]),
        )
    )
    return ordered


def select_transaction_prefix(
    transactions: Iterable[dict[str, Any]],
    budget: int | None,
) -> dict[str, Any]:
    """Select fully committed transactions before a hard call limit.

    If the next transaction would cross the limit, its partial calls are
    charged up to the limit but its graph is not committed.
    """

    selected: list[dict[str, Any]] = []
    committed_calls = 0
    total_calls = 0
    truncated_before: str | None = None
    all_transactions = list(transactions)
    for record in all_transactions:
        calls = int(record.get("_calls") or 0)
        if calls < 0:
            raise ValueError("transaction call counts cannot be negative")
        if budget is not None and total_calls + calls > budget:
            truncated_before = str(record.get("_ledger_id") or "")
            total_calls = budget
            break
        total_calls += calls
        committed_calls += calls
        selected.append(record)
    if budget is not None:
        total_calls = min(total_calls, budget)
    return {
        "records": selected,
        "charged_calls": total_calls,
        "committed_calls": committed_calls,
        "truncated_before": truncated_before,
        "all_transactions_consumed": len(selected) == len(all_transactions),
    }


def copy_scene_graph_inputs(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name in (
        "scene_graph.json",
        "scene_objects.json",
        "persistent_scene_objects.json",
        "scene_objects.pkl",
    ):
        source_path = source / name
        if source_path.is_file():
            shutil.copy2(source_path, destination / name)
    if not (destination / "scene_graph.json").is_file():
        raise FileNotFoundError(source / "scene_graph.json")
    if not (destination / "scene_objects.json").is_file():
        raise FileNotFoundError(source / "scene_objects.json")


def copy_capture_evidence(source: Path, destination: Path) -> None:
    relation_source = source / "local_relation_mllm"
    relation_destination = destination / "local_relation_mllm"
    relation_destination.mkdir(parents=True, exist_ok=True)
    for source_path in relation_source.iterdir():
        if source_path.is_file() and (
            source_path.suffix.lower() == ".json"
            or source_path.name == "local_scene_graph_overlay.png"
        ):
            shutil.copy2(source_path, relation_destination / source_path.name)
    required = (
        "local_scene_graph.json",
        "mllm_full_image_inventory.json",
        "mllm_api_usage_summary.json",
    )
    for name in required:
        if not (relation_destination / name).is_file():
            raise FileNotFoundError(relation_source / name)


def link_existing_replays(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    if not source.is_dir():
        return
    for replay_dir in source.iterdir():
        if replay_dir.is_dir():
            (destination / replay_dir.name).symlink_to(
                replay_dir.resolve(),
                target_is_directory=True,
            )


def replay_args(
    *,
    config: dict[str, Any],
    episode: Path,
    scene_graph_dir: Path,
    output_dir: Path,
) -> argparse.Namespace:
    inspection = config.get("inspection") or {}
    fixture_classes = ",".join(
        str(item) for item in inspection.get("target_fixture_classes") or []
    )

    def rooted(value: str) -> str:
        path = Path(value).expanduser()
        return str(path if path.is_absolute() else (ROOT / path).resolve())

    return argparse.Namespace(
        mapping_dir=str((episode / "02_mapping").resolve()),
        scene_graph_dir=str(scene_graph_dir.resolve()),
        output_dir=str(output_dir.resolve()),
        inspection_capture_root=str(
            (episode / "01_capture/inspection_captures").resolve()
        ),
        capture_match_max_center_distance_m=float(
            inspection.get("capture_match_max_center_distance_m", 1.0)
        ),
        capture_match_min_bbox_overlap_ratio=float(
            inspection.get("capture_match_min_bbox_overlap_ratio", 0.25)
        ),
        min_capture_width=int(inspection.get("capture_width", 1920)),
        min_capture_height=int(inspection.get("capture_height", 1080)),
        require_support_view_contract=bool(
            inspection.get("require_support_view_contract", False)
        ),
        fixture_classes=fixture_classes,
        max_targets=int(inspection.get("max_targets", 0)),
        continue_on_error=False,
        dovsg_root=rooted(
            str(inspection.get("dovsg_root") or ROOT.parent / "dovsg/DovSG")
        ),
        local_classes=rooted(
            str(
                inspection.get("class_file")
                or "configs/scene_graph/july_demo_fine_grained_classes.txt"
            )
        ),
        local_taxonomy=rooted(
            str(
                inspection.get("taxonomy")
                or "configs/scene_graph/july_demo_keyword_taxonomy.yaml"
            )
        ),
        inventory_model=str(
            inspection.get("inventory_model") or "qwen3-vl-flash"
        ),
        crop_model=str(inspection.get("crop_model") or "qwen3-vl-flash"),
        base_url=str(inspection.get("base_url") or ""),
        inventory_review_passes=int(
            inspection.get("inventory_review_passes", 1)
        ),
        box_threshold=float(inspection.get("box_threshold", 0.18)),
        text_threshold=float(inspection.get("text_threshold", 0.18)),
        local_min_confidence=float(
            inspection.get("local_min_confidence", 0.12)
        ),
        device="cpu",
    )


@contextlib.contextmanager
def no_api_credentials() -> Iterable[None]:
    names = (
        "DASHSCOPE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "DEEPSEEK_API_KEY",
    )
    previous = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ.pop(name, None)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def reconstruct_graph(
    *,
    episode: Path,
    config: dict[str, Any],
    original_state: dict[str, Any],
    selected_records: list[dict[str, Any]],
    scratch_root: Path | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    fine_root = episode / "07_incremental_runs/fine_inspection"
    with tempfile.TemporaryDirectory(
        prefix=f"fine_call_budget_{episode.name}_",
        dir=str(scratch_root) if scratch_root is not None else None,
    ) as temporary:
        temp_root = Path(temporary)
        temp_scene_graph = temp_root / "scene_graph"
        temp_output = temp_root / "fine_inspection"
        temp_output.mkdir(parents=True)
        copy_scene_graph_inputs(episode / "03_scene_graph", temp_scene_graph)
        link_existing_replays(
            fine_root / "reconciled_replay_sources",
            temp_output / "reconciled_replay_sources",
        )

        filtered_state = copy.deepcopy(original_state)
        filtered_records: dict[str, Any] = {}
        last_completed_source: Path | None = None
        for source_record in selected_records:
            record = copy.deepcopy(source_record)
            ledger_id = str(record.pop("_ledger_id"))
            capture_name = str(record.pop("_capture_name"))
            record.pop("_calls", None)
            if record.get("status") == "completed":
                original_capture = Path(str(record.get("capture_dir") or ""))
                temp_capture = temp_output / "local_captures" / capture_name
                copy_capture_evidence(original_capture, temp_capture)
                record["capture_dir"] = str(temp_capture)
                record["local_scene_graph_path"] = str(
                    temp_capture
                    / "local_relation_mllm/local_scene_graph.json"
                )
                online_graph = (
                    original_capture
                    / "total_scene_graph/total_scene_graph.json"
                )
                if online_graph.is_file():
                    last_completed_source = online_graph
            filtered_records[ledger_id] = record
        filtered_state["records"] = filtered_records
        write_json(
            temp_output / "online_fine_inspection_state.json",
            filtered_state,
        )
        if last_completed_source is not None:
            online_runtime = temp_output / "online_runtime"
            online_runtime.mkdir(parents=True)
            shutil.copy2(
                last_completed_source,
                online_runtime / "total_scene_graph_latest.json",
            )

        args = replay_args(
            config=config,
            episode=episode,
            scene_graph_dir=temp_scene_graph,
            output_dir=temp_output,
        )
        replay_log = io.StringIO()
        with no_api_credentials(), contextlib.redirect_stdout(replay_log):
            replay.reconcile_online_results(args)
        graph_path = temp_output / "total_scene_graph_latest.json"
        if not graph_path.is_file():
            coarse_graph = load_json(temp_scene_graph / "scene_graph.json")
            graph = coarse_graph
        else:
            graph = load_json(graph_path)
        summary = load_json(
            temp_output / "simulated_fine_inspection_summary.json"
        )
        summary["_replay_log_tail"] = replay_log.getvalue().splitlines()[-20:]
        return graph, summary


def evaluate_graph(
    *,
    episode: Path,
    config: dict[str, Any],
    graph: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    coarse_graph = load_json(episode / "03_scene_graph/scene_graph.json")
    refreshed, refresh_audit = refresh_global_parent_geometry(
        graph,
        coarse_graph,
    )
    sanitized, sanitization = sanitize_fine_scene_graph(refreshed)
    experiment_summary = load_json(
        episode / "06_evaluation/experiment_summary.json"
    )
    coarse_matches = (
        (experiment_summary.get("metrics") or {}).get("matches") or []
    )
    fine_gt = load_json(episode / "04_ground_truth/fine_scene_graph_gt.json")
    inspection = config.get("inspection") or {}
    evaluation = config.get("evaluation") or {}
    taxonomy_path = Path(str(inspection.get("taxonomy") or ""))
    if not taxonomy_path.is_absolute():
        taxonomy_path = ROOT / taxonomy_path
    aliases = (
        load_taxonomy_aliases(taxonomy_path)
        if taxonomy_path.is_file()
        else {}
    )
    metrics = evaluate_fine_grained_scene_graph(
        sanitized,
        fine_gt,
        coarse_matches=coarse_matches,
        inspected_predicted_parent_ids=None,
        class_aliases=aliases,
        max_center_distance_m=float(
            evaluation.get("fine_max_center_distance_m", 0.50)
        ),
    )
    audit = {
        "finalized_parent_geometry_refresh": refresh_audit,
        "sanitization": sanitization,
    }
    return metrics, audit


def mean_sd(values: Iterable[float]) -> dict[str, float]:
    items = list(values)
    return {
        "mean": statistics.fmean(items) if items else 0.0,
        "sample_sd": statistics.stdev(items) if len(items) > 1 else 0.0,
    }


def paired_summary(
    per_run: list[dict[str, Any]],
    budgets: tuple[int, ...],
) -> dict[str, Any]:
    aggregate: dict[str, Any] = {}
    by_key = {
        (int(item["seed"]), str(item["policy"]), int(item["budget"])): item
        for item in per_run
        if item["budget"] != "terminal"
    }
    for budget in budgets:
        aggregate[str(budget)] = {}
        for policy in ACTIVE_POLICIES:
            rows = [
                by_key[(seed, policy, budget)]
                for seed in sorted(
                    {
                        key[0]
                        for key in by_key
                        if key[1] == policy and key[2] == budget
                    }
                )
            ]
            aggregate[str(budget)][policy] = {
                "fine_f1": mean_sd(float(row["fine_f1"]) for row in rows),
                "fine_precision": mean_sd(
                    float(row["fine_precision"]) for row in rows
                ),
                "fine_recall": mean_sd(
                    float(row["fine_recall"]) for row in rows
                ),
                "committed_calls": mean_sd(
                    float(row["committed_calls"]) for row in rows
                ),
                "seeds": len(rows),
            }
        combined = {
            seed: by_key[(seed, "combined", budget)]
            for seed in {
                key[0]
                for key in by_key
                if key[1] == "combined" and key[2] == budget
            }
        }
        for baseline in ("uncertainty_only", "proximity_only"):
            differences = []
            wins = ties = losses = 0
            for seed, combined_row in sorted(combined.items()):
                baseline_row = by_key[(seed, baseline, budget)]
                difference = float(combined_row["fine_f1"]) - float(
                    baseline_row["fine_f1"]
                )
                differences.append(difference)
                if difference > 1.0e-12:
                    wins += 1
                elif difference < -1.0e-12:
                    losses += 1
                else:
                    ties += 1
            aggregate[str(budget)][f"combined_minus_{baseline}"] = {
                **mean_sd(differences),
                "wins": wins,
                "ties": ties,
                "losses": losses,
            }
    return aggregate


def run(args: argparse.Namespace) -> dict[str, Any]:
    budgets = parse_budgets(args.budgets)
    formal_csv = Path(args.formal_csv).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    scratch_root = (
        Path(args.scratch_root).expanduser().resolve()
        if args.scratch_root
        else None
    )
    if scratch_root is not None:
        scratch_root.mkdir(parents=True, exist_ok=True)
    rows = [
        row
        for row in csv.DictReader(formal_csv.open(encoding="utf-8"))
        if row.get("phase") == "formal"
        and row.get("policy") in ACTIVE_POLICIES
    ]
    per_run: list[dict[str, Any]] = []
    terminal_checks: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows, start=1):
        episode = Path(row["episode_dir"]).expanduser().resolve()
        config_path = Path(row["config"]).expanduser().resolve()
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        state_path = (
            episode
            / "07_incremental_runs/fine_inspection"
            / "online_fine_inspection_state.json"
        )
        state = load_json(state_path)
        calls = load_call_ledger(row)
        transactions = ordered_transactions(state, calls)
        expected_calls = int(row["fine_inventory_verification_vlm_calls"])
        terminal_selection = select_transaction_prefix(transactions, None)
        if int(terminal_selection["committed_calls"]) != expected_calls:
            raise RuntimeError(
                f"{row['episode_id']}: terminal ledger calls do not match formal CSV"
            )
        requested_points: list[tuple[str | int, dict[str, Any]]] = [
            (budget, select_transaction_prefix(transactions, budget))
            for budget in budgets
        ]
        requested_points.append(("terminal", terminal_selection))
        point_results: dict[str | int, dict[str, Any]] = {}
        for budget, selection in requested_points:
            cache_key = (
                tuple(
                    str(record.get("_ledger_id"))
                    for record in selection["records"]
                ),
                int(selection["committed_calls"]),
            )
            reused = next(
                (
                    result
                    for result in point_results.values()
                    if result["_cache_key"] == cache_key
                ),
                None,
            )
            if reused is None:
                graph, replay_summary = reconstruct_graph(
                    episode=episode,
                    config=config,
                    original_state=state,
                    selected_records=selection["records"],
                    scratch_root=scratch_root,
                )
                metrics, graph_audit = evaluate_graph(
                    episode=episode,
                    config=config,
                    graph=graph,
                )
                result = {
                    "_cache_key": cache_key,
                    "metrics": metrics,
                    "graph_audit": graph_audit,
                    "replay_summary": replay_summary,
                }
            else:
                result = reused
            point_results[budget] = result
            node = result["metrics"]["node_detection"]
            per_run.append(
                {
                    "episode_id": row["episode_id"],
                    "episode_dir": str(episode),
                    "seed": int(row["seed"]),
                    "policy": row["policy"],
                    "budget": budget,
                    "charged_calls": int(selection["charged_calls"]),
                    "committed_calls": int(selection["committed_calls"]),
                    "committed_transactions": len(selection["records"]),
                    "completed_transactions": sum(
                        record.get("status") == "completed"
                        for record in selection["records"]
                    ),
                    "failed_transactions": sum(
                        record.get("status") == "failed"
                        for record in selection["records"]
                    ),
                    "truncated_before": selection["truncated_before"],
                    "fine_precision": float(node["precision"]),
                    "fine_recall": float(node["recall"]),
                    "fine_f1": float(node["f1"]),
                    "matched_fine_nodes": int(node["true_positive"]),
                    "predicted_fine_nodes": int(node["predicted"]),
                    "ground_truth_fine_nodes": int(node["expected"]),
                    "ground_truth_used_by_algorithm": False,
                    "new_model_calls": 0,
                }
            )
        terminal_node = point_results["terminal"]["metrics"]["node_detection"]
        official = load_json(
            episode / "06_evaluation/fine_grained_metrics.json"
        )["node_detection"]
        f1_match = math.isclose(
            float(terminal_node["f1"]),
            float(official["f1"]),
            rel_tol=0.0,
            abs_tol=1.0e-12,
        )
        pr_match = all(
            math.isclose(
                float(terminal_node[name]),
                float(official[name]),
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
            for name in ("precision", "recall")
        )
        count_match = all(
            int(terminal_node[name]) == int(official[name])
            for name in (
                "true_positive",
                "predicted",
                "expected",
            )
        )
        terminal_checks.append(
            {
                "episode_id": row["episode_id"],
                "seed": int(row["seed"]),
                "policy": row["policy"],
                "calls_match": (
                    int(terminal_selection["committed_calls"])
                    == expected_calls
                ),
                "precision_recall_match": pr_match,
                "f1_match": f1_match,
                "counts_match": count_match,
                "passed": bool(f1_match and pr_match and count_match),
                "reconstructed": terminal_node,
                "official": official,
            }
        )
        print(
            f"[{row_index:02d}/{len(rows)}] seed={row['seed']} "
            f"policy={row['policy']} terminal_match="
            f"{terminal_checks[-1]['passed']}",
            flush=True,
        )
    passed = all(item["passed"] and item["calls_match"] for item in terminal_checks)
    if not passed:
        write_json(output_dir / "terminal_consistency.json", terminal_checks)
        raise RuntimeError(
            "terminal consistency failed; refusing to publish budget results"
        )
    aggregate = paired_summary(per_run, budgets)
    result = {
        "schema_version": "dream/active_fine_call_budget_audit/v1",
        "protocol": {
            "policies": list(ACTIVE_POLICIES),
            "seeds": sorted({int(row["seed"]) for row in rows}),
            "budgets": list(budgets),
            "transaction_rule": (
                "chronological online ledger; failed calls are charged; "
                "a transaction commits only if all of its calls fit; "
                "stored local graphs are reconciled to the final coarse graph"
            ),
            "reconciliation_api_calls": 0,
            "ground_truth_used_by_algorithm": False,
            "formal_csv": str(formal_csv),
            "formal_csv_sha256": sha256(formal_csv),
        },
        "terminal_consistency": {
            "passed": True,
            "checked_runs": len(terminal_checks),
            "checks": terminal_checks,
        },
        "aggregate": aggregate,
        "per_run": per_run,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "active_fine_call_budget_audit.json", result)
    with (output_dir / "active_fine_call_budget_per_run.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fieldnames = list(per_run[0])
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_run)
    write_json(output_dir / "terminal_consistency.json", terminal_checks)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-csv", default=str(DEFAULT_FORMAL_CSV))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument(
        "--budgets",
        default=",".join(str(value) for value in DEFAULT_BUDGETS),
    )
    parser.add_argument(
        "--scratch-root",
        default="",
        help="Optional temporary-work directory; original episodes stay read-only.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
