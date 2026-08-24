#!/usr/bin/env python3
"""Freeze the shared-replay comparison on the paper's reported episodes.

The aggregation is intentionally explicit: every scene--seed source is named
below, so the Hotel seed-17 replay cannot silently fall back to the earlier
audit episode.  The script only reads per-episode ``baseline_summary.json``
files and writes a versioned aggregate, per-run CSV, scene breakdown, LaTeX
table, and SHA-256 manifest.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = (
    REPO_ROOT
    / "DREAM"
    / "experiment_matrices"
    / "aaai27_shared_replay_selected_20260729_v1"
)

METHODS = (
    "pbd_ag",
    "dynamem",
    "conceptgraphs",
    "static_only",
    "online_remap",
    "append_only",
    "last_observation",
)

DISPLAY_NAMES = {
    "pbd_ag": "PBD-AG",
    "dynamem": "DynaMem-adapted",
    "conceptgraphs": "ConceptGraphs-adapted",
    "static_only": "Static-only",
    "online_remap": "Online remap",
    "append_only": "Append-only",
    "last_observation": "Last observation",
}

METRICS = (
    "precision",
    "recall",
    "f1",
    "center_error_m",
    "count_mae",
)


def episode_path(scene: str, episode: str, suffix: str) -> Path:
    return (
        REPO_ROOT
        / "DREAM"
        / "simulated experiments"
        / scene
        / episode
        / suffix
    )


SELECTED_SOURCES: tuple[dict[str, Any], ...] = (
    *(
        {
            "scene": "gates_bedroom",
            "scene_label": "Gates",
            "seed": seed,
            "episode": (
                f"gates_bedroom_ours_seed{seed:03d}_aaai27_"
                "frozen_v11_600cap_full_vlm"
            ),
            "summary": episode_path(
                "gates_bedroom",
                (
                    f"gates_bedroom_ours_seed{seed:03d}_aaai27_"
                    "frozen_v11_600cap_full_vlm"
                ),
                "05_baselines/paper_replay_v11/baseline_summary.json",
            ),
        }
        for seed in (7, 17, 27)
    ),
    {
        "scene": "hotel_suite_large",
        "scene_label": "Hotel",
        "seed": 7,
        "episode": "hotel_suite_large_ours_seed007_aaai27_frozen_v11_600cap_full_vlm",
        "summary": episode_path(
            "hotel_suite_large",
            "hotel_suite_large_ours_seed007_aaai27_frozen_v11_600cap_full_vlm",
            "05_baselines/paper_replay_v11/baseline_summary.json",
        ),
    },
    {
        "scene": "hotel_suite_large",
        "scene_label": "Hotel",
        "seed": 17,
        "episode": "hotel_suite_large_ours_seed017_aaai27_v11_600cap_full_vlm_rerun01",
        "summary": episode_path(
            "hotel_suite_large",
            "hotel_suite_large_ours_seed017_aaai27_v11_600cap_full_vlm_rerun01",
            "08_paper_baselines/selected_replay_v13/baseline_summary.json",
        ),
    },
    {
        "scene": "hotel_suite_large",
        "scene_label": "Hotel",
        "seed": 27,
        "episode": "hotel_suite_large_ours_seed027_aaai27_frozen_v11_600cap_full_vlm",
        "summary": episode_path(
            "hotel_suite_large",
            "hotel_suite_large_ours_seed027_aaai27_frozen_v11_600cap_full_vlm",
            "05_baselines/paper_replay_v11/baseline_summary.json",
        ),
    },
    *(
        {
            "scene": "Benevolence_1_int",
            "scene_label": "Benevolence",
            "seed": seed,
            "episode": (
                f"Benevolence_1_int_ours_seed{seed:03d}_aaai27_"
                "scene_frozen_v12_600cap_full_vlm"
            ),
            "summary": episode_path(
                "Benevolence_1_int",
                (
                    f"Benevolence_1_int_ours_seed{seed:03d}_aaai27_"
                    "scene_frozen_v12_600cap_full_vlm"
                ),
                "08_paper_baselines/v12_sixclass_replay/baseline_summary.json",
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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_stats(values: list[float]) -> tuple[float, float]:
    if len(values) < 2:
        raise ValueError("sample standard deviation needs at least two values")
    return mean(values), stdev(values)


def load_rows() -> tuple[list[dict[str, Any]], list[Path]]:
    rows: list[dict[str, Any]] = []
    sources: list[Path] = []
    seen_scene_seed: set[tuple[str, int]] = set()

    for selected in SELECTED_SOURCES:
        path = Path(selected["summary"])
        payload = read_json(path)
        assert payload["schema_version"] == "pbd-ag/baseline-summary/v1"
        assert payload["fairness"]["posed_rgbd_shared"] is True
        assert payload["fairness"]["ground_truth_used_by_algorithms"] is False
        assert Path(payload["episode"]).name == selected["episode"]
        scene_seed = (str(selected["scene"]), int(selected["seed"]))
        assert scene_seed not in seen_scene_seed
        seen_scene_seed.add(scene_seed)

        for method in METHODS:
            item = payload["methods"][method]
            assert item["paper_grade"] is True
            assert item["observation_source"] == "raw_fixture_candidates"
            detection = item["node_detection"]
            center = item["center_error_m"]
            rows.append(
                {
                    "scene": selected["scene"],
                    "scene_label": selected["scene_label"],
                    "seed": int(selected["seed"]),
                    "episode": selected["episode"],
                    "method": method,
                    "display_name": DISPLAY_NAMES[method],
                    "precision": float(detection["precision"]),
                    "recall": float(detection["recall"]),
                    "f1": float(detection["f1"]),
                    "center_error_m": float(center["mean"]),
                    "count_mae": float(item["count_mae"]),
                    "true_positive": int(detection["true_positive"]),
                    "predicted": int(detection["predicted"]),
                    "expected": int(detection["expected"]),
                    "source": str(path.resolve()),
                }
            )
        sources.append(path)

    assert len(seen_scene_seed) == 9
    assert len(rows) == 9 * len(METHODS)
    return rows, sources


def aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(row)

    output: list[dict[str, Any]] = []
    for method in METHODS:
        method_rows = grouped[method]
        assert len(method_rows) == 9
        item: dict[str, Any] = {
            "method": method,
            "display_name": DISPLAY_NAMES[method],
            "runs": 9,
        }
        for metric in METRICS:
            metric_mean, metric_std = sample_stats(
                [float(row[metric]) for row in method_rows]
            )
            item[f"{metric}_mean"] = metric_mean
            item[f"{metric}_std"] = metric_std
        output.append(item)
    return output


def scene_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        grouped[(row["scene_label"], row["method"])].append(float(row["f1"]))

    output: list[dict[str, Any]] = []
    for scene_label in ("Gates", "Hotel", "Benevolence"):
        for method in METHODS:
            values = grouped[(scene_label, method)]
            assert len(values) == 3
            value_mean, value_std = sample_stats(values)
            output.append(
                {
                    "scene": scene_label,
                    "method": method,
                    "display_name": DISPLAY_NAMES[method],
                    "seeds": "7,17,27",
                    "f1_mean": value_mean,
                    "f1_std": value_std,
                }
            )
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tex_value(value: float, std: float) -> str:
    return (
        f"{value:.3f}".lstrip("0")
        + "$\\pm$"
        + f"{std:.3f}".lstrip("0")
    )


def write_latex(path: Path, aggregate: list[dict[str, Any]]) -> None:
    by_method = {item["method"]: item for item in aggregate}
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{\textbf{Fixture-memory comparison under shared evidence.} "
        r"All methods are evaluated on the same selected scene--seed episodes "
        r"and proposal-derived fixture observations. Values are "
        r"mean$\pm$sample standard deviation over nine runs.}",
        r"\label{tab:shared_replay}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{6.0pt}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Method & P$\uparrow$ & R$\uparrow$ & F1$\uparrow$ & "
        r"Err.\,[m]$\downarrow$ & MAE$\downarrow$\\",
        r"\midrule",
    ]
    for index, method in enumerate(METHODS):
        item = by_method[method]
        if index == 1:
            lines.extend(
                [
                    r"\midrule",
                    r"\multicolumn{6}{l}{\emph{External adapted controls}}\\[-1pt]",
                ]
            )
        elif index == 3:
            lines.extend(
                [
                    r"\midrule",
                    r"\multicolumn{6}{l}{\emph{Internal update controls}}\\[-1pt]",
                ]
            )
        name = DISPLAY_NAMES[method]
        if method == "pbd_ag":
            name = rf"\textbf{{{name}}}"
        values = [
            tex_value(
                float(item[f"{metric}_mean"]),
                float(item[f"{metric}_std"]),
            )
            for metric in METRICS
        ]
        lines.append(f"{name} & " + " & ".join(values) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_frozen_result(
    path: Path,
    aggregate: list[dict[str, Any]],
    scenes: list[dict[str, Any]],
    sources: list[Path],
) -> None:
    by_method = {item["method"]: item for item in aggregate}
    scene_lookup = {
        (item["scene"], item["method"]): item for item in scenes
    }
    lines = [
        "# Frozen selected-episode shared-replay result",
        "",
        "- Generated: `2026-07-29`",
        "- Runs: `3 scenes x 3 seeds = 9`",
        "- Hotel seed 17: accepted `rerun01` episode used in Table 1",
        "- Observation source: `raw_fixture_candidates`",
        "- Ground truth is used only after prediction for evaluation.",
        "",
        "## Nine-run aggregate",
        "",
        "| Method | P | R | F1 | Center error (m) | Count MAE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        item = by_method[method]
        lines.append(
            "| {name} | {p:.3f}±{ps:.3f} | {r:.3f}±{rs:.3f} | "
            "{f:.3f}±{fs:.3f} | {e:.3f}±{es:.3f} | {m:.3f}±{ms:.3f} |".format(
                name=DISPLAY_NAMES[method],
                p=item["precision_mean"],
                ps=item["precision_std"],
                r=item["recall_mean"],
                rs=item["recall_std"],
                f=item["f1_mean"],
                fs=item["f1_std"],
                e=item["center_error_m_mean"],
                es=item["center_error_m_std"],
                m=item["count_mae_mean"],
                ms=item["count_mae_std"],
            )
        )
    lines.extend(
        [
            "",
            "## External-control F1 by scene",
            "",
            "| Method | Gates | Hotel | Benevolence | Nine-run aggregate |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method in ("pbd_ag", "dynamem", "conceptgraphs"):
        item = by_method[method]
        cells = []
        for scene in ("Gates", "Hotel", "Benevolence"):
            scene_item = scene_lookup[(scene, method)]
            cells.append(
                f"{scene_item['f1_mean']:.3f}±{scene_item['f1_std']:.3f}"
            )
        lines.append(
            f"| {DISPLAY_NAMES[method]} | "
            + " | ".join(cells)
            + f" | {item['f1_mean']:.3f}±{item['f1_std']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Source summaries",
            "",
            *[f"- `{source.resolve()}`" for source in sources],
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, sources = load_rows()
    aggregate = aggregate_rows(rows)
    scenes = scene_rows(rows)

    per_run_path = OUTPUT_DIR / "shared_replay_per_run.csv"
    aggregate_path = OUTPUT_DIR / "shared_replay_aggregate.csv"
    scene_path = OUTPUT_DIR / "shared_replay_by_scene.csv"
    table_path = OUTPUT_DIR / "shared_replay_table.tex"
    frozen_path = OUTPUT_DIR / "FROZEN_RESULT.md"

    write_csv(per_run_path, rows)
    write_csv(aggregate_path, aggregate)
    write_csv(scene_path, scenes)
    write_latex(table_path, aggregate)
    write_frozen_result(frozen_path, aggregate, scenes, sources)

    output_paths = [
        per_run_path,
        aggregate_path,
        scene_path,
        table_path,
        frozen_path,
    ]
    manifest = {
        "schema_version": "pbd-ag/selected-shared-replay/v1",
        "selection_policy": (
            "The same reported scene--seed episodes are used for PBD-AG and "
            "all controls; Hotel seed 17 is the accepted rerun01."
        ),
        "methods": list(METHODS),
        "sources": [
            {"path": str(path.resolve()), "sha256": sha256(path)}
            for path in sources
        ],
        "outputs": [
            {"path": str(path.resolve()), "sha256": sha256(path)}
            for path in output_paths
        ],
        "generator": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256(Path(__file__).resolve()),
        },
    }
    manifest_path = OUTPUT_DIR / "reproducibility_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(aggregate_path)
    print(scene_path)
    print(table_path)
    print(frozen_path)
    print(manifest_path)


if __name__ == "__main__":
    main()
