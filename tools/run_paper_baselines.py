#!/usr/bin/env python3
"""Prepare, run, and evaluate PBD-AG paper baselines."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.paper_baselines import BASELINES, evaluate_prediction, prepare_episode_protocol, run_memory_baseline  # noqa: E402
from dream.paper_baselines.memory import SUPPORTED_MEMORY_METHODS  # noqa: E402
from dream.paper_baselines.registry import registry_payload  # noqa: E402


DEFAULT_METHODS = [
    "dynamem",
    "conceptgraphs",
    "static_only",
    "online_remap",
    "append_only",
    "last_observation",
    "no_calibration",
    "pbd_ag",
]


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected object: {path}")
    return payload


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_summary_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# PBD-AG Baseline 重放汇总",
        "",
        f"- Episode: `{summary['episode']}`",
        "- 以下离线结果共用同一 posed RGB-D 派生观测流，GT 仅在推理结束后评测。",
        "- VLFM 等主动策略必须重新运行仿真，不能用固定轨迹离线分数替代。",
        "",
        "| 方法 | 复现等级 | 论文使用范围 | Precision | Recall | F1 | Center Mean/m | Count MAE |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in summary["methods"].items():
        detection = item["node_detection"]
        center = item["center_error_m"].get("mean")
        fidelity = str(item.get("fidelity") or "unknown")
        if not item.get("paper_grade"):
            paper_scope = "仅框架检查"
        elif fidelity == "official":
            paper_scope = "主 Baseline 表"
        elif fidelity == "adapted_core":
            paper_scope = "机制对照表（非官方）"
        elif name == "pbd_ag":
            paper_scope = "本文方法"
        else:
            paper_scope = "内部消融表"
        lines.append(
            "| {name} | {fidelity} | {paper_scope} | {precision:.3f} | {recall:.3f} | {f1:.3f} | {center} | {mae:.3f} |".format(
                name=name,
                fidelity=fidelity,
                paper_scope=paper_scope,
                precision=float(detection.get("precision") or 0.0),
                recall=float(detection.get("recall") or 0.0),
                f1=float(detection.get("f1") or 0.0),
                center="-" if center is None else f"{float(center):.3f}",
                mae=float(item.get("count_mae") or 0.0),
            )
        )
    lines.extend(
        [
            "",
            "## 复现等级",
            "",
            "- `official`: 固定版本的上游代码与上游模型直接运行。",
            "- `adapted_core`: 保留论文核心更新/关联机制，但输入输出接入统一协议。",
            "- `native`: 本项目内部消融或提出方法。",
            "- `adapted_core` 只能作为注明实现范围的机制对照，不能写成官方端到端复现结果。",
            "- 旧 episode 若没有原始候选，`no_calibration` 会明确标记为不可用于论文。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def split_names(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def infer_classes(ground_truth: dict[str, Any]) -> list[str]:
    return sorted(
        {
            str(node.get("class_name") or "").strip().lower()
            for node in (ground_truth.get("nodes") or {}).values()
            if str(node.get("class_name") or "").strip().lower() not in {"", "floor"}
        }
    )


def infer_observation_classes(path: Path) -> list[str]:
    labels: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        for observation in json.loads(line).get("observations", []):
            label = str(observation.get("class_name") or "").strip().lower()
            if label and label != "floor":
                labels.add(label)
    return sorted(labels)


def write_official_backend_materials(protocol: Any) -> dict[str, Any]:
    official = protocol.output_dir / "official_backends"
    official.mkdir(parents=True, exist_ok=True)
    concept_root = protocol.conceptgraphs_root
    concept_script = official / "run_conceptgraphs_official.sh"
    concept_script.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
: "${CONCEPTGRAPHS_ROOT:?Set CONCEPTGRAPHS_ROOT to the pinned official checkout}"
: "${GSA_PATH:?Set GSA_PATH to the pinned Grounded-Segment-Anything checkout}"
DATASET_ROOT="$(cd "$(dirname "$0")/../protocol/conceptgraphs_dataset" && pwd)"
CONFIG="${DATASET_ROOT}/dream_realsense_config.yaml"
cd "${CONCEPTGRAPHS_ROOT}/conceptgraph"
python scripts/generate_gsa_results.py \\
  --dataset_root "${DATASET_ROOT}" \\
  --dataset_config "${CONFIG}" \\
  --scene_id scene \\
  --class_set ram \\
  --desired_height 360 \\
  --desired_width 640 \\
  --box_threshold 0.2 \\
  --text_threshold 0.2 \\
  --stride 1 \\
  --add_bg_classes \\
  --accumu_classes \\
  --exp_suffix pbd_ag_withbg_allclasses
python slam/cfslam_pipeline_batch.py \\
  dataset_root="${DATASET_ROOT}" \\
  dataset_config="${CONFIG}" \\
  scene_id=scene stride=1 spatial_sim_type=overlap \\
  mask_conf_threshold=0.25 match_method=sim_sum sim_threshold=1.2 \\
  dbscan_eps=0.1 gsa_variant=ram_pbd_ag_withbg_allclasses skip_bg=False \\
  max_bbox_area_ratio=0.5 save_suffix=pbd_ag_official
""",
        encoding="utf-8",
    )
    concept_script.chmod(0o755)
    plan = {
        "schema_version": "pbd-ag/official-baseline-plan/v1",
        "registry": registry_payload(),
        "dynamem": {
            "input": str(protocol.frame_manifest),
            "status": "pinned_source_and_canonical_rgbd_ready",
            "execution": str(ROOT / "tools" / "run_official_dynamem_replay.py"),
            "note": "The Stretch robot app is not used because this benchmark replays posed RGB-D offline.",
        },
        "conceptgraphs": {
            "dataset_root": str(concept_root),
            "config": str(protocol.conceptgraphs_config),
            "command": str(concept_script),
        },
        "vlfm": {
            "status": "policy_adapter_ready",
            "requirement": "Run a fresh simulation rollout with the shared frontier set and official BLIP2-ITM scores.",
            "offline_existing_trajectory_is_not_a_fair_active_baseline": True,
        },
    }
    atomic_json(official / "official_execution_plan.json", plan)
    return plan


def pbd_prediction(episode: Path) -> dict[str, Any]:
    candidates = [
        episode / "03_scene_graph" / "scene_graph.json",
        episode / "03_scene_graph" / "total_scene_graph_latest.json",
        episode / "02_mapping" / "fixture_scene_graph_latest.json",
    ]
    for path in candidates:
        if path.is_file():
            return read_json(path)
    raise FileNotFoundError("no PBD-AG scene graph found in episode")


def run_methods(
    episode: Path,
    methods: list[str],
    *,
    classes: list[str] | None,
    association_distance_m: float,
    max_center_distance_m: float,
    require_paper_grade: bool,
    output_dir: Path | None = None,
    max_frames: int | None = None,
) -> dict[str, Any]:
    protocol = prepare_episode_protocol(
        episode,
        output_dir=output_dir,
        max_frames=max_frames,
    )
    write_official_backend_materials(protocol)
    protocol_payload = read_json(protocol.protocol_manifest)
    observation_source = str((protocol_payload.get("observation_stream") or {}).get("source", "unknown"))
    ground_truth_path = episode / "04_ground_truth" / "scene_graph_gt.json"
    ground_truth = read_json(ground_truth_path)
    # The adapted memory protocol receives the common fixture-proposal stream,
    # so its default evaluation scope must be exactly those queried classes.
    # Callers running official end-to-end outputs should pass --classes.
    evaluated_classes = classes or infer_observation_classes(protocol.observation_stream)
    if not evaluated_classes:
        evaluated_classes = infer_classes(ground_truth)
    summaries: dict[str, Any] = {}
    for method in methods:
        if method not in BASELINES:
            raise ValueError(f"unknown method: {method}")
        method_dir = protocol.output_dir / method
        method_dir.mkdir(parents=True, exist_ok=True)
        if method == "pbd_ag":
            graph = pbd_prediction(episode)
            manifest = {
                "method": method,
                "fidelity": "native",
                "paper_grade": True,
                "ground_truth_used": False,
                "source": "episode_final_scene_graph",
            }
        elif method in SUPPORTED_MEMORY_METHODS:
            graph, manifest = run_memory_baseline(
                method,
                protocol.observation_stream,
                association_distance_m=association_distance_m,
            )
        else:
            raise ValueError(f"method is active-only and needs a fresh rollout: {method}")
        if method == "no_calibration" and observation_source != "raw_fixture_candidates":
            manifest["paper_grade"] = False
            manifest["limitations"] = (
                "Legacy episode lacks raw per-checkpoint candidates; rerun the simulator after this change "
                "for a valid no-calibration ablation."
            )
        manifest["observation_source"] = observation_source
        if require_paper_grade and not manifest.get("paper_grade"):
            raise RuntimeError(f"{method} produced a non-paper-grade run: {manifest}")
        prediction_path = method_dir / "scene_graph_prediction.json"
        atomic_json(prediction_path, graph)
        metrics = evaluate_prediction(
            graph,
            ground_truth,
            classes=evaluated_classes,
            max_center_distance_m=max_center_distance_m,
        )
        metrics_path = method_dir / "metrics.json"
        atomic_json(metrics_path, metrics)
        manifest.update(
            {
                "baseline_spec": BASELINES[method].to_dict(),
                "input_protocol": str(protocol.protocol_manifest),
                "prediction": str(prediction_path),
                "metrics": str(metrics_path),
                "evaluated_classes": evaluated_classes,
                "max_center_distance_m": max_center_distance_m,
            }
        )
        atomic_json(method_dir / "run_manifest.json", manifest)
        summaries[method] = {
            "fidelity": manifest["fidelity"],
            "paper_grade": bool(manifest.get("paper_grade")),
            "observation_source": observation_source,
            "node_detection": metrics["node_detection"],
            "center_error_m": metrics["center_error_m"],
            "count_mae": metrics["count_mae"],
            "output_dir": str(method_dir),
        }
    summary = {
        "schema_version": "pbd-ag/baseline-summary/v1",
        "episode": str(episode),
        "methods": summaries,
        "fairness": read_json(protocol.protocol_manifest)["fairness"],
        "active_baseline_note": "VLFM/nearest/random/frontier require fresh simulator rollouts and are not scored on this fixed trajectory.",
    }
    atomic_json(protocol.output_dir / "baseline_summary.json", summary)
    write_summary_markdown(protocol.output_dir / "baseline_summary_zh.md", summary)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-dir", type=Path, required=True)
    parser.add_argument(
        "--methods",
        default=",".join(DEFAULT_METHODS),
        help="Comma-separated memory/static methods. Active policies require fresh rollouts.",
    )
    parser.add_argument("--classes", default="", help="Comma-separated evaluation classes; default: GT classes")
    parser.add_argument("--association-distance-m", type=float, default=0.80)
    parser.add_argument("--max-center-distance-m", type=float, default=1.0)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--require-paper-grade", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Use only the first N frames, for example 20 for the shared smoke test.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    episode = args.episode_dir.expanduser().resolve()
    protocol = prepare_episode_protocol(
        episode,
        output_dir=args.output_dir,
        max_frames=args.max_frames,
    )
    plan = write_official_backend_materials(protocol)
    if args.prepare_only:
        print(json.dumps({"protocol": str(protocol.protocol_manifest), "official": plan}, ensure_ascii=False, indent=2))
        return
    summary = run_methods(
        episode,
        split_names(args.methods),
        classes=split_names(args.classes) or None,
        association_distance_m=args.association_distance_m,
        max_center_distance_m=args.max_center_distance_m,
        require_paper_grade=args.require_paper_grade,
        output_dir=args.output_dir,
        max_frames=args.max_frames,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
