#!/usr/bin/env python3
"""Run the July demo hybrid tabletop pipeline on the manual table image."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = ROOT / "debug/g1_manual_image_baseline/g1_20260713_141433_table/local_captures/manual_table_photo/rgb.jpg"
DEFAULT_GRAPH = ROOT / "relation_result/g1_20260713_141433_large/auto_0159"
DEFAULT_OUTPUT = ROOT / "debug/g1_qwen_hybrid_test/g1_20260713_141433_table"
DEFAULT_CLASSES = ROOT / "configs/scene_graph/july_demo_fine_grained_classes.txt"
DEFAULT_TAXONOMY = ROOT / "configs/scene_graph/july_demo_keyword_taxonomy.yaml"


def load_classes(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default=str(DEFAULT_IMAGE))
    parser.add_argument("--scene-graph-dir", default=str(DEFAULT_GRAPH))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--parent-id", default="table_1")
    parser.add_argument("--classes", default=str(DEFAULT_CLASSES))
    parser.add_argument("--taxonomy", default=str(DEFAULT_TAXONOMY))
    parser.add_argument("--model", default="qwen3-vl-flash", help="Crop verification model.")
    parser.add_argument("--inventory-model", default="qwen3-vl-flash", help="Whole-image inventory model.")
    parser.add_argument("--box-threshold", type=float, default=0.12, help="High-recall GroundingDINO box threshold.")
    parser.add_argument("--text-threshold", type=float, default=0.15, help="High-recall GroundingDINO text threshold.")
    parser.add_argument("--local-min-confidence", type=float, default=0.08, help="Minimum candidate confidence before Qwen verification.")
    parser.add_argument("--inventory-review-passes", type=int, default=1, help="Independent whole-image coverage review passes.")
    parser.add_argument("--base-url", default=os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"))
    parser.add_argument("--dry-run", action="store_true", help="Print the command without calling Qwen or loading vision models.")
    parser.add_argument("--no-open", action="store_true", help="Do not open the generated HTML visualization.")
    parser.add_argument("--keep-existing-output", action="store_true", help="Keep files from an earlier run in the capture directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image = Path(args.image).expanduser().resolve()
    graph_dir = Path(args.scene_graph_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    classes = Path(args.classes).expanduser().resolve()
    taxonomy = Path(args.taxonomy).expanduser().resolve()
    for required in (image, graph_dir / "scene_graph.json", classes, taxonomy):
        if not required.exists():
            raise FileNotFoundError(required)

    capture_dir = output_dir / "local_captures" / "manual_table_photo_qwen_hybrid"
    class_names = load_classes(classes)
    command = [
        sys.executable,
        str(ROOT / "tools/run_g1_local_inspection.py"),
        "--output-dir",
        str(output_dir),
        "--scene-graph-dir",
        str(graph_dir),
        "--capture-dir",
        str(capture_dir),
        "--manual-image",
        str(image),
        "--manual-parent-id",
        args.parent_id,
        "--allowed-parent-classes",
        "table,fridge",
        "--backend",
        "qwen_grounded_sam2",
        "--dovsg-root",
        str(ROOT.parent / "dovsg/DovSG"),
        "--local-classes",
        str(classes),
        "--local-taxonomy",
        str(taxonomy),
        "--box-threshold",
        str(args.box_threshold),
        "--text-threshold",
        str(args.text_threshold),
        "--nms-iou",
        "0.50",
        "--local-min-confidence",
        str(args.local_min_confidence),
        "--local-min-box-area-ratio",
        "0.00010",
        "--local-max-box-area-ratio",
        "0.60",
        "--local-keep-classes",
        "",
        "--focus-roi",
        "0,0,1,1",
        "--focus-min-overlap-ratio",
        "0.0",
        "--use-mllm-inventory",
        "--mllm-inventory-model",
        args.inventory_model,
        "--mllm-inventory-max-extra-classes",
        "12",
        "--mllm-inventory-review-passes",
        str(args.inventory_review_passes),
        "--use-mllm-verify",
        "--mllm-provider",
        "qwen",
        "--mllm-model",
        args.model,
        "--mllm-base-url",
        args.base_url,
        "--mllm-confidence-threshold",
        "0.45",
        "--mllm-timeout-sec",
        "120",
        "--mllm-crop-padding",
        "32",
        "--mllm-drop-rejected",
        "--mllm-drop-unverified",
        "--mllm-accept-corrections",
        "--mllm-correction-confidence-threshold",
        "0.60",
        "--mllm-verify-ambiguous-only",
        "--mllm-ambiguity-detector-confidence",
        "0.20",
        "--mllm-ambiguity-competitor-ratio",
        "0.80",
        "--require-mllm-confirmed-for-merge",
        "--device",
        "cuda",
    ]
    print("[qwen-hybrid] pipeline command:")
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    if not os.getenv("DASHSCOPE_API_KEY", "").strip():
        raise RuntimeError('DASHSCOPE_API_KEY is empty. Run: export DASHSCOPE_API_KEY="" and fill the value.')
    if capture_dir.exists() and not args.keep_existing_output:
        shutil.rmtree(capture_dir)

    completed = subprocess.run(command, cwd=str(ROOT), env=os.environ.copy())
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)

    local_dir = capture_dir / "local_relation_mllm"
    total_dir = capture_dir / "total_scene_graph"
    metric_inputs = [capture_dir / "depth.png", capture_dir / "intrinsics.npy", capture_dir / "camera_pose.npy"]
    metric_3d_available = all(path.exists() for path in metric_inputs)
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "image": str(image),
        "fixed_sop_classes": class_names,
        "inventory_model": args.inventory_model,
        "crop_verification_model": args.model,
        "local_scene_graph": str(local_dir / "local_scene_graph.json"),
        "local_visualization": str(local_dir / "local_scene_graph.html"),
        "mllm_api_usage": str(local_dir / "mllm_api_usage_summary.json"),
        "recognition_stage_report": str(local_dir / "recognition_stage_report.json"),
        "total_scene_graph": str(total_dir / "total_scene_graph.json"),
        "total_visualization_3d": str(total_dir / "total_scene_graph_3d.html"),
        "metric_3d": {
            "available": metric_3d_available,
            "reason": "RGB-D, intrinsics, and camera pose are available" if metric_3d_available else "manual test image has RGB only; graph uses parent-relative proxy layout",
        },
    }
    summary_path = capture_dir / "hybrid_pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not args.no_open:
        visualization = total_dir / "total_scene_graph_3d.html"
        if visualization.exists():
            subprocess.Popen(["xdg-open", str(visualization)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
