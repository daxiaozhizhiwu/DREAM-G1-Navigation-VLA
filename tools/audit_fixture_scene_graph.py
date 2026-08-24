#!/usr/bin/env python3
"""Audit the manually reviewed large-fixture graph before baseline freezing."""

from __future__ import annotations

import argparse
import html
import json
from datetime import datetime
from pathlib import Path


def split_values(raw: str) -> list[str]:
    return [value.strip() for value in raw.split(",") if value.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-graph", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--allowed-classes", default="floor,table,fridge,television,trash bin,recycling bin,cabinet")
    parser.add_argument("--required-classes", default="table")
    parser.add_argument("--required-ids", default="")
    args = parser.parse_args()

    graph_path = Path(args.scene_graph).expanduser().resolve()
    payload = json.loads(graph_path.read_text(encoding="utf-8"))
    nodes = payload.get("nodes") if isinstance(payload.get("nodes"), dict) else {}
    allowed = {value.lower() for value in split_values(args.allowed_classes)}
    required_classes = {value.lower() for value in split_values(args.required_classes)}
    required_ids = set(split_values(args.required_ids))
    records = []
    errors = []
    class_counts: dict[str, int] = {}
    for node_id, node in nodes.items():
        class_name = str(node.get("class_name") or "").strip().lower()
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
        local = "::local::" in str(node_id) or node.get("source") == "local_fine_grained_image"
        bbox_min = node.get("bbox_min")
        bbox_max = node.get("bbox_max")
        bbox_valid = class_name == "floor" or (
            isinstance(bbox_min, list)
            and isinstance(bbox_max, list)
            and len(bbox_min) >= 3
            and len(bbox_max) >= 3
            and all(float(bbox_max[i]) > float(bbox_min[i]) for i in range(3))
        )
        node_errors = []
        if local:
            node_errors.append("fine_grained_node_not_allowed")
        if class_name not in allowed:
            node_errors.append("class_not_allowed_in_fixture_baseline")
        if not bbox_valid:
            node_errors.append("missing_or_invalid_3d_bbox")
        if class_name != "floor" and not node.get("parent_id"):
            node_errors.append("missing_parent_id")
        errors.extend(f"{node_id}: {reason}" for reason in node_errors)
        records.append(
            {
                "node_id": str(node_id),
                "class_name": class_name,
                "parent_id": node.get("parent_id"),
                "bbox_min": bbox_min,
                "bbox_max": bbox_max,
                "confidence": node.get("confidence"),
                "status": "PASS" if not node_errors else "FAIL",
                "errors": node_errors,
            }
        )
    for class_name in required_classes:
        if class_counts.get(class_name, 0) <= 0:
            errors.append(f"required class is absent: {class_name}")
    for node_id in required_ids:
        if node_id not in nodes:
            errors.append(f"required fixture id is absent: {node_id}")

    report = {
        "schema_version": "dream_fixture_graph_audit/v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scene_graph": str(graph_path),
        "accepted": not errors,
        "allowed_classes": sorted(allowed),
        "required_classes": sorted(required_classes),
        "required_ids": sorted(required_ids),
        "class_counts": class_counts,
        "errors": errors,
        "fixtures": records,
        "human_review_required": True,
    }
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "fixture_graph_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    rows = "\n".join(
        "<tr>"
        f"<td>{html.escape(item['node_id'])}</td>"
        f"<td>{html.escape(item['class_name'])}</td>"
        f"<td>{html.escape(str(item['parent_id']))}</td>"
        f"<td>{html.escape(str(item['bbox_min']))}</td>"
        f"<td>{html.escape(str(item['bbox_max']))}</td>"
        f"<td>{item['status']}</td>"
        f"<td>{html.escape(', '.join(item['errors']))}</td>"
        "</tr>"
        for item in records
    )
    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>DREAM fixture audit</title>
<style>body{{font-family:sans-serif;margin:24px}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bbb;padding:6px;text-align:left}}.ok{{color:#087f23}}.bad{{color:#b42318}}</style></head>
<body><h1>大物体关系图审核</h1><p class="{'ok' if report['accepted'] else 'bad'}">自动检查：{'PASS' if report['accepted'] else 'FAIL'}</p>
<p>自动通过后仍需人工核对原图、mask、三维点和包围盒。</p>
<table><thead><tr><th>ID</th><th>类别</th><th>父节点</th><th>bbox min</th><th>bbox max</th><th>状态</th><th>问题</th></tr></thead><tbody>{rows}</tbody></table></body></html>"""
    (output_dir / "fixture_graph_audit.html").write_text(page, encoding="utf-8")
    print(json.dumps({"accepted": report["accepted"], "class_counts": class_counts, "errors": errors}, indent=2, ensure_ascii=False))
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()

