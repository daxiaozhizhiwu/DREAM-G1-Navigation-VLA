from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools" / "verify_g1_frozen_coarse_bundle.py"
SPEC = importlib.util.spec_from_file_location("verify_g1_frozen_coarse_bundle", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_bundle(tmp_path: Path) -> Path:
    semantic_map = tmp_path / "semantic_map_reviewed.pkl"
    semantic_map.write_bytes(b"reviewed-semantic-map")
    graph_json = tmp_path / "scene_graph.json"
    graph_json.write_text('{"nodes": {}}', encoding="utf-8")
    graph_pkl = tmp_path / "scene_graph.pkl"
    graph_pkl.write_bytes(b"reviewed-graph")
    objects_json = tmp_path / "scene_objects.json"
    objects_json.write_text(
        json.dumps(
            {
                "objects": [
                    {
                        "object_id": "table_1",
                        "class_name": "table",
                        "center": [10.0, 10.0, 0.7],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    objects_pkl = tmp_path / "scene_objects.pkl"
    objects_pkl.write_bytes(b"reviewed-objects")
    review_bundle = tmp_path / "review_bundle.json"
    review_bundle.write_text("{}", encoding="utf-8")
    reviewed_pgm = tmp_path / "nav_map_reviewed.pgm"
    reviewed_pgm.write_bytes(b"P5\n4 4\n255\n" + bytes([205] * 16))
    reviewed_yaml = tmp_path / "nav_map_reviewed.yaml"
    reviewed_yaml.write_text(
        yaml.safe_dump(
            {
                "image": reviewed_pgm.name,
                "resolution": 0.05,
                "origin": [-1.0, -1.0, 0.0],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    lidar_pgm = tmp_path / "lidar.pgm"
    lidar_pgm.write_bytes(b"P5\n4 4\n255\n" + bytes([254] * 16))
    lidar_yaml = tmp_path / "lidar.yaml"
    lidar_yaml.write_text(
        yaml.safe_dump(
            {
                "image": lidar_pgm.name,
                "resolution": 0.05,
                "origin": [0.0, 0.0, 0.0],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    metadata = tmp_path / "lidar.json"
    metadata.write_text(
        json.dumps(
            {
                "robot_xyt": [10.0, 10.0, 0.0],
                "semantic_alignment": {"valid": False, "reason": "test_gate"},
            }
        ),
        encoding="utf-8",
    )
    artifact_paths = {
        "semantic_map": semantic_map,
        "scene_graph_json": graph_json,
        "scene_graph_pkl": graph_pkl,
        "scene_objects_json": objects_json,
        "scene_objects_pkl": objects_pkl,
        "review_bundle": review_bundle,
        "reviewed_nav_map_yaml": reviewed_yaml,
        "reviewed_nav_map_pgm": reviewed_pgm,
    }
    bundle = tmp_path / "bundle.json"
    bundle.write_text(
        json.dumps(
            {
                "schema_version": "dream/g1-demo-frozen-coarse-bundle/v1",
                "bundle_id": "test-reviewed-revision",
                "artifacts": {
                    name: {"path": str(path), "sha256": digest(path)}
                    for name, path in artifact_paths.items()
                },
                "reviewed_inventory": {
                    "class_counts": {"table": 1},
                    "table_ids": ["table_1"],
                },
                "operator_demo_intent": {
                    "expected_table_count": 2,
                    "actual_reviewed_table_count": 1,
                    "gate_passed": False,
                },
                "navigation_map": {
                    "yaml": str(lidar_yaml),
                    "source_metadata": str(metadata),
                    "source_pgm_sha256": digest(lidar_pgm),
                    "status": "blocked",
                    "reasons": ["fixture outside map"],
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return bundle


def test_verifier_separates_frozen_integrity_from_demo_motion_gates(
    tmp_path: Path,
) -> None:
    bundle = make_bundle(tmp_path)
    report = MODULE.verify_bundle(bundle)
    assert report["coarse_artifacts_integrity_ok"] is True
    assert report["coarse_mapping_disabled"] is True
    assert report["fine_target_contract_ready"] is False
    assert report["navigation_ready"] is False
    assert report["table_ids"] == ["table_1"]
    assert "reviewed tables lie outside LiDAR navigation map" in report["errors"]


def test_frozen_provider_exposes_reviewed_files_as_read_only_symlinks(
    tmp_path: Path,
) -> None:
    bundle = make_bundle(tmp_path)
    output = tmp_path / "runtime"
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "run_g1_frozen_coarse_provider.py"),
            "--bundle",
            str(bundle),
            "--output-dir",
            str(output),
            "--duration-sec",
            "0.1",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert (output / "semantic_map.pkl").is_symlink()
    assert (output / "scene_graph" / "scene_graph.json").is_symlink()
    assert (output / "reviewed_map" / "nav_map_reviewed.yaml").is_symlink()
    status = json.loads((output / "live_status.json").read_text(encoding="utf-8"))
    assert status["coarse_mapping_disabled"] is True
    assert status["coarse_scene_graph_read_only"] is True
    assert status["navigation_ready"] is False


def test_verifier_detects_reviewed_artifact_tampering(tmp_path: Path) -> None:
    bundle = make_bundle(tmp_path)
    payload = json.loads(bundle.read_text(encoding="utf-8"))
    objects = Path(payload["artifacts"]["scene_objects_json"]["path"])
    objects.write_text('{"objects": []}', encoding="utf-8")
    report = MODULE.verify_bundle(bundle)
    assert report["coarse_artifacts_integrity_ok"] is False
    assert "artifact integrity failed: scene_objects_json" in report["errors"]
