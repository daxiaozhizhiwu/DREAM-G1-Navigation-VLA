from __future__ import annotations

import json
import importlib.util
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools/prepare_g1_support_surface_config.py"
READINESS_TOOL = ROOT / "tools/check_g1_mainline_readiness.py"


def load_readiness_module():
    spec = importlib.util.spec_from_file_location("g1_readiness", READINESS_TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def graph(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "nodes": {
                    "table_1": {
                        "object_id": "table_1",
                        "class_name": "table",
                        "bbox_min": [1.0, 2.0, 0.0],
                        "bbox_max": [2.0, 2.8, 0.8],
                        "support_surface_z": 0.75,
                    }
                }
            }
        ),
        encoding="utf-8",
    )


def test_candidate_is_not_surveyed(tmp_path: Path) -> None:
    source = tmp_path / "graph.json"
    output = tmp_path / "surface.json"
    graph(source)
    completed = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--scene-graph",
            str(source),
            "--object-id",
            "table_1",
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["readiness"] == "perception_candidate"
    assert payload["real_world_calibration_claim"] is False
    assert payload["center_xy_m"] == [1.5, 2.4]


def test_surveyed_requires_explicit_measurements(tmp_path: Path) -> None:
    source = tmp_path / "graph.json"
    graph(source)
    completed = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--scene-graph",
            str(source),
            "--object-id",
            "table_1",
            "--output",
            str(tmp_path / "surface.json"),
            "--surveyed",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 2
    assert "requires measured center" in completed.stderr


def test_surveyed_uses_measured_overrides(tmp_path: Path) -> None:
    source = tmp_path / "graph.json"
    output = tmp_path / "surface.json"
    graph(source)
    completed = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--scene-graph",
            str(source),
            "--object-id",
            "table_1",
            "--output",
            str(output),
            "--surveyed",
            "--override-center-xy",
            "1.52,2.38",
            "--override-size-xy",
            "1.05,0.82",
            "--override-surface-z",
            "0.76",
            "--confirmation-note",
            "tape measurement after map relocalization",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["readiness"] == "surveyed"
    assert payload["center_xy_m"] == [1.52, 2.38]
    assert payload["real_world_calibration_claim"] is True


def test_surveyed_circle_uses_radius_not_rectangle_dimensions(tmp_path: Path) -> None:
    source = tmp_path / "graph.json"
    output = tmp_path / "round_surface.json"
    graph(source)
    completed = subprocess.run(
        [
            sys.executable,
            str(TOOL),
            "--scene-graph",
            str(source),
            "--object-id",
            "table_1",
            "--output",
            str(output),
            "--shape",
            "circle",
            "--surveyed",
            "--override-center-xy",
            "1.52,2.38",
            "--override-radius-m",
            "0.55",
            "--override-surface-z",
            "0.76",
            "--confirmation-note",
            "measured round tabletop diameter 1.10 m",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["footprint_shape"] == "circle"
    assert payload["radius_m"] == 0.55
    assert payload["size_xy_m"] == [1.1, 1.1]


def test_readiness_rejects_nonfinite_or_unbounded_support(tmp_path: Path) -> None:
    module = load_readiness_module()
    source = tmp_path / "bad_surface.json"
    source.write_text(
        json.dumps(
            {
                "schema_version": "dream/support-surface/v1",
                "readiness": "surveyed",
                "frame_id": "map",
                "center_xy_m": [0.0, 0.0],
                "size_xy_m": [50.0, 0.8],
                "surface_z_m": 0.76,
            }
        ),
        encoding="utf-8",
    )
    try:
        module.check_support_surface(source)
    except ValueError as exc:
        assert "[0.25, 3.0]" in str(exc)
    else:
        raise AssertionError("unbounded support surface was accepted")
