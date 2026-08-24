#!/usr/bin/env python3
"""Materialize reproducible simulation benchmark configs and a run script."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.simulation.experiment_config import load_experiment_config, merge_config  # noqa: E402

def resolve(path_value: str, parent: Path) -> Path:
    path = Path(path_value).expanduser()
    return path.resolve() if path.is_absolute() else (parent / path).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--matrix",
        default=str(ROOT / "configs/simulation/hotel_suite_large_benchmark_matrix.yaml"),
    )
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    matrix_path = Path(args.matrix).expanduser().resolve()
    matrix = yaml.safe_load(matrix_path.read_text(encoding="utf-8")) or {}
    base_path = resolve(str(matrix["base_config"]), ROOT)
    base = load_experiment_config(base_path)
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    commands = ["#!/usr/bin/env bash", "set -euo pipefail", f"cd {ROOT}", ""]
    records = []
    for variant_name, override in (matrix.get("variants") or {}).items():
        for seed in matrix.get("seeds", [7]):
            config = merge_config(base, override or {})
            config.setdefault("simulation", {})["seed"] = int(seed)
            config.setdefault("evaluation", {})["pose_seed"] = int(seed)
            episode_id = f"{variant_name}_seed{int(seed):03d}"
            config_path = output / f"{episode_id}.yaml"
            config_path.write_text(
                yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
            )
            command = (
                "bash tools/run_simulated_world_model_experiment.sh "
                f"--config {config_path} --episode-id {episode_id}"
            )
            commands.append(command)
            records.append({"variant": variant_name, "seed": int(seed), "config": str(config_path), "command": command})
    run_script = output / "run_all.sh"
    run_script.write_text("\n".join(commands) + "\n", encoding="utf-8")
    run_script.chmod(0o755)
    manifest = {"matrix": str(matrix_path), "base_config": str(base_path), "runs": records, "run_script": str(run_script)}
    (output / "benchmark_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
