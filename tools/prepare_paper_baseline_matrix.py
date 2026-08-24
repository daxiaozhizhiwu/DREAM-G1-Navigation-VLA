#!/usr/bin/env python3
"""Generate isolated simulation configs for active-policy baseline rollouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.simulation.experiment_config import load_experiment_config  # noqa: E402


GRAPH_GUIDANCE_WEIGHT = 0.35
GRAPH_INFLUENCE_RADIUS_M = 2.5

# ``baseline_policy`` is the runtime controller name, while the keys below are
# stable experiment method identifiers.  Keep the historical identifiers so
# old matrix-generation commands remain valid.  The v3 causal comparison uses
# ``full_guai``, ``wo_graph_frontier``, and ``frontier``.
POLICIES = {
    "nearest": "nearest",
    "random": "random",
    "frontier": "frontier",
    "geometry_only": "geometry_only",
    "vlfm": "vlfm",
    "pbd_ag": "dream",
    "full_guai": "dream",
    "wo_graph_frontier": "dream",
}
LEGACY_DEFAULT_METHODS = (
    "nearest",
    "random",
    "frontier",
    "geometry_only",
    "vlfm",
    "pbd_ag",
)


def method_parameters(
    method: str,
    *,
    inherited_graph_weight: float,
    inherited_graph_radius_m: float,
    full_graph_weight: float = GRAPH_GUIDANCE_WEIGHT,
    graph_radius_m: float = GRAPH_INFLUENCE_RADIUS_M,
) -> dict[str, object]:
    """Return the effective runtime policy parameters for one method.

    Only the two new DREAM variants override graph guidance explicitly.  The
    legacy ``pbd_ag`` identifier continues to inherit its base-config graph
    settings, which preserves old matrix-generation semantics.
    """

    if method not in POLICIES:
        raise ValueError(f"unknown active method: {method}")
    fixture_priority = method in {
        "pbd_ag",
        "geometry_only",
        "full_guai",
        "wo_graph_frontier",
    }
    graph_weight = float(inherited_graph_weight)
    effective_graph_radius_m = float(inherited_graph_radius_m)
    if method == "full_guai":
        graph_weight = float(full_graph_weight)
        effective_graph_radius_m = float(graph_radius_m)
    elif method in {"wo_graph_frontier", "frontier"}:
        graph_weight = 0.0
        effective_graph_radius_m = float(graph_radius_m)
    return {
        "baseline_policy": POLICIES[method],
        "fixture_priority_enabled": fixture_priority,
        "frontier_graph_guidance_weight": graph_weight,
        "frontier_graph_influence_radius_m": effective_graph_radius_m,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_ground_truth_sha256(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"frozen coarse GT must be a JSON object: {path}")
    payload.pop("graph_id", None)
    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--methods",
        default=",".join(LEGACY_DEFAULT_METHODS),
    )
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--vlfm-target-text", default="service fixtures and task-relevant objects")
    parser.add_argument("--frame-budget", type=int, default=500)
    parser.add_argument("--path-budget-m", type=float, default=30.0)
    parser.add_argument("--goal-budget", type=int, default=20)
    parser.add_argument("--vlm-call-budget", type=int, default=100)
    parser.add_argument(
        "--graph-guidance-weight",
        type=float,
        default=GRAPH_GUIDANCE_WEIGHT,
        help="Frozen Full-GUAI graph-to-frontier mixture weight.",
    )
    parser.add_argument(
        "--graph-influence-radius-m",
        type=float,
        default=GRAPH_INFLUENCE_RADIUS_M,
        help="Frozen graph-uncertainty influence radius for both DREAM variants.",
    )
    parser.add_argument(
        "--frozen-coarse-gt",
        type=Path,
        default=None,
        help=(
            "Optional canonical coarse-GT audit reference. Its path and hash "
            "are recorded in the matrix but never exposed to the policy."
        ),
    )
    parser.add_argument(
        "--online-fixture-vlm",
        choices=("inherit", "enabled", "disabled"),
        default="inherit",
        help=(
            "Control the shared coarse-fixture VLM verifier. Policy-only "
            "experiments should normally use 'disabled' so every method "
            "receives the same local perception backend without network calls."
        ),
    )
    parser.add_argument(
        "--episode-prefix",
        default="",
        help="Optional episode prefix. Defaults to <scene>_<method>_seedNNN.",
    )
    args = parser.parse_args()
    if not 0.0 <= float(args.graph_guidance_weight) <= 1.0:
        raise ValueError("graph-guidance-weight must be in [0, 1]")
    if float(args.graph_influence_radius_m) <= 0.0:
        raise ValueError("graph-influence-radius-m must be positive")
    # Generated configs live below ``configs/simulation/generated``. Copying a
    # relative ``extends`` entry there changes its meaning and makes the run
    # fail before capture. Resolve the complete inheritance chain once and
    # write self-contained experiment configs instead.
    base = load_experiment_config(args.base_config.expanduser().resolve())
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    if len(set(methods)) != len(methods):
        raise ValueError("methods must not contain duplicates")
    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    scene = str((base.get("simulation") or {}).get("scene") or "scene").strip()
    if not scene:
        raise ValueError("base config must define simulation.scene")
    trajectory_mode = str(
        (base.get("simulation") or {}).get("trajectory_mode") or ""
    ).strip()
    # ``explore_num_goals`` is consumed by the offline robot_explore sampler,
    # but the online dream_frontier controller is bounded by frames/path.  Do
    # not advertise a navigation-goal cap that the production loop does not
    # enforce.
    goal_budget_enforced = trajectory_mode != "dream_frontier"
    base_exploration = base.get("exploration") or {}
    inherited_graph_weight = float(
        base_exploration.get("frontier_graph_guidance_weight", 0.0)
    )
    inherited_graph_radius_m = float(
        base_exploration.get(
            "frontier_graph_influence_radius_m",
            GRAPH_INFLUENCE_RADIUS_M,
        )
    )
    frozen_gt_path = (
        args.frozen_coarse_gt.expanduser().resolve()
        if args.frozen_coarse_gt is not None
        else None
    )
    if frozen_gt_path is not None and not frozen_gt_path.is_file():
        raise FileNotFoundError(frozen_gt_path)
    frozen_gt_reference = {
        "canonical_path": str(frozen_gt_path) if frozen_gt_path else None,
        "file_sha256": sha256_file(frozen_gt_path) if frozen_gt_path else None,
        "canonical_sha256": (
            canonical_ground_truth_sha256(frozen_gt_path)
            if frozen_gt_path
            else None
        ),
        "audit_reference_only": True,
        "visible_to_algorithm": False,
    }
    source_paths = {
        "frontier_policy": ROOT / "src" / "dream" / "navigation" / "frontier_policy.py",
        "live_mapper": ROOT / "tools" / "live_simulated_dream_mapping.py",
        "config_plumbing": ROOT / "tools" / "simulated_world_model_experiment.py",
        "runner": ROOT / "tools" / "run_simulated_world_model_experiment.sh",
        "matrix_generator": Path(__file__).resolve(),
        "summarizer": ROOT / "tools" / "summarize_active_policy_multiseed.py",
    }
    source_snapshot = {
        name: {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
        }
        for name, path in source_paths.items()
    }
    effective_method_parameters: dict[str, dict[str, object]] = {}
    records = []
    commands = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f"cd {shlex.quote(str(Path(__file__).resolve().parents[1]))}",
        "",
    ]
    for method in methods:
        parameters = method_parameters(
            method,
            inherited_graph_weight=inherited_graph_weight,
            inherited_graph_radius_m=inherited_graph_radius_m,
            full_graph_weight=float(args.graph_guidance_weight),
            graph_radius_m=float(args.graph_influence_radius_m),
        )
        effective_method_parameters[method] = dict(parameters)
        for seed in seeds:
            config = json.loads(json.dumps(base))
            config["experiment"]["name"] = f"paper_{method}_seed{seed:03d}"
            config["simulation"]["seed"] = seed
            config["simulation"]["num_frames"] = int(args.frame_budget)
            if goal_budget_enforced:
                config["simulation"]["explore_num_goals"] = int(args.goal_budget)
            config["evaluation"]["pose_seed"] = seed
            exploration = config.setdefault("exploration", {})
            exploration["baseline_policy"] = parameters["baseline_policy"]
            exploration["baseline_random_seed"] = seed
            exploration["vlfm_target_text"] = args.vlfm_target_text
            exploration["max_path_length_m"] = float(args.path_budget_m)
            exploration["max_vlfm_calls"] = int(args.vlm_call_budget)
            exploration["auto_stop"] = False
            if args.online_fixture_vlm != "inherit":
                exploration["online_fixture_vlm_verify"] = (
                    args.online_fixture_vlm == "enabled"
                )
            # Full GUAI and its causal graph-to-frontier ablation retain the
            # same support-object inspection loop.  Their only intended
            # difference is the graph-guidance weight below.  Frontier-only
            # disables both support-object inspection and graph guidance.
            exploration["fixture_priority_enabled"] = bool(
                parameters["fixture_priority_enabled"]
            )
            exploration["frontier_graph_guidance_weight"] = float(
                parameters["frontier_graph_guidance_weight"]
            )
            exploration["frontier_graph_influence_radius_m"] = float(
                parameters["frontier_graph_influence_radius_m"]
            )
            # Active-policy comparisons use the finalized graph. Prefix graph
            # reconstruction is a separate convergence analysis and otherwise
            # reloads SigLIP once per checkpoint after every rollout.
            config.setdefault("evaluation", {})["prefix_benchmark"] = False
            config["benchmark"] = {
                "method": method,
                "seed": seed,
                "fresh_rollout_required": True,
                "ground_truth_visible_to_algorithm": False,
                "budgets": {
                    "frames": int(args.frame_budget),
                    "path_length_m": float(args.path_budget_m),
                    "navigation_goals": (
                        int(args.goal_budget) if goal_budget_enforced else None
                    ),
                    "vlm_calls": int(args.vlm_call_budget),
                },
                "online_fixture_vlm": args.online_fixture_vlm,
                "policy_parameters": dict(parameters),
                "frozen_ground_truth": dict(frozen_gt_reference),
            }
            stem = f"{scene}_{method}_seed{seed:03d}"
            episode_id = f"{args.episode_prefix}{stem}"
            path = output / f"{stem}.yaml"
            path.write_text(
                yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
            )
            command = (
                "bash tools/run_simulated_world_model_experiment.sh "
                f"--config {shlex.quote(str(path))} "
                f"--episode-id {shlex.quote(episode_id)}"
            )
            commands.append(f"echo '[baseline-matrix] {episode_id}'")
            commands.append(command)
            records.append(
                {
                    "scene": scene,
                    "method": method,
                    "seed": seed,
                    "episode_id": episode_id,
                    "config": str(path),
                    "config_sha256": sha256_file(path),
                    "command": command,
                    "requires_blip2_server": method == "vlfm",
                    "policy_parameters": dict(parameters),
                    "frozen_ground_truth": dict(frozen_gt_reference),
                }
            )
    manifest = output / "baseline_matrix.json"
    run_script = output / "run_all.sh"
    run_script.write_text("\n".join(commands) + "\n", encoding="utf-8")
    run_script.chmod(0o755)
    manifest.write_text(
        json.dumps(
            {
                "schema_version": "pbd-ag/active-baseline-matrix/v1",
                "scene": scene,
                "base_config": str(args.base_config.expanduser().resolve()),
                "base_config_sha256": sha256_file(
                    args.base_config.expanduser().resolve()
                ),
                "methods": methods,
                "seeds": seeds,
                "method_parameters": effective_method_parameters,
                "source_snapshot": source_snapshot,
                "protocol": {
                    "frame_budget": int(args.frame_budget),
                    "path_budget_m": float(args.path_budget_m),
                    "goal_budget": (
                        int(args.goal_budget) if goal_budget_enforced else None
                    ),
                    "goal_budget_enforced": bool(goal_budget_enforced),
                    "vlm_call_budget": int(args.vlm_call_budget),
                    "online_fixture_vlm": args.online_fixture_vlm,
                    "auto_stop": False,
                    "shared_perception_and_memory_backend": True,
                    "ground_truth_visible_to_algorithm": False,
                    "frozen_ground_truth": frozen_gt_reference,
                    "graph_guidance": {
                        "full_guai_weight": float(args.graph_guidance_weight),
                        "ablation_weight": 0.0,
                        "influence_radius_m": float(
                            args.graph_influence_radius_m
                        ),
                    },
                },
                "run_script": str(run_script),
                "runs": records,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(manifest)


if __name__ == "__main__":
    main()
