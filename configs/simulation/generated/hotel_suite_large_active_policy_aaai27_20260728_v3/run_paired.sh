#!/usr/bin/env bash
set -euo pipefail

DREAM_ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
MATRIX_DIR="$DREAM_ROOT/configs/simulation/generated/hotel_suite_large_active_policy_aaai27_20260728_v3"
EPISODES_DIR="$DREAM_ROOT/simulated experiments/hotel_suite_large"

cd "$DREAM_ROOT"

for seed in 007 017 027; do
  for method in full_guai wo_graph_frontier frontier; do
    episode_id="aaai27_active_v3_hotel_suite_large_${method}_seed${seed}"
    config="$MATRIX_DIR/hotel_suite_large_${method}_seed${seed}.yaml"
    episode_dir="$EPISODES_DIR/$episode_id"

    if [[ -f "$episode_dir/06_evaluation/experiment_summary.json" ]]; then
      echo "[active-v3] skipping already finalized episode: $episode_dir"
      continue
    fi
    if [[ -e "$episode_dir" ]]; then
      echo "[active-v3] refusing to overwrite partial formal episode: $episode_dir" >&2
      exit 3
    fi

    echo "[active-v3] starting seed=$seed method=$method"
    completed=0
    for attempt in {1..12}; do
      if bash tools/run_simulated_world_model_experiment.sh \
        --config "$config" \
        --episode-id "$episode_id"; then
        completed=1
        break
      else
        rc=$?
      fi

      if [[ "$rc" -ne 3 || -e "$episode_dir" ]]; then
        echo "[active-v3] non-preflight failure; preserving artifacts and stopping" >&2
        exit "$rc"
      fi

      echo "[active-v3] CUDA preflight unavailable (attempt $attempt/12); retrying in 5 s" >&2
      sleep 5
    done

    if [[ "$completed" -ne 1 ]]; then
      echo "[active-v3] CUDA did not recover; no episode was created" >&2
      exit 3
    fi
    echo "[active-v3] completed seed=$seed method=$method"
  done
done
