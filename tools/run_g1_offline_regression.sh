#!/usr/bin/env bash
set -euo pipefail

ROOT="${DREAM_ROOT:-/home/fq/BJHYZJ_FQ/DREAM}"
DREAM_PYTHON="${DREAM_PYTHON:-/home/fq/miniforge3/envs/dream/bin/python}"
MODE="full"

if [[ "${1:-}" == "--quick" ]]; then
  MODE="quick"
  shift
fi
if [[ $# -ne 0 ]]; then
  echo "Usage: bash tools/run_g1_offline_regression.sh [--quick]" >&2
  exit 2
fi

cd "$ROOT"
# ROS 2's generated setup scripts probe optional variables before defining
# them and are not nounset-safe.  Keep strict mode for this runner, but scope
# the compatibility relaxation to the source operation itself.
set +u
source /opt/ros/humble/setup.bash
set -u
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1

"$DREAM_PYTHON" -c 'import pytest; print(f"[regression] pytest={pytest.__version__}")'
"$DREAM_PYTHON" -m py_compile \
  tools/check_g1_mainline_readiness.py \
  tools/finalize_g1_offline_mainline.py \
  tools/prepare_g1_support_surface_config.py \
  tools/evaluate_g1_foundationpose_simulated_run.py \
  tools/run_g1_foundationpose_operation_service.py \
  tools/run_identical_bottle_rgbd_source.py \
  tools/run_full_scene_object_twin_demo.py \
  tools/finalize_full_scene_object_twin_demo.py \
  tools/run_g1_local_inspection.py \
  src/dream/integration/dynamic_obstacles.py \
  src/dream/integration/fqplanner.py

if [[ "$MODE" == "quick" ]]; then
  "$DREAM_PYTHON" -m pytest -q \
    tests/test_twin_coke_target_bootstrap.py \
    tests/test_g1_offline_mainline_finalizer.py \
    tests/test_prepare_g1_support_surface_config.py \
    tests/test_twin_g1_camera.py \
    tests/test_g1_foundationpose_simulated_evaluation.py \
    tests/test_dynamic_obstacle_handoff.py \
    tests/test_fqplanner_integration.py \
    tests/test_highres_inspection_capture.py \
    tests/test_simulation_experiment.py
else
  "$DREAM_PYTHON" -m pytest -q tests
fi

"$DREAM_PYTHON" tools/check_g1_mainline_readiness.py
echo "[regression] PASS mode=$MODE (live-only readiness gates may remain false while G1 is off)"
