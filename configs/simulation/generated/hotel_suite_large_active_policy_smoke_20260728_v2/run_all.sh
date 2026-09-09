#!/usr/bin/env bash
set -euo pipefail
cd /home/fq/BJHYZJ_FQ/DREAM

echo '[baseline-matrix] aaai27_active_smoke_v2_hotel_suite_large_pbd_ag_seed007'
bash tools/run_simulated_world_model_experiment.sh --config /home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/hotel_suite_large_active_policy_smoke_20260728_v2/hotel_suite_large_pbd_ag_seed007.yaml --episode-id aaai27_active_smoke_v2_hotel_suite_large_pbd_ag_seed007
echo '[baseline-matrix] aaai27_active_smoke_v2_hotel_suite_large_geometry_only_seed007'
bash tools/run_simulated_world_model_experiment.sh --config /home/fq/BJHYZJ_FQ/DREAM/configs/simulation/generated/hotel_suite_large_active_policy_smoke_20260728_v2/hotel_suite_large_geometry_only_seed007.yaml --episode-id aaai27_active_smoke_v2_hotel_suite_large_geometry_only_seed007
