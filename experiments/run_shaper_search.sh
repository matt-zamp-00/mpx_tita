#!/usr/bin/env bash
# Reference-shaper search for the whole-body MPC (2026-12-03, see D-45 in docs/DECISIONS.md).
# The time constants and slope limits of the command profile (tau_v, tau_omega, a_default,
# alpha_default, mpc_utils.reference_generator_dfcip_online) are compiled into the controller, so
# every shaper setting is one process; inside a process the runtime weights vary (--mode list).
# Tuning set only (tracking + robustness, 20 cases); the held-out family is used afterwards.
# Ranked by J2_cmd (D-44): pixi run python experiments/analyze_search.py $OUT/* --ref S0/base
#
# Usage (from the mpx_tita root):  OUT=experiments/results/<dir> bash experiments/run_shaper_search.sh
set -u
OUT=${OUT:?set OUT}
JOBS=${JOBS:-3}
MIN_FREE_MB=${MIN_FREE_MB:-4500}
# wb_tracking as it was during the search, without the S2 shaper it has since D-50
BASE="preset=wb W_wb.w_h=6e5 wb_dist_gain=0.6 W_wb.w_dq=1"
# name | shaper overrides
SHAPERS=(
  "S0|"
  "S1|tau_omega=0.25"
  "S2|tau_omega=0.15 alpha_default=3.0"
  "S3|tau_v=0.15 tau_omega=0.25 alpha_default=2.0"
  "S4|tau_v=0.1 tau_omega=0.15 alpha_default=3.0"
  "S5|tau_v=0.1 tau_omega=0.1 alpha_default=5.0 a_default=6.0"
)
# runtime weights tried with every shaper: a faster profile may need stiffer rate tracking
CONFIGS=("wom4:W_wb.w_omega=2e2" "wvxy3:W_wb.w_vxy=9e2")
mkdir -p "$OUT"
mem_free() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
wait_slot() {
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ] || [ "$(mem_free)" -lt "$MIN_FREE_MB" ]; do sleep 10; done
  sleep 90
}
for s in "${SHAPERS[@]}"; do
  name=${s%%|*}; over=${s#*|}
  wait_slot
  echo "start $name ($over)"
  JAX_PLATFORMS=cpu nice -n 10 pixi run python experiments/weight_search.py --mode list --set tuning \
    --base $BASE $over --configs "${CONFIGS[@]}" --out-dir "$OUT/$name" > "$OUT/$name.log" 2>&1 &
done
wait
echo "shaper search done"
