#!/usr/bin/env bash
# Curb cases of the v2 benchmark with the climbing measure (D-51 in docs/DECISIONS.md): the same 30
# cases and seeds as run_validation*.sh, for the baseline and the whole-body configurations.
# Compare with experiments/compare_runs.py NAME=$OUT/NAME ...
#
# Usage (from the mpx_tita root):  OUT=experiments/results/<dir> bash experiments/run_curb_check.sh
set -u
OUT=${OUT:?set OUT}
JOBS=${JOBS:-2}
MIN_FREE_MB=${MIN_FREE_MB:-4500}
mkdir -p "$OUT"
# name | configuration (WBt = wb_tracking before the S2 shaper, D-39; S2 = wb_tracking since D-50)
CANDS=(
  "B0|preset=baseline"
  "WB0|preset=wb"
  "WBt|preset=wb W_wb.w_h=6e5 wb_dist_gain=0.6 W_wb.w_dq=1"
  "S2|preset=wb_tracking"
)
mem_free() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
for c in "${CANDS[@]}"; do
  name=${c%%|*}; over=${c#*|}
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ] || [ "$(mem_free)" -lt "$MIN_FREE_MB" ]; do sleep 10; done
  echo "start $name"
  JAX_PLATFORMS=cpu pixi run python experiments/robustness_eval.py random --bench v2 --seeds 10 \
    --state nominal --scenes steps --scenarios vx_step backward arc --set $over --tag "$name" \
    --out "$OUT/_raw" > "$OUT/$name.log" 2>&1 &
  sleep 60   # let the new process reach its memory peak before the next check
done
wait
for d in "$OUT"/_raw/*_random_*; do ln -sfn "$(realpath "$d")" "$OUT/${d##*_random_}"; done
echo "curb check done"
