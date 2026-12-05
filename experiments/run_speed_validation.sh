#!/usr/bin/env bash
# Ablation, command cap and v2 benchmark of preset wb_fast (D-54, D-55). At most 2 processes (4 GB each).
# Usage (from the mpx_tita root): OUT=experiments/results/<dir> bash experiments/run_speed_validation.sh
set -u
OUT=${OUT:?set OUT}; mkdir -p "$OUT"
export JAX_PLATFORMS=cpu
T="wb_tau_max=[80,80,80,20,80,80,80,20]"
env_run() { n=$1; plant=$2; v=$3; shift 3   # name plant speed overrides
  nice -n 10 pixi run python experiments/speed_envelope.py --plants $plant --speeds $v --turn 0.5 --seeds 10 \
    --set "$@" --out "$OUT/$n.csv" > "$OUT/$n.log" 2>&1; }
v2() { taskset -c $1 nice -n 5 pixi run python experiments/robustness_eval.py random --bench v2 --seeds 10 --state nominal \
    --scenes $3 --set preset=$2 --tag "v2_$2_$3" --out "$OUT/_raw_fast" > "$OUT/v2_$2_$3.log" 2>&1; }
if [ "${ABLATION:-0}" = 1 ]; then
  env_run abl_tau fast 5 preset=wb "$T"
  env_run abl_prof fast 5 preset=wb a_prof_max=2.0 j_prof_max=6
  env_run cap5_urdf urdf 5 preset=wb_fast          # command 5 m/s on the 50 rad/s wheels, capped to 4.15
  env_run unlocked fast 5 preset=wb_unlocked
fi
( for s in flat perlin_mild steps; do v2 0,2,4 wb $s; done ) &
( for s in flat perlin_mild steps; do v2 6,8,10 wb_fast $s; done ) &
wait; echo done
