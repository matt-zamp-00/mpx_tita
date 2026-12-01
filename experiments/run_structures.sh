#!/usr/bin/env bash
# Stage C of the weight search (2026-12-01, see D-26 in docs/DECISIONS.md): compile-time structure
# variants of the MPC (reference shaping, horizon, sampling, iterations, terminal constraint).
# One weight_search.py process per structure (each compiles its own controller), at most $JOBS at
# a time (memory: ~1.4 GB per process). Every process evaluates the base weights and, if
# WEIGHTS is set ("NAME:KEY=V,KEY=V"), that weight configuration too.
#
# Usage (from the mpx_tita root):  OUT=experiments/results/<dir> SET=tuning bash experiments/run_structures.sh
set -u
OUT=${OUT:?set OUT}
SET=${SET:-tuning}
JOBS=${JOBS:-8}
WEIGHTS=${WEIGHTS:-}
mkdir -p "$OUT"

# name | --base overrides (on top of preset=baseline)
STRUCTS=(
  "S00_baseline|"
  "S01_shape_mid|tau_v=0.15 tau_omega=0.25"
  "S02_shape_fast|tau_v=0.1 tau_omega=0.15"
  "S03_shape_fast_a3|tau_v=0.1 tau_omega=0.15 alpha_default=3.0"
  "S04_shape_min_a3|tau_v=0.05 tau_omega=0.05 alpha_default=3.0"
  "S05_N8|N=8"
  "S06_N16|N=16"
  "S07_N24|N=24"
  "S08_dt50_N8|dt_mpc=0.05 N=8"
  "S09_mpc100Hz|mpc_frequency=100"
  "S10_iter2|mpc_iterations=2"
  "S11_eps2mm|terminal_constraint_eps=0.002"
  "S12_eps10mm|terminal_constraint_eps=0.01"
)
if [ -n "${ONLY:-}" ]; then
  KEEP=(); for s in "${STRUCTS[@]}"; do [[ " $ONLY " == *" ${s%%|*} "* ]] && KEEP+=("$s"); done; STRUCTS=("${KEEP[@]}")
fi
EXTRA=${EXTRA:-}   # extra --base overrides for every structure (e.g. a chosen shaping)

for s in "${STRUCTS[@]}"; do
  name=${s%%|*}; over=${s#*|}
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 5; done
  args=(--mode list --set "$SET" --out-dir "$OUT/$name" --base preset=baseline $over $EXTRA)
  [ -n "$WEIGHTS" ] && args+=(--configs $WEIGHTS)
  echo "start $name: $over $EXTRA"
  JAX_PLATFORMS=cpu pixi run python experiments/weight_search.py "${args[@]}" > "$OUT/$name.log" 2>&1 &
done
wait
echo "all structures done"
