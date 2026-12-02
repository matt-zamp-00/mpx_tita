#!/usr/bin/env bash
# Validation of the whole-body MPC (2026-12-02, see D-38/D-39 in docs/DECISIONS.md): the same
# stage D as run_validation.sh (D-25): held-out tracking family and the 190-case v2 benchmark
# (nominal state, one process per scene), paired against B0 = preset=baseline, whose runs are
# reused from experiments/results/20261201_validation (same seeds, controller code unchanged).
# The whole-body process needs ~4 GB of RAM: JOBS (default 2) processes at a time, and a new one
# starts only when MemAvailable exceeds MIN_FREE_MB.
#
# Usage (from the mpx_tita root):  OUT=experiments/results/<dir> WBT="<overrides>" bash experiments/run_validation_wb.sh
set -u
OUT=${OUT:?set OUT}
JOBS=${JOBS:-2}
MIN_FREE_MB=${MIN_FREE_MB:-5500}
WBT=${WBT:?set WBT (overrides of the tuned candidate)}
mkdir -p "$OUT"

# name | overrides on top of preset=wb
CANDS=(
  "WB0|"
  "WBt|$WBT"
)
if [ -n "${ONLY:-}" ]; then
  KEEP=(); for c in "${CANDS[@]}"; do [[ " $ONLY " == *" ${c%%|*} "* ]] && KEEP+=("$c"); done; CANDS=("${KEEP[@]}")
fi

mem_free() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
wait_slot() {
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ] || [ "$(mem_free)" -lt "$MIN_FREE_MB" ]; do sleep 10; done
  sleep 60   # let the new process reach its memory peak before the next check
}

for c in "${CANDS[@]}"; do
  name=${c%%|*}; over=${c#*|}
  wait_slot
  echo "start heldout $name"
  JAX_PLATFORMS=cpu nice -n 10 pixi run python experiments/weight_search.py --mode base --set heldout \
    --base preset=wb $over --out-dir "$OUT/heldout_$name" > "$OUT/heldout_$name.log" 2>&1 &
  for scene in flat perlin_mild steps; do
    wait_slot
    echo "start v2 $name $scene"
    JAX_PLATFORMS=cpu nice -n 10 pixi run python experiments/robustness_eval.py random --bench v2 --seeds 10 \
      --state nominal --scenes $scene --set preset=wb $over --tag "v2_${name}_${scene}" \
      --out "$OUT/_raw" > "$OUT/v2_${name}_${scene}.log" 2>&1 &
  done
done
wait
for d in "$OUT"/_raw/*_random_v2_*; do ln -sfn "$(realpath "$d")" "$OUT/${d##*_random_}"; done
echo "all validation runs done"
