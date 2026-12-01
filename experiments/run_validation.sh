#!/usr/bin/env bash
# Validation of the weight-search candidates (2026-12-01, see D-27 in docs/DECISIONS.md):
# benchmark v2 (190 paired cases, nominal state, one process per scene) and the held-out tracking
# set (tracking_scenarios.HELDOUT_SET), for each candidate. At most $JOBS processes at a time.
#
# Usage (from the mpx_tita root):  OUT=experiments/results/<dir> bash experiments/run_validation.sh
# Then:  python experiments/compare_runs.py B0=$OUT/v2_B0_flat,$OUT/v2_B0_perlin_mild,$OUT/v2_B0_steps ...
#        pixi run python experiments/analyze_search.py $OUT/heldout_* --ref heldout_B0/base
set -u
OUT=${OUT:?set OUT}
JOBS=${JOBS:-8}
mkdir -p "$OUT"
TUNED="W_mpc.w_a=0.2 W_mpc.w_omega=500 W_mpc.w_pcomz=2e5"

# name | overrides on top of preset=baseline
CANDS=(
  "B0|"
  "W|$TUNED"
  "WS|$TUNED tau_v=0.1 tau_omega=0.15"
  "WSm|$TUNED tau_v=0.15 tau_omega=0.25"
  # Round 2 (after W lost 12 benchmark cases): which weight costs robustness? w_a left at 2 / at 1.
  "Wnoa|W_mpc.w_omega=500 W_mpc.w_pcomz=2e5"
  "Wa1|W_mpc.w_a=1 W_mpc.w_omega=500 W_mpc.w_pcomz=2e5"
)
if [ -n "${ONLY:-}" ]; then
  KEEP=(); for c in "${CANDS[@]}"; do [[ " $ONLY " == *" ${c%%|*} "* ]] && KEEP+=("$c"); done; CANDS=("${KEEP[@]}")
fi

wait_slot() { while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 5; done; }

for c in "${CANDS[@]}"; do
  name=${c%%|*}; over=${c#*|}
  wait_slot
  echo "start heldout $name"
  JAX_PLATFORMS=cpu pixi run python experiments/weight_search.py --mode base --set heldout \
    --base preset=baseline $over --out-dir "$OUT/heldout_$name" > "$OUT/heldout_$name.log" 2>&1 &
  for scene in flat perlin_mild steps; do
    wait_slot
    echo "start v2 $name $scene"
    JAX_PLATFORMS=cpu pixi run python experiments/robustness_eval.py random --bench v2 --seeds 10 \
      --state nominal --scenes $scene --set preset=baseline $over --tag "v2_${name}_${scene}" \
      --out "$OUT/_raw" > "$OUT/v2_${name}_${scene}.log" 2>&1 &
  done
done
wait
# stable names for the timestamped robustness_eval folders
for d in "$OUT"/_raw/*_random_v2_*; do ln -sfn "$(realpath "$d")" "$OUT/${d##*_random_}"; done
echo "all validation runs done"
