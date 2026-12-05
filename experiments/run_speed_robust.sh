#!/usr/bin/env bash
# Paired robustness at speed (D-54): current wb vs wb + speed-profile limits. Usage: OUT=dir bash experiments/run_speed_robust.sh
set -u
T="wb_tau_max=[80,80,80,20,80,80,80,20]"
go() { # name, overrides...
  n=$1; shift
  JAX_PLATFORMS=cpu nice -n 10 pixi run python experiments/speed_envelope.py --plants urdf --speeds 3 4 --turn 0.5 --seeds 10 \
    --set preset=wb "$@" --out "$OUT/${n}_urdf.csv" > "$OUT/${n}_urdf.log" 2>&1
  JAX_PLATFORMS=cpu nice -n 10 pixi run python experiments/speed_envelope.py --plants fast --speeds 5 --turn 0.5 --seeds 10 \
    --set preset=wb "$@" --out "$OUT/${n}_fast.csv" > "$OUT/${n}_fast.log" 2>&1
}
go ref & go lim a_prof_max=2.0 j_prof_max=6 "$T" & wait
