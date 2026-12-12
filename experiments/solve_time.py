"""D-85: computation time of everything the robot computer runs, with the final configuration (D-83) and realistic
sensing (state estimator, D-72 ... D-82). The simulation itself (mj_step, simulated sensors) is not timed.

Timed per physics step (2 ms, 500 Hz):
  * estimator   StateEstimator.update (every step);
  * fast loop   what has to finish within 2 ms on every step: estimator + process_state + torque layer
                (whole_body_run);
  * MPC tick    every 20 ms: the maneuver planner's schedule (if any) + process_state + the whole-body MPC tick
                (run, blocking); on the robot it runs beside the fast loop and its plan takes effect when it is
                done. D-74 simulates this as a delay uniform in config.mpc_delay_ms = (4, 8) ms: the measured
                tick time must stay inside that range for the realistic-sensing results to hold.
Cold solves (first tick of an episode / after a mode change: 30 iterations, done before the robot moves) are
reported apart.

Scenarios: rolling at 3 m/s with a 1 rad/s turn (speed_envelope.scenario, URDF torque limits); jump onto a 13 cm curb
and over a 10 cm bar (jump_probe.run). Run once per CPU configuration, pinned with taskset, one at a time:

    taskset -c 4 env JAX_PLATFORMS=cpu PYTHONPATH=. .pixi/envs/default/bin/python experiments/solve_time.py --tag P1 --out ../results/<folder>

On the robot (Jetson Orin NX, aarch64 CPU): the same command, without taskset or with the cores the deployment uses.
"""
import argparse
import json
import os
import sys
import time

import jax
import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_eval as be  # noqa: E402
import jump_probe as jp  # noqa: E402
import speed_envelope as se  # noqa: E402
import mpx.utils.tita_estimator as te  # noqa: E402
import mpx.utils.mpc_wrapper_tita_wb as wbw  # noqa: E402
import mpx.utils.tita_sim as tsim  # noqa: E402

STEP = [0]                  # physics step counter (advanced by the patched mj_step)
LOG = []                    # (step, key, seconds, cold)


def _timed(owner, name, key, block=None, cold=None):
    f = getattr(owner, name)

    def g(*a, **k):
        c = bool(cold(*a, **k)) if cold else False
        t = time.perf_counter()
        out = f(*a, **k)
        if block is not None:
            jax.block_until_ready(block(out))
        LOG.append((STEP[0], key, time.perf_counter() - t, c))
        return out
    setattr(owner, name, g)


def instrument():
    step0 = mujoco.mj_step

    def step(*a, **k):
        step0(*a, **k)
        STEP[0] += 1
    mujoco.mj_step = step
    _timed(te.StateEstimator, "update", "est")
    W = wbw.WholeBodyMPCWrapper
    _timed(W, "run", "run", block=lambda o: o[0].X, cold=lambda self, st, *a, **k: int(st.n_solves[0]) == 0)
    _timed(W, "whole_body_run", "wbr", block=lambda o: o[1])
    _timed(W, "process_state", "ps", block=lambda o: o[1])
    # maneuver planner (jumps, steps): the schedule computed at an MPC tick
    import mpx.utils.tita_maneuvers as tman
    import mpx.utils.tita_step as tstep
    for mod in (tstep, tman):
        for cls in [c for c in vars(mod).values() if isinstance(c, type) and "schedule" in vars(c)
                    and c.__module__ == mod.__name__]:
            _timed(cls, "schedule", "plan")


def per_step(log):
    """Seconds per physics step and key; tick steps = steps with an MPC solve."""
    steps = {}
    for s, k, dt, c in log:
        d = steps.setdefault(s, dict(est=0.0, run=0.0, wbr=0.0, ps=[], plan=0.0, cold=False))
        if k == "ps":
            d["ps"].append(dt)
        else:
            d[k] += dt
        d["cold"] |= c
    return steps


def summary(steps, cfg_tag, scen):
    tick, fast, est, solve = [], [], [], []
    for d in steps.values():
        ps = min(d["ps"]) if d["ps"] else 0.0       # run_episode calls it twice (the 2nd for its metrics)
        if d["wbr"] > 0 or d["est"] > 0:
            fast.append(d["est"] + ps + d["wbr"])
            est.append(d["est"])
        if d["run"] > 0 and not d["cold"]:
            tick.append(d["plan"] + ps + d["run"])
            solve.append(d["run"])
    q = lambda x: (1e3 * np.median(x), 1e3 * np.percentile(x, 99), 1e3 * np.max(x)) if len(x) else (np.nan,) * 3
    lo, hi = be.config.mpc_delay_ms
    r = dict(cpu=cfg_tag, scenario=scen, n_ticks=len(tick), tick=q(tick), solve=q(solve), fast=q(fast), est=q(est),
             tick_over_20=float(np.mean(np.array(tick) > 0.020)) if tick else np.nan,
             tick_over_delay_hi=float(np.mean(np.array(tick) > hi / 1e3)) if tick else np.nan,
             fast_over_2=float(np.mean(np.array(fast) > 0.002)) if fast else np.nan)
    f3 = lambda t: f"{t[0]:6.2f} {t[1]:6.2f} {t[2]:6.2f}"
    print(f"{cfg_tag:4s} {scen:14s} ticks {len(tick):4d} | MPC tick (plan+solve) {f3(r['tick'])} | solve {f3(r['solve'])} | "
          f"fast loop {f3(r['fast'])} | estimator {f3(r['est'])} ms (median p99 max) | tick > {hi:.0f} ms "
          f"{100 * r['tick_over_delay_hi']:.1f} %, > 20 ms {100 * r['tick_over_20']:.1f} %; fast loop > 2 ms "
          f"{100 * r['fast_over_2']:.1f} %", flush=True)
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True, help="name of the CPU configuration, e.g. P1, P4, E1, E4, orin")
    p.add_argument("--set", nargs="+", default=[])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    be.apply_overrides(be.config, ["preset=wb_fast", "sensing=estimated"] + a.set)
    be.config.h_min = 0.14                       # as jump_probe.main; the reference generator is built with it
    os.makedirs(a.out, exist_ok=True)
    instrument()
    wb = be.make_controller(be.config)
    cores = sorted(os.sched_getaffinity(0))
    print(f"[{a.tag}] cores {cores}, jax {jax.__version__}, devices {jax.devices()}", flush=True)
    rows = []
    # 1) rolling at 3 m/s with a 1 rad/s turn, realistic sensing
    LOG.clear()
    m, _ = be.run_episode(wb, se.make_plant("urdf"), se.scenario(3.0, 4.0, turn=1.0), state="estimated", seed=0)
    r = summary(per_step(LOG), a.tag, "roll_3ms_turn")
    r["fell"] = bool(m["fell"])
    rows.append(r)
    # 2) jumps (maneuver planner + schedule), realistic sensing as configured
    for kind, h, length in (("curb", 0.13, 0.2), ("obstacle", 0.10, 0.05)):
        LOG.clear()
        res = jp.run(wb, kind, h, length, 5, False, None)
        r = summary(per_step(LOG), a.tag, f"jump_{kind}_{int(100 * h)}cm")
        r["result"] = res["result"]
        rows.append(r)
    with open(os.path.join(a.out, f"solve_time_{a.tag}.json"), "w") as f:
        json.dump(dict(cores=cores, rows=rows, settings=["preset=wb_fast", "sensing=estimated"] + a.set), f, indent=1)


if __name__ == "__main__":
    main()
