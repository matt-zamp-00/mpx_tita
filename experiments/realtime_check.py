"""Full control loop timing and closed-loop equivalence of the whole-body MPC solvers (D-56).

Times everything the robot computer would run at an MPC tick: state estimation inputs, reference,
observer, solve (blocking), plus the 100 Hz torque step. The simulation itself is not timed.
Usage (from the mpx_tita root):
  taskset -c 0,2,4,6 pixi run python experiments/realtime_check.py --set preset=wb_fast wb_solver=fast
"""
import argparse
import os
import time

import baseline_eval as be
import speed_envelope as se
import jax
import mujoco
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", nargs="+", default=["preset=wb_fast", "wb_solver=fast"])
    p.add_argument("--speed", type=float, default=4.0)
    p.add_argument("--save", default=None)
    a = p.parse_args()
    save = os.path.abspath(a.save) if a.save else None
    be.apply_overrides(be.config, a.set)
    os.chdir(be.repo_root)
    mpc = be.make_controller(be.config)
    ticks, steps = [], []
    run, wbr = mpc.run, mpc.whole_body_run

    def timed(fn, log):
        def f(*args, **kw):
            s = time.perf_counter()
            out = fn(*args, **kw)
            jax.block_until_ready((out[0].X, out[0].t_plan, out[1]))
            log.append(time.perf_counter() - s)
            return out
        return f
    mpc.run, mpc.whole_body_run = timed(run, ticks), timed(wbr, steps)
    m, tr = be.run_episode(mpc, se.make_plant("urdf"), se.scenario(a.speed, 4.0), state="nominal")
    for name, ts in (("MPC tick", ticks[2:]), ("torque step", steps[2:])):
        ts = 1e3 * np.array(ts)
        print(f"{name:12s} median {np.median(ts):6.2f}  p99 {np.percentile(ts, 99):6.2f}  max {ts.max():6.2f} ms  "
              f"over 20 ms: {100 * np.mean(ts > 20):.1f} %")
    print(f"fell {m['fell']}  rmse_v {m['rmse_v']:.4f}  rmse_h {m['rmse_h']:.5f}  max tilt {m['max_tilt_deg']:.3f}  energy {m['energy_J']:.2f}")
    if save:
        np.savez(save, v=tr["v"], tau=tr["tau"], tilt=tr["tilt"])


if __name__ == "__main__":
    main()
