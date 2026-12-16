"""Stand-up from the folded pose, as in the viewer (key 7): transform up, stand-up with the MPC, then standing still (D-99).

The other test sets start standing, so they cannot see a controller that fails here. Success: in "walk" after --duration s.
Usage: PYTHONPATH=. python experiments/standup_probe.py --seed0 25 --seeds 20 --out f.csv --set preset=wb_fast
"""
import argparse
import os

import baseline_eval as be
import mujoco
import numpy as np
import speed_envelope as se
from curb_probe import write_csv
from mpx.utils.teleop import TeleopParams
from mpx.utils.tita_safety import LEGS
from mpx.utils.tita_sim import TitaSim


def run(wb, seed, duration):
    mujoco.set_mjcb_passive(None)                  # not while a model compiles
    s = TitaSim(se.make_plant("urdf"), be.config, wb, TeleopParams(), seed=40000 + seed)
    mujoco.set_mjcb_passive(se.motor_speed_limit(se.WHEEL_SPEED["urdf"]))
    s.reset()
    asked, peak, tilt = False, 0.0, 0.0
    while s.data.time < duration:
        if not asked and s.data.time >= 0.5:
            s.cmd.request, asked = "transform_up", True
        s.step()
        if s.tele.mode not in ("transform_up", "idle"):
            peak = max(peak, float(np.abs(s.data.qvel[6:][LEGS]).max()))
            tilt = max(tilt, float(np.degrees(np.arccos(np.clip(s.data.xmat[s.base][8], -1.0, 1.0)))))
    why = [str(e[1]) for e in s.tele.events if str(e[1]).startswith("safety stop")]
    return dict(h=0.0, seed=seed, result="success" if s.tele.mode == "walk" else "stopped", dq_leg_max=peak,
                peak_tilt=tilt, why=" | ".join(why))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", nargs="+", default=["preset=wb_fast"])
    p.add_argument("--seed0", type=int, default=25)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--duration", type=float, default=11.0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    be.apply_overrides(be.config, a.set)
    be.config.h_min = 0.14                         # as the viewer (TeleopParams.standup_h_min)
    wb = be.make_controller(be.config)
    rows = []
    for seed in range(a.seed0, a.seed0 + a.seeds):
        rows.append(run(wb, seed, a.duration))
        print(" ".join(f"{k}={v:.1f}" if isinstance(v, float) else f"{k}={v}" for k, v in rows[-1].items()), flush=True)
        write_csv(os.path.abspath(a.out), rows)
    print(f"{sum(r['result'] == 'success' for r in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
