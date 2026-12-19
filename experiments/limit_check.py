"""Every maneuver against the factory joint speed limits (D-100): 15 rad/s legs, 50 rad/s wheels.

strict success = the maneuver succeeds AND no true joint speed is ever above its limit, from the start of the run to
its end (TitaSim.dq_peak, every simulation step). Same scenes, starts and success criteria as the probes it calls.

    python experiments/limit_check.py --out F.csv --seed0 5 --seeds 20 --groups stand drive repeat jump over climb
"""
import argparse
import collections
import csv
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_eval as be
import curb_probe as cp
import jump_probe as jp
import repeat_jump_probe as rp
import speed_envelope as se
import standup_probe as sp
import mpx.utils.tita_sim as ts
from mpx.utils.teleop import TeleopParams

LEG, WHEEL = 15.0, 50.0
SIM = [None]          # the TitaSim of the last run


def keep_last_sim():
    orig = ts.TitaSim.reset

    def reset(self, *a, **k):
        SIM[0] = self
        return orig(self, *a, **k)
    ts.TitaSim.reset = reset


def drive(wb, seed, kind):
    """Nominal driving on flat ground: speed steps, turning, height changes; "down": stand up, then lie down."""
    mujoco.set_mjcb_passive(None)
    s = ts.TitaSim(se.make_plant("urdf"), be.config, wb, TeleopParams(), seed=50000 + seed)
    mujoco.set_mjcb_passive(se.motor_speed_limit(se.WHEEL_SPEED["urdf"]))
    s.reset() if kind == "down" else s.reset("standing")
    todo = [(0.5, "transform_up"), (8.0, "transform_down")] if kind == "down" else []
    vx = dict(turn=1.0, fast=3.0).get(kind, 0.0)
    while s.data.time < (14.0 if todo or kind == "down" else 12.0):
        t = s.data.time
        while todo and t >= todo[0][0]:
            s.cmd.request = todo.pop(0)[1]
        if vx:
            s.cmd.vx, s.cmd.wz = vx * (1 < t < 7), 1.0 * (4 < t < 6)
        if kind == "height":
            s.cmd.level = 0 if int(t / 1.5) % 2 else len(s.cmd.height_levels) - 1
        s.step()
    stopped = any(str(e[1]).startswith("safety") for e in s.tele.events)
    return "stopped" if stopped else "success"


def repeat(wb, seed, vx):
    r = rp.run(wb, vx, 0.0, seed, 6, 1.5)
    return "stopped" if r["stopped"] or r["fell"] else "success"


def cases(group, wb):
    J = lambda kind, h, length: lambda sd: jp.run(wb, kind, h, length, sd, False, None)["result"]
    return {
        "stand": [("stand up", lambda sd: sp.run(wb, sd, 9.0)["result"]), ("lie down", lambda sd: drive(wb, sd, "down"))],
        "drive": [(f"drive {k}", lambda sd, k=k: drive(wb, sd, k)) for k in ("turn", "height", "fast")],
        "repeat": [(f"6 jumps {v:g} m/s", lambda sd, v=v: repeat(wb, sd, v)) for v in (0.0, 1.0, 2.0)],
        "jump": [(f"curb {h:g}", J("curb", h, 0.2)) for h in (0.05, 0.07, 0.09, 0.11, 0.13, 0.15, 0.17)],
        "over": [(f"bar {h:g}", J("obstacle", h, 0.05)) for h in (0.06, 0.10, 0.14)]
        + [(f"block {h:g}", J("obstacle", h, 0.15)) for h in (0.06, 0.10)],
        "climb": [(f"climb {h:g}", lambda sd, h=h: cp.run_climb(wb, h, sd, False, 1.0, None)["result"])
                  for h in (0.05, 0.07, 0.09, 0.11, 0.13, 0.15)],
    }[group]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--seed0", type=int, default=25)
    p.add_argument("--seeds", type=int, default=8)
    p.add_argument("--groups", nargs="+", default=["stand", "drive", "repeat", "jump", "over", "climb"])
    p.add_argument("--set", nargs="+", default=["preset=wb_fast"])
    p.add_argument("--names", nargs="+", default=None, help="only these case names (e.g. 'curb 0.17'), to resume a stopped run")
    a = p.parse_args()
    be.config.h_min = 0.14
    be.apply_overrides(be.config, a.set)
    wb = be.make_controller(be.config)
    keep_last_sim()
    cp.OPT.update(curb={}, step_w={}, sensor_seed=-1)
    jp.OPT.update(jump={}, step_w={}, sensor_seed=-1)
    with open(a.out, "w", newline="") as f:
        w = None
        source = be.config.terrain_source
        for group in a.groups:
            be.config.terrain_source = "map" if group == "over" else source      # bars and blocks need the map (D-105)
            for name, run in cases(group, wb):
                if a.names and name not in a.names:
                    continue
                ok = strict = 0
                where = collections.Counter()
                for sd in range(a.seed0, a.seed0 + a.seeds):
                    mujoco.set_mjcb_passive(None)
                    res = run(sd)
                    P = SIM[0].dq_peak
                    leg, wheel = max(v[0] for v in P.values()), max(v[1] for v in P.values())
                    good = res == "success"
                    ok += good
                    strict += good and leg <= LEG and wheel <= WHEEL
                    for m, v in P.items():
                        where["leg@" + m] += good and v[0] > LEG
                        where["wheel@" + m] += good and v[1] > WHEEL
                    row = dict(group=group, name=name, seed=sd, result=res, strict=bool(good and leg <= LEG and wheel <= WHEEL),
                               leg=round(leg, 3), wheel=round(wheel, 3), ms_leg=sum(v[2] for v in P.values()),
                               ms_wheel=sum(v[3] for v in P.values()), leg_mode=max(P, key=lambda m: P[m][0]),
                               wheel_mode=max(P, key=lambda m: P[m][1]))
                    if w is None:
                        w = csv.DictWriter(f, row.keys())
                        w.writeheader()
                    w.writerow(row)
                    f.flush()
                print(f"{name:16s} success {ok}/{a.seeds}, within the limits {strict}/{a.seeds}", {k: v for k, v in where.items() if v}, flush=True)


if __name__ == "__main__":
    main()
