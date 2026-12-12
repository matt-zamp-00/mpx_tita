"""Robustness of climbing a curb one wheel at a time with the DDT-style commands F8 / F9 (D-59).

Each run: stand at a random distance and angle in front of a solid curb, "curb_up", hold the one-wheel stance
1.5 s, "curb_level", then 3 s on top. Success = both wheels on the curb at the end, no fall.
--disturb adds payload, weak motors, low friction, torque latency and a push (perturbations.py, main ranges).
Usage: PYTHONPATH=. python experiments/curb_climb_eval.py --heights 0.05 0.07 --seeds 20 --disturb --out f.csv
"""
import argparse
import os

import baseline_eval as be
import mujoco
import numpy as np
import perturbations as P
import speed_envelope as se
import step_eval
from mpx.utils.tita_sim import TitaSim


def run(wb, h, seed, disturb, only=None):
    rng = np.random.default_rng(1000 + seed)                     # not the starts used for tuning
    off = np.array([rng.uniform(-0.15, 0.1), rng.uniform(-0.3, 0.3), rng.uniform(-0.2, 0.2)])
    mujoco.set_mjcb_passive(None)
    model = step_eval.make_scene("curb", h, 0.5)
    se.limit_torque(model, "urdf")
    pert = P.sample(rng, 14.0) if disturb else P.Perturbation(**dict(push_time_s=float(rng.uniform(5.0, 10.0)),
                                                                     push_dir_rad=float(rng.uniform(-np.pi, np.pi)), **(only or {})))
    model = pert.apply_model(model)
    s = TitaSim(model, be.config, wb, seed=seed)       # seed: sensor noise / solve delays (D-70)
    mujoco.set_mjcb_passive(se.motor_speed_limit(se.WHEEL_SPEED["urdf"]))
    s.reset("standing", qpos_offset=off)
    s.latency = pert.latency_steps(model.opt.timestep)
    s.push = lambda t: pert.push_wrench(t, s.data.xmat[s.base])
    s.cmd.request = "curb_up"
    tilt, t_half, half, t_top, res = 0.0, None, False, None, "timeout"
    while s.data.time < 30.0:
        s.step()
        R = s.data.xmat[s.base].reshape(3, 3)
        tilt = max(tilt, float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))))
        mode = s.tele.mode
        if tilt > 57 or not np.all(np.isfinite(s.data.qpos)):
            res = "fell"
            break
        if mode == "curb_half":
            t_half = t_half or s.data.time
            if s.data.time > t_half + 1.5:
                half, s.cmd.request = True, "curb_level"
        if mode == "walk" and not half and s.data.time > 1.0:
            res = "missed"                                       # first wheel not up: back to driving
            break
        if mode == "walk" and half:
            t_top = t_top or s.data.time
            if s.data.time > t_top + 3.0:
                res = "success" if np.all(s.true_measure().ground > 0.5 * h) else "rolled off"   # truth, not the estimate
                break
    return dict(h=h, seed=seed, disturb=disturb, result=res, half=half, tilt=tilt, push_n=pert.push_force_n if disturb else 0.0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", nargs="+", default=["preset=wb_fast"])
    p.add_argument("--heights", nargs="+", type=float, default=[0.03, 0.05, 0.07, 0.09])
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--seed0", type=int, default=0, help="first seed")
    p.add_argument("--disturb", action="store_true")
    p.add_argument("--one_at_a_time", action="store_true", help="each disturbance alone, at a medium level")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = os.path.abspath(a.out)
    be.apply_overrides(be.config, a.set)
    be.config.h_min = 0.14
    wb = be.make_controller(be.config)
    rows = []
    if a.one_at_a_time:
        for only in (dict(latency_ms=4.0), dict(latency_ms=8.0), dict(payload_kg=2.0), dict(strength_scale=0.8),
                     dict(friction_scale=0.5), dict(joint_damping=1.0), dict(push_force_n=30.0), dict(push_force_n=60.0)):
            r = [run(wb, a.heights[0], seed, False, only) for seed in range(a.seeds)]
            rows += [dict(x, only=str(only)) for x in r]
            print(f"{str(only):28s} " + ", ".join(f"{k} {sum(x['result'] == k for x in r)}" for k in
                  ("success", "rolled off", "missed", "fell")) + f" of {len(r)}", flush=True)
            be.write_csv(out, rows)
        return
    for h in a.heights:
        for seed in range(a.seed0, a.seed0 + a.seeds):
            rows.append(run(wb, h, seed, a.disturb))
        r = [x for x in rows if x["h"] == h]
        print(f"{100 * h:.0f} cm disturb {a.disturb}: " + ", ".join(
            f"{k} {sum(x['result'] == k for x in r)}" for k in ("success", "rolled off", "missed", "fell", "timeout"))
            + f" of {len(r)}; median tilt {np.median([x['tilt'] for x in r]):.0f}", flush=True)
        be.write_csv(out, rows)


if __name__ == "__main__":
    main()
