"""Speed envelope of the controller on flat ground (2026-12-03): step to v at t = 1 s, hold, stop.

Plants:
  ideal  tita.xml as it is (100 N m on every joint, no speed limit)
  urdf   DDT URDF limits: legs 80 N m, wheels 20 N m and 50 rad/s (= 4.6 m/s)
  fast   as urdf but wheels up to 65 rad/s (= 6.0 m/s): ASSUMED for the "5 m/s unlocked" robot
Wheel torque-speed curve (assumed shape): full torque up to 80 % of the maximum speed, then linear to 0.

Usage (from the mpx_tita root):
  JAX_PLATFORMS=cpu pixi run python experiments/speed_envelope.py --set preset=wb --speeds 2 3 4 5
"""
import argparse
import csv
import os

import baseline_eval as be
import mujoco
import numpy as np
import perturbations as P

WHEEL_SPEED = dict(urdf=50.0, fast=65.0)   # rad/s
WHEEL_EFFORT, LEG_EFFORT = 20.0, 80.0      # N m, tita_description/urdf/robot.urdf


def limit_torque(model, name):
    if name != "ideal":
        lim = np.where(np.arange(model.nu) % 4 == 3, WHEEL_EFFORT, LEG_EFFORT)
        model.actuator_forcerange[:] = np.stack([-lim, lim], axis=1)


def make_plant(name, scene="flat"):
    model = mujoco.MjModel.from_xml_path(os.path.join(be.repo_root, f"mpx/data/tita/scene_{scene}.xml"))
    model.opt.timestep = be.config.dt_sim
    limit_torque(model, name)
    return model


LEG_SPEED = 15.0     # rad/s, leg joints in DDT's URDF (D-98)


def motor_speed_limit(w_wheel, w_leg=LEG_SPEED):
    """mjcb_passive callback: removes the driving torque the motors cannot give at their speed. Full torque up
    to 80 % of the limit, none at the limit; braking torque is kept. w_leg = None: leg motors without limit
    (as before D-98)."""
    def cb(model, data):
        for a in range(8):
            w_max = w_wheel if a in (3, 7) else w_leg
            if w_max is None:
                continue
            dof = model.jnt_dofadr[model.actuator_trnid[a, 0]]
            w = data.qvel[dof]
            lo, hi = model.actuator_forcerange[a]
            tau = float(np.clip(data.ctrl[a], lo, hi) * model.actuator_gear[a, 0])
            if tau * w > 0.0:
                data.qfrc_passive[dof] -= tau * (1.0 - np.clip((w_max - abs(w)) / (0.2 * w_max), 0.0, 1.0))
    return cb


def scenario(v, hold, turn=0.0):
    """turn: yaw rate (rad/s) during 1.5 s of the cruise."""
    seg = [(0.0, 0.0, 0.0, be.H0), (1.0, v, 0.0, be.H0), (1.0 + hold, 0.0, 0.0, be.H0)]
    if turn:
        seg[2:2] = [(hold - 2.0, v, turn, be.H0), (hold - 0.5, v, 0.0, be.H0)]
    return dict(duration=1.0 + hold + 5.0, segments=seg)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", nargs="+", default=[])
    p.add_argument("--speeds", nargs="+", type=float, default=[2.0, 3.0, 4.0, 5.0])
    p.add_argument("--plants", nargs="+", default=["ideal", "urdf"])
    p.add_argument("--hold", type=float, default=6.0)
    p.add_argument("--seeds", type=int, default=0, help="random perturbations per case (0 = nominal)")
    p.add_argument("--turn", type=float, default=0.0)
    p.add_argument("--state", default="nominal")
    p.add_argument("--out", default=None, help="csv file")
    a = p.parse_args()
    out = os.path.abspath(a.out) if a.out else None
    be.apply_overrides(be.config, a.set)
    os.chdir(be.repo_root)
    mpc = be.make_controller(be.config)
    rows = []
    for plant in a.plants:
        mujoco.set_mjcb_passive(None)          # not while a model compiles
        model = make_plant(plant)
        mujoco.set_mjcb_passive(motor_speed_limit(WHEEL_SPEED[plant]) if plant in WHEEL_SPEED else None)
        for v, seed in [(v, s) for v in a.speeds for s in (range(a.seeds) if a.seeds else [None])]:
            sc = scenario(v, a.hold, a.turn)
            # seeded per (seed): the same perturbations for every speed, plant and controller (D-05)
            pert = None if seed is None else P.sample(np.random.default_rng(seed), sc["duration"])
            m, tr = be.run_episode(mpc, model, sc, pert=pert, state=a.state)
            t, sp = tr["t"], tr["v"]
            cruise = (t > 1.0 + a.hold - 2.0) & (t < 1.0 + a.hold)
            whl = np.abs(tr["tau"][:, [3, 7]]).max() if len(t) else np.nan
            row = dict(plant=plant, v=v, seed=seed, fell=m["fell"], fall_t=m["fall_time_s"],
                       v_max=float(sp.max()), v_cruise=float(sp[cruise].mean()) if cruise.any() else np.nan,
                       v_cruise_std=float(sp[cruise].std()) if cruise.any() else np.nan,
                       tilt=m["max_tilt_deg"], wheel_tau_cmd=float(whl),
                       wheel_speed=float(np.abs(sp).max() / be.config.wheel_radius),
                       rmse_h=m["rmse_h"], mpc_ms=m["mpc_ms_mean"])
            rows.append(row)
            print(" ".join(f"{k}={x:.3f}" if isinstance(x, float) else f"{k}={x}" for k, x in row.items()), flush=True)
    if out:
        be.write_csv(out, rows)


if __name__ == "__main__":
    main()
