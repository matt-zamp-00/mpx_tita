"""Several plain jumps (key 5) in a row, with the setup of the viewer (tita_teleop.py).

The next jump is requested `gap` s after the robot is back in "walk"; gap 0 = the key pressed repeatedly.
Every metric reads the simulator's exact state. After a fall (tilt > 57 deg, as TitaSim.play) the run continues
for --after s, to record what the controller does to the legs of a fallen robot.
Usage: PYTHONPATH=. python experiments/repeat_jump_probe.py --speeds 0 1 --gaps 0 1 --seeds 4 --out f.csv
"""
import argparse
import os

import baseline_eval as be
import mujoco
import numpy as np
import speed_envelope as se
from curb_probe import write_csv
from mpx.utils.teleop import TeleopParams
from mpx.utils.tita_sim import TitaSim

LEGS, WHEELS = [0, 1, 2, 4, 5, 6], [3, 7]
DQ_LEG_MAX = 15.0      # rad/s, leg joints in DDT's URDF (the simulated legs have no speed limit)
COLS = ["t", "mode", "tilt", "pitch", "roll", "h", "v", "vz", "dq_leg", "dq_wheel", "tau_leg", "tau_wheel", "on",
        "h_est", "v_est", "pitch_rate", "cmd_vx", "base_z", "clear", "c_plan", "s_plan"]


def run(wb, vx, gap, seed, n_jumps, after, trace=None, plant="urdf"):
    mujoco.set_mjcb_passive(None)
    model = se.make_plant(plant)
    params = TeleopParams()
    s = TitaSim(model, be.config, wb, params, seed=30000 + seed)
    mujoco.set_mjcb_passive(se.motor_speed_limit(se.WHEEL_SPEED[plant]))
    rng = np.random.default_rng(3000 + seed)
    s.reset("standing", qpos_offset=np.array([0.0, 0.0, rng.uniform(-0.2, 0.2)]))
    rows, jumps, t_fall, t_walk, asked, t_stop = [], [], None, None, 0, None
    prev = s.tele.mode
    t_start = 1.0 + abs(vx) / 1.0 + 1.0
    err = ""
    while s.data.time < t_start + n_jumps * (4.0 + gap):
        t = s.data.time
        if t >= 0.5:
            s.cmd.vx = vx
        if s.tele.mode == "walk" and t >= t_start and t_fall is None:
            t_walk = t if t_walk is None else t_walk
            if asked < n_jumps and (asked == 0 or t >= t_walk + gap):
                s.cmd.request = "jump"
        try:
            s.step()
        except Exception as e:                      # e.g. a planner failing on a fallen robot
            err = f"{type(e).__name__}: {e}"
            break
        d, mode = s.data, s.tele.mode
        if not np.all(np.isfinite(d.qpos)):
            err = "non-finite state"
            break
        m = s.true_measure()
        R = d.xmat[s.base].reshape(3, 3)
        dq = d.qvel[6:]
        tau = d.actuator_force
        if not rows or s.k % 2 == 0 or mode != prev:
            e = s.measure() if s.sensing == "estimated" else m
            gy = d.qvel[3:6]              # base angular velocity, body frame
            rows.append([d.time, s.tele.MODES.index(mode), np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))),
                         -np.degrees(np.arcsin(np.clip(R[2, 0], -1, 1))), np.degrees(np.arctan2(R[2, 1], R[2, 2])),
                         m.com[2] - m.contacts[:, 2].mean(), float(np.cos(m.yaw) * m.vcom[0] + np.sin(m.yaw) * m.vcom[1]),
                         m.vcom[2], np.abs(dq[LEGS]).max(), np.abs(dq[WHEELS]).max(), np.abs(tau[LEGS]).max(),
                         np.abs(tau[WHEELS]).max(), sum(m.on), e.com[2] - e.contacts[:, 2].mean(),
                         float(np.cos(e.yaw) * e.vcom[0] + np.sin(e.yaw) * e.vcom[1]), gy[1], s.cmd.vx, d.qpos[2],
                         m.contacts[:, 2].min(), float(min(s.swing)) if getattr(s, "swing", None) is not None else 1.0,
                         (s.tele.t - s.tele.planner.t0) if getattr(s.tele.planner, "t0", None) is not None else np.nan])
        if mode == "jump_crouch" and prev != "jump_crouch":
            asked += 1
            jumps.append(dict(t=d.time, h=rows[-1][5], v=rows[-1][6], vz=rows[-1][7], pitch=rows[-1][3], rate=rows[-1][15]))
            t_walk = None
        prev = mode
        if t_fall is None and rows[-1][2] > 57:
            t_fall = d.time
        if t_fall is not None and d.time > t_fall + after:
            break
        if t_stop is None and any(str(e[1]).startswith("safety stop") for e in s.tele.events):      # D-96: a stopped robot is a failure
            t_stop = d.time
        if t_stop is not None and d.time > t_stop + after:
            break
        if t_fall is None and asked >= n_jumps and mode == "walk" and t_walk is not None and d.time > t_walk + 3.0:
            break
    a = np.array(rows)
    c = {k: i for i, k in enumerate(COLS)}
    ok = a[:, 0] < (t_fall if t_fall is not None else np.inf)
    post = ~ok
    r = dict(vx=vx, gap=gap, seed=seed, stopped=t_stop is not None, fell=t_fall is not None, jumps=asked, t_fall=t_fall if t_fall else np.nan,
             mode_fall=s.tele.MODES[int(a[post][0, 1])] if post.any() else "",
             tilt_before=a[ok][:, c["tilt"]].max() if ok.any() else np.nan,
             dq_leg_before=a[ok][:, c["dq_leg"]].max(), dq_leg_after=a[post][:, c["dq_leg"]].max() if post.any() else np.nan,
             dq_leg_after_p50=np.median(a[post][:, c["dq_leg"]]) if post.any() else np.nan,
             tau_leg_after=a[post][:, c["tau_leg"]].max() if post.any() else np.nan,
             dq_wheel_after=a[post][:, c["dq_wheel"]].max() if post.any() else np.nan,
             over15_before_ms=float(1e3 * np.sum(np.diff(a[ok][:, 0], append=a[ok][-1, 0]) * (a[ok][:, c["dq_leg"]] > DQ_LEG_MAX))),
             start_rates=" ".join(f"{j['rate']:.1f}" for j in jumps), start_pitch=" ".join(f"{j['pitch']:.0f}" for j in jumps),
             start_v=" ".join(f"{j['v']:.2f}" for j in jumps), start_h=" ".join(f"{j['h']:.2f}" for j in jumps), err=err)
    if trace:
        np.savez(trace, trace=a, cols=np.array(COLS), modes=np.array(s.tele.MODES), events=np.array(s.tele.events, dtype=object),
                 t_fall=np.nan if t_fall is None else t_fall)
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", nargs="+", default=["preset=wb_fast"])
    p.add_argument("--speeds", nargs="+", type=float, default=[0.0, 1.0])
    p.add_argument("--gaps", nargs="+", type=float, default=[0.0, 1.0])
    p.add_argument("--seed0", type=int, default=25)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--jumps", type=int, default=6)
    p.add_argument("--after", type=float, default=1.5)
    p.add_argument("--traces", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.traces:
        os.makedirs(a.traces, exist_ok=True)
    be.apply_overrides(be.config, a.set)
    be.config.h_min = 0.14                           # as the viewer (TeleopParams.standup_h_min)
    wb = be.make_controller(be.config)
    rows = []
    for vx in a.speeds:
        for gap in a.gaps:
            for seed in range(a.seed0, a.seed0 + a.seeds):
                tr = os.path.join(a.traces, f"v{vx:g}_g{gap:g}_s{seed}.npz") if a.traces else None
                r = run(wb, vx, gap, seed, a.jumps, a.after, tr)
                rows.append(r)
                print(" ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()), flush=True)
                write_csv(os.path.abspath(a.out), rows)


if __name__ == "__main__":
    main()
