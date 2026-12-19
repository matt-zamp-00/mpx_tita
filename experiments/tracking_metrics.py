"""Command tracking of the base controller: step responses of every command channel (D-111).

Each case: the robot stands, one command steps at t = 2 s and is held for HOLD s (cases that first drive at a speed: 4.5 s). Measured
from the simulator's exact state, the controller sees only its sensors (estimated sensing, DDT motors, flat ground). Measures
for each case (standard step-response measures, [astrom2008feedback]):
  rise_s     10 % -> 90 % of the step
  overshoot  largest excursion beyond the command, in % of the step
  settle_s   time after the command change until the response stays within the band (5 % of the step, at least the floor)
  ss_err     mean error over the last 2 s of the hold, and its standard deviation (ss_std)
  prof_t95   when the controller's own shaped reference reaches 95 % of the step: the part of the delay that is by design
  overshoot_f, settle_f  the same on the response averaged over 0.5 s (centred). Added after the first runs (D-111): the yaw
             rate of the body carries a ripple of about 0.05 rad/s at 2.6-6.4 Hz caused by sensor noise (zero with exact
             state; a heading wobble of about 0.1 deg), which the raw measures count as overshoot.
plus peak joint speeds against DDT's limits, the safety stop, and the estimator error of the stepped quantity.

  JAX_PLATFORMS=cpu PYTHONPATH=. .pixi/envs/default/bin/python experiments/tracking_metrics.py --seeds 5 6 7 8 9 --out F.csv [--set ...]
"""
import argparse
import csv
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_eval as be  # noqa: E402
import speed_envelope as se  # noqa: E402
from mpx.utils import tita_sim as ts  # noqa: E402
from mpx.utils.teleop import TeleopParams  # noqa: E402

TRACES = None                             # folder for the time series (--traces), None = not saved
T0, T0_DRIVING, HOLD = 2.0, 4.5, 7.0      # s; the step comes later when the robot first has to reach its speed
FLOOR = dict(v=0.03, w=0.03, h=0.005, roll=0.5, pitch=0.5)      # m/s, rad/s, m, deg, deg


def cases():
    """(name, channel, preset speed (m/s) driven from t = 0.5 s, command applied at T0)."""
    c = [(f"speed {v:+g}", "v", 0.0, dict(vx=v)) for v in (0.5, 1.0, 2.0, 3.0, -1.0)]
    c += [(f"yaw {w:g} at {v:g} m/s", "w", v, dict(wz=w)) for v in (0.0, 1.0, 2.0) for w in (0.4, 0.8, 1.5)]
    c += [("yaw 0.8 at 3 m/s", "w", 3.0, dict(wz=0.8)), ("yaw -0.8 at 2 m/s", "w", 2.0, dict(wz=-0.8))]
    c += [(f"height {h:g} at {v:g} m/s", "h", v, dict(level=lv)) for v in (0.0, 1.0) for lv, h in ((1, 0.34), (0, 0.28))]
    c += [("roll 0.2", "roll", 0.0, dict(roll=0.2)), ("pitch 0.4", "pitch", 0.0, dict(pitch=0.4)),
          ("pitch -0.4", "pitch", 0.0, dict(pitch=-0.4))]
    return c


def read(sim, ch, true=True):
    m = sim.true_measure() if true else sim.measure()
    d, b = (sim.data, sim.base) if true else (sim.est.d, sim.est_ids.base)
    R = d.xmat[b].reshape(3, 3)
    if ch == "v":
        return float(np.cos(m.yaw) * m.vcom[0] + np.sin(m.yaw) * m.vcom[1])
    if ch == "w":
        return float(R[2] @ d.qvel[3:6])
    if ch == "h":
        return float(m.com[2] - m.contacts[:, 2].mean())
    if ch == "roll":
        return float(np.degrees(np.arctan2(R[2, 1], R[2, 2])))
    return float(-np.degrees(np.arcsin(np.clip(R[2, 0], -1, 1))))


def run(wb, name, ch, v0, cmd, seed):
    mujoco.set_mjcb_passive(None)
    sim = ts.TitaSim(se.make_plant("urdf"), be.config, wb, TeleopParams(), seed=60000 + seed)
    mujoco.set_mjcb_passive(se.motor_speed_limit(se.WHEEL_SPEED["urdf"]))
    sim.reset("standing")
    t, y, est, ref, prof = [], [], [], [], []
    y0, target, applied = None, None, False
    t0 = T0_DRIVING if v0 else T0
    while sim.data.time < t0 + HOLD:
        if v0 and sim.data.time >= 0.5:
            sim.cmd.vx = v0
        if not applied and sim.data.time >= t0:
            y0 = read(sim, ch)
            for k, val in cmd.items():
                setattr(sim.cmd, k, val)
            sim.cmd._clip()
            applied = True
            target = dict(v=sim.cmd.vx, w=sim.cmd.wz, h=sim.cmd.height, roll=np.degrees(sim.cmd.roll),
                          pitch=np.degrees(sim.cmd.pitch))[ch]
        sim.step()
        if sim.k % 5 == 0 and applied:
            t.append(sim.data.time - t0); y.append(read(sim, ch)); est.append(read(sim, ch, False))
            rr = np.asarray(sim.state.ref_rate).ravel()
            prof.append(rr[0] if ch == "v" else rr[2] if ch == "w" else np.nan)
        if sim.tele.mode == "idle":
            break
    t, y, est, prof = map(np.asarray, (t, y, est, prof))
    if TRACES:      # time series for the figures (D-115)
        np.savez(os.path.join(TRACES, f"{name.replace(' ', '_').replace('/', '')}_s{seed}.npz"), t=t, y=y, est=est, prof=prof,
                 y0=np.nan if y0 is None else y0, target=np.nan if target is None else target)
    stop = next((str(e[1]) for e in sim.tele.events if str(e[1]).startswith("safety")), "")
    fell = sim.tele.mode == "idle" or len(t) == 0 or t[-1] < HOLD - 0.1
    pk = sim.dq_peak
    row = dict(case=name, channel=ch, seed=seed, start=y0, command=target, fell=fell, stop=stop,
               dq_leg=max(v[0] for v in pk.values()), dq_wheel=max(v[1] for v in pk.values()),
               ms_leg=sum(v[2] for v in pk.values()), ms_wheel=sum(v[3] for v in pk.values()))
    if fell:
        return row
    step = target - y0
    e = y - target
    band = max(0.05 * abs(step), FLOOR[ch])
    out = np.flatnonzero(np.abs(e) > band)
    late = t >= HOLD - 2.0
    k = max(1, int(round(0.5 / (t[1] - t[0])))) if len(t) > 1 else 1
    ys = np.convolve(y, np.ones(k) / k, mode="same")
    ok_s = (np.arange(len(t)) >= k // 2) & (np.arange(len(t)) < len(t) - k // 2)
    out_f = np.flatnonzero((np.abs(ys - target) > band) & ok_s)
    frac = (y - y0) / step if abs(step) > 1e-9 else np.full_like(y, np.nan)
    hit = lambda f: float(t[np.argmax(frac >= f)]) if np.any(frac >= f) else np.nan
    pf = (prof - y0) / step if ch in ("v", "w") and abs(step) > 1e-9 else None
    row.update(step=step, rise_s=hit(0.9) - hit(0.1), overshoot=max(0.0, 100 * float(np.nanmax(frac) - 1)) if abs(step) > 1e-9 else np.nan,
               settle_s=float(t[out[-1] + 1]) if len(out) and out[-1] + 1 < len(t) else (0.0 if not len(out) else np.nan),
               ss_err=float(e[late].mean()), ss_std=float(e[late].std()),
               prof_t95=float(t[np.argmax(pf >= 0.95)]) if pf is not None and np.any(pf >= 0.95) else np.nan,
               est_rms=float(np.sqrt(np.mean((est - y) ** 2))), band=band,
               overshoot_f=max(0.0, 100 * float(np.max(((ys - y0) / step)[ok_s]) - 1)) if abs(step) > 1e-9 else np.nan,
               settle_f=float(t[out_f[-1] + 1]) if len(out_f) and out_f[-1] + 1 < len(t) else (0.0 if not len(out_f) else np.nan))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=[5])
    p.add_argument("--cases", nargs="+", default=None, help="substrings of case names")
    p.add_argument("--set", nargs="+", default=["preset=wb_fast"])
    p.add_argument("--out", required=True)
    p.add_argument("--traces", default=None, help="folder: save each run's time series as .npz")
    a = p.parse_args()
    global TRACES
    if a.traces:
        os.makedirs(a.traces, exist_ok=True)
        TRACES = a.traces
    be.config.h_min = 0.14
    print(be.apply_overrides(be.config, a.set), flush=True)
    wb = be.make_controller(be.config)
    rows = []
    for name, ch, v0, cmd in cases():
        if a.cases and not any(s in name for s in a.cases):
            continue
        for s in a.seeds:
            r = run(wb, name, ch, v0, cmd, s)
            rows.append(r)
            print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items()}, flush=True)
            with open(a.out, "w", newline="") as f:
                w = csv.DictWriter(f, sorted({k for q in rows for k in q}, key=lambda k: list(rows[-1]).index(k) if k in rows[-1] else 99))
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
