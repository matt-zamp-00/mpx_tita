"""Error floor of the reference shaper (2026-12-03, see D-44 / D-45 in docs/DECISIONS.md).

The profile of mpc_utils.reference_generator_dfcip_online (critically damped second order with time
constant tau, followed by a slope limit a / alpha) is driven by the tracking commands, and the robot
is assumed to follow the profile exactly. The result is the part of J2_cmd (axes v, w) that no MPC
weight can remove for a given shaper. Approximation: the slope limit is applied to the profile
itself, whereas the controller applies it starting from the measured speed.

Usage (from mpx_tita/experiments):  pixi run python shaper_floor.py
"""
import sys, numpy as np
sys.path.insert(0, ".")
import tracking_scenarios as ts
dt = 0.02   # MPC period: the profile advances one solve at a time
def shape(cmd, tau, slope):
    r = a = 0.0; out = []
    for c in cmd:
        a = a + dt * ((c - r) / tau**2 - 2 * a / tau); rp = r + a * dt
        r = r + np.clip(rp - r, -slope * dt, slope * dt)  # robot = profile, slope limit applied
        out.append(r)
    return np.array(out)
S = {"S0": (0.25, 0.5, 4.0, 1.0), "S1": (0.25, 0.25, 4.0, 1.0), "S2": (0.25, 0.15, 4.0, 3.0),
     "S3": (0.15, 0.25, 4.0, 2.0), "S4": (0.10, 0.15, 4.0, 3.0), "S5": (0.10, 0.10, 6.0, 5.0)}
for fam, trajs in (("tuning", ts.TUNING_TRAJ), ("heldout", ts.HELDOUT_TRAJ)):
    print(fam)
    for name, (tv, tw, a, al) in S.items():
        ev = ew = mv = mw = 0.0; peak_a = peak_al = 0.0
        for sc in trajs.values():
            t = np.arange(0, sc["duration"], dt); c = np.array([sc["command"](x) for x in t])
            pv, pw = shape(c[:, 0], tv, a), shape(c[:, 2], tw, al)
            ev += np.mean((pv - c[:, 0])**2); ew += np.mean((pw - c[:, 2])**2)
            mv += np.mean(c[:, 0]**2); mw += np.mean(c[:, 2]**2)
            peak_a = max(peak_a, np.max(np.abs(np.diff(pv))) / dt); peak_al = max(peak_al, np.max(np.abs(np.diff(pw))) / dt)
        print(f"  {name} tau_v {tv:.2f} tau_w {tw:.2f} a {a} alpha {al}:  v {np.sqrt(ev/mv):.3f}  w {np.sqrt(ew/mw):.3f}   peak a {peak_a:.2f} m/s2, alpha {peak_al:.2f} rad/s2")
