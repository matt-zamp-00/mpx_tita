"""Estimated vs real state, during a normal run of the standard viewer (tita_teleop.py). See D-72 in docs/DECISIONS.md.

"Real" is the simulator's exact state, which the controller never sees; "estimated" is what the controller uses.
Takes every option of tita_teleop.py, plus --out. With the viewer: drive with the keys, close the window, read the result.

  JAX_PLATFORMS=cpu pixi run python experiments/estimate_check.py                      # viewer
  JAX_PLATFORMS=cpu pixi run python experiments/estimate_check.py --headless --script "7@0.5,vx=1.0@7,vx=0@12" --duration 16

Writes OUT.csv (100 Hz) and OUT.png, and prints the errors. Speeds are those of the centre of mass, forward and sideways
with respect to the robot's own heading. Errors include the sensor delay.
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import mpx.examples.tita_teleop as teleop  # noqa: E402
from mpx.utils.tita_sim import TitaSim  # noqa: E402

ROWS = []
SIGNALS = [("v_fwd", "forward speed", "m/s"), ("v_side", "sideways speed", "m/s"), ("v_up", "vertical speed", "m/s"),
           ("yaw_rate", "yaw rate", "rad/s"), ("height", "CoM height above the wheels", "m"),
           ("roll", "roll", "deg"), ("pitch", "pitch", "deg")]


def signals(meas, R, gyro):
    c, s = np.cos(meas.yaw), np.sin(meas.yaw)
    vx, vy, vz = meas.vcom
    return dict(v_fwd=c * vx + s * vy, v_side=-s * vx + c * vy, v_up=vz, yaw_rate=float(R[2] @ gyro),
                height=meas.com[2] - meas.contacts[:, 2].mean(), roll=np.degrees(np.arctan2(R[2, 1], R[2, 2])),
                pitch=-np.degrees(np.arcsin(np.clip(R[2, 0], -1, 1))), x=meas.com[0], y=meas.com[1])


def record(sim):
    if sim.sensing != "estimated":
        raise SystemExit("sensing=true has no estimate to check")
    t, e = sim.true_measure(), sim.measure()
    a = signals(t, sim.data.xmat[sim.base].reshape(3, 3), sim.data.qvel[3:6])
    b = signals(e, sim.est.d.xmat[sim.est_ids.base].reshape(3, 3), sim.est.d.qvel[3:6])
    ROWS.append(dict(t=sim.data.time, mode=sim.tele.mode, cmd_v=sim.cmd.vx, cmd_w=sim.cmd.wz,
                     **{f"{k}_real": v for k, v in a.items()}, **{f"{k}_est": v for k, v in b.items()},
                     contact_real=sum(t.on), contact_est=sum(e.on)))


def report(out):
    if not ROWS:
        raise SystemExit("nothing recorded")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, ROWS[0].keys())
        w.writeheader()
        w.writerows(ROWS)
    col = {k: np.array([r[k] for r in ROWS]) for k in ROWS[0]}
    mode = col["mode"]
    groups = [("driving (walk)", mode == "walk"),
              ("jumps, climbs, standing up", ~np.isin(mode, ["walk", "idle"]))]
    for name, sel in groups:
        if not sel.any():
            continue
        print(f"\n{name}: {sel.sum() / 100:.1f} s      {'typical (rms)':>14s} {'mean':>9s} {'largest':>9s}")
        for k, label, unit in SIGNALS:
            err = (col[k + "_est"] - col[k + "_real"])[sel]
            print(f"  {label:29s}{np.sqrt(np.mean(err ** 2)):12.4f} {err.mean():+10.4f} {np.abs(err).max():9.4f}  {unit}")
    drift = np.hypot(col["x_est"] - col["x_real"], col["y_est"] - col["y_real"])
    path = np.hypot(np.diff(col["x_real"]), np.diff(col["y_real"])).sum()
    print(f"\nposition error at the end: {drift[-1]:.2f} m after {path:.1f} m (nothing measures the position: it drifts)")
    print(f"number of wheels on the ground estimated correctly: {100 * np.mean(col['contact_real'] == col['contact_est']):.1f} % of the time")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [s for s in SIGNALS if s[0] in ("v_fwd", "v_up", "yaw_rate", "height")]
    fig, ax = plt.subplots(len(show) + 1, 1, figsize=(10, 12), sharex=True, constrained_layout=True)
    for a, (k, label, unit) in zip(ax, show):
        a.plot(col["t"], col[k + "_real"], color="#1f5fa8", lw=2.2, label="real")
        a.plot(col["t"], col[k + "_est"], color="#e07b00", lw=1.0, label="estimated")
        if k in ("v_fwd", "yaw_rate"):
            a.plot(col["t"], col["cmd_v" if k == "v_fwd" else "cmd_w"], color="0.45", lw=1.0, ls="--", label="command")
        a.set_ylabel(f"{label}\n({unit})")
        a.legend(loc="upper right", fontsize=8, ncol=3)
    ax[-1].plot(col["t"], col["v_fwd_est"] - col["v_fwd_real"], color="#a02020", lw=1.0)
    ax[-1].set_ylabel("forward speed error\nestimated - real (m/s)")
    ax[-1].set_xlabel("time (s)")
    for a in ax:
        a.grid(alpha=0.3)
    fig.savefig(out + ".png", dpi=130)
    print(f"\nwritten: {os.path.abspath(out)}.png and .csv")


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--out", default=os.path.join(HERE, "results", "estimate_check"))
    args, rest = p.parse_known_args()
    out = os.path.abspath(args.out)
    if "-h" in rest or "--help" in rest:
        print(__doc__)
    step = TitaSim.step

    def step_and_record(sim):
        step(sim)
        if sim.k % 5 == 0:             # 100 Hz
            record(sim)
    TitaSim.step = step_and_record
    sys.argv = [sys.argv[0]] + rest
    teleop.main()
    report(out)


if __name__ == "__main__":
    main()
