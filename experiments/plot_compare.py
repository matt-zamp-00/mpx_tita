"""Overlay the trajectories of two or more baseline_eval runs on the same cases.

Each run must have been made with --save-traj. For every trajectory file present in all runs
(traj/<scene>_<scenario>_<repeat>.npz) one figure is written: forward speed and its command, yaw
rate and its command, CoM height above the contacts and its command, base tilt, and the joint
torque norm. A run that fell ends early: the end of its curve is the fall.

Usage (from the mpx_tita root):
    pixi run python experiments/plot_compare.py experiments/results/<A> experiments/results/<B> \
        --labels original baseline --out plots
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="result folders of baseline_eval.py (made with --save-traj)")
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--out", default="plots")
    args = ap.parse_args()
    labels = args.labels or [os.path.basename(r.rstrip("/")) for r in args.runs]
    os.makedirs(args.out, exist_ok=True)
    common = sorted(set.intersection(*[set(os.listdir(os.path.join(r, "traj"))) for r in args.runs]))
    if not common:
        raise SystemExit("no trajectory present in every run (use --save-traj and the same scenes/scenarios)")
    for name in common:
        fig, ax = plt.subplots(5, 1, figsize=(9, 11), sharex=True)
        trajs = [np.load(os.path.join(run, "traj", name)) for run in args.runs]
        longest = max(trajs, key=lambda d: len(d["t"]))   # commands from a run that did not stop early
        t, cmd = longest["t"], longest["cmd"]               # [vx, vz, wz, height]
        ax[0].plot(t, cmd[:, 0], "k--", lw=1, label="command")
        ax[1].plot(t, cmd[:, 2], "k--", lw=1)
        ax[2].plot(t, cmd[:, 3], "k--", lw=1)
        for d, lab in zip(trajs, labels):
            t = d["t"]
            ax[0].plot(t, d["v"], label=lab)
            ax[1].plot(t, d["w"])
            ax[2].plot(t, d["com_h"])
            ax[3].plot(t, np.degrees(d["tilt"]))
            ax[4].plot(t, np.linalg.norm(d["tau"], axis=1))
        for a, yl in zip(ax, ["v [m/s]", "yaw rate [rad/s]", "CoM height [m]", "tilt [deg]", "|tau| [N m]"]):
            a.set_ylabel(yl); a.grid(alpha=0.3)
        ax[0].legend(loc="best"); ax[-1].set_xlabel("t [s]")
        fig.suptitle(name.replace(".npz", ""))
        fig.tight_layout()
        path = os.path.join(args.out, name.replace(".npz", ".png"))
        fig.savefig(path, dpi=110); plt.close(fig)
        print("wrote", path)


if __name__ == "__main__":
    main()
