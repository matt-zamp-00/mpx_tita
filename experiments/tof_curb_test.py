"""Accuracy of the ToF curb estimate (mpx/utils/tita_tof.py) without the controller: the base moves on a prescribed
run-up and the pose given to the estimator has the errors of the state estimator (IMU offset, drifting odometry).
Usage: PYTHONPATH=. python experiments/tof_curb_test.py [--heights ...] [--n 20] [--max_range 2.0]"""
import argparse
import os
import time

import mujoco
import numpy as np

from mpx.utils.tita_tof import CurbEstimator, ToFParams, ToFSensors, rot_rpy

a = argparse.ArgumentParser()
a.add_argument("--heights", nargs="+", type=float, default=[0.0, 0.07, 0.11, 0.15, 0.17])
a.add_argument("--n", type=int, default=20)
a.add_argument("--seed0", type=int, default=100)
a.add_argument("--max_range", type=float, default=2.0)
a = a.parse_args()
EDGE = 0.5
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for h in a.heights:
    spec = mujoco.MjSpec.from_file(os.path.join(root, "mpx/data/tita/scene_steps.xml"))
    g = spec.geom("step_1")
    g.size, g.pos = [1.5, 4.0, max(h, 0.001) / 2], [EDGE + 1.5, 0.0, (h / 2) if h > 0 else -0.5]
    spec.geom("step_0").pos, spec.geom("step_2").pos = [-8.0, 0.0, 0.005], [9.0, 0.0, 0.01]
    m = spec.compile()
    m.opt.timestep = 0.002
    d = mujoco.MjData(m)
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    E, first, wall, miss, false = {1.3: [], 1.1: [], 0.8: [], 0.5: [], 0.4: []}, [], [], 0, 0
    for seed in range(a.seed0, a.seed0 + a.n):
        rng = np.random.default_rng(seed)
        tof = ToFSensors(m, ToFParams(max_range=a.max_range), seed)
        est = CurbEstimator(tof)
        x, y, yaw = EDGE + rng.uniform(-1.5, -1.35), rng.uniform(-0.3, 0.3), rng.uniform(-0.15, 0.15)
        rp, scale, drift = np.radians(rng.uniform(-0.5, 0.5, 2)), 1 + rng.normal(0, 0.02), 0.0
        pos_e, t, v, k = np.array([0.0, 0.0]), 0.0, 0.0, 0
        done, det = set(), None
        while x < EDGE - 0.33:
            v = min(v + 1.5 * 0.002, 1.0) if t > 1.0 else 0.0
            zb = np.interp(t, [0.5, 1.5], [0.445, 0.268])
            pitch, roll = 0.04 * np.sin(6 * t) + 0.03 * (0 < v < 1), 0.01 * np.sin(4 * t)
            step = v * 0.002 * np.array([np.cos(yaw), np.sin(yaw)])
            x, y, pos_e, t = x + step[0], y + step[1], pos_e + scale * step, t + 0.002
            d.time = t
            R = rot_rpy(roll, pitch, yaw)
            d.qpos[:3] = [x, y, zb]
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, R.ravel())
            d.qpos[3:7] = q
            mujoco.mj_kinematics(m, d)
            est.pose(t, np.array([*pos_e, zb + rng.normal(0, 0.002)]), R @ rot_rpy(rp[0], rp[1], 0.0))
            fr = tof.step(d, base)
            if fr is not None:
                t0 = time.perf_counter()
                est.add(*fr, 0.0, yaw)
                wall.append(time.perf_counter() - t0)
            dist = (EDGE - x) / np.cos(yaw)                      # along the heading, from the wheels
            if h == 0 and est.ok and det is None:
                print(f"   false curb, seed {seed}: t {t:.2f}, {est.x[0]:.2f} m ahead, H {est.x[2]:.3f}, gain {est.gain:.0f}, tilt {est.x[4]:.3f}")
            if est.ok and det is None:
                det = dist
            for dd in E:
                if dist <= dd and dd not in done:
                    done.add(dd)
                    if est.ok:
                        n, c = est.line(); c += est.p.edge_margin      # the estimate itself
                        hd = np.array([np.cos(yaw), np.sin(yaw)])
                        E[dd].append([(c - n @ pos_e) / (n @ hd) - dist, np.degrees(est.yaw0 + est.best[1]), est.best[2] - h, *est.sd])
        if det is None:
            miss += 1
        else:
            first.append(det)
    if h == 0:
        print(f"flat ground: {len(first)}/{a.n} false curbs; fit {1e3*np.mean(wall):.1f} ms mean, {1e3*np.max(wall):.0f} max")
        continue
    print(f"curb {100*h:.0f} cm: accepted in {len(first)}/{a.n}, first at {np.mean(first):.2f} m (min {np.min(first):.2f})")
    for dd, e in E.items():
        if e:
            e = np.array(e)
            print(f"   {dd} m before: n {len(e)}  edge error mean {100*e[:,0].mean():+.1f} sd {100*e[:,0].std():.1f} max {100*np.abs(e[:,0]).max():.1f} cm"
                  f" | angle sd {e[:,1].std():.1f} max {np.abs(e[:,1]).max():.1f} deg | height mean {100*e[:,2].mean():+.1f} sd {100*e[:,2].std():.1f} max {100*np.abs(e[:,2]).max():.1f} cm"
                  f" | reported sd {100*e[:,3].mean():.1f} cm {np.degrees(e[:,4].mean()):.1f} deg {100*e[:,5].mean():.1f} cm")
