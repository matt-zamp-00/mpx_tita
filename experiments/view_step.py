"""Replay a run recorded by step_eval.py --out DIR in the MuJoCo viewer, in real time or slower.
The controller is slower than real time, so a run is recorded first and replayed afterwards.

Usage (from the repository root):  python experiments/view_step.py DIR/curb_default.npz [--speed 0.5]
       --gif FILE.gif writes an animation instead of opening the viewer (MUJOCO_GL=egl without a display)
"""
import argparse
import os
import time

import mujoco
import numpy as np

import step_eval as se


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--speed", type=float, default=0.5, help="1 = real time")
    p.add_argument("--gif", default=None)
    a = p.parse_args()
    d = np.load(a.run)
    model = se.make_scene("curb" if str(d["scenario"]) == "curb" else "flat", float(d["h"]), float(d["edge"]))
    model.vis.global_.fovy = 45                           # the scene files use a narrow angle
    opt = mujoco.MjvOption()
    opt.geomgroup[1] = 0                                  # hide the collision shapes
    data = mujoco.MjData(model)
    t, q = d["t"], d["qpos"]

    def show(i):
        data.qpos[:] = q[i]
        mujoco.mj_forward(model, data)

    if a.gif:
        from PIL import Image
        cam = mujoco.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = 60, -12, 2.0
        frames = []
        with mujoco.Renderer(model, 360, 480) as r:
            for s in np.arange(t[0], t[-1], a.speed * 0.05):
                show(min(int(np.searchsorted(t, s)), len(t) - 1))
                cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.25]
                r.update_scene(data, cam, opt)
                frames.append(Image.fromarray(r.render()))
        frames[0].save(a.gif, save_all=True, append_images=frames[1:], duration=50, loop=0)
        print("written", os.path.abspath(a.gif))
        return

    from mujoco import viewer
    with viewer.launch_passive(model, data) as v:
        v.opt.geomgroup[1] = 0
        v.cam.azimuth, v.cam.elevation, v.cam.distance = 60, -12, 2.0
        while v.is_running():                             # loops until the window is closed
            for i in range(len(t)):
                if not v.is_running():
                    break
                show(i)
                v.cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.25]
                v.sync()
                time.sleep((t[i] - t[i - 1]) / a.speed if i else 0.5)
            time.sleep(1.0)


if __name__ == "__main__":
    main()
