"""Jumping onto a curb or over an obstacle with F10 (D-67).

The robot stands still about 1.4 m before the rise (random start offset and heading, as curb_probe.py), F10 is
pressed at t = 1 s: it crouches, drives up at the planned speed, jumps, lands and brakes.

Per run: result (success = both wheels on the expected ground 2 s after the maneuver, no fall), the planned
run-up speed and take-off distance, peak tilt / pitch / roll, peak vertical acceleration, peak force of the
rise's face on a wheel (a hit instead of a clearance), the smallest wheel-bottom clearance over the top.
Usage: PYTHONPATH=. python experiments/jump_probe.py --kind curb --heights 0.09 0.13 --seeds 4 --out f.csv
"""
import argparse
import json
import os

import baseline_eval as be
import mujoco
import numpy as np
import perturbations as P
import speed_envelope as se
from curb_probe import Recorder, write_csv
from mpx.utils.tita_maneuvers import JumpParams
from mpx.utils.tita_sim import TitaSim

EDGE = 0.5          # m, x of the face of the rise


class WheelRecorder(Recorder):
    """Recorder of curb_probe.py plus the wheel centres (x, z) and contact flags, for the jump traces.
    Metrics and success read the simulator's exact state (true_measure), not the controller's view (D-82)."""

    def sample(self):
        n = len(self.rows)
        super().sample()
        if len(self.rows) > n:
            m = self.s.true_measure()
            mod, d = self.s.model, self.s.data
            spin = [d.qvel[mod.jnt_dofadr[mod.actuator_trnid[a, 0]]] for a in (3, 7)]
            self.rows[-1] += [m.centres[0, 0], m.centres[0, 2], m.centres[1, 0], m.centres[1, 2], float(m.on[0]), float(m.on[1]),
                              *spin, *self.s.tau[[3, 7]]]

    def save(self, path):
        np.savez(path, trace=np.array(self.rows), cols=np.array(
            "t mode roll pitch tilt wx wy wz cx cy cz vx vy vz ground_l ground_r face_N xl zl xr zr on_l on_r spin_l spin_r tauw_l tauw_r".split()))
OPT = dict(jump={}, step_w={})


def scene(kind, h, length, rng, disturb):
    """curb: a 3 m long block of height h from EDGE on; obstacle: a block `length` long."""
    mujoco.set_mjcb_passive(None)
    spec = mujoco.MjSpec.from_file(os.path.join(be.repo_root, "mpx/data/tita/scene_steps.xml"))
    L = 3.0 if kind == "curb" else length
    g = spec.geom("step_1")              # edited before compiling, see D-52
    g.size, g.pos = [L / 2, 4.0, h / 2], [EDGE + L / 2, 0.0, h / 2]
    g2 = spec.geom("step_2")
    g2.pos = [EDGE + L + 5.0, 0.0, 0.01]
    spec.geom("step_0").pos = [-8.0, 0.0, 0.005]   # the 1 cm platform of scene_steps.xml was under some starts (D-68)
    model = spec.compile()
    model.opt.timestep = be.config.dt_sim
    se.limit_torque(model, "urdf")
    pert = P.sample(rng, 14.0) if disturb else None
    return (pert.apply_model(model) if pert else model), pert


def run(wb, kind, h, length, seed, disturb, traces):
    rng = np.random.default_rng(2000 + seed)
    off = np.array([rng.uniform(-1.0, -0.85), rng.uniform(-0.3, 0.3), rng.uniform(-0.15, 0.15)])
    model, pert = scene(kind, h, length, rng, disturb)
    k = OPT.get("sensor_seed", -1)        # sensor noise / solve delays: one realization per start by default (D-88)
    s = TitaSim(model, be.config, wb, seed=20000 + seed if k < 0 else k)
    s.jump_params = JumpParams(**OPT["jump"])
    s.step_weights = dict(OPT["step_w"])
    s.free_wheels_air = bool(OPT.get("free_wheels", False))
    mujoco.set_mjcb_passive(se.motor_speed_limit(se.WHEEL_SPEED["urdf"]))
    s.reset("standing", qpos_offset=off)
    if pert is not None:
        s.latency = pert.latency_steps(model.opt.timestep)
        s.push = lambda t: pert.push_wrench(t, s.data.xmat[s.base])
    rec = WheelRecorder(s, h)
    res, t_req, t_end, clear = "timeout", 1.0, None, np.inf
    expect = h if kind == "curb" else 0.0
    plan, edge_err = None, np.nan
    while s.data.time < (9.0 if s.tof is None else 22.0):
        if t_req is not None and s.data.time >= t_req:
            s.cmd.request, t_req = "jump_over", None
        s.step()
        rec.sample()
        mode, t = s.tele.mode, s.data.time
        cl = s.tele.climber
        if cl is not None and (plan is None or s.tof is not None) and cl.planner is not None:
            plan = cl.planner
        if cl is not None and cl.phase == "jump" and np.isnan(edge_err):      # planned minus true distance to the edge
            edge_err = cl.distance(s.measure()) - (EDGE - s.true_measure().contacts[:, 0].max())
        if rec.rows and rec.rows[-1][4] > 57 or not np.all(np.isfinite(s.data.qpos)):
            res = "fell"
            break
        if any(str(e[1]).startswith("safety stop") for e in s.tele.events):      # D-96: a stopped robot is a failure
            res = "stopped"
            break
        if mode == "jump_over" and cl is not None and cl.phase == "jump" and cl.planner.t0 is not None:
            m = s.true_measure()
            over = [(c[0] > EDGE - 0.0) and (kind == "curb" or c[0] < EDGE + length) for c in m.centres]
            for i in range(2):
                if over[i] and not m.on[i]:
                    clear = min(clear, m.contacts[i, 2] - h)
        if mode == "walk" and t > 1.1:
            t_end = t_end or t
            if any("aborted" in str(e[1]) or "infeasible" in str(e[1]) for e in s.tele.events):
                res = "aborted"
                break
            if t > t_end + 2.0:
                g = s.true_measure().ground
                past = s.true_measure().centres[:, 0].min() > EDGE + (0 if kind == "curb" else length)
                res = "success" if np.all(np.abs(g - expect) < 0.5 * h) and past else "short"
                break
    ev = [e for e in s.tele.events if not str(e[1]).startswith(("walk",))]
    err = {}
    if s.curb is not None and s.curb.best is not None:       # curb estimate at take-off against the truth (D-97)
        err = dict(est_h=s.curb.best[2] - h, est_sd_s=s.curb.sd[0])
    err["edge_err"] = edge_err
    r = dict(kind=kind, h=h, length=length, seed=seed, disturb=disturb, result=res,
             vx=getattr(plan, "vx", np.nan), d_trig=getattr(plan, "d_trig", np.nan),
             clear_min=clear if np.isfinite(clear) else np.nan, **rec.metrics(1.0, s.data.time),
             **err, events=" | ".join(f"{t:.2f} {e}" for t, e in ev))
    if traces:
        rec.save(os.path.join(traces, f"{kind}_h{h:.3f}_s{seed}{'_d' if disturb else ''}.npz"))
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", nargs="+", default=["preset=wb_fast"])
    p.add_argument("--kind", choices=("curb", "obstacle"), default="curb")
    p.add_argument("--heights", nargs="+", type=float, default=[0.09, 0.13, 0.17])
    p.add_argument("--length", type=float, default=0.2, help="m, obstacle length along the run-up")
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--disturb", action="store_true")
    p.add_argument("--free_wheels", action="store_true", help="no wheel torque while both wheels are in the air (D-68)")
    p.add_argument("--traces", default=None)
    p.add_argument("--jump", nargs="+", default=[], metavar="KEY=VALUE", help="JumpParams, e.g. acc=8")
    p.add_argument("--step_w", nargs="+", default=[], metavar="KEY=VALUE")
    p.add_argument("--grid", default=None, help="JSON list of {name, jump, step_w}: one process runs every set")
    p.add_argument("--sensor_seed", type=int, default=-1,
                   help="seed of the sensor noise and solve delays; -1 (default): 20000 + start seed (D-88); "
                        "0: the single realization used by every result before D-88")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    for key, args in (("jump", a.jump), ("step_w", a.step_w)):
        OPT[key] = {k: eval(v) for k, v in (x.split("=") for x in args)}
    OPT["sensor_seed"] = a.sensor_seed
    out = os.path.abspath(a.out)
    traces = os.path.abspath(a.traces) if a.traces else None
    if traces:
        os.makedirs(traces, exist_ok=True)
    be.apply_overrides(be.config, a.set)
    be.config.h_min = 0.14
    wb = be.make_controller(be.config)
    grid = json.load(open(a.grid)) if a.grid else [dict(name="cli", jump=OPT["jump"], step_w=OPT["step_w"],
                                                         free_wheels=a.free_wheels)]
    rows = []
    for g in grid:
        OPT["jump"], OPT["step_w"] = dict(g.get("jump", {})), dict(g.get("step_w", {}))
        OPT["free_wheels"] = g.get("free_wheels", a.free_wheels)
        print("options", g, flush=True)
        for h in a.heights:
            for seed in range(a.seed0, a.seed0 + a.seeds):
                r = dict(cfg=g["name"], **run(wb, a.kind, h, a.length, seed, a.disturb, traces))
                rows.append(r)
                print(f"{g['name']} {a.kind} {100*h:4.1f} cm seed {seed}: {r['result']:8s} vx {r['vx']:.2f} "
                      f"tilt {r.get('peak_tilt', np.nan):5.1f} pitch {r.get('peak_pitch', np.nan):5.1f} "
                      f"az {r.get('peak_az', np.nan):5.1f} face {r.get('peak_face_N', np.nan):5.0f} N "
                      f"clear {r['clear_min']:.3f} | {r['events']}", flush=True)
                write_csv(out, rows)


if __name__ == "__main__":
    main()
