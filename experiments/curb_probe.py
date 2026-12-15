"""Curb tests that measure smoothness as well as success (D-61).

  roll  : drive straight into a solid curb at a constant speed command, no maneuver. Shows which heights the
          wheels take by themselves (wheel radius 0.0925 m).
  climb : F8 (one wheel up), hold, F9 (level up), as curb_climb_eval.py, from random starts.

Per run it records success and smoothness: peak tilt, roll and pitch, peak body angular rate, peak vertical
acceleration of the CoM (40 ms finite difference), peak horizontal force of the curb's vertical face on a
wheel (a bump), and the duration of each phase. --traces saves a 100 Hz trace per run (npz).
Usage: PYTHONPATH=. python experiments/curb_probe.py climb --heights 0.09 0.11 --seeds 10 --out f.csv
"""
import argparse
import csv
import os

import baseline_eval as be
import mujoco
import numpy as np
import perturbations as P
import speed_envelope as se
import step_eval
from mpx.utils.tita_maneuvers import CurbParams
from mpx.utils.tita_sim import TitaSim

EDGE = 0.5          # m, x of the curb face
OPT = dict(curb={}, step_w={})   # --curb / --step_w


class Recorder:
    """100 Hz samples and the smoothness metrics of one run."""

    def __init__(self, s, h):
        self.s, self.h, self.rows = s, h, []
        m = s.model
        self.step_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "step_1")
        self.wheel_geoms = set(int(g) for g in s.contact_ids)
        self.next = 0.0
        self.face = 0.0
        self.f = np.zeros(6)

    def face_force(self):
        """Largest horizontal contact force between a wheel and the curb's face or top corner (contact normal
        not vertical): the wheel hits the curb instead of being placed on it."""
        d, best = self.s.data, 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if {int(c.geom1), int(c.geom2)} & self.wheel_geoms and self.step_geom in (c.geom1, c.geom2):
                if c.pos[2] < self.h + 0.003 and abs(c.frame[2]) < 0.9:    # face or top corner, not the top
                    mujoco.mj_contactForce(self.s.model, d, i, self.f)
                    frame = c.frame.reshape(3, 3)
                    world = frame.T @ self.f[:3]
                    best = max(best, float(np.hypot(world[0], world[1])))
        return best

    def sample(self):
        s, d = self.s, self.s.data
        self.face = max(self.face, self.face_force())
        if d.time < self.next:
            return
        self.next += 0.01
        R = d.xmat[s.base].reshape(3, 3)
        mujoco.mj_subtreeVel(s.model, d)
        self.rows.append([d.time, s.tele.MODES.index(s.tele.mode),
                          np.degrees(np.arctan2(R[2, 1], R[2, 2])), -np.degrees(np.arcsin(np.clip(R[2, 0], -1, 1))),
                          np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))), *np.degrees(d.qvel[3:6]),
                          *d.subtree_com[s.base], *d.subtree_linvel[s.base], *s.true_measure().ground, self.face])
        self.face = 0.0

    def metrics(self, t0, t1):
        a = np.array(self.rows)
        if len(a) < 5:
            return {}
        w = (a[:, 0] >= t0) & (a[:, 0] <= t1)
        a = a[w] if w.sum() > 5 else a
        vz = a[:, 13]
        acc = (vz[4:] - vz[:-4]) / 0.04 if len(vz) > 4 else np.zeros(1)
        return dict(peak_tilt=np.abs(a[:, 4]).max(), peak_roll=np.abs(a[:, 2]).max(), peak_pitch=np.abs(a[:, 3]).max(),
                    peak_rate=np.linalg.norm(a[:, 5:8], axis=1).max(), peak_az=np.abs(acc).max(),
                    rms_az=float(np.sqrt(np.mean(acc ** 2))), peak_face_N=a[:, 16].max())

    def save(self, path):
        np.savez(path, trace=np.array(self.rows), cols=np.array(
            "t mode roll pitch tilt wx wy wz cx cy cz vx vy vz ground_l ground_r face_N".split()))


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))          # rows of failed runs have fewer fields
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def scene(h, rng, disturb, friction=1.0):
    mujoco.set_mjcb_passive(None)
    model = step_eval.make_scene("curb", h, EDGE)
    se.limit_torque(model, "urdf")
    model.geom_friction[:, 0] *= friction
    pert = P.sample(rng, 14.0) if disturb else None
    return (pert.apply_model(model) if pert else model), pert


def sensor_seed(start_seed):
    """Seed of the sensor noise, biases and solve delays of one episode (D-88). Default (-1): 10000 + the start's seed,
    so every start has its own realization (the same for every controller variant: paired). >= 0: that seed for every
    episode (0 = all results before D-88, which therefore sampled a single noise realization)."""
    k = OPT.get("sensor_seed", -1)
    return 10000 + start_seed if k < 0 else k


def start(model, wb, off, pert, seed=0):
    s = TitaSim(model, be.config, wb, seed=sensor_seed(seed))   # sensor noise / solve delays (D-88)
    s.curb_params = CurbParams(**OPT["curb"])
    s.step_weights = dict(OPT["step_w"])
    mujoco.set_mjcb_passive(se.motor_speed_limit(se.WHEEL_SPEED["urdf"]))
    s.reset("standing", qpos_offset=off)
    if pert is not None:
        s.latency = pert.latency_steps(model.opt.timestep)
        s.push = lambda t: pert.push_wrench(t, s.data.xmat[s.base])
    return s


def run_roll(wb, h, v, level, seed, traces):
    rng = np.random.default_rng(seed)
    model, _ = scene(h, rng, False)
    s = start(model, wb, np.array([-1.0, 0.0, 0.0]), None)
    s.cmd.level = level
    s.cmd._clip()
    rec, res, t_hit, t_up = Recorder(s, h), "stuck", None, None
    while s.data.time < 12.0:
        if s.data.time > 1.5 and t_up is None:
            s.cmd.vx = v
        s.step()
        rec.sample()
        g = s.true_measure().ground
        if rec.rows and rec.rows[-1][4] > 57 or not np.all(np.isfinite(s.data.qpos)):
            res = "fell"
            break
        if t_hit is None and s.true_measure().contacts[:, 0].max() > EDGE - 0.1:
            t_hit = s.data.time
        if np.all(g > 0.5 * h):
            t_up = t_up or s.data.time
            s.cmd.vx = 0.0                     # stop on top: the curb is only 1.2 m long
            if s.data.time > t_up + 1.5:
                res = "up"
                break
    r = dict(mode="roll", h=h, v=v, level=level, seed=seed, result=res, **rec.metrics(t_hit or 0.0, s.data.time))
    if traces:
        rec.save(os.path.join(traces, f"roll_h{h:.3f}_v{v:.1f}_l{level}.npz"))
    return r


def run_climb(wb, h, seed, disturb, hold, traces):
    rng = np.random.default_rng(1000 + seed)                     # same starts as curb_climb_eval.py
    off = np.array([rng.uniform(-0.15, 0.1), rng.uniform(-0.3, 0.3), rng.uniform(-0.2, 0.2)])
    model, pert = scene(h, rng, disturb)
    s = start(model, wb, off, pert, seed)
    s.cmd.request = "curb_up"
    rec = Recorder(s, h)
    t_step1 = t_half = t_f9 = t_top = None
    res = "timeout"
    while s.data.time < 30.0:
        s.step()
        rec.sample()
        mode, t = s.tele.mode, s.data.time
        if rec.rows and rec.rows[-1][4] > 57 or not np.all(np.isfinite(s.data.qpos)):
            res = "fell"
            break
        if any(str(e[1]).startswith("safety stop") for e in s.tele.events):      # D-96: a stopped robot is a failure
            res = "stopped"
            break
        cl = getattr(s.tele, "climber", None)
        if t_step1 is None and cl is not None and getattr(cl, "phase", "") == "step1":
            t_step1 = t
        if mode == "curb_half":
            t_half = t_half or t
            if t > t_half + hold and t_f9 is None:
                t_f9, s.cmd.request = t, "curb_level"
        if mode == "walk" and t_half is None and t > 1.0:
            res = "missed"
            break
        if mode == "walk" and t_f9 is not None:
            t_top = t_top or t
            if t > t_top + 3.0:
                res = "success" if np.all(s.true_measure().ground > 0.5 * h) else "rolled off"
                break
    m1 = {f"{k}_1": v for k, v in rec.metrics(t_step1 or 0.0, t_half or t).items()}
    m2 = {f"{k}_2": v for k, v in rec.metrics(t_f9 or t, t).items()} if t_f9 else {}
    r = dict(mode="climb", h=h, seed=seed, disturb=disturb, result=res,
             t_approach=(t_step1 or np.nan), t_step1=(t_half - t_step1) if t_half and t_step1 else np.nan,
             t_level=(t_top - t_f9) if t_top and t_f9 else np.nan, **m1, **m2)
    if traces:
        rec.save(os.path.join(traces, f"climb_h{h:.3f}_s{seed}{'_d' if disturb else ''}.npz"))
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("test", choices=("roll", "climb"))
    p.add_argument("--set", nargs="+", default=["preset=wb_fast"])
    p.add_argument("--heights", nargs="+", type=float, default=[0.05, 0.07, 0.09, 0.11, 0.13])
    p.add_argument("--speeds", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    p.add_argument("--levels", nargs="+", type=int, default=[2])
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--sensor_seed", type=int, default=-1,
                   help="seed of the sensor noise and solve delays; -1 (default): one per start (D-88); "
                        "0: the single realization used by every result before D-88")
    p.add_argument("--hold", type=float, default=1.0, help="s between one wheel up and F9")
    p.add_argument("--disturb", action="store_true")
    p.add_argument("--traces", default=None, help="folder for 100 Hz traces")
    p.add_argument("--curb", nargs="+", default=[], metavar="KEY=VALUE", help="CurbParams, e.g. t_swing=0.35")
    p.add_argument("--step_w", nargs="+", default=[], metavar="KEY=VALUE", help="MPC weights during steps, e.g. w_rp=1e4")
    p.add_argument("--grid", default=None, help="JSON list of {name, curb, step_w}: one process runs every set (climb only)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    for key, args in (("curb", a.curb), ("step_w", a.step_w)):
        OPT[key] = {k: eval(v) for k, v in (x.split("=") for x in args)}
    OPT["sensor_seed"] = a.sensor_seed
    print("options", OPT, flush=True)
    out = os.path.abspath(a.out)
    traces = os.path.abspath(a.traces) if a.traces else None
    if traces:
        os.makedirs(traces, exist_ok=True)
    be.apply_overrides(be.config, a.set)
    be.config.h_min = 0.14
    wb = be.make_controller(be.config)
    rows = []
    if a.grid:
        import json
        for g in json.load(open(a.grid)):
            OPT["curb"] = {k: tuple(v) if isinstance(v, list) else v for k, v in g.get("curb", {}).items()}
            OPT["step_w"] = dict(g.get("step_w", {}))
            res = []
            for h in a.heights:
                for seed in range(a.seed0, a.seed0 + a.seeds):
                    res.append(dict(cfg=g["name"], **run_climb(wb, h, seed, a.disturb, a.hold, None)))
            rows += res
            ok = [x for x in res if x["result"] == "success"]
            print(f"cfg {g['name']}: success {len(ok)}/{len(res)}  "
                  + " ".join(f"{100*h:.0f}cm {sum(x['result'] == 'success' for x in res if x['h'] == h)}" for h in a.heights)
                  + f"  median tilt2 {np.median([x.get('peak_tilt_2', np.nan) for x in ok]) if ok else np.nan:.0f}", flush=True)
            write_csv(out, rows)
        return
    for h in a.heights:
        if a.test == "roll":
            for lv in a.levels:
                for v in a.speeds:
                    r = run_roll(wb, h, v, lv, 0, traces)
                    rows.append(r)
                    print(f"roll {100*h:4.1f} cm  v {v:.1f}  level {lv}: {r['result']:5s} tilt {r.get('peak_tilt', 0):5.1f}"
                          f"  az {r.get('peak_az', 0):5.1f}  face {r.get('peak_face_N', 0):6.0f} N", flush=True)
                    write_csv(out, rows)
        else:
            for seed in range(a.seed0, a.seed0 + a.seeds):
                r = run_climb(wb, h, seed, a.disturb, a.hold, traces)
                rows.append(r)
                print(f"climb {100*h:4.1f} cm seed {seed}: {r['result']:10s} tilt {r.get('peak_tilt_1', np.nan):4.1f}/"
                      f"{r.get('peak_tilt_2', np.nan):4.1f}  rate {r.get('peak_rate_2', np.nan):5.0f}  az {r.get('peak_az_2', np.nan):5.1f}"
                      f"  face {r.get('peak_face_N_1', np.nan):4.0f}/{r.get('peak_face_N_2', np.nan):4.0f} N"
                      f"  t {r['t_step1']:.1f}/{r['t_level']:.1f} s", flush=True)
                write_csv(out, rows)


if __name__ == "__main__":
    main()
