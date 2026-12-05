"""Stepping experiments of the whole-body MPC (milestones M1-M5 of docs/STEPPING_PLAN.md; D-40 ...).

Scenarios (robot standing still at the start, command speed 0 unless stated):
  roll       no step: the contact schedule is passed with both wheels in contact (M1 check)
  lift       one step in place: shift over the right wheel, lift the left one, put it back (M2)
  march      alternating steps in place (M3), --steps of them
  curb       a curb of height --h ahead (edge at x = --edge): both wheels step up onto it (M4)

The terrain height under each wheel is privileged information read from the simulator (a ray cast
down from the wheel centre against the terrain geoms only), see D-40. Contact with the terrain is
read from MuJoCo's contact list for the logs (lift-off and touchdown times).

Usage (from the repository root):
  JAX_PLATFORMS=cpu pixi run python experiments/step_eval.py lift [--set ...] [--out DIR]
"""
import argparse
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

import baseline_eval as be
import mpx.utils.tita_step as ts

FALL_TILT_RAD = be.FALL_TILT_RAD
# Base of the stepping experiments: the validated whole-body preset (D-39) with the heading held
# during a step sequence (D-42).
STEP_BASE = ["preset=wb", "W_wb.w_theta=1e3"]


def wheel_geometry(model, data, wheel_ids, r):
    contacts, centres = np.zeros((2, 3)), np.zeros((2, 3))
    for i, b in enumerate(wheel_ids):
        c = data.xpos[b].copy()
        a = data.xmat[b].reshape(3, 3)[:, 2]
        w = -np.array([0.0, 0.0, 1.0]) + a * a[2]
        w /= np.linalg.norm(w) + 1e-12
        centres[i], contacts[i] = c, c + r * w
    return contacts, centres


def terrain_height(model, data, xy, z_from):
    """Height of the terrain (geom group 0: floor and steps; the robot's geoms are group 1 / 2)
    below (x, y), by a ray cast down from z_from. Privileged information (D-40)."""
    geomid = np.zeros(1, dtype=np.int32)
    groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    pnt = np.array([xy[0], xy[1], z_from], dtype=float)
    dist = mujoco.mj_ray(model, data, pnt, np.array([0.0, 0.0, -1.0]), groups, 1, -1, geomid)
    return z_from - dist if dist >= 0 else 0.0


def wheel_in_contact(model, data, wheel_geoms):
    on = [False, False]
    for i in range(data.ncon):
        g1, g2 = data.contact[i].geom1, data.contact[i].geom2
        for w, g in enumerate(wheel_geoms):
            if g in (g1, g2):
                on[w] = True
    return on


def make_scene(name, h=0.05, edge=0.15):
    if name == "curb":
        # Edit the scene before compiling it: changing geom_pos / geom_size of a compiled model leaves
        # MuJoCo's collision bounding boxes where they were, and the wheels pass through the curb (D-52).
        spec = mujoco.MjSpec.from_file(os.path.join(be.repo_root, "mpx/data/tita/scene_steps.xml"))
        g = spec.geom("step_1")
        g.size, g.pos = [0.6, 4.0, h / 2], [edge + 0.6, 0.0, h / 2]
        model = spec.compile()
    else:
        model = mujoco.MjModel.from_xml_path(os.path.join(be.repo_root, "mpx/data/tita/scene_flat.xml"))
    model.opt.timestep = be.config.dt_sim
    return model


def build_plan(args, cfg, meas0):
    kw = dict(t_shift=args.t_shift, t_swing=args.t_swing, t_unshift=args.t_unshift, shift_y=args.shift_y,
              apex=args.apex)
    if args.scenario == "roll":
        steps = []
    elif args.scenario == "lift":
        steps = ts.march(1.0, 1, first_stance=1, **kw)
    elif args.scenario == "march":
        steps = ts.march(1.0, args.steps, first_stance=1, pause=args.pause, **kw)
    elif args.scenario == "curb":
        steps = ts.curb_step_up(1.0, args.edge + args.land_margin, args.h, tuple(meas0.contacts[:, 1]),
                                pause=args.pause, **kw)
        s2 = steps[1]            # level up: forward momentum while the rear wheel lifts (D-58)
        s2.v_fwd = args.v2
        s2.land_xy = (args.edge + args.land2, s2.land_xy[1])
        if args.v2:
            s2.com_end = (args.edge + args.end2, 0.0)
    else:
        raise ValueError(args.scenario)
    pl = ts.StepPlanner(cfg.N, cfg.dt_mpc, cfg.wheel_radius, args.height, k_cp=args.k_cp, steps=steps)
    pl.step_mode = not args.no_step_mode
    pl.touchdown_depth = args.td_depth
    pl.settle = args.settle
    pl.pos_hold_max = args.pos_hold
    pl.split_hold = args.split_hold
    pl.pause_hold = args.pause_hold
    return pl


def run(args, mpc, cfg):
    model = make_scene("curb" if args.scenario == "curb" else "flat", args.h, args.edge)
    data = mujoco.MjData(model)
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cfg.base_body_name)
    wheel_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in cfg.body_name]
    wheel_geoms = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in cfg.contact_frame]
    contact_ids = be.sim_utils.geom_ids(model, cfg.contact_frame)
    be._reset_to_initial_state(model, data)
    dt = model.opt.timestep
    n_steps = int(round(args.duration / dt))
    r = cfg.wheel_radius

    def measure():
        contacts, centres = wheel_geometry(model, data, wheel_ids, r)
        ground = np.array([terrain_height(model, data, centres[i, :2], centres[i, 2]) for i in range(2)])
        mujoco.mj_subtreeVel(model, data)
        R = data.xmat[base_id].reshape(3, 3)
        return ts.Meas(contacts=contacts, centres=centres, ground=ground,
                       com=data.subtree_com[base_id].copy(), vcom=data.subtree_linvel[base_id].copy(),
                       yaw=float(np.arctan2(R[1, 0], R[0, 0])))

    planner = build_plan(args, cfg, measure())
    base_kp = list(cfg.wb_kp)
    mpc_state = mpc.reset()
    theta_prev = 0.0
    tau = np.zeros(model.nu)
    log = {k: [] for k in ("t", "yaw", "c_plan", "on", "centre_z", "contact_xy", "com", "tilt", "ground", "tau", "mpc_ms", "dist", "wz", "qpos", "com_ref")}
    fell_at = None
    cmd = np.array([args.v, 0.0, 0.0, args.height])
    last_sched = None
    for k in range(n_steps):
        t = k * dt
        mpc_due = be._mpc_due(k, float(cfg.simulation_frequency), cfg.mpc_frequency)
        wbc_due = k % cfg.wbc_period_steps == 0
        if mpc_due or wbc_due:
            raw = be._gather_raw_state(model, data, base_id, contact_ids)
            tita_state, x0, theta_prev = mpc.process_state(*raw, theta_prev)
        if mpc_due:
            meas = measure()
            sched = planner.schedule(t, meas)
            if args.scenario == "roll" and not args.schedule_in_roll:
                sched = None
            if sched is not None and args.no_comz:
                sched["com_z"] = None
            last_sched = sched
            tic = time.perf_counter()
            mpc_state, _ = mpc.run(mpc_state, x0[None, :], jnp.asarray(cmd)[None, :],
                                   qpos=jnp.asarray(data.qpos.copy())[None, :],
                                   qvel=jnp.asarray(data.qvel.copy())[None, :],
                                   ground=jnp.asarray(meas.ground)[None, :], schedule=sched)
            jax.block_until_ready(mpc_state.X_plan)
            log["mpc_ms"].append(1e3 * (time.perf_counter() - tic))
        if wbc_due:
            # Swing-leg PD gains (experiment, D-42/D-43): the plan's joint trajectory of the leg in
            # the air is tracked with kp * swing_kp_scale (the gains are runtime inputs of the PD layer).
            if args.swing_kp_scale != 1.0:
                kp = list(base_kp)
                if last_sched is not None:
                    for i, leg in enumerate(((0, 1, 2), (4, 5, 6))):
                        if last_sched["c"][0][i] < 0.5:
                            for j in leg:
                                kp[j] = base_kp[j] * args.swing_kp_scale
                cfg.wb_kp = kp
            mpc_state, tau_j, *_ = mpc.whole_body_run(
                mpc_state, x0, jnp.asarray(data.qpos.copy())[None, :], jnp.asarray(data.qvel.copy())[None, :])
            tau = np.asarray(tau_j[0])
            meas = measure()
            zax = data.xmat[base_id].reshape(3, 3)[:, 2]
            tilt = float(np.arccos(np.clip(zax[2], -1.0, 1.0)))
            log["t"].append(t)
            log["yaw"].append(meas.yaw)
            log["c_plan"].append(last_sched["c"][0].tolist() if last_sched is not None else [1.0, 1.0])
            log["on"].append(wheel_in_contact(model, data, wheel_geoms))
            log["centre_z"].append(meas.centres[:, 2].tolist())
            log["contact_xy"].append(meas.contacts[:, :2].reshape(-1).tolist())
            log["com"].append(meas.com.tolist())
            log["tilt"].append(tilt)
            log["ground"].append(meas.ground.tolist())
            log["tau"].append(tau.tolist())
            log["dist"].append(float(np.asarray(mpc_state.dist)[0, 0]))
            log["wz"].append(float(data.qvel[5]))
            log["com_ref"].append(np.r_[last_sched["com_xy"][0], last_sched["g_com"][0]] if last_sched is not None else np.zeros(3))
            log["qpos"].append(data.qpos.copy())          # for experiments/view_step.py
            com_h = meas.com[2] - float(np.mean(meas.ground))
            if not np.all(np.isfinite(tau)) or tilt > FALL_TILT_RAD or com_h < be.FALL_COM_HEIGHT:
                fell_at = t
                break
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
    cfg.wb_kp = base_kp
    return summarize(args, log, fell_at, planner), log


def summarize(args, log, fell_at, planner):
    t = np.array(log["t"])
    on = np.array(log["on"], dtype=bool)
    cz = np.array(log["centre_z"])
    gr = np.array(log["ground"])
    clearance = cz - gr - be.config.wheel_radius       # height of each wheel's lowest point above the terrain
    cplan = np.array(log["c_plan"])
    swings = []
    for st in planner.steps:
        sw = 1 - st.stance
        m = (t >= st.t_lift) & (t < st.t_land)
        if not m.any():
            continue
        after = (t >= st.t_land) & (t < st.t1)
        land_err = None
        if after.any() and st.land:
            i = np.argmax(after)
            land_err = float(np.linalg.norm(np.array(log["contact_xy"])[i].reshape(2, 2)[sw] - st.land["xy"]))
        # Lateral CoM state at lift-off vs the planned one (e0, de0 along n, relative to the stance)
        lift_e = lift_de = None
        if st.latch:
            i = int(np.argmin(np.abs(t - st.t_lift)))
            com_l = np.array(log["com"])[i, :2]
            lift_e = float(np.dot(com_l - st.latch["S"], st.latch["n"]) - st.latch["e0"])
            if i > 0:
                vel = (np.array(log["com"])[i, :2] - np.array(log["com"])[i - 1, :2]) / (t[i] - t[i - 1])
                lift_de = float(np.dot(vel, st.latch["n"]) - st.latch["de0"])
        swings.append(dict(t_lift=st.t_lift, lift_e_err=lift_e, lift_de_err=lift_de, wheel=int(sw), max_clearance=float(clearance[m, sw].max()),
                           airborne_frac=float((~on[m, sw]).mean()),
                           stance_lost=float((~on[m, st.stance]).mean()),
                           on_after=float(on[after, sw].mean()) if after.any() else None,
                           land_err=land_err))
    com = np.array(log["com"])
    xy = np.array(log["contact_xy"])
    out = dict(scenario=args.scenario, fell=fell_at is not None, fall_time_s=fell_at,
               duration=float(t[-1]) if len(t) else 0.0, max_tilt_deg=float(np.degrees(np.max(log["tilt"]))),
               swings=swings, final_ground=gr[-1].tolist(), final_contacts_xy=xy[-1].tolist(),
               final_com=com[-1].tolist(), mpc_ms_mean=float(np.mean(log["mpc_ms"][3:])) if len(log["mpc_ms"]) > 3 else None,
               both_on_at_end=bool(on[-1].all()),
               yaw_drift_deg=float(np.degrees(np.max(np.abs(np.unwrap(log["yaw"]))))),
               width_end=float(np.linalg.norm(xy[-1, :2] - xy[-1, 2:])),
               n_steps_done=int(sum(1 for st in planner.steps if st.t1 <= (t[-1] if len(t) else 0))))
    # Stepping score (D-47): the sequence window [first t0, last t1] and the window after it are
    # judged separately, so a spin after the last step is not mixed with the drift during the steps.
    if planner.steps and len(t):
        t_a, t_b = planner.steps[0].t0, max(st.t1 for st in planner.steps)
        yaw = np.unwrap(np.array(log["yaw"]))
        seq, post = (t >= t_a) & (t < t_b), t >= t_b
        i_a = int(np.argmax(t >= t_a))
        out["n_steps_planned"] = len(planner.steps)
        out["yaw_seq_deg"] = float(np.degrees(np.max(np.abs(yaw[seq] - yaw[i_a])))) if seq.any() else None
        out["yaw_post_deg"] = float(np.degrees(np.max(np.abs(yaw[post] - yaw[post][0])))) if post.any() else None
        out["wz_post_max"] = float(np.max(np.abs(np.array(log["wz"])[post]))) if post.any() else None
        i_b = int(np.argmax(post)) if post.any() else len(t) - 1
        out["com_drift_m"] = float(np.linalg.norm(com[i_b, :2] - com[i_a, :2]))
        errs = [sw["land_err"] for sw in swings if sw["land_err"] is not None]
        out["land_err_rms"] = float(np.sqrt(np.mean(np.square(errs)))) if errs else None
        out["completed"] = bool(fell_at is None and out["n_steps_done"] == len(planner.steps))
        # settled: after the sequence, both wheels down and the yaw rate below 0.3 rad/s
        out["settled"] = bool(out["completed"] and on[-1].all() and (out["wz_post_max"] or 0.0) < 0.3)
    if args.scenario == "curb":
        out["on_curb"] = [bool(g > 0.5 * args.h) for g in gr[-1]]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scenario", choices=["roll", "lift", "march", "curb"])
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--height", type=float, default=be.H0, help="CoM height, m (0.33 leaves the legs room to step, D-58)")
    p.add_argument("--h", type=float, default=0.05)
    p.add_argument("--edge", type=float, default=0.15)
    p.add_argument("--land_margin", type=float, default=0.12)
    p.add_argument("--apex", type=float, default=0.05)
    p.add_argument("--t_shift", type=float, default=0.6)
    p.add_argument("--t_swing", type=float, default=0.3)
    p.add_argument("--shift_y", type=float, default=0.08)
    p.add_argument("--pause", type=float, default=0.0)
    p.add_argument("--t_unshift", type=float, default=0.6)
    p.add_argument("--k_cp", type=float, default=0.0)
    p.add_argument("--v", type=float, default=0.0)
    p.add_argument("--schedule_in_roll", action="store_true")
    p.add_argument("--no_step_mode", action="store_true")
    p.add_argument("--swing_kp_scale", type=float, default=1.0)
    p.add_argument("--td_depth", type=float, default=0.01)
    p.add_argument("--no_comz", action="store_true", help="keep the reference generator's CoM height")
    p.add_argument("--pos_hold", type=float, default=0.0, help="max fore-aft wheel offset of the position hold, m (D-48)")
    p.add_argument("--settle", type=float, default=1.0, help="settle phase after the last step, s (D-46)")
    p.add_argument("--split_hold", action="store_true", help="hold a staggered stance (curb steps, D-53)")
    p.add_argument("--v2", type=float, default=0.0)
    p.add_argument("--land2", type=float, default=0.12)
    p.add_argument("--end2", type=float, default=0.15)
    p.add_argument("--pause_hold", action="store_true", help="hold the position between steps (D-58)")
    p.add_argument("--out", default=None)
    p.add_argument("--variants", default=None, help="json list of {name, set, args} run in one process")
    args = p.parse_args()
    be.apply_overrides(be.config, STEP_BASE + args.set)
    os.chdir(be.repo_root)
    cfg = be.config
    tic = time.time()
    mpc = be.make_controller(cfg)
    print(f"controller ready ({time.time() - tic:.0f}s)", flush=True)
    variants = json.loads(args.variants) if args.variants else [dict(name="default", set=[], args={})]
    results = []
    base_W = dict(cfg.W_wb)
    for var in variants:
        cfg.W_wb.clear(); cfg.W_wb.update(base_W)
        be.apply_overrides(cfg, var.get("set", []))       # runtime weights / gains only
        a = argparse.Namespace(**{**vars(args), **var.get("args", {})})
        if a.duration is None:
            a.duration = {"roll": 6.0, "lift": 4.0, "march": 2.5 + (a.t_shift + a.t_swing + a.t_unshift + a.pause) * a.steps + a.settle + 1.5,
                          "curb": 6.0}[a.scenario]
        tic = time.time()
        res, log = run(a, mpc, cfg)
        res["name"] = var.get("name")
        res["wall_s"] = time.time() - tic
        results.append(res)
        print(json.dumps(res), flush=True)
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            np.savez(os.path.join(args.out, f"{a.scenario}_{var.get('name')}.npz"),
                     scenario=a.scenario, h=a.h, edge=a.edge,
                     **{k: np.asarray(v) for k, v in log.items()})
    if args.out:
        with open(os.path.join(args.out, "results.json"), "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
