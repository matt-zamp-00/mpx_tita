"""Drive TITA in MuJoCo like the real robot: DDT maneuvers + continuous commands. The standard viewer.

    pixi run python mpx/examples/tita_teleop.py                                          # whole-body MPC (wb_fast)
    pixi run python mpx/examples/tita_teleop.py --curb 0.05                              # with a 5 cm curb ahead
    pixi run python mpx/examples/tita_teleop.py --set preset=wb_unlocked --plant fast    # up to 5 m/s
    pixi run python mpx/examples/tita_teleop.py --set preset=baseline                    # reduced MPC + WBC

The robot starts folded on the ground (as the real one does). Keys (click the viewer first):
    7 transform up     8 transform down     5 jump     6 idle (passive, emergency)
    Up/Down forward speed   Left/Right yaw rate   Space stop
    PgUp/PgDn CoM height level (0.28 / 0.34 / 0.40 m)
    Home/End pitch   Insert/Delete roll   9 level the base
    F8 put one wheel on the curb ahead   F9 level up: bring the other wheel
    F10 jump onto the curb / over the obstacle ahead (D-67)
Headless check of a scripted sequence: --script "7@0.5,5@12,8@16" --duration 22 (key@time).
Design decisions: D-19 ... D-23, D-57 ... D-59 in docs/DECISIONS.md (thesis repository).
"""
import argparse
import contextlib
import os
import sys
import threading
import time

dir_path = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.abspath(os.path.join(dir_path, "..")))
sys.path.append(os.path.abspath(os.path.join(dir_path, "..", "..", "experiments")))
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_command_buffer=")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.abspath(os.path.join(dir_path, "..", "..")))     # this checkout's mpx, not another one
from mpx.utils.cpu import pin_fast_cores
pin_fast_cores()                                  # before JAX creates its threads (D-56)

import jax
import jax.numpy as jnp
import mujoco
import mujoco.viewer
import numpy as np

import mpx.config.config_tita as config
import mpx.utils.mpc_wrapper_dfcip as mpc_wrapper_dfcip
import mpx.utils.sim as sim_utils
from mpx.utils.teleop import DDT, Teleop, TeleopCommand, TeleopParams, joint_pd

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_compilation_cache_dir", "./jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

KEYS = {"5": "jump", "6": "idle", "7": "transform_up", "8": "transform_down"}


@contextlib.contextmanager
def open_viewer(model, data, key_callback):
    """MuJoCo's passive viewer, closed completely on exit. Python would otherwise shut GLFW down
    while the window thread is still closing, which sometimes crashes after the simulation ended."""
    before = set(threading.enumerate())
    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        threads = set(threading.enumerate()) - before
        yield viewer
    for th in threads:
        if th.name.endswith("(_launch_internal)"):
            th.join(timeout=3.0)


def _raw_state(model, data, base_body_id, contact_ids):
    mujoco.mj_subtreeVel(model, data)
    pcom = data.subtree_com[base_body_id].copy()
    vcom = data.subtree_linvel[base_body_id].copy()
    centers = data.geom_xpos[contact_ids].copy()
    Rs = data.geom_xmat[contact_ids].reshape(2, 3, 3).copy()
    radii = model.geom_size[contact_ids, 0].copy()
    feet_vel = np.zeros((2, 3))
    vel = np.zeros(6)
    for i, g in enumerate(contact_ids):
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_GEOM, int(g), vel, 0)
        feet_vel[i] = vel[3:6]
    return pcom, vcom, centers, Rs, radii, feet_vel


def _wheels_in_contact(model, data, contact_ids):
    ids = set(int(g) for g in contact_ids)
    touching = set()
    for i in range(data.ncon):
        c = data.contact[i]
        if c.dist < 1e-3:
            if c.geom1 in ids:
                touching.add(c.geom1)
            if c.geom2 in ids:
                touching.add(c.geom2)
    return len(touching)


def _start_folded(model, data):
    """The robot sitting on the ground with the legs folded (DDT transform_up fold pose): dropped
    from just above the ground under the joint PD, then 2 s of settling."""
    mujoco.mj_resetData(model, data)
    data.qpos[:3] = [0.0, 0.0, 0.25]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[7:] = DDT["up_fold_jpos"]
    mujoco.mj_forward(model, data)
    for _ in range(int(2.0 / model.opt.timestep)):
        data.ctrl[:] = joint_pd(data.qpos[7:], data.qvel[6:], DDT["up_fold_jpos"], DDT["kp"], DDT["kd_up"])
        mujoco.mj_step(model, data)
    data.time = 0.0


def _draw_tof(viewer, sim):
    """What the robot believes: the last ToF readings (yellow) and the estimated curb edge (red: not accepted yet,
    green: used by the planner). Both are moved from the estimator's frame to the world for drawing only (D-97)."""
    scn, est, n = viewer.user_scn, sim.curb, 0
    pe, pt = sim.est.d.xpos[sim.est_ids.base], sim.data.xpos[sim.base]
    yaw = lambda R: np.arctan2(R[3], R[0])
    a = yaw(sim.data.xmat[sim.base]) - yaw(sim.est.d.xmat[sim.est_ids.base])
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    world = lambda p: R @ (np.asarray(p) - pe) + pt
    cl = sim.tele.climber
    if cl is not None and cl.phase in ("search", "runup", "backup"):
        for p in est.points:
            mujoco.mjv_initGeom(scn.geoms[n], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.012), world(p), np.eye(3).ravel(),
                                np.array([1.0, 0.85, 0.0, 1.0], dtype=np.float32))
            n += 1
    if est.best is not None:
        nv, c = est.line()
        c += est.p.edge_margin                             # draw the estimate itself, not the margin
        t, z = np.array([-nv[1], nv[0]]), est.best[3] + est.best[2]
        mid = nv * c + t * (t @ pe[:2])
        ends = [world([*(mid + s * t), z]) for s in (-0.6, 0.6)]
        g = scn.geoms[n]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                            np.array([0.0, 0.9, 0.2, 1.0] if est.ok else [0.9, 0.1, 0.1, 1.0], dtype=np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.01, ends[0], ends[1])
        n += 1
    scn.ngeom = n


def run_wb(args, params):
    """Whole-body MPC for everything on the wheels (mpx/utils/tita_sim.py). See D-59."""
    import speed_envelope as plants
    from baseline_eval import make_controller
    from mpx.utils.tita_sim import TitaSim
    print("Preparing the controller (about a minute, longer the first time)...", flush=True)
    wb = make_controller(config)
    if args.curb:
        import step_eval
        model = step_eval.make_scene("curb", args.curb, 1.5)
        plants.limit_torque(model, args.plant)
    else:
        model = plants.make_plant(args.plant, args.scene)
    sim = TitaSim(model, config, wb, params)
    if args.plant in plants.WHEEL_SPEED:          # after every model is compiled
        mujoco.set_mjcb_passive(plants.motor_speed_limit(plants.WHEEL_SPEED[args.plant]))
    sim.reset(args.start)
    if args.headless:
        log, fell = sim.play(args.script, args.duration)
        print(f"simulated {sim.data.time:.1f} s, {'FELL' if fell else 'no fall'}, max tilt {max(r['tilt'] for r in log):.0f} deg")
        for e in sim.tele.events:
            print("  t=%.2f -> %s" % e)
        last = log[-1]
        print(f"end: x {last['x']:.2f} m, ground under the wheels {last['ground']}, tilt {last['tilt']:.1f} deg")
        if args.log:
            keys = ("t", "h", "z", "v", "x", "roll", "pitch", "yaw", "tilt")
            np.savez(args.log, **{k: np.array([r[k] for r in log]) for k in keys},
                     ground=np.array([r["ground"] for r in log]), events=np.array(sim.tele.events, dtype=object))
        return
    data, cmd = sim.data, sim.cmd
    with open_viewer(model, data, cmd.key_callback) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid, viewer.cam.distance = sim.base, 3.0
        print("Viewer open. Click it, then press 7 to stand up.", flush=True)
        t_next = time.perf_counter()
        keys = sorted((float(t), k) for k, t in (i.split("@") for i in filter(None, args.script.split(","))))
        while viewer.is_running():
            while keys and keys[0][0] <= data.time:
                sim.key(keys.pop(0)[1])
            cl = sim.tele.climber
            slow = args.slow_jump if cl is not None and cl.phase == "jump" else 1.0
            for _ in range(8 if slow == 1.0 else 2):                     # 16 ms of simulation per frame
                sim.step()
            viewer.set_texts((None, None, "\n".join(TeleopCommand.KEYS_HELP), "\n".join(sim.tele.status())))
            if sim.curb is not None:
                _draw_tof(viewer, sim)
            viewer.sync()
            t_next = max(t_next + (8 if slow == 1.0 else 2 * slow) * model.opt.timestep, time.perf_counter() - 0.1)
            time.sleep(max(0.0, t_next - time.perf_counter()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default="flat")
    ap.add_argument("--start", choices=("folded", "standing"), default="folded")
    ap.add_argument("--plant", default="urdf", choices=("ideal", "urdf", "fast"),
                    help="motor limits of the simulated robot (whole-body MPC only)")
    ap.add_argument("--curb", type=float, default=0.0, metavar="H", help="a curb of this height (m), 1.5 m ahead")
    ap.add_argument("--set", nargs="+", default=["preset=wb_fast"], metavar="KEY=VALUE",
                    help="config overrides as in the eval scripts, e.g. preset=baseline")
    ap.add_argument("--param", nargs="+", default=[], metavar="KEY=VALUE",
                    help="TeleopParams overrides, e.g. jump_acc=6.0 height_rate=0.2")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--script", default="", help="key sequence, headless or in the viewer, e.g. '7@0.5,PgDn@14,5@20'")
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--slow_jump", type=float, default=1.0, help="viewer: slow the F10 jump down by this factor")
    ap.add_argument("--log", default=None, help="npz file of the headless trajectory")
    args = ap.parse_args()

    if args.set:
        from baseline_eval import apply_overrides
        print("Config overrides:", apply_overrides(config, args.set))
    params = TeleopParams()
    for kv in args.param:
        k, v = kv.split("=")
        old = getattr(params, k)
        setattr(params, k, v.lower() in ("1", "true", "yes") if isinstance(old, bool) else type(old)(v))
    # The stand-up handover asks for CoM heights below the locomotion range (D-22).
    config.h_min = min(config.h_min, params.standup_h_min)
    if config.mpc_model == "wb":
        return run_wb(args, params)

    model = mujoco.MjModel.from_xml_path(os.path.join(dir_path, "..", "data", "tita", f"scene_{args.scene}.xml"))
    model.opt.timestep = config.dt_sim
    data = mujoco.MjData(model)
    base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, config.base_body_name)
    contact_ids = sim_utils.geom_ids(model, config.contact_frame)

    if args.start == "folded":
        _start_folded(model, data)
    else:
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)

    cmd = TeleopCommand(level=2)
    tele = Teleop(cmd, params, dt=config.dt_sim, start=args.start)

    mpc = mpc_wrapper_dfcip.BatchedMPCControllerWrapper(config, n_env=1)
    theta_prev = 0.0
    raw = _raw_state(model, data, base_body_id, contact_ids)
    tita_state, x0, theta_prev = mpc.process_state(*raw, theta_prev)
    mpc_state = mpc.init_state(x0[None, :])
    # Compile both phases once before the loop.
    for ph in ("W", "W_standup"):
        s, _ = mpc.run(mpc_state, x0[None, :], jnp.asarray([[0.0, 0.0, 0.0, 0.4]]), ph)
        s, tau, *_ = mpc.whole_body_run(s, x0, jnp.asarray(data.qpos)[None], jnp.asarray(data.qvel)[None],
                                        tita_state[6:9][None], tita_state[9:12][None], tita_state[12:15][None],
                                        tita_state[15:18][None], phase=ph, base_rp=np.zeros(2),
                                        com_z_ref=np.array([0.4, 0.0, 0.0]), com_acc_xy=np.zeros(2))
        tau.block_until_ready()

    script = []
    for item in filter(None, args.script.split(",")):
        k, t = item.split("@")
        script.append((float(t), k))
    script.sort()

    def apply_script_key(k):
        if k in KEYS:
            cmd.request = KEYS[k]
        elif k == "PgUp":
            cmd.level = min(cmd.level + 1, 2)
        elif k == "PgDn":
            cmd.level = max(cmd.level - 1, 0)
        elif k.startswith("vx="):
            cmd.vx = float(k[3:])
        elif k.startswith("wz="):
            cmd.wz = float(k[3:])
        elif k.startswith("roll="):
            cmd.roll = float(k[5:])
        elif k.startswith("pitch="):
            cmd.pitch = float(k[6:])
        cmd._clip()

    counter = 0
    log = []
    tau = np.zeros(model.nu)
    mpc_period = round(config.simulation_frequency / config.mpc_frequency)
    wbc_period = config.wbc_period_steps
    last_kind = "pd"

    def step():
        nonlocal counter, mpc_state, theta_prev, tau, last_kind
        raw = _raw_state(model, data, base_body_id, contact_ids)
        pcom, vcom, centers = raw[0], raw[1], raw[2]
        c_z = (centers[0, 2] + centers[1, 2]) / 2.0 - config.wheel_radius
        heading = centers[0] - centers[1]
        fwd = np.array([heading[1], -heading[0]]) / max(np.linalg.norm(heading[:2]), 1e-6)
        n_contact = _wheels_in_contact(model, data, contact_ids)
        kind, out = tele.step(data.qpos[7:].copy(), data.qvel[6:].copy(), pcom[2] - c_z, vcom[2],
                              float(fwd @ vcom[:2]), n_contact)
        if kind == "pd":
            tau = out
            last_kind = "pd"
        else:
            first = last_kind != "mpc" or out["reset_mpc"]
            last_kind = "mpc"
            if first or counter % wbc_period == 0:
                tita_state, x0, theta_prev = mpc.process_state(*raw, theta_prev)
                if first:
                    mpc_state = mpc.init_state(x0[None, :])
                if first or counter % mpc_period == 0:
                    mpc_state, _ = mpc.run(mpc_state, x0[None, :], jnp.asarray(out["cmd"])[None, :], out["phase"])
                axy = None
                if out.get("thrust_acc") is not None:
                    # See D-23: ground reaction force through the CoM during the thrust.
                    # Moment of the ground force about the CoM M = r x f, r = contact - CoM; choose
                    # f_xy so that M = -k_L L (L: centroidal angular momentum, world frame):
                    # f_x = (dx f_z + k L_y) / h, f_y = (dy f_z - k L_x) / h.
                    h_ = float(x0[2] - x0[8])
                    d_ = np.asarray(x0[0:2]) - np.asarray(x0[6:8])
                    L_ = data.subtree_angmom[base_body_id]
                    fz_ = config.mass * (out["thrust_acc"] + config.grav)
                    f_ = np.array([d_[0] * fz_ + params.jump_k_L * L_[1], d_[1] * fz_ - params.jump_k_L * L_[0]]) / h_
                    axy = f_ / config.mass
                ww = None
                if tele.mode == "jump_thrust" and params.jump_wheel_weight != 1.0:
                    # See D-23: wheel tasks down-weighted during the thrust.
                    ww = dict(config.W_wbc[out["phase"]]["weights"])
                    ww["w_lwheel"] = ww["w_lwheel"] * params.jump_wheel_weight
                    ww["w_rwheel"] = ww["w_rwheel"] * params.jump_wheel_weight
                mpc_state, t_, *_ = mpc.whole_body_run(
                    mpc_state, x0, jnp.asarray(data.qpos)[None], jnp.asarray(data.qvel)[None],
                    tita_state[6:9][None], tita_state[9:12][None], tita_state[12:15][None], tita_state[15:18][None],
                    phase=out["phase"], base_rp=out["base_rp"], com_z_ref=out["com_z_ref"], com_acc_xy=axy, ww=ww)
                tau = np.asarray(t_[0])
                if not np.all(np.isfinite(tau)):
                    # Safety net: a failed QP must never reach the motors; drop to the passive state.
                    print(f"t={data.time:.3f}: non-finite WBC torque in mode {tele.mode}, switching to idle")
                    tele._enter("idle")
                    tau = -1.0 * data.qvel[6:]
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
        counter += 1
        if args.log is not None:
            mat = data.xmat[base_body_id].reshape(3, 3)
            log.append(np.concatenate([[data.time, tele.MODES.index(tele.mode), pcom[2] - c_z, vcom[2],
                                        float(fwd @ vcom[:2]), n_contact, tele.h_ref,
                                        np.arctan2(mat[2, 1], mat[2, 2]), -np.arcsin(np.clip(mat[2, 0], -1, 1)),
                                        cmd.vx, cmd.wz, tele.roll, tele.pitch], data.qpos[:3]]))

    if args.headless:
        n = int(args.duration / model.opt.timestep)
        t0 = time.time()
        for i in range(n):
            while script and script[0][0] <= data.time:
                apply_script_key(script.pop(0)[1])
            step()
            if not np.all(np.isfinite(data.qpos)):
                print("non-finite state"); break
        print(f"simulated {data.time:.1f} s in {time.time() - t0:.0f} s")
        for e in tele.events:
            print("  t=%.2f -> %s" % e)
        if args.log:
            np.savez(args.log, log=np.array(log), events=np.array(tele.events, dtype=object))
        return

    with open_viewer(model, data, cmd.key_callback) as viewer:
        viewer.cam.distance *= 5.5
        viewer.sync()
        while viewer.is_running():
            tic = time.perf_counter()
            step()
            if cmd.dirty or counter % 50 == 0:
                cmd.dirty = False
                viewer.set_texts((None, None, "\n".join(TeleopCommand.KEYS_HELP), "\n".join(tele.status())))
            viewer.sync()
            dt = time.perf_counter() - tic
            if dt < model.opt.timestep:
                time.sleep(model.opt.timestep - dt)


if __name__ == "__main__":
    main()
