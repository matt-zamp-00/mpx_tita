"""Headless benchmark of the TITA MPC + WBC baseline (Phase 1).

Runs a fixed set of scripted command scenarios on each MuJoCo scene with the exact control loop
of mpx/examples/mjx_tita.py (MPC at config.mpc_frequency, WBC at config.whole_body_frequency,
physics at config.simulation_frequency) and writes one metrics row per (scene, scenario).

The scenarios and metrics are reused unchanged to compare every controller variant, so keep them
fixed once the numbers are in the thesis (add new ones instead of editing).

Usage (from the mpx_tita root):
    pixi run python experiments/baseline_eval.py                       # all scenes, all scenarios
    pixi run python experiments/baseline_eval.py --scenes flat --scenarios stand vx_step
    pixi run python experiments/baseline_eval.py --save-traj           # also store per-step logs
    pixi run python experiments/baseline_eval.py --repeats 5           # success rate, mean ± std

Output: experiments/results/<timestamp>_<tag>/
    meta.json     git commit, settings, scenarios
    metrics.csv   one row per run (scene, scenario, repeat)
    summary.csv   per (scene, scenario): success rate, fall time and metrics mean/std over repeats
    traj/*.npz    per-step logs at the WBC rate (--save-traj)
"""
import argparse
import collections
import csv
import datetime
import json
import os
import subprocess
import sys
import time

dir_path = os.path.dirname(os.path.realpath(__file__))
repo_root = os.path.abspath(os.path.join(dir_path, ".."))
sys.path.append(repo_root)
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_command_buffer=")

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

import mpx.config.config_tita as config
from mpx.utils.tita_safety import LEGS, SafetyStop, leg_speed_guard
import mpx.utils.mpc_wrapper_dfcip as mpc_wrapper_dfcip
import mpx.utils.mpc_wrapper_tita_wb as mpc_wrapper_tita_wb
import mpx.utils.sim as sim_utils
import mpx.utils.tita_estimator as tita_estimator
from mpx.examples.mjx_tita import _gather_raw_state, _mpc_due, _reset_to_initial_state

jax.config.update("jax_enable_x64", True)

H0 = float(config.com_z_to_track)
START_DEPTH = 3.6e-3      # m, just above the wheel penetration of the usual start on flat ground (3.5 mm)

# ---------------------------------------------------------------------------------------------
# Scenarios: piecewise-constant commands. Each segment is (t_start [s], vx [m/s], wz [rad/s],
# height [m]). vz (2nd MPC input) is always 0. The last segment holds until `duration`.
# ---------------------------------------------------------------------------------------------
SCENARIOS = {
    "stand":     dict(duration=6.0,  segments=[(0.0, 0.0, 0.0, H0)]),
    "vx_step":   dict(duration=10.0, segments=[(0.0, 0.0, 0.0, H0), (1.0, 1.0, 0.0, H0),
                                               (6.0, 0.0, 0.0, H0)]),
    "vx_fast":   dict(duration=10.0, segments=[(0.0, 0.0, 0.0, H0), (1.0, 2.0, 0.0, H0),
                                               (6.0, 0.0, 0.0, H0)]),
    "backward":  dict(duration=9.0,  segments=[(0.0, 0.0, 0.0, H0), (1.0, -0.5, 0.0, H0),
                                               (5.0, 0.0, 0.0, H0)]),
    "turn":      dict(duration=9.0,  segments=[(0.0, 0.0, 0.0, H0), (1.0, 0.0, 1.0, H0),
                                               (5.0, 0.0, 0.0, H0)]),
    "arc":       dict(duration=10.0, segments=[(0.0, 0.0, 0.0, H0), (1.0, 0.8, 0.5, H0),
                                               (6.0, 0.0, 0.0, H0)]),
    "height":    dict(duration=10.0, segments=[(0.0, 0.0, 0.0, H0), (1.0, 0.0, 0.0, 0.30),
                                               (5.0, 0.0, 0.0, 0.38)]),
}
SCENES = ["flat", "rough", "perlin", "stairs", "steps", "perlin_mild"]

# Benchmark definitions (robustness_eval.py random --bench).
#   v1  Phase 2 (2026-11-24): every scenario on flat/rough/perlin/stairs. The stairs scene is a continuous
#       27 deg staircase (5 cm risers, 10 cm treads, shorter than the 18 cm wheel), and vx_fast drives
#       at 2 m/s on uneven terrain: partly beyond what this robot should be asked to do blind.
#   v2  realistic operating envelope (decided 2026-11-26): flat; perlin at 50% amplitude (scene_perlin_mild.xml,
#       ~6 cm of undulation, passed without perturbation); 1 and 2 cm curbs (scene_steps.xml, the range a
#       wheel can climb without stepping). At most 1 m/s on terrain (vx_fast only on flat). Rough (3-5 cm
#       box edges), full perlin and the stairs stay out (see experiments/curb_envelope.py).
BENCHMARKS = {
    "v1": dict(scenes=["flat", "rough", "perlin", "stairs"], terrain_max_speed=None),
    "v2": dict(scenes=["flat", "perlin_mild", "steps"], terrain_max_speed=1.0),
}


def max_speed(scenario):
    return max(abs(seg[1]) for seg in scenario["segments"])


def in_benchmark(bench, scene, scenario_name):
    """Whether (scene, scenario) is a case of benchmark `bench`."""
    b = BENCHMARKS[bench]
    if scene not in b["scenes"]:
        return False
    limit = b["terrain_max_speed"]
    return scene == "flat" or limit is None or max_speed(SCENARIOS[scenario_name]) <= limit

SETTLE_S = 1.5          # seconds after each command change excluded from the "steady" errors
FALL_TILT_RAD = 1.0     # base tilt (angle between base z-axis and world z) that counts as a fall
FALL_COM_HEIGHT = 0.15  # CoM height above the wheel-contact midpoint that counts as a fall


def command_at(segments, t):
    seg = segments[0]
    for s in segments:
        if t >= s[0]:
            seg = s
    _, vx, wz, h = seg
    return np.array([vx, 0.0, wz, h], dtype=np.float64)


def time_since_change(segments, t):
    starts = [s[0] for s in segments if s[0] <= t]
    return t - max(starts)


def git_info(path):
    def run(*args):
        try:
            return subprocess.check_output(["git", "-C", path, *args], text=True).strip()
        except Exception:
            return None
    return dict(commit=run("rev-parse", "HEAD"), branch=run("rev-parse", "--abbrev-ref", "HEAD"),
                dirty=bool(run("status", "--porcelain")))


def apply_overrides(cfg, items):
    """Apply --set overrides to the config module before the controller is built.
    "key=value" sets cfg.key; "W_mpc.key=value" / "W_wbc.key=value" set a weight in every phase.
    Values are parsed as Python literals (1e6, 24, [0, 0, 1e2]), else kept as strings (dcm)."""
    import ast
    applied = {}
    expanded = []
    for item in items or []:   # "preset=NAME" -> the overrides of cfg.PRESETS[NAME]
        key, _, raw = item.partition("=")
        if key == "preset":
            if raw not in cfg.PRESETS:
                raise KeyError(f"--set: unknown preset {raw}, choose from {sorted(cfg.PRESETS)}")
            expanded += cfg.PRESETS[raw]
            applied["preset"] = raw
        else:
            expanded.append(item)
    for item in expanded:
        key, _, raw = item.partition("=")
        try:
            value = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            value = raw
        if key.startswith("W_wb."):          # whole-body MPC weights: a flat dict (D-36)
            name = key[5:]
            if name not in cfg.W_wb:
                raise KeyError(f"--set: W_wb has no weight {name}")
            cfg.W_wb[name] = value
        elif key.startswith(("W_mpc.", "W_wbc.")):
            table, name = key.split(".", 1)
            for phase in getattr(cfg, table).values():
                if name in phase["weights"]:
                    phase["weights"][name] = value
                elif name in phase:            # phase-level entries, e.g. W_wbc.wheel_integral_max
                    phase[name] = value
                else:
                    raise KeyError(f"--set: {table} has no weight {name}")
        else:
            if not hasattr(cfg, key):
                raise KeyError(f"--set: config has no attribute {key}")
            setattr(cfg, key, value)
        applied[key] = value
    return applied


def make_controller(cfg, n_env=1):
    """The controller selected by cfg.mpc_model: "dfcip" (reduced MPC + WBC, the baseline) or "wb"
    (whole-body MPC). See D-31 in docs/DECISIONS.md."""
    kind = getattr(cfg, "mpc_model", "dfcip")
    if kind == "dfcip":
        return mpc_wrapper_dfcip.BatchedMPCControllerWrapper(cfg, n_env=n_env)
    if kind == "wb":
        return mpc_wrapper_tita_wb.WholeBodyMPCWrapper(cfg, n_env=n_env)
    raise ValueError(f"unknown mpc_model {kind}")


def rmse(x):
    x = np.asarray(x)
    return float(np.sqrt(np.mean(x ** 2))) if x.size else float("nan")


STATE_SOURCES = ("true", "nominal", "estimated")


def nominal_estimate(nominal_model, nominal_data, data):  # See D-07 in docs/DECISIONS.md
    """What the real robot can compute: the measured qpos/qvel through the *nominal* model
    (kinematics, CoM and CoM velocity), with no knowledge of payload or other perturbations.
    Fills nominal_data in place; pass it to _gather_raw_state instead of the simulator's data."""
    nominal_data.qpos[:] = data.qpos
    nominal_data.qvel[:] = data.qvel
    mujoco.mj_kinematics(nominal_model, nominal_data)
    mujoco.mj_comPos(nominal_model, nominal_data)
    mujoco.mj_comVel(nominal_model, nominal_data)
    return nominal_data


CURB_TOL = 0.003        # m, how far a wheel may sink below the top of a curb and still count as on it


def curb_metrics(model, wheel_ids, wheels):
    """Curbs (box geoms "step_*") that the robot really climbed: both wheels on top of the same
    platform at the same time. Surviving is not climbing. See D-51 in docs/DECISIONS.md.
    wheels: (T, 2, 3) true wheel centres. wheels_x_max / _min: furthest x reached by both wheels."""
    climbed = []
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if not name.startswith("step_") or len(wheels) == 0:
            continue
        pos, size = model.geom_pos[g], model.geom_size[g]   # axis-aligned boxes of the world body
        inside = np.all(np.abs(wheels[:, :, :2] - pos[:2]) <= size[:2], axis=-1)
        bottom = wheels[:, :, 2] - model.geom_size[wheel_ids, 0]
        if np.any(np.all(inside & (bottom >= pos[2] + size[2] - CURB_TOL), axis=1)):
            climbed.append(name)
    x = wheels[:, :, 0] if len(wheels) else np.full((1, 2), np.nan)
    return dict(curbs_climbed=" ".join(climbed),
                wheels_x_max=float(x.min(axis=1).max()), wheels_x_min=float(x.max(axis=1).min()))


def run_episode(mpc, model, scenario, pert=None, state="true", seed=0, passive_cb=None, lift_start=False):
    """One episode; returns (metrics dict, trajectory dict). pert: perturbations.Perturbation of
    the simulated robot (None = nominal); the controller always keeps its nominal model.
    state: where the controller's state (CoM, CoM velocity, wheel poses) comes from:
      "true"    the simulator (data.subtree_com etc.): privileged, used in Phases 1-2;
      "nominal" the measured qpos/qvel through the nominal model (nominal_estimate), as on the
                real robot. Identical to "true" when the plant is not perturbed in mass.
      "estimated" only the real robot's sensors (noisy, delayed joints and IMU) through the state
                estimator of mpx/utils/tita_estimator.py, plus the MPC solve delay and the actuation
                delay of config (D-70 ... D-74). Metrics are always computed from the true state.
    seed: sensor noise, biases and solve delays of an "estimated" episode."""
    if state not in STATE_SOURCES:
        raise ValueError(f"state must be one of {STATE_SOURCES}")
    nominal_model = model
    if pert is not None:
        model = pert.apply_model(model)
    nominal_data = mujoco.MjData(nominal_model) if state == "nominal" else None
    data = mujoco.MjData(model)
    estimated = state == "estimated"
    base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, config.base_body_name)
    contact_ids = sim_utils.geom_ids(model, config.contact_frame)
    act_dof = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    sim_frequency = float(config.simulation_frequency)
    dt = model.opt.timestep
    wbc_period = config.wbc_period_steps
    n_steps = int(round(scenario["duration"] / dt))
    segments = scenario["segments"]

    _reset_to_initial_state(model, data)
    if pert is not None:
        pert.apply_initial_state(model, data)
    if lift_start:                 # on uneven ground a wheel could start up to 22 mm inside the ground (D-107)
        mujoco.mj_forward(model, data)
        depth = max([0.0] + [-data.contact[i].dist for i in range(data.ncon)])
        if depth > START_DEPTH:
            data.qpos[2] += depth - START_DEPTH
            mujoco.mj_forward(model, data)
    latency = pert.latency_steps(dt) if pert is not None else 0
    pending = collections.deque()  # (physics step at which to apply, torques)
    # Drive-level PD (MIT mode), see D-87: only for the whole-body MPC's torque layer.
    drive_pd = bool(getattr(config, "drive_pd", False)) and hasattr(mpc, "whole_body_setpoints")
    drv = None
    tau_lim = np.asarray(getattr(config, "wb_tau_max", np.inf), float)
    mpc_state = mpc.reset()
    theta_prev = theta_true = 0.0
    plan_pending = None            # (step it takes effect, step solved, MPC state): solve delay, D-74
    if estimated:                  # See D-70 ... D-74 in docs/DECISIONS.md
        est_model = mujoco.MjModel.from_xml_path(config.model_path)
        est_model.opt.timestep = dt
        est_base = mujoco.mj_name2id(est_model, mujoco.mjtObj.mjOBJ_BODY, config.base_body_name)
        est_contacts = sim_utils.geom_ids(est_model, config.contact_frame)
        sensors = tita_estimator.Sensors(model, tita_estimator.SensorParams(**config.sensor_params), seed=seed)
        sensors.reset(data)
        est = tita_estimator.StateEstimator(est_model, config, tita_estimator.EstimatorParams(**config.estimator_params))
        est.reset(sensors.read(data))
        latency += int(config.act_delay_steps)
        rng = np.random.default_rng(seed)
        mpc_period = round(sim_frequency / config.mpc_frequency)
    tau = jnp.zeros((1, model.nu))
    x0 = None
    tita_state = None
    # torque_lookahead_ms < 0: read the plan ahead by the fraction -torque_lookahead_ms of this episode's actuation
    # latency (-1 = all of it), i.e. a latency known from a measurement on the robot (D-87). Restored at the end.
    lookahead_cfg = getattr(config, "torque_lookahead_ms", 0.0)
    if lookahead_cfg < 0:
        config.torque_lookahead_ms = -lookahead_cfg * 1e3 * latency * dt

    mujoco.set_mjcb_passive(passive_cb)      # motor speed limits of the plant (D-107); set after every model is compiled
    log = {k: [] for k in ("t", "cmd", "v", "w", "com_h", "tilt", "tau", "power", "prof", "wheels")}
    # Shaped command profile of the MPC reference generator ([v, acc_v, omega, acc_omega],
    # MPCState.ref_rate): separates the lag of the reference shaping from the controller's
    # own tracking error (rmse_*_prof). See D-24 in docs/DECISIONS.md.
    prof = np.zeros(4)
    mpc_ms, wbc_ms = [], []
    fell_at = None
    # Safety stop (D-94, D-96): recorded, not applied, so the episode itself is the same with and without it.
    safety, stop_at, stop_why, dq_leg_max = SafetyStop(config), None, "", 0.0
    dq_wheel_max = over_leg_ms = over_wheel_ms = 0.0      # true speeds against 15 / 50 rad/s (D-107)

    for k in range(n_steps):
        t = k * dt
        # Continuous trajectories (tracking_scenarios.py) carry a command(t) function; the
        # scripted scenarios above are piecewise constant. See D-24 in docs/DECISIONS.md.
        cmd = scenario["command"](t) if "command" in scenario else command_at(segments, t)
        mpc_due = _mpc_due(k, sim_frequency, config.mpc_frequency)
        wbc_due = k % wbc_period == 0

        if estimated:
            est.update(sensors.read(data))
        sq, sdq = (est.d.xmat[est_base], est.d.qvel[6:]) if estimated else (data.xmat[base_body_id], data.qvel[6:])
        why = safety.check(sq.reshape(3, 3), sdq) if k > 0 else None
        if why and stop_at is None:
            stop_at, stop_why = t, why
        dq_leg = float(np.abs(data.qvel[6:][LEGS]).max())
        dq_wheel = float(np.abs(data.qvel[[9, 13]]).max())
        dq_leg_max, dq_wheel_max = max(dq_leg_max, dq_leg), max(dq_wheel_max, dq_wheel)
        over_leg_ms += 1e3 * dt * (dq_leg > 15.0)
        over_wheel_ms += 1e3 * dt * (dq_wheel > 50.0)
        if estimated:
            if plan_pending is not None and k >= plan_pending[0]:
                mpc_state = plan_pending[2].replace(t_plan=plan_pending[2].t_plan + (k - plan_pending[1]) * dt)
                plan_pending = None
        if mpc_due or wbc_due:
            if estimated:
                raw = _gather_raw_state(est_model, est.d, est_base, est_contacts)
                _, x0_true, theta_true = mpc.process_state(*_gather_raw_state(model, data, base_body_id, contact_ids), theta_true)
            elif state == "nominal":
                raw = _gather_raw_state(nominal_model, nominal_estimate(nominal_model, nominal_data, data),
                                        base_body_id, contact_ids)
            else:
                raw = _gather_raw_state(model, data, base_body_id, contact_ids)
            tita_state, x0, theta_prev = mpc.process_state(*raw, theta_prev)
            if not estimated:
                x0_true = x0
            q_ctrl = est.qpos if estimated else data.qpos.copy()     # what the controller measures
            v_ctrl = est.qvel if estimated else data.qvel.copy()

        if mpc_due:
            tic = time.perf_counter()
            if getattr(mpc, "needs_full_state", False):
                # Whole-body MPC: measured qpos/qvel and the ground height under each wheel
                # (contact points of the state estimate). See D-31 in docs/DECISIONS.md.
                new_state, _ = mpc.run(mpc_state, x0[None, :], jnp.asarray(cmd)[None, :],
                                       qpos=jnp.asarray(q_ctrl)[None, :],
                                       qvel=jnp.asarray(v_ctrl)[None, :],
                                       ground=jnp.asarray([[tita_state[8], tita_state[11]]]))
                delay = 0
                if estimated and k > 0:      # the plan takes effect after the solve time (D-74)
                    lo, hi = config.mpc_delay_ms
                    delay = int(np.clip(round(rng.uniform(lo, hi) / (1e3 * dt)), 0, mpc_period - 1))
                if delay:
                    plan_pending = (k + delay, k, new_state)
                else:
                    mpc_state = new_state
            else:
                mpc_state, _ = mpc.run(mpc_state, x0[None, :], jnp.asarray(cmd)[None, :])
            jax.block_until_ready((plan_pending[2] if plan_pending else mpc_state).sol.a)
            mpc_ms.append(1e3 * (time.perf_counter() - tic))
            prof = np.asarray((plan_pending[2] if plan_pending else mpc_state).ref_rate[0])

        if wbc_due:
            tic = time.perf_counter()
            if drive_pd:
                # Drive-level PD (D-87): setpoints and gains go to the motors; the PD runs on their encoders below.
                mpc_state, u_ff, q_des, dq_des = mpc.whole_body_setpoints(mpc_state)
                cmd_drv = (u_ff, q_des, dq_des, np.asarray(config.wb_kp, float), np.asarray(config.wb_kd, float))
                tau_np = np.clip(u_ff + cmd_drv[3] * (q_des - q_ctrl[7:]) + cmd_drv[4] * (dq_des - v_ctrl[6:]),
                                 -tau_lim, tau_lim)      # what the controller expects
                tau_g = leg_speed_guard(config, tau_np, v_ctrl[6:], tau_lim)
                act = np.abs(tau_g - tau_np) > 1e-12     # D-114: a guarded joint gets a pure torque command
                if act.any():
                    u_g, kp_g, kd_g = np.array(u_ff, float), cmd_drv[3].copy(), cmd_drv[4].copy()
                    u_g[act], kp_g[act], kd_g[act], tau_np = tau_g[act], 0.0, 0.0, tau_g
                    cmd_drv = (u_g, q_des, dq_des, kp_g, kd_g)
                pending.append((k + latency, cmd_drv))
            else:
                mpc_state, tau, _, _, _, _ = mpc.whole_body_run(
                    mpc_state, x0,
                    jnp.asarray(q_ctrl)[None, :], jnp.asarray(v_ctrl)[None, :],
                    tita_state[6:9][None, :], tita_state[9:12][None, :],
                    tita_state[12:15][None, :], tita_state[15:18][None, :],
                )
                tau_np = leg_speed_guard(config, np.asarray(tau[0]), v_ctrl[6:], tau_lim)     # D-98
                pending.append((k + latency, tau_np))
            wbc_ms.append(1e3 * (time.perf_counter() - tic))

            # Log at the WBC rate (100 Hz): cheap and enough for tracking metrics.
            x0_np = np.asarray(x0_true)        # metrics from the true state
            base_zaxis = data.xmat[base_body_id].reshape(3, 3)[:, 2]
            tilt = float(np.arccos(np.clip(base_zaxis[2], -1.0, 1.0)))
            com_h = float(x0_np[2] - x0_np[8])  # CoM z above wheel-contact midpoint z
            power = float(np.sum(np.abs(data.actuator_force * data.qvel[act_dof])))
            log["t"].append(t); log["cmd"].append(cmd); log["v"].append(x0_np[11])
            log["w"].append(x0_np[12]); log["com_h"].append(com_h); log["tilt"].append(tilt)
            log["tau"].append(tau_np); log["power"].append(power); log["prof"].append(prof)
            log["wheels"].append(data.geom_xpos[contact_ids].copy())   # true wheel centres, for curb_metrics

            if not np.all(np.isfinite(tau_np)) or tilt > FALL_TILT_RAD or com_h < FALL_COM_HEIGHT:
                fell_at = t
                break

        while pending and pending[0][0] <= k:   # torques whose latency has elapsed
            if drive_pd:
                drv = pending.popleft()[1]
            else:
                data.ctrl[:] = pending.popleft()[1]
        if drive_pd and drv is not None:         # the drivers' PD at every physics step, on the true joint state
            u_ff, q_des, dq_des, kp_d, kd_d = drv
            data.ctrl[:] = np.clip(u_ff + kp_d * (q_des - data.qpos[7:]) + kd_d * (dq_des - data.qvel[6:]),
                                   -tau_lim, tau_lim)
        if pert is not None:
            data.xfrc_applied[base_body_id] = pert.push_wrench(t, data.xmat[base_body_id])
        mujoco.mj_step(model, data)

    mujoco.set_mjcb_passive(None)
    config.torque_lookahead_ms = lookahead_cfg
    traj = {k: np.asarray(v) for k, v in log.items()}
    t_arr, cmd_arr = traj["t"], traj["cmd"]
    steady = np.array([time_since_change(segments, ti) >= SETTLE_S for ti in t_arr], dtype=bool)
    e_v = traj["v"] - cmd_arr[:, 0]
    e_w = traj["w"] - cmd_arr[:, 2]
    e_h = traj["com_h"] - cmd_arr[:, 3]
    dt_log = 1.0 / config.whole_body_frequency
    # Drop the first solve of each type (it may include tracing/compilation).
    mpc_t, wbc_t = np.asarray(mpc_ms[1:]), np.asarray(wbc_ms[1:])

    metrics = dict(
        fell=fell_at is not None,
        stop_t=stop_at if stop_at is not None else float("nan"), stop_why=stop_why, dq_leg_max=dq_leg_max,
        dq_wheel_max=dq_wheel_max, over_leg_ms=over_leg_ms, over_wheel_ms=over_wheel_ms,
        fall_time_s=fell_at,
        sim_time_s=float(t_arr[-1]) if t_arr.size else 0.0,
        rmse_v=rmse(e_v), rmse_v_steady=rmse(e_v[steady]),
        rmse_w=rmse(e_w), rmse_w_steady=rmse(e_w[steady]),
        rmse_h=rmse(e_h), rmse_h_steady=rmse(e_h[steady]),
        # error of the robot w.r.t. the shaped profile (controller), and of the profile w.r.t.
        # the command (reference shaping)
        rmse_v_prof=rmse(traj["v"] - traj["prof"][:, 0]) if t_arr.size else float("nan"),
        rmse_w_prof=rmse(traj["w"] - traj["prof"][:, 2]) if t_arr.size else float("nan"),
        rmse_v_shaping=rmse(traj["prof"][:, 0] - cmd_arr[:, 0]) if t_arr.size else float("nan"),
        rmse_w_shaping=rmse(traj["prof"][:, 2] - cmd_arr[:, 2]) if t_arr.size else float("nan"),
        max_tilt_deg=float(np.degrees(traj["tilt"].max())) if t_arr.size else float("nan"),
        mean_abs_tau=float(np.mean(np.abs(traj["tau"]))) if t_arr.size else float("nan"),
        peak_abs_tau=float(np.max(np.abs(traj["tau"]))) if t_arr.size else float("nan"),
        energy_J=float(np.sum(traj["power"]) * dt_log),
        mpc_ms_mean=float(mpc_t.mean()) if mpc_t.size else float("nan"),
        mpc_ms_p99=float(np.percentile(mpc_t, 99)) if mpc_t.size else float("nan"),
        wbc_ms_mean=float(wbc_t.mean()) if wbc_t.size else float("nan"),
        wbc_ms_p99=float(np.percentile(wbc_t, 99)) if wbc_t.size else float("nan"),
        **curb_metrics(model, contact_ids, traj["wheels"]),
    )
    return metrics, traj


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", nargs="+", default=SCENES, choices=SCENES)
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS))
    parser.add_argument("--tag", default="baseline", help="label appended to the results folder")
    parser.add_argument("--out", default=os.path.join(dir_path, "results"))
    parser.add_argument("--save-traj", action="store_true", help="store per-step logs as .npz")
    parser.add_argument("--repeats", type=int, default=1,
                        help="runs per (scene, scenario); the runs differ only through the "
                             "non-determinism of JAX on the GPU, so this measures how reliable a result is")
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                        help="config overrides, e.g. N=24 terminal_stability=dcm W_mpc.w_stab=1e6")
    parser.add_argument("--state", default="true", choices=STATE_SOURCES,
                        help="controller state: simulator truth (Phases 1-2) or nominal-model estimate (real robot)")
    args = parser.parse_args()
    overrides = apply_overrides(config, args.set)

    os.chdir(repo_root)  # the wrapper's persistent JAX cache is ./jax_cache
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.out, f"{stamp}_{args.tag}")
    os.makedirs(out_dir, exist_ok=True)

    meta = dict(
        date=stamp, tag=args.tag, git=git_info(repo_root), scenes=args.scenes, repeats=args.repeats, overrides=overrides, state=args.state,
        scenarios={k: SCENARIOS[k] for k in args.scenarios},
        settle_s=SETTLE_S, fall_tilt_rad=FALL_TILT_RAD, fall_com_height=FALL_COM_HEIGHT,
        config=dict(simulation_frequency=config.simulation_frequency,
                    whole_body_frequency=config.whole_body_frequency,
                    mpc_frequency=config.mpc_frequency, dt_mpc=config.dt_mpc, N=config.N,
                    com_z_to_track=config.com_z_to_track),
        jax_devices=[str(d) for d in jax.devices()], mujoco_version=mujoco.__version__,
    )
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    if meta["git"]["dirty"]:
        print("WARNING: mpx_tita has uncommitted changes; these results are not reproducible "
              "from the recorded commit alone.")

    print("Building and compiling the MPC + WBC (first run can take minutes)...")
    mpc = make_controller(config)

    rows = []
    for scene in args.scenes:
        model = mujoco.MjModel.from_xml_path(os.path.join(repo_root, f"mpx/data/tita/scene_{scene}.xml"))
        model.opt.timestep = config.dt_sim
        for name in args.scenarios:
            for rep in range(args.repeats):
                tic = time.perf_counter()
                metrics, traj = run_episode(mpc, model, SCENARIOS[name], state=args.state)
                row = dict(scene=scene, scenario=name, repeat=rep, **metrics)
                rows.append(row)
                status = f"FELL at {metrics['fall_time_s']:.2f}s" if metrics["fell"] else "ok"
                print(f"[{scene:6s} {name:9s} #{rep}] {status:14s} rmse_v {metrics['rmse_v_steady']:.3f} "
                      f"rmse_w {metrics['rmse_w_steady']:.3f} rmse_h {metrics['rmse_h_steady']:.3f} "
                      f"tilt {metrics['max_tilt_deg']:5.1f}deg  mpc {metrics['mpc_ms_mean']:.1f}ms "
                      f"({time.perf_counter() - tic:.0f}s wall)", flush=True)
                if args.save_traj:
                    os.makedirs(os.path.join(out_dir, "traj"), exist_ok=True)
                    np.savez_compressed(os.path.join(out_dir, "traj", f"{scene}_{name}_{rep}.npz"), **traj)

    write_csv(os.path.join(out_dir, "metrics.csv"), rows)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(rows, f, indent=2)
    summary = summarize(rows)
    write_csv(os.path.join(out_dir, "summary.csv"), summary)
    print_summary(summary)
    print(f"\nResults written to {out_dir}")


# Metrics summarized over repeats. Tracking/effort metrics only over the repeats that did not
# fall (a fallen run is cut short, so its errors are not comparable); fall time over those that fell.
SUMMARY_METRICS = ["rmse_v_steady", "rmse_w_steady", "rmse_h_steady", "max_tilt_deg",
                   "mean_abs_tau", "peak_abs_tau", "energy_J", "mpc_ms_mean", "wbc_ms_mean"]


def summarize(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["scene"], r["scenario"]), []).append(r)
    out = []
    for (scene, scenario), rs in groups.items():
        ok = [r for r in rs if not r["fell"]]
        fell = [r for r in rs if r["fell"]]
        s = dict(scene=scene, scenario=scenario, n=len(rs), n_ok=len(ok),
                 success_rate=len(ok) / len(rs))
        ft = np.array([r["fall_time_s"] for r in fell], dtype=float)
        s["fall_time_mean"] = float(ft.mean()) if ft.size else float("nan")
        s["fall_time_std"] = float(ft.std()) if ft.size else float("nan")
        for m in SUMMARY_METRICS:
            v = np.array([r[m] for r in ok], dtype=float)
            v = v[np.isfinite(v)]
            s[f"{m}_mean"] = float(v.mean()) if v.size else float("nan")
            s[f"{m}_std"] = float(v.std()) if v.size else float("nan")
        out.append(s)
    return out


def print_summary(summary):
    print("\nSummary (tracking errors over the runs that did not fall):")
    print(f"{'scene':6s} {'scenario':9s} {'success':>8s} {'fall t [s]':>12s} {'rmse_v':>14s} "
          f"{'rmse_w':>14s} {'rmse_h':>14s}")
    for s in summary:
        ft = (f"{s['fall_time_mean']:.2f}±{s['fall_time_std']:.2f}"
              if np.isfinite(s["fall_time_mean"]) else "-")
        cells = [f"{s[m + '_mean']:.3f}±{s[m + '_std']:.3f}" if s["n_ok"] else "-"
                 for m in ("rmse_v_steady", "rmse_w_steady", "rmse_h_steady")]
        print(f"{s['scene']:6s} {s['scenario']:9s} {s['n_ok']:>3d}/{s['n']:<4d} {ft:>12s} "
              f"{cells[0]:>14s} {cells[1]:>14s} {cells[2]:>14s}")


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
