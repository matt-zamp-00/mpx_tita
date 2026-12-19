"""Closed-loop simulation of TITA with the whole-body MPC doing everything on its wheels: driving, stand-up,
lowering, jump, curbs (D-59). Used by mpx/examples/tita_teleop.py and by scripted tests.

Sensing (config.sensing, D-70):
  "estimated"  the controller sees only what the real robot measures: noisy, delayed joint and IMU readings
               (tita_estimator.Sensors) and the state estimate built from them (tita_estimator.StateEstimator).
               New MPC plans take effect only after a solve time, and torques after an actuation delay (D-74).
  "true"       the controller reads the simulator's exact state (privileged; the setting of D-01 ... D-69).
Everything the controller reads goes through the "view" (model, data and ids of either the simulator or the
estimator's nominal model); the logs of `play` always report the simulator's true state."""
import collections
from types import SimpleNamespace

import jax.numpy as jnp
import mujoco
import numpy as np

import mpx.utils.sim as sim_utils
import mpx.utils.tita_estimator as te
import mpx.utils.tita_step as ts
import mpx.utils.tita_tof as tof
from mpx.utils.tita_safety import LEGS, SafetyStop, air_wheel_guard, leg_speed_guard
import mpx.utils.teleop as tp
from mpx.utils.teleop import DDT, Teleop, TeleopCommand, TeleopParams, joint_pd

KNEE_KEEP = -0.80     # rad; knee limit -0.70, MPC margin 0.02 (D-57)
KEYS = {"5": "jump", "6": "idle", "7": "transform_up", "8": "transform_down", "F8": "curb_up", "F9": "curb_level", "F10": "jump_over"}
JOINT_MODES = ("idle", "transform_up", "transform_down")


def _ids(model, cfg):
    name = lambda kind, n: mujoco.mj_name2id(model, kind, n)
    return SimpleNamespace(base=name(mujoco.mjtObj.mjOBJ_BODY, cfg.base_body_name),
                           wheels=[name(mujoco.mjtObj.mjOBJ_BODY, n) for n in cfg.body_name],
                           contacts=sim_utils.geom_ids(model, cfg.contact_frame))


class TitaSim:
    def __init__(self, model, cfg, wb, params=None, sensing=None, seed=0):
        self.model, self.cfg, self.wb = model, cfg, wb
        self.params = params or TeleopParams()
        ids = _ids(model, cfg)
        self.base, self.wheel_bodies, self.contact_ids = ids.base, ids.wheels, ids.contacts
        self.mpc_period = round(cfg.simulation_frequency / cfg.mpc_frequency)
        self.swing_kp = 2.0
        self.base_weights, self.base_kp = dict(wb.base_weights), list(wb.base_kp)
        self.step_weights = {}                    # MPC weights replaced during a step sequence (D-61)
        self.curb_params = None                   # tita_maneuvers.CurbParams for F8 / F9 (None = defaults)
        self.stepping = False                     # a step sequence or a climb is running (D-102)
        self.free_wheels_air = False              # zero wheel torque while both wheels are planned in the air (D-68)
        self.jump_params = None                   # tita_maneuvers.JumpParams for F10 (None = defaults, D-67)
        # Sensing and delays (D-70 ... D-74).
        self.sensing = sensing or getattr(cfg, "sensing", "true")
        if self.sensing not in ("true", "estimated"):
            raise ValueError(f"sensing must be 'true' or 'estimated', not {self.sensing}")
        self.seed = seed
        if self.sensing == "estimated":
            self.nominal = mujoco.MjModel.from_xml_path(cfg.model_path)     # the controller's model (D-07)
            self.nominal.opt.timestep = model.opt.timestep
            self.est_ids = _ids(self.nominal, cfg)
            self.sensor_params = te.SensorParams(**getattr(cfg, "sensor_params", {}))
            self.estimator_params = te.EstimatorParams(**getattr(cfg, "estimator_params", {}))
        self.terrain_source = getattr(cfg, "terrain_source", "map")               # D-97
        if self.terrain_source not in ("map", "tof"):
            raise ValueError(f"terrain_source must be 'map' or 'tof', not {self.terrain_source}")
        if self.terrain_source == "tof" and self.sensing != "estimated":
            self.terrain_source = "map"           # the exact-state mode is for comparisons only (D-01)

    # ---- state ---------------------------------------------------------------------------------
    def reset(self, start="folded", qpos_offset=None):
        m = self.model
        self.data = d = mujoco.MjData(m)
        self.dq_peak = {}
        if start == "folded":
            d.qpos[:7] = [0.0, 0.0, 0.25, 1.0, 0.0, 0.0, 0.0]
            d.qpos[7:] = DDT["up_fold_jpos"]
        else:
            mujoco.mj_resetDataKeyframe(m, d, 0)
            d.qvel[:] = 0.0
        if qpos_offset is not None:              # (x, y, yaw)
            d.qpos[:2] += qpos_offset[:2]
            d.qpos[3:7] = [np.cos(qpos_offset[2] / 2), 0, 0, np.sin(qpos_offset[2] / 2)]
        mujoco.mj_forward(m, d)
        if start == "folded":
            for _ in range(int(2.0 / m.opt.timestep)):
                d.ctrl[:] = joint_pd(d.qpos[7:], d.qvel[6:], DDT["up_fold_jpos"], DDT["kp"], DDT["kd_up"])
                mujoco.mj_step(m, d)
            d.time = 0.0
        self.cmd = TeleopCommand(level=2)
        cap = getattr(self.cfg, "v_wheel_cmd_max", None)
        if cap:
            self.cmd.vx_max, self.cmd.vx_step = cap, 0.25
        self.tele = Teleop(self.cmd, self.params, dt=m.opt.timestep, start=start)
        self.tele.wb = dict(N=self.wb.N, dt=self.cfg.dt_mpc, r=self.cfg.wheel_radius,
                            measure=self.measure, terrain=self.terrain, curb_params=self.curb_params,
                            jump_params=self.jump_params)
        self.tof = self.curb = None
        if self.terrain_source == "tof":
            self.tof = tof.ToFSensors(m, tof.ToFParams(**getattr(self.cfg, "tof_params", {})), seed=self.seed)
            self.curb = tof.CurbEstimator(self.tof, tof.CurbEstParams(**getattr(self.cfg, "curb_est_params", {})))
            self.tele.wb["curb"] = self.curb
        self.k, self.theta, self.tau, self.last, self.state = 0, 0.0, np.zeros(m.nu), "pd", None
        self.latency, self.queue = 0, []          # physics steps between a torque and its application
        # Drive-level PD (MIT mode, D-87): the torque layer sends (u_ff, q_des, dq_des, kp, kd) and the drivers close
        # the PD on their encoders at every physics step. The DDT joint routines ("pd" mode) still send torques.
        self.drive_pd = bool(getattr(self.cfg, "drive_pd", False))
        self.lookahead_cfg = float(getattr(self.cfg, "torque_lookahead_ms", 0.0))   # < 0: = the latency (D-87)
        self.drv = None
        self.tau_lim = np.asarray(getattr(self.cfg, "wb_tau_max", np.inf), float)
        self.drv_delay = int(getattr(self.cfg, "drive_pd_delay_steps", 0))
        self.drv_hist = collections.deque(maxlen=self.drv_delay + 1)
        self.safety = SafetyStop(self.cfg)        # D-94, on by default since D-96
        self.push = None                          # optional function t -> force on the base (6,)
        self.pending = None                       # (physics step it takes effect, step it was solved, plan) D-74
        self.ground_hint = None                   # planned ground under each wheel during a maneuver (D-73)
        self.rng = np.random.default_rng(self.seed)
        if self.sensing == "estimated":
            self.latency = int(getattr(self.cfg, "act_delay_steps", 1))
            self.sensors = te.Sensors(m, self.sensor_params, seed=self.seed)
            self.sensors.reset(d)
            self.est = te.StateEstimator(self.nominal, self.cfg, self.estimator_params).reset(self.sensors.read(d))
        return self

    @property
    def view(self):
        """(model, data, ids) the controller reads: the simulator's or the estimator's (D-70)."""
        if self.sensing == "estimated":
            return self.nominal, self.est.d, self.est_ids
        return self.model, self.data, SimpleNamespace(base=self.base, wheels=self.wheel_bodies, contacts=self.contact_ids)

    def _ray(self, xy, z_from=1.5):
        gid = np.zeros(1, dtype=np.int32)
        dist = mujoco.mj_ray(self.model, self.data, np.array([xy[0], xy[1], z_from], dtype=float),
                             np.array([0.0, 0.0, -1.0]), np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8), 1, -1, gid)
        return z_from - dist if dist >= 0 else 0.0

    def terrain(self, xy, z_from=1.5):
        """Terrain height below (x, y) of the controller's frame. Privileged: a ray cast against geom group 0
        (D-40). With estimated sensing it stands in for an elevation map built by a robot-mounted sensor: the
        query is moved from the estimator's frame to the world through the base pose (D-75)."""
        if self.sensing != "estimated":
            return self._ray(xy, z_from)
        if self.curb is not None:                  # D-97: what the ToF sensors found, flat ground otherwise
            return self.curb.terrain(xy) if self.curb.best is not None else float(np.mean(self.est.ground))
        pe, pt = self.est.d.xpos[self.est_ids.base], self.data.xpos[self.base]
        yaw = lambda R: np.arctan2(R[1, 0], R[0, 0])
        dyaw = yaw(self.data.xmat[self.base].reshape(3, 3)) - yaw(self.est.d.xmat[self.est_ids.base].reshape(3, 3))
        c, s = np.cos(dyaw), np.sin(dyaw)
        rel = np.asarray(xy[:2], dtype=float) - pe[:2]
        ex, ez = getattr(self.cfg, "map_err", (0.0, 0.0))
        if ex or ez:                               # a wrong map: edge farther by ex, rise higher by ez (D-97)
            Re = self.est.d.xmat[self.est_ids.base].reshape(3, 3)
            rel = rel - ex * np.array([Re[0, 0], Re[1, 0]]) / np.hypot(Re[0, 0], Re[1, 0])
        xy_w = pt[:2] + np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1]])
        z = self._ray(xy_w, pt[2] + 1.5)
        return z + (ez if z > 0.03 else 0.0) - pt[2] + pe[2]

    def measure(self):
        """Meas of the planners (tita_step), from the controller's view."""
        m, d, ids = self.view
        r = self.cfg.wheel_radius
        contacts, centres = np.zeros((2, 3)), np.zeros((2, 3))
        for i, b in enumerate(ids.wheels):
            a = d.xmat[b].reshape(3, 3)[:, 2]
            w = np.array([0.0, 0.0, -1.0]) + a * a[2]
            centres[i] = d.xpos[b]
            contacts[i] = centres[i] + r * w / (np.linalg.norm(w) + 1e-12)
        mujoco.mj_subtreeVel(m, d)
        R = d.xmat[ids.base].reshape(3, 3)
        on = self.touching()
        if self.sensing == "estimated":
            # wheel on the ground: its contact point (leg kinematics); in the air: the map below it (D-75)
            ground = np.array([contacts[i, 2] if on[i] else self.terrain(centres[i]) for i in range(2)])
        else:
            ground = np.array([self.terrain(c) for c in centres])
        return ts.Meas(contacts=contacts, centres=centres, ground=ground,
                       com=d.subtree_com[ids.base].copy(), vcom=d.subtree_linvel[ids.base].copy(),
                       yaw=float(np.arctan2(R[1, 0], R[0, 0])), on=on)

    def touching(self):
        if self.sensing == "estimated":
            return tuple(bool(c) for c in self.est.contact)       # from the joint efforts (D-73)
        return self.true_touching()

    def true_touching(self):
        geoms = {g for i in range(self.data.ncon) if self.data.contact[i].dist < 1e-3
                 for g in (self.data.contact[i].geom1, self.data.contact[i].geom2)}
        return tuple(int(g) in geoms for g in self.contact_ids)

    def raw(self):
        m, d, ids = self.view
        mujoco.mj_subtreeVel(m, d)
        vel, feet = np.zeros(6), np.zeros((2, 3))
        for i, g in enumerate(ids.contacts):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, int(g), vel, 0)
            feet[i] = vel[3:6]
        return (d.subtree_com[ids.base].copy(), d.subtree_linvel[ids.base].copy(), d.geom_xpos[ids.contacts].copy(),
                d.geom_xmat[ids.contacts].reshape(2, 3, 3).copy(), m.geom_size[ids.contacts, 0].copy(), feet)

    # ---- one physics step ----------------------------------------------------------------------
    def step(self):
        d, cfg, tele = self.data, self.cfg, self.tele
        if self.sensing == "estimated":
            self.est.update(self.sensors.read(d), stationary=self.last == "pd" and tele.mode in JOINT_MODES,
                            ground_hint=self.ground_hint,
                            planned_contact=None if self.ground_hint is None else self.swing)
        if self.tof is not None:
            self._update_curb()
        if self.pending is not None and self.k >= self.pending[0]:          # a plan whose solve has finished (D-74)
            _, k_solved, plan = self.pending
            self.state = plan.replace(t_plan=plan.t_plan + (self.k - k_solved) * self.model.opt.timestep)
            self.pending = None
        _, v, ids = self.view
        raw = self.raw()
        pcom, vcom, centres = raw[:3]
        c_z = centres[:, 2].mean() - cfg.wheel_radius
        R = v.xmat[ids.base].reshape(3, 3)
        fwd = np.array([R[0, 0], R[1, 0]]) / max(np.hypot(R[0, 0], R[1, 0]), 1e-6)
        self._safety_stop(R, v.qvel[6:])
        kind, out = tele.step(v.qpos[7:].copy(), v.qvel[6:].copy(), pcom[2] - c_z, vcom[2],
                              float(fwd @ vcom[:2]), sum(self.touching()))
        if kind == "pd":
            self.tau, self.last = out, "pd"
            self.drv = tp.LAST_PD if self.drive_pd else None    # DDT routines through the drivers' PD too (D-88)
            self.pending, self.ground_hint = None, None
        else:
            first = self.last == "pd" or out["reset_mpc"]
            self.last = "wb"
            mpc_due = first or self.k % self.mpc_period == 0
            if mpc_due or self.k % cfg.wbc_period_steps == 0:
                self._control(raw, out, first, mpc_due, pcom[2] - c_z)
        tau_raw = np.array(self.tau, dtype=float)
        if kind != "pd":
            self.tau = air_wheel_guard(cfg, self.tau, v.qvel[6:], self.swing, self.stepping)
        self.tau = leg_speed_guard(cfg, self.tau, v.qvel[6:], self.tau_lim)
        drv = self.drv if (self.drive_pd and self.drv is not None) else None
        if drv is not None:
            # D-114: with the PD in the drivers the speed guards (D-98, D-100) would be bypassed. A joint on which a
            # guard acts this step gets the guarded torque as a pure torque command (gains 0), as without drive PD.
            act = np.abs(np.asarray(self.tau, float) - tau_raw) > 1e-12
            if act.any():
                u_ff, q_des, dq_des, kp_d, kd_d = (np.array(x, dtype=float) for x in drv)
                u_ff[act], kp_d[act], kd_d[act] = np.asarray(self.tau, float)[act], 0.0, 0.0
                drv = (u_ff, q_des, dq_des, kp_d, kd_d)
        self.queue.append(drv if drv is not None else np.array(self.tau))
        cmd = self.queue.pop(0) if len(self.queue) > self.latency else self.queue[0]
        # Joint state the drivers' PD sees: exact and current by default; drive_pd_delay_steps > 0 delays it (a
        # diagnostic of D-89: the in-loop PD sees the controller's 2 ms old reading).
        self.drv_hist.append((d.qpos[7:].copy(), d.qvel[6:].copy()))
        q_d, dq_d = self.drv_hist[0] if len(self.drv_hist) > self.drv_delay else self.drv_hist[-1]
        if isinstance(cmd, tuple):            # drive-level PD on the true joint state (D-87)
            u_ff, q_des, dq_des, kp_d, kd_d = cmd
            d.ctrl[:] = np.clip(u_ff + kp_d * (q_des - q_d) + kd_d * (dq_des - dq_d),
                                -self.tau_lim, self.tau_lim)
        else:
            d.ctrl[:] = cmd
        if self.push is not None:
            d.xfrc_applied[self.base] = self.push(d.time)
        mujoco.mj_step(self.model, d)
        self.k += 1
        # True joint speeds against the factory limits, per mode: peak leg, peak wheel (rad/s), ms above (D-100)
        w = np.abs(d.qvel[6:])
        leg, wheel, pk = w[LEGS].max(), max(w[3], w[7]), self.dq_peak.setdefault(tele.mode, [0.0, 0.0, 0.0, 0.0])
        ms = 1e3 * self.model.opt.timestep
        pk[:] = max(pk[0], leg), max(pk[1], wheel), pk[2] + ms * (leg > 15.0), pk[3] + ms * (wheel > 50.0)

    def _update_curb(self):
        """ToF frames -> curb estimate, during the search and the run-up of F10 (D-97) and the approach of F8 (D-105)."""
        d, b = self.est.d, self.est_ids.base
        R = d.xmat[b].reshape(3, 3)
        self.curb.pose(self.data.time, d.xpos[b], R)
        frame = self.tof.step(self.data, self.base)
        cl = self.tele.climber
        if frame is None or cl is None:
            return
        if (self.tele.mode == "jump_over" and cl.phase in ("search", "runup", "backup")) or \
                (self.tele.mode == "curb_up" and cl.phase in ("look", "approach") and cl.looking(self.measure())):
            self.curb.add(*frame, float(np.mean(self.est.ground)), float(np.arctan2(R[1, 0], R[0, 0])))

    def _safety_stop(self, R, dq):
        """Idle (joint damping) when the robot has tipped over or the legs run away, from the controller's view
        (D-94). The DDT joint routines are left alone: they start and end folded on the ground."""
        if self.tele.mode in JOINT_MODES:
            self.safety.reset()
            return
        why = self.safety.check(R, dq)
        if why is not None:
            self.tele.events.append((round(self.tele.t, 3), f"safety stop: {why}"))
            print(f"  t={self.data.time:.2f}: safety stop, {why} -> idle", flush=True)
            self.tele.cmd.stop()
            self.tele.cmd.request = "idle"

    def solve_delay_steps(self):
        """Physics steps between the measurement a plan starts from and the plan taking effect (D-74):
        uniform in config.mpc_delay_ms, at most one MPC period minus one step. 0 with true sensing."""
        if self.sensing != "estimated":
            return 0
        lo, hi = getattr(self.cfg, "mpc_delay_ms", (4.0, 8.0))
        dt_ms = 1e3 * self.model.opt.timestep
        steps = int(round(self.rng.uniform(lo, hi) / dt_ms))
        return int(np.clip(steps, 0, self.mpc_period - 1))

    def _control(self, raw, out, first, mpc_due, com_h):
        cfg, wb, planner = self.cfg, self.wb, out["planner"]
        _, v, _ = self.view
        state, x0, self.theta = wb.process_state(*raw, self.theta)
        q, qv = jnp.asarray(v.qpos.copy())[None], jnp.asarray(v.qvel.copy())[None]
        if first:
            self.state, self.pending = wb.reset(), None
        if mpc_due:
            cmd = out["cmd"].copy()
            self.swing, sched, self.stepping = None, None, False
            ground = np.array([[state[8], state[11]]])
            cfg.W_wb.clear()
            cfg.W_wb.update(self.base_weights)
            wm = getattr(cfg, "wb_w_vxy_maneuver", None)
            if wm is not None and self.tele.mode != "walk":
                cfg.W_wb["w_vxy"] = float(wm)          # D-117: speed weight of the maneuvers; driving uses W_wb's
            self.ground_hint = None
            if planner is not None:
                meas = self.measure()
                sched, ground = planner.schedule(self.tele.t, meas), meas.ground[None]
                self.swing = sched["c"][0]
                self.stepping = "rising" in sched           # a StepPlanner, not a jump (D-102)
                self.ground_hint = np.asarray(sched["zg"][0], dtype=float)     # contact detection (D-73)
                if getattr(cfg, "step_touchdown_gate", False) and "rising" in sched:   # on its way up the wheel passes
                    self.ground_hint = np.where(sched["rising"], np.inf, self.ground_hint)   # the curb's height (D-102)
                if sched["theta"] is not None:
                    cfg.W_wb["w_theta"] = 1e3              # heading held during a step sequence (D-42)
                cfg.W_wb.update(sched.get("weights") or {})   # weights of the maneuver itself (D-68)
                cfg.W_wb.update(self.step_weights)
            elif out["phase"] != "W_standup":
                # Rolled base and knee governor: see D-57.
                if out.get("heading") is not None:
                    cfg.W_wb["w_theta"] = 1e3              # after a climb, until the next driving command (D-102)
                cmd[3] = min(cmd[3], com_h + 0.08 * (KNEE_KEEP - max(v.qpos[9], v.qpos[13])))
            plan, _ = wb.run(self.state, x0[None], jnp.asarray(cmd)[None], qpos=q, qvel=qv,
                             ground=jnp.asarray(ground), base_rp=out["base_rp"], schedule=sched, heading=out.get("heading"))
            delay = 0 if first else self.solve_delay_steps()     # first solve: the simulation waits (D-57)
            if delay == 0:
                self.state = plan
            else:
                self.pending = (self.k + delay, self.k, plan)
        kp = list(self.base_kp)
        if self.swing is not None and min(self.swing) < 0.5:
            for leg, c in zip(((0, 1, 2), (4, 5, 6)), self.swing):
                for j in leg:
                    kp[j] *= self.swing_kp if c < 0.5 else 1.0       # leg in the air tracks its plan more stiffly (D-43)
        cfg.wb_kp = kp
        if self.lookahead_cfg < 0:
            cfg.torque_lookahead_ms = -self.lookahead_cfg * 1e3 * self.latency * self.model.opt.timestep
        if self.drive_pd:     # the setpoints the drivers will track, same plan time as whole_body_run (D-87)
            _, u_ff, q_des, dq_des = wb.whole_body_setpoints(self.state)
            self.drv = (u_ff, q_des, dq_des, np.asarray(kp, float), np.asarray(cfg.wb_kd, float))
        self.state, tau, *_ = wb.whole_body_run(self.state, x0, q, qv)
        tau = np.array(tau[0])
        if self.free_wheels_air and self.swing is not None and max(self.swing) < 0.5:
            tau[[3, 7]] = 0.0              # both wheels planned in the air: no wheel torque (D-68)
            if self.drv is not None:
                u_ff, q_des, dq_des, kp_d, kd_d = self.drv
                u_ff, kd_d = u_ff.copy(), kd_d.copy()
                u_ff[[3, 7]], kd_d[[3, 7]] = 0.0, 0.0
                self.drv = (u_ff, q_des, dq_des, kp_d, kd_d)
        if np.all(np.isfinite(tau)):
            self.tau = tau
        else:
            print(f"t={self.data.time:.3f}: non-finite torque in mode {self.tele.mode}, switching to idle")
            self.tele._enter("idle")
            self.tau = -1.0 * v.qvel[6:]
            self.drv = None

    # ---- scripted runs -------------------------------------------------------------------------
    def key(self, k):
        c = self.cmd
        if k in KEYS:
            c.request = KEYS[k]
        elif k in ("PgUp", "PgDn"):
            c.level += 1 if k == "PgUp" else -1
        else:
            name, value = k.split("=")
            setattr(c, name, float(value))
        c._clip()

    def true_measure(self):
        """Meas from the simulator's exact state, for logs and metrics only."""
        sensing, self.sensing = self.sensing, "true"
        try:
            return self.measure()
        finally:
            self.sensing = sensing

    def play(self, script, duration, every=0.1):
        """Run "key@time,..." and return (log rows every `every` s, fell). Logged values are the true ones;
        with estimated sensing the rows also carry the estimation errors (est_*)."""
        keys = sorted((float(t), k) for k, t in (i.split("@") for i in filter(None, script.split(","))))
        log, t_log = [], 0.0
        while self.data.time < duration:
            while keys and keys[0][0] <= self.data.time:
                self.key(keys.pop(0)[1])
            self.step()
            if self.data.time >= t_log:
                t_log += every
                R = self.data.xmat[self.base].reshape(3, 3)
                m = self.true_measure()
                h = m.com[2] - m.contacts[:, 2].mean()
                row = dict(t=self.data.time, mode=self.tele.mode, h=h, z=m.com[2], v=float(np.hypot(*m.vcom[:2])),
                           x=m.com[0], roll=np.degrees(np.arctan2(R[2, 1], R[2, 2])), pitch=-np.degrees(np.arcsin(np.clip(R[2, 0], -1, 1))),
                           yaw=np.degrees(m.yaw), tilt=np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))),
                           ground=m.ground.round(3), on=m.on, wheels=m.contacts[:, 0].round(3))
                if self.sensing == "estimated":
                    e = self.measure()
                    row.update(est_dv=float(np.linalg.norm(e.vcom - m.vcom)),
                               est_dh=float((e.com[2] - e.contacts[:, 2].mean()) - h), est_on=e.on)
                log.append(row)
                if log[-1]["tilt"] > 57 or not np.all(np.isfinite(self.data.qpos)):
                    return log, True
        return log, False
