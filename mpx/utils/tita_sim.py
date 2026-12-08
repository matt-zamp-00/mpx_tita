"""Closed-loop simulation of TITA with the whole-body MPC doing everything on its wheels: driving, stand-up,
lowering, jump, curbs (D-59). Used by mpx/examples/tita_teleop.py and by scripted tests."""
import jax.numpy as jnp
import mujoco
import numpy as np

import mpx.utils.sim as sim_utils
import mpx.utils.tita_step as ts
from mpx.utils.teleop import DDT, Teleop, TeleopCommand, TeleopParams, joint_pd

KNEE_KEEP = -0.80     # rad; knee limit -0.70, MPC margin 0.02 (D-57)
KEYS = {"5": "jump", "6": "idle", "7": "transform_up", "8": "transform_down", "F8": "curb_up", "F9": "curb_level", "F10": "jump_over"}


class TitaSim:
    def __init__(self, model, cfg, wb, params=None):
        self.model, self.cfg, self.wb = model, cfg, wb
        self.params = params or TeleopParams()
        name = lambda kind, n: mujoco.mj_name2id(model, kind, n)
        self.base = name(mujoco.mjtObj.mjOBJ_BODY, cfg.base_body_name)
        self.wheel_bodies = [name(mujoco.mjtObj.mjOBJ_BODY, n) for n in cfg.body_name]
        self.contact_ids = sim_utils.geom_ids(model, cfg.contact_frame)
        self.mpc_period = round(cfg.simulation_frequency / cfg.mpc_frequency)
        self.swing_kp = 2.0
        self.base_weights, self.base_kp = dict(wb.base_weights), list(wb.base_kp)
        self.step_weights = {}                    # MPC weights replaced during a step sequence (D-61)
        self.curb_params = None                   # tita_maneuvers.CurbParams for F8 / F9 (None = defaults)
        self.free_wheels_air = False              # zero wheel torque while both wheels are planned in the air (D-68)
        self.jump_params = None                   # tita_maneuvers.JumpParams for F10 (None = defaults, D-67)

    # ---- state ---------------------------------------------------------------------------------
    def reset(self, start="folded", qpos_offset=None):
        m = self.model
        self.data = d = mujoco.MjData(m)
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
        self.k, self.theta, self.tau, self.last, self.state = 0, 0.0, np.zeros(m.nu), "pd", None
        self.latency, self.queue = 0, []          # physics steps between a torque and its application
        self.push = None                          # optional function t -> force on the base (6,)
        return self

    def terrain(self, xy, z_from=1.5):
        """Terrain height below (x, y): privileged, ray cast against geom group 0 only (D-40)."""
        gid = np.zeros(1, dtype=np.int32)
        dist = mujoco.mj_ray(self.model, self.data, np.array([xy[0], xy[1], z_from], dtype=float),
                             np.array([0.0, 0.0, -1.0]), np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8), 1, -1, gid)
        return z_from - dist if dist >= 0 else 0.0

    def measure(self):
        d, r = self.data, self.cfg.wheel_radius
        contacts, centres = np.zeros((2, 3)), np.zeros((2, 3))
        for i, b in enumerate(self.wheel_bodies):
            a = d.xmat[b].reshape(3, 3)[:, 2]
            w = np.array([0.0, 0.0, -1.0]) + a * a[2]
            centres[i] = d.xpos[b]
            contacts[i] = centres[i] + r * w / (np.linalg.norm(w) + 1e-12)
        mujoco.mj_subtreeVel(self.model, d)
        R = d.xmat[self.base].reshape(3, 3)
        on = self.touching()
        return ts.Meas(contacts=contacts, centres=centres, ground=np.array([self.terrain(c) for c in centres]),
                       com=d.subtree_com[self.base].copy(), vcom=d.subtree_linvel[self.base].copy(),
                       yaw=float(np.arctan2(R[1, 0], R[0, 0])), on=on)

    def touching(self):
        geoms = {g for i in range(self.data.ncon) if self.data.contact[i].dist < 1e-3
                 for g in (self.data.contact[i].geom1, self.data.contact[i].geom2)}
        return tuple(int(g) in geoms for g in self.contact_ids)

    def raw(self):
        d, ids = self.data, self.contact_ids
        mujoco.mj_subtreeVel(self.model, d)
        vel, feet = np.zeros(6), np.zeros((2, 3))
        for i, g in enumerate(ids):
            mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_GEOM, int(g), vel, 0)
            feet[i] = vel[3:6]
        return (d.subtree_com[self.base].copy(), d.subtree_linvel[self.base].copy(), d.geom_xpos[ids].copy(),
                d.geom_xmat[ids].reshape(2, 3, 3).copy(), self.model.geom_size[ids, 0].copy(), feet)

    # ---- one physics step ----------------------------------------------------------------------
    def step(self):
        d, cfg, tele = self.data, self.cfg, self.tele
        raw = self.raw()
        pcom, vcom, centres = raw[:3]
        c_z = centres[:, 2].mean() - cfg.wheel_radius
        axle = centres[0] - centres[1]
        R = d.xmat[self.base].reshape(3, 3)
        fwd = np.array([R[0, 0], R[1, 0]]) / max(np.hypot(R[0, 0], R[1, 0]), 1e-6)
        kind, out = tele.step(d.qpos[7:].copy(), d.qvel[6:].copy(), pcom[2] - c_z, vcom[2],
                              float(fwd @ vcom[:2]), sum(self.touching()))
        if kind == "pd":
            self.tau, self.last = out, "pd"
        else:
            first = self.last == "pd" or out["reset_mpc"]
            self.last = "wb"
            mpc_due = first or self.k % self.mpc_period == 0
            if mpc_due or self.k % cfg.wbc_period_steps == 0:
                self._control(raw, out, first, mpc_due, pcom[2] - c_z)
        self.queue.append(np.array(self.tau))
        d.ctrl[:] = self.queue.pop(0) if len(self.queue) > self.latency else self.queue[0]
        if self.push is not None:
            d.xfrc_applied[self.base] = self.push(d.time)
        mujoco.mj_step(self.model, d)
        self.k += 1

    def _control(self, raw, out, first, mpc_due, com_h):
        d, cfg, wb, planner = self.data, self.cfg, self.wb, out["planner"]
        state, x0, self.theta = wb.process_state(*raw, self.theta)
        q, v = jnp.asarray(d.qpos.copy())[None], jnp.asarray(d.qvel.copy())[None]
        if first:
            self.state = wb.reset()
        if mpc_due:
            cmd = out["cmd"].copy()
            self.swing, sched = None, None
            ground = np.array([[state[8], state[11]]])
            cfg.W_wb.clear()
            cfg.W_wb.update(self.base_weights)
            if planner is not None:
                meas = self.measure()
                sched, ground = planner.schedule(self.tele.t, meas), meas.ground[None]
                self.swing = sched["c"][0]
                if sched["theta"] is not None:
                    cfg.W_wb["w_theta"] = 1e3              # heading held during a step sequence (D-42)
                cfg.W_wb.update(sched.get("weights") or {})   # weights of the maneuver itself (D-68)
                cfg.W_wb.update(self.step_weights)
            elif out["phase"] != "W_standup":
                # Rolled base and knee governor: see D-57.
                cmd[3] = min(cmd[3], com_h + 0.08 * (KNEE_KEEP - max(d.qpos[9], d.qpos[13])))
            self.state, _ = wb.run(self.state, x0[None], jnp.asarray(cmd)[None], qpos=q, qvel=v,
                                   ground=jnp.asarray(ground), base_rp=out["base_rp"], schedule=sched)
        kp = list(self.base_kp)
        if self.swing is not None and min(self.swing) < 0.5:
            for leg, c in zip(((0, 1, 2), (4, 5, 6)), self.swing):
                for j in leg:
                    kp[j] *= self.swing_kp if c < 0.5 else 1.0       # leg in the air tracks its plan more stiffly (D-43)
        cfg.wb_kp = kp
        self.state, tau, *_ = wb.whole_body_run(self.state, x0, q, v)
        tau = np.array(tau[0])
        if self.free_wheels_air and self.swing is not None and max(self.swing) < 0.5:
            tau[[3, 7]] = 0.0              # both wheels planned in the air: no wheel torque (D-68)
        if np.all(np.isfinite(tau)):
            self.tau = tau
        else:
            print(f"t={d.time:.3f}: non-finite torque in mode {self.tele.mode}, switching to idle")
            self.tele._enter("idle")
            self.tau = -1.0 * d.qvel[6:]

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

    def play(self, script, duration, every=0.1):
        """Run "key@time,..." and return (log rows every `every` s, fell)."""
        keys = sorted((float(t), k) for k, t in (i.split("@") for i in filter(None, script.split(","))))
        log, t_log = [], 0.0
        while self.data.time < duration:
            while keys and keys[0][0] <= self.data.time:
                self.key(keys.pop(0)[1])
            self.step()
            if self.data.time >= t_log:
                t_log += every
                R = self.data.xmat[self.base].reshape(3, 3)
                m = self.measure()
                h = m.com[2] - m.contacts[:, 2].mean()
                log.append(dict(t=self.data.time, mode=self.tele.mode, h=h, z=m.com[2], v=float(np.hypot(*m.vcom[:2])),
                                x=m.com[0], roll=np.degrees(np.arctan2(R[2, 1], R[2, 2])), pitch=-np.degrees(np.arcsin(np.clip(R[2, 0], -1, 1))),
                                yaw=np.degrees(m.yaw), tilt=np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))),
                                ground=m.ground.round(3), on=m.on, wheels=m.contacts[:, 0].round(3)))
                if log[-1]["tilt"] > 57 or not np.all(np.isfinite(self.data.qpos)):
                    return log, True
        return log, False
