"""Whole-body MPC controller for TITA (config.mpc_model = "wb"). See D-31 ... D-34 in
docs/DECISIONS.md (thesis repo).

Same public interface as mpc_wrapper_dfcip.BatchedMPCControllerWrapper as used by the eval
scripts (reset, process_state, run, whole_body_run), so the benchmark loop is unchanged:
  * process_state  is the reduced controller's (it gives the 13-dim reduced state x0 that the
                   metrics and the command shaping use);
  * run            solves the whole-body OCP (mpx.utils.tita_wb) with one interior-point SQP
                   iteration (real-time iteration, as the baseline: D-12), warm-started from the
                   shifted previous solution. The references come from the reduced controller's
                   reference generator, so both controllers are given the same shaped commands;
  * whole_body_run replaces the WBC: joint torques = planned feed-forward torque + joint PD towards
                   the plan interpolated at the time since the solve (D-34).
"""
import math
from functools import partial

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from flax import struct

import mpx.utils.mpc_utils as mpc_utils
import mpx.utils.ip_solver as ip_solver
import mpx.utils.tita_wb as wb
from mpx.utils.mpc_wrapper_dfcip import BatchedMPCControllerWrapper as _Reduced


@struct.dataclass
class Sol:
    a: jax.Array        # (n,) unused (kept: the eval scripts wait on sol.a)
    tau: jax.Array      # (n, 8) first planned torque
    grf: jax.Array      # (n, 6) first planned contact forces


@struct.dataclass
class WBState:
    sol: Sol
    ref_rate: jax.Array     # [v, acc_v, omega, acc_omega], as the reduced controller
    X: jax.Array            # (n, N+1, nx) warm start
    U: jax.Array            # (n, N, nu)
    V: jax.Array
    Veq: jax.Array
    Vineq: jax.Array
    slack: jax.Array
    reg: jax.Array
    X_plan: jax.Array
    U_plan: jax.Array
    t_plan: jax.Array
    n_solves: jax.Array     # (n,) solves since reset (0 = cold start pending)
    dist: jax.Array         # (n, 1) estimated disturbance moment about the base yaw axis (D-35)


class WholeBodyMPCWrapper:
    needs_full_state = True

    def __init__(self, config, n_env=1, model=None):
        jax.config.update("jax_compilation_cache_dir", "./jax_cache")
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
        if n_env != 1:
            raise ValueError("WholeBodyMPCWrapper supports n_env = 1")
        self.config = cfg = config
        self.n_env = n_env
        if model is None:
            model = mujoco.MjModel.from_xml_path(cfg.model_path)
        self.model = wb.Model(model, cfg.body_name, cfg.wheel_radius, cfg.base_body_name)
        N, dt = cfg.N, cfg.dt_mpc
        self.N = N
        self.shift = 1.0 / (cfg.mpc_frequency * dt)
        if not math.isfinite(self.shift) or not 0. < self.shift <= N:
            raise ValueError('MPC period must be positive and within the prediction horizon')
        self.mpc_iterations = int(getattr(cfg, "mpc_iterations", 1))
        self.cold_iterations = int(getattr(cfg, "wb_cold_iterations", 30))

        q_nom = jnp.asarray(cfg.q0, dtype=jnp.float64)
        omega0 = float(np.sqrt(cfg.grav / 0.4))
        cost = partial(wb.cost, self.model, N, q_nom, omega0)
        hess = partial(wb.hessian_gn, self.model, N, q_nom, omega0)
        dyn = partial(wb.dynamics, self.model, dt)
        self._equality = partial(wb.equality, self.model, dt, float(cfg.wb_contact_T))
        jr = model.jnt_range[1:][np.array(wb.LEG_JOINTS)]          # joint 0 is the free joint
        margin = float(cfg.wb_joint_margin)
        self._inequality = partial(
            wb.inequality, self.model, float(cfg.mu_mpc), float(cfg.fz_min_mpc), float(cfg.fz_max_mpc),
            jnp.asarray(cfg.wb_tau_max, dtype=jnp.float64),
            jnp.asarray(jr[:, 0] + margin), jnp.asarray(jr[:, 1] - margin))
        ip = partial(ip_solver.ip_mpc_merit, cost, dyn, hess, False,
                     equality=self._equality, inequality=self._inequality,
                     multiplier_regularization=getattr(cfg, "ip_multiplier_regularization", 1e-8),
                     acceptance=getattr(cfg, "ip_line_search", "rti"))

        def work(iterations, reference, parameter, W, x0, X, U, V, Veq, Vineq, slack, reg):
            def body(_, c):
                X, U, V, Veq, Vineq, slack, reg = c
                X, U, V, Veq, Vineq, slack, reg, _, _, _ = ip(
                    reference, parameter, W, x0, X, U, V, Veq_in=Veq, Vineq_in=Vineq, slack_in=slack,
                    regularization=reg)
                return X, U, V, Veq, Vineq, slack, reg
            return jax.lax.fori_loop(0, iterations, body, (X, U, V, Veq, Vineq, slack, reg))

        self._solve = jax.jit(jax.vmap(partial(work, self.mpc_iterations)))
        self._solve_cold = jax.jit(jax.vmap(partial(work, self.cold_iterations)))
        self._ref_gen = jax.jit(jax.vmap(partial(
            mpc_utils.reference_generator_dfcip_online, N, dt, cfg.mass, cfg.grav, cfg.h_min, cfg.h_max,
            cfg.a_default, cfg.tau_v, cfg.alpha_default, cfg.tau_omega, cfg.az_default,
            height_reference=getattr(cfg, "height_reference", "measured"),
            speed_reference=getattr(cfg, "speed_reference", "measured"))))
        self._process_state_jit = jax.jit(partial(_Reduced._process_state_impl, None))
        self._cold_memory = jax.jit(self._cold_memory_impl)
        self._torque_jit = jax.jit(self._torque_impl)
        self._observer_jit = jax.jit(self._observer_impl)

        fz0 = self.model.mass * cfg.grav / 2.0
        self.u_ref = jnp.concatenate([jnp.zeros(wb.NJ), jnp.array([0.0, 0.0, fz0, 0.0, 0.0, fz0])])
        self._warmup(model)

    def _warmup(self, mj_model):
        """Compile the cold and the warm solve now, so no solve timed by the eval includes tracing."""
        d = mujoco.MjData(mj_model)
        if mj_model.nkey > 0:
            mujoco.mj_resetDataKeyframe(mj_model, d, 0)
        mujoco.mj_forward(mj_model, d)
        x0 = jnp.zeros((1, 13)).at[0, 2].set(float(self.config.com_z_to_track))
        cmd = jnp.array([[0.0, 0.0, 0.0, float(self.config.com_z_to_track)]])
        q, v = jnp.asarray(d.qpos)[None], jnp.asarray(d.qvel)[None]
        st, _ = self.run(self.reset(), x0, cmd, qpos=q, qvel=v)
        st, _ = self.run(st, x0, cmd, qpos=q, qvel=v)
        st, _ = self.run(st, x0, cmd, qpos=q, qvel=v)
        self.whole_body_run(st, x0, q, v)
        jax.block_until_ready(st.X)

    # -------------------------------------------------------------------------------------------
    def weight_vector(self, weights=None):
        """sqrt of the named weights (config.W_wb), in tita_wb.WB_WEIGHT_KEYS order."""
        w = self.config.W_wb if weights is None else weights
        missing = set(wb.WB_WEIGHT_KEYS) - set(w)
        if missing:
            raise KeyError(f"W_wb misses {sorted(missing)}")
        return jnp.sqrt(jnp.array([float(w[k]) for k in wb.WB_WEIGHT_KEYS], dtype=jnp.float64))

    def _cold_memory_impl(self, X, U, parameter):
        g = jax.vmap(lambda X_, U_, p: jax.vmap(lambda x, u, t: self._inequality(x, u, t, p))(
            X_[:-1], U_, jnp.arange(self.N)))(X, U, parameter)
        slack = jnp.maximum(-g, 1e-2)
        n = X.shape[0]
        return dict(V=jnp.zeros_like(X), Veq=jnp.zeros((n, self.N, wb.N_EQ)),
                    Vineq=getattr(self.config, "ip_barrier0", 1e-2) / slack, slack=slack,
                    reg=jnp.full((n,), getattr(self.config, "ip_regularization0", 1e-6)))

    def reset(self):
        n, N = self.n_env, self.N
        X = jnp.zeros((n, N + 1, wb.NX))
        U = jnp.tile(self.u_ref, (n, N, 1))
        return WBState(
            sol=Sol(a=jnp.zeros((n,)), tau=jnp.zeros((n, wb.NJ)), grf=U[:, 0, wb.NJ:]),
            ref_rate=jnp.zeros((n, 4)), X=X, U=U,
            V=jnp.zeros_like(X), Veq=jnp.zeros((n, N, wb.N_EQ)),
            Vineq=jnp.ones((n, N, wb.N_INEQ)), slack=jnp.ones((n, N, wb.N_INEQ)),
            reg=jnp.full((n,), 1e-6), X_plan=X, U_plan=U, t_plan=jnp.zeros((n,)),
            n_solves=jnp.zeros((n,), dtype=jnp.int32), dist=jnp.zeros((n, 1)))

    init_state = reset

    def process_state(self, pcom, vcom, centers, Rs, radii, feet_vel, theta_prev):
        return self._process_state_jit(pcom, vcom, centers, Rs, radii, feet_vel, theta_prev)

    def _interp(self, trajectory, points):
        last = trajectory.shape[1] - 1
        points = np.minimum(np.asarray(points, dtype=float), last)
        i0 = np.floor(points).astype(int)
        i1 = np.minimum(i0 + 1, last)
        w = (points - i0).reshape((1, -1) + (1,) * (trajectory.ndim - 2))
        return trajectory[:, i0] * (1. - w) + trajectory[:, i1] * w

    def shift_warm_start(self, trajectory):
        return self._interp(trajectory, np.arange(trajectory.shape[1]) + self.shift)

    def reference(self, x0, cmd, rate):
        """Whole-body references from the reduced controller's shaped command (same shaping)."""
        x_ref, _, rates = self._ref_gen(x0, cmd, rate)
        ref = jnp.concatenate([x_ref[..., 2:3], x_ref[..., 3:6], x_ref[..., 10:11], x_ref[..., 12:13],
                               x_ref[..., 6:8]], axis=-1)       # (n, N+1, 8)
        return ref, rates

    def schedule_arrays(self, ground, schedule=None):
        """Parameter block and reference block of the contact schedule (D-40), always full size so
        that rolling and stepping use the same compiled solve. schedule: None (both wheels in
        contact at every stage) or a dict of per-stage arrays (N+1 stages, see tita_step.Schedule):
        c (N+1, 2), zg (N+1, 2), g_com (N+1,), com_xy (N+1, 2), p_swing (N+1, 6), com_z (N+1,) or None."""
        n, N1 = ground.shape[0], self.N + 1
        if schedule is None:
            c = jnp.ones((n, N1, 2))
            zg = jnp.broadcast_to(jnp.asarray(ground)[:, None, :], (n, N1, 2))
            extra = jnp.zeros((n, N1, wb.N_REF - wb.N_REF_BASE - 2))
            com_z = com_v = None
            self._theta_override = None
        else:
            f = lambda k, d=None: jnp.asarray(schedule[k], dtype=jnp.float64)[None]
            c, zg = f("c"), f("zg")
            mode = jnp.full((1, N1, 1), float(schedule.get("step_mode", 0.0)))
            extra = jnp.concatenate([f("g_com")[..., None], f("com_xy"), f("p_swing"), mode], axis=-1)
            com_z = schedule.get("com_z")
            com_z = None if com_z is None else f("com_z")
            com_v = schedule.get("com_vxy")
            com_v = None if com_v is None else f("com_vxy")
            theta = schedule.get("theta")
            self._theta_override = None if theta is None else f("theta")
        param = jnp.concatenate([c[..., 0], c[..., 1], zg[..., 0], zg[..., 1]], axis=-1)   # (n, 4(N+1))
        ref_block = jnp.concatenate([c, extra], axis=-1)                                     # (n, N+1, 12)
        return param, ref_block, com_z, com_v

    def run(self, state: WBState, x0, cmd, qpos=None, qvel=None, ground=None, phase="W", schedule=None):
        """One MPC solve. x0: reduced state (n, 13) from process_state; qpos, qvel: (n, 15), (n, 14)
        measured; ground: (n, 2) ground height under the left / right wheel (contact points);
        schedule: contact schedule of a step (D-40, mpx.utils.tita_step), None = rolling."""
        cfg = self.config
        x_full = jnp.concatenate([jnp.asarray(qpos), jnp.asarray(qvel)], axis=-1)
        if ground is None:
            ground = jnp.zeros((x_full.shape[0], 2))
        reference, rates = self.reference(x0, cmd, state.ref_rate)
        sched_param, ref_block, com_z, com_v = self.schedule_arrays(jnp.asarray(ground), schedule)
        if com_z is not None:
            reference = reference.at[..., 0].set(com_z)
        if com_v is not None:       # CoM horizontal velocity of the step's sway (D-41)
            reference = reference.at[..., 1:3].set(com_v)
        if self._theta_override is not None:   # heading held during a step sequence (D-42)
            reference = reference.at[..., 4].set(self._theta_override)
        reference = jnp.concatenate([reference, ref_block], axis=-1)
        W = jnp.tile(self.weight_vector(), (self.n_env, 1))
        cold = int(np.asarray(state.n_solves)[0]) == 0
        # The yaw-disturbance observer (D-35) models the wheels' scrub friction in rolling; during a
        # step (single support, impacts) its yaw-rate prediction error is not that, so its estimate
        # is held until the step ends (wb_step_freeze_dist, D-42).
        stepping = schedule is not None and (bool(np.any(np.asarray(schedule["c"]) < 0.5))
                                             or schedule.get("com_vxy") is not None
                                             or float(schedule.get("step_mode", 0.0)) > 0.0)
        freeze = stepping and bool(getattr(cfg, "wb_step_freeze_dist", True))
        dist = state.dist if (cold or freeze) else self._observer_jit(
            state.dist, state.X_plan, state.t_plan, x_full, self._observer_gains())
        parameter = jnp.concatenate([jnp.asarray(ground), dist, sched_param], axis=-1)
        if cold:
            X = jnp.broadcast_to(x_full[:, None, :], state.X.shape)
            U = state.U
            mem = self._cold_memory(X, U, parameter)
            args = (X, U, mem["V"], mem["Veq"], mem["Vineq"], mem["slack"], mem["reg"])
            solve = self._solve_cold
        else:
            args = (state.X, state.U, state.V, state.Veq, state.Vineq, state.slack, state.reg)
            solve = self._solve
        X, U, V, Veq, Vineq, slack, reg = solve(reference, parameter, W, x_full, *args)
        ok = bool(np.all(np.isfinite(np.asarray(U)))) and bool(np.all(np.isfinite(np.asarray(X))))
        if not ok:
            # Non-finite iterate: restart from a cold guess at the next solve, hold the old plan.
            new = self.reset().replace(ref_rate=self._interp(rates, [self.shift])[:, 0],
                                       X_plan=state.X_plan, U_plan=state.U_plan, sol=state.sol)
            return new, reference
        Vineq_s, slack_s = self.shift_warm_start(Vineq), self.shift_warm_start(slack)
        new_state = WBState(
            sol=Sol(a=U[:, 0, 0], tau=U[:, 0, :wb.NJ], grf=U[:, 0, wb.NJ:]),
            ref_rate=self._interp(rates, [self.shift])[:, 0],
            X=self.shift_warm_start(X), U=self.shift_warm_start(U), V=self.shift_warm_start(V), Veq=self.shift_warm_start(Veq),
            Vineq=Vineq_s, slack=slack_s, reg=reg,
            X_plan=X, U_plan=U, t_plan=jnp.zeros_like(state.t_plan),
            n_solves=state.n_solves + 1, dist=dist)
        return new_state, reference

    def _observer_gains(self):
        """[L * I_z, d_max] from the config at every call: runtime inputs of the jitted observer,
        so a weight / gain search does not recompile (D-25, D-36)."""
        cfg = self.config
        return jnp.array([cfg.wb_dist_gain * cfg.wb_dist_inertia, cfg.wb_dist_max], dtype=jnp.float64)

    def _observer_impl(self, dist, X_plan, t_plan, x_full, gains):
        """Offset-free MPC (D-35): constant disturbance moment about the base yaw axis, estimated
        from the error between the measured base yaw rate and the one the last plan predicted for
        now: d <- clip(d + L * I_z * (w_meas - w_pred) / t, +-d_max). It stands for the torsional
        (scrub) friction of the wheels' contact patches, absent from the point-contact model.
        I_z: yaw inertia of the robot (provisional); L in (0, 1]: observer gain."""
        cfg = self.config
        s = jnp.clip(t_plan / cfg.dt_mpc, 0.0, self.N - 1e-9)
        i0 = jnp.floor(s).astype(jnp.int32)
        w = (s - i0)[:, None]
        b = jnp.arange(X_plan.shape[0])
        x_pred = X_plan[b, i0] * (1.0 - w) + X_plan[b, i0 + 1] * w
        idx = jnp.array([wb.NQ + 5])
        err = x_full[:, idx] - x_pred[:, idx]
        t = jnp.maximum(t_plan, 1e-3)[:, None]
        d = dist + gains[0] * err / t
        return jnp.clip(d, -gains[1], gains[1])

    def _torque_impl(self, X_plan, U_plan, t_plan, qpos, qvel, kp, kd):
        N, dt = self.N, self.config.dt_mpc
        s = jnp.clip(t_plan / dt, 0.0, N - 1e-9)
        i0 = jnp.floor(s).astype(jnp.int32)
        w = (s - i0)[:, None]
        b = jnp.arange(X_plan.shape[0])
        x_des = X_plan[b, i0] * (1.0 - w) + X_plan[b, i0 + 1] * w
        u_ff = U_plan[b, i0, :wb.NJ]
        q_des, dq_des = x_des[:, 7:wb.NQ], x_des[:, wb.NQ + 6:]
        tau = u_ff + kp * (q_des - qpos[:, 7:]) + kd * (dq_des - qvel[:, 6:])
        lim = jnp.asarray(self.config.wb_tau_max, dtype=jnp.float64)
        return jnp.clip(tau, -lim, lim)

    def whole_body_run(self, state: WBState, x0, qpos, qvel, *args, **kwargs):
        """Joint torques at the WBC rate: planned torque + joint PD to the plan (D-34)."""
        # Gains read from the config at every call (runtime inputs: no recompilation in a search).
        kp = jnp.asarray(self.config.wb_kp, dtype=jnp.float64)
        kd = jnp.asarray(self.config.wb_kd, dtype=jnp.float64)
        tau = self._torque_jit(state.X_plan, state.U_plan, state.t_plan, jnp.asarray(qpos),
                               jnp.asarray(qvel), kp, kd)
        new_state = state.replace(t_plan=state.t_plan + self.config.dt_wbc)
        return new_state, tau, None, None, None, None
