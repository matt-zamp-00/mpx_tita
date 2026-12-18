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


# Leg geometry of tita.xml: hip-roll axis offset (m); CoM height above the wheel contacts vs knee angle with
# the CoM over the wheels (hip pitch changes by -0.5 rad per rad of knee). D-58.
HIP_Y = 0.0895
LEG_H = jnp.array([0.140, 0.267, 0.282, 0.296, 0.310, 0.323, 0.335, 0.347, 0.359, 0.369, 0.379, 0.389, 0.397, 0.405, 0.412, 0.419])
LEG_KNEE = jnp.array([-2.65, -2.12, -2.02, -1.92, -1.82, -1.72, -1.62, -1.52, -1.42, -1.32, -1.22, -1.12, -1.02, -0.92, -0.82, -0.72])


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
        # Gains as configured: the simulation changes config.W_wb / wb_kp during steps and starts from these (D-59).
        self.base_weights, self.base_kp = dict(config.W_wb), list(config.wb_kp)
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
        # Terminal cost (D-79): "heuristic" = stage state terms + capture point (D-33); "lqr" = 1/2 e' P e while
        # rolling, P of the DARE of the linearised whole-body model with the stage cost's weights.
        self.lqr = None
        if getattr(cfg, "wb_terminal_cost", "heuristic") == "lqr":
            import mpx.utils.tita_wb_lqr as wb_lqr
            W0 = jnp.sqrt(jnp.array([float(cfg.W_wb[k]) for k in wb.WB_WEIGHT_KEYS], dtype=jnp.float64))
            self.lqr = wb_lqr.build_terminal(self.model, q_nom, W0, N, dt, float(cfg.wb_contact_T), LEG_H, LEG_KNEE,
                                             h_lin=float(getattr(cfg, "wb_terminal_lqr_h", 0.40)),
                                             speed_lin=float(getattr(cfg, "wb_terminal_lqr_speed", 1.0)),
                                             scale=float(getattr(cfg, "wb_terminal_lqr_scale", 1.0)))
            info = self.lqr.pop("info")
            print(f"LQR terminal cost (D-79): open-loop rho {info['rho_open']:.3f}, LQR rho {info['rho']:.3f}, "
                  f"eig P [{info['eigP'][0]:.2e}, {info['eigP'][1]:.2e}]")
        cost = partial(wb.cost, self.model, N, q_nom, omega0, lqr=self.lqr)
        hess = partial(wb.hessian_gn, self.model, N, q_nom, omega0, lqr=self.lqr)
        dyn = partial(wb.dynamics, self.model, dt)
        self._equality = partial(wb.equality, self.model, dt, float(cfg.wb_contact_T))
        jr = model.jnt_range[1:][np.array(wb.LEG_JOINTS)]          # joint 0 is the free joint
        margin = float(cfg.wb_joint_margin)
        # Folded end of the knees: left to the mechanical stop. The stand-up starts on that limit, and the
        # interior-point iterate stays stuck on a bound it starts on (D-59).
        lo = jr[:, 0] + margin
        lo[[2, 5]] -= float(getattr(cfg, "wb_knee_fold_slack", 0.2))
        self.model.stagger = getattr(cfg, "wb_stagger", None)      # weight or None (D-102)
        self.model.air_wheel_tau = getattr(cfg, "wb_air_wheel_tau", None)   # weight or None (D-102)
        self.model.dq_soft = getattr(cfg, "wb_dq_soft", None)      # (rad/s, weight) or None: leg-joint speed penalty (D-98)
        # Capture-point stability constraint at the end of the horizon (D-78): None = terminal cost only.
        eps = getattr(cfg, "wb_terminal_constraint_eps", None)
        lat = getattr(cfg, "wb_terminal_lateral", None)          # D-109
        self.term = None if eps is None else ((N, float(eps)) if lat is None else (N, float(eps), float(lat)))
        self.n_ineq = wb.N_INEQ + (0 if self.term is None else wb.N_INEQ_TERM)
        self._inequality = partial(
            wb.inequality, self.model, float(cfg.mu_mpc), float(cfg.fz_min_mpc), float(cfg.fz_max_mpc),
            jnp.asarray(cfg.wb_tau_max, dtype=jnp.float64),
            jnp.asarray(lo), jnp.asarray(jr[:, 1] - margin), term=self.term)
        ip = partial(ip_solver.ip_mpc_merit, cost, dyn, hess, False,
                     equality=self._equality, inequality=self._inequality,
                     multiplier_regularization=getattr(cfg, "ip_multiplier_regularization", 1e-8),
                     acceptance=getattr(cfg, "ip_line_search", "rti"))

        # wb_solver "fast": same step, derivatives and Riccati recursion shared (ip_solver_wb, D-56)
        if getattr(cfg, "wb_solver", "generic") == "fast":
            import mpx.utils.ip_solver_wb as fast
            if getattr(cfg, "ip_line_search", "rti") != "rti":
                raise ValueError('wb_solver="fast" implements ip_line_search="rti" only')
            step = partial(fast.ip_rti_step,
                           partial(fast.stage_dynamics, self.model, dt, float(cfg.wb_contact_T)),
                           partial(wb.residual, self.model, N, q_nom, omega0, lqr=self.lqr), self._inequality,
                           multiplier_regularization=getattr(cfg, "ip_multiplier_regularization", 1e-8))
            ip = lambda ref, par, W, x0, X, U, V, Veq_in, Vineq_in, slack_in, regularization: step(
                ref, par, W, x0, X, U, V, Veq_in, Vineq_in, slack_in, regularization)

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
            speed_reference=getattr(cfg, "speed_reference", "measured"),
            a_prof_max=getattr(cfg, "a_prof_max", None),
            j_prof_max=getattr(cfg, "j_prof_max", None))))
        self._process_state_jit = jax.jit(partial(_Reduced._process_state_impl, None))
        self._cold_memory = jax.jit(self._cold_memory_impl)
        self._torque_jit = jax.jit(self._torque_impl)
        self._setpoint_jit = jax.jit(self._setpoint_impl)
        self._observer_jit = jax.jit(self._observer_impl)

        fz0 = self.model.mass * cfg.grav / 2.0
        self.u_ref = jnp.concatenate([jnp.zeros(wb.NJ), jnp.array([0.0, 0.0, fz0, 0.0, 0.0, fz0])])
        self._tick = jax.jit(partial(self._tick_impl, False))
        self._tick_cold = jax.jit(partial(self._tick_impl, True))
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
            Vineq=jnp.ones((n, N, self.n_ineq)), slack=jnp.ones((n, N, self.n_ineq)),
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

    def leg_targets(self, cmd, base_rp, zg):
        """(n, N+1, 3): hip-roll shift and left - right (hip pitch, knee) difference of the leg posture for a
        base rolled by base_rp[0] over wheels at ground heights zg. See D-58."""
        roll = base_rp[:, 0:1]
        # left leg longer when the right side is down and when the left wheel stands lower
        dl = 2.0 * HIP_Y * jnp.sin(roll) - (zg[..., 0] - zg[..., 1])
        h = cmd[:, 3:4]
        knee = lambda x: jnp.interp(x, LEG_H, LEG_KNEE)
        dk = knee(h + dl / 2.0) - knee(h - dl / 2.0)
        return jnp.stack([jnp.broadcast_to(-roll, dl.shape), -0.5 * dk, dk], axis=-1)

    def reference(self, x0, cmd, rate, base_rp, sched):
        """Reference (n, N+1, N_REF) and command profile: the reduced controller's shaped command, the
        commanded base roll and pitch (base_rp, D-57) and the contact schedule (schedule_arrays, D-40)."""
        cap = getattr(self.config, "v_wheel_cmd_max", None)
        if cap is not None:      # |v| + |omega| d/2 <= cap: the faster wheel keeps headroom for balance
            v_lim = jnp.maximum(cap - jnp.abs(cmd[:, 2]) * self.config.d / 2.0, 0.0)
            cmd = cmd.at[:, 0].set(jnp.clip(cmd[:, 0], -v_lim, v_lim))
        x_ref, _, rates = self._ref_gen(x0, cmd, rate)
        r, p, th = base_rp[:, 0:1], base_rp[:, 1:2], x_ref[..., 10]
        a, b = jnp.sin(p) * jnp.cos(r), -jnp.sin(r)
        tilt = jnp.stack([jnp.cos(th) * a - jnp.sin(th) * b, jnp.sin(th) * a + jnp.cos(th) * b], axis=-1)
        pick = lambda gate, value, default: jnp.where(gate > 0.5, value, default)
        com_z = pick(sched["g_z"], sched["com_z"], x_ref[..., 2])
        ref = jnp.concatenate([
            com_z[..., None],
            pick(sched["g_v"], sched["com_v"], x_ref[..., 3:5]),
            pick(sched["g_vz"], sched["com_vz"], x_ref[..., 5])[..., None],
            pick(sched["g_theta"], sched["theta"], x_ref[..., 10])[..., None], x_ref[..., 12:13], tilt,
            sched["ref"], self.leg_targets(cmd, base_rp, sched["zg"]),
            self.omega0_reference(com_z, sched)[..., None], sched["level"][..., None]], axis=-1)
        return ref, rates

    def omega0_reference(self, com_z, sched):
        """(n, N+1): pendulum frequency sqrt(g / h) of the terminal capture point, h = reference CoM height
        above the support point of each stage (mean ground height of the wheels in contact). See D-69.
        config.wb_omega0 = "fixed" returns 0, which the cost replaces by the former constant sqrt(g / 0.4)."""
        cfg = self.config
        if getattr(cfg, "wb_omega0", "reference") == "fixed":
            return jnp.zeros_like(com_z)
        c, zg = sched["ref"][..., 0:2], sched["zg"]
        n_c = c.sum(-1)
        z_sup = jnp.where(n_c > 0.5, (c * zg).sum(-1) / jnp.maximum(n_c, 1.0), zg.mean(-1))
        # Clip: below 0.15 m the legs are folded (no pendulum); in flight the terminal term is off anyway.
        h = jnp.clip(com_z - z_sup, 0.15, 0.6)
        return jnp.sqrt(cfg.grav / h)

    def terminal_parameter(self, reference, sched):
        """(n, TERM_P) = [gate, tail acceleration (2), omega0] of the stability constraint (D-78). The tail
        acceleration is the reference CoM velocity's change over the last stage (tangential and
        centripetal parts together); omega0 the reference value of the last constrained stage (D-69)."""
        N, dt = self.N, self.config.dt_mpc
        gate = sched["term_gate"] * (0.0 if self.term is None else 1.0)
        a_tail = (reference[:, N, 1:3] - reference[:, N - 1, 1:3]) / dt
        w0 = reference[:, N - 1, 25]
        w0 = jnp.where(w0 > 0.0, w0, jnp.sqrt(self.config.grav / 0.4))
        return jnp.concatenate([gate[:, None], a_tail, w0[:, None]], axis=-1)

    def schedule_arrays(self, ground, schedule=None, heading=None):
        """Contact schedule (D-40) as arrays of fixed size, so that rolling and stepping use the same
        compiled solve. schedule: None (both wheels in contact at every stage) or the dict of
        tita_step.StepPlanner.schedule. g_*: 1 = the schedule overrides that reference."""
        n, N1 = ground.shape[0], self.N + 1
        one = lambda k: np.asarray(schedule[k], dtype=float)[None]
        if schedule is None:
            c = np.ones((n, N1, 2))
            zg = np.broadcast_to(np.asarray(ground)[:, None, :], (n, N1, 2))
            extra = np.zeros((n, N1, 12))
            out = dict(com_z=np.zeros((n, N1)), com_v=np.zeros((n, N1, 2)), theta=np.zeros((n, N1)),
                       g_z=0.0, g_v=0.0, g_theta=0.0, freeze=0.0, com_vz=np.zeros((n, N1)), g_vz=0.0)
            if heading is not None:            # rolling with the heading held (D-102)
                out.update(theta=np.full((n, N1), heading), g_theta=1.0)
        else:
            c, zg = one("c"), one("zg")
            mode = float(schedule.get("step_mode", 0.0))
            extra = np.concatenate([one("g_com")[..., None], one("com_xy"), one("p_swing"),
                                    np.full((1, N1, 1), mode), one("hold")], axis=-1)
            has = lambda k: schedule.get(k) is not None
            # The yaw-disturbance observer (D-35) models wheel scrub in rolling: held during a step (D-42).
            stepping = bool(np.any(schedule["c"] < 0.5)) or has("com_vxy") or mode > 0.0
            out = dict(com_z=one("com_z") if has("com_z") else np.zeros((1, N1)),
                       com_v=one("com_vxy") if has("com_vxy") else np.zeros((1, N1, 2)),
                       theta=one("theta") if has("theta") else np.zeros((1, N1)),
                       com_vz=one("com_vz") if has("com_vz") else np.zeros((1, N1)), g_vz=float(has("com_vz")),
                       g_z=float(has("com_z")), g_v=float(has("com_vxy")), g_theta=float(has("theta")),
                       freeze=float(stepping and bool(getattr(self.config, "wb_step_freeze_dist", True))))
        # Terminal stability constraint (D-78) only while rolling: no schedule means both wheels on the
        # ground at every stage, the cart-pendulum the condition is derived for.
        has_level = schedule is not None and schedule.get("level") is not None
        out["level"] = one("level") if has_level else np.zeros((n, N1))                        # D-102
        out["term_gate"] = np.full((n,), 1.0 if schedule is None else 0.0)
        out.update(zg=zg, ref=np.concatenate([c, extra], axis=-1),
                   param=np.concatenate([c[..., 0], c[..., 1], zg[..., 0], zg[..., 1]], axis=-1))
        return {k: jnp.asarray(v, dtype=jnp.float64) for k, v in out.items()}

    def run(self, state: WBState, x0, cmd, qpos=None, qvel=None, ground=None, phase="W", base_rp=None,
            schedule=None, heading=None):
        """One MPC solve. x0: reduced state (n, 13) from process_state; qpos, qvel: (n, 15), (n, 14)
        measured; ground: (n, 2) ground height under the left / right wheel (contact points); base_rp:
        commanded roll and pitch; schedule: contact schedule of a step (tita_step), None = rolling."""
        cfg = self.config
        x_full = jnp.concatenate([jnp.asarray(qpos), jnp.asarray(qvel)], axis=-1)
        n = x_full.shape[0]
        ground = jnp.zeros((n, 2)) if ground is None else jnp.asarray(ground)
        base_rp = jnp.zeros((n, 2)) if base_rp is None else jnp.atleast_2d(jnp.asarray(base_rp))
        sched = self.schedule_arrays(ground, schedule, heading)
        W = self.weight_vector()[None]
        cold = int(state.n_solves[0]) == 0
        args = (state, x0, jnp.asarray(cmd), x_full, ground, base_rp, sched, W, self._observer_gains())
        new_state, reference, ok = (self._tick_cold if cold else self._tick)(*args)
        if bool(ok):
            return new_state, reference
        # Non-finite iterate: restart from a cold guess at the next solve, hold the old plan.
        return self.reset().replace(ref_rate=new_state.ref_rate, X_plan=state.X_plan, U_plan=state.U_plan,
                                    sol=state.sol), reference

    def _tick_impl(self, cold, state, x0, cmd, x_full, ground, base_rp, sched, W, gains):
        """The whole MPC tick, compiled as one function. See D-56."""
        reference, rates = self.reference(x0, cmd, state.ref_rate, base_rp, sched)
        if cold:
            dist = state.dist
        else:
            # Zero during steps: the estimate is wheel scrub, which is there only while turning. Held at the value
            # of the turn before the step, it spun the robot after it (D-59; replaces the hold of D-42).
            dist = jnp.where(sched["freeze"] > 0.5, 0.0,
                             self._observer_impl(state.dist, state.X_plan, state.t_plan, x_full, gains))
        parameter = jnp.concatenate([ground, dist, sched["param"], self.terminal_parameter(reference, sched)],
                                    axis=-1)
        if cold:
            X, U = jnp.broadcast_to(x_full[:, None, :], state.X.shape), state.U
            mem = self._cold_memory(X, U, parameter)
            memory = (X, U, mem["V"], mem["Veq"], mem["Vineq"], mem["slack"], mem["reg"])
        else:
            Vineq, slack = state.Vineq, state.slack
            if self.term is not None and bool(getattr(self.config, "wb_term_gate_reset", False)):
                # Rows switched off by the gate are the constant -1. Warm-started with the slack (~1e-10) and
                # multiplier they had while active, the interior-point step blows the multiplier up (D-93).
                k, off = wb.N_INEQ_TERM, (sched["term_gate"] < 0.5)[:, None, None]
                slack = slack.at[:, :, -k:].set(jnp.where(off, 1.0, slack[:, :, -k:]))
                Vineq = Vineq.at[:, :, -k:].set(jnp.where(off, 1e-8, Vineq[:, :, -k:]))
            memory = (state.X, state.U, state.V, state.Veq, Vineq, slack, state.reg)
        solve = self._solve_cold if cold else self._solve
        X, U, V, Veq, Vineq, slack, reg = solve(reference, parameter, W, x_full, *memory)
        sh = self.shift_warm_start
        Vineq_s, slack_s = sh(Vineq), sh(slack)
        if self.term is not None:
            # The terminal rows are constant (-1, inactive) before the last stage. The fractional shift
            # would move the last stage's slack and multiplier into stage N-2, where the slack cannot
            # satisfy g + s = 0 and the multiplier grows without bound: reset them to an inactive row's
            # values (s = 1, multiplier ~ 0), as for the reduced MPC (D-13, D-78).
            k = wb.N_INEQ_TERM
            slack_s = slack_s.at[:, :-1, -k:].set(1.0)
            Vineq_s = Vineq_s.at[:, :-1, -k:].set(1e-8)
        new = WBState(sol=Sol(a=U[:, 0, 0], tau=U[:, 0, :wb.NJ], grf=U[:, 0, wb.NJ:]),
                      ref_rate=self._interp(rates, [self.shift])[:, 0],
                      X=sh(X), U=sh(U), V=sh(V), Veq=sh(Veq), Vineq=Vineq_s, slack=slack_s, reg=reg,
                      X_plan=X, U_plan=U, t_plan=jnp.zeros_like(state.t_plan),
                      n_solves=state.n_solves + 1, dist=dist)
        return new, reference, jnp.all(jnp.isfinite(U)) & jnp.all(jnp.isfinite(X))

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

    def _setpoint_impl(self, X_plan, U_plan, t_plan):
        """Planned joint torque, position and velocity at time t_plan of the plan (linear interpolation)."""
        N, dt = self.N, self.config.dt_mpc
        s = jnp.clip(t_plan / dt, 0.0, N - 1e-9)
        i0 = jnp.floor(s).astype(jnp.int32)
        w = (s - i0)[:, None]
        b = jnp.arange(X_plan.shape[0])
        x_des = X_plan[b, i0] * (1.0 - w) + X_plan[b, i0 + 1] * w
        return U_plan[b, i0, :wb.NJ], x_des[:, 7:wb.NQ], x_des[:, wb.NQ + 6:]

    def _torque_impl(self, X_plan, U_plan, t_plan, qpos, qvel, kp, kd):
        u_ff, q_des, dq_des = self._setpoint_impl(X_plan, U_plan, t_plan)
        tau = u_ff + kp * (q_des - qpos[:, 7:]) + kd * (dq_des - qvel[:, 6:])
        lim = jnp.asarray(self.config.wb_tau_max, dtype=jnp.float64)
        return jnp.clip(tau, -lim, lim)

    def _lookahead(self):
        """Time by which the torque layer reads the plan ahead: the known actuation latency (D-87)."""
        return 1e-3 * float(getattr(self.config, "torque_lookahead_ms", 0.0))

    def whole_body_run(self, state: WBState, x0, qpos, qvel, *args, **kwargs):
        """Joint torques at the WBC rate: planned torque + joint PD to the plan (D-34)."""
        # Gains read from the config at every call (runtime inputs: no recompilation in a search).
        kp = jnp.asarray(self.config.wb_kp, dtype=jnp.float64)
        kd = jnp.asarray(self.config.wb_kd, dtype=jnp.float64)
        # The plan is read at the time the torque will act, not when it is computed (D-87; 0 = as before).
        tau = self._torque_jit(state.X_plan, state.U_plan, state.t_plan + self._lookahead(), jnp.asarray(qpos),
                               jnp.asarray(qvel), kp, kd)
        new_state = state.replace(t_plan=state.t_plan + self.config.dt_wbc)
        return new_state, tau, None, None, None, None

    def whole_body_setpoints(self, state: WBState):
        """Drive-level PD (MIT mode of the DDT drivers, D-87): instead of a torque, the command sent to the motors
        is (feed-forward torque, joint position, joint velocity); the drivers close the PD with config.wb_kp/wb_kd
        on their own encoders. Returns (new state, u_ff, q_des, dq_des) as numpy arrays of the 8 joints."""
        u_ff, q_des, dq_des = self._setpoint_jit(state.X_plan, state.U_plan, state.t_plan + self._lookahead())
        new_state = state.replace(t_plan=state.t_plan + self.config.dt_wbc)
        return new_state, np.asarray(u_ff[0]), np.asarray(q_des[0]), np.asarray(dq_des[0])
