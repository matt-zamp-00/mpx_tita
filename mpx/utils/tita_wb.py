"""Whole-body MPC model of TITA (wheel-legged, 2 x [hip roll, hip pitch, knee, wheel]).

See D-31 ... D-33 in docs/DECISIONS.md (thesis repo). The whole-body MPC of the mpx paper
(Amatucci et al. 2026, `models.quadruped_wb_dynamics`) adapted to rolling wheel contacts and to
the constrained interior-point formulation of the baseline (D-11):

  state  x = [qpos (15: base p, base quat wxyz, 8 joints), qvel (14: base linear velocity in the
              world frame, base angular velocity in the base frame, 8 joint rates)]   nx = 29
  input  u = [tau (8 joint torques), f_l (3), f_r (3) wheel contact forces, world frame] nu = 14

  dynamics   M(q) (v+ - v)/dt = S' tau + J_l' f_l + J_r' f_r - b(q, v)      (semi-implicit Euler)
             q+ = q (+) v+ dt                                                (quaternion integration)
  equality   J_w(q) v+ = [0, 0, -(z_w - z_ground_w)/T]   per wheel (6 rows): the material point of
             the wheel at the geometric contact point has zero velocity after the step (rolling
             without slipping or side-slipping, a velocity-level / time-stepping contact as in
             MuJoCo), plus a first-order return of the contact height to the ground (time constant T)
  inequality friction pyramid per wheel in the wheel's rolling / axle directions (8),
             fz_min <= fz <= fz_max (4), |tau| <= tau_max on the 6 leg joints and the 2 wheels (16),
             joint position limits of the 6 leg joints (12, not at stage 0, whose state is fixed)

The contact forces are decision variables (not solved inside the dynamics as in the mpx paper)
so that the friction cone and the normal-force bounds act on the forces of the same stage, as in
the reduced baseline (D-11). See D-32.

The cost is a weighted least-squares residual (Gauss-Newton Hessian), see `residual`.
"""
import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
from mujoco.mjx._src import math as mjx_math

NQ, NV, NJ = 15, 14, 8
NX, NU = NQ + NV, NJ + 6
LEG_JOINTS = (0, 1, 2, 4, 5, 6)     # hip roll, hip pitch, knee of each leg
WHEEL_JOINTS = (3, 7)

# Cost residual layout (stage). Weight vector order = WB_WEIGHT_KEYS.
WB_WEIGHT_KEYS = (
    "w_h",        # CoM height                      (1)
    "w_vz",       # CoM vertical velocity           (1)
    "w_vxy",      # CoM horizontal velocity          (2)
    "w_omega",    # base yaw rate (world z)          (1)
    "w_theta",    # heading (yaw)                    (1)
    "w_rp",       # base roll / pitch (z-axis tilt)  (2)
    "w_omega_rp", # base roll / pitch rates          (2)
    "w_hiproll",  # hip roll joints to q_nom          (2)
    "w_posture",  # hip pitch / knee to q_nom         (4)
    "w_sym",      # left-right hip pitch / knee symmetry (2)
    "w_dq",       # leg joint rates                  (6)
    "w_tau",      # torques                          (8)
    "w_f",        # contact forces to m g / 2 each   (6)
    "w_fint",     # internal lateral force: (f_l - f_r)/2 along the axle (1); see D-33
    "w_stab",     # terminal: capture point over the wheel-contact midpoint (2)
    # Stepping (contact schedule, D-40). Rows gated by the schedule in the reference: zero when
    # both wheels are in contact and no CoM target is set, so rolling is unchanged.
    "w_comxy",    # CoM horizontal position to a target (weight shift over the stance wheel) (2)
    "w_swing",    # swing wheel centre to its swing trajectory (3 per wheel)            (6)
    "w_hold",     # staggered double support: wheel centres stay where they landed (xy)   (4), D-53
)

# Contact schedule (D-40). Optional block appended to the OCP parameter, per stage k = 0..N:
#   parameter = [zg_l, zg_r, dist,  c_l(N+1), c_r(N+1), zg_l(N+1), zg_r(N+1)]
# c_i in {0, 1}: wheel i in contact (rolling equality) or in swing (f_i = 0); zg_i: ground height
# under wheel i at that stage (the landing height after a step onto a curb). Without the block
# (3 entries) both wheels are in contact at every stage with the constant ground height.
N_REF_BASE = 8
# Stage reference: [0:8] as before, then the schedule of the cost (the cost has no parameter):
#   [8:10] c_l, c_r   [10] g_com (gate of the CoM target)   [11:13] CoM xy target
#   [13:16] left wheel centre target   [16:19] right wheel centre target
#   [19] step mode: 1 during a whole step sequence (hip-roll / symmetry posture terms off, D-42)
#   [20:22] hold gate of each wheel (targets: the wheel centre targets above), D-53
#   [22] hip-roll shift   [23:25] left - right difference of hip pitch and knee: the leg posture of a
#   rolled base or of wheels at different heights (leg_targets in mpc_wrapper_tita_wb, D-58)
#   [25] omega0 = sqrt(g / h) of the terminal capture point, h = reference CoM height above the support
#   point at that stage (D-69; it was the constant sqrt(g / 0.4))
#   [26] 1 = the wheels side by side (no fore-aft offset), after both have landed on a curb (D-102)
N_REF = 27
FORCE_SCALE = 1e-2     # swing equality f_i * FORCE_SCALE = 0: N -> the m/s scale of the rolling rows


# OCP parameter: [ground z l, ground z r, yaw disturbance, c_l (N+1), c_r (N+1), zg_l (N+1), zg_r (N+1),
#                 terminal (TERM_P)]. terminal = [gate, tail acceleration x, y, omega0] of the capture-point
# stability constraint (D-78); gate 0 = constraint inactive.
TERM_P = 4


def schedule_at(parameter, t):
    """(c (2,), zg (2,), dist (1,)) of stage t from the OCP parameter (D-40)."""
    n = (parameter.shape[0] - 3 - TERM_P) // 4
    if n == 0:
        return jnp.ones(2), parameter[0:2], parameter[2:3]
    c = jnp.stack([parameter[3 + t], parameter[3 + n + t]])
    zg = jnp.stack([parameter[3 + 2 * n + t], parameter[3 + 3 * n + t]])
    return c, zg, parameter[2:3]


class Model:
    """Kinematic / dynamic quantities of one state, computed once with MJX."""

    def __init__(self, mj_model, wheel_bodies, wheel_radius, base_body="base_link"):
        # Only the smooth (multibody) pipeline is used: no collision, no constraint solver.
        self.mjx_model = mjx.put_model(mj_model)
        self.wheel_ids = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, n) for n in wheel_bodies]
        self.base_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, base_body)
        self.r = float(wheel_radius)
        self.mass = float(sum(mj_model.body_mass))
        self._data0 = mjx.make_data(mj_model)
        if mj_model.nq != NQ or mj_model.nv != NV:
            raise ValueError("tita_wb expects the TITA model (nq 15, nv 14)")

    def _data(self, q, v):
        d = self._data0.replace(qpos=q, qvel=v)
        m = self.mjx_model
        d = mjx.kinematics(m, d)
        d = mjx.com_pos(m, d)
        return d

    def contact_points(self, d):
        """Geometric contact point of each wheel (lowest point of the wheel circle) and the axle."""
        pts, axles = [], []
        ez = jnp.array([0.0, 0.0, 1.0])
        for b in self.wheel_ids:
            c = d.xpos[b]
            a = d.xmat[b][:, 2]                      # wheel joint axis = body z (tita.xml)
            w = -ez + a * a[2]                       # -z projected on the wheel plane
            w = w / jnp.sqrt(jnp.dot(w, w) + 1e-12)
            pts.append(c + self.r * w)
            axles.append(a)
        return pts, axles

    def contact_jacobians(self, d, pts):
        return [mjx.jac(self.mjx_model, d, p, b)[0].T for p, b in zip(pts, self.wheel_ids)]   # (3, nv)

    def step(self, x, u, dt, dist=None):
        """Semi-implicit Euler step; returns (x+, J_l, J_r, contact points) for the equality.
        dist: (1,) estimated disturbance moment about the base yaw axis (offset-free MPC, D-35),
        added to the generalized force of the base angular velocity z (base frame); None = 0."""
        q, v = x[:NQ], x[NQ:]
        m = self.mjx_model
        d = self._data(q, v)
        d = mjx.crb(m, d)
        d = mjx.com_vel(m, d)
        d = mjx.rne(m, d)
        M = mjx.full_m(m, d) if hasattr(mjx, "full_m") else d.qM
        bias = d.qfrc_bias
        pts, _ = self.contact_points(d)
        Jl, Jr = self.contact_jacobians(d, pts)
        tau = jnp.concatenate([jnp.zeros(6), u[:NJ]])
        if dist is not None:
            tau = tau.at[5].add(dist[0])
        rhs = tau + Jl.T @ u[NJ:NJ + 3] + Jr.T @ u[NJ + 3:NJ + 6] - bias
        vdot = jnp.linalg.solve(M, rhs)
        v_next = v + dt * vdot
        p_next = q[:3] + dt * v_next[:3]
        quat_next = mjx_math.quat_integrate(q[3:7], v_next[3:6], dt)
        quat_next = quat_next / jnp.linalg.norm(quat_next)
        qj_next = q[7:] + dt * v_next[6:]
        x_next = jnp.concatenate([p_next, quat_next, qj_next, v_next])
        return x_next, Jl, Jr, pts

    def com(self, x):
        """CoM position and velocity of the whole robot."""
        q, v = x[:NQ], x[NQ:]
        m = self.mjx_model
        d = self._data(q, v)
        d = mjx.com_vel(m, d)
        d = mjx.subtree_vel(m, d)
        return d.subtree_com[self.base_id], d.subtree_linvel[self.base_id], d

    def wheel_centre_velocity(self, d, v):
        out = []
        for b in self.wheel_ids:
            J = mjx.jac(self.mjx_model, d, d.xpos[b], b)[0].T
            out.append(J @ v)
        return out


def dynamics(model, dt, x, u, t, parameter=None):
    """parameter = [ground z left, ground z right, yaw disturbance moment]."""
    dist = None if parameter is None else parameter[2:3]
    return model.step(x, u, dt, dist)[0]


def equality(model, dt, T_height, x, u, t, parameter):
    """6 rows, 3 per wheel. Contact (c = 1): rolling after the step, J_w v+ + height correction = 0;
    swing (c = 0): f_i = 0 (scaled). Both are 3 rows, so the number of rows and the rank of the
    input Jacobian stay the same when the schedule changes (D-40)."""
    c, zg, dist = schedule_at(parameter, t)
    x_next, Jl, Jr, pts = model.step(x, u, dt, dist)
    v_next = x_next[NQ:]
    corr_l = jnp.array([0.0, 0.0, (pts[0][2] - zg[0]) / T_height])
    corr_r = jnp.array([0.0, 0.0, (pts[1][2] - zg[1]) / T_height])
    roll_l, roll_r = Jl @ v_next + corr_l, Jr @ v_next + corr_r
    sw_l, sw_r = FORCE_SCALE * u[NJ:NJ + 3], FORCE_SCALE * u[NJ + 3:NJ + 6]
    return jnp.concatenate([jnp.where(c[0] > 0.5, roll_l, sw_l), jnp.where(c[1] > 0.5, roll_r, sw_r)])


def inequality(model, mu, fz_min, fz_max, tau_max, q_lo, q_hi, x, u, t, parameter, term=None):
    """g(x, u) <= 0, 40 rows (44 with the terminal stability constraint). Friction pyramid in each
    wheel's rolling / axle directions. term = (N, eps) adds the capture-point stability constraint."""
    d = model._data(x[:NQ], x[NQ:])
    _, axles = model.contact_points(d)
    c, _, _ = schedule_at(parameter, t)
    rows = []
    fs = (u[NJ:NJ + 3], u[NJ + 3:NJ + 6])
    for i, (f, a) in enumerate(zip(fs, axles)):
        n = jnp.array([a[0], a[1], 0.0])
        n = n / jnp.sqrt(jnp.dot(n, n) + 1e-12)              # horizontal axle direction
        tdir = jnp.array([-n[1], n[0], 0.0])                  # horizontal rolling direction
        ft, fn = jnp.dot(f, tdir), jnp.dot(f, n)
        cone = jnp.array([ft - mu * f[2], -ft - mu * f[2], fn - mu * f[2], -fn - mu * f[2]])
        # Swing wheel (f = 0 by the equality): the row is made inactive (-1), as the joint limits at
        # t = 0, instead of leaving it at 0 <= 0 on the boundary of the barrier (D-40).
        rows.append(jnp.where(c[i] > 0.5, cone, -jnp.ones(4)))
    fl, fr = fs
    fz = jnp.array([fz_min - fl[2], fz_min - fr[2], fl[2] - fz_max, fr[2] - fz_max])
    rows.append(jnp.where(jnp.concatenate([c, c]) > 0.5, fz, -jnp.ones(4)))
    tau = u[:NJ]
    rows.append(tau - tau_max)
    rows.append(-tau - tau_max)
    qj = x[7:7 + NJ][jnp.array(LEG_JOINTS)]
    lim = jnp.concatenate([qj - q_hi, q_lo - qj])
    rows.append(jnp.where(t == 0, -jnp.ones_like(lim), lim))  # x_0 is fixed: no constraint on it
    if term is not None:
        rows.append(terminal_stability_rows(model, term[0], term[1], x, t, parameter, d,
                                            term[2] if len(term) > 2 else None))
    return jnp.concatenate(rows)


def terminal_stability_rows(model, N, eps, x, t, parameter, d, lateral=None):
    """Capture-point stability constraint of the whole-body MPC (D-78), 4 rows, the analogue of the
    reduced MPC's D-13. With e = p_com - c (CoM relative to the support point c, the midpoint of the
    wheels' contact points) the linear inverted pendulum obeys e'' = omega0^2 e - c''. If the support point
    keeps a constant acceleration a after the horizon (anticipative tail: the reference's last
    acceleration), the only bounded solution satisfies e + e'/omega0 = a / omega0^2, the stability
    condition of [scianca2020mpc]. Imposed as |e + e'/omega0 - a/omega0^2|_inf <= eps on the state of the
    last stage, x_{N-1}: a state-only row, which the last input cannot satisfy by itself (D-13).
    Active only when the gate is 1 (rolling: both wheels on the ground at every stage, no maneuver).

    lateral = None: the condition as above in both world directions (D-78). lateral = beta (D-109): split into the
    direction of travel and the axle direction. Along the travel each wheel touches the ground in a point, and the
    condition stays |.| <= eps. Along the axle the support is the segment between the two contact points, and the ZMP can
    be anywhere on it (different normal forces on the wheels). A state is then balanced without moving the support if
    its capture point lies on that segment (0-step capturability [koolen2012capturability]); beta < 1 keeps a margin
    towards the outer wheel [klemm2020lqr: ZMP towards the centre of the support line]. Fixing the sideways capture point
    at the midpoint (beta = 0) removes the ZMP as an input sideways: the robot then has to steer outwards first to lean
    into a curve, as a bicycle [astrom2005bicycle], and the plan prefers not to turn (D-108, D-109)."""
    pterm = parameter[-TERM_P:]
    gate, a_tail, w0 = pterm[0], pterm[1:3], pterm[3]
    pcom, vcom, _ = model.com(x)
    pts, _ = model.contact_points(d)
    vw = model.wheel_centre_velocity(d, x[NQ:])
    c_sup = 0.5 * (pts[0] + pts[1])
    vc_sup = 0.5 * (vw[0] + vw[1])
    h = (pcom[:2] - c_sup[:2]) + (vcom[:2] - vc_sup[:2]) / w0 - a_tail / w0 ** 2
    if lateral is None:
        rows = jnp.concatenate([h - eps, -h - eps])
    else:
        axle = pts[0][:2] - pts[1][:2]
        half = 0.5 * jnp.sqrt(jnp.dot(axle, axle) + 1e-12)
        u_lat = axle / (2.0 * half)
        h_lat = jnp.dot(h, u_lat)
        h_fwd = jnp.dot(h, jnp.array([-u_lat[1], u_lat[0]]))
        b = lateral * half
        rows = jnp.stack([h_fwd - eps, h_lat - b, -h_fwd - eps, -h_lat - b])
    return jnp.where((t == N - 1) & (gate > 0.5), rows, -jnp.ones(4))


N_EQ, N_INEQ = 6, 40
N_INEQ_TERM = 4


def _yaw(quat):
    w, x, y, z = quat
    return jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def residual(model, N, q_nom, omega0, W, reference, x, u, t, lqr=None):
    """Weighted residual r, cost 0.5 r'r. W: vector of sqrt-weights in WB_WEIGHT_KEYS order.
    reference[t] = [com_z_ref, vcom_ref (3), theta_ref, omega_ref, base z-axis x, y (0, 0 = level; D-57)]
    + the stepping block of N_REF (D-40); a reference of only 8 columns means both wheels in contact."""
    ref = reference[t]
    if ref.shape[0] < N_REF:
        ref = jnp.concatenate([ref, jnp.zeros(N_REF - ref.shape[0]).at[0:2].set(1.0)])
    # Pendulum frequency of the terminal capture point: from the reference (column 25, D-69); a
    # non-positive entry falls back to the constant omega0 argument (the former sqrt(g / 0.4)).
    w0 = jnp.where(ref[25] > 0.0, ref[25], omega0)
    c = ref[8:10]
    both = c[0] * c[1]                       # double support
    g_com = ref[10]
    step_mode = ref[19]                      # 1 for the whole step sequence, pauses included (D-42)
    nominal = both * (1.0 - g_com) * (1.0 - step_mode)   # rolling: the posture terms of D-33 apply
    pcom, vcom, d = model.com(x)
    q, v = x[:NQ], x[NQ:]
    quat = q[3:7]
    R = mjx_math.quat_to_mat(quat)
    omega_world = R @ v[3:6]
    qj = q[7:]
    dqj = v[6:]
    sw = W
    yaw_err = jnp.arctan2(jnp.sin(_yaw(quat) - ref[4]), jnp.cos(_yaw(quat) - ref[4]))
    r_state = jnp.concatenate([
        sw[0] * jnp.array([pcom[2] - ref[0]]),
        sw[1] * jnp.array([vcom[2] - ref[3]]),
        sw[2] * (vcom[:2] - ref[1:3]),
        sw[3] * jnp.array([omega_world[2] - ref[5]]),
        sw[4] * jnp.array([yaw_err]),
        sw[5] * (R[0:2, 2] - ref[6:8]),
        sw[6] * v[3:5],
        # Hip roll to nominal and left-right symmetry: only while rolling. A weight shift needs the
        # stance hip roll far from nominal and a step is asymmetric (D-40).
        nominal * sw[7] * (qj[jnp.array([0, 4])] - q_nom[jnp.array([0, 4])] - ref[22]),
        sw[8] * (qj[jnp.array([1, 2, 5, 6])] - q_nom[jnp.array([1, 2, 5, 6])]),
        nominal * sw[9] * (qj[jnp.array([1, 2])] - qj[jnp.array([5, 6])] - ref[23:25]),
        sw[10] * dqj[jnp.array(LEG_JOINTS)],
    ])
    # Force reference: the weight shared by the wheels in contact (D-40); m g / 2 each when rolling.
    share = c / jnp.maximum(c[0] + c[1], 1.0)
    fz = model.mass * 9.81
    f_ref = jnp.array([0.0, 0.0, fz * share[0], 0.0, 0.0, fz * share[1]])
    # Internal (squeezing) lateral force between the wheels, along the base's lateral axis: it
    # does not move the CoM, so without a cost it is free and the plan holds the legs with ground
    # friction instead of hip torque; MuJoCo's (and the real) contact creeps under a sustained
    # side load and the track drifts (D-33).
    lat = R[:, 1]
    f_int = 0.5 * jnp.dot(u[NJ:NJ + 3] - u[NJ + 3:NJ + 6], lat)
    r_u = jnp.concatenate([sw[11] * u[:NJ], sw[12] * (u[NJ:] - f_ref), both * sw[13] * jnp.array([f_int])])
    # Stepping terms (D-40): CoM xy to its target (gated by g_com), swing wheel centre to its
    # trajectory (gated by 1 - c_i).
    pts, _ = model.contact_points(d)
    centres = [d.xpos[b] for b in model.wheel_ids]
    r_step = jnp.concatenate([
        g_com * sw[15] * (pcom[:2] - ref[11:13]),
        (1.0 - c[0]) * sw[16] * (centres[0] - ref[13:16]),
        (1.0 - c[1]) * sw[16] * (centres[1] - ref[16:19]),
        ref[20] * sw[17] * (centres[0][:2] - ref[13:15]),
        ref[21] * sw[17] * (centres[1][:2] - ref[16:18]),
    ])
    # Terminal: capture point of the CoM relative to the support point (linear DCM with the
    # contacts' velocity), as the reduced MPC's terminal condition (D-13). See D-33. The support
    # point is the midpoint of the wheels in contact (D-40), or the CoM target during a weight shift.
    vw = model.wheel_centre_velocity(d, v)
    wsum = jnp.maximum(c[0] + c[1], 1e-6)
    c_sup = (c[0] * pts[0] + c[1] * pts[1]) / wsum
    vc_sup = (c[0] * vw[0] + c[1] * vw[1]) / wsum
    # During a step the CoM target replaces the support point only sideways, where the wheels cannot move;
    # fore-aft the wheels roll, so the condition stays relative to them (else they lurch at lift-off, D-59).
    side = R[:2, 1] / jnp.sqrt(jnp.dot(R[:2, 1], R[:2, 1]) + 1e-12)
    anchor = c_sup[:2] + g_com * side * jnp.dot(side, ref[11:13] - c_sup[:2])
    dcm = (pcom[:2] - anchor) + (vcom[:2] - vc_sup[:2]) / w0      # w0: see D-69
    r_stage = jnp.concatenate([r_state, r_u, r_step, jnp.zeros(2)])
    any_c = jnp.minimum(c[0] + c[1], 1.0)     # flight (D-59): no support point, no terminal condition
    r_term = jnp.concatenate([r_state, jnp.zeros(NU + 1), r_step, any_c * sw[14] * dcm])
    if lqr is not None:
        # LQR terminal cost while rolling (D-79): 1/2 e' P e, e = error coordinates relative to the steady state
        # of the terminal reference (tita_wb_lqr), P = L' L from the DARE of the linearised model with this
        # cost's own weights. Maneuvers (contact schedule, CoM target, step mode) keep the terminal above.
        import mpx.utils.tita_wb_lqr as wb_lqr
        e = wb_lqr.coords(x, wb_lqr.terminal_steady_state(lqr, x, ref))
        r_lqr = jnp.zeros_like(r_term).at[:wb_lqr.NE].set(lqr["L"] @ e)
        r_term = jnp.where(nominal > 0.5, r_lqr, r_term)
    r = jnp.where(t == N, r_term, r_stage)
    air = getattr(model, "air_wheel_tau", None)
    if air is not None:
        # Wheel torque while that wheel alone is in the air (D-102): w_tau is too small to keep the plan from using
        # the lifted wheel as a reaction wheel, and its kick at lift-off pitches the base. Jumps are not affected.
        gate = jnp.array([(1.0 - c[0]) * c[1], (1.0 - c[1]) * c[0]])
        r = jnp.concatenate([r, jnp.sqrt(jnp.asarray(air)) * gate * u[jnp.array(WHEEL_JOINTS)]])
    stag = getattr(model, "stagger", None)
    if stag is not None:
        # Fore-aft offset between the wheels (D-102): the posture terms are off during a step sequence, and after the
        # level-up the wheels rolled apart, one back over the edge.
        f = R[:2, 0] / jnp.sqrt(jnp.dot(R[:2, 0], R[:2, 0]) + 1e-12)
        r = jnp.concatenate([r, jnp.sqrt(stag) * both * ref[26] * jnp.array([jnp.dot(centres[0][:2] - centres[1][:2], f)])])
    soft = getattr(model, "dq_soft", None)
    if soft is None:
        return r
    # Leg-joint speed above soft[0], only at stages with a wheel in the air (D-98, D-99): with both wheels on the
    # ground the plan is the one without it (there it made the stand-up fail). A penalty and not 12 more inequality
    # rows: those upset the solver (D-98).
    over = (1.0 - both) * jnp.maximum(jnp.abs(dqj[jnp.array(LEG_JOINTS)]) - soft[0], 0.0)
    return jnp.concatenate([r, jnp.sqrt(soft[1]) * over])


def cost(model, N, q_nom, omega0, W, reference, x, u, t, lqr=None):
    r = residual(model, N, q_nom, omega0, W, reference, x, u, t, lqr)
    return 0.5 * jnp.dot(r, r)


def hessian_gn(model, N, q_nom, omega0, W, reference, x, u, t, lqr=None):
    res = lambda x_, u_: residual(model, N, q_nom, omega0, W, reference, x_, u_, t, lqr)
    Jx = jax.jacfwd(res, 0)(x, u)
    Ju = jax.jacfwd(res, 1)(x, u)
    return Jx.T @ Jx, Ju.T @ Ju, Jx.T @ Ju
