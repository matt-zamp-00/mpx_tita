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
)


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
    """Rolling contact after the step (6 rows). parameter[0:2] = ground height under each wheel."""
    x_next, Jl, Jr, pts = model.step(x, u, dt, parameter[2:3])
    v_next = x_next[NQ:]
    zg = parameter[0:2]
    corr_l = jnp.array([0.0, 0.0, (pts[0][2] - zg[0]) / T_height])
    corr_r = jnp.array([0.0, 0.0, (pts[1][2] - zg[1]) / T_height])
    return jnp.concatenate([Jl @ v_next + corr_l, Jr @ v_next + corr_r])


def inequality(model, mu, fz_min, fz_max, tau_max, q_lo, q_hi, x, u, t, parameter):
    """g(x, u) <= 0, 40 rows. Friction pyramid in each wheel's rolling / axle directions."""
    d = model._data(x[:NQ], x[NQ:])
    _, axles = model.contact_points(d)
    rows = []
    fs = (u[NJ:NJ + 3], u[NJ + 3:NJ + 6])
    for f, a in zip(fs, axles):
        n = jnp.array([a[0], a[1], 0.0])
        n = n / jnp.sqrt(jnp.dot(n, n) + 1e-12)              # horizontal axle direction
        tdir = jnp.array([-n[1], n[0], 0.0])                  # horizontal rolling direction
        ft, fn = jnp.dot(f, tdir), jnp.dot(f, n)
        rows.append(jnp.array([ft - mu * f[2], -ft - mu * f[2], fn - mu * f[2], -fn - mu * f[2]]))
    fl, fr = fs
    rows.append(jnp.array([fz_min - fl[2], fz_min - fr[2], fl[2] - fz_max, fr[2] - fz_max]))
    tau = u[:NJ]
    rows.append(tau - tau_max)
    rows.append(-tau - tau_max)
    qj = x[7:7 + NJ][jnp.array(LEG_JOINTS)]
    lim = jnp.concatenate([qj - q_hi, q_lo - qj])
    rows.append(jnp.where(t == 0, -jnp.ones_like(lim), lim))  # x_0 is fixed: no constraint on it
    return jnp.concatenate(rows)


N_EQ, N_INEQ = 6, 40


def _yaw(quat):
    w, x, y, z = quat
    return jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def residual(model, N, q_nom, omega0, W, reference, x, u, t):
    """Weighted residual r, cost 0.5 r'r. W: vector of sqrt-weights in WB_WEIGHT_KEYS order.
    reference[t] = [com_z_ref, vcom_ref (3), theta_ref, omega_ref, c_mid_x, c_mid_y]."""
    ref = reference[t]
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
        sw[5] * R[0:2, 2],
        sw[6] * v[3:5],
        sw[7] * (qj[jnp.array([0, 4])] - q_nom[jnp.array([0, 4])]),
        sw[8] * (qj[jnp.array([1, 2, 5, 6])] - q_nom[jnp.array([1, 2, 5, 6])]),
        sw[9] * (qj[jnp.array([1, 2])] - qj[jnp.array([5, 6])]),
        sw[10] * dqj[jnp.array(LEG_JOINTS)],
    ])
    fz0 = model.mass * 9.81 / 2.0
    f_ref = jnp.array([0.0, 0.0, fz0, 0.0, 0.0, fz0])
    # Internal (squeezing) lateral force between the wheels, along the base's lateral axis: it
    # does not move the CoM, so without a cost it is free and the plan holds the legs with ground
    # friction instead of hip torque; MuJoCo's (and the real) contact creeps under a sustained
    # side load and the track drifts (D-33).
    lat = R[:, 1]
    f_int = 0.5 * jnp.dot(u[NJ:NJ + 3] - u[NJ + 3:NJ + 6], lat)
    r_u = jnp.concatenate([sw[11] * u[:NJ], sw[12] * (u[NJ:] - f_ref), sw[13] * jnp.array([f_int])])
    # Terminal: capture point of the CoM relative to the wheel-contact midpoint (linear DCM with
    # the contacts' velocity), as the reduced MPC's terminal condition (D-13). See D-33.
    pts, _ = model.contact_points(d)
    c_mid = 0.5 * (pts[0] + pts[1])
    vw = model.wheel_centre_velocity(d, v)
    vc_mid = 0.5 * (vw[0] + vw[1])
    dcm = (pcom[:2] - c_mid[:2]) + (vcom[:2] - vc_mid[:2]) / omega0
    r_stage = jnp.concatenate([r_state, r_u, jnp.zeros(2)])
    r_term = jnp.concatenate([r_state, jnp.zeros(NU + 1), sw[14] * dcm])
    return jnp.where(t == N, r_term, r_stage)


def cost(model, N, q_nom, omega0, W, reference, x, u, t):
    r = residual(model, N, q_nom, omega0, W, reference, x, u, t)
    return 0.5 * jnp.dot(r, r)


def hessian_gn(model, N, q_nom, omega0, W, reference, x, u, t):
    res = lambda x_, u_: residual(model, N, q_nom, omega0, W, reference, x_, u_, t)
    Jx = jax.jacfwd(res, 0)(x, u)
    Ju = jax.jacfwd(res, 1)(x, u)
    return Jx.T @ Jx, Ju.T @ Ju, Jx.T @ Ju
