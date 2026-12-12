"""LQR terminal ingredients of the whole-body MPC (D-79): quasi-infinite-horizon terminal cost.

The whole-body MPC (tita_wb) is linearised about a steady state of rolling (standing or constant speed), the
rolling equality is eliminated, and the discrete algebraic Riccati equation (DARE) is solved with the stage
cost's own Gauss-Newton weights. V_f(x) = 1/2 e' P e is then the cost-to-go of the LQR on the linear model:
the terminal cost of [chen1998quasi] / [rawlings2017mpc] (Sec. 2.5), the "terminal ingredients" of
[mayne2000constrained]. See D-79 in docs/DECISIONS.md.

Error coordinates e (20), relative to a steady state x* (base level, legs at the reference height, CoM over
the wheels):
    [0]      base height z - z*
    [1:3]    base z-axis x, y components in the heading frame (~ pitch, -roll)
    [3]      hip roll, common part (hr_l + hr_r) / sqrt 2 - its x* value
    [4:8]    hip pitch, knee of each leg - q*
    [8:11]   base linear velocity in the heading frame - v*
    [11:14]  base angular velocity (base frame) - w*
    [14:20]  leg joint rates
Left out: base x, y, yaw and the wheel angles (the dynamics do not depend on them and the cost does not
penalise them: w_theta = 0); the wheel rates (fixed by the rolling equality from the other velocities); and the
differential hip roll (hr_r - hr_l) / sqrt 2, which sets the wheel track: with no side slip the track cannot be
changed standing and hardly while rolling, so every track is a steady state (a family of equilibria, not an
isolated one) and the DARE has no bounded solution in that direction (first try: eig P 1e13, D-79). It is taken
from the current state, like the yaw.
"""
import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg
from mujoco.mjx._src import math as mjx_math

import mpx.utils.tita_wb as wb

NE = 20
S2 = float(np.sqrt(0.5))
LEGS = jnp.array(wb.LEG_JOINTS)
WHEELS = jnp.array(wb.WHEEL_JOINTS)


def _rz(psi):
    c, s = jnp.cos(psi), jnp.sin(psi)
    return jnp.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _tilt_quat(a, b, psi):
    """Quaternion of the base with heading psi and z axis [a, b, sqrt(1 - a^2 - b^2)] in the heading frame
    (the minimal rotation from the vertical, then the heading)."""
    z = jnp.array([a, b, jnp.sqrt(jnp.maximum(1.0 - a * a - b * b, 1e-9))])
    axis = jnp.cross(jnp.array([0.0, 0.0, 1.0]), z)
    s = jnp.linalg.norm(axis)
    ang = jnp.arctan2(s, z[2])
    axis = jnp.where(s > 1e-12, axis / jnp.maximum(s, 1e-12), jnp.array([1.0, 0.0, 0.0]))
    q_tilt = jnp.concatenate([jnp.array([jnp.cos(ang / 2)]), jnp.sin(ang / 2) * axis])
    q_yaw = jnp.array([jnp.cos(psi / 2), 0.0, 0.0, jnp.sin(psi / 2)])
    return mjx_math.quat_mul(q_yaw, q_tilt)


def coords(x, xs):
    """e(x; x*) (21,). Both states are full whole-body states (29,)."""
    q, v = x[:wb.NQ], x[wb.NQ:]
    R = mjx_math.quat_to_mat(q[3:7])
    Rh = _rz(wb._yaw(q[3:7]))
    qs, vs = xs[:wb.NQ], xs[wb.NQ:]
    Rs = mjx_math.quat_to_mat(qs[3:7])
    Rhs = _rz(wb._yaw(qs[3:7]))
    tilt = (Rh.T @ R[:, 2])[:2] - (Rhs.T @ Rs[:, 2])[:2]
    vh = Rh.T @ v[0:3] - Rhs.T @ vs[0:3]
    dl = q[7:][LEGS] - qs[7:][LEGS]          # hr_l, hp_l, kn_l, hr_r, hp_r, kn_r
    legs = jnp.concatenate([S2 * (dl[0:1] + dl[3:4]), dl[1:3], dl[4:6]])
    return jnp.concatenate([q[2:3] - qs[2:3], tilt, legs, vh, v[3:6] - vs[3:6], v[6:][LEGS] - vs[6:][LEGS]])


def retract(model, e, xs):
    """x* (+) e: the full state with coordinates e relative to x*; base x, y, yaw and the wheel angles of x*;
    wheel rates that make the wheels roll without slipping (least squares on the contact velocities)."""
    qs, vs = xs[:wb.NQ], xs[wb.NQ:]
    Rs = mjx_math.quat_to_mat(qs[3:7])
    psi = wb._yaw(qs[3:7])
    Rh = _rz(psi)
    ts = (Rh.T @ Rs[:, 2])[:2]
    quat = _tilt_quat(ts[0] + e[1], ts[1] + e[2], psi)
    dl = jnp.concatenate([S2 * e[3:4], e[4:6], S2 * e[3:4], e[6:8]])
    qj = qs[7:].at[LEGS].add(dl)
    q = jnp.concatenate([qs[0:2], qs[2:3] + e[0:1], quat, qj])
    v_lin = Rh @ (Rh.T @ vs[0:3] + e[8:11])
    dq = vs[6:].at[LEGS].add(e[14:20])
    v = jnp.concatenate([v_lin, vs[3:6] + e[11:14], dq])
    return jnp.concatenate([q, _roll_wheels(model, q, v)])


def _roll_wheels(model, q, v):
    """v with the two wheel rates chosen so that the wheels' contact points have the least velocity along
    their rolling direction (exact rolling when the other velocities allow it)."""
    d = model._data(q, v)
    pts, _ = model.contact_points(d)
    J = model.contact_jacobians(d, pts)
    A = jnp.concatenate([J[0][:, 6 + WHEELS], J[1][:, 6 + WHEELS]])        # (6, 2)
    v0 = v.at[6 + WHEELS].set(0.0)
    b = -jnp.concatenate([J[0] @ v0, J[1] @ v0])
    w = jnp.linalg.lstsq(A, b)[0]
    return v0.at[6 + WHEELS].set(w)


def steady_state(model, q_nom, knee, speed=0.0, yaw_rate=0.0, zg=0.0, iters=20):
    """x* (29,) and u* (14,): base level in roll, legs at (hip pitch -knee/2, knee), base pitch chosen so that the
    CoM is over the wheels' contact midpoint, wheels on the ground (z = zg), forward speed and yaw rate given;
    u* the minimum-norm torques and forces with zero acceleration (static equilibrium for speed 0)."""
    qj = jnp.asarray(q_nom).at[jnp.array([1, 5])].set(-0.5 * knee).at[jnp.array([2, 6])].set(knee)
    pitch = 0.0
    for _ in range(iters):            # fixed point on the base pitch: CoM x over the contact midpoint x
        quat = _tilt_quat(jnp.sin(pitch), 0.0, 0.0)
        q = jnp.concatenate([jnp.zeros(3), quat, qj])
        d = model._data(q, jnp.zeros(wb.NV))
        pts, _ = model.contact_points(d)
        com = d.subtree_com[model.base_id]
        mid = 0.5 * (pts[0] + pts[1])
        h = com[2] - mid[2]
        pitch = pitch - float((com[0] - mid[0]) / h)
    q = q.at[2].set(zg - mid[2])
    v = jnp.zeros(wb.NV).at[0].set(speed).at[5].set(yaw_rate)
    v = _roll_wheels(model, q, v)
    x = jnp.concatenate([q, v])
    # Static equilibrium: S' tau + J_l' f_l + J_r' f_r = b(q, v) (zero acceleration), minimum norm about m g / 2.
    m = model.mjx_model
    import mujoco.mjx as mjx
    d = model._data(q, v)
    d = mjx.crb(m, d)
    d = mjx.com_vel(m, d)
    d = mjx.rne(m, d)
    pts, _ = model.contact_points(d)
    Jl, Jr = model.contact_jacobians(d, pts)
    G = jnp.concatenate([jnp.concatenate([jnp.zeros((6, wb.NJ)), jnp.eye(wb.NJ)]), Jl.T, Jr.T], axis=1)
    fz = model.mass * 9.81 / 2.0
    u_ref = jnp.zeros(wb.NU).at[wb.NJ + 2].set(fz).at[wb.NJ + 5].set(fz)
    du = jnp.linalg.lstsq(G, d.qfrc_bias - G @ u_ref)[0]
    return x, u_ref + du


def linearise(model, dt, T_height, residual_fn, xs, us, parameter):
    """Linear model and quadratic stage cost in (e, w): e+ = A e + B w, the input u = u* + K0 e + Z w restricted
    to the null space of the rolling equality (C_e e + C_u du = 0). Returns A, B, Q, R, S (cost 1/2 |J [e; w]|^2)."""
    f = lambda e, du: coords(wb.dynamics(model, dt, retract(model, e, xs), us + du, 0, parameter),
                             wb.dynamics(model, dt, xs, us, 0, parameter))
    g = lambda e, du: wb.equality(model, dt, T_height, retract(model, e, xs), us + du, 0, parameter)
    r = lambda e, du: residual_fn(retract(model, e, xs), us + du)
    e0, u0 = jnp.zeros(NE), jnp.zeros(wb.NU)
    Ae, Bu = jax.jacfwd(f, 0)(e0, u0), jax.jacfwd(f, 1)(e0, u0)
    Ce, Cu = jax.jacfwd(g, 0)(e0, u0), jax.jacfwd(g, 1)(e0, u0)
    Je, Ju = jax.jacfwd(r, 0)(e0, u0), jax.jacfwd(r, 1)(e0, u0)
    Ae, Bu, Ce, Cu, Je, Ju = (np.asarray(a) for a in (Ae, Bu, Ce, Cu, Je, Ju))
    K0 = -np.linalg.pinv(Cu) @ Ce
    Z = scipy.linalg.null_space(Cu)
    A, B = Ae + Bu @ K0, Bu @ Z
    Jx, Jw = Je + Ju @ K0, Ju @ Z
    return dict(A=A, B=B, Q=Jx.T @ Jx, R=Jw.T @ Jw, S=Jx.T @ Jw, K0=K0, Z=Z, Ce=Ce, Cu=Cu,
                r0=np.asarray(r(e0, u0)), eq0=np.asarray(g(e0, u0)), f0=np.asarray(f(e0, u0)))


def dare(lin, iters=20000, tol=1e-10):
    """P of the DARE and the LQR gain K (w = -K e); the closed-loop spectral radius as a check. Solved by the
    Riccati recursion iterated to convergence (value iteration of the LQR), not by scipy's Schur method, which
    loses accuracy here: the input weights (~1e-6) and state weights (~2e4) differ by ten orders (D-79)."""
    A, B, Q, R, S = lin["A"], lin["B"], lin["Q"], lin["R"], lin["S"]
    P = Q.copy()
    for k in range(iters):
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A + S.T)
        Pn = Q + A.T @ P @ A - (A.T @ P @ B + S) @ K
        Pn = 0.5 * (Pn + Pn.T)
        if np.abs(Pn - P).max() <= tol * np.abs(Pn).max():
            P = Pn
            break
        P = Pn
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A + S.T)
    rho = max(abs(np.linalg.eigvals(A - B @ K)))
    lin["dare_iters"] = k + 1
    lin["dare_residual"] = float(np.abs(Q + A.T @ P @ A - (A.T @ P @ B + S) @ K - P).max() / np.abs(P).max())
    return P, K, rho


def build_terminal(model, q_nom, W, N, dt, T_height, leg_h, leg_knee, h_lin=0.40, speed_lin=1.0, scale=1.0,
                   heights=None):
    """Terminal ingredients for the MPC (D-79): L with L' L = scale * P (P of the DARE at height h_lin and speed
    speed_lin), and tables over the reference height of the steady state's knee, base pitch and CoM height
    above the base origin, used by terminal_steady_state. Computed when the controller is built, so that P
    always matches the configured weights. speed_lin 1 m/s, not 0: standing, the contacts lock two more directions
    (common hip roll with base roll, common hip pitch with base pitch), the steady state is not isolated and the DARE
    does not converge; rolling, P converges and hardly depends on the speed (1 or 3 m/s) or the height (D-79)."""
    heights = np.linspace(0.26, 0.42, 9) if heights is None else np.asarray(heights)
    knee_of = lambda h: float(jnp.interp(h, leg_h, leg_knee))
    tab = dict(knee=[], pitch=[], off=[])
    for h in heights:
        xs, _ = steady_state(model, q_nom, knee_of(h))
        pcom, _, _ = model.com(xs)
        R = mjx_math.quat_to_mat(xs[3:7])
        tab["knee"].append(knee_of(h))
        tab["pitch"].append(float(jnp.arctan2(R[0, 2], R[2, 2])))
        tab["off"].append(float(pcom[2] - xs[2]))
    xs, us = steady_state(model, q_nom, knee_of(h_lin), speed=speed_lin)
    pcom, _, _ = model.com(xs)
    ref = jnp.zeros(wb.N_REF).at[0].set(pcom[2]).at[1].set(speed_lin).at[8:10].set(1.0)
    ref = jnp.broadcast_to(ref.at[25].set(np.sqrt(9.81 / h_lin)), (N + 1, wb.N_REF))
    res = lambda x, u: wb.residual(model, N, q_nom, float(np.sqrt(9.81 / 0.4)), W, ref, x, u, 0)
    parameter = jnp.zeros(3 + wb.TERM_P)
    lin = linearise(model, dt, T_height, res, xs, us, parameter)
    P, K, rho = dare(lin)
    L = np.linalg.cholesky(scale * P).T
    return dict(L=jnp.asarray(L), h=jnp.asarray(heights), knee=jnp.asarray(tab["knee"]),
                pitch=jnp.asarray(tab["pitch"]), off=jnp.asarray(tab["off"]), q_nom=jnp.asarray(q_nom),
                info=dict(rho=rho, rho_open=float(max(abs(np.linalg.eigvals(lin["A"])))),
                          eigP=(float(np.linalg.eigvalsh(P).min()), float(np.linalg.eigvalsh(P).max()))))


def terminal_steady_state(lqr, x, ref):
    """x* of the terminal stage from its reference row: the height h = g / omega0^2 (column 25), the CoM height
    (column 0), the CoM velocity (1:4) and the yaw rate (5); base x, y and yaw are those of x (not penalised)."""
    h = 9.81 / jnp.maximum(ref[25], 1e-3) ** 2
    knee = jnp.interp(h, lqr["h"], lqr["knee"])
    pitch = jnp.interp(h, lqr["h"], lqr["pitch"])
    off = jnp.interp(h, lqr["h"], lqr["off"])
    psi = wb._yaw(x[3:7])
    quat = _tilt_quat(jnp.sin(pitch), 0.0, psi)
    qj = lqr["q_nom"].at[jnp.array([1, 5])].set(-0.5 * knee).at[jnp.array([2, 6])].set(knee)
    # differential hip roll (wheel track) from x: not an error coordinate (see the module docstring)
    diff = 0.5 * ((x[7 + 4] - qj[4]) - (x[7 + 0] - qj[0]))
    qj = qj.at[0].add(-diff).at[4].add(diff)
    q = jnp.concatenate([x[0:2], jnp.array([ref[0] - off]), quat, qj])
    v = jnp.zeros(wb.NV).at[0:3].set(ref[1:4]).at[5].set(ref[5])
    return jnp.concatenate([q, v])
