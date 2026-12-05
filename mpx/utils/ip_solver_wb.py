"""Real-time version of the interior-point RTI step of the whole-body MPC (same problem, same step as
mpx/utils/ip_solver.py with acceptance="rti"). See D-56 in docs/DECISIONS.md (thesis repo).

What is different is only how the numbers are computed:
  * dynamics and rolling-contact derivatives: one differentiation of the inverse dynamics per stage,
    d(vdot) = M^-1 d(J'f + S'tau - ID(q, v, vdot)) with vdot held fixed, instead of differentiating
    the forward dynamics (CRB + linear solve) and the equality separately;
  * cost gradient from the Gauss-Newton residual Jacobian (J'r), not a separate differentiation;
  * one constrained Riccati factorisation shared by the predictor and the corrector, serial in time.
"""
import jax
import jax.numpy as jnp
from jax import lax, vmap
from jax.scipy.linalg import cho_factor, cho_solve
from mujoco import mjx
from mujoco.mjx._src import math as mjx_math

import mpx.utils.tita_wb as wb

NQ, NV, NJ, NX, NU = wb.NQ, wb.NV, wb.NJ, wb.NX, wb.NU


def stage_dynamics(model, dt, T_height, x, u, t, parameter):
    """(x+, h) and their Jacobians [A, B], [hx, hu] for one stage (same values as tita_wb)."""
    m = model.mjx_model
    q, v = x[:NQ], x[NQ:]
    c, zg, _ = wb.schedule_at(parameter, t)          # contact flags and ground heights of the stage (D-40)
    tau = jnp.zeros(NV).at[6:].set(u[:NJ]).at[5].add(parameter[2])
    fl, fr = u[NJ:NJ + 3], u[NJ + 3:]

    d = mjx.crb(m, model._data(q, v))
    d = mjx.rne(m, mjx.com_vel(m, d))
    M = mjx.full_m(m, d) if hasattr(mjx, "full_m") else d.qM
    pts, _ = model.contact_points(d)
    Jl, Jr = model.contact_jacobians(d, pts)
    cM = cho_factor(M)
    vdot = cho_solve(cM, tau + Jl.T @ fl + Jr.T @ fr - d.qfrc_bias)
    vn = v + dt * vdot

    # q-derivatives (attitude and joints; the base position only shifts the contact heights)
    def of_q(qa):
        dq = model._data(jnp.concatenate([q[:3], qa]), v)
        p, _ = model.contact_points(dq)
        Jl_, Jr_ = model.contact_jacobians(dq, p)
        dq = mjx.rne(m, mjx.com_vel(m, dq.replace(qacc=vdot)), flg_acc=True)
        return jnp.concatenate([Jl_.T @ fl + Jr_.T @ fr - dq.qfrc_bias,
                                Jl_ @ vn, Jr_ @ vn, jnp.stack([p[0][2], p[1][2]])])

    def of_v(v_):                              # positions fixed: only the velocity terms of the bias
        return -mjx.rne(m, mjx.com_vel(m, d.replace(qvel=v_))).qfrc_bias

    Dq = jax.jacfwd(of_q)(q[3:])               # (14 + 6 + 2, 12)
    Dv = jax.jacfwd(of_v)(v)                   # (14, 14)
    rhs_u = jnp.concatenate([jnp.eye(NV)[:, 6:], Jl.T, Jr.T], axis=1)
    sol = cho_solve(cM, jnp.concatenate([Dq[:NV], Dv, rhs_u], axis=1))
    dvn = dt * sol                             # d v+ / d (qa, v, u)
    dvn = dvn.at[:, 12:12 + NV].add(jnp.eye(NV))
    dvn_x = jnp.concatenate([jnp.zeros((NV, 3)), dvn[:, :12 + NV]], axis=1)      # (14, 29)
    dvn_u = dvn[:, 12 + NV:]

    def quat_next(quat, w):
        out = mjx_math.quat_integrate(quat, w, dt)
        return out / jnp.linalg.norm(out)
    Qq, Qw = jax.jacfwd(quat_next, (0, 1))(q[3:7], vn[3:6])

    def stack(dv, dpos, dquat, dqj):
        return jnp.concatenate([dpos + dt * dv[:3], dquat + Qw @ dv[3:6], dqj + dt * dv[6:], dv])
    I = jnp.eye(NX)
    A = stack(dvn_x, I[:3], Qq @ I[3:7], I[7:NQ])
    B = stack(dvn_u, jnp.zeros((3, NU)), jnp.zeros((4, NU)), jnp.zeros((NJ, NU)))
    xn = jnp.concatenate([q[:3] + dt * vn[:3], quat_next(q[3:7], vn[3:6]), q[7:] + dt * vn[6:], vn])

    J = jnp.concatenate([Jl, Jr])
    corr = jnp.array([0.0, 0.0, pts[0][2] - zg[0], 0.0, 0.0, pts[1][2] - zg[1]]) / T_height
    h = J @ vn + corr
    dz = jnp.zeros((2, NX)).at[:, 2].set(1.0).at[:, 3:NQ].set(Dq[20:])
    hx = J @ dvn_x
    hx = hx.at[:, 3:NQ].add(Dq[NV:20]).at[jnp.array([2, 5])].add(dz / T_height)
    # Swing wheel: f_i = 0 instead of rolling (tita_wb.equality)
    on = jnp.repeat(c, 3) > 0.5
    F = wb.FORCE_SCALE * jnp.eye(NU)[NJ:]
    h = jnp.where(on, h, wb.FORCE_SCALE * u[NJ:])
    hx = jnp.where(on[:, None], hx, 0.0)
    return xn, h, A, B, hx, jnp.where(on[:, None], J @ dvn_u, F)


def riccati_factor(Q, R, M, A, B, hx, hu):
    """Backward matrix pass of the equality-constrained LQR (primal_tvlqr.constrained_lqr_step)."""
    sym = lambda S: 0.5 * (S + S.T)

    def step(P, e):
        Q, R, M, A, B, hx, hu = e
        BtP = B.T @ P
        H = BtP @ A + M.T
        G = sym(R + BtP @ B)
        cG = cho_factor(G)
        sol = cho_solve(cG, jnp.concatenate([-H, hu.T], axis=1))
        Ku, psi = sol[:, :NX], sol[:, NX:]
        cS = cho_factor(sym(hu @ psi))
        Keq = cho_solve(cS, hx + hu @ Ku)
        K = Ku - psi @ Keq
        GK = G @ K
        Pn = sym(Q + A.T @ P @ A + K.T @ GK + K.T @ H + H.T @ K)
        return Pn, (P, K, Keq, GK, H, cG[0], psi, cS[0])
    return lax.scan(step, Q[-1], (Q[:-1], R, M, A, B, hx, hu), reverse=True)[1]


def riccati_solve(fac, Q, q, r, M, A, B, c, hx, hu, h, dx0):
    """Vector passes for one right-hand side; returns dX, dU, dV, dVeq."""
    def back(p, e):
        (P, K, Keq, GK, H, cG, psi, cS), q, r, A, B, c, hu, h = e
        s = p + P @ c
        g = B.T @ s + r
        ku = -cho_solve((cG, False), g)
        keq = cho_solve((cS, False), h + hu @ ku)
        k = ku - psi @ keq
        return q + A.T @ s + GK.T @ k + K.T @ g + H.T @ k, (k, keq)
    _, (k, keq) = lax.scan(back, q[-1], (fac, q[:-1], r, A, B, c, hu, h), reverse=True)

    def fwd(dx, e):
        K, Keq, k, keq, A, B, c = e
        du = K @ dx + k
        return A @ dx + B @ du + c, (dx, du, Keq @ dx + keq)
    dxN, (dX, dU, dVeq) = lax.scan(fwd, dx0, (fac[1], fac[2], k, keq, A, B, c))
    dX = jnp.concatenate([dX, dxN[None]])

    def dual(v, e):
        Q, q, M, A, hx, dx, du, deq = e
        return A.T @ v + Q @ dx + M @ du + q + hx.T @ deq, v
    v0, dV = lax.scan(dual, Q[-1] @ dxN + q[-1], (Q[:-1], q[:-1], M, A, hx, dX[:-1], dU, dVeq), reverse=True)
    return dX, dU, jnp.concatenate([v0[None], dV]), dVeq


def ip_rti_step(stage, residual, inequality, reference, parameter, W, x0, X, U, V, Veq, Vineq, slack,
                regularization, multiplier_regularization=1e-8):
    """One interior-point RTI iteration. stage(x, u, t, p) -> (x+, h, A, B, hx, hu)."""
    N = U.shape[0]
    T = jnp.arange(N)
    slack, vineq = jnp.maximum(slack, 1e-8), jnp.maximum(Vineq, 1e-8)
    xn, h, A, B, hx, hu = vmap(lambda x, u, t: stage(x, u, t, parameter))(X[:-1], U, T)
    c = xn - X[1:]

    ineq = lambda x, u, t: inequality(x, u, t, parameter)
    g = vmap(ineq)(X[:-1], U, T)
    gx, gu = vmap(jax.jacfwd(ineq, (0, 1)))(X[:-1], U, T)

    Up = jnp.concatenate([U, jnp.zeros((1, NU))])
    Tp = jnp.arange(N + 1)
    res = lambda x, u, t: residual(W, reference, x, u, t)
    e = vmap(res)(X, Up, Tp)
    Ex, Eu = vmap(jax.jacfwd(res, (0, 1)))(X, Up, Tp)
    Q = jnp.einsum("tki,tkj->tij", Ex, Ex)
    R = jnp.einsum("tki,tkj->tij", Eu, Eu)[:-1]
    M = jnp.einsum("tki,tkj->tij", Ex, Eu)[:-1]
    q = jnp.einsum("tki,tk->ti", Ex, e) - V
    q = q.at[:-1].add(jnp.einsum("tji,tj->ti", A, V[1:]) + jnp.einsum("tpi,tp->ti", hx, Veq))
    r = jnp.einsum("tki,tk->ti", Eu, e)[:-1] + jnp.einsum("tji,tj->ti", B, V[1:]) \
        + jnp.einsum("tpi,tp->ti", hu, Veq)

    t_rho = slack + multiplier_regularization * vineq
    D = vineq / t_rho
    Dgx, Dgu = D[..., None] * gx, D[..., None] * gu
    Q = Q.at[:-1].add(jnp.einsum("tpi,tpj->tij", gx, Dgx)) + regularization * jnp.eye(NX)
    R = R + jnp.einsum("tpi,tpj->tij", gu, Dgu) + regularization * jnp.eye(NU)
    M = M + jnp.einsum("tpi,tpj->tij", gx, Dgu)
    fac = riccati_factor(Q, R, M, A, B, hx, hu)

    def direction(mu, corrector):
        lin = D * g + (mu - corrector) / t_rho
        q_ = q.at[:-1].add(jnp.einsum("tpi,tp->ti", gx, lin))
        r_ = r + jnp.einsum("tpi,tp->ti", gu, lin)
        dX, dU, dV, dVeq = riccati_solve(fac, Q, q_, r_, M, A, B, c, hx, hu, h, x0 - X[0])
        dg = jnp.einsum("tpi,ti->tp", gx, dX[:-1]) + jnp.einsum("tpi,ti->tp", gu, dU)
        prim = g + slack
        dVi = (-(vineq * slack - mu + corrector) + vineq * (prim + dg)) / t_rho
        return dX, dU, dV, dVeq, dVi, -prim - dg + multiplier_regularization * dVi

    def to_boundary(value, step, tau=0.995):
        return jnp.minimum(1.0, jnp.min(jnp.where(step < 0.0, -tau * value / step, jnp.inf)))

    aff = direction(0.0, jnp.zeros_like(slack))
    s_aff = slack + to_boundary(slack, aff[5]) * aff[5]
    v_aff = vineq + to_boundary(vineq, aff[4]) * aff[4]
    comp = jnp.sum(vineq * slack)
    mu = jnp.clip(jnp.sum(v_aff * s_aff) / jnp.maximum(comp, 1e-12), 0.0, 1.0) ** 3 * comp / slack.size
    use = jnp.sum(jnp.abs(v_aff * s_aff - mu)) < jnp.sum(jnp.abs(vineq * slack - mu))
    dX, dU, dV, dVeq, dVi, ds = direction(mu, jnp.where(use, aff[4] * aff[5], 0.0))

    a, av = to_boundary(slack, ds), to_boundary(vineq, dVi)
    new = (X + a * dX, U + a * dU, V + a * dV, Veq + a * dVeq, vineq + av * dVi, slack + a * ds)
    ok = jnp.all(jnp.array([jnp.all(jnp.isfinite(z)) for z in new]))
    old = (X, U, V, Veq, vineq, slack)
    new = tuple(jnp.where(ok, n, o) for n, o in zip(new, old))
    reg = jnp.clip(regularization * jnp.where(ok, 0.75, 1.25), 1e-6, 1e1)
    return (*new, reg, mu, jnp.where(ok, a, 0.0), ok)
