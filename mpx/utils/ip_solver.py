"""Primal-dual interior-point SQP step for the constrained DFCIP MPC (branch `baseline`).

A copy of jax_ocp_solvers.optimizers.ip_mpc (HIPPO-style primal-dual interior point: condensed
Mehrotra predictor-corrector direction from the equality-constrained Riccati recursion), with one
change in the step acceptance. The original accepts the largest step along which the primal
infeasibility OR the complementarity residual decreases; the objective is never checked, so once
the (nearly linear) constraints are satisfied a step that increases the cost arbitrarily can be
accepted, and in real-time iteration (one step per control period) such steps accumulate.

Here the step is accepted on an exact l1 merit function of the barrier problem
    phi(z) = J(X, U) - mu * sum(log s) + nu * (||defects||_1 + ||h||_1 + ||g + s||_1),
with nu = max(nu_min, 1.1 * ||(V, Veq, Vineq)||_inf) (exact penalty: nu above the dual norm,
Nocedal & Wright, Numerical Optimization, 2nd ed., Thm 17.3 and Sec. 19.4), using the largest
step of the fraction-to-boundary grid with phi(alpha) <= phi(0)
(simple decrease). If no step decreases phi, the iterate is kept and the regularisation grows,
as in the original.

acceptance="rti" instead takes the full fraction-to-boundary step at every call (the Real-Time
Iteration scheme: Diehl, Bock, Schloeder, Findeisen, Nagy, Allgoewer, J. Process Control 2002;
Diehl, Findeisen, Allgoewer 2005; Gros, Zanon, Quirynen, Bemporad, Diehl, IJC 2020). With one
iteration per control period a line search can reject every step after a disturbance (closing
the jump of the initial state raises the tracking cost) and the controller then holds a stale
plan; RTI's contraction-based stability arguments assume the full step.
"""
import jax
import jax.numpy as np
from jax import vmap
from functools import partial

from trajax.optimizers import linearize, quadratize
from mpx.jax_ocp_solvers.jax_ocp_solvers.optimizers import (
    lagrangian, direct_dynamics_defect_helper, stage_equality_evaluator, _solve_equality_lqr,
    direct_cost_evaluator_helper,
)


def ip_mpc_merit(
    cost,
    dynamics,
    hessian_approx,
    limited_mempory,
    reference,
    parameter,
    W,
    x0,
    X_in,
    U_in,
    V_in,
    equality,
    Veq_in,
    inequality,
    Vineq_in,
    slack_in,
    regularization,
    barrier_parameter=1.0,
    multiplier_regularization=1e-8,
    num_alpha=11,
    merit_nu_min=1.0,
    acceptance="merit",
):
    """One HIPPO-style primal-dual interior-point SQP iteration.

    Inequalities use ``g(x, u) <= 0`` with positive multipliers and slacks.
    The regularized IPM system is condensed using Eq. (19) from HIPPO, then
    solved by the existing equality-constrained Riccati recursion.
    """
    horizon = U_in.shape[0]
    pad = lambda value: np.pad(value, [[0, 1], [0, 0]])
    _cost = partial(cost, W, reference)
    _dynamics = partial(dynamics, parameter=parameter)
    _equality = partial(equality, parameter=parameter)
    _inequality = partial(inequality, parameter=parameter)

    g = vmap(_inequality)(X_in[:-1], U_in, np.arange(horizon))
    inequality_linearizer = linearize(_inequality)
    gx, gu = inequality_linearizer(X_in[:-1], U_in, np.arange(horizon))
    slack = np.maximum(slack_in, 1e-8)
    vineq = np.maximum(Vineq_in, 1e-8)

    defects = direct_dynamics_defect_helper(_dynamics, x0, X_in, U_in)
    h = stage_equality_evaluator(_equality, X_in, U_in)

    if hessian_approx is None:
        Q, R_pad, M_pad = quadratize(_cost)(
            X_in, pad(U_in), np.arange(horizon + 1)
        )
    else:
        _hessian_approx = partial(hessian_approx, W, reference)
        Q, R_pad, M_pad = vmap(_hessian_approx)(
            X_in, pad(U_in), np.arange(horizon + 1)
        )
    R = R_pad[:-1]
    M = M_pad[:-1]

    dynamics_linearizer = linearize(_dynamics)
    A_pad, B_pad = dynamics_linearizer(
        X_in, pad(U_in), np.arange(horizon + 1)
    )
    A, B = A_pad[:-1], B_pad[:-1]
    equality_linearizer = linearize(_equality)
    hx_pad, hu_pad = equality_linearizer(
        X_in, pad(U_in), np.arange(horizon + 1)
    )
    hx, hu = hx_pad[:-1], hu_pad[:-1]
    lagrangian_linearizer = linearize(lagrangian(_cost, _dynamics, x0), argnums=5)
    q, r_pad = lagrangian_linearizer(
        X_in,
        pad(U_in),
        np.arange(horizon + 1),
        pad(V_in[1:]),
        V_in,
    )
    q = q.at[:-1].add(np.einsum("tpi,tp->ti", hx, Veq_in))
    r = r_pad[:-1] + np.einsum("tpi,tp->ti", hu, Veq_in)

    t_rho = slack + multiplier_regularization * vineq
    diagonal = vineq / t_rho
    Q_ip = Q.at[:-1].add(np.einsum("tpi,tp,tpj->tij", gx, diagonal, gx))
    R_ip = R + np.einsum("tpi,tp,tpj->tij", gu, diagonal, gu)
    M_ip = M + np.einsum("tpi,tp,tpj->tij", gx, diagonal, gu)

    def direction(mu, corrector):
        linear_term = diagonal * g + (mu - corrector) / t_rho
        q_ip = q.at[:-1].add(np.einsum("tpi,tp->ti", gx, linear_term))
        r_ip = r + np.einsum("tpi,tp->ti", gu, linear_term)
        dX, dU, dV, dVeq = _solve_equality_lqr(
            Q_ip,
            q_ip,
            R_ip,
            r_ip,
            M_ip,
            A,
            B,
            defects[1:],
            hx,
            hu,
            h,
            regularization,
            defects[0],
            limited_mempory,
        )
        dg = vmap(lambda a, b, dx, du: a @ dx + b @ du)(gx, gu, dX[:-1], dU)
        primal_residual = g + slack
        complementarity = vineq * slack - mu + corrector
        dVineq = (
            -complementarity + vineq * (primal_residual + dg)
        ) / t_rho
        dslack = (
            -primal_residual
            - dg
            + multiplier_regularization * dVineq
        )
        return dX, dU, dV, dVeq, dVineq, dslack

    def fraction_to_boundary(value, step, tau=0.995):
        ratios = np.where(step < 0.0, -tau * value / step, np.inf)
        return np.minimum(1.0, np.min(ratios))

    affine = direction(0.0, np.zeros_like(slack))
    alpha_affine = fraction_to_boundary(slack, affine[5])
    alpha_v_affine = fraction_to_boundary(vineq, affine[4])
    slack_affine = slack + alpha_affine * affine[5]
    vineq_affine = vineq + alpha_v_affine * affine[4]
    complementarity = np.sum(vineq * slack)
    affine_complementarity = np.sum(vineq_affine * slack_affine)
    sigma = np.clip(
        affine_complementarity / np.maximum(complementarity, 1e-12), 0.0, 1.0
    ) ** 3
    mu = sigma * complementarity / slack.size
    corrector = affine[4] * affine[5]
    use_corrector = np.sum(np.abs(vineq_affine * slack_affine - mu)) < np.sum(
        np.abs(vineq * slack - mu)
    )
    corrector = np.where(use_corrector, corrector, np.zeros_like(corrector))
    dX, dU, dV, dVeq, dVineq, dslack = direction(mu, corrector)

    alpha_max = fraction_to_boundary(slack, dslack)
    alpha_v_max = fraction_to_boundary(vineq, dVineq)
    scales = 1.0 - np.arange(num_alpha, dtype=X_in.dtype) / num_alpha
    alpha_values = alpha_max * scales
    alpha_v_values = alpha_v_max * scales
    primal0 = (
        np.sum(np.abs(defects))
        + np.sum(np.abs(h))
        + np.sum(np.abs(g + slack))
    )
    complementarity0 = np.sum(np.abs(vineq * slack - mu))
    nu = np.maximum(merit_nu_min, 1.1 * np.maximum(
        np.max(np.abs(V_in)), np.maximum(np.max(np.abs(Veq_in)), np.max(vineq))))
    merit0 = (direct_cost_evaluator_helper(_cost, X_in, U_in)
              - mu * np.sum(np.log(slack)) + nu * primal0)

    def trial(alpha, alpha_v):
        X = X_in + alpha * dX
        U = U_in + alpha * dU
        V = V_in + alpha * dV
        Veq = Veq_in + alpha * dVeq
        Vineq = vineq + alpha_v * dVineq
        trial_slack = slack + alpha * dslack
        trial_defects = direct_dynamics_defect_helper(_dynamics, x0, X, U)
        trial_h = stage_equality_evaluator(_equality, X, U)
        trial_g = vmap(_inequality)(X[:-1], U, np.arange(horizon))
        primal = (
            np.sum(np.abs(trial_defects))
            + np.sum(np.abs(trial_h))
            + np.sum(np.abs(trial_g + trial_slack))
        )
        complementarity_residual = np.sum(
            np.abs(Vineq * trial_slack - mu)
        )
        finite = (
            np.all(np.isfinite(X))
            & np.all(np.isfinite(U))
            & np.all(np.isfinite(V))
            & np.all(np.isfinite(Veq))
            & np.all(np.isfinite(Vineq))
            & np.all(np.isfinite(trial_slack))
        )
        positive = np.all(Vineq > 0.0) & np.all(trial_slack > 0.0)
        merit = (direct_cost_evaluator_helper(_cost, X, U)
                 - mu * np.sum(np.log(np.maximum(trial_slack, 1e-300))) + nu * primal)
        if acceptance == "rti":
            # Real-time iteration: the full (fraction-to-boundary) step, as in the RTI scheme
            # whose stability results assume full Newton steps; only non-finite iterates are refused.
            accepted = finite & positive
        else:
            accepted = finite & positive & (merit <= merit0)
        return X, U, V, Veq, Vineq, trial_slack, accepted

    candidates = vmap(trial)(alpha_values, alpha_v_values)
    accepted = candidates[-1]
    any_accepted = np.any(accepted)
    best = np.argmax(accepted)

    def select(values, nominal):
        return np.where(any_accepted, values[best], nominal)

    X_new = select(candidates[0], X_in)
    U_new = select(candidates[1], U_in)
    V_new = select(candidates[2], V_in)
    Veq_new = select(candidates[3], Veq_in)
    Vineq_new = select(candidates[4], vineq)
    slack_new = select(candidates[5], slack)
    alpha_best = np.where(any_accepted, alpha_values[best], 0.0)
    regularization_new = np.clip(
        np.where(any_accepted, regularization * 0.75, regularization * 1.25),
        1e-6,
        1e1,
    )
    return (
        X_new,
        U_new,
        V_new,
        Veq_new,
        Vineq_new,
        slack_new,
        regularization_new,
        mu,
        alpha_best,
        any_accepted,
    )
    
