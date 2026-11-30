import jax
from jax import numpy as jnp
from mujoco import mjx
from mujoco.mjx._src import math
from functools import partial

def penalty(constraint, alpha=0.1, sigma=5):
    """Relaxed log barrier with a C2 quadratic continuation below ``sigma``."""
    log_barrier = -alpha * jnp.log(jnp.maximum(constraint, sigma))
    quadratic_barrier = (
        0.5 * alpha * jnp.square((constraint - 2.0 * sigma) / sigma)
        - 0.5 * alpha
        - alpha * jnp.log(sigma)
    )
    return jnp.where(constraint > sigma, log_barrier, quadratic_barrier)

def _terminal_stability(pcom, vcom, c, theta, v, grav, terminal):
    """Terminal balance residual (xy). "com": CoM over the contact midpoint (original).
    "dcm": capture point of the pendulum relative to the moving contact,
    (p - c) + (v_com - v_c) / omega0, omega0 = sqrt(g / h), h = CoM height above the contact
    midpoint, v_c = v [cos theta, sin theta] the contact-midpoint velocity. Zero when the CoM is
    over the contacts AND moves with them, so it does not ask the robot to stop (unlike the
    absolute capture point) but penalises the CoM drifting away from the wheels."""
    if terminal in ("dcm0", "dcm_tail"):   # dcm_tail: terminal cost as dcm0 (the tail needs u)
        # Linear DCM: omega0 = sqrt(g / h0) with the nominal CoM height h0 = 0.4 m (as in the LIP /
        # DCM literature), so the condition is linear in the state and does not couple to the height.
        omega0 = jnp.sqrt(jnp.absolute(grav) / 0.4)
        v_c = v * jnp.array([jnp.cos(theta), jnp.sin(theta)])
        return (pcom[:2] - c[:2]) + (vcom[:2] - v_c) / omega0
    if terminal == "dcm":
        h = jnp.maximum(pcom[2] - c[2], 0.1)
        omega0 = jnp.sqrt(jnp.absolute(grav) / h)
        v_c = v * jnp.array([jnp.cos(theta), jnp.sin(theta)])
        return (pcom[:2] - c[:2]) + (vcom[:2] - v_c) / omega0
    return pcom[:2] - c[:2]

def wheeled_dfcip_obj(wheel_offset, N, W, reference, x, u, t, terminal="com", grav=9.81):
    pcom, vcom, c = x[0:3], x[3:6], x[6:9]
    vc_z, theta, v, w = x[9], x[10], x[11], x[12]
    a, ac_z, alpha = u[0], u[1], u[2]
    fl, fr = u[3:6], u[6:9]
 
    x_ref = reference[t, :13]
    u_ref = reference[t, 13:22]
 
    vector_off = jnp.array([0.0, wheel_offset / 2.0, 0.0])
    R = jnp.array([
        [jnp.cos(theta), -jnp.sin(theta), 0.0],
        [jnp.sin(theta),  jnp.cos(theta), 0.0],
        [0.0,             0.0,            1.0],
    ])
    pl = c + R @ vector_off
    pr = c - R @ vector_off
 
    h_contact   = vc_z                                                 
    h_moment    = jnp.cross(pl - pcom, fl) + jnp.cross(pr - pcom, fr) 
    h_fz        = jnp.minimum(fl[2], 0.0) ** 2 + jnp.minimum(fr[2], 0.0) ** 2  
    h_stability = _terminal_stability(pcom, vcom, c, theta, v, grav, terminal)
    u_bound     = jnp.array([W[16, 16], W[17, 17], W[18, 18]])           # |a|, |ac_z|, |alpha| bounds
    h_bound     = jnp.maximum(jnp.abs(u[0:3]) - u_bound, 0.0)
 
    w_pcomxy, w_pcomz   = W[0, 0],  W[1, 1]
    w_vcomxy, w_vcomz   = W[2, 2],  W[3, 3]
    w_c,      w_vcz     = W[4, 4],  W[5, 5]
    w_theta,  w_v, w_w  = W[6, 6],  W[7, 7], W[8, 8]
    w_a, w_ac_z, w_alpha = W[9, 9], W[10, 10], W[11, 11]
    w_fcxy, w_fcz       = W[12, 12], W[13, 13]
    w_eq                = W[14, 14]
    w_stab              = W[15, 15]   # terminal COM-over-contact (h_stability)
 
    sc_pcomxy = 0.5 * w_pcomxy * jnp.sum((pcom[:2] - x_ref[0:2]) ** 2)
    sc_pcomz  = 0.5 * w_pcomz  *         (pcom[2]  - x_ref[2])   ** 2

    sc_vcomxy = 0.5 * w_vcomxy * jnp.sum((vcom[:2] - x_ref[3:5]) ** 2)
    sc_vcomz  = 0.5 * w_vcomz  *         (vcom[2]  - x_ref[5])   ** 2

    sc_c      = 0.5 * w_c      * jnp.sum((c        - x_ref[6:9]) ** 2)
    sc_vcz    = 0.5 * w_vcz    *         (vc_z     - x_ref[9])   ** 2

    sc_theta  = 0.5 * w_theta  *         (theta    - x_ref[10])  ** 2
    sc_v      = 0.5 * w_v      *         (v        - x_ref[11])  ** 2
    sc_w      = 0.5 * w_w      *         (w        - x_ref[12])  ** 2

    sc_a      = 0.5 * w_a      *         (a        - u_ref[0])   ** 2
    sc_ac_z   = 0.5 * w_ac_z   *         (ac_z     - u_ref[1])   ** 2
    sc_alpha  = 0.5 * w_alpha  *         (alpha    - u_ref[2])   ** 2

    sc_flxy   = 0.5 * w_fcxy   * jnp.sum((fl[:2]   - u_ref[3:5]) ** 2)
    sc_flz    = 0.5 * w_fcz    *         (fl[2]    - u_ref[5])   ** 2

    sc_frxy   = 0.5 * w_fcxy   * jnp.sum((fr[:2]   - u_ref[6:8]) ** 2)
    sc_frz    = 0.5 * w_fcz    *         (fr[2]    - u_ref[8])   ** 2

    sc_contact = 0.5 * w_eq * h_contact ** 2
    sc_moment  = 0.5 * w_eq * jnp.dot(h_moment, h_moment)
    sc_hfz     = 0.5 * w_eq * h_fz
    sc_bound   = 0.5 * w_eq * jnp.dot(h_bound, h_bound)

    stage_cost = (
        sc_pcomxy
        + sc_pcomz
        + sc_vcomxy
        + sc_vcomz
        + sc_c
        + sc_vcz
        + sc_theta
        + sc_v
        + sc_w
        + sc_a
        + sc_ac_z
        + sc_alpha
        + sc_flxy
        + sc_flz
        + sc_frxy
        + sc_frz
        + sc_contact
        + sc_moment
        + sc_hfz
        + sc_bound
    )
    
    tc_pcomxy = 0.5 * w_pcomxy * jnp.sum((pcom[:2] - x_ref[0:2]) ** 2)
    tc_pcomz  = 0.5 * w_pcomz  *         (pcom[2]  - x_ref[2])   ** 2

    tc_vcomxy = 0.5 * w_vcomxy * jnp.sum((vcom[:2] - x_ref[3:5]) ** 2)
    tc_vcomz  = 0.5 * w_vcomz  *         (vcom[2]  - x_ref[5])   ** 2

    tc_c      = 0.5 * w_c      * jnp.sum((c        - x_ref[6:9]) ** 2)
    tc_vcz    = 0.5 * w_vcz    *         (vc_z     - x_ref[9])   ** 2

    tc_theta  = 0.5 * w_theta  *         (theta    - x_ref[10])  ** 2
    tc_v      = 0.5 * w_v      *         (v        - x_ref[11])  ** 2
    tc_w      = 0.5 * w_w      *         (w        - x_ref[12])  ** 2

    tc_contact   = 0.5 * w_eq * h_contact ** 2
    tc_stability = 0.5 * w_stab * jnp.dot(h_stability, h_stability)

    term_cost = (
        tc_pcomxy
        + tc_pcomz
        + tc_vcomxy
        + tc_vcomz
        + tc_c
        + tc_vcz
        + tc_theta
        + tc_v
        + tc_w
        + tc_contact
        + tc_stability
    )

    return jnp.where(t == N, term_cost, stage_cost)

def wheeled_dfcip_hessian_gn(wheel_offset, N, W, reference, x, u, t, terminal="com", grav=9.81):
    w_diag = jnp.array([
        W[0, 0], W[0, 0], W[1, 1],
        W[2, 2], W[2, 2], W[3, 3],
        W[4, 4], W[4, 4], W[4, 4],
        W[5, 5], W[6, 6], W[7, 7], W[8, 8],
        W[9, 9], W[10, 10], W[11, 11],
        W[12, 12], W[12, 12], W[13, 13],      
        W[12, 12], W[12, 12], W[13, 13],      
        W[14, 14],                            
        W[14, 14], W[14, 14], W[14, 14],
        W[14, 14], W[14, 14],                 
        W[15, 15], W[15, 15],
        W[14, 14], W[14, 14], W[14, 14],
    ])
    W_res = jnp.diag(w_diag)
 
    def residual(x, u):
        pcom_, vcom_, c_ = x[0:3], x[3:6], x[6:9]
        vc_z_, theta_, v_, w_ = x[9], x[10], x[11], x[12]
        fl_, fr_ = u[3:6], u[6:9]
 
        x_ref = reference[t, :13]
        u_ref = reference[t, 13:22]
 
        off = jnp.array([0.0, wheel_offset / 2.0, 0.0])
        ct, st = jnp.cos(theta_), jnp.sin(theta_)
        R = jnp.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]])
        pl = c_ + R @ off
        pr = c_ - R @ off
 
        h_contact   = jnp.array([vc_z_])
        h_moment    = jnp.cross(pl - pcom_, fl_) + jnp.cross(pr - pcom_, fr_)
        h_fz        = jnp.array([jnp.minimum(fl_[2], 0.0), jnp.minimum(fr_[2], 0.0)])
        h_stability = _terminal_stability(pcom_, vcom_, c_, theta_, v_, grav, terminal)
        u_bound     = jnp.array([W[16, 16], W[17, 17], W[18, 18]])
        h_bound     = jnp.maximum(jnp.abs(u[0:3]) - u_bound, 0.0)
 
        stage_res = jnp.concatenate([
            pcom_ - x_ref[0:3],
            vcom_ - x_ref[3:6],
            c_    - x_ref[6:9],
            jnp.array([vc_z_ - x_ref[9], theta_ - x_ref[10],
                       v_ - x_ref[11],   w_ - x_ref[12]]),
            u - u_ref,
            h_contact,
            h_moment,
            h_fz,
            jnp.zeros_like(h_stability),
            h_bound,
        ])
 
        term_res = jnp.concatenate([
            pcom_ - x_ref[0:3],
            vcom_ - x_ref[3:6],
            c_    - x_ref[6:9],
            jnp.array([vc_z_ - x_ref[9], theta_ - x_ref[10],
                       v_ - x_ref[11],   w_ - x_ref[12]]),
            jnp.zeros(9),
            h_contact,
            jnp.zeros(3),
            jnp.zeros(2),
            h_stability,
            jnp.zeros(3),
        ])
 
        return jnp.where(t == N, term_res, stage_res)
 
    Jx = jax.jacobian(residual, 0)(x, u)
    Ju = jax.jacobian(residual, 1)(x, u)
    
    Lxx = Jx.T @ W_res @ Jx
    Luu = Ju.T @ W_res @ Ju
    Lxu = Jx.T @ W_res @ Ju
    
    return Lxx, Luu, Lxu

def quadruped_srbd_obj(n_contact,N,W,reference,x, u, t):

    p = x[:3]
    quat = x[3:7]
    dp = x[7:10]
    omega = x[10:13]
    grf = u

    p_ref = reference["p"][t]
    quat_ref = reference["quat"][t]
    dp_ref = reference["dp"][t]
    omega_ref = reference["omega"][t]

    mu = 0.7
    friction_cone = mu*grf[2::3] - jnp.sqrt(jnp.square(grf[1::3]) + jnp.square(grf[::3]) + jnp.ones(n_contact)*1e-2)
    friction_cone = jnp.clip(penalty(friction_cone),1e-6,1e6)
    stage_cost = (p - p_ref).T @ W["pos"] @ (p - p_ref) + math.quat_sub(quat,quat_ref).T@W["rot"]@math.quat_sub(quat,quat_ref) +\
                 (dp - dp_ref).T @ W["vel"] @ (dp - dp_ref) + (omega - omega_ref).T @ W["omega"] @ (omega - omega_ref) +\
                 grf.T@W["grf"]@grf + jnp.sum(friction_cone)
    term_cost = (p - p_ref).T @ W["pos"] @ (p - p_ref) + math.quat_sub(quat,quat_ref).T@W["rot"]@math.quat_sub(quat,quat_ref) +\
                (dp - dp_ref).T @ W["vel"] @ (dp - dp_ref) + (omega - omega_ref).T @ W["omega"] @ (omega - omega_ref)

    return jnp.where(t == N, 0.5 * term_cost, 0.5 * stage_cost)

def quadruped_srbd_hessian_gn(n_contact,W,reference,x, u, t):

    def residual(x,u):
        p = x[:3]
        quat = x[3:7]
        dp = x[7:10]
        omega = x[10:13]
        grf = u

        p_ref = reference["p"][t]
        quat_ref = reference["quat"][t]
        dp_ref = reference["dp"][t]
        omega_ref = reference["omega"][t]

        p_res = (p - p_ref).T
        quat_res = math.quat_sub(quat,quat_ref).T

        dp_res = (dp - dp_ref).T
        omega_res = (omega - omega_ref).T
        
        grf_res = grf.T

        return jnp.concatenate([p_res,quat_res,dp_res,omega_res,grf_res])

    def friction_constraint(u):
        grf = u
        mu = 0.7
        friction_cone = mu*grf[2::3] - jnp.sqrt(jnp.square(grf[1::3]) + jnp.square(grf[::3]) + jnp.ones(n_contact)*1e-2)
        return friction_cone
    J_x = jax.jacobian(residual,0)
    J_u = jax.jacobian(residual,1)
    contact = reference["contact"][t]
    hessian_penalty = jax.grad(jax.grad(penalty))
    J_friction_cone = jax.jacobian(friction_constraint)
    H_penalty = jnp.diag(jnp.clip(jax.vmap(hessian_penalty)(friction_constraint(u)),1e-6, 1e6)*contact)
    H_constraint = J_friction_cone(u).T@H_penalty@J_friction_cone(u)
    W_res = jax.scipy.linalg.block_diag(W["pos"], W["rot"], W["vel"], W["omega"], W["grf"])
    return J_x(x,u).T@W_res@J_x(x,u), J_u(x,u).T@W_res@J_u(x,u) + H_constraint, J_x(x,u).T@W_res@J_u(x,u)

def quadruped_wb_obj(swing_tracking,n_joints,n_contact,n_legs,N,W,reference,x, u, t,torque_limits = None,joint_speed_limits = None):

    p = x[:3]
    quat = x[3:7]
    q = x[7:7+n_joints]
    dp = x[7+n_joints:10+n_joints]
    omega = x[10+n_joints:13+n_joints]
    dq = x[13+n_joints:13+2*n_joints]
    p_leg = x[13+2*n_joints:13+2*n_joints+3*n_legs]
    grf = x[13+2*n_joints+3*n_legs:]
    tau = u[:n_joints]

    p_ref = reference['p'][t]
    quat_ref = reference['quat'][t]
    q_ref = reference['q'][t]
    dp_ref = reference['dp'][t]
    omega_ref = reference['omega'][t]
    p_leg_ref = reference['foot'][t]
    contact = reference['contact'][t]
    grf_ref = reference['grf'][t]

    mu = 0.5
    friction_cone = mu*grf[2::3] - jnp.sqrt(jnp.square(grf[1::3]) + jnp.square(grf[::3]) + jnp.ones(n_contact)*1e-2)
    friction_cone = penalty(friction_cone)
    constraint = jnp.sum(friction_cone*contact)

    if torque_limits is not None:
        torque_constraint = jnp.kron(jnp.eye(n_joints),(jnp.array([-1,1]))).T@tau+torque_limits + jnp.ones_like(torque_limits)*1e-2
        constraint += jnp.sum(penalty(torque_constraint))
    if joint_speed_limits is not None:    
        joint_speed_limits = jnp.kron(jnp.eye(n_joints),(jnp.array([-1,1]))).T@dq + joint_speed_limits + jnp.ones_like(joint_speed_limits)*1e-2
        constraint += jnp.sum(penalty(joint_speed_limits,1,1))

    if swing_tracking:
        contact_map = jnp.ones(3*n_legs)
    else:
        contact_map = jnp.repeat(jnp.concatenate([contact, jnp.ones(n_legs - n_contact)]), 3)

    stage_cost = (p - p_ref).T @ W["pos"] @ (p - p_ref) + math.quat_sub(quat,quat_ref).T@W["rot"]@math.quat_sub(quat,quat_ref) + (q - q_ref).T @ W["q"] @ (q - q_ref) +\
                 (dp - dp_ref).T @ W["vel"] @ (dp - dp_ref) + (omega - omega_ref).T @ W["omega"] @ (omega - omega_ref) + dq.T @ W["dq"] @ dq +\
                 (contact_map*(p_leg - p_leg_ref)).T @W["contact"]@ (contact_map*(p_leg - p_leg_ref))+ \
                 tau.T @ W["tau"] @ tau +\
                 (grf-grf_ref).T @ W["grf"] @ (grf-grf_ref) +\
                 + constraint
    term_cost = (p - p_ref).T @ W["pos"] @ (p - p_ref) + math.quat_sub(quat,quat_ref).T@W["rot"]@math.quat_sub(quat,quat_ref) + (q - q_ref).T @ W["q"] @ (q - q_ref) +\
                 (dp - dp_ref).T @ W["vel"] @ (dp - dp_ref) + (omega - omega_ref).T @ W["omega"] @ (omega - omega_ref) + dq.T @ W["dq"] @ dq


    return jnp.where(t == N, 0.5 * term_cost, 0.5 * stage_cost)

# def quadruped_wb_hessian_gn(swing_tracking,n_joints,n_contact,W,reference,x, u, t):

#     contact = reference[t,13+n_joints+3*n_contact:13+n_joints+4*n_contact]

#     def residual(x,u):

#         p = x[:3]
#         quat = x[3:7]
#         q = x[7:7+n_joints]
#         dp = x[7+n_joints:10+n_joints]
#         omega = x[10+n_joints:13+n_joints]
#         dq = x[13+n_joints:13+2*n_joints]
#         p_leg = x[13+2*n_joints:13+2*n_joints+3*n_contact]
#         grf = x[13+2*n_joints+3*n_contact:]
#         tau = u[:n_joints]

#         p_ref = reference[t,:3]
#         quat_ref = reference[t,3:7]
#         q_ref = reference[t,7:7+n_joints]
#         dp_ref = reference[t,7+n_joints:10+n_joints]
#         omega_ref = reference[t,10+n_joints:13+n_joints]
#         p_leg_ref = reference[t,13+n_joints:13+n_joints+3*n_contact]
#         grf_ref = reference[t,13+n_joints+4*n_contact:13+n_joints+7*n_contact]
#         p_res = (p - p_ref).T
#         quat_res = math.quat_sub(quat,quat_ref).T
#         q_res = (q - q_ref).T
#         dp_res = (dp - dp_ref).T
#         omega_res = (omega - omega_ref).T
#         dq_res = dq.T
#         if swing_tracking:
#             contact_map = jnp.ones(3*n_contact)
#         else:
#             contact_map = jnp.array([jnp.ones(3)*contact[i] for i in range(n_contact)]).flatten()
#         p_leg_res = (contact_map*(p_leg - p_leg_ref)).T
#         tau_res = tau.T
#         grf_res = (grf-grf_ref).T
#         return jnp.concatenate([p_res,quat_res,q_res,dp_res,omega_res,dq_res,p_leg_res,tau_res,grf_res])
#     def friction_constraint(x):
#         grf = x[13+2*n_joints+3*n_contact:]
#         mu = 0.5
#         friction_cone = mu*grf[2::3] - jnp.sqrt(jnp.square(grf[1::3]) + jnp.square(grf[::3]) + jnp.ones(n_contact)*1e-1)
#         return friction_cone
#     def torque_constraint(u):
#         tau = u[:n_joints]
#         torque_limits = jnp.array([
#         44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 44,
#         44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 44, 44 ])
#         return jnp.kron(jnp.eye(n_joints),(jnp.array([-1,1]))).T@tau+torque_limits + jnp.ones_like(torque_limits)*1e-2
#     def speed_constarint(x):
#         dq = x[13+n_joints:13+2*n_joints]
#         joint_speed_limits = jnp.ones(2*n_joints)*10
#         joint_speed_limits = jnp.kron(jnp.eye(n_joints),(jnp.array([-1,1]))).T@dq + joint_speed_limits + jnp.ones_like(joint_speed_limits)*1e-2
#         return joint_speed_limits
#     def min_force_constraint(x):
#         grf = x[13+2*n_joints+3*n_contact:]
#         min_force = grf[2::3] - jnp.ones(n_contact)*10
#         return min_force
#     J_x = jax.jacobian(residual,0)
#     J_u = jax.jacobian(residual,1)
#     hessian_penalty = jax.grad(jax.grad(penalty))
#     J_friction_cone = jax.jacobian(friction_constraint)
#     J_torque = jax.jacobian(torque_constraint)
#     J_speed = jax.jacobian(speed_constarint)
#     # J_min_force = jax.jacobian(min_force_constraint)
#     hessian_penalty_torque = partial(hessian_penalty,alpha = 1,sigma = 1)
#     hessian_penalty_collision = partial(hessian_penalty,alpha = 10,sigma = 0.01)
#     # W = W.at[12+2*n_joints + 6:12+2*n_joints+3*n_contact,12+2*n_joints + 6:12+2*n_joints+3*n_contact].set(W[12+2*n_joints + 6:12+2*n_joints+3*n_contact,12+2*n_joints + 6:12+2*n_joints+3*n_contact]*stand_up_flag)
#     H_penalty = jnp.diag(jnp.clip(jax.vmap(hessian_penalty)(friction_constraint(x)), -1e6, 1e6)*contact)
#     H_penalty_torque = jnp.diag(jnp.clip(jax.vmap(hessian_penalty_torque)(torque_constraint(u)), -1e6, 1e6))
#     H_penalty_speed = jnp.diag(jnp.clip(jax.vmap(hessian_penalty)(speed_constarint(x)), -1e6, 1e6))
#     # H_penalty_min_force = jnp.diag(jnp.clip(jax.vmap(hessian_penalty_torque)(min_force_constraint(x)), -1e6, 1e6)*contact)
#     H_constraint = J_friction_cone(x).T@H_penalty@J_friction_cone(x)
#     H_constraint_u = J_torque(u).T@H_penalty_torque@J_torque(u)
#     H_constraint += J_speed(x).T@H_penalty_speed@J_speed(x)
#     # H_constraint += J_min_force(x).T@H_penalty_min_force@J_min_force(x)
#     return J_x(x,u).T@W@J_x(x,u) + H_constraint, J_u(x,u).T@W@J_u(x,u) + H_constraint_u, J_x(x,u).T@W@J_u(x,u)

def h1_wb_obj(n_joints,n_contact,N,W,reference,x, u, t):

    p = x[:3]
    quat = x[3:7]
    q = x[7:7+n_joints]
    dp = x[7+n_joints:10+n_joints]
    omega = x[10+n_joints:13+n_joints]
    dq = x[13+n_joints:13+2*n_joints]
    grf = x[13+2*n_joints+n_contact*3:]
    tau = u[:n_joints]
    p_leg = x[13+2*n_joints:13+2*n_joints+3*n_contact]

    p_ref = reference["p"][t]
    quat_ref = reference["quat"][t]
    q_ref = reference["q"][t]
    dp_ref = reference["dp"][t]
    omega_ref = reference["omega"][t]
    p_leg_ref = reference["foot"][t]
    grf_ref = reference["grf"][t]

    mu = 0.7
    friction_cone = mu*grf[2::3] - jnp.sqrt(jnp.square(grf[1::3]) + jnp.square(grf[::3]) + jnp.ones(n_contact)*1e-1)
    # joints_limits = jnp.array([
    # 0.43, 0.43, 0.43, 0.43,  1.57, 1.57,  2.05,  0.26, 0.52, 0.87,
    # 0.43, 0.43, 0.43, 0.43,  1.57, 1.57,  2.05,  0.26, 0.52, 0.87,
    # 2.35, 2.35, 
    # 2.87,  2.87,  3.11,  0.34,  4.45,  1.3,  2.61,1.25, 
    # 2.87,  2.87,  3.11,  0.34,  4.45,  1.3,  2.61,1.25])
    # joints_limits = jnp.kron(jnp.eye(n_joints),(jnp.array([-1,1]))).T@q+joints_limits + jnp.ones_like(joints_limits)*1e-2
    # torque_limits = jnp.array([
    #     200, 200, 200, 200, 200, 200, 300, 300, 40, 40,
    #     200, 200, 200, 200, 200, 200, 300, 300, 40, 40,
    #     200, 200,
    #     40, 40, 40, 40, 18, 18, 18, 18,
    #     40, 40, 40, 40, 18, 18, 18, 18])
    # torque_limits = jnp.kron(jnp.eye(n_joints),(jnp.array([-1,1]))).T@tau+torque_limits + jnp.ones_like(torque_limits)*1e-2
    contact = reference["contact"][t]

    stage_cost = (p - p_ref).T @ W["pos"] @ (p - p_ref) + math.quat_sub(quat,quat_ref).T@W["rot"]@math.quat_sub(quat,quat_ref) + (q - q_ref).T @ W["q"] @ (q - q_ref) +\
                 (dp - dp_ref).T @ W["vel"] @ (dp - dp_ref) + (omega - omega_ref).T @ W["omega"] @ (omega - omega_ref) + dq.T @ W["dq"] @ dq +\
                 (p_leg - p_leg_ref).T @W["contact"]@ (p_leg - p_leg_ref) + \
                 tau.T @ W["tau"] @ tau +\
                + (grf - grf_ref).T@W["grf"]@(grf - grf_ref)#+ jnp.sum(penalty(joints_limits)) + jnp.sum(penalty(torque_limits))
    term_cost = (p - p_ref).T @ W["pos"] @ (p - p_ref) + math.quat_sub(quat,quat_ref).T@W["rot"]@math.quat_sub(quat,quat_ref) + (q - q_ref).T @ W["q"] @ (q - q_ref) +\
                 (dp - dp_ref).T @ W["vel"] @ (dp - dp_ref) + (omega - omega_ref).T @ W["omega"] @ (omega - omega_ref) + dq.T @ W["dq"] @ dq

    return jnp.where(t == N, 0.5 * term_cost, 0.5 * stage_cost)

# def h1_wb_hessian_gn(n_joints,n_contact,W,reference,x, u, t):

    
#     def residual(x,u):
#         p = x[:3]
#         quat = x[3:7]
#         q = x[7:7+n_joints]
#         dp = x[7+n_joints:10+n_joints]
#         omega = x[10+n_joints:13+n_joints]
#         dq = x[13+n_joints:13+2*n_joints]
#         tau = u[:n_joints]
#         grf = x[13+2*n_joints+n_contact*3:]
#         p_leg = x[13+2*n_joints:13+2*n_joints+3*n_contact]

#         p_ref = reference[t,:3]
#         quat_ref = reference[t,3:7]
#         q_ref = reference[t,7:7+n_joints]
#         dp_ref = reference[t,7+n_joints:10+n_joints]
#         omega_ref = reference[t,10+n_joints:13+n_joints]
#         p_leg_ref = reference[t,13+n_joints:13+n_joints+3*n_contact]
#         grf_ref = reference[t,13+n_joints+4*n_contact:13+n_joints+7*n_contact]
#         p_res = (p - p_ref).T
#         quat_res = math.quat_sub(quat,quat_ref).T
#         q_res = (q - q_ref).T
#         dp_res = (dp - dp_ref).T
#         omega_res = (omega - omega_ref).T
#         dq_res = dq.T
#         p_leg_res = (p_leg - p_leg_ref).T
#         tau_res = tau.T
#         grf_res = (grf - grf_ref).T

#         return jnp.concatenate([p_res,quat_res,q_res,dp_res,omega_res,dq_res,p_leg_res,tau_res,grf_res])
    
#     def friction_constraint(x):
#         grf = x[13+2*n_joints+n_contact*3:]
#         mu = 0.7
#         friction_cone = mu*grf[2::3] - jnp.sqrt(jnp.square(grf[1::3]) + jnp.square(grf[::3]) + jnp.ones(n_contact)*1e-1)
#         return friction_cone
#     def joint_constraint(x):
#         q = x[7:7+n_joints]
#         joints_limits = jnp.array([
#         0.43, 0.43, 0.43, 0.43,  1.57, 1.57,  2.05,  0.26, 0.52, 0.87,
#         0.43, 0.43, 0.43, 0.43,  1.57, 1.57,  2.05,  0.26, 0.52, 0.87,
#         2.35, 2.35,
#         2.87,  2.87,  3.11,  0.34,  4.45,  1.3,  2.61,1.25,
#         2.87,  2.87,  3.11,  0.34,  4.45,  1.3,  2.61,1.25])
#         return jnp.kron(jnp.eye(n_joints),(jnp.array([-1,1]))).T@q+joints_limits + jnp.ones_like(joints_limits)*1e-2
#     def torque_constraint(u):
#         tau = u[:n_joints]
#         torque_limits = jnp.array([
#         200, 200, 200, 200, 200, 200, 300, 300, 40, 40,
#         200, 200, 200, 200, 200, 200, 300, 300, 40, 40,
#         200, 200,
#         40, 40, 40, 40, 18, 18, 18, 18,
#         40, 40, 40, 40, 18, 18, 18, 18])
#         return jnp.kron(jnp.eye(n_joints),(jnp.array([-1,1]))).T@tau+torque_limits + jnp.ones_like(torque_limits)*1e-2
        
#     J_x = jax.jacobian(residual,0)
#     J_u = jax.jacobian(residual,1)
#     hessian_penalty = jax.grad(jax.grad(penalty))
#     J_friction_cone = jax.jacobian(friction_constraint)
#     # J_joint = jax.jacobian(joint_constraint)
#     # J_torque = jax.jacobian(torque_constraint)
#     contact = reference[t,13+n_joints+3*n_contact:13+n_joints+4*n_contact]
#     H_penalty_friction = jnp.diag(jnp.clip(jax.vmap(hessian_penalty)(friction_constraint(x)), -1e6, 1e6)*contact)
#     # H_penalty_joint = jnp.diag(jnp.clip(jax.vmap(hessian_penalty)(joint_constraint(x)), -1e6, 1e6))
#     # H_penalty_torque = jnp.diag(jnp.clip(jax.vmap(hessian_penalty)(torque_constraint(u)), -1e6, 1e6))
#     H_constraint = J_friction_cone(x).T@H_penalty_friction@J_friction_cone(x)
#     # H_constraint += J_joint(x).T@H_penalty_joint@J_joint(x)
#     # H_constraint_u = J_torque(u).T@H_penalty_torque@J_torque(u)

#     return J_x(x,u).T@W@J_x(x,u), J_u(x,u).T@W@J_u(x,u), J_x(x,u).T@W@J_u(x,u)


def h1_kinodynamic_obj(n_joints, n_contact, N, W, reference, x, u, t):

    p = x[:3]
    quat = x[3:7]
    q = x[7:7+n_joints]
    dp = x[7+n_joints:10+n_joints]
    omega = x[10+n_joints:13+n_joints]
    dq = x[13+n_joints:13+2*n_joints]
    p_leg = x[13+2*n_joints:13+2*n_joints+3*n_contact]

    dq_cmd = u[:n_joints]
    grf = u[n_joints:]

    p_ref = reference["p"][t]
    quat_ref = reference["quat"][t]
    q_ref = reference["q"][t]
    dp_ref = reference["dp"][t]
    omega_ref = reference["omega"][t]
    p_leg_ref = reference["foot"][t]
    contact = reference["contact"][t]
    grf_ref = reference["grf"][t]

    mu = 0.7
    friction_cone = mu * grf[2::3] - jnp.sqrt(
        jnp.square(grf[1::3]) + jnp.square(grf[::3]) + jnp.ones(n_contact) * 1e-1
    )

    stage_cost = (
        (p - p_ref).T @ W["pos"] @ (p - p_ref)
        + math.quat_sub(quat,quat_ref).T @ W["rot"] @ math.quat_sub(quat,quat_ref)
        + (q - q_ref).T @ W["q"] @ (q - q_ref)
        + (dp - dp_ref).T @ W["vel"] @ (dp - dp_ref)
        + (omega - omega_ref).T @ W["omega"] @ (omega - omega_ref)
        + dq.T @ W["dq"] @ dq
        + (p_leg - p_leg_ref).T
        @ W["contact"]
        @ (p_leg - p_leg_ref)
        + dq_cmd.T
        @ W["dq_cmd"]
        @ dq_cmd
        + (grf - grf_ref).T
        @ W["grf"]
        @ (grf - grf_ref)
        + jnp.sum(penalty(friction_cone) * contact)
    )
    term_cost = (
        (p - p_ref).T @ W["pos"] @ (p - p_ref)
        + math.quat_sub(quat,quat_ref).T @ W["rot"] @ math.quat_sub(quat,quat_ref)
        + (q - q_ref).T @ W["q"] @ (q - q_ref)
        + (dp - dp_ref).T @ W["vel"] @ (dp - dp_ref)
        + (omega - omega_ref).T @ W["omega"] @ (omega - omega_ref)
        + dq.T @ W["dq"] @ dq
    )

    return jnp.where(t == N, 0.5 * term_cost, 0.5 * stage_cost)

def talos_wb_obj(n_joints,n_contact,N,W,reference,x, u, t):

    p = x[:3]
    quat = x[3:7]
    q = x[7:7+n_joints]
    dp = x[7+n_joints:10+n_joints]
    omega = x[10+n_joints:13+n_joints]
    dq = x[13+n_joints:13+2*n_joints]
    # grf = x[13+2*n_joints+n_contact*3:]
    tau = u[:n_joints]
    grf = u[n_joints:]
    p_leg = x[13+2*n_joints:13+2*n_joints+3*n_contact]
    # foot_speed = x[13+2*n_joints+3*n_contact:13+2*n_joints+6*n_contact]
    
    p_ref = reference["p"][t]
    quat_ref = reference["quat"][t]
    q_ref = reference["q"][t]
    dp_ref = reference["dp"][t]
    omega_ref = reference["omega"][t]
    p_leg_ref = reference["foot"][t]
    grf_ref = reference["grf"][t]

    mu = 0.7
    friction_cone = mu*grf[2::3] - jnp.sqrt(jnp.square(grf[1::3]) + jnp.square(grf[::3]) + jnp.ones(n_contact)*1e-1)
    # joints_limits = jnp.array([
    # 0.43, 0.43, 0.43, 0.43,  1.57, 1.57,  2.05,  0.26, 0.52, 0.87,
    # 0.43, 0.43, 0.43, 0.43,  1.57, 1.57,  2.05,  0.26, 0.52, 0.87,
    # 2.35, 2.35, 
    # 2.87,  2.87,  3.11,  0.34,  4.45,  1.3,  2.61,1.25, 
    # 2.87,  2.87,  3.11,  0.34,  4.45,  1.3,  2.61,1.25])
    # joints_limits = jnp.kron(jnp.eye(n_joints),(jnp.array([-1,1]))).T@q+joints_limits + jnp.ones_like(joints_limits)*1e-2
    # torque_limits = jnp.array([
    #     200, 200, 200, 200, 200, 200, 300, 300, 40, 40,
    #     200, 200, 200, 200, 200, 200, 300, 300, 40, 40,
    #     200, 200,
    #     40, 40, 40, 40, 18, 18, 18, 18,
    #     40, 40, 40, 40, 18, 18, 18, 18])
    # torque_limits = jnp.kron(jnp.eye(n_joints),(jnp.array([-1,1]))).T@tau+torque_limits + jnp.ones_like(torque_limits)*1e-2
    contact = reference["contact"][t]
    # zero the speed for the leg in swing phase
    # foot_speed = jnp.concatenate([foot_speed[0:3]*contact[0],foot_speed[3:6]*contact[1],foot_speed[6:9]*contact[2],foot_speed[9:12]*contact[3],
    #                        foot_speed[12:15]*contact[4],foot_speed[15:18]*contact[5],foot_speed[18:21]*contact[6],foot_speed[21:24]*contact[7]])
    
    stage_cost = (p - p_ref).T @ W["pos"] @ (p - p_ref) + math.quat_sub(quat,quat_ref).T@W["rot"]@math.quat_sub(quat,quat_ref) + (q - q_ref).T @ W["q"] @ (q - q_ref) +\
                 (dp - dp_ref).T @ W["vel"] @ (dp - dp_ref) + (omega - omega_ref).T @ W["omega"] @ (omega - omega_ref) + dq.T @ W["dq"] @ dq +\
                 (p_leg - p_leg_ref).T @W["contact"]@ (p_leg - p_leg_ref) + \
                 tau.T @ W["tau"] @ tau +\
                + (grf - grf_ref).T@W["grf"]@(grf - grf_ref) #+ foot_speed.T@W[12+3*n_joints+6*n_contact:12+3*n_joints+9*n_contact,12+3*n_joints+6*n_contact:12+3*n_joints+9*n_contact]@foot_speed#+ jnp.sum(penalty(joints_limits)) + jnp.sum(penalty(torque_limits))
    term_cost = (p - p_ref).T @ W["pos"] @ (p - p_ref) + math.quat_sub(quat,quat_ref).T@W["rot"]@math.quat_sub(quat,quat_ref) + (q - q_ref).T @ W["q"] @ (q - q_ref) +\
                 (dp - dp_ref).T @ W["vel"] @ (dp - dp_ref) + (omega - omega_ref).T @ W["omega"] @ (omega - omega_ref) + dq.T @ W["dq"] @ dq

    return jnp.where(t == N, 0.5 * term_cost, 0.5 * stage_cost)

# def talos_wb_hessian_gn(n_joints,n_contact,W,reference,x, u, t):

    
#     def residual(x,u):
#         p = x[:3]
#         quat = x[3:7]
#         q = x[7:7+n_joints]
#         dp = x[7+n_joints:10+n_joints]
#         omega = x[10+n_joints:13+n_joints]
#         dq = x[13+n_joints:13+2*n_joints]
#         tau = u[:n_joints]
#         grf =  u[n_joints:]
#         p_leg = x[13+2*n_joints:13+2*n_joints+3*n_contact]
#         # foot_speed = x[13+2*n_joints+3*n_contact:13+2*n_joints+6*n_contact]

#         p_ref = reference[t,:3]
#         quat_ref = reference[t,3:7]
#         q_ref = reference[t,7:7+n_joints]
#         dp_ref = reference[t,7+n_joints:10+n_joints]
#         omega_ref = reference[t,10+n_joints:13+n_joints]
#         p_leg_ref = reference[t,13+n_joints:13+n_joints+3*n_contact]
#         grf_ref = reference[t,13+n_joints+4*n_contact:13+n_joints+7*n_contact]
#         p_res = (p - p_ref).T
#         quat_res = math.quat_sub(quat,quat_ref).T
#         q_res = (q - q_ref).T
#         dp_res = (dp - dp_ref).T
#         omega_res = (omega - omega_ref).T
#         dq_res = dq.T
#         p_leg_res = (p_leg - p_leg_ref).T
#         tau_res = tau.T
#         grf_res = (grf - grf_ref).T
#         # foot_speed_res = foot_speed.T
#         return jnp.concatenate([p_res,quat_res,q_res,dp_res,omega_res,dq_res,p_leg_res,tau_res,grf_res])
    
#     def friction_constraint(u):
#         grf = u[n_joints:]
#         mu = 0.7
#         friction_cone = mu*grf[2::3] - jnp.sqrt(jnp.square(grf[1::3]) + jnp.square(grf[::3]) + jnp.ones(n_contact)*1e-1)
#         return friction_cone
#     def joint_constraint(x):
#         q = x[7:7+n_joints]
#         joints_limits = jnp.array([
#         0.43, 0.43, 0.43, 0.43,  1.57, 1.57,  2.05,  0.26, 0.52, 0.87,
#         0.43, 0.43, 0.43, 0.43,  1.57, 1.57,  2.05,  0.26, 0.52, 0.87,
#         2.35, 2.35,
#         2.87,  2.87,  3.11,  0.34,  4.45,  1.3,  2.61,1.25,
#         2.87,  2.87,  3.11,  0.34,  4.45,  1.3,  2.61,1.25])
#         return jnp.kron(jnp.eye(n_joints),(jnp.array([-1,1]))).T@q+joints_limits + jnp.ones_like(joints_limits)*1e-2
#     def torque_constraint(u):
#         tau = u[:n_joints]
#         torque_limits = jnp.array([
#         200, 200, 200, 200, 200, 200, 300, 300, 40, 40,
#         200, 200, 200, 200, 200, 200, 300, 300, 40, 40,
#         200, 200,
#         40, 40, 40, 40, 18, 18, 18, 18,
#         40, 40, 40, 40, 18, 18, 18, 18])
#         return jnp.kron(jnp.eye(n_joints),(jnp.array([-1,1]))).T@tau+torque_limits + jnp.ones_like(torque_limits)*1e-2
        
#     J_x = jax.jacobian(residual,0)
#     J_u = jax.jacobian(residual,1)
#     hessian_penalty = jax.grad(jax.grad(penalty))
#     J_friction_cone = jax.jacobian(friction_constraint)
#     # J_joint = jax.jacobian(joint_constraint)
#     # J_torque = jax.jacobian(torque_constraint)
#     contact = reference[t,13+n_joints+3*n_contact:13+n_joints+4*n_contact]
#     H_penalty_friction = jnp.diag(jnp.clip(jax.vmap(hessian_penalty)(friction_constraint(u)), -1e6, 1e6)*contact)
#     # H_penalty_joint = jnp.diag(jnp.clip(jax.vmap(hessian_penalty)(joint_constraint(x)), -1e6, 1e6))
#     # H_penalty_torque = jnp.diag(jnp.clip(jax.vmap(hessian_penalty)(torque_constraint(u)), -1e6, 1e6))
#     H_constraint = J_friction_cone(u).T@H_penalty_friction@J_friction_cone(u)
#     # H_constraint += J_joint(x).T@H_penalty_joint@J_joint(x)
#     # H_constraint_u = J_torque(u).T@H_penalty_torque@J_torque(u)

#     return J_x(x,u).T@W@J_x(x,u), J_u(x,u).T@W@J_u(x,u), J_x(x,u).T@W@J_u(x,u)
#     # return J_x(x,u).T@W@J_x(x,u), J_u(x,u).T@W@J_u(x,u), J_x(x,u).T@W@J_u(x,u)


# ---------------------------------------------------------------------------------------------
# Constrained formulation of the wheeled DFCIP MPC (branch `baseline`, config.mpc_solver = "ip").
#
# The original formulation (wheeled_dfcip_obj above) adds every physical constraint to the cost
# as a quadratic penalty with weight w_eq = 1e6 and solves the result with one FDDP step. Here the
# same reduced model is posed as a constrained OCP and solved with the primal-dual interior-point
# SQP of jax_ocp_solvers (ip_mpc, HIPPO-style), so the constraints hold at the KKT point instead of
# being traded against tracking:
#   equalities   (stage)  zero centroidal moment of the contact forces about the CoM (3);
#                         the contact midpoint stays on the ground: vc_z + dt * ac_z = 0 (1)
#   inequalities (stage)  unilateral contact fz >= fz_min (2); friction pyramid in the heading
#                         frame |f_t|, |f_n| <= mu fz (8, the original MPC had no friction cone);
#                         input bounds |a|, |ac_z|, |alpha| <= bound (6)
#   cost                  the tracking and regularisation terms of the original, plus the terminal
#                         stability term (w_stab) as a terminal cost.
# W is the same diagonal weight matrix as the original (mpc_wrapper_dfcip.weight_matrix), so the
# tracking weights stay comparable; w_eq is not used.
# ---------------------------------------------------------------------------------------------

def _dfcip_contacts(wheel_offset, c, theta):
    ct, st = jnp.cos(theta), jnp.sin(theta)
    R = jnp.array([[ct, -st, 0.0], [st, ct, 0.0], [0.0, 0.0, 1.0]])
    off = jnp.array([0.0, wheel_offset / 2.0, 0.0])
    return c + R @ off, c - R @ off, R


def _dfcip_tracking_residual(N, W, reference, x, u, t, terminal, grav):
    """Weighted residual r with cost 0.5 * r'r (stage: state + input tracking; terminal: state
    tracking + terminal stability). Shared by the cost and its Gauss-Newton Hessian."""
    x_ref = reference[t, :13]
    u_ref = reference[t, 13:22]
    sw = lambda i: jnp.sqrt(W[i, i])
    ws = jnp.array([sw(0), sw(0), sw(1), sw(2), sw(2), sw(3), sw(4), sw(4), sw(4),
                    sw(5), sw(6), sw(7), sw(8)])
    wu = jnp.array([sw(9), sw(10), sw(11), sw(12), sw(12), sw(13), sw(12), sw(12), sw(13)])
    r_x = ws * (x - x_ref)
    r_u = wu * (u - u_ref)
    h_stab = _terminal_stability(x[0:3], x[3:6], x[6:9], x[10], x[11], grav, terminal)
    r_stage = jnp.concatenate([r_x, r_u, jnp.zeros(2)])
    r_term = jnp.concatenate([r_x, jnp.zeros(9), sw(15) * h_stab])
    return jnp.where(t == N, r_term, r_stage)


def wheeled_dfcip_obj_constrained(N, W, reference, x, u, t, terminal="com", grav=9.81):
    r = _dfcip_tracking_residual(N, W, reference, x, u, t, terminal, grav)
    return 0.5 * jnp.dot(r, r)


def wheeled_dfcip_hessian_gn_constrained(N, W, reference, x, u, t, terminal="com", grav=9.81):
    """Gauss-Newton Hessian of wheeled_dfcip_obj_constrained (exact for the quadratic terms)."""
    res = lambda x_, u_: _dfcip_tracking_residual(N, W, reference, x_, u_, t, terminal, grav)
    Jx = jax.jacobian(res, 0)(x, u)
    Ju = jax.jacobian(res, 1)(x, u)
    return Jx.T @ Jx, Ju.T @ Ju, Jx.T @ Ju


def wheeled_dfcip_equality(wheel_offset, dt, x, u, t, parameter=None):
    """Stage equalities h(x, u) = 0: zero moment about the CoM (3), contact on the ground (1)."""
    pcom, c, vc_z, theta = x[0:3], x[6:9], x[9], x[10]
    fl, fr = u[3:6], u[6:9]
    pl, pr, _ = _dfcip_contacts(wheel_offset, c, theta)
    moment = jnp.cross(pl - pcom, fl) + jnp.cross(pr - pcom, fr)
    return jnp.concatenate([moment, jnp.array([vc_z + dt * u[1]])])


def wheeled_dfcip_terminal_inequality(N, eps, terminal, grav, x, u, t, parameter=None):
    """Terminal stability constraint |h_stab(x_{N-1})|_inf <= eps on the state of the last stage
    (4 rows; inactive, -1, at the other stages). A state-only constraint: imposing it on
    x_N = f(x_{N-1}, u_{N-1}) instead lets the last input alone satisfy it, which through the
    zero-moment equality means an arbitrarily large vertical force (f_x = f_z (p - c)_x / (p - c)_z).
    With terminal = "dcm"/"dcm0" this is the capturability (stability) constraint of the pendulum:
    the divergent component of the CoM motion relative to the moving contacts vanishes at the end
    of the horizon (up to eps)."""
    if terminal == "dcm_tail":
        # Bounded-solution (stability) condition of the pendulum relative to the contact, with the
        # contact keeping its last acceleration after the horizon (constant-acceleration tail):
        # e = p - c obeys e'' = omega0^2 e - c'', whose bounded solution has e + e'/omega0 = c''/omega0^2.
        # c'' = a t + v omega n (tangential and centripetal). Linear DCM (omega0 from h0 = 0.4 m).
        omega0 = jnp.sqrt(jnp.absolute(grav) / 0.4)
        theta, v, w = x[10], x[11], x[12]
        t_hat = jnp.array([jnp.cos(theta), jnp.sin(theta)])
        n_hat = jnp.array([-jnp.sin(theta), jnp.cos(theta)])
        c_acc = u[0] * t_hat + v * w * n_hat
        h = (x[0:2] - x[6:8]) + (x[3:5] - v * t_hat) / omega0 - c_acc / omega0 ** 2
    else:
        h = _terminal_stability(x[0:3], x[3:6], x[6:9], x[10], x[11], grav, terminal)
    rows = jnp.concatenate([h - eps, -h - eps])
    return jnp.where(t == N - 1, rows, -jnp.ones(4))


def wheeled_dfcip_inequality(mu, fz_min, fz_max, x, u, t, parameter):
    """Stage inequalities g(x, u) <= 0: normal force fz_min <= fz <= fz_max (4), friction pyramid in
    the heading frame (8), input bounds (6). parameter = (a_max, ac_z_max, alpha_max), the bounds of the
    weight phase (a runtime input, passed through the solver's `parameter`)."""
    u_bound = parameter
    theta = x[10]
    ct, st = jnp.cos(theta), jnp.sin(theta)
    def cone(f):
        ft = ct * f[0] + st * f[1]          # along the heading (rolling direction)
        fn = -st * f[0] + ct * f[1]         # along the axle
        return jnp.array([ft - mu * f[2], -ft - mu * f[2], fn - mu * f[2], -fn - mu * f[2]])
    fl, fr = u[3:6], u[6:9]
    ub = jnp.asarray(u_bound)
    return jnp.concatenate([
        jnp.array([fz_min - fl[2], fz_min - fr[2], fl[2] - fz_max, fr[2] - fz_max]),
        cone(fl), cone(fr),
        u[0:3] - ub, -u[0:3] - ub,
    ])
