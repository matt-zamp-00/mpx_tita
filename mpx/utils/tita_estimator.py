"""What the real TITA can measure, and a state estimator that uses only that. See D-70 ... D-73 in
docs/DECISIONS.md (thesis repo).

Sensors of the robot (DDT SDK, ddt_ros2_control/hardware/tita_robot/tita_robot.hpp):
  * 8 joints: position, velocity, effort (motor torque)
  * IMU on the base: orientation quaternion (fused on the robot's MCU), angular velocity, acceleration
Nothing else: no base position or linear velocity, no contact sensors, no terrain map.

`Sensors` turns the simulator state into those readings, with white noise, a per-episode bias and a delay
(D-71). `StateEstimator` rebuilds from them the full state the controller needs (D-72):
  * joints, base orientation and base angular velocity: the readings themselves;
  * base linear velocity and height: a linear Kalman filter. Prediction: the accelerometer, rotated to
    the world frame with the IMU orientation. Updates, for every wheel judged to be in contact:
      - velocity: the material point of the wheel at its contact point does not move (rolling without
        slipping), so v_base = -(velocity of that point with the base linear velocity set to zero),
        computed from the gyro and the joint velocities through the leg kinematics;
      - height: ground height under the wheel - base height = vertical offset of the contact point from
        the base, from the leg kinematics.
    Filter state s = [p_base (3), v_base (3), z_ground_left, z_ground_right]; the horizontal position is
    dead reckoning (unobservable, it drifts; the controller does not depend on it);
  * contacts (D-73): the normal force of each wheel from the joint efforts (quasi-static:
    J_leg' f = b_leg - tau_leg, hysteresis). During a maneuver, whose plan may put the wheels in the air, a
    second cue must agree: the wheel's contact point within h_contact of the planned ground. The force alone
    is not enough there: it ignores the legs' inertia, and in flight the legs' accelerations read as +-300 N.
    Each kinematic velocity update also passes a chi-square (Mahalanobis) gate, so a slipping or wrongly
    detected wheel is not fused.
The estimate is written into an MjData of the controller's nominal model, so everything downstream
(process_state, the planners' Meas, the whole-body MPC) reads it exactly as it read the simulator.

Theory: the filter is the linear Kalman filter of legged robots fusing IMU and leg kinematics
[bloesch2012state] in the linear form of [bledt2018cheetah] (base position and velocity + contact
positions), adapted to rolling contacts: the zero-velocity point is the wheel's material contact point and
only the contact heights are kept as states.
"""
from collections import deque
from dataclasses import dataclass

import mujoco
import numpy as np

LEG_DOFS = (np.arange(6, 10), np.arange(10, 14))     # [hip roll, hip pitch, knee, wheel] of each leg in qvel
GRAVITY = np.array([0.0, 0.0, -9.81])


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=float))
    return m.reshape(3, 3)


def rpy_quat(roll, pitch, yaw):
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([roll, pitch, yaw], dtype=float), "XYZ")
    return q


def quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    return out


# --------------------------------------------------------------------------------------------------------
# Sensors (D-71)
# --------------------------------------------------------------------------------------------------------
@dataclass
class SensorParams:
    """Noise (1 sigma, per reading), bias (uniform in +-value, drawn once per episode) and delay.
    PROVISIONAL: typical MEMS-IMU and motor-encoder magnitudes, not measured on the robot (D-71)."""
    q_noise: float = 5e-4          # rad, joint position (encoder resolution scale)
    dq_noise: float = 0.05         # rad/s, joint velocity (differentiated encoder)
    tau_noise: float = 0.5         # N m, effort (motor current)
    gyro_noise: float = 0.01       # rad/s
    gyro_bias: float = 0.005       # rad/s
    acc_noise: float = 0.1         # m/s^2
    acc_bias: float = 0.1          # m/s^2
    rp_noise_deg: float = 0.2      # roll / pitch of the fused orientation, white
    rp_bias_deg: float = 0.5       # roll / pitch offset (mounting, filter), constant
    yaw_drift_deg: float = 0.1     # deg / sqrt(s), random walk of the fused yaw
    delay_steps: int = 1           # physics steps (2 ms at 500 Hz) from measurement to controller


@dataclass
class Reading:
    t: float
    q: np.ndarray        # (8,)
    dq: np.ndarray       # (8,)
    tau: np.ndarray      # (8,)
    quat: np.ndarray     # (4,) w x y z, base orientation in the IMU's world frame
    gyro: np.ndarray     # (3,) base frame
    acc: np.ndarray      # (3,) base frame, specific force (reads +9.81 z at rest)


class Sensors:
    """The real robot's sensor readings, from the simulator, with noise, bias and delay (D-71).
    ideal=True gives exact, undelayed readings (for tests of the estimator alone)."""

    def __init__(self, model, params=None, seed=0, ideal=False):
        self.m, self.p, self.ideal = model, params or SensorParams(), ideal
        self.rng = np.random.default_rng(seed)
        adr = lambda name: int(model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)])
        self.a_gyro, self.a_acc, self.a_quat = adr("local_angvel"), adr("local_linacc"), adr("orientation")

    def reset(self, data):
        p, u = self.p, lambda s, n: self.rng.uniform(-s, s, n)
        self.b_gyro, self.b_acc = u(p.gyro_bias, 3), u(p.acc_bias, 3)
        self.b_rp = np.radians(u(p.rp_bias_deg, 2))
        self.yaw_err = 0.0
        self.buffer = deque(maxlen=max(p.delay_steps, 0) + 1)

    def read(self, data):
        """Reading available to the controller now (measured delay_steps physics steps ago)."""
        s, n, p = data.sensordata, self.rng.standard_normal, self.p
        q, dq, tau = data.qpos[7:].copy(), data.qvel[6:].copy(), data.qfrc_actuator[6:].copy()
        # Orientation and angular velocity at the same instant as the joints: MuJoCo's sensordata is computed
        # before the step's integration, i.e. one step older than qpos / qvel, and that 2 ms of extra attitude
        # lag excites the legs' rocking mode (D-71). The IMU site is the base frame (tita.xml), so the base
        # quaternion and the base-frame angular velocity are what an exact IMU reads. The accelerometer has no
        # such state and is taken from sensordata; it only enters the filter's prediction.
        quat = data.qpos[3:7].copy()
        gyro, acc = data.qvel[3:6].copy(), s[self.a_acc:self.a_acc + 3].copy()
        if not self.ideal:
            dt = self.m.opt.timestep
            self.yaw_err += np.radians(p.yaw_drift_deg) * np.sqrt(dt) * n()
            rp = self.b_rp + np.radians(p.rp_noise_deg) * n(2)
            quat = quat_mul(quat, rpy_quat(rp[0], rp[1], self.yaw_err))      # error in the base frame
            q, dq, tau = q + p.q_noise * n(8), dq + p.dq_noise * n(8), tau + p.tau_noise * n(8)
            gyro = gyro + self.b_gyro + p.gyro_noise * n(3)
            acc = acc + self.b_acc + p.acc_noise * n(3)
        self.buffer.append(Reading(data.time, q, dq, tau, quat, gyro, acc))
        return self.buffer[0] if not self.ideal else self.buffer[-1]


# --------------------------------------------------------------------------------------------------------
# Estimator (D-72, D-73)
# --------------------------------------------------------------------------------------------------------
@dataclass
class EstimatorParams:
    """Kalman filter noise and contact detection thresholds. PROVISIONAL (D-72, D-73)."""
    sigma_acc: float = 1.0          # m/s^2, process noise of the base acceleration (sensor noise + bias)
    sigma_p: float = 1e-3           # m / sqrt(s), process noise of the base position
    sigma_zg: float = 0.05          # m / sqrt(s), ground height random walk at rest ...
    sigma_zg_speed: float = 0.3     # ... plus this times the horizontal speed (terrain passes under the wheel)
    sigma_v_meas: float = 0.1       # m/s, kinematic base velocity (joint noise, slip, contact-point error)
    sigma_h_meas: float = 0.01      # m, kinematic height (orientation error x leg length)
    sigma_zupt: float = 0.05        # m/s, zero-velocity update in the joint-space routines
    f_on: float = 30.0              # N, contact if the estimated normal force rises above this ...
    f_off: float = 15.0             # ... and no contact once it falls below this (hysteresis)
    h_contact: float = 0.015        # m, contact point at most this far from the expected ground ...
    h_contact_swing: float = 0.01   # ... and this far for a wheel the plan has in swing (touchdown)
    gate_chi2: float = 16.27        # Mahalanobis^2 gate of a 3-D velocity update (chi-square, 3 dof, p = 0.001)
    sigma_zg_touchdown: float = 0.05  # m, ground uncertainty reset when a wheel lands after a flight


class StateEstimator:
    """Full state of the robot from `Reading`s only. model: the controller's nominal model (no payload
    or other perturbation is known to it, as in D-07)."""

    def __init__(self, model, cfg, params=None):
        self.m, self.cfg, self.p = model, cfg, params or EstimatorParams()
        self.d = mujoco.MjData(model)
        name = lambda kind, n: mujoco.mj_name2id(model, kind, n)
        self.base = name(mujoco.mjtObj.mjOBJ_BODY, cfg.base_body_name)
        self.wheels = [name(mujoco.mjtObj.mjOBJ_BODY, n) for n in cfg.body_name]
        self.r = float(cfg.wheel_radius)
        self._jp, self._jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        self._bias = np.zeros(model.nv)

    # ---- kinematics on the current estimate ---------------------------------------------------------
    def _set(self, p, quat, q, v, gyro, dq):
        d = self.d
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = p, quat, q
        d.qvel[:3], d.qvel[3:6], d.qvel[6:] = v, gyro, dq
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        mujoco.mj_comVel(self.m, d)

    def _contact_points(self):
        """Lowest point of each wheel circle (as tita_wb.Model.contact_points) and its material-point
        Jacobian (3, nv)."""
        pts, jacs = [], []
        for b in self.wheels:
            a = self.d.xmat[b].reshape(3, 3)[:, 2]
            w = np.array([0.0, 0.0, -1.0]) + a * a[2]
            pt = self.d.xpos[b] + self.r * w / (np.linalg.norm(w) + 1e-12)
            mujoco.mj_jac(self.m, self.d, self._jp, self._jr, pt, b)
            pts.append(pt)
            jacs.append(self._jp.copy())
        return pts, jacs

    def normal_forces(self, jacs, tau):
        """Contact force of each wheel from the joint efforts, quasi-static (leg accelerations ignored):
        J_leg' f = b_leg - tau_leg, least squares (4 equations: 3 leg joints + wheel). D-73."""
        mujoco.mj_rne(self.m, self.d, 0, self._bias)            # Coriolis, centrifugal, gravity
        f = np.zeros((2, 3))
        for i, dofs in enumerate(LEG_DOFS):
            J = jacs[i][:, dofs]                                 # (3, 4)
            f[i] = np.linalg.lstsq(J.T, self._bias[dofs] - tau[dofs - 6], rcond=None)[0]
        return f

    # ---- filter ---------------------------------------------------------------------------------------
    def reset(self, reading):
        """Start at rest, horizontal position 0, the lower wheel's contact point at height 0."""
        self.t = reading.t
        self._set(np.zeros(3), reading.quat, reading.q, np.zeros(3), reading.gyro, reading.dq)
        pts, _ = self._contact_points()
        z0 = -min(pt[2] for pt in pts)
        self.s = np.array([0.0, 0.0, z0, 0.0, 0.0, 0.0, pts[0][2] + z0, pts[1][2] + z0])
        self.P = np.diag([1e-6, 1e-6, 1e-4, 1e-2, 1e-2, 1e-2, 1e-4, 1e-4])
        self.contact = np.array([True, True])
        self.force_on = np.array([True, True])
        self.forces = np.zeros((2, 3))
        self.t_off = np.zeros(2)                 # time each wheel has been without contact
        self.td_due = np.zeros(2, bool)          # the plan's touchdown of this wheel has come, not yet detected (D-82)
        self.rejected = 0                        # velocity updates refused by the gate
        self.n_reject_run = 0                    # consecutive refused steps
        self._finish(reading)
        return self

    def _kf_update(self, H, y, sigma, gate=None):
        S = H @ self.P @ H.T + sigma ** 2 * np.eye(len(y))
        S_inv = np.linalg.inv(S)
        e = y - H @ self.s
        if gate is not None and float(e @ S_inv @ e) > gate:
            self.rejected += 1
            return False
        K = self.P @ H.T @ S_inv
        self.s = self.s + K @ e
        self.P = (np.eye(8) - K @ H) @ self.P
        return True

    def update(self, reading, stationary=False, ground_hint=None, planned_contact=None):
        """One estimator step with the newest reading. stationary: the robot is held still by the
        joint-space routines (idle, transform): zero-velocity update when no wheel bears load.
        ground_hint: (2,) expected ground height under each wheel (the plan's, during a maneuver) or None.
        planned_contact: (2,) the plan's contact flags now (1 contact, 0 swing) or None."""
        p, dt = self.p, max(reading.t - self.t, 1e-4)
        self.t = reading.t
        R = quat_to_mat(reading.quat)
        # Predict with the accelerometer.
        a = R @ reading.acc + GRAVITY
        F = np.eye(8)
        F[0:3, 3:6] = dt * np.eye(3)
        self.s[0:3] += self.s[3:6] * dt + 0.5 * a * dt * dt
        self.s[3:6] += a * dt
        speed = float(np.hypot(*self.s[3:5]))
        q_zg = (p.sigma_zg + p.sigma_zg_speed * speed) ** 2 * dt
        Q = np.diag([p.sigma_p ** 2 * dt] * 3 + [(p.sigma_acc * dt) ** 2] * 3 + [q_zg] * 2)
        self.P = F @ self.P @ F.T + Q
        # Leg kinematics at the predicted base position, base linear velocity 0.
        self._set(self.s[0:3], reading.quat, reading.q, np.zeros(3), reading.gyro, reading.dq)
        pts, jacs = self._contact_points()
        self.forces = self.normal_forces(jacs, reading.tau)
        fz = self.forces[:, 2]
        self.force_on = np.where(self.force_on, fz > p.f_off, fz > p.f_on)
        if ground_hint is None:
            contact = self.force_on.copy()
        else:
            swing = np.zeros(2, bool) if planned_contact is None else np.asarray(planned_contact) < 0.5
            tol = np.where(swing, p.h_contact_swing, p.h_contact)
            near = np.array([abs(pts[i][2] - ground_hint[i]) < tol[i] for i in range(2)])
            # Touchdown latch (D-82): once the plan has a wheel back in contact after a flight, the height cue
            # no longer vetoes it. The height cue is there to reject the legs' inertia read as force in flight;
            # at the planned touchdown the estimate has drifted for the whole flight (no kinematic update), so
            # comparing it with the planned ground would refuse the real landing and keep the filter blind.
            # Hysteresis: the height cue decides whether a contact may start; an established contact is kept
            # while the force stays above f_off (the drifted estimate would otherwise drop it again).
            planned_on = ~swing
            self.td_due = (self.td_due | (planned_on & (self.t_off > 0.1))) & ~self.contact
            contact = self.force_on & (near | self.td_due | self.contact)
        for i in range(2):
            if contact[i] and self.t_off[i] > 0.1:               # contact after >0.1 s without: re-anchor its ground
                self.s[6 + i] = pts[i][2]
                self.P[6 + i, :], self.P[:, 6 + i] = 0.0, 0.0
                self.P[6 + i, 6 + i] = p.sigma_zg_touchdown ** 2
            self.t_off[i] = 0.0 if contact[i] else self.t_off[i] + dt
        self.contact = contact
        refused = False
        for i in np.flatnonzero(self.contact):
            u = jacs[i] @ self.d.qvel                            # contact point velocity without base translation
            H = np.zeros((3, 8))
            H[:, 3:6] = np.eye(3)
            refused |= not self._kf_update(H, -u, p.sigma_v_meas, gate=p.gate_chi2)
            # height update of D-72, every step for every wheel in contact. Until 2026-12-10 these lines were
            # indented under the gate reset below and ran only after 0.1 s of refused velocity updates (D-82).
            H = np.zeros((1, 8))
            H[0, 2], H[0, 6 + i] = -1.0, 1.0                     # z_ground_i - p_z = offset of the contact point
            self._kf_update(H, np.array([pts[i][2] - self.s[2]]), p.sigma_h_meas)
        # The gate must not lock out a filter that has drifted: after 0.1 s of refusals with a wheel on the
        # ground, the velocity uncertainty is reset so the kinematics are accepted again.
        self.n_reject_run = self.n_reject_run + 1 if refused else 0
        if self.n_reject_run * dt > 0.1:
            self.P[3:6, :], self.P[:, 3:6] = 0.0, 0.0
            self.P[3:6, 3:6] = 0.25 * np.eye(3)
            self.n_reject_run = 0
        if stationary and not self.contact.any():
            H = np.zeros((3, 8))
            H[:, 3:6] = np.eye(3)
            self._kf_update(H, np.zeros(3), p.sigma_zupt)
        self._finish(reading)

    def _finish(self, reading):
        self._set(self.s[0:3], reading.quat, reading.q, self.s[3:6], reading.gyro, reading.dq)
        self.reading = reading

    # ---- outputs -------------------------------------------------------------------------------------
    @property
    def qpos(self):
        return self.d.qpos.copy()

    @property
    def qvel(self):
        return self.d.qvel.copy()

    @property
    def ground(self):
        """Estimated ground height under each wheel (filter states)."""
        return self.s[6:8].copy()
