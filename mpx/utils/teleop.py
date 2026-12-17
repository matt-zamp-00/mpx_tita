"""Joystick-style teleoperation of TITA in MuJoCo with the MPC + WBC (branch `baseline`).

Reproduces in simulation the way the real robot is driven with the DDT remote / keyboard
controller: predefined maneuvers (transform up, transform down, jump, idle) and continuous
commands (forward speed, yaw rate, base roll and pitch, three CoM height levels).
Design decisions: D-19 ... D-23 in docs/DECISIONS.md (thesis repository).

Pieces:
  TeleopCommand  the operator's command and the key bindings (GLFW key codes of the MuJoCo viewer).
  joint_pd       the joint-space PD law of the DDT transform states.
  Teleop         the maneuver state machine, one call per physics step (Teleop.step).
"""
from dataclasses import dataclass, field

import numpy as np

from mpx.utils.tita_maneuvers import CurbClimber, JumpClimber, JumpPlanner

try:
    import glfw
except ImportError:  # headless use
    glfw = None


# --------------------------------------------------------------------------------------------
# DDT transform parameters, copied from ddt_ros2_control/controller/rl_controller/config/tita/
# controllers.yaml (transform_up, transform_down). Joint order and signs are the same in the DDT
# URDF and in mpx/data/tita/tita.xml (left hip roll, hip pitch, knee, wheel, then right).
# See D-22 in docs/DECISIONS.md.
# --------------------------------------------------------------------------------------------
KNEE_MIN = -2.670354  # tita.xml joint_*_leg_3 lower limit; DDT's -2.7 is clipped to it
DDT = dict(
    up_fold_jpos=np.array([0.75, 1.20, KNEE_MIN, 0.0, -0.75, 1.2, KNEE_MIN, 0.0]),
    stand_jpos=np.array([-0.05, 0.9, -2.6, 0.0, 0.05, 0.90, -2.6, 0.0]),
    down_fold_jpos=np.array([0.5, 1.20, KNEE_MIN, 0.0, -0.5, 1.2, KNEE_MIN, 0.0]),
    fold_timer=4.0,          # s per rad of the largest joint displacement
    stand_timer=2.0,         # s
    ff_torque_up=np.array([-20.0, 0.0, -25.0, 0.0, 20.0, 0.0, -25.0, 0.0]),
    kp=np.array([600.0, 80.0, 80.0, 5.0, 600.0, 80.0, 80.0, 5.0]),
    kd_up=np.array([4.0, 4.0, 4.0, 0.5, 4.0, 4.0, 4.0, 0.5]),     # DDT: 8; with the simulated delay 8 vibrates at 80 Hz (D-100)
    kd_down=np.array([4.0, 4.0, 4.0, 0.2, 4.0, 4.0, 4.0, 0.2]),   # DDT: 8, as above
)
WHEELS = np.array([3, 7])


# The drive command (u_ff, q_des, dq_des, kp, kd) equivalent to the last joint PD torque computed here: with the PD in
# the motor drivers (MIT mode, config.drive_pd) the simulation applies this instead of the torque (D-87, D-88).
LAST_PD = None


def _record_pd(q, q_des, kp, kd, ff):
    global LAST_PD
    n = len(q)
    kp_d = np.array(kp, dtype=float).copy()
    kp_d[WHEELS] = 0.0
    ff_d = np.zeros(n) if ff is None else np.array(ff, dtype=float).copy()
    ff_d[WHEELS] = 0.0
    LAST_PD = (ff_d, np.array(q_des if q_des is not None else q, dtype=float).copy(), np.zeros(n), kp_d,
               np.array(kd, dtype=float).copy())


def joint_pd(q, dq, q_des, kp, kd, ff=None):
    """tau = kp (q_des - q) - kd dq + ff; the wheels get damping only (kp = 0, no feedforward),
    as in the DDT transform states."""
    _record_pd(q, q_des, kp, kd, ff)
    tau = kp * (q_des - q) - kd * dq
    if ff is not None:
        tau = tau + ff
    tau[WHEELS] = -kd[WHEELS] * dq[WHEELS]
    return tau


def ramp(q0, q1, t, T):
    s = 1.0 if T <= 0 else min(max(t / T, 0.0), 1.0)
    return (1.0 - s) * q0 + s * q1


def rate_limit(current, target, max_rate, dt):
    return current + float(np.clip(target - current, -max_rate * dt, max_rate * dt))


# --------------------------------------------------------------------------------------------
# Operator command. See D-19 (interface) and D-21 (height levels) in docs/DECISIONS.md.
# --------------------------------------------------------------------------------------------
@dataclass
class TeleopCommand:
    vx: float = 0.0
    wz: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    level: int = 2                                   # index in height_levels, 2 = high
    height_levels: tuple = (0.28, 0.34, 0.40)        # m, CoM above the wheel contacts
    vx_step: float = 0.1
    wz_step: float = 0.2
    rp_step: float = 0.05
    vx_max: float = 2.0                              # m/s, the fastest benchmarked command
    wz_max: float = 1.5                              # rad/s
    roll_max: float = 0.2                            # rad, DDT teleop_command max_roll
    pitch_max: float = 0.4                           # rad, DDT teleop_command max_pitch
    request: str | None = None                       # maneuver asked and not yet taken
    dirty: bool = field(default=True, repr=False)

    @property
    def height(self):
        return self.height_levels[self.level]

    def stop(self):
        self.vx = 0.0
        self.wz = 0.0

    def level_pose(self):
        self.roll = 0.0
        self.pitch = 0.0

    def _clip(self):
        self.vx = float(np.clip(self.vx, -self.vx_max, self.vx_max))
        self.wz = float(np.clip(self.wz, -self.wz_max, self.wz_max))
        self.roll = float(np.clip(self.roll, -self.roll_max, self.roll_max))
        self.pitch = float(np.clip(self.pitch, -self.pitch_max, self.pitch_max))
        self.level = int(np.clip(self.level, 0, len(self.height_levels) - 1))

    # Keys. Almost every letter and the digits 0-4 are render shortcuts of the MuJoCo viewer, so
    # the sticks go on the arrows and on the Insert/Home/PageUp - Delete/End/PageDown block; the
    # maneuvers keep the digits of the DDT keyboard_controller (5 jump, 6 idle, 7 up, 8 down).
    KEYS_HELP = (
        "7 transform up | 8 transform down | 5 jump | 6 idle (passive)",
        "Up/Down vx | Left/Right yaw | Space stop | PgUp/PgDn height level",
        "Home/End pitch | Insert/Delete roll | 9 level the base",
        "F8 one wheel on the curb | F9 level up (second wheel) | F10 jump onto the curb / over the obstacle ahead",
    )

    def key_callback(self, key: int):
        if glfw is None:
            raise RuntimeError("glfw is required for keyboard teleoperation")
        k = glfw
        if key == k.KEY_UP:
            self.vx += self.vx_step
        elif key == k.KEY_DOWN:
            self.vx -= self.vx_step
        elif key == k.KEY_LEFT:
            self.wz += self.wz_step
        elif key == k.KEY_RIGHT:
            self.wz -= self.wz_step
        elif key == k.KEY_SPACE:
            self.stop()
        elif key == k.KEY_PAGE_UP:
            self.level += 1
        elif key == k.KEY_PAGE_DOWN:
            self.level -= 1
        elif key == k.KEY_HOME:
            self.pitch += self.rp_step          # nose down (positive pitch about the lateral axis)
        elif key == k.KEY_END:
            self.pitch -= self.rp_step
        elif key == k.KEY_INSERT:
            self.roll -= self.rp_step
        elif key == k.KEY_DELETE:
            self.roll += self.rp_step           # right side down (positive roll about the heading)
        elif key == k.KEY_9:
            self.level_pose()
        elif key == k.KEY_5:
            self.request = "jump"
        elif key == k.KEY_6:
            self.request = "idle"
        elif key == k.KEY_7:
            self.request = "transform_up"
        elif key == k.KEY_8:
            self.request = "transform_down"
        elif key == k.KEY_F8:
            self.request = "curb_up"
        elif key == k.KEY_F9:
            self.request = "curb_level"
        elif key == k.KEY_F10:
            self.request = "jump_over"
        else:
            return
        self._clip()
        self.dirty = True


# --------------------------------------------------------------------------------------------
# Maneuver state machine.
# --------------------------------------------------------------------------------------------
@dataclass
class TeleopParams:
    # Rate limits of the references sent to the MPC/WBC (D-21): the height command is a ramp, not
    # a step (with height_reference=command the MPC reference is the command itself).
    height_rate: float = 0.15        # m/s, height level changes and stand-up
    rp_rate: float = 0.5             # rad/s, roll/pitch
    # Stand-up handover (D-22): the MPC starts from the CoM height reached by transform_up.
    standup_h_min: float = 0.14      # m, lowest height the reference generator may ask for
    standup_tol: float = 0.01        # m, "W_standup" -> "W" once the CoM is this close to the level
    # Transform down (D-22): the MPC lowers the robot to this height, then the joint PD folds it.
    down_height: float = 0.20        # m
    down_speed_tol: float = 0.05     # m/s, the robot must have stopped first
    # Jump (D-23).
    jump_crouch: float = 0.28        # m, CoM height before the thrust
    jump_acc: float = 5.0            # m/s^2, upward CoM acceleration commanded during the thrust
                                     # (5: 0.22 s of flight, base +7 cm; 7 and 9.81 fall at landing)
    jump_takeoff: float = 0.40       # m, end of the thrust: the knees straighten (limit -0.70 rad,
                                     # a singular leg Jacobian) at a CoM height of ~0.42 m
    jump_knee_stop: float = -0.85    # rad, the thrust also ends when a knee passes this angle
    jump_thrust_max: float = 0.4     # s, the thrust ends at the latest here
    jump_flight_kp: float = 1.0      # scale of the DDT PD gains in flight
    jump_zero_moment: bool = True    # thrust force through the CoM (horizontal CoM acceleration
                                     # = (a + g) (CoM - contact)_xy / h), no pitch spin at takeoff
    jump_k_L: float = 50.0           # 1/s, centroidal angular-momentum feedback in the thrust force
    jump_wheel_weight: float = 0.01  # scale of the WBC wheel-task weights during the thrust: at 1 the
                                     # wheel position tasks win over the CoM task while the legs extend
                                     # and the wheel torque spins the robot up (pitch)
    jump_max_speed: float = 4.2      # m/s, faster jump requests are ignored (tested up to 4 m/s, D-59)
    jump_settle: float = 0.6         # s on the ground after touchdown in "W_standup"


class Teleop:
    """One step per physics step. step() returns ("pd", tau) when the joint PD drives the robot, or
    ("mpc", info) when the MPC + WBC must run, with info = dict(cmd, phase, base_rp, com_z_ref,
    thrust_acc, reset_mpc) for the caller."""

    MODES = ("idle", "transform_up", "standup", "walk", "transform_down",
             "jump_crouch", "jump_thrust", "jump_flight", "jump_land", "jump", "curb_up", "curb_half", "curb_level", "jump_over")

    def __init__(self, command: TeleopCommand, params: TeleopParams = TeleopParams(), dt=0.002,
                 start="folded"):
        self.cmd = command
        self.p = params
        self.dt = dt
        self.mode = "idle" if start == "folded" else "walk"
        self.t_mode = 0.0
        self.q_start = None
        self.fold_T = 0.0
        self.h_ref = command.height
        self.roll = 0.0
        self.pitch = 0.0
        self.reset_mpc = start != "folded"
        self.q_flight = None
        # Whole-body MPC doing the maneuvers (D-59): set by the simulation loop.
        self.wb = None            # dict(N, dt, r, measure(), terrain(xy))
        self.planner = None       # contact schedule of the running maneuver
        self.climber = None
        self.heading = None            # rad, heading held after a climb (D-102)
        self.events = []          # (time, text) log of mode changes
        self.t = 0.0

    # ---- helpers -------------------------------------------------------------------------
    def _enter(self, mode, q=None):
        self.events.append((round(self.t, 3), mode))
        self.mode = mode
        self.t_mode = 0.0
        if q is not None:
            self.q_start = q.copy()
        self.cmd.dirty = True

    def status(self):
        c = self.cmd
        return (f"mode {self.mode}",
                f"vx {c.vx:+.2f}  wz {c.wz:+.2f}  h {c.height:.2f} (level {c.level})  "
                f"roll {c.roll:+.2f}  pitch {c.pitch:+.2f}")

    def _mpc(self, vx, wz, h, phase="W", rp=True, com_z_ref=None, thrust_acc=None):
        reset, self.reset_mpc = self.reset_mpc, False
        base_rp = np.array([self.roll, self.pitch]) if rp else None
        return "mpc", dict(cmd=np.array([vx, 0.0, wz, h]), phase=phase, base_rp=base_rp,
                           com_z_ref=com_z_ref, thrust_acc=thrust_acc, reset_mpc=reset, planner=self.planner)

    # ---- one physics step ----------------------------------------------------------------
    def step(self, q, dq, com_h, com_vz, speed, wheels_in_contact):
        """q, dq: joint positions/velocities (8); com_h: CoM height above the wheel contacts (m);
        com_vz: CoM vertical velocity; speed: forward speed (m/s); wheels_in_contact: number of
        wheels touching the ground (0, 1, 2)."""
        c, p, P = self.cmd, self.p, DDT
        self.t += self.dt
        self.t_mode += self.dt
        req, c.request = c.request, None

        # Requests accepted in each mode (the others are dropped, as on the robot).
        if req == "idle":
            self.planner = self.climber = None
            self._enter("idle")
        elif req == "transform_up" and self.mode == "idle":
            self._enter("transform_up", q)
            self.fold_T = P["fold_timer"] * np.abs(q - P["up_fold_jpos"])[[0, 1, 2, 4, 5, 6]].max()
        elif req == "transform_down" and self.mode == "walk":
            c.stop()
            c.level_pose()
            self._enter("transform_down", q)
            self.q_start = None                       # set when the joint PD fold starts
        elif req == "jump" and self.mode == "walk" and abs(speed) <= p.jump_max_speed + 0.1:
            self._enter("jump_crouch")
        elif req == "curb_up" and self.mode == "walk" and self.wb is not None:
            c.stop()
            c.level_pose()
            self.climber = CurbClimber(self.wb["N"], self.wb["dt"], self.wb["r"], self.wb.get("curb_params"))
            if self.wb.get("curb") is not None:                    # find the curb with the ToF sensors (D-105)
                self.climber.start_search(self.wb["curb"], self.t)
            self._enter("curb_up")
        elif req == "jump_over" and self.mode == "walk" and self.wb is not None:      # D-67
            c.stop()
            c.level_pose()
            self.climber = JumpClimber(self.wb["N"], self.wb["dt"], self.wb["r"], self.wb.get("jump_params"))
            if self.wb.get("curb") is not None:                    # look for the curb with the ToF sensors (D-97)
                self.climber.start_search(self.wb["curb"], self.t)
            else:
                self.climber.plan(self.wb["terrain"], self.wb["measure"]())
            self.events.append((round(self.t, 3), self.climber.info or self.climber.phase))
            self.v_cmd = speed
            if self.climber.phase in ("runup", "search"):
                self._enter("jump_over")
            else:
                self.climber = None
        elif req == "curb_level" and self.mode == "curb_half":
            self.climber.level_up(self.t)
            self._enter("curb_level")

        # Roll/pitch references follow the command with a rate limit (D-20), only while walking.
        target_r, target_p = (c.roll, c.pitch) if self.mode == "walk" else (0.0, 0.0)
        self.roll = rate_limit(self.roll, target_r, p.rp_rate, self.dt)
        self.pitch = rate_limit(self.pitch, target_p, p.rp_rate, self.dt)

        m = self.mode
        if m == "idle":
            # DDT passive state: no position control, joint damping only.
            _record_pd(q, None, np.zeros(len(q)), np.ones(len(q)), None)     # pure damping
            return "pd", -1.0 * dq

        if m == "transform_up":
            # DDT FSMState_TransformUp: fold the legs, then stand on the wheels (joint PD).
            if self.t_mode <= self.fold_T:
                q_des = ramp(self.q_start, P["up_fold_jpos"], self.t_mode, self.fold_T)
            else:
                q_des = ramp(P["up_fold_jpos"], P["stand_jpos"], self.t_mode - self.fold_T, P["stand_timer"])
            if self.t_mode >= self.fold_T + P["stand_timer"] + 0.2:   # DDT: +100 iterations at 500 Hz
                self.h_ref = com_h
                self.reset_mpc = True
                self._enter("standup")
            return "pd", joint_pd(q, dq, q_des, P["kp"], P["kd_up"], P["ff_torque_up"])

        if m == "standup":
            # MPC + WBC, phase "W_standup" (config_tita.py), the height reference rising at
            # height_rate from where transform_up left the CoM to the selected level.
            self.h_ref = rate_limit(self.h_ref, c.height, p.height_rate, self.dt)
            if abs(self.h_ref - c.height) < 1e-9 and abs(com_h - c.height) < p.standup_tol:
                self._enter("walk")
            return self._mpc(0.0, 0.0, self.h_ref, phase="W_standup", rp=False)

        if m == "walk":
            self.h_ref = rate_limit(self.h_ref, c.height, p.height_rate, self.dt)
            if c.vx or c.wz:
                self.heading = None
            kind, out = self._mpc(c.vx, c.wz, self.h_ref)
            out["heading"] = self.heading        # held on top of a curb until the next driving command (D-102)
            return kind, out
        self.heading = None

        if m == "transform_down":
            if self.q_start is None:
                # 1) MPC: stop and lower the CoM to down_height, 2) joint PD fold (DDT).
                self.h_ref = rate_limit(self.h_ref, p.down_height, p.height_rate, self.dt)
                done = (abs(self.h_ref - p.down_height) < 1e-9 and com_h < p.down_height + 0.02
                        and abs(speed) < p.down_speed_tol)
                if done or self.t_mode > 8.0:
                    self.q_start = q.copy()
                    self.t_mode = 0.0
                    self.fold_T = P["fold_timer"] * np.abs(q - P["down_fold_jpos"])[[0, 1, 2, 4, 5, 6]].max()
                return self._mpc(0.0, 0.0, self.h_ref, phase="W_standup", rp=False)
            q_des = ramp(self.q_start, P["down_fold_jpos"], self.t_mode, self.fold_T)
            if self.t_mode >= self.fold_T + 0.2:
                self._enter("idle")
            return "pd", joint_pd(q, dq, q_des, P["kp"], P["kd_down"])

        if m == "jump_crouch":
            # MPC lowers the CoM to jump_crouch (planar commands kept).
            self.h_ref = rate_limit(self.h_ref, p.jump_crouch, 2 * p.height_rate, self.dt)
            if (abs(self.h_ref - p.jump_crouch) < 1e-9 and com_h < p.jump_crouch + 0.01
                    and abs(com_vz) < 0.05) or self.t_mode > 3.0:
                self.z0 = com_h
                if self.wb is not None:
                    self.planner = JumpPlanner(self.wb["N"], self.wb["dt"], self.wb["r"], com_h, acc=p.jump_acc)
                    self._enter("jump")
                    return self._mpc(c.vx, c.wz, self.h_ref)
                self._enter("jump_thrust")
            return self._mpc(c.vx, c.wz, self.h_ref)

        if m == "jump_thrust":
            # WBC with the vertical CoM task replaced by a constant-acceleration push-off
            # (z, vz, az) = (z0 + a t^2 / 2, a t, a); x/y, wheels and orientation from the MPC.
            t, a = self.t_mode, p.jump_acc
            z_ref = np.array([self.z0 + 0.5 * a * t * t, a * t, a])
            if com_h >= p.jump_takeoff or t >= p.jump_thrust_max or max(q[2], q[6]) > p.jump_knee_stop:
                self.q_flight = q.copy()
                self._enter("jump_flight")
            return self._mpc(c.vx, c.wz, self.h_ref, com_z_ref=z_ref,
                             thrust_acc=a if p.jump_zero_moment else None)

        if m == "jump_flight":
            # Ballistic phase: no contact, so no WBC; joint PD holding the takeoff pose (legs
            # extended: the longest stroke to absorb the landing), wheels damped only. Moving the
            # legs in the air would rotate the base (angular momentum is conserved).
            tau = joint_pd(q, dq, self.q_flight, p.jump_flight_kp * P["kp"], P["kd_up"])
            if wheels_in_contact > 0 and self.t_mode > 0.03:
                self.h_ref = min(max(com_h, p.standup_h_min), c.height)
                self.reset_mpc = True
                self._enter("jump_land")
            elif self.t_mode > 1.0:
                self._enter("idle")
            return "pd", tau

        if m == "jump_land":
            # MPC + WBC restarted from the measured state at touchdown (it plans the deceleration),
            # soft weights ("W_standup"), height reference from the touchdown height to the level.
            self.h_ref = rate_limit(self.h_ref, c.height, p.height_rate, self.dt)
            if self.t_mode > p.jump_settle:
                self._enter("walk")
            return self._mpc(c.vx, c.wz, self.h_ref, phase="W_standup", rp=False)

        if m == "jump":          # whole-body MPC: thrust, flight and landing in one schedule (D-59)
            if self.planner.done(self.t):
                self.h_ref, self.planner = com_h, None
                self._enter("walk")
            return self._mpc(c.vx, c.wz, self.h_ref)

        if m == "jump_over":                                  # D-67
            cl = self.climber
            if cl.phase in ("search", "runup", "backup"):
                if round(self.t / self.dt) % 2 == 0:
                    if cl.phase == "search":
                        self.jo_cmd = cl.search(self.wb["measure"](), self.t, c.height)
                        if cl.phase != "search":
                            self.events.append((round(self.t, 3), cl.info or cl.phase))
                    else:
                        cl.refresh(self.wb["measure"])
                        self.jo_cmd = cl.runup(self.wb["measure"](), speed, com_h, self.t)
                vx, wz, h = getattr(self, "jo_cmd", (self.v_cmd, 0.0, cl.p.crouch))
                self.v_cmd = rate_limit(self.v_cmd, vx, 3.0, self.dt)     # m/s^2, run-up acceleration
                self.h_ref = rate_limit(self.h_ref, h, 2 * p.height_rate, self.dt)
                if cl.phase == "jump":
                    self.planner = cl.planner
                    self.events.append((round(self.t, 3), "take-off"))
                elif cl.phase not in ("search", "runup", "backup"):      # aborted, or no curb to jump on found
                    self.events.append((round(self.t, 3), f"aborted {getattr(cl, 'miss', cl.phase)}"))
                    self.climber = None
                    self._enter("walk")
                return self._mpc(self.v_cmd, wz, self.h_ref)
            pl = cl.planner
            if pl.t0 is not None and self.t > pl.t0 + pl.t_touch():            # after touchdown: brake
                self.v_cmd = rate_limit(self.v_cmd, 0.0, cl.p.stop_decel, self.dt)
            if pl.done(self.t):
                f = pl.fl or {}
                self.events.append((round(self.t, 3), "flight " + " ".join(f"{k} {v:.3f}" for k, v in f.items())))
                self.h_ref, self.planner, self.climber = com_h, None, None
                self.cmd.vx = 0.0                        # the operator takes over from a stop command
                self._enter("walk")
            return self._mpc(self.v_cmd, 0.0, self.h_ref)

        if m in ("curb_up", "curb_half", "curb_level"):      # D-58, D-59
            cl = self.climber
            self.h_ref = rate_limit(self.h_ref, cl.p.height, p.height_rate, self.dt)
            vx = wz = 0.0
            if cl.phase in ("look", "approach"):
                if round(self.t / self.dt) % 10 == 0:
                    self.v_app = cl.approach(self.t, self.wb["measure"](), self.wb["terrain"], speed, com_h)
                vx, wz = getattr(self, "v_app", (0.0, 0.0))
                if cl.phase == "no curb":
                    self._enter("walk")
            if cl.phase not in ("look", "approach"):
                self.planner = cl.planner if cl.phase != "no curb" else None
            cl.update(self.t)
            if cl.phase == "half" and m == "curb_up":
                g = self.wb["measure"]().ground
                if abs(g[0] - g[1]) > 0.5 * cl.h:            # one wheel is really on the curb
                    self._enter("curb_half")
                else:                                         # missed the edge: back to driving
                    self.planner = self.climber = None
                    self._enter("walk")
            elif cl.phase == "done":
                self.heading = cl.planner.heading if cl.p.hold_heading else None
                self.planner = self.climber = None
                self._enter("walk")
            return self._mpc(vx, wz, self.h_ref)

        raise RuntimeError(m)
