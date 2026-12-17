"""Maneuvers of TITA done by the whole-body MPC through its contact schedule: jump, and climbing a curb
one wheel at a time. See D-58, D-59 in docs/DECISIONS.md (thesis repo).

Both return the schedule dict of tita_step.StepPlanner.schedule, so the MPC itself is unchanged.
"""
from dataclasses import dataclass, replace

import numpy as np

from mpx.utils.tita_step import Step, StepPlanner, hermite


class JumpPlanner:
    """Thrust at constant CoM acceleration, ballistic flight (both contact flags 0), landing."""

    def __init__(self, N, dt, wheel_radius, z0, acc=5.0, z_takeoff=0.39, z_land=0.34, t_land=0.35, grav=9.81):
        self.N, self.dt, self.r, self.g = N, dt, wheel_radius, grav
        self.z0, self.acc, self.zt, self.zl, self.t_land = z0, acc, z_takeoff, z_land, t_land
        self.t_th = float(np.sqrt(2.0 * (z_takeoff - z0) / acc))
        self.v = acc * self.t_th
        self.t_fl = 2.0 * self.v / grav
        self.t0 = None

    def done(self, t):
        return self.t0 is not None and t >= self.t0 + self.t_th + self.t_fl + self.t_land

    def com(self, s):
        """CoM height above the ground and vertical speed at time s of the maneuver."""
        if s < self.t_th:
            return self.z0 + 0.5 * self.acc * s * s, self.acc * s
        s -= self.t_th
        if s < self.t_fl:
            return self.zt + self.v * s - 0.5 * self.g * s * s, self.v - self.g * s
        return hermite(self.zt, -self.v, self.zl, 0.0, self.t_land, s - self.t_fl)

    def schedule(self, t, meas):
        if self.t0 is None:
            self.t0 = t
            self.ground = float(np.mean(meas.ground))
        s = t - self.t0
        t_touch = self.t_th + self.t_fl
        in_air = self.t_th < s < t_touch
        if in_air and s > self.t_th + 0.5 * self.t_fl and any(meas.on):       # early touchdown: land now
            self.t0 -= t_touch - s
        elif s >= t_touch and s < t_touch + 0.1 and not any(meas.on):         # late touchdown: wait for it
            self.t0 = t - t_touch + 1e-6
        s = t - self.t0
        N1 = self.N + 1
        sk = s + self.dt * np.arange(N1)
        zv = np.array([self.com(x) for x in sk])
        c = np.where((sk > self.t_th) & (sk < t_touch), 0.0, 1.0)
        # Wheels under the CoM, at the leg length of the take-off; lateral positions as measured.
        fwd = np.array([np.cos(meas.yaw), np.sin(meas.yaw)])
        p_sw = np.zeros((N1, 6))
        for i in range(2):
            lat = meas.centres[i, :2] - meas.com[:2]
            lat = lat - np.dot(lat, fwd) * fwd
            p_sw[:, 3 * i:3 * i + 2] = meas.com[:2] + np.outer(self.dt * np.arange(N1), meas.vcom[:2]) + lat
            p_sw[:, 3 * i + 2] = self.ground + zv[:, 0] - self.zt + self.r
        return dict(c=np.stack([c, c], axis=1), zg=np.tile(meas.ground if not in_air else [self.ground] * 2, (N1, 1)),
                    g_com=np.zeros(N1), com_xy=np.zeros((N1, 2)), com_vxy=None, hold=np.zeros((N1, 2)),
                    p_swing=p_sw, com_z=self.ground + zv[:, 0], com_vz=zv[:, 1], theta=None, step_mode=0.0)


@dataclass
class CurbParams:
    height: float = 0.32           # m, CoM height: at 0.40 the legs are too short to stand on two levels
    stop: float = 0.12             # m, distance of the wheel contacts from the edge before the first step
    land1: float = 0.12            # m past the edge, first wheel (0.14 until D-63)
    land2: float = 0.16            # m past the edge, second wheel (0.20 until D-63)
    v1: float = 0.0                # m/s, forward CoM speed during the first step
    shift_y: float = 0.08          # m, lateral sway towards the standing wheel (first step)
    shift_y2: float = 0.06         # m, level-up step: a smaller sway; 0.08 tipped it over at lift-off (D-63). None = shift_y
    v2: float = 0.30               # m/s, forward CoM speed while the rear wheel lifts
    end2: float = 0.20             # m past the edge, CoM at the end
    apex: float = 0.05
    t_swing: float = 0.3           # s (0.2 until D-102)
    ki_stop: float = 0.8           # 1/s^2, integral gain of the approach
    look_ahead: float = 0.8        # m, how far ahead a curb is looked for
    min_h: float = 0.015           # m, smallest step treated as a curb
    xy_window: tuple = (0.4, 0.85) # swing fractions of the horizontal motion: lift first, then move (D-61)
    xy_window2: tuple = (0.25, 0.85)  # level-up step: early forward motion, its reach is long (D-63)
    t_swing2: float = None         # level-up step: its own swing time; None = t_swing (D-63)
    z_window: tuple = (0.4, 0.6)   # both steps: wheel up until, down from (swing fractions, D-100)
    t_shift2: float = None         # level-up step: its own lean time; None = t_shift
    t_shift: float = 0.6           # s, lean over the standing wheel before the lift-off
    track0: float = 0.42           # m, wheel distance after a first small step on the ground, right wheel inwards; None = no such step (D-102)
    track1: float = 0.38           # m, wheel distance after the first wheel is up; None = wheel lands straight ahead
    track2: float = 0.55           # m, wheel distance after the level-up; None = straight ahead
    replan: bool = True           # see tita_step.Step (D-102)
    rear_gap: float = 0.11         # m, rear wheel contact to curb face before the level-up, the robot rolls up to it; None = stays put
    z_lift: float = 0.40           # m, level-up: CoM height above the ground before the rear wheel lifts
    z_stance: float = 0.35         # m, level-up: cap of that height above the curb; None = height, 0.32 (until D-103: too low at 5 cm)
    t_settle0: float = 0.6         # s, pause after that step: the robot rolls back to the stop distance
    hold_heading: bool = True     # after the climb: heading held until the next driving command
    xy_auto: bool = True          # both steps: forward motion starts earlier on a low curb, which the wheel clears sooner
    t_swing0: float = 0.2          # s, apex0 m, shift_y0 m: swing, clearance and sway of the step on the ground
    apex0: float = 0.03
    shift_y0: float = 0.08
    hold2: bool = False            # level-up step: hold the stance wheel where it lifted off (D-66)
    look_time: float = 1.0         # s, with the ToF sensors: first look at the curb, standing still (D-105) ...
    look_max: float = 4.0          # s, ... refused if no curb is found by then
    see_min: float = 0.27          # m, wheels to edge: nearer than this the sensors do not see the edge, the last estimate is kept
    h_range: tuple = (0.042, 0.165)  # m, ToF: other heights are refused; tested on 5-15 cm, false curbs on a flat floor read 3-4 cm (D-105)
    edge_shift: float = 0.0        # m, ToF: the edge is taken this much farther than estimated
    weights: tuple = (("w_swing", 3e4),)   # MPC weights during the climb (1e5 otherwise), D-102
    split_hold: bool = False       # staggered stance: CoM over the stance wheel before the second lift-off (D-53, D-61)


def edge_ahead(terrain, meas, p):
    """Distance from each wheel contact to the first rise of the terrain along the heading, and its height.
    terrain(xy) -> z is privileged information in simulation (D-40). None = no curb."""
    fwd = np.array([np.cos(meas.yaw), np.sin(meas.yaw)])
    d, h = [], []
    for i in range(2):
        s = np.arange(0.0, p.look_ahead, 0.002)       # 0.02 until D-102: the skew came in steps of 0.035 rad, above its 0.03 limit
        z = np.array([terrain(meas.contacts[i, :2] + x * fwd) for x in s]) - meas.ground[i]
        up = np.nonzero(z > p.min_h)[0]
        if len(up) == 0 or up[0] == 0:
            return None
        lo, hi = s[up[0] - 1], s[up[0]]
        for _ in range(6):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if terrain(meas.contacts[i, :2] + mid * fwd) - meas.ground[i] > p.min_h else (mid, hi)
        d.append(hi)
        h.append(float(z[up[0]]))
    return np.array(d), float(np.mean(h))


class CurbClimber:
    """approach -> step 1 -> half (one wheel up, waits) -> step 2 -> done."""

    def __init__(self, N, dt, wheel_radius, params=None):
        self.p = params or CurbParams()
        self.planner = StepPlanner(N, dt, wheel_radius, self.p.height)
        self.planner.pause_hold = self.planner.open_end = True
        self.planner.xy_window = tuple(self.p.xy_window)
        self.planner.split_hold = bool(self.p.split_hold)
        self.planner.weights = dict(self.p.weights)
        self.phase, self.t_ok, self.v_int = "approach", 0.0, 0.0
        self.curb, self.t_look = None, 0.0

    def start_search(self, curb, t):
        """With the ToF sensors (D-105): stand and look first. From the approach on, the curb comes from the estimator;
        the last part, where the sensors do not see the edge, is driven on the wheel odometry."""
        curb.reset()
        self.curb, self.t_look, self.phase = curb, t, "look"

    def looking(self, meas):
        """New ToF frames are used while the edge can be in view."""
        if self.phase == "look":
            return True
        return self.phase == "approach" and float(np.min(self.curb.edge_ahead(meas)[0])) > self.p.see_min

    def approach(self, t, meas, terrain, speed, com_h):
        """(vx, wz) bringing the robot square to the curb at p.stop; plans the first step when there."""
        if self.phase == "look":
            if self.curb.ok and t - self.t_look >= self.p.look_time:
                lo, hi = self.p.h_range
                if not lo <= float(self.curb.best[2]) <= hi:
                    self.phase = "no curb"
                    return 0.0, 0.0
                self.phase = "approach"
            else:
                if t - self.t_look > self.p.look_max:
                    self.phase = "no curb"
                return 0.0, 0.0
        e = edge_ahead(terrain, meas, self.p) if self.curb is None else self.curb.edge_ahead(meas, self.p.edge_shift)
        if e is None:
            self.phase = "no curb"
            return 0.0, 0.0
        (dl, dr), h = e
        self.ground0 = float(np.mean(meas.ground))
        err, skew = 0.5 * (dl + dr) - self.p.stop, (dl - dr) / 0.567
        ready = abs(err) < 0.015 and abs(skew) < 0.03 and abs(speed) < 0.04 and abs(com_h - self.p.height) < 0.01
        self.t_ok = self.t_ok + 0.02 if ready else 0.0
        if self.t_ok > 0.3:
            self.fwd, self.h = np.array([np.cos(meas.yaw), np.sin(meas.yaw)]), h
            self.edge = [meas.contacts[i, :2] + d * self.fwd for i, d in enumerate((dl, dr))]
            if self.p.track0 is None:
                self._step1(t)
            else:                          # wheels closer together first: a slower fall sideways in the climb (D-102)
                self.planner.steps.append(Step(t + 0.05, 0, track=self.p.track0, t_swing=self.p.t_swing0, apex=self.p.apex0,
                                               shift_y=self.p.shift_y0, t_shift=self.p.t_shift, land_z=self.ground0,
                                               replan=self.p.replan))
                self.phase = "narrow"
        # Integral part near the stop point (D-102): a bias of the estimated speed left a constant error of 2 cm, outside
        # the 1.5 cm above, and the climb never started.
        if abs(err) < 0.04:
            self.v_int = float(np.clip(self.v_int + 0.02 * self.p.ki_stop * err, -0.05, 0.05))
        return float(np.clip(1.2 * err + self.v_int, -0.2, 0.3)), float(np.clip(-1.5 * skew, -0.4, 0.4))

    def _step1(self, t):
        self._add(t + 0.05, 1, self.p.land1, v_fwd=self.p.v1, track=self.p.track1)
        self.phase = "step1"

    def _add(self, t0, stance, land, **kw):
        sw = 1 - stance
        kw.setdefault("t_swing", self.p.t_swing)
        kw.setdefault("z_window", tuple(self.p.z_window))
        kw.setdefault("t_shift", self.p.t_shift)
        kw.setdefault("shift_y", self.p.shift_y)
        kw.update(replan=self.p.replan)
        if self.p.xy_auto:
            a = float(np.clip(0.15 + 2.5 * (self.h - 0.05), 0.15, 0.25))
            kw["xy_window"] = (a, a + 0.55)
        st = Step(t0, stance, apex=self.p.apex, land_z=self.ground0 + self.h,
                  land_xy=tuple(self.edge[sw] + land * self.fwd), **kw)
        self.planner.steps.append(st)

    def level_up(self, t):
        mid = 0.5 * (self.edge[0] + self.edge[1])
        self._add(t + 0.05, 0, self.p.land2, v_fwd=self.p.v2, com_end=tuple(mid + self.p.end2 * self.fwd),
                  xy_window=self.p.xy_window2, t_swing=self.p.t_swing2 or self.p.t_swing, t_shift=self.p.t_shift2 or self.p.t_shift,
                  shift_y=self.p.shift_y if self.p.shift_y2 is None else self.p.shift_y2, hold_stance=self.p.hold2, track=self.p.track2, z_lift=self.p.z_lift, z_stance=self.p.z_stance, level=True)
        self.phase = "step2"
        self.planner.creep = None

    def update(self, t):
        last = self.planner.steps[-1] if self.planner.steps else None
        if last is not None and t >= last.t1:
            if self.phase == "narrow":         # roll back to the stop distance, then lift the first wheel (D-102)
                if self.planner.creep is None:
                    self.planner.creep, self.t_creep = (0, self.edge[0] - self.p.stop * self.fwd), t
                if t >= self.t_creep + self.p.t_settle0:
                    self.planner.creep = None
                    self._step1(t)
            elif self.phase == "step1":
                self.phase = "half"
                if self.p.rear_gap is not None:
                    self.planner.creep = (1, self.edge[1] - self.p.rear_gap * self.fwd)
            elif self.phase == "step2":
                self.planner.open_end = False
                if t >= last.t1 + self.planner.settle:
                    self.phase = "done"


# ---- Jumping onto a curb or over an obstacle (D-67) ----------------------------------------------------------

@dataclass
class JumpParams:
    crouch: float = 0.24           # m, CoM height above the ground at the start of the thrust
    acc: float = 6.0               # m/s^2, upward CoM acceleration of the thrust
    z_takeoff: float = 0.39        # m, CoM height at take-off: the knees straighten at ~0.42 m (D-23)
    tuck: float = 0.22             # m, CoM height above the wheel bottoms with the legs pulled up in flight
    t_tuck: float = 0.10           # s, time to pull the legs up after take-off
    t_ext: float = 0.08            # s, time to extend them again before touchdown
    z_land: float = 0.32           # m, CoM height above the landing ground at touchdown (0.30: the knees hit their stop, D-100)
    z_land_low: float = 0.30       # m, the same when z_land leaves too little height (17 cm curb, 10 cm block)
    z_end: float = 0.34            # m, CoM height above the landing ground at the end of the landing
    t_land: float = 0.35           # s, landing (touchdown -> z_end)
    margin: float = 0.03           # m, vertical clearance of the wheel bottoms over the top
    gap: float = 0.03              # m, horizontal clearance of the wheels from the face at the rise
    land_past: float = 0.08        # m, wheel contacts at least this far past the edge at touchdown (curb)
    v_min: float = 0.8             # m/s, slowest run-up; faster when the geometry needs it
    v_max: float = 1.6             # m/s; 19 cm needs 2.0 m/s and fell short in all 4 tries (D-67)
    min_top: float = 0.045         # m, lower rises are not jumped (3 cm: 1 of 12 stopped); 5 cm works with the softer landing (D-100)
    look_ahead: float = 2.5        # m, how far ahead the obstacle is looked for
    min_h: float = 0.015           # m, smallest rise treated as an obstacle
    stop_decel: float = 2.0        # m/s^2, speed command ramp down after the landing
    thrusts: tuple = ((6.0, 0.24), (6.0, 0.22))   # (acc, crouch) tried in order; 0.22 m clears 17 cm (D-67)
    v_pref: float = 1.4            # m/s, a thrust whose run-up is faster than this is passed over for the next
    obstacle_weights: tuple = (("w_swing", 1e4),)  # MPC weights while jumping over an obstacle: wheel tracking
                                   # 1e5 -> 1e4, the body pitched over in the longer flight; on curbs 1e5 stays (D-68)
    tuck_past: bool = False        # obstacle: keep the legs pulled up until the wheels are past its far end (D-68)
    xy_takeoff: bool = False       # in flight: wheel targets keep their take-off offset from the CoM (D-68)
    search_speed: float = 0.3      # m/s, search_wait s standing, search_time s at most: looking for the curb with the
    search_wait: float = 1.0       # ToF sensors (D-97)
    search_time: float = 8.0
    a_runup_tof: float = 1.0       # m/s^2, acceleration measured in the run-ups (a_runup is optimistic): with the ToF
                                   # sensors the room for the run-up is checked with it, and the robot backs up if short
    align_yaw: float = 0.03        # rad, with the ToF sensors the robot faces the curb before it starts to run ...
    align_hold: float = 0.5        # s, ... steadily (the turning has a lag and overshoots) ...
    align_time: float = 6.0        # s, ... for at most this long (it turns slowly)
    a_runup: float = 1.5           # m/s^2, acceleration assumed when checking the run-up length (the command
                                   # ramps at 3 m/s^2; the MPC follows it with a lag)


def profile_ahead(terrain, meas, p):
    """Terrain along the heading from each wheel contact: distance to the first rise, its top height, and
    (for an obstacle that ends within look_ahead) its length and the height behind it. None = nothing ahead.
    Lengths are along the heading; JumpClimber.plan projects them on the normal of the rise.
    terrain(xy) -> z is privileged information in simulation (D-40)."""
    fwd = np.array([np.cos(meas.yaw), np.sin(meas.yaw)])
    g0 = float(np.mean(meas.ground))
    s = np.arange(0.0, p.look_ahead, 0.01)
    d, top, length, after = [], [], [], []
    for i in range(2):
        zi = np.array([terrain(meas.contacts[i, :2] + x * fwd) for x in s]) - g0
        up = np.nonzero(zi > p.min_h)[0]
        if len(up) == 0 or up[0] == 0:
            return None
        k = int(up[0])
        end = np.nonzero(zi[k:] <= p.min_h)[0]
        n = int(end[0]) if len(end) else len(zi) - k
        d.append(s[k])
        top.append(float(np.max(zi[k:k + n])))
        length.append(n * 0.01 if len(end) else None)
        after.append(float(zi[k + n]) if len(end) else float(np.median(zi[k:])))
    if None in length:                                   # rises and stays up (for at least one wheel): a curb
        return dict(d=np.array(d), top=max(top), length=None, after=float(np.mean(after)), fwd=fwd)
    return dict(d=np.array(d), top=max(top), length=float(np.mean(length)), after=float(np.mean(after)), fwd=fwd)


class JumpOverPlanner:
    """Run-up at constant speed, thrust at constant CoM acceleration, ballistic flight with the legs pulled up
    and extended again for touchdown, landing on the ground behind the rise (curb top or floor).

    Times s are measured from the start of the thrust. b(s) is the height of the wheel bottoms above the
    take-off ground, c(s) the CoM height, L(s) = c(s) - b(s) the leg length (CoM above the wheel bottoms)."""

    def __init__(self, N, dt, wheel_radius, p, top, dz_land, length=None, grav=9.81):
        self.N, self.dt, self.r, self.g, self.p = N, dt, wheel_radius, grav, p
        self.top, self.dz, self.length = top, dz_land, length
        self.t_th = float(np.sqrt(2.0 * (p.z_takeoff - p.crouch) / p.acc))
        self.v = p.acc * self.t_th
        # Touchdown: the CoM, falling, reaches dz + z_land (larger root).
        a, b, c = -0.5 * grav, self.v, p.z_takeoff - dz_land - p.z_land
        disc = b * b - 4 * a * c
        self.ok = disc > 0
        if not self.ok:
            return
        self.s_td = (-b - np.sqrt(disc)) / (2 * a)
        sg = np.arange(0.0, self.s_td + 1e-9, 0.001)
        cg = p.z_takeoff + self.v * sg - 0.5 * grav * sg * sg
        Lg = np.array([self.leg(x) for x in sg])
        bg = cg - Lg
        clear = np.nonzero(bg >= top + p.margin)[0]
        self.ok = len(clear) > 0
        if not self.ok:
            return
        self.s_c, self.s_e = sg[clear[0]], sg[clear[-1]]
        # Horizontal: the wheels must be over the rise from s_c on, and past it (curb: on top by land_past;
        # obstacle: beyond its far end) at touchdown (curb) or by s_e (obstacle).
        need = (self.r + p.gap + p.land_past) / (self.s_td - self.s_c) if length is None else \
            (2.0 * (self.r + p.gap) + length) / max(self.s_e - self.s_c, 1e-3)
        self.vx = float(np.clip(max(p.v_min, need), p.v_min, p.v_max))
        self.ok = need <= p.v_max
        # Distance from a wheel contact to the rise at the start of the thrust.
        self.d_trig = self.vx * (self.t_th + self.s_c) + self.r + p.gap
        self.clear_min = float(bg[clear[0]:clear[-1] + 1].min()) if len(clear) else np.nan
        self.t0, self.fl = None, None

    def leg(self, s):
        """Leg length (CoM above the wheel bottoms) in flight: z_takeoff -> tuck -> z_land."""
        p = self.p
        if s < p.t_tuck:
            return hermite(p.z_takeoff, 0.0, p.tuck, 0.0, p.t_tuck, s)[0]
        if s < self.s_td - p.t_ext:
            return p.tuck
        return hermite(p.tuck, 0.0, p.z_land, 0.0, p.t_ext, s - (self.s_td - p.t_ext))[0]

    def summary(self):
        if not self.ok:
            return "infeasible"
        return (f"thrust {self.t_th:.3f} s, vz {self.v:.2f} m/s, touchdown {self.s_td:.3f} s after take-off, wheels over "
                f"{self.top + self.p.margin:.3f} m from {self.s_c:.3f} to {self.s_e:.3f} s, run-up {self.vx:.2f} m/s, "
                f"thrust {self.d_trig:.3f} m before the rise")

    def t_touch(self):
        """Touchdown time from the start of the thrust (planned, or re-planned at take-off)."""
        return self.t_th + self.s_td if self.fl is None else self.fl["s0"] + self.fl["td"]

    def done(self, t):
        return self.t0 is not None and t >= self.t0 + self.t_touch() + self.p.t_land

    def anchor(self, s, meas):
        """Re-plan the flight from the measured CoM at take-off: the flight is ballistic, so this prediction is
        exact, while the thrust leaves the robot lower and slower than planned (the CoM lags its reference).
        The legs are then extended for touchdown when the CoM really reaches the landing height (D-67)."""
        p, g = self.p, self.g
        z, vz = float(meas.com[2]) - self.ground, float(meas.vcom[2])
        L0 = float(meas.com[2] - np.mean(meas.contacts[:, 2]))
        apex = z + max(vz, 0.0) ** 2 / (2 * g)
        zl = min(p.z_land, max(apex - self.dz - 0.01, p.tuck))       # a low jump lands on shorter legs
        td = (vz + np.sqrt(max(vz * vz + 2 * g * (z - self.dz - zl), 0.0))) / g
        t_ext0 = None
        far = getattr(self, "far", None)
        if p.tuck_past and far is not None:
            # Measured: when both wheel centres are r + gap past the far end (horizontal speed is constant).
            v = max(float(np.dot(meas.vcom[:2], self.fwd)), 0.1)
            t_pass = max((self.r + p.gap - float(np.dot(meas.centres[i, :2] - far[i], self.fwd))) / v for i in range(2))
            if t_pass > td - p.t_ext:            # extend after passing: touchdown later, on shorter legs
                t_ext0 = t_pass
                td2 = t_pass + p.t_ext
                zc = z + vz * td2 - 0.5 * g * td2 * td2 - self.dz
                zl = float(np.clip(zc, p.tuck, zl))
                td = (vz + np.sqrt(max(vz * vz + 2 * g * (z - self.dz - zl), 0.0))) / g
                t_ext0 = min(t_ext0, td - 0.02)
        self.fl = dict(s0=s, z=z, vz=vz, L0=L0, td=float(td), zl=zl, apex=apex,
                       t_ext0=t_ext0 if t_ext0 is not None else np.nan)
        self.off = [meas.centres[i, :2] - meas.com[:2] for i in range(2)]

    def com(self, s):
        """CoM height above the take-off ground and its vertical speed at time s."""
        p = self.p
        if s < self.t_th and (self.fl is None or s < self.fl["s0"]):
            return p.crouch + 0.5 * p.acc * s * s, p.acc * s
        if self.fl is None:
            z0, v0, s0, td, zl = p.z_takeoff, self.v, self.t_th, self.s_td, p.z_land
        else:
            f = self.fl
            z0, v0, s0, td, zl = f["z"], f["vz"], f["s0"], f["td"], f["zl"]
        tau = s - s0
        if tau < td:
            return z0 + v0 * tau - 0.5 * self.g * tau * tau, v0 - self.g * tau
        return hermite(self.dz + zl, v0 - self.g * td, self.dz + p.z_end, 0.0, p.t_land, tau - td)

    def leg_fl(self, tau):
        """Leg length in the re-planned flight, tau from the anchor."""
        p, f = self.p, self.fl
        t_ext0 = max(min(p.t_tuck, f["td"]), f["td"] - p.t_ext)
        if np.isfinite(f.get("t_ext0", np.nan)):
            t_ext0 = max(min(p.t_tuck, f["td"]), f["t_ext0"])
        if tau < min(p.t_tuck, t_ext0):
            return hermite(f["L0"], 0.0, p.tuck, 0.0, p.t_tuck, tau)[0]
        if tau < t_ext0:
            return p.tuck
        Ls = hermite(f["L0"], 0.0, p.tuck, 0.0, p.t_tuck, min(t_ext0, p.t_tuck))[0] if t_ext0 < p.t_tuck else p.tuck
        return hermite(Ls, 0.0, f["zl"], 0.0, max(f["td"] - t_ext0, 1e-3), tau - t_ext0)[0]

    def wheel(self, s):
        """Wheel-bottom height above the take-off ground at time s (on the ground: 0 before, dz after)."""
        if s <= self.t_th and (self.fl is None or s < self.fl["s0"]):
            return 0.0
        if s >= self.t_touch():
            return self.dz
        if self.fl is None:
            return self.com(s)[0] - self.leg(s - self.t_th)
        return self.com(s)[0] - self.leg_fl(s - self.fl["s0"])

    def schedule(self, t, meas):
        if self.t0 is None:
            self.t0, self.fl = t, None
            self.ground = float(np.mean(meas.ground))
        s = t - self.t0
        if self.fl is None and s >= self.t_th:
            self.anchor(s, meas)
        t_touch = self.t_touch()
        in_air = self.t_th < s < t_touch
        if in_air and s > self.fl["s0"] + 0.6 * self.fl["td"] and any(meas.on):  # early touchdown: land now
            self.fl["td"] = s - self.fl["s0"]
        elif t_touch <= s < t_touch + 0.1 and not any(meas.on):                  # late touchdown: wait for it
            self.fl["td"] = s - self.fl["s0"] + 1e-6
        t_touch = self.t_touch()
        N1 = self.N + 1
        sk = s + self.dt * np.arange(N1)
        zv = np.array([self.com(x) for x in sk])
        c = np.where((sk > self.t_th) & (sk < t_touch), 0.0, 1.0)
        fwd = np.array([np.cos(meas.yaw), np.sin(meas.yaw)])
        p_sw = np.zeros((N1, 6))
        for i in range(2):
            lat = meas.centres[i, :2] - meas.com[:2]
            lat = lat - np.dot(lat, fwd) * fwd
            if self.p.xy_takeoff and self.fl is not None:
                lat = self.off[i]
            p_sw[:, 3 * i:3 * i + 2] = meas.com[:2] + np.outer(self.dt * np.arange(N1), meas.vcom[:2]) + lat
            p_sw[:, 3 * i + 2] = self.ground + np.array([self.wheel(x) for x in sk]) + self.r
        zg = np.where(sk[:, None] < 0.5 * (self.t_th + t_touch), self.ground, self.ground + self.dz) * np.ones((N1, 2))
        if s < self.t_th:
            zg[0] = meas.ground
        return dict(c=np.stack([c, c], axis=1), zg=zg, g_com=np.zeros(N1), com_xy=np.zeros((N1, 2)), com_vxy=None,
                    hold=np.zeros((N1, 2)), p_swing=p_sw, com_z=self.ground + zv[:, 0], com_vz=zv[:, 1], theta=None,
                    step_mode=0.0,
                    weights=dict(self.p.obstacle_weights) if self.length is not None else None)


class JumpClimber:
    """run-up (crouch, drive square to the rise at the planned speed) -> jump (JumpOverPlanner) -> done."""

    def __init__(self, N, dt, wheel_radius, params=None):
        self.N, self.dt, self.r = N, dt, wheel_radius
        self.p = params or JumpParams()
        self.phase, self.planner, self.info = "scan", None, ""

    def plan(self, terrain, meas):
        pr = profile_ahead(terrain, meas, self.p)
        if pr is None:
            self.phase = "nothing ahead"
            return
        if pr["top"] < self.p.min_top:
            self.phase, self.info = "too low", f"rise {pr['top']:.3f} m: too low to jump, use F8/F9"
            return
        # The run-up goes square to the rise: its normal from the two edge points found along the heading.
        edge = [meas.contacts[i, :2] + d * pr["fwd"] for i, d in enumerate(pr["d"])]
        tang = edge[0] - edge[1]
        n = np.array([tang[1], -tang[0]]) / max(np.linalg.norm(tang), 1e-6)
        self.fwd = n if np.dot(n, pr["fwd"]) > 0 else -n
        self.edge = edge
        if pr["length"] is not None:
            pr["length"] *= abs(float(np.dot(self.fwd, pr["fwd"])))
        # The gentlest thrust whose run-up is not faster than v_pref; deeper crouches only when needed (D-67).
        # Softer landing (longer legs) first, the lower one only when no thrust makes it fit (D-100).
        for z_land, (acc, crouch) in [(z, th) for z in (self.p.z_land, self.p.z_land_low) for th in self.p.thrusts]:
            q = replace(self.p, acc=acc, crouch=crouch, z_land=z_land)
            self.planner = JumpOverPlanner(self.N, self.dt, self.r, q, pr["top"], pr["after"], pr["length"])
            if self.planner.ok and self.planner.vx <= self.p.v_pref:
                break
        self.p = self.planner.p
        self.planner.fwd = self.fwd
        if pr["length"] is not None:
            self.planner.far = [e + pr["length"] * self.fwd for e in edge]
        self.info = (f"{'curb' if pr['length'] is None else 'obstacle %.2f m long' % pr['length']} {pr['top']:.3f} m "
                     f"high: " + self.planner.summary())
        self.phase = "runup" if self.planner.ok else "infeasible"

    # ---- with the ToF sensors (D-97): search, then keep correcting the plan during the run-up ----------------
    def start_search(self, curb, t):
        curb.reset()
        self.curb, self.t_search, self.n_used, self.phase = curb, t, 0, "search"

    def search(self, meas, t, height):
        """(vx, wz, h): drive slowly forward until the estimator accepts a curb, then plan the jump."""
        wait = t - self.t_search < self.p.search_wait                # a first look standing still, always completed
        if self.curb.ok and not wait:
            self.plan(self.curb.terrain, meas)
            self.n_used, self.t_align, self.t_off_yaw = self.curb.n, None, -np.inf
        elif t - self.t_search > self.p.search_time:
            self.phase = "nothing ahead"
        return (0.0 if wait or self.phase != "search" else self.p.search_speed), 0.0, height

    def refresh(self, measure):
        """New curb estimate during the run-up: recompute the edge, the direction and the flight. The thrust chosen
        first is kept (the crouch cannot change on the way)."""
        curb = getattr(self, "curb", None)
        if curb is None or not curb.ok or curb.n == self.n_used:
            return
        self.n_used = curb.n
        keep = (self.phase, self.p, self.planner, self.fwd, self.edge, self.info)
        self.p = replace(self.p, thrusts=((self.p.acc, self.p.crouch),))
        self.plan(curb.terrain, measure())
        if self.phase != "runup":                                    # a worse estimate: go on with the last plan
            _, self.p, self.planner, self.fwd, self.edge, self.info = keep
        self.phase = keep[0]

    def distance(self, meas):
        """Distance from the wheel contacts to the rise along the run-up direction (the nearer wheel)."""
        return min(float(np.dot(self.edge[i] - meas.contacts[i, :2], self.fwd)) for i in range(2))

    def runup(self, meas, speed, com_h, t=0.0):
        """(vx, wz, h) commands of the run-up; switches to "jump" at the take-off distance."""
        pl, p = self.planner, self.p
        d = self.distance(meas)
        heading = np.arctan2(*self.fwd[::-1]) - meas.yaw
        heading = (heading + np.pi) % (2 * np.pi) - np.pi
        tof = getattr(self, "curb", None) is not None                     # D-97
        run = pl.d_trig + pl.vx ** 2 / (2.0 * (p.a_runup_tof if tof else p.a_runup)) + 0.1     # to reach the speed
        if tof and self.phase == "runup" and not getattr(self, "started", False) and d >= run - 0.05:
            self.t_align = t if self.t_align is None else self.t_align
            if abs(heading) > p.align_yaw:
                self.t_off_yaw = t
            if t - max(self.t_off_yaw, self.t_align) < p.align_hold and t - self.t_align < p.align_time:
                return 0.0, float(np.clip(1.2 * heading, -0.5, 0.5)), p.crouch
        if self.phase == "runup" and not getattr(self, "started", False):
            if d < run and not getattr(self, "backed", False):           # too close: back up first
                self.phase = "backup"
            else:
                self.started = True
        if self.phase == "backup":
            if d >= run + 0.05:
                self.backed, self.phase = True, "runup"
                self.started = abs(speed) < 0.05
            return (-0.6 if d < run + 0.05 else 0.0), float(np.clip(2.0 * heading, -0.5, 0.5)), p.crouch
        if not self.started:                                              # stop after backing up, then run
            self.started = abs(speed) < 0.05
            return 0.0, float(np.clip(2.0 * heading, -0.5, 0.5)), p.crouch
        if d <= pl.d_trig:
            ready = abs(speed - pl.vx) < 0.15 and com_h < p.crouch + 0.015 and abs(heading) < 0.08
            self.phase = "jump" if ready else "aborted"
            self.miss = dict(d=d, speed=speed, com_h=com_h, heading=heading)
        return pl.vx, float(np.clip(2.0 * heading, -0.5, 0.5)), p.crouch
