"""Maneuvers of TITA done by the whole-body MPC through its contact schedule: jump, and climbing a curb
one wheel at a time. See D-58, D-59 in docs/DECISIONS.md (thesis repo).

Both return the schedule dict of tita_step.StepPlanner.schedule, so the MPC itself is unchanged.
"""
from dataclasses import dataclass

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
    v2: float = 0.42               # m/s, forward CoM speed while the rear wheel lifts
    end2: float = 0.20             # m past the edge, CoM at the end
    apex: float = 0.05
    t_swing: float = 0.2
    look_ahead: float = 0.8        # m, how far ahead a curb is looked for
    min_h: float = 0.015           # m, smallest step treated as a curb
    xy_window: tuple = (0.4, 0.85) # swing fractions of the horizontal motion: lift first, then move (D-61)
    xy_window2: tuple = (0.15, 0.8)  # level-up step: early forward motion, its reach is long (D-63)
    t_swing2: float = None         # level-up step: its own swing time; None = t_swing (D-63)
    hold2: bool = False            # level-up step: hold the stance wheel where it lifted off (D-66)
    split_hold: bool = False       # staggered stance: CoM over the stance wheel before the second lift-off (D-53, D-61)


def edge_ahead(terrain, meas, p):
    """Distance from each wheel contact to the first rise of the terrain along the heading, and its height.
    terrain(xy) -> z is privileged information in simulation (D-40). None = no curb."""
    fwd = np.array([np.cos(meas.yaw), np.sin(meas.yaw)])
    d, h = [], []
    for i in range(2):
        s = np.arange(0.0, p.look_ahead, 0.02)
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
        self.phase, self.t_ok = "approach", 0.0

    def approach(self, t, meas, terrain, speed, com_h):
        """(vx, wz) bringing the robot square to the curb at p.stop; plans the first step when there."""
        e = edge_ahead(terrain, meas, self.p)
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
            self._add(t + 0.05, 1, self.p.land1, v_fwd=self.p.v1)
            self.phase = "step1"
        return float(np.clip(1.2 * err, -0.2, 0.3)), float(np.clip(-1.5 * skew, -0.4, 0.4))

    def _add(self, t0, stance, land, **kw):
        sw = 1 - stance
        kw.setdefault("t_swing", self.p.t_swing)
        kw.setdefault("shift_y", self.p.shift_y)
        st = Step(t0, stance, apex=self.p.apex, land_z=self.ground0 + self.h,
                  land_xy=tuple(self.edge[sw] + land * self.fwd), **kw)
        self.planner.steps.append(st)

    def level_up(self, t):
        mid = 0.5 * (self.edge[0] + self.edge[1])
        self._add(t + 0.05, 0, self.p.land2, v_fwd=self.p.v2, com_end=tuple(mid + self.p.end2 * self.fwd),
                  xy_window=self.p.xy_window2, t_swing=self.p.t_swing2 or self.p.t_swing,
                  shift_y=self.p.shift_y if self.p.shift_y2 is None else self.p.shift_y2, hold_stance=self.p.hold2)
        self.phase = "step2"

    def update(self, t):
        last = self.planner.steps[-1] if self.planner.steps else None
        if last is not None and t >= last.t1:
            if self.phase == "step1":
                self.phase = "half"
            elif self.phase == "step2":
                self.planner.open_end = False
                if t >= last.t1 + self.planner.settle:
                    self.phase = "done"
