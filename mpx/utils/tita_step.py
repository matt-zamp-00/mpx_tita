"""Step scheduler of the whole-body MPC of TITA: contact schedule, lateral CoM sway, swing trajectory and
foot placement. See D-40 ... D-43 in docs/DECISIONS.md (thesis repo) and docs/STEPPING_PLAN.md.

Why a sway and not a static weight shift (D-41): with both wheels on the ground, the wheels cannot
move sideways (rolling without side-slip), so the CoM can be shifted laterally only by tilting the
legs and the base as a parallelogram: at most ~0.12 m from the centre (kinematic check, D-41), while
the stance wheel is 0.28 m from it. The CoM therefore cannot be put over the stance wheel before the
lift-off. As in the lateral motion of a point-foot biped, the step uses the dynamics of the linear
inverted pendulum (LIP) [Kajita et al. 2001] about the stance contact: in double support the CoM is
given a lateral velocity towards the stance wheel; during the swing it rises towards the stance
wheel, stops and falls back (never over it), and the swing wheel lands before it has fallen far.

Lateral coordinate e = (p_com - p_stance) . n, n = horizontal unit vector from the stance contact to
the swing contact at the start of the step; omega = sqrt(g / h). Swing of duration T, symmetric:
    e(tau) = e_min cosh(omega (tau - T/2)),    e_min = e0 / cosh(omega T / 2)
    lift-off state: e(0) = e0, de/dt(0) = -e0 omega tanh(omega T / 2)
Double support before the swing ("shift", duration Ts): cubic Hermite from the CoM at the start
(e_a, 0) to the lift-off state (e0, de0), with e0 = e_a - shift_y; after the swing ("unshift"):
Hermite from the touchdown state (e0, -de0) to the midpoint of the new contacts at rest.

Where to put the wheel (the "footstep planner", D-43): on a given point (in place, or on a curb) plus,
optionally, the capture-point correction [Pratt et al. 2006; Englsberger et al. 2015]: during the
swing, the LIP predicts the capture point xi = e + de/omega at the touchdown time from the measured
CoM state; the landing point moves along n (and forward) by k_cp times its deviation from the
planned one. With k_cp = 1 this is the classic capture-point stepping rule.
"""
from dataclasses import dataclass, field

import numpy as np


def hermite(p0, v0, p1, v1, T, tau):
    """Cubic Hermite from (p0, v0) at 0 to (p1, v1) at T; returns (p, dp/dt) at tau in [0, T]."""
    s = np.clip(tau / T, 0.0, 1.0)
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    d00, d10, d01, d11 = 6 * s**2 - 6 * s, 3 * s**2 - 4 * s + 1, -6 * s**2 + 6 * s, 3 * s**2 - 2 * s
    p = h00 * p0 + h10 * T * v0 + h01 * p1 + h11 * T * v1
    v = (d00 * p0 + d10 * T * v0 + d01 * p1 + d11 * T * v1) / T
    return p, v


def smooth(s):
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


@dataclass
class Meas:
    """Measured quantities at the time of a solve (world frame)."""
    contacts: np.ndarray           # (2, 3) wheel contact points (lowest point of each wheel)
    centres: np.ndarray            # (2, 3) wheel centres
    ground: np.ndarray             # (2,) ground height under each wheel (privileged terrain in simulation)
    com: np.ndarray                # (3,) CoM position
    vcom: np.ndarray               # (3,) CoM velocity
    yaw: float = 0.0               # base heading (rad)
    on: tuple = (True, True)       # wheel touches the ground


@dataclass
class Step:
    t0: float
    stance: int                    # 0 left, 1 right
    t_shift: float = 0.6
    t_swing: float = 0.3
    t_unshift: float = 0.6
    shift_y: float = 0.08          # lateral CoM shift towards the stance wheel in double support (m)
    apex: float = 0.05             # wheel clearance above max(lift-off, landing ground) (m)
    land_xy: tuple = None          # landing contact point (world xy); None = lift-off point
    track: float = None            # lateral distance of the landing point from the stance wheel (m); None = land_xy as given (D-102)
    land_z: float = None           # ground at the landing point; None = lift-off ground
    v_fwd: float = 0.0             # forward CoM speed at lift-off and during the swing (m/s), see D-58
    com_end: tuple = None          # CoM xy at the end of the step (forward part used); None = new contact midpoint
    xy_window: tuple = None        # swing fractions of the horizontal motion; None = StepPlanner.xy_window (D-63)
    z_window: tuple = (0.4, 0.6)   # swing fractions at which the wheel has reached its apex / starts down (D-100)
    level: bool = False            # after this step both wheels are on the same level: side by side again (D-102)
    replan: bool = False           # swing: sideways CoM path from the measured state (uncontrollable on one wheel), not the plan (D-102)
    z_lift: float = None           # m, CoM height above the lower wheel's ground reached before the lift-off; None = old target (D-102)
    z_stance: float = None         # m, cap of that height above the stance wheel's ground; None = StepPlanner.height (D-103)
    td: object = None              # sideways CoM state (e, de) predicted for, then frozen at, the touchdown (replan)
    hold_stance: bool = False      # from lift-off to the step's end, the stance wheel is held (w_hold) where it lifted off (D-66)
    stance_c: object = None        # stance wheel centre latched at lift-off (hold_stance)
    latch: dict = field(default_factory=dict)
    land: dict = field(default_factory=dict)   # current landing estimate (capture-point correction)

    @property
    def t_lift(self):
        return self.t0 + self.t_shift

    @property
    def t_land(self):
        return self.t_lift + self.t_swing

    @property
    def t1(self):
        return self.t_land + self.t_unshift

    def phase(self, t):
        if t < self.t0 or t >= self.t1:
            return None
        return "shift" if t < self.t_lift else ("swing" if t < self.t_land else "unshift")


class StepPlanner:
    def __init__(self, N, dt, wheel_radius, height, k_cp=0.0, steps=(), grav=9.81, track_width=0.567):
        self.N, self.dt, self.r = N, dt, wheel_radius
        self.height = height                       # CoM height above the support ground
        self.omega = float(np.sqrt(grav / height))
        self.k_cp = k_cp
        self.steps = list(steps)
        self.track_width = track_width             # nominal distance between the wheel contacts
        self.heading = None                        # heading held during the step sequence (D-42)
        self.step_mode = True                      # posture terms off during the sequence (D-42)
        self.touchdown_depth = 0.01                # swing target ends this far below the ground (D-42)
        # Settle phase after the last step (D-46): heading hold and observer freeze continue, and the
        # posture terms come back linearly (step_mode 1 -> 0) over this time. 0 = old behaviour.
        self.settle = 1.0
        # Swing fractions over which the wheel moves horizontally. (0.4, 0.85) = only once it is at its
        # top height, so it cannot reach a curb edge on the way up (D-61).
        self.xy_window = (0.15, 0.8)
        # Position hold of a step sequence (D-48): the landing point is moved along the forward axis
        # so that the new support midpoint returns to the midpoint at the start of the sequence; the
        # fore-aft offset between the two wheels is capped at this value (m). 0 = off.
        self.pos_hold_max = 0.0
        self.anchor = None
        # Staggered stance (D-53): with one wheel ahead of the other (a step onto a curb), hold both
        # wheels where they are in double support, and bring the CoM over the stance wheel before the
        # other one lifts. Active only if the wheels are more than min_split apart fore-aft.
        self.split_hold = False
        self.min_split = 0.08
        self.held = None
        # Position hold between steps and after the last one (D-58): CoM target over the midpoint of the
        # support where the last step landed. Without it the robot only holds zero speed, and drifts off a curb.
        self.pause_hold = False
        self.hold_xy = None
        self.weights = None            # MPC weights of this maneuver (D-102)
        self.creep = None              # (wheel, point): pause with this wheel's contact at the point, along the heading (D-102)
        self.open_end = False          # stay in the sequence after the last step (one wheel on a curb, D-59)

    # ---------------------------------------------------------------------------------------------
    def _frame(self, st, t_now, meas):
        """Measured values a step depends on, frozen at the first solve at or after its start."""
        if st.latch:
            return st.latch
        S = meas.contacts[st.stance, :2].copy()
        W = meas.contacts[1 - st.stance, :2].copy()
        n = (W - S) / np.linalg.norm(W - S)
        f = np.array([-n[1], n[0]])
        if np.dot(f, [np.cos(meas.yaw), np.sin(meas.yaw)]) < 0:   # forward axis along the heading
            f = -f
        fwd = np.array([np.cos(meas.yaw), np.sin(meas.yaw)])
        if abs(float(np.dot(W - S, fwd))) > self.min_split:
            # Staggered stance (D-53, D-59): the line between the contacts is diagonal, but the wheels roll
            # along the heading; sway along the base's lateral axis, forward along the heading.
            f, lat_n = fwd, np.array([-fwd[1], fwd[0]])
            n = lat_n * (np.sign(np.dot(W - S, lat_n)) or 1.0)
        com0 = meas.com[:2].copy()
        e_a = float(np.dot(com0 - S, n))
        e0 = e_a - st.shift_y
        w, T = self.omega, st.t_swing
        # Default landing point (D-43): the nominal track width from the stance contact, along the
        # base's lateral axis at the start of the step, so that the stance width and a yaw drift do
        # not accumulate over several steps (landing back on the lift-off point lets both drift).
        lat_axis = np.array([-np.sin(meas.yaw), np.cos(meas.yaw)])
        side = np.sign(np.dot(W - S, lat_axis)) or 1.0
        W_nom = S + side * self.track_width * lat_axis
        if self.anchor is None:
            self.anchor = dict(mid=0.5 * (S + W), fwd=np.array([np.cos(meas.yaw), np.sin(meas.yaw)]))
        if self.pos_hold_max > 0.0 and st.land_xy is None:     # D-48
            fa = self.anchor["fwd"]
            skew = np.clip(2.0 * float(np.dot(self.anchor["mid"] - S, fa)), -self.pos_hold_max, self.pos_hold_max)
            W_nom = W_nom + skew * fa
        lat = dict(S=S, W=W, n=n, W_nom=W_nom, out=side * lat_axis, f=f, f0=float(np.dot(com0 - S, f)), e_a=e_a, e0=e0,
                   de0=-e0 * w * np.tanh(w * T / 2), e_min=e0 / np.cosh(w * T / 2),
                   lift=meas.centres[1 - st.stance].copy(), lift_ground=float(meas.ground[1 - st.stance]),
                   stance_ground=float(meas.ground[st.stance]))
        if t_now >= st.t0:
            st.latch = lat
        return lat

    def _landing(self, st, lat, t_now, meas):
        """Landing contact point (xy) and ground height; capture-point correction during the swing."""
        land_xy = np.asarray(st.land_xy, float) if st.land_xy is not None else lat["W_nom"].copy()
        if st.track is not None:       # the stance width is a step variable: it sets how fast the robot falls sideways (D-102)
            land_xy = land_xy + (st.track - float(np.dot(land_xy - lat["S"], lat["out"]))) * lat["out"]
        land_z = st.land_z if st.land_z is not None else lat["lift_ground"]
        if st.latch and t_now < st.t_land:     # sideways state at touchdown: from the measured state once in the air
            if t_now >= st.t_lift:
                w = float(np.sqrt(9.81 / np.clip(meas.com[2] - lat["stance_ground"], 0.2, 0.5)))
                e, de, tr = float(np.dot(meas.com[:2] - lat["S"], lat["n"])), float(np.dot(meas.vcom[:2], lat["n"])), st.t_land - t_now
                st.now = (t_now, e, de, w)
                st.td = (e * np.cosh(w * tr) + de / w * np.sinh(w * tr), e * w * np.sinh(w * tr) + de * np.cosh(w * tr))
        if self.k_cp > 0.0 and st.t_lift <= t_now < st.t_land:
            w = self.omega
            tr = st.t_land - t_now
            rel = meas.com[:2] - lat["S"]
            e, de = float(np.dot(rel, lat["n"])), float(np.dot(meas.vcom[:2], lat["n"]))
            fw, dfw = float(np.dot(rel, lat["f"])), float(np.dot(meas.vcom[:2], lat["f"]))
            ch, sh = np.cosh(w * tr), np.sinh(w * tr)
            # LIP prediction of the capture point at touchdown vs the planned one
            xi_e = (e * ch + de / w * sh) + (e * w * sh + de * ch) / w
            xi_f = (fw * ch + dfw / w * sh) + (fw * w * sh + dfw * ch) / w
            xi_e_plan = lat["e0"] - lat["de0"] / w
            xi_f_plan = lat["f0"]
            land_xy = land_xy + self.k_cp * ((xi_e - xi_e_plan) * lat["n"] + (xi_f - xi_f_plan) * lat["f"])
        st.land = dict(xy=land_xy, z=land_z)
        return land_xy, land_z

    def _swing_point(self, st, lat, land_xy, land_z, s):
        """Wheel-centre target at swing fraction s: lift, move, lower (vertical first, so that the
        wheel clears a curb edge before it moves over it)."""
        p0 = lat["lift"]
        # The target ends slightly below the ground, so a tracking lag does not leave the wheel in the
        # air at the scheduled touchdown (the rolling equality takes over from then on).
        p1 = np.array([land_xy[0], land_xy[1], land_z + self.r - self.touchdown_depth])
        z_top = max(p0[2], p1[2] + self.touchdown_depth) + st.apex
        up, down = st.z_window
        if s < up:
            z = p0[2] + (z_top - p0[2]) * smooth(s / up)
        elif s < down:
            z = z_top
        else:
            z = z_top + (p1[2] - z_top) * smooth((s - down) / (1.0 - down))
        a, b = st.xy_window or self.xy_window
        xy = p0[:2] + (p1[:2] - p0[:2]) * smooth((s - a) / (b - a))
        return np.array([xy[0], xy[1], z])

    def _com(self, st, lat, ph, tau, land_xy):
        """CoM xy target and velocity of the sway (module docstring)."""
        w, n, f, S = self.omega, lat["n"], lat["f"], lat["S"]
        # Double-support parts at constant lateral acceleration (Hermite of duration 2 de / v, which is
        # p0 + dp s^2), so the CoM never moves the wrong way; the rest of the phase holds still.
        t_acc = min(2.0 * abs(lat["e_a"] - lat["e0"]) / max(abs(lat["de0"]), 1e-6), st.t_shift, st.t_unshift)
        # Staggered stance: over the stance wheel at lift-off, or it has to roll back under the CoM.
        f_lift = 0.0 if self.split_hold and abs(float(np.dot(lat["W"] - S, f))) > self.min_split else lat["f0"]
        if ph == "shift":
            t_hold = st.t_shift - t_acc
            if tau < t_hold:
                e, de = lat["e_a"], 0.0
            else:
                e, de = hermite(lat["e_a"], 0.0, lat["e0"], lat["de0"], t_acc, tau - t_hold)
            if st.v_fwd:         # run-up over the last t_up of the shift: the front wheel need not roll back under the CoM
                t_up = min(st.v_fwd / 2.0, st.t_shift)
                s_ = max(tau - (st.t_shift - t_up), 0.0)
                fw, dfw = f_lift + 0.5 * st.v_fwd / t_up * s_**2, st.v_fwd / t_up * s_
            else:
                fw, dfw = hermite(lat["f0"], 0.0, f_lift, 0.0, st.t_shift, tau)
        # Forward (along f): from the start to the new contact midpoint over the swing and the
        # double support after it. A forward target held during the swing made the MPC roll the
        # stance wheel backwards to compensate the swing leg's mass moving forward (curb step, D-43).
        mid = 0.5 * (S + land_xy)
        f_mid = float(np.dot((mid if st.com_end is None else np.asarray(st.com_end, float)) - S, f))
        f_up = f_lift + (0.5 * st.v_fwd * min(st.v_fwd / 2.0, st.t_shift) if st.v_fwd else 0.0)
        T_f = st.t_swing + st.t_unshift
        if ph == "shift":
            pass                 # e, fw set above. Was overwritten by the branch below until D-61 (bug since D-43)
        elif ph == "swing":
            x = w * (tau - st.t_swing / 2)
            e, de = lat["e_min"] * np.cosh(x), lat["e_min"] * w * np.sinh(x)
            if st.replan and st.td is not None:
                tn, en, den, wn = st.now
                x = max(wn * (st.t_lift + tau - tn), 0.0)
                e, de = en * np.cosh(x) + den / wn * np.sinh(x), en * wn * np.sinh(x) + den * np.cosh(x)
            fw, dfw = hermite(f_up, st.v_fwd, f_mid, 0.0, T_f, tau)
        else:
            e_mid = float(np.dot(mid - S, n))
            e1, de1 = st.td if st.replan and st.td is not None else (lat["e0"], -lat["de0"])
            t_dec = float(np.clip(2.0 * abs(e_mid - e1) / max(abs(de1), 1e-6), 0.15 if st.replan else 0.0, st.t_unshift))
            e, de = hermite(e1, de1, e_mid, 0.0, t_dec, tau) if tau < t_dec else (e_mid, 0.0)
            fw, dfw = hermite(f_up, st.v_fwd, f_mid, 0.0, T_f, st.t_swing + tau)
        return S + e * n + fw * f, de * n + dfw * f

    # ---------------------------------------------------------------------------------------------
    def done(self, t):
        return all(t >= st.t1 for st in self.steps)

    def schedule(self, t_now, meas):
        N1 = self.N + 1
        c = np.ones((N1, 2))
        zg = np.tile(meas.ground, (N1, 1)).astype(float)
        g_com = np.zeros(N1)
        com_xy = np.tile(meas.com[:2], (N1, 1))
        com_v = np.zeros((N1, 2))
        p_sw = np.tile(meas.centres.reshape(-1), (N1, 1))
        stance_hold = np.zeros((N1, 2))
        active = False
        rising = np.zeros(2, bool)             # lifted wheel not yet due to come down: no touchdown can be accepted (D-102)
        for st in self.steps:
            if st.t1 <= t_now or st.t0 > t_now + self.N * self.dt:
                continue
            lat = self._frame(st, t_now, meas)
            if st.latch and t_now < st.t_lift:     # the swing starts where the wheel is at lift-off (D-59)
                lat["lift"] = meas.centres[1 - st.stance].copy()
            land_xy, land_z = self._landing(st, lat, t_now, meas)
            sw = 1 - st.stance
            rising[sw] |= st.t_lift <= t_now < st.t_lift + st.z_window[1] * st.t_swing
            for k in range(N1):
                tk = t_now + k * self.dt
                if t_now < st.t_land <= tk:
                    zg[k, sw] = land_z            # lands inside the horizon: its new ground
                ph = st.phase(tk)
                if ph is None:
                    continue
                active = True
                g_com[k] = 1.0
                tau = tk - {"shift": st.t0, "swing": st.t_lift, "unshift": st.t_land}[ph]
                com_xy[k], com_v[k] = self._com(st, lat, ph, tau, land_xy)
                if st.hold_stance and ph != "shift":     # D-66: the stance wheel must not roll back off the curb
                    if t_now >= st.t_lift and st.stance_c is None:
                        st.stance_c = meas.centres[st.stance].copy()
                    stance_hold[k, st.stance] = 1.0
                    p_sw[k, 3 * st.stance:3 * st.stance + 3] = meas.centres[st.stance] if st.stance_c is None else st.stance_c
                if ph == "swing":
                    c[k, sw] = 0.0
                    zg[k, sw] = land_z
                    p_sw[k, 3 * sw:3 * sw + 3] = self._swing_point(st, lat, land_xy, land_z, tau / st.t_swing)
        if self.pause_hold and self.steps and t_now >= self.steps[0].t0:
            past = [st for st in self.steps if st.land and t_now >= st.t1]
            if past:
                if getattr(self, "held_step", None) is not past[-1]:      # where the robot stands once the step is over
                    self.held_step, self.hold_xy = past[-1], meas.contacts[:, :2].mean(axis=0)
                # A speed towards the hold point, not a CoM target: with a CoM target (g_com) the terminal
                # capture-point condition no longer keeps the wheels under the CoM, and the robot spins.
                f_ = np.array([np.cos(meas.yaw), np.sin(meas.yaw)])
                err = self.hold_xy - meas.com[:2]
                if self.creep is not None:          # roll the rear wheel up to the curb: a shorter swing (D-102)
                    err = self.creep[1] - meas.contacts[self.creep[0], :2]
                v_hold = np.clip(1.5 * np.dot(err, f_), -0.25, 0.25)
                for k in range(N1):
                    if c[k].min() > 0.5 and g_com[k] == 0.0:
                        com_v[k], active = v_hold * f_, True
        com_z = (c * zg).sum(1) / np.maximum(c.sum(1), 1.0) + self.height
        for st in self.steps:                  # rise before the lift-off, then no jump of the height target (D-102)
            if st.z_lift is None or not st.latch:
                continue
            lo, hi = min(st.latch["lift_ground"], st.latch["stance_ground"]), st.latch["stance_ground"]
            z0, z1 = 0.5 * (st.latch["lift_ground"] + hi) + self.height, min(lo + st.z_lift, hi + (st.z_stance or self.height))
            z2 = 0.5 * (hi + (st.land_z if st.land_z is not None else lo)) + self.height
            for k in range(N1):
                tk = t_now + k * self.dt
                if st.t0 <= tk < st.t_lift:
                    com_z[k] = z0 + (z1 - z0) * smooth((tk - st.t0) / (0.7 * st.t_shift))
                elif st.t_lift <= tk < st.t1:
                    com_z[k] = z1 + (z2 - z1) * smooth((tk - st.t_land) / (0.6 * st.t_unshift))
        # Heading reference: the reference generator restarts it from the measured yaw at every solve
        # (so w_theta has no effect); during a step sequence it is held at the heading of its start,
        # so a yaw drift of a step is corrected (D-42).
        if self.heading is None:
            self.heading = meas.yaw
        started = bool(self.steps) and t_now >= self.steps[0].t0 - self.N * self.dt
        t_end = max(st.t1 for st in self.steps) if self.steps else 0.0
        in_sequence = started and (t_now < t_end or self.open_end)
        mode = float(in_sequence)
        if started and not self.open_end and self.settle > 0.0 and t_end <= t_now < t_end + self.settle:   # D-46
            in_sequence, mode = True, 1.0 - (t_now - t_end) / self.settle
        theta = np.full(N1, self.heading) if in_sequence else None
        hold = np.maximum(self._split_hold(t_now, meas, c, p_sw, g_com, com_xy, com_v, t_end), stance_hold)
        active = active or bool(hold.any())
        level = np.array([float(any(st.level and t_now + k * self.dt >= st.t_land for st in self.steps)) for k in range(N1)])
        return dict(c=c, zg=zg, g_com=g_com, com_xy=com_xy, com_vxy=com_v if active else None, hold=hold,
                    p_swing=p_sw, com_z=com_z, theta=theta, rising=rising, step_mode=mode * float(self.step_mode),
                    weights=self.weights, level=level)


    def _split_hold(self, t_now, meas, c, p_sw, g_com, com_xy, com_v, t_end):
        """Hold gates (N+1, 2) of the staggered double support (D-53); fills the wheel targets and, in
        the pause between two steps, the CoM target (midpoint of the contacts)."""
        hold = np.zeros((self.N + 1, 2))
        swinging = any(st.t_lift <= t_now < st.t_land for st in self.steps)
        if not self.split_hold or swinging or not self.steps or not self.steps[0].t_land <= t_now < t_end:
            self.held = None
            return hold
        if self.held is None:
            d = np.array([np.cos(meas.yaw), np.sin(meas.yaw)])
            if abs(float(np.dot(meas.contacts[0, :2] - meas.contacts[1, :2], d))) > self.min_split:
                self.held = meas.centres.copy()
        if self.held is None:
            return hold
        mid = self.held[:, :2].mean(axis=0)
        for k in range(self.N + 1):
            if c[k].min() < 0.5:                 # up to the next lift-off only
                break
            hold[k] = 1.0
            p_sw[k] = self.held.reshape(-1)
            if g_com[k] == 0.0:                  # pause: no step defines the CoM target
                g_com[k], com_xy[k], com_v[k] = 1.0, mid, 0.0
        return hold


# -------------------------------------------------------------------------------------------------
# Step sequences
def march(t0, n_steps, first_stance=1, pause=0.0, **kw):
    """Alternating steps in place."""
    steps, t, s = [], t0, first_stance
    for _ in range(n_steps):
        st = Step(t, s, **kw)
        steps.append(st)
        t, s = st.t1 + pause, 1 - s
    return steps


def curb_step_up(t0, x_land, h, y_contacts, first_stance=1, pause=0.0, **kw):
    """Both wheels onto a curb of height h, landing at x = x_land (contact points), each at its own
    lateral position y_contacts = (y_left, y_right). The second step starts on the stepped wheel."""
    a, b = first_stance, 1 - first_stance
    s1 = Step(t0, a, land_xy=(x_land, y_contacts[b]), land_z=h, **kw)
    s2 = Step(s1.t1 + pause, b, land_xy=(x_land, y_contacts[a]), land_z=h, **kw)
    return [s1, s2]
