"""The two multizone time-of-flight (SPAD) sensors of TITA, simulated, and a curb estimator that uses only their
ranges and the state estimate. Replaces the privileged terrain map of D-75 for the jump onto a curb (F10). See D-97
in docs/DECISIONS.md (thesis repo).

Geometry: DDT's tita_description (robot.xacro, links "spad" = front, "spad1" = lower; the sensor looks along its z axis).
Optics and noise: the part on the robot is not documented. ASSUMED: VL53L5CX [st2021vl53l5cx] (8x8 zones as in DDT's
API, 45 x 45 deg, 15 Hz, +-5 % of the range at 2.7 sigma in the dark, +-15 mm below 0.2 m).
"""
from collections import deque
from dataclasses import dataclass

import mujoco
import numpy as np


def rot_rpy(r, p, y):
    c, s = np.cos, np.sin
    X = np.array([[1, 0, 0], [0, c(r), -s(r)], [0, s(r), c(r)]])
    Y = np.array([[c(p), 0, s(p)], [0, 1, 0], [-s(p), 0, c(p)]])
    Z = np.array([[c(y), -s(y), 0], [s(y), c(y), 0], [0, 0, 1]])
    return Z @ Y @ X


MOUNTS = (((0.24052, -0.0019, 0.064455), (2.199, 0.0, 1.5708)),       # front ("spad", DDT topic .../face)
          ((0.21953, -0.0019, -0.030142), (2.632, 0.0, 1.5708)))      # lower ("spad1", DDT topic .../neck)


@dataclass
class ToFParams:
    zones: int = 8
    fov_deg: float = 45.0          # full angle of the square field of view
    rate: float = 15.0             # Hz
    max_range: float = 2.0         # m. Datasheet: up to 4 m; DDT's obstacle detector uses 1.3 m
    min_range: float = 0.02        # m
    noise: float = 0.013           # of the range, 1 sigma, white per reading ...
    bias: float = 0.013            # ... and constant per zone and episode: together 1.85 % = 5 % / 2.7
    noise_min: float = 0.0039      # m, floor of each part: together 5.6 mm = 15 mm / 2.7
    mount_deg: float = 0.5         # deg, uniform +-: unknown mounting angles, per sensor and episode
    delay: float = 0.04            # s, from the exposure to the reading being available
    stamp_err: float = 0.005       # s, uniform +-: constant error of the time stamp, per episode
    dropout: float = 0.02          # fraction of the readings lost


class ToFSensors:
    """Ranges of both sensors from the simulator: 3 x 3 rays per zone; a zone that sees two surfaces reports the one
    with more rays (the sensor reports the stronger target). Frames are delivered `delay` after the exposure."""

    def __init__(self, model, params=None, seed=0):
        self.m, self.p = model, params or ToFParams()
        self.rng = np.random.default_rng(seed + 7_000_000)      # a stream of its own: the other sensors are unchanged
        p, n = self.p, self.p.zones
        tan = np.tan(np.radians(p.fov_deg / 2))
        sub = (np.arange(3 * n) + 0.5) / (3 * n) * 2 - 1        # sub-ray directions on the image plane
        u, v = np.meshgrid(sub * tan, sub * tan, indexing="ij")
        d = np.stack([u, v, np.ones_like(u)], -1)
        d = d / np.linalg.norm(d, axis=-1, keepdims=True)
        self.sub = d.reshape(n, 3, n, 3, 3).transpose(0, 2, 1, 3, 4).reshape(n * n, 9, 3)
        cen = (np.arange(n) + 0.5) / n * 2 - 1
        u, v = np.meshgrid(cen * tan, cen * tan, indexing="ij")
        d = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3)
        self.centre = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.pos = np.array([m[0] for m in MOUNTS])
        self.R = [rot_rpy(*m[1]) for m in MOUNTS]               # nominal, what the estimator knows
        # Three directions per zone, spread over its extent in elevation: (zones^2, 3, 3). At shallow angles one zone
        # covers a long stretch of surface and its mean range is longer than the range along its centre.
        self.fan = []
        for R in self.R:
            up = int(abs(R[2, 1]) > abs(R[2, 0]))               # image axis that is the elevation
            f = np.repeat((self.centre / self.centre[:, 2:])[:, None], 3, 1)
            f[:, :, up] += np.array([-2 / 3, 0.0, 2 / 3]) * tan / n
            self.fan.append(f / np.linalg.norm(f, axis=-1, keepdims=True))
        e = np.radians(p.mount_deg)
        self.R_true = [R @ rot_rpy(*self.rng.uniform(-e, e, 3)) for R in self.R]
        self.scale = self.rng.standard_normal((len(MOUNTS), n * n))
        self.stamp = self.rng.uniform(-p.stamp_err, p.stamp_err)
        self.t_next, self.queue = 0.0, deque()

    def _expose(self, data, base):
        p, g = self.p, np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)      # geom group 0: the terrain
        pb, Rb = data.xpos[base], data.xmat[base].reshape(3, 3)
        out = np.full((len(MOUNTS), len(self.sub)), np.nan)
        for k in range(len(MOUNTS)):
            o = pb + Rb @ self.pos[k]
            dirs = (self.sub.reshape(-1, 3) @ (Rb @ self.R_true[k]).T).ravel()
            n = dirs.size // 3
            gid, dist, nor = np.zeros(n, dtype=np.int32), np.zeros(n), np.zeros(3 * n)
            mujoco.mj_multiRay(self.m, data, o, dirs, g, 1, -1, gid, dist, nor, n, p.max_range)
            # which surface each ray hits: the geom and whether its face is horizontal (ground, top) or vertical
            surf = (2 * gid + (np.abs(nor.reshape(-1, 3)[:, 2]) > 0.7)).reshape(-1, 9)
            r = np.where((gid >= 0) & (dist > p.min_range) & (dist <= p.max_range), dist, np.nan).reshape(-1, 9)
            for z, rr in enumerate(r):
                good = np.isfinite(rr)
                if good.sum() < 5:
                    continue                                    # less than half of the zone returns a signal
                ids, cnt = np.unique(surf[z][good], return_counts=True)
                out[k, z] = rr[good & (surf[z] == ids[np.argmax(cnt)])].mean()
        s, b = np.maximum(p.noise * out, p.noise_min), np.maximum(p.bias * out, p.noise_min)
        out = out + s * self.rng.standard_normal(out.shape) + b * self.scale
        out[self.rng.random(out.shape) < p.dropout] = np.nan
        return out

    def step(self, data, base):
        """Call at every physics step. Returns (stamped exposure time, ranges (2, 64)) when a frame arrives."""
        t = data.time
        if t >= self.t_next:
            self.t_next = t + 1.0 / self.p.rate
            self.queue.append((t, self._expose(data, base)))
        if self.queue and t >= self.queue[0][0] + self.p.delay:
            t0, r = self.queue.popleft()
            return t0 + self.stamp, r
        return None


@dataclass
class CurbEstParams:
    window: float = 1.0            # s of frames used in the fit
    min_frames: int = 5
    sigma: float = 0.0185          # of the range, as the sensor's total error
    sigma_min: float = 0.0056      # m
    huber: float = 1.5             # sigmas; zones that straddle an edge are outliers of the single-ray model
    prior_yaw: float = 0.2         # rad, the robot is driven roughly towards the curb
    prior_ground: float = 0.01     # m, ground height from the leg kinematics
    prior_tilt: float = 0.012      # rad, pitch error: IMU offset (D-71) and mounting
    far: float = 0.85              # readings beyond this fraction of the sensor's range are not used: a zone partly
                                   # out of range reports only its near part, which looks like a rise
    persist: int = 3               # consecutive accepted fits before the estimate is used
    edge_margin: float = 0.02      # m: the planner is told the edge is this much nearer than estimated. Jumping early
                                   # is tolerated up to 4 cm, jumping late only below 2 cm (tolerance test, D-97)
    coarse_beyond: float = 0.6     # m, sensors to edge: beyond this the coarse search is repeated in every frame
    agree_s: float = 0.04          # m, largest difference between the edges of the two models (see _fit)
    h_min: float = 0.03            # m, smaller rises are not reported
    ok_s: float = 0.02             # m, rad, m: standard deviations below which the estimate is used
    ok_yaw: float = 0.05
    ok_h: float = 0.01
    corr: float = 3.0              # the errors are correlated between frames (zone bias): the fit's standard
                                   # deviations are multiplied by this before the checks above
    llr: float = 30.0              # log-likelihood gain over flat ground needed to declare a curb


class CurbEstimator:
    """Edge position, direction and height of one straight curb ahead, by maximum a posteriori on the measured ranges
    of the last `window` seconds. Parameters x = [s0, psi, H, g, beta] in a frame fixed at the first fit: the edge is
    the line n(psi) . (xy - o) = s0, the ground is at height g, the top at g + H, beta is a common pitch error.
    Gauss-Newton with Huber weights; started from a coarse search over (s0, H)."""

    def __init__(self, sensors, params=None):
        self.p, self.s = params or CurbEstParams(), sensors
        self.reset()

    def reset(self):
        self.frames, self.poses = deque(), deque(maxlen=200)
        self.x, self.sd, self.ok, self.n, self.yaw0, self.o = None, np.full(3, np.inf), False, 0, None, None
        self.run, self.gain, self.x1 = 0, 0.0, None
        self.points = np.zeros((0, 3))          # last frame in the estimator's frame, for the viewer
        self.best = None                        # last accepted parameters: what the planner uses

    def pose(self, t, pos, R):
        self.poses.append((t, pos.copy(), R.copy()))

    def add(self, t, ranges, ground, yaw):
        """A frame exposed at t; ground: height under the wheels from the estimator; yaw: the robot's heading."""
        if not self.poses:
            return
        ts = np.array([q[0] for q in self.poses])
        _, pos, R = self.poses[int(np.argmin(np.abs(ts - t)))]
        O, D, P, r = [], [], [], []
        for k in range(len(self.s.pos)):
            good = ranges[k] < self.p.far * self.s.p.max_range       # False for NaN
            Rk = R @ self.s.R[k]
            D.append(self.s.fan[k][good] @ Rk.T)
            O.append(np.repeat((pos + R @ self.s.pos[k])[None], good.sum(), 0))
            r.append(ranges[k][good])
        self.points = np.concatenate(O) + np.concatenate(r)[:, None] * np.concatenate(D)[:, 1]
        self.frames.append((t, np.concatenate(O), np.concatenate(D), np.concatenate(r)))
        while self.frames and self.frames[0][0] < t - self.p.window:
            self.frames.popleft()
        self.n += 1
        if len(self.frames) >= self.p.min_frames:
            self._fit(float(ground), float(yaw))

    # ---- model ---------------------------------------------------------------------------------------
    def _predict(self, x, O, D):
        """Expected reading of each zone: the mean range of its three rays that hit the same surface (ground, face
        or top) as most of them; the middle one decides a three-way tie."""
        s0, psi, H, g, beta = x
        # common pitch error about the axis across the robot: rotates every ray
        cy, sy, cb, sb = np.cos(self.yaw0), np.sin(self.yaw0), np.cos(beta), np.sin(beta)
        f, l = D[..., 0] * cy + D[..., 1] * sy, -D[..., 0] * sy + D[..., 1] * cy
        f, dz = cb * f + sb * D[..., 2], -sb * f + cb * D[..., 2]
        c, s = np.cos(psi), np.sin(psi)
        ds = c * f + s * l
        w = O[:, :2] - self.o
        so = (c * (w[:, 0] * cy + w[:, 1] * sy) + s * (-w[:, 0] * sy + w[:, 1] * cy))[:, None]
        z = O[:, 2:3]
        dz = np.minimum(dz, -1e-3)
        tg, th = (g - z) / dz, (g + H - z) / dz
        tf = np.where(ds > 1e-3, (s0 - so) / np.maximum(ds, 1e-3), np.inf)
        surf = np.where(tg <= tf, 0, np.where(th <= tf, 1, 2))
        t = np.where(surf == 0, tg, np.where(surf == 1, tf, th))
        main = np.where(surf[:, 0] == surf[:, -1], surf[:, 0], surf[:, surf.shape[1] // 2])[:, None]
        same = surf == main
        return (t * same).sum(1) / same.sum(1)

    def _cost(self, res):
        a, k = np.abs(res), self.p.huber
        return float(np.sum(np.where(a < k, 0.5 * a * a, k * a - 0.5 * k * k)))

    def _fit(self, ground, yaw):
        p = self.p
        O, D, r = (np.concatenate([f[i] for f in self.frames]) for i in (1, 2, 3))
        if len(r) < 60:
            return
        if self.yaw0 is None:
            self.yaw0, self.o = yaw, O[-1, :2].copy()
        sig = np.maximum(p.sigma * r, p.sigma_min)
        prior = np.array([np.inf, p.prior_yaw, np.inf, p.prior_ground, p.prior_tilt])
        mean = np.array([0.0, 0.0, 0.0, ground, 0.0])
        info = np.where(np.isfinite(prior), 1.0 / prior ** 2, 0.0)
        # Two models. One ray per zone: smooth, but reads a distant curb 1-2 cm too low. Three rays per zone:
        # accurate, but its cost has local minima (a zone switches surface at once). The first one tracks the curb
        # from frame to frame, the second one starts from its result and from its own previous solution.
        D1 = D[:, 1:2]
        res1 = lambda x: (r - self._predict(x, O, D1)) / sig
        res = lambda x: (r - self._predict(x, O, D)) / sig
        # Coarse search over edge, direction and height on every fourth reading, repeated in every frame while the
        # sensors are far from the curb: there the cost has several minima, up to 0.12 rad and 25 cm apart, and a fit
        # started in the wrong one stays in it with a small reported deviation.
        starts = [] if self.x1 is None else [self.x1]
        far = self.x is None or self.x[0] - self._along(O[-1]) > p.coarse_beyond
        if self.x1 is None or far:
            O_, D_, r_, sg_ = O[::4], D1[::4], r[::4], sig[::4]
            w = O_[:, :2] - self.o
            s_now = float(np.max(w @ np.array([np.cos(self.yaw0), np.sin(self.yaw0)])))
            best = (np.inf, None)
            grid = []
            for psi in (-0.2, -0.1, 0.0, 0.1, 0.2):
                best = (np.inf, None)
                for s0 in np.arange(s_now - 0.05, s_now + 1.9, 0.05):
                    for H in (0.05, 0.10, 0.15, 0.20):
                        x = np.array([s0, psi, H, ground, 0.0])
                        c = self._cost((r_ - self._predict(x, O_, D_)) / sg_) + 0.125 * (psi / p.prior_yaw) ** 2
                        if c < best[0]:
                            best = (c, x)
                grid.append(best)
            starts += [g[1] for g in sorted(grid, key=lambda g: g[0])[:3]]
        fits1 = [self._gauss_newton(x0, res1, mean, info) for x0 in starts]
        x1 = min(fits1, key=lambda f: f[1])[0]
        fits = [self._gauss_newton(x0, res, mean, info) for x0 in [f[0] for f in fits1] + ([] if self.x is None else [self.x])]
        x, c0, A = min(fits, key=lambda f: f[1])
        sd = np.sqrt(np.diag(np.linalg.inv(A + 1e-6 * np.eye(5))))[:3] * p.corr
        gain = self._flat_cost(np.array([50.0, 0.0, 0.0, ground, 0.0]), res, mean, info) - c0
        found = gain > p.llr and x[2] > p.h_min
        self.gain, self.sd = gain, sd
        self.x, self.x1 = (x, x1) if found else (None, None)
        agree = abs(x[0] - x1[0]) < p.agree_s                # far away the fits can stop in different minima
        good = found and agree and sd[0] < p.ok_s and sd[1] < p.ok_yaw and sd[2] < p.ok_h
        self.run = self.run + 1 if good else 0
        self.ok = self.run >= p.persist
        if self.ok:
            self.best = x.copy()

    def _gauss_newton(self, x, res, mean, info):
        """Levenberg-Marquardt with Huber weights from x. Returns (x, cost, information matrix)."""
        x, p, lam = x.copy(), self.p, 1e-3
        eps = np.array([1e-2, 1e-2, 2e-3, 1e-3, 1e-3])   # wide for the edge: averages over zones changing surface
        tot = lambda x: self._cost(res(x)) + 0.5 * float(np.sum(info * (x - mean) ** 2))
        c0, A = tot(x), None
        for _ in range(8):
            if A is None:
                e = res(x)
                J = np.stack([(res(x + eps * np.eye(5)[i]) - res(x - eps * np.eye(5)[i])) / (2 * eps[i]) for i in range(5)], 1)
                w = np.where(np.abs(e) < p.huber, 1.0, p.huber / np.maximum(np.abs(e), 1e-9))
                A = J.T @ (w[:, None] * J) + np.diag(info)
                b = J.T @ (w * e) + info * (x - mean)
            dx = np.clip(-np.linalg.solve(A + np.diag(lam * np.diag(A) + 1e-6), b), -0.1, 0.1)
            c1 = tot(x + dx)
            if c1 < c0:
                small = np.abs(dx).max() < 1e-4
                x, c0, lam, last, A = x + dx, c1, lam * 0.3, A, None
                if small:
                    break
            else:
                lam *= 10.0
                last = A
        return x, c0, last

    def _along(self, o):
        """Coordinate of the point o along the curb's normal of the current fit."""
        a = self.yaw0 + self.x[1]
        return float(np.array([np.cos(a), np.sin(a)]) @ (o[:2] - self.o))

    def _flat_cost(self, x, res, mean, info):
        """Cost of flat ground with its own best height and common pitch error (a tilted floor is not a curb)."""
        x, sc = x.copy(), np.array([0.0, 0.0, 0.0, 1e-3, 1e-3])
        tot = lambda x: self._cost(res(x)) + 0.5 * float(np.sum(info[3:] * (x - mean)[3:] ** 2))
        for _ in range(4):
            e = res(x)
            J = np.stack([(res(x + sc * np.eye(5)[i]) - res(x - sc * np.eye(5)[i])) / 2e-3 for i in (3, 4)], 1)
            w = np.where(np.abs(e) < self.p.huber, 1.0, self.p.huber / np.maximum(np.abs(e), 1e-9))
            x[3:] -= np.linalg.solve(J.T @ (w[:, None] * J) + np.diag(info[3:]), J.T @ (w * e) + info[3:] * (x - mean)[3:])
        return tot(x)

    # ---- output --------------------------------------------------------------------------------------
    def line(self):
        """(unit normal n pointing over the curb, offset c): the edge is n . xy = c, in the estimator's frame,
        edge_margin already taken off."""
        a = self.yaw0 + self.best[1]
        n = np.array([np.cos(a), np.sin(a)])
        return n, float(self.best[0] - self.p.edge_margin + n @ self.o)

    def edge_ahead(self, meas, shift=0.0):
        """As tita_maneuvers.edge_ahead, from the last accepted fit: distance from each wheel contact to the edge along
        the heading, and the curb's height. shift (m): the edge is taken this much farther than estimated. The jump's
        edge_margin is not used: the climb places the wheels, both signs of the error matter (D-105)."""
        n, c = self.line()
        fwd = np.array([np.cos(meas.yaw), np.sin(meas.yaw)])
        d = (c + self.p.edge_margin + shift - meas.contacts[:, :2] @ n) / max(float(n @ fwd), 0.5)
        return d, float(self.best[2])

    def terrain(self, xy):
        """Terrain height at xy, from the last accepted fit."""
        n, c = self.line()
        return float(self.best[3] + (self.best[2] if n @ np.asarray(xy[:2]) > c else 0.0))
