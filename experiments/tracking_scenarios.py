"""Time-varying tracking trajectories for tuning the MPC + WBC (2026-12-01, see D-24).

The scripted scenarios of baseline_eval.py are command *steps*: they test the transient of one
channel at a time. A teleoperated robot is driven with continuously changing commands, often on
several channels at once, so the weights are tuned on trajectories of that kind.

Every trajectory is a function t -> [vx (m/s), 0, wz (rad/s), height (m)], stand still until
ONSET, and stays inside the command limits of the teleop (|vx| <= 2, |wz| <= 1.5,
height in [0.28, 0.40]).

Two disjoint families (the train / validation split of D-09):
  TUNING   used by weight_search.py to choose weights;
  HELDOUT  same command channels, different shapes, frequencies and amplitudes, plus random smooth
           commands with seeds 100+: only used to check the chosen weights.

The robustness cases of the tuning set (pushes, payload, friction, curbs) come from the dev set
(dev_set.py), so the weights are not tuned for tracking alone.
"""
import numpy as np

import baseline_eval as be
import perturbations as P

ONSET = 1.0
BLEND = 1.0   # s, cosine blend of the command into the trajectory after ONSET
H0 = be.H0


def _cmd(vx=0.0, wz=0.0, h=H0):
    return np.array([vx, 0.0, wz, h], dtype=np.float64)


def _pwl(points):
    """Piecewise-linear function of the time since ONSET from [(t, value), ...]; constant outside."""
    ts, vs = np.array([p[0] for p in points]), np.array([p[1] for p in points])
    return lambda s: float(np.interp(s, ts, vs))


def trajectory(duration, vx=None, wz=None, h=None):
    """Scenario dict for baseline_eval.run_episode. vx, wz, h: functions of s = t - ONSET (s >= 0)."""
    vx = vx or (lambda s: 0.0)
    wz = wz or (lambda s: 0.0)
    h = h or (lambda s: H0)

    def command(t):
        if t < ONSET:
            return _cmd()
        s = t - ONSET
        # 1 s cosine blend from standing into the trajectory, so that the tracking error measures
        # following a moving command, not the response to a jump at the onset.
        b = 0.5 - 0.5 * np.cos(np.pi * min(s / BLEND, 1.0))
        return _cmd(b * vx(s), b * wz(s), float(np.clip(H0 + b * (h(s) - H0), 0.28, 0.40)))
    # segments only mark the command onset, for the "steady" mask of run_episode (t >= ONSET + 1.5 s)
    return dict(duration=duration, segments=[(0.0, 0.0, 0.0, H0), (ONSET, 0.0, 0.0, H0)], command=command)


def sine(mean, amp, freq, phase=0.0):
    return lambda s: mean + amp * np.sin(2 * np.pi * freq * s + phase)


def smooth_random(seed, duration, n_knots, lo, hi, smooth=1.0):
    """Band-limited random command: knots every duration/n_knots s, cubic-like smoothing by
    linear interpolation of a moving average. Deterministic in the seed."""
    rng = np.random.default_rng(seed)
    knots = rng.uniform(lo, hi, n_knots + 1)
    knots[0] = 0.0
    ts = np.linspace(0.0, duration, n_knots + 1)
    fine_t = np.linspace(0.0, duration, 400)
    fine = np.interp(fine_t, ts, knots)
    k = max(1, int(len(fine_t) * smooth / duration / 2))
    fine = np.convolve(np.pad(fine, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
    fine[0] = 0.0
    return lambda s: float(np.interp(s, fine_t, fine))


# --------------------------------------------------------------------------------------------
# Tuning family
# --------------------------------------------------------------------------------------------
TUNING_TRAJ = {
    # trapezoidal speed profile, 0.5 m/s^2 ramps: forward 1.5, stop, backward 0.5, stop
    "ramps":       trajectory(13.0, vx=_pwl([(0, 0), (3, 1.5), (5, 1.5), (8, 0), (9, 0), (10, -0.5), (11, -0.5), (12, 0)])),
    # speed oscillating around cruise: 0.8 +- 0.6 m/s at 0.25 Hz
    "speed_sine":  trajectory(11.0, vx=sine(0.8, 0.6, 0.25)),
    # slalom: constant 0.8 m/s, yaw rate 1.0 rad/s amplitude at 0.2 Hz
    "slalom":      trajectory(11.0, vx=_pwl([(0, 0), (1, 0.8)]), wz=sine(0.0, 1.0, 0.2)),
    # stop-and-go steps, every 1.5 s (aggressive; tests the reference shaping and the a bound)
    "stop_go":     trajectory(11.0, vx=_pwl([(0, 1.0), (1.5, 1.0), (1.51, 0.0), (3.0, 0.0), (3.01, 1.5), (4.5, 1.5),
                                             (4.51, 0.5), (6.0, 0.5), (6.01, -0.5), (7.5, -0.5), (7.51, 0.0)])),
    # turning on the spot, sinusoidal yaw rate 1.2 rad/s at 0.25 Hz
    "spin_sine":   trajectory(10.0, wz=sine(0.0, 1.2, 0.25)),
    # cruising at 1 m/s while the height oscillates 0.30-0.40 m at 0.2 Hz
    "drive_crouch": trajectory(11.0, vx=_pwl([(0, 0), (2, 1.0)]), h=sine(0.35, 0.05, 0.2, np.pi / 2)),
    # figure eight: 1 m/s, +-1.2 rad/s circles of 0.83 m radius (one circle = 5.2 s)
    "figure8":     trajectory(12.5, vx=_pwl([(0, 0), (1, 1.0)]),
                              wz=_pwl([(0, 0), (1, 1.2), (6.2, 1.2), (6.4, -1.2), (11.4, -1.2), (11.5, 0)])),
    # all channels at once, incommensurate frequencies
    "combined":    trajectory(12.0, vx=sine(0.6, 0.4, 0.3), wz=sine(0.0, 0.6, 0.17), h=sine(0.36, 0.04, 0.25)),
}

TUNING_SET = [
    # (scene, scenario name, scenario dict, perturbation, label)
    *[("flat", n, s, P.Perturbation(), "track") for n, s in TUNING_TRAJ.items()],
    ("perlin_mild", "slalom", TUNING_TRAJ["slalom"], P.Perturbation(), "track terrain"),
    ("perlin_mild", "combined", TUNING_TRAJ["combined"], P.Perturbation(), "track terrain"),
]

# --------------------------------------------------------------------------------------------
# Held-out family: never used to choose weights
# --------------------------------------------------------------------------------------------
HELDOUT_TRAJ = {
    "ramps_steep":   trajectory(11.0, vx=_pwl([(0, 0), (1.5, 1.8), (3.5, 1.8), (5, 0), (6, 0), (6.5, -0.8), (8, -0.8), (8.5, 0)])),
    "speed_sine_fast": trajectory(11.0, vx=sine(0.7, 0.5, 0.5)),
    "slalom_tight":  trajectory(11.0, vx=_pwl([(0, 0), (1, 0.6)]), wz=sine(0.0, 1.4, 0.3)),
    "slalom_fast":   trajectory(11.0, vx=_pwl([(0, 0), (1.5, 1.4)]), wz=sine(0.0, 0.6, 0.15)),
    "crouch_turn":   trajectory(11.0, wz=sine(0.0, 0.8, 0.2), h=sine(0.34, 0.06, 0.15)),
    "circle_back":   trajectory(10.0, vx=_pwl([(0, 0), (1, -0.6)]), wz=_pwl([(0, 0), (1, 0.8)])),
    **{f"random_{seed}": trajectory(12.0,
                                    vx=smooth_random(seed, 11.0, 8, -0.6, 1.5),
                                    wz=smooth_random(seed + 1000, 11.0, 8, -1.2, 1.2),
                                    h=(lambda sd: (lambda s, f=smooth_random(sd + 2000, 11.0, 5, -0.08, 0.0): H0 + f(s)))(seed))
       for seed in (100, 101, 102, 103)},
}

HELDOUT_SET = [
    *[("flat", n, s, P.Perturbation(), "heldout") for n, s in HELDOUT_TRAJ.items()],
    *[("perlin_mild", n, HELDOUT_TRAJ[n], P.Perturbation(), "heldout terrain")
      for n in ("slalom_tight", "random_100", "random_101")],
    *[("flat", n, HELDOUT_TRAJ[n], P.Perturbation(push_force_n=100.0, push_time_s=4.0), "heldout push")
      for n in ("slalom_fast", "random_102")],
    *[("flat", n, HELDOUT_TRAJ[n], P.Perturbation(payload_kg=5.0), "heldout payload")
      for n in ("speed_sine_fast", "crouch_turn")],
]


def dev_cases():
    """The robustness half of the dev set (dev_set.py) in the (scene, name, scenario, pert, label)
    form: curbs, pushes, payload, low friction. The nominal flat step scenarios of the dev set
    are left out: the tracking trajectories above cover them."""
    import dev_set
    return [(scene, sc, be.SCENARIOS[sc], pert, label) for scene, sc, pert, label in dev_set.DEV_SET
            if label != "nominal"]


SETS = {
    "tuning":  lambda: TUNING_SET + dev_cases(),
    "track":   lambda: TUNING_SET,
    "heldout": lambda: HELDOUT_SET,
}
