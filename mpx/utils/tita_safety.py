"""Safety stop of the controller (D-94; on by default since D-96 in docs/DECISIONS.md, thesis repo): independent of the
MPC, it decides from the controller's own state whether to cut to idle (joint damping only)."""
import numpy as np

LEGS = [0, 1, 2, 4, 5, 6]


class SafetyStop:
    """check() every physics step: the reason of the stop (str) or None. Thresholds from the config, None = off:
    safety_tilt_deg (base tilt), safety_dq_leg (rad/s, any leg joint for safety_dq_steps consecutive steps)."""

    def __init__(self, cfg):
        self.cfg, self.n_fast = cfg, 0

    def check(self, R, dq):
        """R: base orientation (3, 3); dq: the 8 joint speeds."""
        tilt_max, dq_max = getattr(self.cfg, "safety_tilt_deg", None), getattr(self.cfg, "safety_dq_leg", None)
        speed = np.abs(np.asarray(dq)[LEGS]).max()
        self.n_fast = self.n_fast + 1 if dq_max is not None and speed > dq_max else 0
        tilt = np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))
        if tilt_max is not None and tilt > tilt_max:
            return f"tilt {tilt:.0f} deg"
        if self.n_fast >= int(getattr(self.cfg, "safety_dq_steps", 5)):
            return f"leg joint speed {speed:.0f} rad/s"
        return None

    def reset(self):
        self.n_fast = 0


def leg_speed_guard(cfg, tau, dq, tau_lim):
    """Joint torques with a braking torque on every leg joint faster than the guard speed (D-98): in a swing the
    leg's inertia carries the knee on after the motor has stopped pushing. cfg.leg_speed_guard = (speed in rad/s,
    gain in N m s/rad), None = off. dq: joint speeds as the controller sees them."""
    g = getattr(cfg, "leg_speed_guard", None)
    if g is None:
        return tau
    tau, x = np.array(tau, dtype=float), np.asarray(dq)[LEGS]
    tau[LEGS] -= g[1] * np.sign(x) * np.maximum(np.abs(x) - g[0], 0.0)
    return np.clip(tau, -tau_lim, tau_lim)
