"""Trace of one stress case (D-81 set, base seed 2, 'stand' seed 5: payload 6.2 kg, latency 19.6 ms) with drive-level PD
and three look-aheads (fraction of the latency: 0, 0.5, 1), to see why reading the plan a full latency ahead falls (D-87).
Prints, per variant, tilt and the share of leg torques at their limit over time, and the leg-joint tracking error."""
import sys
import numpy as np
import baseline_eval as be
import perturbations as P

be.apply_overrides(be.config, ["preset=wb_fast", "drive_pd=True"])
mpc = be.make_controller(be.config)
import robustness_eval as R
model = R.load_model("flat")
sc, seed = "stand", 5
rng = np.random.default_rng([2, seed, list(be.SCENARIOS).index(sc)])
pert = P.sample(rng, be.SCENARIOS[sc]["duration"], P.RANGES["stress"])
lim = np.asarray(be.config.wb_tau_max)
for frac in (0.0, 0.5, 1.0):
    be.config.torque_lookahead_ms = -frac if frac > 0 else 0.0
    m, tr = be.run_episode(mpc, model, be.SCENARIOS[sc], pert, state="estimated", seed=1000 * 2 + seed)
    tau = tr["tau"]
    sat = np.mean(np.abs(tau[:, [0, 1, 2, 4, 5, 6]]) >= 0.98 * lim[[0, 1, 2, 4, 5, 6]], axis=1)
    print(f"frac {frac}: fell {m['fell']} at {m['fall_time_s']}  max tilt {m['max_tilt_deg']:.1f}")
    for t0 in np.arange(0, min(tr['t'][-1], 3.0), 0.25):
        i = (tr["t"] >= t0) & (tr["t"] < t0 + 0.25)
        print(f"   t {t0:4.2f}  tilt {np.degrees(tr['tilt'][i]).max():5.1f}  legs at limit {100*sat[i].mean():5.1f} %  "
              f"|tau| knee max {np.abs(tau[i][:, [2, 6]]).max():5.1f}  com_h {tr['com_h'][i].mean():.3f}")
