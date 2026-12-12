"""Trace of the stress cases (D-81 set, base seed 2) that drive PD + half-latency look-ahead (D-87) breaks: perlin_mild
vx_step seeds 2 and 9 (fall 1.6-3 s after the stop command). Prints, per controller, the true speed, tilt, CoM height
and wheel torques around the fall, to see the failure mode. D-88."""
import numpy as np
import baseline_eval as be
import perturbations as P
import robustness_eval as R

be.apply_overrides(be.config, ["preset=wb_fast"])
mpc = be.make_controller(be.config)
model = R.load_model("perlin_mild")
sc = "vx_step"
for seed in (2, 9):
    rng = np.random.default_rng([2, seed, list(be.SCENARIOS).index(sc)])
    pert = P.sample(rng, be.SCENARIOS[sc]["duration"], P.RANGES["stress"])
    print(f"== seed {seed}:", {k: round(v, 2) for k, v in pert.as_dict().items()})
    import sys
    variants = {"base": (False, 0.0), "drvpd_half": (True, -0.5), "drvpd_0": (True, 0.0), "look_half": (False, -0.5)}
    for name in (sys.argv[1:] or ["base", "drvpd_half"]):
        dpd, look = variants[name]
        be.config.drive_pd, be.config.torque_lookahead_ms = dpd, look
        m, tr = be.run_episode(mpc, model, be.SCENARIOS[sc], pert, state="estimated", seed=1000 * 2 + seed)
        print(f"  {name}: fell {m['fell']} at {m['fall_time_s']}")
        t = tr["t"]
        for t0 in np.arange(5.5, min(t[-1], 10.0), 0.25):
            i = (t >= t0) & (t < t0 + 0.25)
            if not i.any():
                continue
            tau = tr["tau"][i]
            print(f"    t {t0:4.2f} v {tr['v'][i].mean():5.2f} w {tr['w'][i].mean():5.2f} tilt {np.degrees(tr['tilt'][i]).max():5.1f} "
                  f"com_h {tr['com_h'][i].mean():.3f} |tau| wheels {np.abs(tau[:, [3, 7]]).max():4.1f} legs {np.abs(tau[:, [0,1,2,4,5,6]]).max():4.1f}")
