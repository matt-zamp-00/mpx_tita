"""One v2 benchmark case (scene, scenario, seed) with a chosen state source (D-70, D-77).
Usage: PYTHONPATH=. python experiments/sensing_bench_case.py flat stand 0 estimated [overrides]
"""
import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import baseline_eval as be, perturbations as P, robustness_eval as re_
scene, scenario, seed, state = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
be.apply_overrides(be.config, ["preset=wb_fast"] + sys.argv[5:])
mpc = be.make_controller(be.config)
model = re_.load_model(scene)
rng = np.random.default_rng([0, seed, list(be.SCENARIOS).index(scenario)])
pert = P.sample(rng, be.SCENARIOS[scenario]["duration"], P.RANGES["main"])
print({k: round(v, 3) for k, v in pert.as_dict().items()})
m, tr = be.run_episode(mpc, model, be.SCENARIOS[scenario], pert, state=state, seed=seed)
print(state, "fell" if m["fell"] else "ok", m["fall_time_s"], "rmse_v", round(m["rmse_v"], 3), "tilt", round(m["max_tilt_deg"], 1))
for i in range(0, len(tr["t"]), 25):
    print(f"t {tr['t'][i]:.2f} v {tr['v'][i]:+.3f} w {tr['w'][i]:+.3f} h {tr['com_h'][i]:.3f} tilt {np.degrees(tr['tilt'][i]):.1f}")
