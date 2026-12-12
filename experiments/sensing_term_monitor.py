"""D-78: closed-loop check of the terminal stability condition on every plan (one v2 benchmark case)."""
import sys, numpy as np, jax, jax.numpy as jnp
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import baseline_eval as be, perturbations as P, robustness_eval as re_
import mpx.utils.tita_wb as wb
scene, scenario, seed, state = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
be.apply_overrides(be.config, ["preset=wb_fast"] + sys.argv[5:])
mpc = be.make_controller(be.config)
model = re_.load_model(scene)
rng = np.random.default_rng([0, seed, list(be.SCENARIOS).index(scenario)])
pert = P.sample(rng, be.SCENARIOS[scenario]["duration"], P.RANGES["main"])
H = []
run0 = mpc.run
def h_terminal(X, ref, sched):
    tp = np.asarray(mpc.terminal_parameter(ref, sched))[0]
    x = X[mpc.N - 1]
    pcom, vcom, d = mpc.model.com(x)
    pts, _ = mpc.model.contact_points(d)
    vw = mpc.model.wheel_centre_velocity(d, x[wb.NQ:])
    h = (pcom[:2] - 0.5 * (pts[0] + pts[1])[:2]) + (vcom[:2] - 0.5 * (vw[0] + vw[1])[:2]) / tp[3] - tp[1:3] / tp[3] ** 2
    return np.asarray(h), tp
def run(state_, x0, cmd, **kw):
    new, ref = run0(state_, x0, cmd, **kw)
    sched = mpc.schedule_arrays(jnp.asarray(kw.get("ground")), kw.get("schedule"))
    h, tp = h_terminal(new.X_plan[0], ref, sched)
    H.append((float(np.abs(h).max()), tp[1], tp[2]))
    return new, ref
mpc.run = run
m, _ = be.run_episode(mpc, model, be.SCENARIOS[scenario], pert, state=state, seed=seed)
H = np.array(H)
print(f"{state} {' '.join(sys.argv[5:])}: {'FELL' if m['fell'] else 'ok'} rmse_v {m['rmse_v']:.3f} | plans {len(H)}: |h|inf median {1e3*np.median(H[:,0]):.1f} mm, "
      f"p95 {1e3*np.percentile(H[:,0],95):.1f} mm, max {1e3*H[:,0].max():.1f} mm, share <= 5.5 mm {100*np.mean(H[:,0]<=0.0055):.0f} %")
