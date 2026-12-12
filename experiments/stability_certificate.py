"""D-79: a-posteriori stability check of the whole-body MPC in closed loop, by the relaxed dynamic-programming
inequality ([grune2017nonlinear], chapter on stability without terminal conditions, and its a-posteriori
estimates; [grune2009analysis]). At every MPC tick k: V_k = the plan's cost sum_t l(X_t, U_t) + V_f(X_N),
l_k = l(X_0, U_0). If

    V_{k+1} <= V_k - alpha * delta * (l_k - l_ss),      alpha in (0, 1],

holds along the run, V decreases by a fixed fraction of the (shifted) stage cost at every step: V is a Lyapunov
function of that run. delta = fraction of a stage between two solves (0.8: 20 ms solves, 25 ms stages); l_ss = the
stage cost at the steady state (not zero: torques against gravity), the median over the 0.5 s before the push.

Test: nominal plant (the MPC's model is exact up to MuJoCo's contact), a 0.1 s push on the base during a
constant command (time-invariant problem), alpha over the 2 s after the push, on the ticks where l - l_ss is above
5 % of its peak (closer to the steady state both terms are noise, 0/0).

    PYTHONPATH=. JAX_PLATFORMS=cpu .pixi/envs/default/bin/python experiments/stability_certificate.py \
        --scenarios stand vx_step turn arc --set wb_terminal_cost=lqr --out results/.../cert_lqr.npz
"""
import argparse
import os
import sys
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_eval as be  # noqa: E402
import perturbations as P  # noqa: E402
import robustness_eval as re_  # noqa: E402
import mpx.utils.tita_wb as wb  # noqa: E402


PUSH_TIME = dict(stand=3.0, vx_step=3.5, vx_fast=3.5, backward=3.0, turn=3.0, arc=3.5)   # inside a constant command


def windows(scenario, settle=1.5):
    seg = be.SCENARIOS[scenario]["segments"]
    T = be.SCENARIOS[scenario]["duration"]
    starts = [s[0] for s in seg] + [T]
    return [(starts[i] + settle, starts[i + 1]) for i in range(len(seg))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", nargs="+", default=[])
    p.add_argument("--scenarios", nargs="+", default=["stand", "vx_step", "turn", "arc"])
    p.add_argument("--scene", default="flat")
    p.add_argument("--state", default="nominal")
    p.add_argument("--pushes", nargs="+", type=float, default=[0.0, 50.0, 100.0, 150.0], help="N, 0.1 s on the base")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    be.apply_overrides(be.config, ["preset=wb_fast"] + a.set)
    mpc = be.make_controller(be.config)
    cfg = be.config
    q_nom = jnp.asarray(cfg.q0, dtype=jnp.float64)
    costf = partial(wb.cost, mpc.model, mpc.N, q_nom, float(np.sqrt(cfg.grav / 0.4)), lqr=mpc.lqr)

    @jax.jit
    def plan_cost(W, ref, X, U):
        t = jnp.arange(mpc.N + 1)
        Uf = jnp.concatenate([U, jnp.zeros((1, U.shape[1]))])
        c = jax.vmap(lambda x, u, k: costf(W, ref, x, u, k))(X, Uf, t)
        return jnp.sum(c), c[0]

    rec, prev = [], []
    run0 = mpc.run

    def run(state_, x0, cmd, **kw):
        new, ref = run0(state_, x0, cmd, **kw)
        # one-step prediction error: the state measured now vs the previous plan at the elapsed time (shift
        # stages), base velocity and wheel rates (m/s, rad/s): model mismatch / slip after a push
        X0 = np.asarray(new.X_plan[0][0])
        perr = np.nan
        if prev:
            Xp = prev[-1]
            sh = mpc.shift
            pred = (1 - sh) * Xp[0] + sh * Xp[1]
            perr = float(np.linalg.norm(np.concatenate([X0[wb.NQ:wb.NQ + 3] - pred[wb.NQ:wb.NQ + 3],
                                                        0.0925 * (X0[wb.NQ + 9:wb.NQ + 14:4] - pred[wb.NQ + 9:wb.NQ + 14:4])])))
        prev[:] = [np.asarray(new.X_plan[0])]
        if kw.get("schedule") is None:
            V, l0 = plan_cost(mpc.weight_vector(), ref[0], new.X_plan[0], new.U_plan[0])
            rec.append((float(V), float(l0), perr))
        else:
            rec.append((np.nan, np.nan, perr))
        return new, ref
    mpc.run = run
    model = re_.load_model(a.scene)
    out, lines = {}, []
    for sc in a.scenarios:
        for f in a.pushes:
            for dname, ddir in (("fwd", 0.0), ("left", np.pi / 2)):
                if f == 0.0 and dname == "left":
                    continue
                t_push = PUSH_TIME[sc]
                pert = P.Perturbation(push_force_n=f, push_dir_rad=ddir, push_time_s=t_push, push_duration_s=0.1)
                rec.clear()
                prev.clear()
                m, _ = be.run_episode(mpc, model, be.SCENARIOS[sc], pert, state=a.state, seed=0)
                R = np.array(rec)
                t = np.arange(len(R)) / float(cfg.mpc_frequency)
                V, l = R[:, 0], R[:, 1]
                pre = (t >= t_push - 0.5) & (t < t_push)
                l_ss = np.nanmedian(l[pre])
                # recovery window: from the end of the push for 2 s (inside the constant-command window); the
                # nominal model holds again, so the relaxed DP inequality should hold ([grune2017nonlinear])
                i = np.where((t >= t_push + 0.1) & (t < t_push + 2.1) & np.isfinite(V))[0]
                lt = l[i] - l_ss
                big = lt[:-1] > 0.05 * max(lt.max(), 1e-12)      # ticks still away from the steady state
                alpha = (V[i][:-1] - V[i][1:]) / (mpc.shift * np.maximum(lt[:-1], 1e-12))
                al = alpha[big] if f > 0 else np.array([np.nan])
                pe = R[i, 2][1:][big] if f > 0 else np.array([np.nan])     # prediction error at the tick V is measured
                neg = al < 0
                pe_neg = np.nanmedian(pe[neg]) if neg.any() else np.nan
                pe_pos = np.nanmedian(pe[~neg]) if (~neg).any() else np.nan
                tag = f"{sc} {f:.0f} N {dname}"
                line = (f"{tag:22s} {'FELL' if m['fell'] else 'ok  '} peak l-l_ss {lt.max():.3g}  ticks {big.sum():3d}  "
                        f"alpha>0 {100 * np.mean(al > 0):3.0f} %  >=0.1 {100 * np.mean(al >= 0.1):3.0f} %  "
                        f"median {np.nanmedian(al):+.2f}  min {np.nanmin(al):+.2f}  V {V[i][0]:.3g}->{V[i][-1]:.3g}  "
                        f"pred.err median: alpha<0 {pe_neg:.3f} / alpha>=0 {pe_pos:.3f}")
                print(line, flush=True)
                lines.append(line)
                key = f"{sc}_{int(f)}_{dname}"
                out[key + "_V"], out[key + "_l"], out[key + "_alpha"], out[key + "_perr"] = V, l, al, R[:, 2]
    np.savez(a.out, **out, summary="\n".join(lines), settings=" ".join(a.set))


if __name__ == "__main__":
    main()
