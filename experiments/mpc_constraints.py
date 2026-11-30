"""Constraint satisfaction of the MPC plans (branch `baseline`, 2026-11-30).

The original MPC (mpc_solver="fddp") puts the physics of the reduced model into the cost as
penalties (w_eq = 1e6): zero centroidal moment of the contact forces, contact on the ground,
fz >= 0 and the input bounds; it has no friction cone. The constrained MPC (mpc_solver="ip")
imposes them as constraints. This script runs episodes and evaluates, on every plan the MPC
returns (all N nodes), the same constraint functions (objectives.wheeled_dfcip_equality /
_inequality, with the friction cone mu = config.mu_mpc), so both solvers are measured with
one yardstick.

Usage (from the mpx_tita root):
    JAX_PLATFORMS=cpu pixi run python experiments/mpc_constraints.py --set mpc_solver=ip
Prints per-episode statistics of: moment residual |sum (p_i - p) x f_i| (N*m), its value as a
fraction of the gravity moment scale m*g*h, contact residual (m/s), friction-cone and
unilateral violation max(g, 0) (N), input-bound violation, and the dynamics defects.
"""
import argparse
import json
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

import baseline_eval as be
import perturbations as P
import mpx.utils.objectives as obj

CASES = [
    ("flat", "vx_step", P.Perturbation(), "nominal"),
    ("flat", "vx_fast", P.Perturbation(), "nominal"),
    ("flat", "arc", P.Perturbation(), "nominal"),
    ("flat", "stand", P.Perturbation(push_force_n=150.0), "push fwd 150"),
    ("flat", "vx_fast", P.Perturbation(friction_scale=0.4), "friction 0.4"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", nargs="+", default=[])
    ap.add_argument("--out", default=None, help="json file for the statistics")
    args = ap.parse_args()
    os.chdir(be.repo_root)
    be.apply_overrides(be.config, args.set)
    cfg = be.config
    mpc = be.mpc_wrapper_dfcip.BatchedMPCControllerWrapper(cfg, n_env=1)

    eq = jax.jit(jax.vmap(lambda x, u: obj.wheeled_dfcip_equality(cfg.d, cfg.dt_mpc, x, u, 0)))
    bounds = jnp.array([cfg.W_mpc["W"]["weights"][k] for k in ("a_max", "ac_z_max", "alpha_max")])
    ineq = jax.jit(jax.vmap(lambda x, u: obj.wheeled_dfcip_inequality(cfg.mu_mpc, 0.0, 1e9, x, u, 0, bounds)))
    from mpx.utils import models as dyn
    f = jax.jit(jax.vmap(lambda x, u: dyn.wheeled_dfcip_dynamics(None, cfg.mass, cfg.grav, cfg.dt_mpc, x, u, 0, None)))

    stats = {}
    orig_run = mpc.run
    for scene, scenario, pert, label in CASES:
        rec = []

        def run(state, x0, cmd, phase="W"):
            new_state, ref = orig_run(state, x0, cmd, phase)
            X = np.asarray(new_state.X_plan[0]); U = np.asarray(new_state.U_plan[0])
            h = np.asarray(eq(X[:-1], U)); g = np.asarray(ineq(X[:-1], U))
            defect = np.concatenate([X[0] - np.asarray(x0[0]), (X[1:] - np.asarray(f(X[:-1], U))).ravel()])
            rec.append(dict(moment=np.abs(h[:, :3]).max(), contact=np.abs(h[:, 3]).max(),
                            cone=np.maximum(g[:, 4:12], 0).max(), unilateral=np.maximum(g[:, 0:2], 0).max(),
                            bound=np.maximum(g[:, 12:], 0).max(), defect=np.abs(defect).max(),
                            moment0=np.abs(h[0, :3]).max(), cone0=np.maximum(g[0, 4:12], 0).max()))
            return new_state, ref

        mpc.run = run
        model = be.mujoco.MjModel.from_xml_path(f"mpx/data/tita/scene_{scene}.xml")
        model.opt.timestep = cfg.dt_sim
        m, _ = be.run_episode(mpc, model, be.SCENARIOS[scenario], pert, state="nominal")
        keys = rec[0].keys()
        s = {k: dict(median=float(np.median([r[k] for r in rec])), p95=float(np.percentile([r[k] for r in rec], 95)),
                     max=float(np.max([r[k] for r in rec]))) for k in keys}
        s["fell"] = bool(m["fell"]); s["n_solves"] = len(rec)
        stats[f"{scene}/{scenario}/{label}"] = s
        mg_h = cfg.mass * cfg.grav * 0.4
        print(f"{scene}/{scenario}/{label}: fell={m['fell']}  "
              f"moment med {s['moment']['median']:.2f} p95 {s['moment']['p95']:.2f} max {s['moment']['max']:.2f} N*m "
              f"(max {100 * s['moment']['max'] / mg_h:.1f}% of m*g*h)  "
              f"cone p95 {s['cone']['p95']:.2f} max {s['cone']['max']:.2f} N  "
              f"unilat max {s['unilateral']['max']:.2f} N  bound max {s['bound']['max']:.3f}  "
              f"contact max {s['contact']['max']:.4f}  defect max {s['defect']['max']:.2e}", flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(dict(overrides=args.set, stats=stats), fh, indent=2)


if __name__ == "__main__":
    main()
