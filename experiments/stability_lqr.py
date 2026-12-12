"""D-79: LQR terminal cost of the whole-body MPC, offline. Linearises the model about rolling steady states,
solves the DARE with the stage cost's Gauss-Newton weights and saves P (mpx/data/tita/wb_lqr_terminal.npz).

    PYTHONPATH=. JAX_PLATFORMS=cpu .pixi/envs/default/bin/python experiments/stability_lqr.py [--heights ...]
"""
import argparse
import os
import sys

import jax.numpy as jnp
import mujoco
import numpy as np

import mpx.config.config_tita as cfg
import mpx.utils.tita_wb as wb
import mpx.utils.tita_wb_lqr as lqr
from mpx.utils.mpc_wrapper_tita_wb import LEG_H, LEG_KNEE

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_eval as be  # noqa: E402  (presets / --set overrides)


def reference_row(model, xs, speed, yaw_rate, h):
    pcom, _, _ = model.com(xs)
    row = jnp.zeros(wb.N_REF)
    row = row.at[0].set(pcom[2]).at[1].set(speed).at[5].set(yaw_rate).at[8:10].set(1.0)
    return row.at[25].set(np.sqrt(9.81 / h))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", nargs="+", default=["preset=wb_fast"])
    p.add_argument("--heights", nargs="+", type=float, default=[0.30, 0.35, 0.40])
    p.add_argument("--speeds", nargs="+", type=float, default=[0.0, 1.0, 3.0])
    p.add_argument("--yaw_rates", nargs="+", type=float, default=[0.0])
    p.add_argument("--out", default=None)
    a = p.parse_args()
    be.apply_overrides(be.config, a.set)
    mj = mujoco.MjModel.from_xml_path(cfg.model_path)
    model = wb.Model(mj, cfg.body_name, cfg.wheel_radius, cfg.base_body_name)
    q_nom = jnp.asarray(cfg.q0, dtype=jnp.float64)
    W = jnp.sqrt(jnp.array([float(cfg.W_wb[k]) for k in wb.WB_WEIGHT_KEYS]))
    N, dt = cfg.N, cfg.dt_mpc
    parameter = jnp.concatenate([jnp.zeros(3), jnp.zeros(wb.TERM_P)])
    out = dict(h=[], speed=[], yaw_rate=[], P=[], K=[], rho=[], rho_open=[])
    for h in a.heights:
        knee = float(jnp.interp(h, LEG_H, LEG_KNEE))
        for v in a.speeds:
            for w in a.yaw_rates:
                xs, us = lqr.steady_state(model, q_nom, knee, speed=v, yaw_rate=w)
                ref = jnp.broadcast_to(reference_row(model, xs, v, w, h), (N + 1, wb.N_REF))
                res = lambda x, u: wb.residual(model, N, q_nom, float(np.sqrt(9.81 / 0.4)), W, ref, x, u, 0)
                e_chk = np.asarray(lqr.coords(lqr.retract(model, jnp.zeros(lqr.NE), xs), xs))
                lin = lqr.linearise(model, dt, float(cfg.wb_contact_T), res, xs, us, parameter)
                P, K, rho = lqr.dare(lin)
                rho_open = max(abs(np.linalg.eigvals(lin["A"])))
                pcom, _, _ = model.com(xs)
                print(f"h {h:.2f} (CoM {float(pcom[2]):.3f}) v {v:.1f} w {w:.1f}: |e(retract(0))| {np.abs(e_chk).max():.1e}, "
                      f"|eq(x*,u*)| {np.abs(lin['eq0']).max():.1e}, rank C_u {np.linalg.matrix_rank(lin['Cu'])}, "
                      f"inputs {lin['B'].shape[1]}, open-loop rho {rho_open:.3f}, LQR rho {rho:.3f}, "
                      f"eig P [{np.linalg.eigvalsh(P).min():.2e}, {np.linalg.eigvalsh(P).max():.2e}], DARE iters {lin['dare_iters']} rel. residual {lin['dare_residual']:.1e}")
                for k, val in dict(h=h, speed=v, yaw_rate=w, P=P, K=K, rho=rho, rho_open=rho_open).items():
                    out[k].append(val)
    if a.out:
        np.savez(a.out, **{k: np.asarray(v) for k, v in out.items()}, weights=str(dict(cfg.W_wb)), N=N, dt=dt)
        print("saved", a.out)


if __name__ == "__main__":
    main()
