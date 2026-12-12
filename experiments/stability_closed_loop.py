"""D-84: local exponential stability of the implemented closed loop (whole-body MPC + joint PD + MuJoCo plant),
by Lyapunov's indirect method on its sampled map.

The closed loop is a discrete-time system over one MPC period (20 ms = 10 physics steps):

    z+ = Phi(z),   z = (plant state, controller memory)

  plant:      qpos, qvel; qpos, qvel of the previous physics step (after mj_step MuJoCo's kinematic quantities, which
              _gather_raw_state reads, still belong to the state before the step); qacc_warmstart (MuJoCo's
              constraint solver runs 10 iterations from it, so it is a state of the simulated plant)
  controller: the RTI warm start (X, U, costates V, Veq, inequality multipliers Vineq and slacks, regularisation),
              the shaped command profile ref_rate, the yaw-disturbance estimate dist, the previous plan's yaw rate
              at stages 0-1 (the observer's prediction, D-35), the heading unwrap theta_prev.

Phi is exactly the loop of baseline_eval.run_episode with state="true" and no perturbation: at the period's first
physics step process_state + one MPC tick (run), then at every physics step whole_body_run + mj_step.

At a steady motion under a constant command (standing, rolling straight) z* is a relative equilibrium: Phi(z*)
differs from z* only along the symmetries (base x, y translation, heading, wheel angles: 5 directions). J = dPhi/dz
at z*, computed by central differences of the whole loop. The symmetry directions span an invariant subspace of J
with eigenvalue 1 (a Jordan coupling inside it, e.g. heading -> lateral drift while rolling, is allowed). If that
subspace is exactly 5-dimensional and every other eigenvalue lies inside the unit circle (spectral radius of the
map induced on the complement < 1), the steady motion is locally exponentially stable modulo position, heading and
wheel angles: Lyapunov's indirect method for maps ([elaydi2005introduction]; continuous-time form
[khalil2002nonlinear], Theorem 4.7), applied to the map reduced by the symmetries. The result holds for the implemented
controller, real-time iteration included (a dynamic feedback: the warm start is part of the state, as in the RTI
analysis of [diehl2005nominal]), with exact state feedback (no estimator) and MuJoCo as the plant.

    PYTHONPATH=. JAX_PLATFORMS=cpu .pixi/envs/default/bin/python experiments/stability_closed_loop.py \
        --speeds 0 1 3 --out ../results/20261210_closed_loop/jac.npz

See D-84 in docs/DECISIONS.md.
"""
import argparse
import os
import sys
import time

import jax.numpy as jnp
import mujoco
import numpy as np
import scipy.linalg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_eval as be  # noqa: E402
import robustness_eval as re_  # noqa: E402
import mpx.utils.sim as sim_utils  # noqa: E402
import mpx.utils.tita_wb as wb  # noqa: E402
from mpx.examples.mjx_tita import _gather_raw_state, _reset_to_initial_state  # noqa: E402

MEM_PLAIN = ("X", "U", "V", "Veq", "ref_rate", "dist")
MEM_LOG = ("Vineq", "slack", "reg")          # positive variables: perturbed in log coordinates


class ClosedLoop:
    def __init__(self, mpc, model):
        self.mpc, self.model = mpc, model
        self.data = mujoco.MjData(model)
        self.base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, be.config.base_body_name)
        self.contacts = sim_utils.geom_ids(model, be.config.contact_frame)
        self.steps = round(be.config.simulation_frequency / be.config.mpc_frequency)
        assert be.config.wbc_period_steps == 1, "the map assumes the torque layer at every physics step (D-77)"
        self.nv = model.nv

    # ---------------------------------------------------------------------------------------------- the map
    def initial(self):
        d = self.data
        _reset_to_initial_state(self.model, d)
        return dict(qp=d.qpos.copy(), qv=d.qvel.copy(), qp0=d.qpos.copy(), qv0=d.qvel.copy(),
                    qacc=d.qacc_warmstart.copy(), theta=0.0, mpc=self.mpc.reset())

    def _load(self, z):
        d = self.data
        d.qpos[:], d.qvel[:] = z["qp0"], z["qv0"]
        mujoco.mj_forward(self.model, d)            # derived quantities of the previous physics step
        d.qpos[:], d.qvel[:] = z["qp"], z["qv"]
        d.qacc_warmstart[:] = z["qacc"]

    def period(self, z, cmd):
        d, mpc = self.data, self.mpc
        self._load(z)
        st, theta = z["mpc"], z["theta"]
        for j in range(self.steps):
            raw = _gather_raw_state(self.model, d, self.base, self.contacts)
            tita_state, x0, theta = mpc.process_state(*raw, theta)
            q, v = jnp.asarray(d.qpos.copy())[None], jnp.asarray(d.qvel.copy())[None]
            if j == 0:
                st, _ = mpc.run(st, x0[None, :], jnp.asarray(cmd)[None, :], qpos=q, qvel=v,
                                ground=jnp.asarray([[tita_state[8], tita_state[11]]]))
            st, tau, _, _, _, _ = mpc.whole_body_run(st, x0, q, v)
            d.ctrl[:] = np.asarray(tau[0])
            qp0, qv0 = d.qpos.copy(), d.qvel.copy()
            mujoco.mj_step(self.model, d)
        return dict(qp=d.qpos.copy(), qv=d.qvel.copy(), qp0=qp0, qv0=qv0, qacc=d.qacc_warmstart.copy(),
                    theta=float(theta), mpc=st)

    # ---------------------------------------------------------------------------------------------- coordinates
    def layout(self, z):
        """Blocks of the coordinate vector: (name, size). Plant positions in MuJoCo's tangent space (nv)."""
        st = z["mpc"]
        blocks = [("qp", self.nv), ("qv", self.nv), ("qp0", self.nv), ("qv0", self.nv), ("qacc", self.nv),
                  ("theta", 1)]
        blocks += [(k, int(np.asarray(getattr(st, k)).size)) for k in MEM_PLAIN + MEM_LOG]
        blocks += [("Xplan_w", 2)]
        return blocks

    def diff(self, a, b):
        """Coordinates of a relative to b (a ominus b)."""
        out = []
        for k in ("qp", "qp0"):
            dq = np.zeros(self.nv)
            mujoco.mj_differentiatePos(self.model, dq, 1.0, b[k], a[k])
            out.append(dq)
            out.append(a["qv" if k == "qp" else "qv0"] - b["qv" if k == "qp" else "qv0"])
        out = [out[0], out[1], out[2], out[3]]
        out.append(a["qacc"] - b["qacc"])
        out.append(np.array([a["theta"] - b["theta"]]))
        sa, sb = a["mpc"], b["mpc"]
        for k in MEM_PLAIN:
            out.append(np.ravel(np.asarray(getattr(sa, k)) - np.asarray(getattr(sb, k))))
        for k in MEM_LOG:
            out.append(np.ravel(np.log(np.asarray(getattr(sa, k))) - np.log(np.asarray(getattr(sb, k)))))
        w = wb.NQ + 5
        out.append(np.asarray(sa.X_plan)[0, 0:2, w] - np.asarray(sb.X_plan)[0, 0:2, w])
        return np.concatenate(out)

    def perturb(self, z, dz):
        """z (+) dz, dz in the coordinates of diff."""
        z = dict(z)
        i = 0
        for k in ("qp", "qv", "qp0", "qv0", "qacc"):
            seg = dz[i:i + self.nv]
            i += self.nv
            if k in ("qp", "qp0"):
                q = z[k].copy()
                mujoco.mj_integratePos(self.model, q, seg, 1.0)
                z[k] = q
            else:
                z[k] = z[k] + seg
        z["theta"] = z["theta"] + dz[i]
        i += 1
        st = z["mpc"]
        rep = {}
        for k in MEM_PLAIN + MEM_LOG:
            arr = np.asarray(getattr(st, k))
            seg = dz[i:i + arr.size].reshape(arr.shape)
            i += arr.size
            rep[k] = jnp.asarray(arr * np.exp(seg) if k in MEM_LOG else arr + seg)
        Xp = np.asarray(st.X_plan).copy()
        Xp[0, 0:2, wb.NQ + 5] += dz[i:i + 2]
        i += 2
        rep["X_plan"] = jnp.asarray(Xp)
        z["mpc"] = st.replace(**rep)
        return z

    def labels(self, z):
        names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"j{j}" for j in range(self.model.njnt)]
        dof = ["base_x", "base_y", "base_z", "base_rx", "base_ry", "base_rz"] + names[1:]
        lab = []
        for name, n in self.layout(z):
            if name in ("qp", "qv", "qp0", "qv0", "qacc"):
                lab += [f"{name}:{dof[i]}" for i in range(n)]
            else:
                lab += [f"{name}[{i}]" for i in range(n)]
        return lab


def scale_of(loop, z):
    """Typical size of each coordinate (scaled coordinates s = dz / scale, for conditioning)."""
    s = []
    s += [np.ones(loop.nv)] * 4 + [np.maximum(1.0, np.abs(z["qacc"]))]
    s.append(np.ones(1))
    st = z["mpc"]
    for k in MEM_PLAIN:
        s.append(np.maximum(1.0, np.abs(np.ravel(np.asarray(getattr(st, k))))))
    for k in MEM_LOG:
        s.append(np.ones(np.asarray(getattr(st, k)).size))
    s.append(np.ones(2))
    return np.concatenate(s)


def settle(loop, v, w, h, t_stand=1.0, t_total=8.0):
    z = loop.initial()
    n = round(t_total * be.config.mpc_frequency)
    n_stand = round(t_stand * be.config.mpc_frequency)
    traj = []
    for k in range(n):
        cmd = np.array([0.0, 0.0, 0.0, h]) if k < n_stand else np.array([v, 0.0, w, h])
        z = loop.period(z, cmd)
        traj.append(z)
    return z, traj


def drift_mask(loop, labels):
    """Coordinates that a steady motion moves along (base x, y; wheel angles): excluded from the residual."""
    keys = ("base_x", "base_y", "leg_4")
    m = np.array([lab.startswith(("qp:", "qp0:")) and any(k in lab for k in keys) for lab in labels])
    # warm-start states X (n, N+1, 29): base x, y (0, 1) and wheel angles of every stage
    off = sum(n for name, n in loop.layout_cache[:6])
    nX = loop.layout_cache[6][1]
    Xidx = np.arange(nX).reshape(-1, wb.NX)
    cols = [0, 1] + [7 + j for j in wb.WHEEL_JOINTS]
    m[off + Xidx[:, cols].ravel()] = True
    return m


def symmetry_vectors(lab, S):
    """Scaled-coordinate directions of the closed loop's symmetries that are translations of coordinates:
    base x, base y, left / right wheel angle (plant positions now and one physics step before, and the same
    component of every warm-start stage X). Phi commutes with them, so J s = s must hold."""
    lab = list(lab)
    off = lab.index("X[0]")
    nX = sum(1 for l in lab if l.startswith("X["))
    Xidx = off + np.arange(nX).reshape(-1, wb.NX)
    out = {}
    for dof, col in (("base_x", 0), ("base_y", 1), ("joint_left_leg_4", 7 + wb.WHEEL_JOINTS[0]),
                     ("joint_right_leg_4", 7 + wb.WHEEL_JOINTS[1])):
        s = np.zeros(len(S))
        s[[i for i, l in enumerate(lab) if l in (f"qp:{dof}", f"qp0:{dof}")]] = 1.0
        s[Xidx[:, col]] = 1.0
        out[dof] = s / S
    return out


def analyse(lab, S, J, J2, tag, T, tol=1e-4):
    """Spectrum of J and the neutral eigenvalue 1 (Lyapunov's indirect method modulo symmetries, D-84):
      * its algebraic multiplicity m (eigenvalues within tol of 1);
      * semisimplicity: the m eigenvectors are linearly independent (condition number of the normalised
        eigenvector matrix; a Jordan block makes them nearly parallel and the number blow up);
      * the symmetry directions lie in that eigenspace (distance of each, normalised);
      * the spectrum of the map induced on the orthogonal complement of the eigenspace: the closed loop modulo
        the neutral directions. Its spectral radius < 1 is the local exponential stability claim.
    J2: the Jacobian with the second difference step (numerical check)."""
    n = len(S)
    lam, Vec = np.linalg.eig(J)
    o = np.argsort(-np.abs(lam))
    lam, Vec = lam[o], Vec[:, o]
    lam2 = np.linalg.eigvals(J2)
    lam2 = lam2[np.argsort(-np.abs(lam2))]
    i1 = np.where(np.abs(lam - 1.0) < tol)[0]
    # Invariant subspace of the eigenvalues at 1 from the ordered real Schur form (orthonormal, robust also when
    # the eigenvalue is not semisimple: rolling, a heading error makes the lateral position drift - a Jordan block
    # inside the symmetry directions, which does not affect stability modulo the symmetries).
    _, Z, sdim = scipy.linalg.schur(J, output="real", sort=lambda re, im: abs(re - 1.0) < tol and abs(im) < tol)
    N_ = Z[:, :sdim]
    JT = N_.T @ J @ N_
    cond = float(np.abs(JT - np.eye(sdim)).max())            # 0: semisimple; > 0: Jordan coupling in the subspace
    sym = symmetry_vectors(lab, S)
    sym_res = {k: float(np.linalg.norm(J @ s - s) / np.linalg.norm(s)) for k, s in sym.items()}
    in_E = {k: float(np.linalg.norm(s - N_ @ (N_.T @ s)) / np.linalg.norm(s)) for k, s in sym.items()}
    C = scipy.linalg.null_space(N_.T)
    Jq = C.T @ J @ C
    mu, W = np.linalg.eig(Jq)
    o = np.argsort(-np.abs(mu))
    mu, W = mu[o], W[:, o]
    rho = float(np.abs(mu[0]))
    rest = lam[np.abs(lam - 1.0) >= tol]
    dcol = np.abs(J2 - J).max(axis=0)
    noisy = np.argsort(-dcol)[:5]
    print(f"[{tag}] eigenvalue 1: multiplicity {len(i1)} (eigenvalues " +
          " ".join(f"{x.real:.7f}{x.imag:+.1e}j" for x in lam[i1]) + f"), Schur subspace dim {sdim}, max |N' J N - I| {cond:.1e}",
          flush=True)
    print(f"[{tag}] symmetries |J s - s| / |s|: " + ", ".join(f"{k} {v:.1e}" for k, v in sym_res.items()) +
          "; distance from the eigenspace: " + ", ".join(f"{k} {v:.1e}" for k, v in in_E.items()), flush=True)
    print(f"[{tag}] modulo the neutral directions: spectral radius {rho:.5f} (largest other eigenvalue of J "
          f"{np.abs(rest[0]):.5f}); time constant {-T / np.log(rho) if rho < 1 else np.inf:.3f} s; leading: " +
          " ".join(f"{x.real:+.4f}{x.imag:+.4f}j" for x in mu[:8]), flush=True)
    print(f"[{tag}] 2nd step size: leading |eig| " + " ".join(f"{abs(x):.5f}" for x in lam2[:len(i1) + 4]) +
          f"; max |J(h1) - J(h2)| {dcol.max():.1e}, columns " + ", ".join(f"{lab[i]} {dcol[i]:.1e}" for i in noisy),
          flush=True)
    for i in range(6):
        v = C @ W[:, i]
        v = np.real(v / v[np.argmax(np.abs(v))])
        top = np.argsort(-np.abs(v))[:5]
        print(f"   mode {mu[i].real:+.5f}{mu[i].imag:+.5f}j: " + ", ".join(f"{lab[t]} {v[t]:+.2f}" for t in top),
              flush=True)
    return dict(eig=lam, eig2=lam2, mult=len(i1), sdim=sdim, jordan=cond, rho=rho, mu=mu,
                sym_res=np.array(list(sym_res.values())), in_E=np.array(list(in_E.values())))


def validate(loop, z, cmd, J, S, lab, amp, n, tag):
    """Linear prediction J^k d vs the nonlinear closed loop from z* (+) d, d a random plant perturbation of size
    amp (scaled coordinates). Error in the plant coordinates (qp, qv), relative to the initial perturbation."""
    plant = np.array([l.startswith(("qp:", "qv:")) for l in lab])
    rng = np.random.default_rng(0)
    d0 = rng.standard_normal(len(S)) * plant
    d0 *= amp / np.linalg.norm(d0)
    za, zb, x = loop.perturb(z, d0 * S), z, d0.copy()
    err, nrm = [], []
    for k in range(n):
        za, zb = loop.period(za, cmd), loop.period(zb, cmd)
        x = J @ x
        d = loop.diff(za, zb) / S
        err.append(np.linalg.norm((d - x)[plant]))
        nrm.append(np.linalg.norm(d[plant]))
    err, nrm = np.array(err), np.array(nrm)
    print(f"[{tag}] validation, plant perturbation {amp:.0e}, {n} periods: max |nonlinear - linear| (plant) / |d0| "
          f"{err.max() / amp:.2e}; |d (plant)| / |d0| after 1, 10, {n} periods: {nrm[0] / amp:.3f}, "
          f"{nrm[min(9, n - 1)] / amp:.3f}, {nrm[-1] / amp:.3f}", flush=True)
    return np.stack([err, nrm])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", nargs="+", default=[])
    p.add_argument("--speeds", nargs="+", type=float, default=[0.0, 1.0, 3.0])
    p.add_argument("--yaw_rate", type=float, default=0.0)
    p.add_argument("--height", type=float, default=None)
    p.add_argument("--h", nargs="+", type=float, default=[1e-6, 1e-5], help="difference steps (scaled coords)")
    p.add_argument("--validate", type=int, default=50, help="periods of the linear-vs-nonlinear check (0 = off)")
    p.add_argument("--validate_amp", nargs="+", type=float, default=[1e-4, 1e-6],
                   help="size of the initial plant perturbation (scaled coordinates: m, rad, m/s, rad/s)")
    p.add_argument("--t_settle", type=float, default=15.0)
    p.add_argument("--out", required=True)
    p.add_argument("--analyse", action="store_true", help="re-analyse the Jacobians saved in --out, no simulation")
    a = p.parse_args()
    if a.analyse:
        f = np.load(a.out)
        T = 1.0 / be.config.mpc_frequency
        for k in f.files:
            if k.endswith("_J"):
                tag = k[:-2]
                analyse(f["labels"], f[tag + "_S"], f[k], f[tag + "_J2"], tag, T)
        return
    be.apply_overrides(be.config, ["preset=wb_fast"] + a.set)
    h_cmd = float(be.config.com_z_to_track) if a.height is None else a.height
    mpc = be.make_controller(be.config)
    model = re_.load_model("flat")
    loop = ClosedLoop(mpc, model)
    out = {}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for v in a.speeds:
        tag = f"v{v:g}_w{a.yaw_rate:g}"
        cmd = np.array([v, 0.0, a.yaw_rate, h_cmd])
        z, traj = settle(loop, v, a.yaw_rate, h_cmd, t_total=a.t_settle)
        loop.layout_cache = loop.layout(z)
        lab = loop.labels(z)
        mask = drift_mask(loop, lab)
        # 1) reproduction: Phi from the restored state equals the loop's own next state
        z1 = loop.period(z, cmd)
        z1b = loop.period(z, cmd)
        rep = np.abs(loop.diff(z1, z1b)).max()
        # 2) relative equilibrium: Phi(z*) - z* outside the drift directions
        r = loop.diff(z1, z)
        r[mask] = 0.0
        S = scale_of(loop, z)
        worst = np.argsort(-np.abs(r / S))[:5]
        print(f"[{tag}] n = {len(S)}; reproducibility {rep:.1e}; steady-state residual |Phi(z*) - z*| (scaled, "
              f"drift excluded) max {np.abs(r / S).max():.2e} at " + ", ".join(f"{lab[i]} {r[i]:+.1e}" for i in worst),
              flush=True)
        # 3) Jacobian by central differences in scaled coordinates
        Js = []
        for h in a.h:
            tic = time.time()
            J = np.zeros((len(S), len(S)))
            for j in range(len(S)):
                e = np.zeros(len(S))
                e[j] = h * S[j]
                fp = loop.diff(loop.period(loop.perturb(z, e), cmd), z1)
                fm = loop.diff(loop.period(loop.perturb(z, -e), cmd), z1)
                J[:, j] = (fp - fm) / (2 * h) / S
            Js.append(J)
            print(f"[{tag}] J with h {h:.0e}: {time.time() - tic:.0f} s", flush=True)
        J = Js[0]
        T = 1.0 / be.config.mpc_frequency
        info = analyse(lab, S, J, Js[-1], tag, T)
        val = {}
        for amp in a.validate_amp if a.validate else []:
            val[amp] = validate(loop, z, cmd, J, S, lab, amp, a.validate, tag)
        out.update({f"{tag}_J": J, f"{tag}_J2": Js[-1], f"{tag}_S": S, f"{tag}_resid": r,
                    **{f"{tag}_{k}": v for k, v in info.items()},
                    **{f"{tag}_val{amp:g}": v for amp, v in val.items()}})
        out["labels"] = np.array(lab)
        np.savez(a.out, **out, settings=" ".join(["preset=wb_fast"] + a.set))
    print("saved", a.out)


if __name__ == "__main__":
    main()
