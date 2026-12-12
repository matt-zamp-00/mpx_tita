"""D-84: summary table of the closed-loop Jacobians saved by stability_closed_loop.py.

    PYTHONPATH=. .pixi/envs/default/bin/python experiments/stability_closed_loop_summary.py ../results/20261210_closed_loop/jac_*.npz

Columns: number of eigenvalues at 1 (expected 5: x, y, heading, two wheel angles); largest distance of the four
translation symmetries from the eigenvalue-1 invariant subspace; spectral radius modulo that subspace and its time
constant -T / ln(rho); the slowest mode, the block of the state that carries most of it and its share in plant
coordinates; the slowest mode with more than half of its weight in plant coordinates ("robot-dominated");
eigenvalues of the command-shaping profile (ref_rate: receives no feedback); validation error of the linear
prediction (max over the periods, relative to the initial perturbation) for perturbations 1e-4 and 1e-6.
Blocks V, Veq, Vineq, reg, qacc, theta are left out of the mode analysis: they do not act on the rest of the state
(|J[other, block]| <= 1e-5, checked in D-84), so their eigenvalues are 0 or decoupled.
"""
import sys

import numpy as np
import scipy.linalg

sys.path.insert(0, "experiments")
from stability_closed_loop import symmetry_vectors  # noqa: E402

OUTPUT_ONLY = ["V", "Veq", "qacc", "theta", "Vineq", "reg"]
T = 0.02

print(f"{'case':10s} {'#lam=1':>6s} {'sym.dist':>8s} {'rho':>8s} {'tau s':>6s}  {'slowest mode':28s} {'robot-dom.':>10s} {'tau s':>6s} "
      f"{'ref_rate':>12s} {'val.err 1e-4 / 1e-6':>20s} {'max|blk->rest|':>14s}")
for fn in sys.argv[1:]:
    f = np.load(fn)
    tag = [k[:-2] for k in f.files if k.endswith("_J")][0]
    J, lab, S = f[tag + "_J"], f["labels"], f[tag + "_S"]
    blk = np.array([l.split("[")[0].split(":")[0] for l in lab])
    lam = np.linalg.eigvals(J)
    one = np.abs(lam - 1) < 1e-4
    rho = np.abs(lam[~one]).max()
    _, Z, sdim = scipy.linalg.schur(J, output="real", sort=lambda re, im: abs(re - 1.0) < 1e-4 and abs(im) < 1e-4)
    N_ = Z[:, :sdim]
    dist = max(np.linalg.norm(s - N_ @ (N_.T @ s)) / np.linalg.norm(s) for s in symmetry_vectors(lab, S).values())
    out_only = np.isin(blk, OUTPUT_ONLY)
    leak = np.abs(J[np.ix_(~out_only, out_only)]).max()
    core = ~out_only
    l, W = np.linalg.eig(J[np.ix_(core, core)])
    o = np.argsort(-np.abs(l))
    l, W = l[o], W[:, o]
    bc = blk[core]
    plant = np.isin(bc, ["qp", "qv", "qp0", "qv0"])
    fr = np.linalg.norm(W[plant], axis=0) / np.linalg.norm(W, axis=0)
    k = int(np.sum(np.abs(l - 1) < 1e-4))
    nb = {b: np.linalg.norm(W[bc == b, k]) for b in dict.fromkeys(bc)}
    top = max(nb, key=nb.get)
    rd = next(i for i in range(k, len(l)) if fr[i] > 0.5)
    rr = sorted(np.abs(np.linalg.eigvals(J[np.ix_(blk == "ref_rate", blk == "ref_rate")])))[::-1][:2]
    val = " / ".join(f"{f[tag + '_val' + a][0].max() / x:.1e}" for a, x in (("0.0001", 1e-4), ("1e-06", 1e-6))
                     if tag + "_val" + a in f.files)
    case = fn.split("jac_")[-1][:-4]
    print(f"{case:10s} {one.sum():6d} {dist:8.1e} {rho:8.5f} {-T / np.log(rho):6.2f}  "
          f"{abs(l[k]):.4f} ({top}, {fr[k]:.0%} plant){'':4s} {abs(l[rd]):10.4f} {-T / np.log(abs(l[rd])):6.3f} "
          f"{' '.join(f'{x:.3f}' for x in rr):>12s} {val:>20s} {leak:14.1e}")
