"""D-79: summary of stability_certificate.py runs. Near the steady state alpha = dV / (delta (l - l_ss)) is 0/0 (both
terms are noise), so the decrease condition is read where the robot is away from it: the ticks whose shifted stage
cost l - l_ss is in the top 25 % of its window ("transient ticks"). Reported: share of transient ticks with V
decreasing (alpha > 0) and with alpha >= 0.1, and the median alpha there.

    python experiments/stability_certificate_summary.py results/.../cert_*.npz
"""
import sys

import numpy as np

import stability_certificate as sc  # noqa: F401  (windows)
import baseline_eval as be


def transient_alphas(V, l, t, scenario, top=0.25, settle=1.5):
    out = []
    for t0, t1 in sc.windows(scenario, settle):
        i = np.where((t >= t0) & (t < t1) & np.isfinite(V))[0]
        if len(i) < 10:
            continue
        Vi, li = V[i], l[i]
        l_ss = np.percentile(li, 2)
        den = 0.8 * (li[:-1] - l_ss)
        cut = np.quantile(den, 1.0 - top)
        k = den >= max(cut, 1e-12)
        out.append((Vi[:-1] - Vi[1:])[k] / den[k])
    return np.concatenate(out) if out else np.array([])


def main(paths):
    for p in paths:
        d = np.load(p, allow_pickle=True)
        keys = sorted({k.rsplit("_", 1)[0] for k in d.files if k.endswith("_V")})
        allv = []
        rows = []
        for key in keys:
            scen = key.rsplit("_", 1)[0]
            V, l = d[key + "_V"], d[key + "_l"]
            t = np.arange(len(V)) / 50.0
            a = transient_alphas(V, l, t, scen)
            allv.append(a)
            if len(a):
                rows.append(f"    {key:14s} n {len(a):3d}  >0 {100 * np.mean(a > 0):3.0f} %  >=0.1 {100 * np.mean(a >= 0.1):3.0f} %  "
                            f"median {np.median(a):+.2f}")
        a = np.concatenate(allv)
        print(f"{p}: transient ticks {len(a)}, alpha > 0: {100 * np.mean(a > 0):.0f} %, alpha >= 0.1: "
              f"{100 * np.mean(a >= 0.1):.0f} %, median {np.median(a):+.2f}")
        if "-v" in sys.argv:
            print("\n".join(rows))


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if a != "-v"])
