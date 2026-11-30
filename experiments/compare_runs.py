"""Paired comparison of controllers on the same benchmark cases (branch `baseline`, 2026-11-30).

Each argument is NAME=DIR[,DIR...]: the metrics.csv files of the run directories are concatenated
(e.g. one directory per scene). Cases are matched on (scene, scenario, seed). For every pair of
controllers: successes, the discordant pairs (fixed / broken) and the exact two-sided McNemar p
(binomial test on the discordant pairs). Also per scene, the curb crossings, and tracking error
(mean steady rmse_v / rmse_w on cases both survive).

Usage:
    python experiments/compare_runs.py original=results/A_flat,results/A_steps tuned=...
"""
import csv
import math
import sys
from collections import OrderedDict


def load(dirs):
    rows = {}
    for d in dirs.split(","):
        with open(f"{d}/metrics.csv") as f:
            for r in csv.DictReader(f):
                rows[(r["scene"], r["scenario"], int(r["seed"]))] = r
    return rows


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def ok(r):
    return r["fell"] in ("False", "false", "0")


def main(args):
    runs = OrderedDict()
    for a in args:
        name, _, dirs = a.partition("=")
        runs[name] = load(dirs)
    keys = sorted(set.intersection(*[set(r) for r in runs.values()]))
    print(f"{len(keys)} common cases")
    groups = OrderedDict(all=lambda k: True)
    for sc in sorted({k[0] for k in keys}):
        groups[sc] = (lambda s: lambda k: k[0] == s)(sc)
    groups["curb crossings"] = lambda k: k[0] == "steps" and k[1] in ("vx_step", "backward", "arc")
    groups["off curbs"] = lambda k: not (k[0] == "steps" and k[1] in ("vx_step", "backward", "arc"))
    for sn in sorted({k[1] for k in keys}):
        groups[f"scenario {sn}"] = (lambda s: lambda k: k[1] == s)(sn)
    print(f"{'group':22s} {'n':>4s} " + " ".join(f"{n:>12s}" for n in runs))
    for g, sel in groups.items():
        ks = [k for k in keys if sel(k)]
        print(f"{g:22s} {len(ks):4d} " + " ".join(
            f"{sum(ok(runs[n][k]) for k in ks):5d} ({100 * sum(ok(runs[n][k]) for k in ks) / max(len(ks), 1):3.0f}%)"
            for n in runs))
    names = list(runs)
    print("\nPaired (row vs column): fixed / broken, McNemar p")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            fixed = sum((not ok(runs[a][k])) and ok(runs[b][k]) for k in keys)
            broken = sum(ok(runs[a][k]) and not ok(runs[b][k]) for k in keys)
            print(f"  {a} -> {b}: {fixed} fixed / {broken} broken, p = {mcnemar(fixed, broken):.3g}")
    print("\nTracking on cases every controller survives (mean steady rmse):")
    both = [k for k in keys if all(ok(runs[n][k]) for n in names)]
    for n in names:
        rv = [float(runs[n][k]["rmse_v_steady"]) for k in both]
        rw = [float(runs[n][k]["rmse_w_steady"]) for k in both]
        tl = [float(runs[n][k]["max_tilt_deg"]) for k in both]
        mpc = [float(runs[n][k]["mpc_ms_mean"]) for k in keys]
        print(f"  {n:12s} n={len(both)} rmse_v {sum(rv) / len(rv):.4f} rmse_w {sum(rw) / len(rw):.4f} "
              f"max tilt {sum(tl) / len(tl):.1f} deg, mpc {sum(mpc) / len(mpc):.1f} ms")


if __name__ == "__main__":
    main(sys.argv[1:])
