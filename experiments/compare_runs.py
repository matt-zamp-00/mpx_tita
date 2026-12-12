"""Paired comparison of controllers on the same benchmark cases (branch `baseline`, 2026-11-30).

Each argument is NAME=DIR[,DIR...]: the metrics.csv files of the run directories are concatenated
(e.g. one directory per scene). Cases are matched on (scene, scenario, seed). For every pair of
controllers: successes, the discordant pairs (fixed / broken), the exact two-sided McNemar p
(binomial test on the discordant pairs) and a paired bootstrap 95 % CI of the survival difference; per controller
a 95 % Wilson interval of the survival rate; paired bootstrap CIs of the tracking differences (D-80). Also per scene, the curb crossings, and tracking error
(mean steady rmse_v / rmse_w on cases both survive).

Usage:
    python experiments/compare_runs.py original=results/A_flat,results/A_steps tuned=...
"""
import csv
import math
import random
import sys
from collections import OrderedDict

N_BOOT = 10000


def wilson(k, n, z=1.96):
    """95 % Wilson score interval of a proportion k / n [@wilson1927probable]: unlike k/n +- z se it stays inside
    [0, 1] and is not degenerate near 100 %, where the survival rates are."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


def boot_ci(values, stat=lambda v: sum(v) / len(v), n_boot=N_BOOT, seed=0):
    """95 % percentile interval of a statistic over cases, resampling the cases with replacement
    [@efron1993bootstrap]; paired data stay paired because one value per case is resampled."""
    rng = random.Random(seed)
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    stats = sorted(stat([values[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    return stats[int(0.025 * n_boot)], stats[int(0.975 * n_boot) - 1]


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


# Curbs on the commanded path of each scenario (scene_steps.xml). "Crossed" = did not fall AND both
# wheels were on every one of them (baseline_eval.curb_metrics, D-51 in docs/DECISIONS.md).
# "arc" is left out: whether its path reaches the curb at all depends on how fast the controller turns.
CURBS = {"vx_step": {"step_1", "step_2"}, "backward": {"step_0"}}


def crossed(r):
    return ok(r) and CURBS[r["scenario"]] <= set(r["curbs_climbed"].split())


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
    groups["curb cases survived"] = lambda k: k[0] == "steps" and k[1] in ("vx_step", "backward", "arc")
    groups["off curbs"] = lambda k: not (k[0] == "steps" and k[1] in ("vx_step", "backward", "arc"))
    for sn in sorted({k[1] for k in keys}):
        groups[f"scenario {sn}"] = (lambda s: lambda k: k[1] == s)(sn)
    print(f"{'group':22s} {'n':>4s} " + " ".join(f"{n:>12s}" for n in runs))
    for g, sel in groups.items():
        ks = [k for k in keys if sel(k)]
        print(f"{g:22s} {len(ks):4d} " + " ".join(
            f"{sum(ok(runs[n][k]) for k in ks):5d} ({100 * sum(ok(runs[n][k]) for k in ks) / max(len(ks), 1):3.0f}%)"
            for n in runs))
    curb = [k for k in keys if k[0] == "steps" and k[1] in CURBS]
    if curb and all("curbs_climbed" in runs[n][k] for n in runs for k in curb):
        for sn in ["all", *CURBS]:
            ks = [k for k in curb if sn in ("all", k[1])]
            print(f"{'crossed ' + sn:22s} {len(ks):4d} " + " ".join(
                f"{sum(crossed(runs[n][k]) for k in ks):5d} ({100 * sum(crossed(runs[n][k]) for k in ks) / max(len(ks), 1):3.0f}%)"
                for n in runs))
        print("\nCurbs crossed, paired (row vs column): fixed / broken, McNemar p")
        for i, a in enumerate(runs):
            for b in list(runs)[i + 1:]:
                fixed = sum((not crossed(runs[a][k])) and crossed(runs[b][k]) for k in curb)
                broken = sum(crossed(runs[a][k]) and not crossed(runs[b][k]) for k in curb)
                print(f"  {a} -> {b}: {fixed} fixed / {broken} broken, p = {mcnemar(fixed, broken):.3g}")
    names = list(runs)
    print("\nPaired (row vs column): fixed / broken, McNemar p")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            fixed = sum((not ok(runs[a][k])) and ok(runs[b][k]) for k in keys)
            broken = sum(ok(runs[a][k]) and not ok(runs[b][k]) for k in keys)
            d = [int(ok(runs[b][k])) - int(ok(runs[a][k])) for k in keys]
            lo, hi = boot_ci(d)
            print(f"  {a} -> {b}: {fixed} fixed / {broken} broken, p = {mcnemar(fixed, broken):.3g}, "
                  f"survival difference {100 * sum(d) / len(d):+.1f} pp, 95 % CI [{100 * lo:+.1f}, {100 * hi:+.1f}] pp")
    print("\nSurvival, 95 % Wilson interval:")
    for n in names:
        k = sum(ok(runs[n][kk]) for kk in keys)
        lo, hi = wilson(k, len(keys))
        print(f"  {n:12s} {k}/{len(keys)} = {100 * k / len(keys):.1f} % [{100 * lo:.1f}, {100 * hi:.1f}]")
    print("\nTracking on cases every controller survives (mean steady rmse):")
    both = [k for k in keys if all(ok(runs[n][k]) for n in names)]
    for n in names:
        rv = [float(runs[n][k]["rmse_v_steady"]) for k in both]
        rw = [float(runs[n][k]["rmse_w_steady"]) for k in both]
        tl = [float(runs[n][k]["max_tilt_deg"]) for k in both]
        mpc = [float(runs[n][k]["mpc_ms_mean"]) for k in keys]
        print(f"  {n:12s} n={len(both)} rmse_v {sum(rv) / len(rv):.4f} rmse_w {sum(rw) / len(rw):.4f} "
              f"max tilt {sum(tl) / len(tl):.1f} deg, mpc {sum(mpc) / len(mpc):.1f} ms")
    if len(names) > 1 and both:
        print("\nPaired tracking differences vs the first controller (mean over common cases, 95 % bootstrap CI):")
        a = names[0]
        for n in names[1:]:
            for key, lab in (("rmse_v_steady", "rmse_v"), ("rmse_w_steady", "rmse_w")):
                d = [float(runs[n][k][key]) - float(runs[a][k][key]) for k in both]
                lo, hi = boot_ci(d)
                print(f"  {n} - {a} {lab}: {sum(d) / len(d):+.4f} [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main(sys.argv[1:])
