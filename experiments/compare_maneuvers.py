"""Paired comparison of maneuver runs (curb_probe.py / jump_probe.py CSVs) on the same cases (D-92).

Each argument is NAME=CSV[,CSV...] (several CSVs are concatenated, e.g. part files of one run). Cases are matched
on (kind, height, length, start seed); only cases present in both runs are paired. Prints, per run, the successes
per height and a 95 % Wilson interval; for each later run against the first, the fixed / broken counts and the exact
two-sided McNemar p (binomial test on the discordant pairs).

Usage:
    python experiments/compare_maneuvers.py base=results/A/climb.csv new=results/B/climb.csv
"""
import csv
import math
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from compare_runs import wilson  # noqa: E402  (same Wilson interval as the benchmarks, D-80)


def load(spec):
    rows = {}
    for path in spec.split(","):
        for r in csv.DictReader(open(path)):
            key = (r.get("kind", "curb"), round(float(r["h"]), 3), r.get("length", ""), int(r["seed"]))
            rows[key] = r["result"] == "success"
    return rows


def mcnemar(b, c):
    """Exact two-sided McNemar p: binomial test of b successes in b + c trials with p = 1/2."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main(args):
    runs = [(a.split("=", 1)[0], load(a.split("=", 1)[1])) for a in args]
    for name, r in runs:
        hs = sorted({k[1] for k in r})
        per = " / ".join(f"{sum(v for k, v in r.items() if k[1] == h)}" for h in hs)
        s, n = sum(r.values()), len(r)
        lo, hi = wilson(s, n)
        print(f"{name:14s} heights {', '.join(f'{100 * h:g}' for h in hs)} cm: {per} = {s}/{n} "
              f"({100 * s / max(n, 1):.1f} %, 95 % CI [{100 * lo:.1f}, {100 * hi:.1f}])")
    name0, r0 = runs[0]
    for name, r in runs[1:]:
        common = sorted(set(r0) & set(r))
        b = sum(1 for k in common if r[k] and not r0[k])
        c = sum(1 for k in common if r0[k] and not r[k])
        print(f"{name0} -> {name}: {len(common)} paired cases, {sum(r0[k] for k in common)} -> "
              f"{sum(r[k] for k in common)}, {b} fixed / {c} broken, McNemar p = {mcnemar(b, c):.3g}")


if __name__ == "__main__":
    main(sys.argv[1:])
