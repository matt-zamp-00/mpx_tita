"""Tables of the D-93 / D-94 comparison (repeat_jump_probe.py, curb_probe.py, jump_probe.py CSVs), paired on case."""
import csv
import math
import sys

import numpy as np


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def rows(f):
    return list(csv.DictReader(open(f)))


d = sys.argv[1]
fn = lambda x: float(x) if x not in ("", "nan") else np.nan
J = {n: rows(f"{d}/jumps_{n}.csv") for n in ("base", "fix")}
for n, rs in J.items():
    print(f"\nrepeated jumps, {n}: no fall {sum(r['fell'] == 'False' for r in rs)}/{len(rs)}, jumps started {sum(int(r['jumps']) for r in rs)}")
    for v in sorted({r["vx"] for r in rs}):
        for g in sorted({r["gap"] for r in rs}):
            q = [r for r in rs if r["vx"] == v and r["gap"] == g]
            if q:
                print(f"  v {v} gap {g}: {sum(r['fell'] == 'False' for r in q)}/{len(q)}  max tilt (no fall) "
                      f"{max([fn(r['tilt_before']) for r in q if r['fell'] == 'False'], default=np.nan):.0f}  leg speed before fall, "
                      f"median {np.median([fn(r['dq_leg_before']) for r in q]):.0f} max {max(fn(r['dq_leg_before']) for r in q):.0f}  "
                      f"after fall max {np.nanmax([fn(r['dq_leg_after']) for r in q] + [0]):.0f} rad/s")
    print("  fell on jump number:", sorted(int(r["jumps"]) for r in rs if r["fell"] == "True"))
ok = {n: {(r["vx"], r["gap"], r["seed"]): r["fell"] == "False" for r in rs} for n, rs in J.items()}
k = ok["base"].keys() & ok["fix"].keys()
b, c = sum(ok["fix"][x] and not ok["base"][x] for x in k), sum(ok["base"][x] and not ok["fix"][x] for x in k)
print(f"  paired: {b} fixed / {c} broken of {len(k)}, p = {mcnemar(b, c):.2g}")
for t in ("climb", "f10"):
    S = {f: {(r["h"], r["seed"]): r["result"] == "success" for r in rows(f"{d}/{t}_reset_{f}.csv")} for f in ("False", "True")}
    k = S["False"].keys() & S["True"].keys()
    for f in S:
        print(t, "reset", f, sum(S[f].values()), "/", len(S[f]), {h: sum(v for (a, _), v in S[f].items() if a == h) for h in sorted({a for a, _ in S[f]})})
    b, c = sum(S["True"][x] and not S["False"][x] for x in k), sum(S["False"][x] and not S["True"][x] for x in k)
    print(f"  paired: {b} fixed / {c} broken of {len(k)}, p = {mcnemar(b, c):.2g}")
