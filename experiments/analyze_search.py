"""Analysis of a weight_search.py run (2026-12-01, see D-25 in docs/DECISIONS.md).

Score of a configuration k (lexicographic, smaller is better):
  1. falls      number of fallen cases (tracking and robustness), except the labels matching
                --exclude (default: the 150 N pushes, outside the envelope (D-15) and chaotic: in the
                screen they flip with unrelated weights; reported as falls_excluded);
  2. J_track    mean over the tracking cases (label starting with "track"/"heldout") of
                  (rmse_v / s_v + rmse_w / s_w + rmse_h / s_h) / 3,
                with s_a the mean RMSE of axis a of the reference configuration ("base") over the
                same cases. J_track(base) = 1; 0.9 = 10 % less tracking error on average.
                RMSE against the raw command (what the operator perceives).
  J_ctrl     the same with v and w measured against the shaped profile of the reference generator
             (rmse_*_prof): the controller's own error, without the lag of the reference shaping.
A fallen tracking case gets the error of the worst configuration on that case (cut-short RMSE is
not comparable), so falls are also penalised in J.

J2 (2026-12-03, see D-44 in docs/DECISIONS.md): absolute, command-normalised tracking error.
  J2_cmd = mean over the axes a in (v, w, h) of
             sqrt(sum_c RMSE_a,c^2) / sqrt(sum_c RMS_c(cmd_a - idle_a)^2),
           i.e. the pooled RMSE of the robot divided by the pooled RMSE of a robot that ignores
           the command (stands still at the nominal height: idle = 0, 0, H0). 0 = perfect,
           1 = as bad as not moving. Every case has equal weight.
  J2_ctl = the same with v and w measured against the shaped profile (controller error only).
  Differences from J_track: the normaliser does not depend on a reference configuration (scores
  are comparable across runs and sets), and an axis counts in proportion to how much motion was
  commanded on it, so a 1 mm height error with ~30 mm of commanded height motion no longer weighs
  as much as the speed error. With --ref, the J2 difference to the reference gets a 95 % paired
  bootstrap interval over the cases (j2_lo / j2_hi).

Usage:  pixi run python experiments/analyze_search.py <out-dir> [<out-dir> ...] [--ref base] [--plot]
Several directories (one per structure): configs are named "<dir>/<config>", e.g. --ref S00_baseline/base.
Writes <first out-dir or --out>/summary.csv (and sensitivity.png with --plot).
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np

AXES_CMD = ("rmse_v", "rmse_w", "rmse_h")
AXES_CTRL = ("rmse_v_prof", "rmse_w_prof", "rmse_h")


def command_ms(scenario, dt=0.01):
    """Mean square of the command about the idle command (0 m/s, 0 rad/s, H0), axes (v, w, h),
    for a trajectory of tracking_scenarios (TUNING_TRAJ / HELDOUT_TRAJ). See D-44."""
    import tracking_scenarios as ts
    sc = {**ts.TUNING_TRAJ, **ts.HELDOUT_TRAJ}[scenario]
    c = np.array([sc["command"](t) for t in np.arange(0.0, sc["duration"], dt)])
    return np.array([np.mean(c[:, 0] ** 2), np.mean(c[:, 2] ** 2), np.mean((c[:, 3] - ts.H0) ** 2)])


def j2(E, MS):
    """E[..., c, a] RMSE per case and axis, MS[c, a] command mean squares -> J2 and per-axis ratios."""
    with np.errstate(divide="ignore", invalid="ignore"):
        n = np.sqrt(np.sum(E ** 2, axis=-2)) / np.sqrt(np.sum(MS, axis=0))
    return n.mean(axis=-1), n


def load(dirs):
    """Rows of every metrics_shard*.csv. With several directories (e.g. one per structure,
    run_structures.sh) the config name is prefixed with the directory name: "S06_N16/base"."""
    rows = []
    for d in dirs:
        run = os.path.basename(os.path.normpath(d))
        for p in sorted(glob.glob(os.path.join(d, "metrics_shard*.csv"))):
            for r in csv.DictReader(open(p)):
                if len(dirs) > 1:
                    r["config"] = f"{run}/{r['config']}"
                rows.append(r)
    return rows


def is_track(label):
    return label.startswith("track") or label.startswith("heldout")


def score(rows, ref="base", exclude=None):
    configs = list(dict.fromkeys(r["config"] for r in rows))
    cases = list(dict.fromkeys((r["scene"], r["scenario"], r["case"]) for r in rows))
    by = {(r["config"], (r["scene"], r["scenario"], r["case"])): r for r in rows}
    track_cases = [c for c in cases if is_track(c[2])]

    def table(axes):
        # E[k, c, a], fallen cases replaced by the worst surviving value of that case
        E = np.full((len(configs), len(track_cases), len(axes)), np.nan)
        F = np.zeros((len(configs), len(track_cases)), bool)
        for i, k in enumerate(configs):
            for j, c in enumerate(track_cases):
                r = by.get((k, c))
                if r is None:
                    continue
                F[i, j] = r["fell"] == "True"
                E[i, j] = [float(r[a]) for a in axes]
        Es = np.where(F[..., None], np.nan, E)
        worst = np.nanmax(Es, axis=0)
        E = np.where(F[..., None], worst[None], E)
        iref = configs.index(ref)
        s = np.nanmean(E[iref], axis=0)
        return np.nanmean(np.nanmean(E / s, axis=2), axis=1), np.nanmean(E, axis=1), s, E

    J_track, mean_cmd, s_cmd, E_cmd = table(AXES_CMD)
    J_ctrl, mean_ctrl, s_ctrl, E_ctrl = table(AXES_CTRL)
    # J2 (D-44); configurations with a missing case get NaN
    MS = np.array([command_ms(c[1]) for c in track_cases])
    J2_cmd, N2_cmd = j2(E_cmd, MS)
    J2_ctl, _ = j2(E_ctrl, MS)
    iref = configs.index(ref)
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(track_cases), (3000, len(track_cases)))
    # a resample without commanded motion on some axis has no J2 (0/0): drawn again until 1000 are valid
    boot = np.array([b for b in boot if np.all(MS[b].sum(axis=0) > 0)][:1000])
    d_boot = np.array([j2(E_cmd[:, b], MS[b])[0] - j2(E_cmd[iref, b], MS[b])[0] for b in boot])
    j2_lo, j2_hi = np.percentile(d_boot, [2.5, 97.5], axis=0)
    out = []
    for i, k in enumerate(configs):
        mine = [r for r in rows if r["config"] == k]
        f = lambda key: float(np.nanmean([float(r[key]) for r in mine if r["fell"] == "False"]))
        out.append(dict(
            config=k, ops=mine[0]["ops"], n=len(mine),
            falls=sum(r["fell"] == "True" and not (exclude and re.search(exclude, r["case"])) for r in mine),
            falls_excluded=sum(r["fell"] == "True" and bool(exclude and re.search(exclude, r["case"])) for r in mine),
            falls_track=sum(r["fell"] == "True" and is_track(r["case"]) for r in mine),
            J_track=J_track[i], J_ctrl=J_ctrl[i],
            J2_cmd=J2_cmd[i], J2_ctl=J2_ctl[i], n2_v=N2_cmd[i, 0], n2_w=N2_cmd[i, 1], n2_h=N2_cmd[i, 2],
            j2_lo=j2_lo[i], j2_hi=j2_hi[i],
            rmse_v=mean_cmd[i, 0], rmse_w=mean_cmd[i, 1], rmse_h=mean_cmd[i, 2],
            rmse_v_prof=mean_ctrl[i, 0], rmse_w_prof=mean_ctrl[i, 1],
            max_tilt=f("max_tilt_deg"), energy=f("energy_J"), peak_tau=f("peak_abs_tau"),
            mpc_ms=f("mpc_ms_mean"), mpc_p99=f("mpc_ms_p99"),
            fell_cases=";".join(f"{r['scene']}/{r['scenario']}/{r['case']}" for r in mine if r["fell"] == "True"),
        ))
    return out, dict(s_cmd=s_cmd.tolist(), s_ctrl=s_ctrl.tolist())


def oat_table(summary):
    """weight -> {factor or value: (J_track, falls)} for configs named 'TABLE.w*F' / 'TABLE.w=V'."""
    t = {}
    for s in summary:
        m = re.match(r"(W_\w+\.\w+)([*=])([-\d.e+]+)$", s["config"])
        if m:
            t.setdefault(m.group(1), {})[(m.group(2), float(m.group(3)))] = s
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--ref", default="base")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--rank", default="J2_cmd", choices=["J2_cmd", "J2_ctl", "J_track"],
                    help="second ranking key after the falls (D-44; J_track was the key of D-25 ... D-39)")
    ap.add_argument("--exclude", default="150",
                    help="regex of case labels whose falls are reported (falls_excluded) but not ranked: "
                         "the 150 N pushes, outside the envelope and chaotic (D-25)")
    ap.add_argument("--out", default=None, help="where summary.csv goes (default: the first directory)")
    args = ap.parse_args()
    rows = load(args.dirs)
    summary, norm = score(rows, args.ref, args.exclude)
    base = next(s for s in summary if s["config"] == args.ref)
    out = args.out or args.dirs[0]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    with open(os.path.join(out, "normalisers.json"), "w") as f:
        json.dump(norm, f, indent=2)

    print(f"normalisers (mean RMSE of {args.ref}): v {norm['s_cmd'][0]:.3f} m/s, w {norm['s_cmd'][1]:.3f} rad/s, "
          f"h {1e3 * norm['s_cmd'][2]:.1f} mm; vs profile: v {norm['s_ctrl'][0]:.3f}, w {norm['s_ctrl'][1]:.3f}")
    noise = [s for s in summary if s["config"].startswith(args.ref)]
    if len(noise) > 1:
        print("repeat of the reference: " + ", ".join(f"{s['config']} J {s['J_track']:.4f} falls {s['falls']}" for s in noise))
    print(f"\n{'config':34s} {'falls':>5s} {'J2cmd':>6s} {'dJ2 95% CI':>16s} {'J2ctl':>6s} {'J_trk':>6s} {'J_ctl':>6s} "
          f"{'v':>6s} {'w':>6s} {'h mm':>5s} "
          f"{'v_pr':>6s} {'w_pr':>6s} {'tilt':>5s} {'E J':>5s} {'mpc':>5s}")
    ranked = sorted(summary, key=lambda s: (s["falls"], s[args.rank]))
    for s in ranked[:args.top]:
        print(f"{s['config'][:34]:34s} {s['falls']:5d} {s['J2_cmd']:6.3f} [{s['j2_lo']:+.3f},{s['j2_hi']:+.3f}] "
              f"{s['J2_ctl']:6.3f} {s['J_track']:6.3f} {s['J_ctrl']:6.3f} {s['rmse_v']:6.3f} "
              f"{s['rmse_w']:6.3f} {1e3 * s['rmse_h']:5.1f} {s['rmse_v_prof']:6.3f} {s['rmse_w_prof']:6.3f} "
              f"{s['max_tilt']:5.1f} {s['energy']:5.0f} {s['mpc_ms']:5.1f}")

    t = oat_table(summary)
    if t:
        print(f"\nOne-at-a-time sensitivity: J_track (falls); base J {base['J_track']:.3f}, falls {base['falls']}")
        for key in sorted(t, key=lambda k: -max(abs(s["J_track"] - base["J_track"]) + 0.2 * abs(s["falls"] - base["falls"])
                                                 for s in t[k].values())):
            cells = "  ".join(f"{op}{v:g}: {s['J_track']:.3f}({s['falls']})" for (op, v), s in sorted(t[key].items()))
            print(f"  {key:22s} {cells}")
        if args.plot:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            keys = [k for k in t if all(op == "*" for op, _ in t[k])]
            panels = [("rmse_v_prof", "speed RMSE vs profile (m/s)", 1), ("rmse_w_prof", "yaw-rate RMSE vs profile (rad/s)", 1),
                      ("rmse_h", "height RMSE (mm)", 1e3), ("falls", "falls (150 N pushes excluded)", 1)]
            fig, axs = plt.subplots(1, 4, figsize=(20, 5))
            cmap = plt.get_cmap("tab20")
            for i, k in enumerate(keys):
                fs = sorted([1.0] + [v for _, v in t[k]])
                get = lambda f, m: base[m] if f == 1.0 else t[k][("*", f)][m]
                for ax, (m, _, sc) in zip(axs, panels):
                    ax.plot(fs, [sc * get(f, m) for f in fs], marker="o", color=cmap(i), ls="-" if i < 10 else "--",
                            label=k.split(".")[1])
            for ax, (_, yl, _) in zip(axs, panels):
                ax.set_xscale("log"); ax.set_xlabel("weight / base weight"); ax.set_ylabel(yl); ax.grid(alpha=.3)
            for ax, top in zip(axs, (0.3, 0.22, 5.0, None)):
                if top:
                    ax.set_ylim(0, top)
            axs[0].legend(fontsize=7, ncol=2)
            fig.tight_layout()
            fig.savefig(os.path.join(out, "sensitivity.png"), dpi=120)
            print(f"plot -> {os.path.join(out, 'sensitivity.png')}")


if __name__ == "__main__":
    main()
