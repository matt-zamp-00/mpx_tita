"""Development set for the baseline redesign (branch `baseline`, 2026-11-30).

Used to compare controller variants while designing the principled baseline. Like the tuning
set of tune_baseline.py it is kept apart from the benchmark (robustness_eval.py random --bench v2,
seeds 0-9, and sweep --hard), but it follows the v2 envelope and always uses the nominal-model
state estimate (the honest setting decided on 2026-11-25).

Cases: the 6 nominal flat scenarios (tracking must not degrade), nominal terrain inside the v2
envelope (perlin_mild, 1-2 cm curbs), pushes, a payload and low friction.

Usage (from the mpx_tita root):
    pixi run python experiments/dev_set.py --variants original
    pixi run python experiments/dev_set.py --variants original --set KEY=VALUE ...   # ad-hoc
Output: experiments/results/<timestamp>_dev_<variants>/{meta.json, metrics.csv, summary.csv}
"""
import argparse
import datetime
import importlib
import json
import os

import numpy as np

import baseline_eval as be
import perturbations as P

DEV_SET = [
    # (scene, scenario, perturbation, label)
    ("flat",        "vx_step",  P.Perturbation(),                                       "nominal"),
    ("flat",        "vx_fast",  P.Perturbation(),                                       "nominal"),
    ("flat",        "backward", P.Perturbation(),                                       "nominal"),
    ("flat",        "turn",     P.Perturbation(),                                       "nominal"),
    ("flat",        "arc",      P.Perturbation(),                                       "nominal"),
    ("flat",        "height",   P.Perturbation(),                                       "nominal"),
    ("perlin_mild", "vx_step",  P.Perturbation(),                                       "terrain"),
    ("perlin_mild", "arc",      P.Perturbation(),                                       "terrain"),
    ("steps",       "vx_step",  P.Perturbation(),                                       "curb"),
    ("steps",       "backward", P.Perturbation(),                                       "curb"),
    ("steps",       "arc",      P.Perturbation(),                                       "curb"),
    ("flat",        "stand",    P.Perturbation(push_force_n=150.0),                     "push fwd 150"),
    ("flat",        "stand",    P.Perturbation(push_force_n=150.0, push_dir_rad=np.pi), "push back 150"),
    ("flat",        "vx_step",  P.Perturbation(push_force_n=100.0),                     "push fwd 100"),
    ("flat",        "arc",      P.Perturbation(payload_kg=5.0),                         "payload 5"),
    ("flat",        "vx_fast",  P.Perturbation(friction_scale=0.4),                     "friction 0.4"),
]

# Each variant is a list of config overrides (the --set syntax of the eval scripts).
VARIANTS = {
    "original": [],
    "tuned":    ["terminal_stability=dcm", "W_mpc.w_stab=1e6", "dt_mpc=0.05"],
    # Round 1 (2026-11-30): one change at a time, then combined.
    "plan":           ["wbc_reference=plan"],
    "ip":             ["mpc_solver=ip"],
    "ip_plan":        ["mpc_solver=ip", "wbc_reference=plan"],
    "ip_dcm":         ["mpc_solver=ip", "terminal_stability=dcm"],
    "ip_plan_dcm":    ["mpc_solver=ip", "wbc_reference=plan", "terminal_stability=dcm"],
    "ip_plan_dcm_dt50": ["mpc_solver=ip", "wbc_reference=plan", "terminal_stability=dcm", "dt_mpc=0.05"],
    # Round 2: attribution (plan on the FDDP controllers) and the terminal stability condition.
    "tuned_plan":      ["terminal_stability=dcm", "W_mpc.w_stab=1e6", "dt_mpc=0.05", "wbc_reference=plan"],
    "dcm_plan":        ["terminal_stability=dcm", "wbc_reference=plan"],
    "ipc_1e5":         ["mpc_solver=ip", "wbc_reference=plan", "terminal_stability=dcm", "W_mpc.w_stab=1e5"],
    "ipc_1e6":         ["mpc_solver=ip", "wbc_reference=plan", "terminal_stability=dcm", "W_mpc.w_stab=1e6"],
    "ipt_5":           ["mpc_solver=ip", "wbc_reference=plan", "terminal_stability=dcm_tail", "terminal_constraint_eps=0.005"],
    "ipt_2":           ["mpc_solver=ip", "wbc_reference=plan", "terminal_stability=dcm_tail", "terminal_constraint_eps=0.002"],
    "ipt_5_dt50":      ["mpc_solver=ip", "wbc_reference=plan", "terminal_stability=dcm_tail", "terminal_constraint_eps=0.005", "dt_mpc=0.05"],
    "ipc_it2":         ["mpc_solver=ip", "wbc_reference=plan", "terminal_stability=dcm", "mpc_iterations=2"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", default=["original"])
    parser.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                        help="extra overrides applied on top of every variant")
    parser.add_argument("--tag", default="")
    parser.add_argument("--cases", nargs="+", type=int, default=None, help="indices into DEV_SET")
    parser.add_argument("--out", default=os.path.join(be.dir_path, "results"))
    args = parser.parse_args()

    os.chdir(be.repo_root)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.out, f"{stamp}_dev_{args.tag or '_'.join(args.variants)}")
    os.makedirs(out_dir, exist_ok=True)
    cases = [DEV_SET[i] for i in args.cases] if args.cases else DEV_SET
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(dict(date=stamp, git=be.git_info(be.repo_root), state="nominal",
                       variants={k: VARIANTS.get(k, []) + args.set for k in args.variants},
                       dev_set=[(s, sc, p.as_dict(), l) for s, sc, p, l in cases]),
                  f, indent=2, default=float)

    models, rows, summary = {}, [], []
    for name in args.variants:
        importlib.reload(be.config)
        overrides = VARIANTS.get(name, []) + args.set
        be.apply_overrides(be.config, overrides)
        mpc = be.mpc_wrapper_dfcip.BatchedMPCControllerWrapper(be.config, n_env=1)
        cells, mpc_ms, wbc_ms = [], [], []
        for scene, scenario, pert, label in cases:
            if scene not in models:
                models[scene] = be.mujoco.MjModel.from_xml_path(
                    os.path.join(be.repo_root, f"mpx/data/tita/scene_{scene}.xml"))
            model = models[scene]
            model.opt.timestep = be.config.dt_sim
            m, _ = be.run_episode(mpc, model, be.SCENARIOS[scenario], pert, state="nominal")
            rows.append(dict(variant=name, scene=scene, scenario=scenario, case=label, **m))
            mpc_ms.append(m["mpc_ms_mean"]); wbc_ms.append(m["wbc_ms_mean"])
            cells.append(f"{scene[:6]:6s} {scenario:8s} {label:14s}: " +
                         (f"FELL {m['fall_time_s']:.2f}" if m["fell"] else
                          f"ok  v {m['rmse_v_steady']:.3f}  w {m['rmse_w_steady']:.3f}  "
                          f"h {m['rmse_h_steady']:.3f}  tilt {m['max_tilt_deg']:.1f}"))
            print("   " + cells[-1], flush=True)
        mine = [r for r in rows if r["variant"] == name]
        nominal = [r for r in mine if r["case"] == "nominal" and not r["fell"]]
        s = dict(variant=name, overrides=" ".join(overrides), ok=sum(not r["fell"] for r in mine), n=len(mine),
                 nominal_ok=len(nominal), nominal_n=sum(r["case"] == "nominal" for r in mine),
                 nominal_rmse_v=float(np.mean([r["rmse_v_steady"] for r in nominal])) if nominal else float("nan"),
                 nominal_rmse_w=float(np.mean([r["rmse_w_steady"] for r in nominal])) if nominal else float("nan"),
                 nominal_rmse_h=float(np.mean([r["rmse_h_steady"] for r in nominal])) if nominal else float("nan"),
                 mpc_ms=float(np.nanmean(mpc_ms)), wbc_ms=float(np.nanmean(wbc_ms)))
        summary.append(s)
        print(f"== {name} ({s['overrides'] or 'defaults'}): {s['ok']}/{s['n']} ok, nominal {s['nominal_ok']}/"
              f"{s['nominal_n']} rmse v {s['nominal_rmse_v']:.3f} w {s['nominal_rmse_w']:.3f} "
              f"h {s['nominal_rmse_h']:.3f}, mpc {s['mpc_ms']:.1f} ms, wbc {s['wbc_ms']:.1f} ms\n", flush=True)

    be.write_csv(os.path.join(out_dir, "metrics.csv"), rows)
    be.write_csv(os.path.join(out_dir, "summary.csv"), summary)
    print(f"Results written to {out_dir}")


if __name__ == "__main__":
    main()
