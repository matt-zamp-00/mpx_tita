"""Weight search for the MPC + WBC (2026-12-01, see D-24 ... D-26 in docs/DECISIONS.md), and for
the whole-body MPC (--base preset=wb: W_wb weights and the torque-layer / observer gains, D-36).

The MPC weight matrix and the WBC gains are runtime inputs of the jitted solvers
(mpc_wrapper_dfcip.run / whole_body_run read config.W_mpc / config.W_wbc at every call), so one
process compiles the controller once and evaluates many weight configurations in a loop.
Structural settings (N, dt_mpc, tau_v, terminal_constraint_eps, ...) change the compiled program:
pass them in --base and run one process per structure.

Config generators (--mode):
  oat    one-at-a-time screen: every active weight multiplied by --factors (log scale), the others
         at the base value; weights that are 0 in the base get the absolute values of ABS_VALUES.
  grid   full factorial over --grid KEY=v1,v2,... (one or more keys).
  list   named configs: --configs NAME:KEY=V,KEY=V NAME2:...
The base configuration ("base") is always included (twice in oat / grid, to measure run-to-run noise).

Parallel: start --nshards processes with --shard 0..n-1 and the same --out-dir; each writes
metrics_shard<i>.csv. Then: pixi run python experiments/analyze_search.py <out-dir>

Usage (from the mpx_tita root):
    JAX_PLATFORMS=cpu pixi run python experiments/weight_search.py --mode oat --out-dir R --shard 0 --nshards 8
    JAX_PLATFORMS=cpu pixi run python experiments/weight_search.py --mode grid \
        --grid W_mpc.w_vcomxy=1e2,3e2,1e3 W_mpc.w_omega=1e1,5e1,2e2 --out-dir R --shard 0 --nshards 8
"""
import argparse
import copy
import itertools
import json
import os
import time

import baseline_eval as be
import tracking_scenarios as ts

# Weights that act in the constrained MPC (objectives._dfcip_tracking_residual) and the WBC.
# Left out: w_eq (unused by the IP solver), the input bounds a_max / ac_z_max (physical limits,
# D-15), Ki_wheel / Ki_com (integral terms, D-17), w_qddot / w_force (numerical regularisation).
OAT_MPC = ["w_pcomz", "w_vcomxy", "w_vcomz", "w_v", "w_omega", "w_a", "w_ac_z", "w_alpha",
           "w_fcxy", "w_fcz", "w_stab"]
OAT_WBC = ["Kp_motion", "Kd_motion", "Kp_wheel", "Kd_wheel", "w_base", "w_posture"]
# Weights that are 0 in the base (a factor would leave them 0) and bounds that are design limits
# rather than physical ones: absolute values to try.
ABS_VALUES = {
    "W_mpc.w_theta":   [1e0, 1e1, 1e2],     # heading (integral of the yaw-rate reference)
    "W_mpc.w_pcomxy":  [1e0, 1e1, 1e2],     # CoM xy position (integral of the speed reference)
    "W_mpc.alpha_max": [2.0, 4.0],          # rad/s^2, yaw acceleration bound (1 in the base)
}


# Whole-body MPC (config.mpc_model = "wb", D-31 ... D-36): cost weights (W_wb, a flat dict) and the
# runtime gains of the torque layer (D-34) and of the disturbance observer (D-35). w_theta is 0 in
# the base (absolute values below). Gains are grouped: leg joints share kp / kd, the wheels share kd
# (the wheel kp is 0: the wheel angle is not tracked, D-34).
OAT_WB = ["w_h", "w_vz", "w_vxy", "w_omega", "w_rp", "w_omega_rp", "w_hiproll", "w_posture", "w_sym",
          "w_dq", "w_tau", "w_f", "w_fint", "w_stab"]
OAT_WB_GAINS = ["wb_kp_leg", "wb_kd_leg", "wb_kd_wheel", "wb_dist_gain"]
ABS_VALUES_WB = {"W_wb.w_theta": [1e0, 1e1, 1e2]}
LEG, WHEEL = (0, 1, 2, 4, 5, 6), (3, 7)
WB_GAIN_KEYS = {"wb_kp_leg": ("wb_kp", LEG), "wb_kd_leg": ("wb_kd", LEG), "wb_kd_wheel": ("wb_kd", WHEEL)}
WB_SCALAR_KEYS = ("wb_dist_gain", "wb_dist_max")


def is_wb(cfg):
    return getattr(cfg, "mpc_model", "dfcip") == "wb"


def oat_configs(factors, wb=False):
    cfgs = []
    if wb:
        for n in [f"W_wb.{k}" for k in OAT_WB] + OAT_WB_GAINS:
            for f in factors:
                cfgs.append((f"{n}*{f:g}", [(n, "*", f)]))
        for key, values in ABS_VALUES_WB.items():
            for v in values:
                cfgs.append((f"{key}={v:g}", [(key, "=", v)]))
        return cfgs
    for table, names in (("W_mpc", OAT_MPC), ("W_wbc", OAT_WBC)):
        for n in names:
            for f in factors:
                cfgs.append((f"{table}.{n}*{f:g}", [(f"{table}.{n}", "*", f)]))
    for key, values in ABS_VALUES.items():
        for v in values:
            cfgs.append((f"{key}={v:g}", [(key, "=", v)]))
    return cfgs


def grid_configs(items):
    keys, values = [], []
    for it in items:
        k, _, raw = it.partition("=")
        keys.append(k)
        values.append([float(v) for v in raw.split(",")])
    cfgs = []
    for combo in itertools.product(*values):
        name = " ".join(f"{k.split('.')[-1]}={v:g}" for k, v in zip(keys, combo))
        cfgs.append((name, [(k, "=", v) for k, v in zip(keys, combo)]))
    return cfgs


def list_configs(items):
    cfgs = []
    for it in items:
        name, _, body = it.partition(":")
        ops = []
        for kv in body.split(","):
            k, _, v = kv.partition("=")
            if k.endswith("*"):
                ops.append((k[:-1], "*", float(v)))
            else:
                ops.append((k, "=", float(v)))
        cfgs.append((name, ops))
    return cfgs


def apply_ops(cfg, ops):
    """Weight changes on top of the base. Only W_mpc.* / W_wbc.* keys (reduced MPC + WBC) or
    W_wb.* and the WB_GAIN_KEYS / WB_SCALAR_KEYS (whole-body MPC): the rest is compiled."""
    applied = {}
    for key, op, val in ops:
        if key.startswith("W_wb."):
            name = key[5:]
            if name not in cfg.W_wb:
                raise KeyError(f"W_wb has no weight {name}")
            cfg.W_wb[name] = cfg.W_wb[name] * val if op == "*" else val
            applied[key] = cfg.W_wb[name]
            continue
        if key in WB_GAIN_KEYS:
            attr, idx = WB_GAIN_KEYS[key]
            g = list(getattr(cfg, attr))
            for i in idx:
                g[i] = g[i] * val if op == "*" else val
            setattr(cfg, attr, g)
            applied[key] = g[idx[0]]
            continue
        if key in WB_SCALAR_KEYS:
            setattr(cfg, key, getattr(cfg, key) * val if op == "*" else val)
            applied[key] = getattr(cfg, key)
            continue
        table, name = key.split(".", 1)
        if table not in ("W_mpc", "W_wbc"):
            raise KeyError(f"{key}: only weights can change inside a process; put structural keys in --base")
        for phase in getattr(cfg, table).values():
            w = phase["weights"]
            if name not in w:
                raise KeyError(f"{table} has no weight {name}")
            w[name] = w[name] * val if op == "*" else val
        applied[key] = getattr(cfg, table)["W"]["weights"][name]
    return applied


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["oat", "grid", "list", "base"], default="oat")
    parser.add_argument("--base", nargs="*", default=["preset=baseline"], metavar="KEY=VALUE",
                        help="overrides of the base (may be structural)")
    parser.add_argument("--factors", nargs="+", type=float, default=[0.1, 0.3, 3.0, 10.0])
    parser.add_argument("--grid", nargs="+", default=[])
    parser.add_argument("--configs", nargs="+", default=[])
    parser.add_argument("--set", dest="case_set", default="tuning", choices=list(ts.SETS))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--nshards", type=int, default=1)
    parser.add_argument("--no-base", action="store_true", help="do not add the base configuration")
    args = parser.parse_args()

    os.chdir(be.repo_root)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    base_applied = be.apply_overrides(be.config, args.base)
    runtime_keys = ("W_mpc", "W_wbc", "W_wb", "wb_kp", "wb_kd") + WB_SCALAR_KEYS
    snapshot = {k: copy.deepcopy(getattr(be.config, k)) for k in runtime_keys if hasattr(be.config, k)}

    if args.mode == "oat":
        cfgs = oat_configs(args.factors, wb=is_wb(be.config))
    elif args.mode == "grid":
        cfgs = grid_configs(args.grid)
    elif args.mode == "list":
        cfgs = list_configs(args.configs)
    else:
        cfgs = []
    if not args.no_base:   # the base twice in a screen / grid: run-to-run noise of the score
        cfgs = [("base", [])] + ([("base#2", [])] if args.mode in ("oat", "grid") else []) + cfgs
    mine = cfgs[args.shard::args.nshards]
    cases = ts.SETS[args.case_set]()

    if args.shard == 0:
        with open(os.path.join(out_dir, "meta.json"), "w") as f:
            json.dump(dict(git=be.git_info(be.repo_root), base=args.base, base_applied=base_applied,
                           mode=args.mode, case_set=args.case_set, factors=args.factors,
                           configs=[(n, ops) for n, ops in cfgs],
                           cases=[(s, n, p.as_dict(), l) for s, n, _, p, l in cases],
                           runtime_base=snapshot), f, indent=2, default=str)

    print(f"shard {args.shard}/{args.nshards}: {len(mine)} configs x {len(cases)} cases", flush=True)
    mpc = be.make_controller(be.config)
    models = {}
    path = os.path.join(out_dir, f"metrics_shard{args.shard}.csv")
    rows = []
    for name, ops in mine:
        for k, v in snapshot.items():
            setattr(be.config, k, copy.deepcopy(v))
        applied = apply_ops(be.config, ops)
        tic = time.perf_counter()
        n_fell = 0
        for scene, sc_name, scenario, pert, label in cases:
            if scene not in models:
                models[scene] = be.mujoco.MjModel.from_xml_path(
                    os.path.join(be.repo_root, f"mpx/data/tita/scene_{scene}.xml"))
                models[scene].opt.timestep = be.config.dt_sim
            m, _ = be.run_episode(mpc, models[scene], scenario, pert, state="nominal")
            n_fell += m["fell"]
            rows.append(dict(config=name, ops=json.dumps(applied), scene=scene, scenario=sc_name,
                             case=label, **m))
        print(f"[{name:28s}] fell {n_fell}/{len(cases)} ({time.perf_counter() - tic:.0f}s)", flush=True)
        be.write_csv(path, rows)   # rewrite after every config: partial results survive a crash
    print(f"done -> {path}")


if __name__ == "__main__":
    main()
