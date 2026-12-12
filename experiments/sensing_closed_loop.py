"""Closed-loop TitaSim run with --sensing true|estimated and a key script; prints true trajectory and estimation errors (D-70 ... D-76).
Usage: PYTHONPATH=. python experiments/sensing_closed_loop.py --sensing estimated --seed 0 [--start standing] [--script ...] [--set key=value ...]
"""
import sys, time, argparse, numpy as np, jax
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import baseline_eval as be, speed_envelope as plants
import mpx.config.config_tita as config
from mpx.utils.tita_sim import TitaSim
from mpx.utils.teleop import TeleopParams
ap = argparse.ArgumentParser()
ap.add_argument("--sensing", default="estimated"); ap.add_argument("--scene", default="flat")
ap.add_argument("--curb", type=float, default=0.0); ap.add_argument("--set", nargs="*", default=[])
ap.add_argument("--script", default="7@0.5,vx=1.0@7,wz=0.8@9,vx=2.5@11,wz=0@13,vx=0@15,5@18")
ap.add_argument("--duration", type=float, default=22.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--start", default="folded")
a = ap.parse_args()
be.apply_overrides(config, ["preset=wb_fast"] + a.set); config.h_min = min(config.h_min, TeleopParams().standup_h_min)
wb = be.make_controller(config)
if a.curb:
    import step_eval
    model = step_eval.make_scene("curb", a.curb, 1.5); plants.limit_torque(model, "urdf")
else:
    model = plants.make_plant("urdf", a.scene)
sim = TitaSim(model, config, wb, TeleopParams(), sensing=a.sensing, seed=a.seed).reset(a.start)
tic = time.perf_counter()
log, fell = sim.play(a.script, a.duration)
print(f"[{a.sensing} seed {a.seed} {a.scene}{' curb %.2f' % a.curb if a.curb else ''}] {'FELL' if fell else 'no fall'} at t={log[-1]['t']:.2f}, max tilt {max(r['tilt'] for r in log):.1f} deg, wall {time.perf_counter()-tic:.0f}s")
print("events:", " | ".join("%.2f %s" % e for e in sim.tele.events))
walk = [r for r in log if r["mode"] == "walk"]
if a.sensing == "estimated" and walk:
    dv = np.array([r["est_dv"] for r in walk]); dh = np.array([r["est_dh"] for r in walk])
    print(f"estimation in walk: |dv_com| mean {dv.mean():.3f} max {dv.max():.3f} m/s; dh mean {dh.mean():+.4f} max|.| {np.abs(dh).max():.4f} m")
    print("contact flag mismatches:", sum(tuple(r['on']) != tuple(r['est_on']) for r in log), "of", len(log))
for r in log[::10]:
    extra = f" dv {r['est_dv']:.2f} dh {r['est_dh']:+.3f} on {r['on']}/{r['est_on']}" if "est_dv" in r else ""
    print(f"t {r['t']:5.1f} {r['mode']:13s} v {r['v']:.2f} h {r['h']:.3f} tilt {r['tilt']:4.1f} yaw {r['yaw']:+6.1f} x {r['x']:+.2f}{extra}")
