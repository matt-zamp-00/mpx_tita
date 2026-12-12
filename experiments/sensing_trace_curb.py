"""Trace of a curb climb (curb_climb_eval start SEED), truth vs estimate (D-73, D-75).
Usage: PYTHONPATH=. python experiments/sensing_trace_curb.py SEED estimated|true
"""
import sys, numpy as np, mujoco
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import baseline_eval as be, speed_envelope as se, step_eval, perturbations as P
from mpx.utils.tita_sim import TitaSim
be.apply_overrides(be.config, ["preset=wb_fast", "sensing=" + sys.argv[2]]); be.config.h_min = 0.14
wb = be.make_controller(be.config)
seed, h = int(sys.argv[1]), 0.05
rng = np.random.default_rng(1000 + seed)
off = np.array([rng.uniform(-0.15, 0.1), rng.uniform(-0.3, 0.3), rng.uniform(-0.2, 0.2)])
model = step_eval.make_scene("curb", h, 0.5); se.limit_torque(model, "urdf")
pert = P.Perturbation(push_time_s=float(rng.uniform(5.0, 10.0)), push_dir_rad=float(rng.uniform(-np.pi, np.pi)))
model = pert.apply_model(model)
s = TitaSim(model, be.config, wb, seed=seed)
mujoco.set_mjcb_passive(se.motor_speed_limit(se.WHEEL_SPEED["urdf"]))
s.reset("standing", qpos_offset=off); s.push = lambda t: pert.push_wrench(t, s.data.xmat[s.base])
s.cmd.request = "curb_up"; t_half = None
while s.data.time < 12:
    s.step()
    if s.tele.mode == "curb_half":
        t_half = t_half or s.data.time
        if s.data.time > t_half + 1.5: s.cmd.request = "curb_level"
    if s.k % 25 == 0:
        R = s.data.xmat[s.base].reshape(3, 3); tilt = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
        m = s.true_measure()
        line = f"t {s.data.time:5.2f} {s.tele.mode:11s} tilt {tilt:4.1f} gnd {m.ground.round(3)} on {m.on}"
        if s.sensing == "estimated":
            e = s.measure()
            line += f" | est gnd {e.ground.round(3)} on {e.on} dv {np.linalg.norm(e.vcom - m.vcom):.2f} hint {None if s.ground_hint is None else s.ground_hint.round(3)} rej {s.est.rejected} fz {s.est.forces[:,2].round(0)} swing {None if s.swing is None else s.swing} wh {(s.est.d.xpos[s.est_ids.wheels[1]][2]-0.0925):.3f}/{(s.data.xpos[s.wheel_bodies[1]][2]-0.0925):.3f}"
        print(line)
        if tilt > 57: break
print("events", s.tele.events)
