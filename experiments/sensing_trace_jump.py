"""Trace of a jump: true vs estimated velocity, contacts, wheel forces (D-73).
Usage: PYTHONPATH=. python experiments/sensing_trace_jump.py estimated|true [overrides]
"""
import sys, numpy as np, jax, mujoco
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import baseline_eval as be, speed_envelope as plants
import mpx.config.config_tita as config
from mpx.utils.tita_sim import TitaSim
from mpx.utils.teleop import TeleopParams
be.apply_overrides(config, ["preset=wb_fast"] + sys.argv[2:]); config.h_min = 0.14
wb = be.make_controller(config)
model = plants.make_plant("urdf", "flat")
sim = TitaSim(model, config, wb, TeleopParams(), sensing=sys.argv[1], seed=0).reset("standing")
sim.tele._enter("walk"); sim.tele.h_ref = 0.4
while sim.data.time < 1.0: sim.step()
sim.key("5")
while sim.data.time < 3.0:
    sim.step()
    if sim.k % 10 == 0 and sim.tele.mode != "walk" or sim.k % 100 == 0:
        d = sim.data
        R = d.xmat[sim.base].reshape(3, 3); tilt = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
        s = f"t {d.time:.2f} {sim.tele.mode:11s} vz {d.qvel[2]:+.2f} vx {d.qvel[0]:+.2f} tilt {tilt:4.1f} on {sim.true_touching()}"
        if sim.sensing == "estimated":
            e = sim.est
            s += f" | est vz {e.s[5]:+.2f} vx {e.s[3]:+.2f} on {tuple(int(c) for c in e.contact)} fz {e.forces[0,2]:5.0f} {e.forces[1,2]:5.0f} zg {e.s[6]:+.3f} pz {e.s[2]:.3f}"
        print(s)
        if tilt > 57: break
