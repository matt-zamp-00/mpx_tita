"""Trace of transform_up and the hand-over to the MPC (D-76).
Usage: PYTHONPATH=. python experiments/sensing_trace_handover.py estimated|true SEED [overrides]
"""
import sys, numpy as np, jax
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import baseline_eval as be, speed_envelope as plants
import mpx.config.config_tita as config
from mpx.utils.tita_sim import TitaSim
from mpx.utils.teleop import TeleopParams
be.apply_overrides(config, ["preset=wb_fast"] + sys.argv[3:]); config.h_min = 0.14
wb = be.make_controller(config)
model = plants.make_plant("urdf", "flat")
sim = TitaSim(model, config, wb, TeleopParams(), sensing=sys.argv[1], seed=int(sys.argv[2])).reset("folded")
sim.key("7")
while sim.data.time < 3.2:
    sim.step()
    d = sim.data
    if d.time > 1.2 and sim.k % 25 == 0:
        R = d.xmat[sim.base].reshape(3, 3)
        yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0])); tilt = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))
        print(f"t {d.time:.2f} {sim.tele.mode:12s} yaw {yaw:+6.1f} w {d.qvel[3]:+.2f} {d.qvel[4]:+.2f} {d.qvel[5]:+.2f} tilt {tilt:4.1f} on {sim.true_touching()} "
              f"dqw {d.qvel[9]:+5.1f} {d.qvel[13]:+5.1f} v {d.qvel[0]:+.2f} {d.qvel[1]:+.2f} q {np.round(d.qpos[7:],2)}")
