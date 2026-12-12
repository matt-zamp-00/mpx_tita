"""Estimator in shadow mode: the controller uses the true state, the estimator runs beside it (D-72).
Usage: PYTHONPATH=. python experiments/sensing_shadow_estimator.py [scene] [script] [duration]
"""
import sys, numpy as np, jax, mujoco
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import baseline_eval as be, speed_envelope as plants
import mpx.config.config_tita as config
from mpx.utils.tita_sim import TitaSim
from mpx.utils.teleop import TeleopParams
from mpx.utils import tita_estimator as te
be.apply_overrides(config, ["preset=wb_fast"]); config.h_min = 0.14
wb = be.make_controller(config)
model = plants.make_plant("urdf", sys.argv[1] if len(sys.argv) > 1 else "flat")
sim = TitaSim(model, config, wb, TeleopParams(), sensing="true").reset("folded")
nom = mujoco.MjModel.from_xml_path(config.model_path)
sens, est = te.Sensors(model, seed=1), te.StateEstimator(nom, config)
sens.reset(sim.data); est.reset(sens.read(sim.data))
script = sys.argv[2] if len(sys.argv) > 2 else "7@0.5,vx=1.0@7,wz=0.8@9,vx=2.5@11,wz=0@13,vx=0@15,5@18"
keys = sorted((float(t), k) for k, t in (i.split("@") for i in script.split(",")))
rows = []
T_END = float(sys.argv[3]) if len(sys.argv) > 3 else 22.0
while sim.data.time < T_END:
    while keys and keys[0][0] <= sim.data.time: sim.key(keys.pop(0)[1])
    sim.step()
    est.update(sens.read(sim.data), stationary=sim.tele.mode in ("idle", "transform_up", "transform_down") and sim.last == "pd")
    if sim.k % 25 == 0:
        d = sim.data
        mujoco.mj_subtreeVel(model, d); mujoco.mj_subtreeVel(nom, est.d)
        true_on = sim.touching()
        rows.append([d.time, *d.qvel[0:3], *est.qvel[0:3],
                     d.subtree_com[sim.base][2] - min(d.geom_xpos[sim.contact_ids][:, 2]) + config.wheel_radius,
                     est.d.subtree_com[est.base][2] - est.ground.mean(),
                     *true_on, *est.contact, *est.forces[:, 2], sim.tele.mode])
r = np.array([x[:-1] for x in rows], dtype=float)
modes = [x[-1] for x in rows]
drive = np.array([m == "walk" for m in modes])
ev = r[:, 4:7] - r[:, 1:4]
print("samples", len(r), "walk", drive.sum())
print("base velocity error (walk): RMSE x %.3f y %.3f z %.3f m/s, max |e| %.3f" % (*np.sqrt((ev[drive]**2).mean(0)), np.abs(ev[drive]).max()))
eh = r[:, 8] - r[:, 7]
print("CoM height error (walk): mean %.4f RMSE %.4f m" % (eh[drive].mean(), np.sqrt((eh[drive]**2).mean())))
agree = (r[:, 9:11] == r[:, 11:13]).all(1)
print("contact flags agree with simulator: %.1f %% of samples (all modes)" % (100 * agree.mean()))
for i in range(0, len(r), 20):
    print(f"t {r[i,0]:5.2f} {modes[i]:13s} vx true {r[i,1]:+.2f} est {r[i,4]:+.2f} | vz {r[i,3]:+.2f}/{r[i,6]:+.2f} | h {r[i,7]:.3f}/{r[i,8]:.3f} | on {r[i,9:11].astype(int)} est {r[i,11:13].astype(int)} fz {r[i,13]:5.0f} {r[i,14]:5.0f}")
