"""omega0 column of the whole-body MPC reference at several heights (D-69).
Usage: PYTHONPATH=. python experiments/sensing_check_omega0.py
"""
import sys, numpy as np, jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import baseline_eval as be
import mpx.config.config_tita as config
be.apply_overrides(config, ["preset=wb_fast"])
config.h_min = 0.14
wb = be.make_controller(config)
ground = jnp.zeros((1, 2))
sched = wb.schedule_arrays(ground, None)
for h in (0.40, 0.34, 0.28, 0.20):
    x0 = jnp.zeros((1, 13)).at[0, 2].set(h)
    cmd = jnp.array([[0.0, 0.0, 0.0, h]])
    ref, _ = wb.reference(x0, cmd, jnp.zeros((1, 4)), jnp.zeros((1, 2)), sched)
    w = np.asarray(ref[0, :, 25])
    print(f"h_cmd {h:.2f}: omega0 ref {w[-1]:.3f} (sqrt(g/h) = {np.sqrt(9.81/h):.3f}, old constant {np.sqrt(9.81/0.4):.3f}), ref shape {ref.shape}")
