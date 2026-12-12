"""Trace of a jump over an obstacle (F10): true vs estimated base state and contacts, run-up to landing.
Runs exactly the episode of jump_probe.run (same scene, start, settings) and prints every 20 ms.
Diagnosis of the jump-over failures under realistic sensing (2026-12-10, D-82).
Usage: PYTHONPATH=. python experiments/sensing_trace_jumpover.py estimated|true SEED [HEIGHT LENGTH] [--set overrides]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_eval as be  # noqa: E402
import jump_probe as jp  # noqa: E402

args = sys.argv[1:]
extra = args[args.index("--set") + 1:] if "--set" in args else []
args = args[:args.index("--set")] if "--set" in args else args
sensing, seed = args[0], int(args[1])
h, length = (float(args[2]), float(args[3])) if len(args) > 3 else (0.06, 0.05)
be.apply_overrides(be.config, ["preset=wb_fast", f"sensing={sensing}"] + extra)
be.config.h_min = 0.14                     # as jump_probe.main
wb = be.make_controller(be.config)

sample0 = jp.WheelRecorder.sample
state = dict(next=0.0, events=0)


def sample(self):
    sample0(self)
    s, d = self.s, self.s.data
    for t, e in s.tele.events[state["events"]:]:
        print(f"EVENT t {t:.2f} {e}")
    state["events"] = len(s.tele.events)
    if d.time < state["next"] or d.time < 1.0:
        return
    state["next"] = d.time + 0.02
    R = d.xmat[s.base].reshape(3, 3)
    pitch = -np.degrees(np.arcsin(np.clip(R[2, 0], -1, 1)))
    cl = s.tele.climber
    ph = getattr(cl, "phase", "-") if cl is not None else "-"
    m = s.measure()
    line = (f"t {d.time:.2f} {s.tele.mode:9s} {str(ph):8s} TRUE x {d.qpos[0]:+.3f} z {d.qpos[2]:.3f} vx {d.qvel[0]:+.2f} "
            f"vz {d.qvel[2]:+.2f} pitch {pitch:+5.1f} on {tuple(int(c) for c in s.true_touching())}")
    if s.sensing == "estimated":
        e = s.est
        Re = e.d.xmat[s.est_ids.base].reshape(3, 3)
        pe = -np.degrees(np.arcsin(np.clip(Re[2, 0], -1, 1)))
        line += (f" | EST x {e.d.qpos[0]:+.3f} z {e.d.qpos[2]:.3f} vx {e.s[3]:+.2f} vz {e.s[5]:+.2f} pitch {pe:+5.1f} "
                 f"on {tuple(int(c) for c in e.contact)} force_on {tuple(int(c) for c in e.force_on)} "
                 f"fz {e.forces[0, 2]:4.0f} {e.forces[1, 2]:4.0f} sd_z {1e3*np.sqrt(e.P[2, 2]):.1f}mm sd_vz {1e3*np.sqrt(e.P[5, 5]):.0f}mm/s")
        pts, _ = e._contact_points()
        hint = s.ground_hint
        line += (f" | pt z {pts[0][2]:+.3f} {pts[1][2]:+.3f} hint "
                 + ("none" if hint is None else f"{hint[0]:+.3f} {hint[1]:+.3f}")
                 + f" swing {None if s.swing is None else tuple(int(c) for c in s.swing)}")
    line += f" | planner ground {m.ground[0]:+.3f} {m.ground[1]:+.3f}"
    print(line, flush=True)


jp.WheelRecorder.sample = sample
r = jp.run(wb, "obstacle", h, length, seed, False, None)
print("RESULT", r["result"], "events:", r["events"])
