"""CPU pinning for the real-time controller (D-56 in docs/DECISIONS.md). Import-safe before JAX."""
import os


def pin_fast_cores(n=4):
    """Keep this process on one thread of each of the n fastest cores: on a CPU with fast and slow
    cores, XLA's small tasks spread over all of them make the solve ~5x slower. Call before JAX starts."""
    best = {}
    for c in os.sched_getaffinity(0):
        base = f"/sys/devices/system/cpu/cpu{c}/"
        try:
            core = open(base + "topology/core_id").read().strip()
            freq = int(open(base + "cpufreq/cpuinfo_max_freq").read())
        except OSError:
            return
        if core not in best or c < best[core][1]:
            best[core] = (freq, c)
    os.sched_setaffinity(0, [c for _, c in sorted(best.values(), reverse=True)[:n]])
