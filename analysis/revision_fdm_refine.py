"""
revision_fdm_refine.py — FDM grid/time-step refinement check

Verifies that the dominant wavenumber k_dom and spatial profile of the FDM reference
solution stay stable as Nx increases and dt decreases. (The implicit Crank-Nicolson
scheme is unconditionally stable; dt affects accuracy, not stability.)

Run (pure numpy, CPU-only, ~2-3 min per config for Nx=512):
    python analysis/revision_fdm_refine.py
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from numerical.fdm_solver import solve_schnakenberg_fdm
from physics.schnakenberg import turing_analysis

a, b, d_u, d_v = 0.1, 0.9, 1.0, 40.0
L = 1.0
T = 10.0   # the pattern stabilizes by t~=1, so T=10 is enough to verify k_dom convergence (existing fdm npz uses T=30)


def k_dom_of(u_final):
    u = u_final - u_final.mean()
    w = np.hanning(len(u))
    amp = np.abs(np.fft.fft(u * w))
    kv = 2 * np.pi * np.fft.fftfreq(len(u), L / len(u))
    pos = kv > 0
    return kv[pos][np.argmax(amp[pos])]


def run(gamma, Nx, dt):
    res = solve_schnakenberg_fdm(a, b, d_u, d_v, gamma, L=L, Nx=Nx, T=T, dt=dt,
                                 noise_amp=0.05, save_every=200, progress=False)
    u = res["u_history"][-1]
    return k_dom_of(u), u


def theory_kstar(gamma):
    return turing_analysis(a, b, d_u, d_v, gamma, L)["k_most_unstable"]


print("=" * 78)
print("FDM grid/time-step refinement check")
print("=" * 78)

# (name, gamma, Nx, dt): baseline + spatial refinement (Nx up) + temporal refinement (dt down)
configs = [
    ("gamma=220 baseline",  220.0, 256, 0.0005),
    ("gamma=220 Nx=512",    220.0, 512, 0.00025),
    ("gamma=220 dt halved", 220.0, 256, 0.00025),
    ("gamma=900 baseline",  900.0, 256, 0.0005),
    ("gamma=900 Nx=512",    900.0, 512, 0.00025),
    ("gamma=900 dt halved", 900.0, 256, 0.00025),
]

print(f"\n{'config':<20s}{'Nx':>6s}{'dt':>10s}{'k_dom':>10s}{'theory k*':>10s}{'u range':>20s}")
print("-" * 78)

results = {}
for name, gamma, Nx, dt in configs:
    t0 = time.time()
    kd, u = run(gamma, Nx, dt)
    kth = theory_kstar(gamma)
    results[name] = (kd, u)
    print(f"{name:<20s}{Nx:>6d}{dt:>10.5f}{kd:>10.4f}{kth:>10.4f}"
          f"{f'[{u.min():.3f}, {u.max():.3f}]':>20s}   ({time.time()-t0:.0f}s)")

# Summary: max change of k_dom across Nx/dt
print("\n" + "=" * 78)
print("Stability check")
print("=" * 78)
for gamma, tag in [(220.0, "gamma=220"), (900.0, "gamma=900")]:
    kds = [results[n][0] for n in results if tag in n]
    spread = max(kds) - min(kds)
    print(f"{tag}: k_dom spread across configs = {spread:.4f} (should be < 0.1, i.e. insensitive to Nx/dt)")

np.savez("results/revision_fdm_refine.npz",
         names=list(results.keys()),
         k_dom=[results[n][0] for n in results],
         allow_pickle=True)
print("\nSaved results/revision_fdm_refine.npz")
