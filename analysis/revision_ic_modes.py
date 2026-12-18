"""
revision_ic_modes.py — initial-condition features + admissible modes + 87% definition + per-term loss

Covers the initial-condition amplitude/spectral content/symmetry, the admissible modes
and their growth rates, a recheck of the 87% residual-energy definition, and the
per-term PDE/IC/BC losses.

Pure numpy, no PyTorch required.

Run: python analysis/revision_ic_modes.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from physics.schnakenberg import dispersion_relation, jacobian, steady_state

L = 1.0
a, b, d_u, d_v = 0.1, 0.9, 1.0, 40.0


# ============================================================
# 1. Initial-condition features
# ============================================================
print("=" * 74)
print("1. FDM initial condition (t=0, used as the PINN IC target) features")
print("=" * 74)

for label in ["low_k", "mid_k"]:
    d = np.load(f"results/fdm/fdm_{label}.npz")
    x = d["x"]
    u_ic = d["u_history"][0]     # t=0 initial condition (steady state + noise)
    u_s, v_s = steady_state(a, b)

    # amplitude
    ptp = np.ptp(u_ic)
    std = u_ic.std()
    # spectral content: first few FFT bins
    u_detrend = u_ic - u_ic.mean()
    fft_amp = np.abs(np.fft.fft(u_detrend))
    kv = 2 * np.pi * np.fft.fftfreq(len(u_ic), L / len(u_ic))
    pos = kv > 0
    kv, fft_amp = kv[pos], fft_amp[pos]

    # symmetry: energy of the even/odd components about x=0.5
    u_rev = u_ic[::-1]           # mirror about x=0.5 (on a uniform grid, x -> L-x corresponds to index reversal)
    u_even = (u_ic + u_rev) / 2
    u_odd = (u_ic - u_rev) / 2
    e_even = np.sum((u_even - u_even.mean())**2)
    e_odd = np.sum((u_odd - u_odd.mean())**2)

    print(f"\n{label} (γ={d['params'].item() if 'params' in d else ('220' if label=='low_k' else '900')}):")
    print(f"  steady state u_s = {u_s:.4f}")
    print(f"  perturbation amplitude: std = {std:.5f}, peak-to-peak = {ptp:.5f}, min={u_ic.min():.5f}, max={u_ic.max():.5f}")
    print(f"  perturbation amplitude / steady state = {std/u_s*100:.2f}%")
    # FFT primary peak
    ipk = np.argmax(fft_amp)
    print(f"  spectrum: primary peak k={kv[ipk]:.3f} (noise spectrum, no dominant mode); top-3 peaks: " +
          ", ".join(f"{kv[i]:.2f}({fft_amp[i]:.4f})" for i in np.argsort(fft_amp)[::-1][:3]))
    print(f"  symmetry: even-component energy={e_even:.6f}, odd-component energy={e_odd:.6f}, even/odd ratio={e_even/e_odd:.3f}")
    print(f"    → {'approximately symmetric about x=0.5 (even)' if e_even > 3*e_odd else ('approximately antisymmetric (odd)' if e_odd > 3*e_even else 'neither even nor odd (white noise, half even half odd)')}")

print("\nNote: initial perturbation = u_s + noise_amp*(rand-0.5), noise_amp=0.05 (uniform white noise +/-0.025),")
print("      seed fixed to RandomState(42) (u) and RandomState(43) (v); FDM and PINN share the same IC target.")

# ============================================================
# 2. Admissible modes + growth rates
# ============================================================
print("\n" + "=" * 74)
print("2. Neumann admissible modes k_n = n*pi (L=1) and linear growth rates Re lambda(k_n)")
print("=" * 74)

for gamma in [220.0, 900.0]:
    # first compute the continuous k* (fastest-growing mode)
    k = np.linspace(0, 40, 200001)
    lam_cont = dispersion_relation(k, a, b, d_u, d_v, gamma)[0]
    kstar = k[np.argmax(lam_cont)]
    pos = lam_cont > 1e-10

    # discrete admissible modes n*pi
    kns = np.arange(1, 11) * np.pi
    lams = dispersion_relation(kns, a, b, d_u, d_v, gamma)[0]
    nearest_n = int(np.argmin(np.abs(kns - kstar))) + 1

    print(f"\ngamma = {gamma}:  continuous k* = {kstar:.4f}, unstable band = [{k[pos][0]:.3f}, {k[pos][-1]:.3f}]")
    print(f"  {'n':>3s} {'k_n=n*pi':>10s} {'Re lambda(k_n)':>12s}")
    for n in range(1, 11):
        kn = kns[n-1]
        lam = lams[n-1]
        flag = "  <-- closest to k*" if n == nearest_n else ""
        print(f"  {n:3d} {kn:10.4f} {lam:12.4f}{flag}")

# ============================================================
# 3. 87% residual-energy definition check
# ============================================================
print("\n" + "=" * 74)
print("3. 87% residual-energy definition check (spectral_residual/residual_data.npz)")
print("=" * 74)

d = np.load("results/spectral_residual/residual_data.npz")
kv_sr = d["k_vals"]
R_fft = d["R_fft"]
low_frac = float(d["low_frac"])   # note: the stored value is already a percentage (86.88)
k_threshold = 12.57

print(f"  Definition (from spectral_residual.py):")
print(f"    - residual R_total = R_u^2 + R_v^2 (pointwise sum of squares of the two PDE residual components)")
print(f"    - computed on a uniform Nx=256 grid at t=5 (a single time, not the full space-time domain)")
print(f"    - demean + Hanning window + FFT -> amplitude spectrum |FFT[R_total]|")
print(f"    - energy = integral of |FFT| dk (trapezoid integral of the amplitude spectrum, **not** the power spectrum |FFT|^2)")
print(f"    - low-k fraction = integral_{{k<{k_threshold}}} |FFT| dk / integral_{{all k}} |FFT| dk")
print(f"  stored low_frac = {low_frac:.2f}% (low-k fraction, not a decimal)")
# recheck (using the amplitude trapezoid integral, consistent with the source)
low = np.trapezoid(R_fft[kv_sr < k_threshold], kv_sr[kv_sr < k_threshold])
high = np.trapezoid(R_fft[kv_sr >= k_threshold], kv_sr[kv_sr >= k_threshold])
print(f"  recheck (amplitude trapezoid integral): low={low:.4e}, high={high:.4e}")
print(f"    low/(low+high) = {low/(low+high)*100:.2f}%  (should ~= stored {low_frac:.2f}%)")

# ============================================================
# 4. Final per-term loss
# ============================================================
print("\n" + "=" * 74)
print("4. Final per-term loss (pinn_hcpinn_results.npz, single run, last epoch)")
print("=" * 74)

p = np.load("results/pinn_hcpinn_results.npz", allow_pickle=True)
for key in ["low_k_pinn", "low_k_hcpinn", "mid_k_pinn", "mid_k_hcpinn"]:
    h = p[key].item()["history"]
    lp, li, lb = h["loss_pde"][-1], h["loss_ic"][-1], h["loss_bc"][-1]
    print(f"  {key:<16s} PDE={lp:.3e}  IC={li:.3e}  BC={lb:.3e}  total={h['loss_total'][-1]:.3e}")

print("\nNote: the above are the final-epoch per-term losses from a single run (train.py seed 0);")
print("      multi_seed has empty pde_residuals (loss history not saved).")
