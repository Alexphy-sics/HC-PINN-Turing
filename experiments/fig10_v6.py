"""Regenerate Fig.10 for v6: 3-panel layout with data-MLP control experiment.
Panel 1 (left): Data-MLP solution FFT  — correct k_dom = 12.57
Panel 2 (center): PINN solution FFT      — wrong k_dom = 6.28
Panel 3 (right): PINN PDE residual FFT   — high-k concentration

Run AFTER eval_data_mlp.py has produced data_mlp_spectrum.npz.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 8,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.format": "pdf",
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "text.usetex": False,
})

LABEL_K = "k (rad / unit length)"
LABEL_FFT = "|FFT(u(x, t = T_final))| (a.u.)"
LABEL_R = "|FFT(PDE residual)| (a.u.)"
os.makedirs("results/figures", exist_ok=True)

# --- Load data ---
d_mlp = np.load("results/spectral_residual/data_mlp_spectrum.npz")
sr = np.load("results/spectral_residual/residual_data.npz")

kv_mlp = d_mlp["k_vals"]
u_fft_mlp = d_mlp["u_fft"]
k_dom_mlp = float(d_mlp["k_dom"])

kv_sr = sr["k_vals"]
u_fft_sr = sr["u_fft"]
R_fft_sr = sr["R_fft"]
low_frac = float(sr["low_frac"])
high_frac = float(sr["high_frac"])

k_star = 12.57
k_max = 60

# --- Plot ---
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8))

# Left: Data-MLP (correct recovery)
km = kv_mlp <= k_max
ax1.semilogy(kv_mlp[km], u_fft_mlp[km], "C0-", lw=1.5)
ax1.axvline(k_dom_mlp, color="C0", ls="--", lw=1.5,
            label=f"$k_\\mathrm{{dom}}={k_dom_mlp:.2f}$")
ax1.axvline(k_star, color="k", ls=":", lw=1.5, label="$k^*=12.57$")
ax1.axvline(12.52, color="gray", ls=(0, (3, 3)), lw=1.2, alpha=0.7, label="FDM $k=12.52$")
ax1.set_xlabel(LABEL_K)
ax1.set_ylabel(LABEL_FFT)
ax1.set_title("Data-driven MLP FFT\n(correct $k_\\mathrm{dom}=12.57$)")
ax1.legend(fontsize=8, frameon=False)
ax1.grid(True, alpha=0.3)

# Center: PINN solution (wrong mode)
km = kv_sr <= k_max
ax2.semilogy(kv_sr[km], u_fft_sr[km], "C0-", lw=1.5)
ax2.axvline(kv_sr[np.argmax(u_fft_sr)], color="C0", ls="--", lw=1.5,
            label=f"$k_\\mathrm{{dom}}=6.28$")
ax2.axvline(k_star, color="k", ls=":", lw=1.5, label="$k^*=12.57$")
ax2.set_xlabel(LABEL_K)
ax2.set_ylabel(LABEL_FFT)
ax2.set_title("PINN solution FFT\n(wrong $k_\\mathrm{dom}=6.28$)")
ax2.legend(fontsize=8, frameon=False)
ax2.grid(True, alpha=0.3)

# Right: PINN PDE residual spectrum
ax3.semilogy(kv_sr[km], R_fft_sr[km], "C3-", lw=1.5, label="$|\\mathrm{FFT}[R]|$")
ax3.axvline(k_star, color="k", ls="--", lw=1.5, alpha=0.5, label="$k^*=12.57$")
y_lo, y_hi = ax3.get_ylim()
ax3.fill_between([0, k_star], float(y_lo), float(y_hi), alpha=0.15, color="C0")
ax3.fill_between([k_star, float(k_max)], float(y_lo), float(y_hi), alpha=0.15, color="C3")
mid_low = k_star / 2
mid_high = (k_star + k_max) / 2
ax3.text(mid_low, y_hi * 0.85, f"$k<k^*$: {low_frac:.0f}%",
         ha="center", va="top", fontsize=9, color="C0", fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7))
ax3.text(mid_high, y_hi * 0.85, f"$k\\geq k^*$: {high_frac:.0f}%",
         ha="center", va="top", fontsize=9, color="C3", fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7))
ax3.set_ylim(float(y_lo), float(y_hi))
ax3.set_xlabel(LABEL_K)
ax3.set_ylabel(LABEL_R)
ax3.set_title("PINN PDE residual FFT\n(residual power at high $k$)")
ax3.legend(fontsize=8, frameon=False)
ax3.grid(True, alpha=0.3)

fig.suptitle("Fig. 10: Spectral diagnostic — data-MLP control vs. PINN (mid-$k$, $\\gamma=900$)",
             fontsize=13, fontweight="bold")

# Save
fig.savefig("results/figures/fig10_spectral_v6.pdf")
fig.savefig("results/figures/fig10_spectral_v6.png", dpi=300)
print("Saved fig10_spectral_v6.pdf/.png")
