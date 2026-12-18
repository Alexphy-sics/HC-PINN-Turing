"""
revision_regenerate_fig04_06.py — redraw Fig 4 (low comparison) and Fig 6 (mid comparison)

The original figures used u_history[-1] (t=30) for the FDM profile row and u_final
(t=5) for the PINN, an inconsistent time pairing; the FDM profile is now unified to
the last profile with t<=5. No internal suptitle is drawn (figures have no in-figure
titles).

Data: multi_seed checkpoints (seed 0) + fdm npz, all precomputed, no re-running.
Run (requires PyTorch):
    python analysis/revision_regenerate_fig04_06.py
Output: results/figures/fig04.png/.pdf and fig06.png/.pdf
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from models.pinn import PINN, HCPINN
from physics.schnakenberg import get_parameter_sets
from train import evaluate_model

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "text.usetex": False,
})

LABEL_X = "x / L"
LABEL_K = "k (rad / unit length)"
LABEL_U = "u (a.u.)"
LABEL_FFT = "|FFT(u(x, t = T_final))| (a.u.)"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
p_sets = get_parameter_sets()
L = 1.0
T_eval = 5.0
os.makedirs("results/figures", exist_ok=True)


def draw_comparison(p_label, ckpt_pinn, ckpt_hc, fdm_path, out_name):
    p = p_sets[p_label]
    pinn = PINN(L=L).to(device)
    pinn.load_state_dict(torch.load(ckpt_pinn, map_location=device))
    hc = HCPINN(L=L).to(device)
    hc.load_state_dict(torch.load(ckpt_hc, map_location=device))
    ev_pinn = evaluate_model(pinn, p, device)
    ev_hc = evaluate_model(hc, p, device)

    fdm = np.load(fdm_path)
    k_fdm = fdm["k_dominant"]
    fdm_t_mask = fdm["t"] <= T_eval

    fig = plt.figure(figsize=(16, 13))
    gs = GridSpec(3, 4, figure=fig, width_ratios=[1, 1, 1, 0.05],
                  hspace=0.35, wspace=0.35)
    models_info = [
        ("PINN (soft BC)", ev_pinn),
        ("HC-PINN (hard BC)", ev_hc),
        ("FDM (reference)", None),
    ]
    for col in range(3):
        name, ev = models_info[col]

        # Row 0: u(x,t) heatmap (FDM cropped to t<=5)
        ax0 = fig.add_subplot(gs[0, col])
        if col < 2:
            im = ax0.pcolormesh(ev["x"], ev["t"], ev["u_grid"],
                                shading="auto", cmap="RdBu_r")
        else:
            im = ax0.pcolormesh(fdm["x"], fdm["t"][fdm_t_mask],
                                fdm["u_history"][fdm_t_mask],
                                shading="auto", cmap="RdBu_r")
        ax0.set_title(f"{name}\nu(x, t)")
        ax0.set_xlabel(LABEL_X); ax0.set_ylabel("t")

        # Row 1: final profile (FDM unified to the last profile with t<=5)
        ax1 = fig.add_subplot(gs[1, col])
        if col < 2:
            ax1.plot(ev["x"], ev["u_final"], "C0-", lw=1.5)
        else:
            ax1.plot(fdm["x"], fdm["u_history"][fdm_t_mask][-1], "C0-", lw=1.5)
        ax1.set_title(f"{name}\nu(x, t = {T_eval:.0f})")
        ax1.set_xlabel(LABEL_X); ax1.set_ylabel(LABEL_U)
        ax1.grid(True, alpha=0.3)

        # Row 2: FFT spectrum
        ax2 = fig.add_subplot(gs[2, col])
        if col < 2:
            ax2.semilogy(ev["k_fft"], ev["fft_amplitude"], "C0-", lw=1.5)
            ax2.axvline(ev["k_dominant"], color="C3", ls="--", lw=1.5,
                        label=f"$k_\\mathrm{{dom}}$={ev['k_dominant']:.2f}")
        else:
            ax2.semilogy(fdm["k_fft"], fdm["fft_amplitude"], "C0-", lw=1.5)
            ax2.axvline(k_fdm, color="C3", ls="--", lw=1.5,
                        label=f"$k_\\mathrm{{dom}}$={k_fdm:.2f}")
        ax2.axvline(fdm["k_theory"], color="C2", ls=":", lw=1.5,
                    label=f"$k^*$={fdm['k_theory']:.2f}")
        ax2.set_xlabel(LABEL_K); ax2.set_ylabel(LABEL_FFT)
        ax2.set_title(f"{name}\nFFT")
        ax2.legend(fontsize=9, frameon=False)
        ax2.set_xlim(0, 60); ax2.grid(True, alpha=0.3)

    cax = fig.add_subplot(gs[0, 3])
    plt.colorbar(im, cax=cax, label=LABEL_U)
    for r in [1, 2]:
        ax_hide = fig.add_subplot(gs[r, 3])
        ax_hide.set_visible(False)

    # no suptitle (figures have no internal titles)
    fig.savefig(f"results/figures/{out_name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"results/figures/{out_name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_name}.png / .pdf")


if __name__ == "__main__":
    print(f"Device: {device}\n")
    print("Fig 4 (low comparison, gamma=220)...")
    draw_comparison("low_k",
                    "results/multi_seed/PINN_220_s0.pt",
                    "results/multi_seed/HCPINN_220_s0.pt",
                    "results/fdm/fdm_low_k.npz",
                    "fig04")
    print("Fig 6 (mid comparison, gamma=900)...")
    draw_comparison("mid_k",
                    "results/multi_seed/PINN_900_s0.pt",
                    "results/multi_seed/HCPINN_900_s0.pt",
                    "results/fdm/fdm_mid_k.npz",
                    "fig06")
    print("\nDone: results/figures/fig04 and fig06")
