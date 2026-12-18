"""
revision_profile_diagnostic.py — diagnostic: whether PINN/HC-PINN form spatial patterns at all

Purpose: plot the final PINN/HC-PINN profiles next to the FDM reference on a shared
y-axis to judge by eye whether each solution is a flat line or a real single/double-peak
pattern. It also prints the mean/std/min/max/peak-to-peak (absolute amplitude) of each
solution without relying on any figure.

Run (requires PyTorch): python analysis/revision_profile_diagnostic.py
Output: results/revision_profile_check.png (low-k and mid-k rows, shared y-axis)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from models.pinn import PINN, HCPINN

Nx = 256
Te = 5.0
L = 1.0


@torch.no_grad()
def get_u_final(model, device):
    x = torch.linspace(0, L, Nx, device=device).unsqueeze(1)
    t = torch.full((Nx, 1), Te, device=device)
    u, _ = model(x, t)
    return u.squeeze().cpu().numpy()


def stats(u):
    return dict(mean=u.mean(), std=u.std(), mn=u.min(), mx=u.max(), ptp=u.max()-u.min())


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")
    x = np.linspace(0, L, Nx)

    # load models
    pinn_220 = PINN(L=L).to(device);   pinn_220.load_state_dict(torch.load("results/multi_seed/PINN_220_s0.pt", map_location=device)); pinn_220.eval()
    hc_220   = HCPINN(L=L).to(device); hc_220.load_state_dict(torch.load("results/multi_seed/HCPINN_220_s0.pt", map_location=device)); hc_220.eval()
    pinn_900 = PINN(L=L).to(device);   pinn_900.load_state_dict(torch.load("results/multi_seed/PINN_900_s0.pt", map_location=device)); pinn_900.eval()
    hc_900   = HCPINN(L=L).to(device); hc_900.load_state_dict(torch.load("results/multi_seed/HCPINN_900_s0.pt", map_location=device)); hc_900.eval()

    u_p220 = get_u_final(pinn_220, device)
    u_h220 = get_u_final(hc_220, device)
    u_p900 = get_u_final(pinn_900, device)
    u_h900 = get_u_final(hc_900, device)

    fdm_low = np.load("results/fdm/fdm_low_k.npz")
    fdm_mid = np.load("results/fdm/fdm_mid_k.npz")
    # FDM at t=T_train=5 (aligned with the PINN evaluation time), not the final time t=30
    t_low = fdm_low["t"]; t_mid = fdm_mid["t"]
    u_fdm_low_t5 = fdm_low["u_history"][np.argmin(np.abs(t_low - Te))]
    u_fdm_mid_t5 = fdm_mid["u_history"][np.argmin(np.abs(t_mid - Te))]

    print("=" * 72)
    print("Absolute amplitude comparison (t = 5.0, units a.u.)")
    print("=" * 72)
    print(f"{'solution':<22s}{'mean':>10s}{'std':>10s}{'min':>10s}{'max':>10s}{'peak-to-peak':>12s}")
    print("-" * 72)
    for name, u in [
        ("PINN low-k", u_p220), ("HC-PINN low-k", u_h220), ("FDM low-k (t=5)", u_fdm_low_t5),
        ("PINN mid-k", u_p900), ("HC-PINN mid-k", u_h900), ("FDM mid-k (t=5)", u_fdm_mid_t5),
    ]:
        s = stats(u)
        print(f"{name:<22s}{s['mean']:>10.5f}{s['std']:>10.5f}{s['mn']:>10.5f}{s['mx']:>10.5f}{s['ptp']:>10.5f}")

    print("\nInterpretation:")
    print("  - if PINN/HC-PINN std is 2-3 orders of magnitude smaller than the same-group FDM and peak-to-peak < 0.01 -> near-flat (no pattern)")
    print("  - FDM std should be ~0.88 with peak-to-peak ~2.5 -> genuine pattern")

    # ---- Plot: shared y-axis ----
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    # top row: low-k, shared y-axis
    for ax, (nm, u) in zip(axes[0], [("PINN (soft BC)", u_p220), ("HC-PINN (hard BC)", u_h220), ("FDM reference", u_fdm_low_t5)]):
        ax.plot(x, u, "C0-", lw=1.5)
        ax.set_title(f"low-k: {nm}\nstd={u.std():.4f}, ptp={u.max()-u.min():.4f}")
        ax.set_xlabel("x / L"); ax.grid(True, alpha=0.3)
        ax.set_ylim(-0.2, 3.0)  # unified y-axis
    axes[0][0].set_ylabel("u")

    for ax, (nm, u) in zip(axes[1], [("PINN (soft BC)", u_p900), ("HC-PINN (hard BC)", u_h900), ("FDM reference", u_fdm_mid_t5)]):
        ax.plot(x, u, "C3-", lw=1.5)
        ax.set_title(f"mid-k: {nm}\nstd={u.std():.4f}, ptp={u.max()-u.min():.4f}")
        ax.set_xlabel("x / L"); ax.grid(True, alpha=0.3)
        ax.set_ylim(-0.2, 3.0)
    axes[1][0].set_ylabel("u")

    fig.suptitle("Final profiles on SHARED y-axis (t=5.0) — are PINN/HC-PINN flat or patterned?", fontsize=13)
    fig.tight_layout()
    fig.savefig("results/revision_profile_check.png", dpi=150, bbox_inches="tight")
    print("\nSaved results/revision_profile_check.png (shared y-axis, readable at a glance)")


if __name__ == "__main__":
    main()
