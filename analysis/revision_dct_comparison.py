"""
revision_dct_comparison.py — FFT vs DCT spectral convention comparison

Under Neumann boundaries the eigenfunctions are cos(n*pi*x/L), so the spectral
transform should use DCT rather than FFT. FFT (demean + Hanning) implicitly assumes
periodic boundaries and may introduce spectral leakage. This script loads every
multi_seed checkpoint and computes the dominant wavenumber k_dom of each final
solution u(x) with both FFT (the current method) and DCT (the Neumann-correct
method), checks whether they agree, and tests whether DCT can resolve the odd
modes (n*pi) that FFT cannot see.

Run (requires PyTorch): python analysis/revision_dct_comparison.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from models.pinn import PINN, HCPINN, FFPINN
from physics.schnakenberg import get_parameter_sets

Nx = 256
Te = 5.0


def dct2(u):
    """DCT-II (Neumann-boundary cosine basis). Returns X[k] with wavenumber k_n = n*pi/L, n=0..N-1."""
    u = np.asarray(u, dtype=np.float64)
    N = len(u)
    n = np.arange(N)
    k = np.arange(N)
    cos_mat = np.cos(np.pi * k[:, None] * (n[None, :] + 0.5) / N)
    return 2.0 * cos_mat @ u


def k_dom_fft(u, L):
    """FFT method: demean + Hanning + FFT, argmax over positive wavenumbers."""
    w = np.hanning(len(u))
    uw = (u - u.mean()) * w
    amp = np.abs(np.fft.fft(uw))
    kv = 2 * np.pi * np.fft.fftfreq(len(u), L / len(u))
    pos = kv > 0
    return kv[pos][np.argmax(amp[pos])]


def k_dom_dct(u, L):
    """Neumann-correct method: DCT-II, skip DC (n=0), take argmax."""
    X = dct2(u)
    kv = np.pi * np.arange(len(u)) / L
    pos = kv > 0
    return kv[pos][np.argmax(np.abs(X[pos]))]


@torch.no_grad()
def get_u_final(model, L, device):
    x = torch.linspace(0, L, Nx, device=device).unsqueeze(1)
    t_final = torch.full((Nx, 1), Te, device=device)
    u, _ = model(x, t_final)
    return u.squeeze().cpu().numpy()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")
    p_sets = get_parameter_sets()
    L = p_sets["mid_k"]["L"]  # L=1.0 (same for low_k/mid_k)

    configs = [
        ("PINN_220",     PINN,     "low_k", None),
        ("PINN_900",     PINN,     "mid_k", None),
        ("HCPINN_220",   HCPINN,   "low_k", None),
        ("HCPINN_900",   HCPINN,   "mid_k", None),
        ("FFPINN_s5",    FFPINN,   "mid_k", 5.0),
        ("FFPINN_s12.5", FFPINN,   "mid_k", 12.5),
        ("FFPINN_s25",   FFPINN,   "mid_k", 25.0),
    ]

    rows = []
    print(f"{'model':<16s}{'seed':>5s}{'FFT k_dom':>12s}{'DCT k_dom':>12s}{'same?':>6s}")
    print("-" * 56)

    for name, cls, gamma_label, sigma in configs:
        for seed in range(5):
            ckpt = f"results/multi_seed/{name}_s{seed}.pt"
            if sigma is None:
                model = cls(L=L).to(device)
            else:
                model = cls(L=L, n_fourier=64, sigma=sigma).to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device))
            model.eval()
            u = get_u_final(model, L, device)
            kf = k_dom_fft(u, L)
            kd = k_dom_dct(u, L)
            same = "OK" if abs(kf - kd) < 0.05 else f"DIFF {kf-kd:+.3f}"
            rows.append((name, seed, kf, kd, same))
            print(f"{name:<16s}{seed:>5d}{kf:>12.4f}{kd:>12.4f}{same:>6s}")

    # ---- FDM reference comparison ----
    print("\n--- FDM reference (true solution under Neumann boundaries) ---")
    for gamma_label in ["low_k", "mid_k"]:
        d = np.load(f"results/fdm/fdm_{gamma_label}.npz")
        u = d["u_final"]
        kf = k_dom_fft(u, L)
        kd = k_dom_dct(u, L)
        same = "OK" if abs(kf - kd) < 0.05 else f"DIFF {kf-kd:+.3f}"
        print(f"FDM {gamma_label:>6s}: FFT={kf:.4f}  DCT={kd:.4f}  {same}")

    # ---- Summary statistics ----
    print("\n" + "=" * 56)
    n_diff = sum(1 for r in rows if r[4] != "OK")
    print(f"Total {len(rows)} seed solutions + 2 FDM references")
    print(f"Number of k_dom disagreements between FFT and DCT: {n_diff}")
    if n_diff == 0:
        print("Conclusion: all solutions are even modes (2*pi/4*pi/6*pi/8*pi/10*pi), which both FFT and DCT resolve correctly,")
        print("      so k_dom agrees exactly -> switching to DCT changes no conclusion, only makes the spectral convention self-consistent with the Neumann boundaries.")
    else:
        print("Note: some seeds show FFT/DCT disagreement, indicating odd-mode content (n*pi, odd n),")
        print("      which FFT cannot resolve; switch to DCT and re-report the affected statistics.")

    np.savez("results/multi_seed/dct_comparison.npz",
             names=[r[0] for r in rows],
             seeds=[r[1] for r in rows],
             k_fft=[r[2] for r in rows],
             k_dct=[r[3] for r in rows])
    print("\nSaved results/multi_seed/dct_comparison.npz")


if __name__ == "__main__":
    main()
