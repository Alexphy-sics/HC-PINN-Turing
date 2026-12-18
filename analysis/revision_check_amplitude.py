"""
revision_check_amplitude.py — diagnostic: whether each multi_seed checkpoint solution
is a genuine pattern or a near-flat solution

Criteria (based on the FDM reference):
  - genuine pattern: u_final std ~= 0.88, FFT primary/secondary peak ratio > 5
  - near-flat solution: std << 0.88 (~= 0.01 or smaller), peak ratio ~= 1-2 (noise argmax)

For each seed it reports std, FFT k_dom, primary peak height, secondary peak height,
ratio, and the verdict.

Run (requires PyTorch): python analysis/revision_check_amplitude.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from models.pinn import PINN, HCPINN, FFPINN

Nx = 256
Te = 5.0
L = 1.0


@torch.no_grad()
def get_u_final(model, device):
    x = torch.linspace(0, L, Nx, device=device).unsqueeze(1)
    t = torch.full((Nx, 1), Te, device=device)
    u, _ = model(x, t)
    return u.squeeze().cpu().numpy()


def fft_peaks(u):
    w = np.hanning(len(u))
    uw = (u - u.mean()) * w
    amp = np.abs(np.fft.fft(uw))
    kv = 2 * np.pi * np.fft.fftfreq(len(u), L / len(u))
    pos = kv > 0
    kv, amp = kv[pos], amp[pos]
    order = np.argsort(amp)[::-1]
    k1, a1 = kv[order[0]], amp[order[0]]
    k2, a2 = kv[order[1]], amp[order[1]]
    ratio = a1 / a2 if a2 > 0 else np.inf
    return k1, a1, a2, ratio


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    configs = [
        ("PINN_220",     PINN,   None),
        ("PINN_900",     PINN,   None),
        ("HCPINN_220",   HCPINN, None),
        ("HCPINN_900",   HCPINN, None),
        ("FFPINN_s5",    FFPINN, 5.0),
        ("FFPINN_s12.5", FFPINN, 12.5),
        ("FFPINN_s25",   FFPINN, 25.0),
    ]

    print(f"{'model':<16s}{'seed':>4s}{'std':>9s}{'k_dom':>10s}{'primary peak':>13s}{'secondary peak':>15s}{'ratio':>7s}  verdict")
    print("-" * 78)

    n_flat = 0
    n_pattern = 0
    for name, cls, sigma in configs:
        for seed in range(5):
            ckpt = f"results/multi_seed/{name}_s{seed}.pt"
            if sigma is None:
                model = cls(L=L).to(device)
            else:
                model = cls(L=L, n_fourier=64, sigma=sigma).to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device))
            model.eval()
            u = get_u_final(model, device)
            s = u.std()
            k1, a1, a2, ratio = fft_peaks(u)
            # Verdict: genuine pattern if std>0.3 and ratio>3; otherwise near-flat
            verdict = "genuine pattern" if (s > 0.3 and ratio > 3.0) else "near-flat"
            if verdict == "genuine pattern":
                n_pattern += 1
            else:
                n_flat += 1
            print(f"{name:<16s}{seed:>4d}{s:>9.4f}{k1:>10.4f}{a1:>8.3f}{a2:>8.3f}{ratio:>7.1f}  {verdict}")

    print("\n" + "=" * 78)
    print(f"Genuine pattern (std>0.3 and ratio>3): {n_pattern} / 35")
    print(f"Near-flat solutions: {n_flat} / 35")
    print("\nReference: FDM mid_k genuine pattern std ~= 0.88, primary peak 75, ratio ~2 (due to the 2*pi harmonic)")
    print("      (Note: the FDM ratio ~2 comes from the 4*pi primary peak + 2*pi harmonic; PINN flat solutions have ratio ~1-2 but peak height only ~1)")

    # Extra: list the FDM reference for alignment
    print("\n--- FDM reference (for alignment) ---")
    for gl in ["low_k", "mid_k"]:
        d = np.load(f"results/fdm/fdm_{gl}.npz")
        u = d["u_final"]
        s = u.std()
        k1, a1, a2, ratio = fft_peaks(u)
        print(f"FDM {gl:<7s} std={s:.4f}  k_dom={k1:.4f}  primary peak={a1:.3f} secondary peak={a2:.3f} ratio={ratio:.1f}")


if __name__ == "__main__":
    main()
