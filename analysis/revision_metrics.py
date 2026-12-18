"""
revision_metrics.py — L²/L∞ relative errors + shape correlation (multi-seed)

Adds L²/L∞ relative errors and a shape correlation (to show "right shape, small
amplitude"). Loads multi_seed/*.pt to rebuild each model and, against the FDM
reference (t=5), computes the u/v relative L² and L^∞ errors plus the u shape
correlation for each seed, reporting the multi-seed mean +/- std.

Run (requires PyTorch): python analysis/revision_metrics.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from models.pinn import PINN, HCPINN, FFPINN

Nx = 256
Te = 5.0
L = 1.0


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def rel_linf(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def shape_corr(a, b):
    """Demeaned Pearson correlation: shape only, amplitude ignored."""
    a = a - a.mean(); b = b - b.mean()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


@torch.no_grad()
def predict(model, device):
    x = torch.linspace(0, L, Nx, device=device).unsqueeze(1)
    t = torch.full((Nx, 1), Te, device=device)
    u, v = model(x, t)
    return u.squeeze().cpu().numpy(), v.squeeze().cpu().numpy()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    configs = [
        ("PINN_220",     PINN,     "low_k", None),
        ("PINN_900",     PINN,     "mid_k", None),
        ("HCPINN_220",   HCPINN,   "low_k", None),
        ("HCPINN_900",   HCPINN,   "mid_k", None),
        ("FFPINN_s5",    FFPINN,   "mid_k", 5.0),
        ("FFPINN_s12.5", FFPINN,   "mid_k", 12.5),
        ("FFPINN_s25",   FFPINN,   "mid_k", 25.0),
    ]

    # FDM reference (t=5, aligned with the PINN evaluation time)
    fdm = {}
    for label in ["low_k", "mid_k"]:
        d = np.load(f"results/fdm/fdm_{label}.npz")
        i5 = np.argmin(np.abs(d["t"] - Te))
        fdm[label] = (d["u_history"][i5], d["v_history"][i5])

    results = {}
    print("=" * 82)
    print("L² / L^∞ relative errors + shape correlation (t=5, against FDM reference, 5 seeds)")
    print("=" * 82)

    for name, cls, gamma_label, sigma in configs:
        u_fdm, v_fdm = fdm[gamma_label]
        rows = []
        for seed in range(5):
            ckpt = f"results/multi_seed/{name}_s{seed}.pt"
            model = cls(L=L) if sigma is None else cls(L=L, n_fourier=64, sigma=sigma)
            model = model.to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device))
            model.eval()
            u_p, v_p = predict(model, device)
            rows.append(dict(
                seed=seed,
                u_l2=rel_l2(u_p, u_fdm), u_linf=rel_linf(u_p, u_fdm),
                v_l2=rel_l2(v_p, v_fdm), v_linf=rel_linf(v_p, v_fdm),
                corr=shape_corr(u_p, u_fdm),
            ))

        def mean(k): return float(np.mean([r[k] for r in rows]))
        def std(k): return float(np.std([r[k] for r in rows]))
        results[name] = {
            "u_l2": (mean("u_l2"), std("u_l2")),
            "u_linf": (mean("u_linf"), std("u_linf")),
            "v_l2": (mean("v_l2"), std("v_l2")),
            "v_linf": (mean("v_linf"), std("v_linf")),
            "corr": (mean("corr"), std("corr")),
        }
        s = results[name]
        print(f"\n{name:<16s} ({gamma_label}):")
        print(f"  u  L² = {s['u_l2'][0]:.4f} ± {s['u_l2'][1]:.4f}    u  L∞ = {s['u_linf'][0]:.4f} ± {s['u_linf'][1]:.4f}")
        print(f"  v  L² = {s['v_l2'][0]:.4f} ± {s['v_l2'][1]:.4f}    v  L∞ = {s['v_linf'][0]:.4f} ± {s['v_linf'][1]:.4f}")
        print(f"  shape correlation = {s['corr'][0]:.4f} ± {s['corr'][1]:.4f}")
        for r in rows:
            print(f"    seed{r['seed']}: uL²={r['u_l2']:.4f}  corr={r['corr']:+.4f}")

    np.savez("results/revision_metrics.npz",
             names=list(results.keys()),
             u_l2=[results[n]["u_l2"] for n in results],
             corr=[results[n]["corr"] for n in results],
             allow_pickle=True)
    print("\nSaved results/revision_metrics.npz")


if __name__ == "__main__":
    main()
