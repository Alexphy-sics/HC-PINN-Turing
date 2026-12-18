"""
revision_spacetime_metrics.py — space-time + final-time L²/L∞ errors

Computes the u/v relative L² and L^∞ errors over the space-time domain [0, Te] x [0, L]
and at the final time t=Te against the FDM reference, reporting the multi-seed
mean +/- std.

Notes:
  - the PINN training time domain is T_train=5.0, so the space-time domain uses
    t in [0, 5] (the FDM reference is interpolated onto the same t grid).
  - the FDM reference results/fdm/fdm_{low_k,mid_k}.npz contains u_history/v_history
    over t in [0, 30].

Run (requires PyTorch):
    python analysis/revision_spacetime_metrics.py
Output is saved to results/revision_spacetime_metrics.npz.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from models.pinn import PINN, HCPINN, FFPINN

Nx = 256
L = 1.0
Te = 5.0          # upper bound of the training time domain (matches train.py T_train)
Nt = 50           # number of time samples in the space-time domain (t in [0, Te])


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def rel_linf(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@torch.no_grad()
def predict(model, device, x_grid, t_grid):
    """Evaluate u, v on the given (x, t) grid. x_grid:(Nx,), t_grid:(Nt,) -> returns (Nt, Nx) arrays."""
    xs = torch.tensor(x_grid, dtype=torch.float32, device=device)
    us, vs = [], []
    for tj in t_grid:
        t = torch.full((Nx, 1), tj, dtype=torch.float32, device=device)
        u, v = model(xs.unsqueeze(1), t)
        us.append(u.squeeze().cpu().numpy())
        vs.append(v.squeeze().cpu().numpy())
    return np.array(us), np.array(vs)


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

    x_grid = np.linspace(0, L, Nx)
    t_grid = np.linspace(0, Te, Nt)

    # FDM reference (interpolated onto the same space-time grid)
    fdm = {}
    for label in ["low_k", "mid_k"]:
        d = np.load(f"results/fdm/fdm_{label}.npz")
        t_fdm = d["t"]; x_fdm = d["x"]
        u_hist = d["u_history"]; v_hist = d["v_history"]
        # interpolate onto (t_grid, x_grid)
        u_st = np.zeros((Nt, Nx)); v_st = np.zeros((Nt, Nx))
        for i, tj in enumerate(t_grid):
            u_st[i] = np.interp(x_grid, x_fdm, u_hist[np.argmin(np.abs(t_fdm - tj))])
            v_st[i] = np.interp(x_grid, x_fdm, v_hist[np.argmin(np.abs(t_fdm - tj))])
        fdm[label] = (u_st, v_st)

    results = {}
    print("=" * 88)
    print("Space-time [0,5]x[0,1] and final-time t=5 relative L²/L∞ errors (5 seeds)")
    print("=" * 88)

    for name, cls, gamma_label, sigma in configs:
        u_fdm, v_fdm = fdm[gamma_label]
        rows = []
        for seed in range(5):
            ckpt = f"results/multi_seed/{name}_s{seed}.pt"
            model = cls(L=L) if sigma is None else cls(L=L, n_fourier=64, sigma=sigma)
            model = model.to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device))
            model.eval()
            u_p, v_p = predict(model, device, x_grid, t_grid)
            rows.append(dict(
                seed=seed,
                u_l2_st=rel_l2(u_p.flatten(), u_fdm.flatten()),
                u_linf_st=rel_linf(u_p.flatten(), u_fdm.flatten()),
                v_l2_st=rel_l2(v_p.flatten(), v_fdm.flatten()),
                v_linf_st=rel_linf(v_p.flatten(), v_fdm.flatten()),
                u_l2_t=rel_l2(u_p[-1], u_fdm[-1]),
                u_linf_t=rel_linf(u_p[-1], u_fdm[-1]),
                v_l2_t=rel_l2(v_p[-1], v_fdm[-1]),
                v_linf_t=rel_linf(v_p[-1], v_fdm[-1]),
            ))

        def mean(k): return float(np.mean([r[k] for r in rows]))
        def std(k): return float(np.std([r[k] for r in rows]))
        results[name] = {k: (mean(k), std(k)) for k in rows[0] if k != "seed"}
        s = results[name]
        print(f"\n{name:<16s} ({gamma_label}):")
        print(f"  space-time  u L² = {s['u_l2_st'][0]:.4f} ± {s['u_l2_st'][1]:.4f}   u L∞ = {s['u_linf_st'][0]:.4f} ± {s['u_linf_st'][1]:.4f}")
        print(f"  space-time  v L² = {s['v_l2_st'][0]:.4f} ± {s['v_l2_st'][1]:.4f}   v L∞ = {s['v_linf_st'][0]:.4f} ± {s['v_linf_st'][1]:.4f}")
        print(f"  final time  u L² = {s['u_l2_t'][0]:.4f} ± {s['u_l2_t'][1]:.4f}   u L∞ = {s['u_linf_t'][0]:.4f} ± {s['u_linf_t'][1]:.4f}")
        print(f"  final time  v L² = {s['v_l2_t'][0]:.4f} ± {s['v_l2_t'][1]:.4f}   v L∞ = {s['v_linf_t'][0]:.4f} ± {s['v_linf_t'][1]:.4f}")

    np.savez("results/revision_spacetime_metrics.npz",
             names=list(results.keys()),
             u_l2_st=[results[n]["u_l2_st"] for n in results],
             u_linf_st=[results[n]["u_linf_st"] for n in results],
             v_l2_st=[results[n]["v_l2_st"] for n in results],
             v_linf_st=[results[n]["v_linf_st"] for n in results],
             u_l2_t=[results[n]["u_l2_t"] for n in results],
             u_linf_t=[results[n]["u_linf_t"] for n in results],
             v_l2_t=[results[n]["v_l2_t"] for n in results],
             v_linf_t=[results[n]["v_linf_t"] for n in results],
             allow_pickle=True)
    print("\nSaved results/revision_spacetime_metrics.npz")


if __name__ == "__main__":
    main()
