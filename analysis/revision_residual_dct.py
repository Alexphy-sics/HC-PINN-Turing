"""
revision_residual_dct.py — 87% residual split into R_u/R_v DCT + Table 4 sigma=25 check

Rationale: the 87% residual-energy spectrum was the power spectrum of R_u^2+R_v^2,
where the squared mixing means the "<12.57" threshold is a single FFT bin plus
leakage. This script reports the DCT spectra of R_u and R_v separately, and also
re-checks the sigma=25 row of Table 4 (per-term loss table) against the checkpoints.

Pipeline:
  A. Load the mid-k PINN (PINN_900) checkpoint, re-evaluate R_u(x), R_v(x) on Nx=256
     at t=5, apply DCT-II to each separately, and report the low-frequency fraction of
     each amplitude spectrum (the fraction of residual energy below k<12.57).
  B. Load the 5 sigma=25 checkpoints, re-evaluate the u/v PDE residuals on the training
     collocation points (8000 points), and report the u and v mean +/- std for comparison
     with the sigma=25 row of Table 4.

Run (requires PyTorch): python analysis/revision_residual_dct.py
Results are saved to results/revision_residual_dct.npz
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from models.pinn import PINN, FFPINN
from physics.schnakenberg import get_parameter_sets
from train import generate_fixed_points

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def dct2(u):
    u = np.asarray(u, dtype=float)
    N = len(u)
    n = np.arange(N)
    k = np.arange(N)
    return 2.0 * np.sum(u[:, None] * np.cos(np.pi * k[None, :] * (2 * n[:, None] + 1) / (2.0 * N)), axis=0)


def pde_residual(model, x, t, a, b, d_u, d_v, gamma):
    u, v = model(x, t)
    u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    v_t = torch.autograd.grad(v, t, torch.ones_like(v), create_graph=True, retain_graph=True)[0]
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    v_x = torch.autograd.grad(v, x, torch.ones_like(v), create_graph=True, retain_graph=True)[0]
    v_xx = torch.autograd.grad(v_x, x, torch.ones_like(v), create_graph=True, retain_graph=True)[0]
    R_u = u_t - d_u * u_xx - gamma * (a - u + u**2 * v)
    R_v = v_t - d_v * v_xx - gamma * (b - u**2 * v)
    return R_u, R_v


def main():
    p = get_parameter_sets()["mid_k"]  # gamma=900
    a, b, d_u, d_v, gamma = p["a"], p["b"], p["d_u"], p["d_v"], p["gamma"]
    L = p["L"]
    T_train = 5.0

    # ============ A. 87% residual: split R_u / R_v DCT spectra ============
    print("=" * 70)
    print("A. 87% residual energy: split R_u and R_v DCT spectra (PINN_900, t=5, Nx=256)")
    print("=" * 70)
    Nx = 256
    x_eval = torch.linspace(0, L, Nx, device=device).unsqueeze(1).requires_grad_(True)
    t_eval = torch.full((Nx, 1), T_train, device=device).requires_grad_(True)

    k_target = 12.57
    frac_u_by_seed, frac_v_by_seed = [], []
    Su_by_seed, Sv_by_seed = [], []
    for seed in range(5):
        model = PINN(L=L).to(device)
        model.load_state_dict(torch.load(f"results/multi_seed/PINN_900_s{seed}.pt", map_location=device))
        model.eval()
        R_u, R_v = pde_residual(model, x_eval, t_eval, a, b, d_u, d_v, gamma)
        Ru = R_u.detach().cpu().numpy().flatten()
        Rv = R_v.detach().cpu().numpy().flatten()
        # DCT separately, removing DC
        Su = np.abs(dct2(Ru - Ru.mean()))
        Sv = np.abs(dct2(Rv - Rv.mean()))
        kv = np.pi * np.arange(Nx) / L
        below = kv < k_target
        frac_u = Su[1:][below[1:]].sum() / Su[1:].sum()
        frac_v = Sv[1:][below[1:]].sum() / Sv[1:].sum()
        frac_u_by_seed.append(frac_u)
        frac_v_by_seed.append(frac_v)
        Su_by_seed.append(Su[1:])
        Sv_by_seed.append(Sv[1:])
        print(f"  seed{seed}: R_u residual-energy fraction below k<12.57 = {frac_u:.1%},  R_v fraction = {frac_v:.1%}")
    print("  Note: compare with the 86.9% in the main text (based on |FFT[R_u^2+R_v^2]|); here R_u and R_v DCT spectra are reported separately.")

    # ============ B. Table 4 sigma=25 row check ============
    print()
    print("=" * 70)
    print("B. Table 4 sigma=25 row check: u/v PDE residuals (re-evaluated on 8000 collocation points)")
    print("=" * 70)
    pts = generate_fixed_points(L, T_train, 8000, 500, 400, device)
    x_int, t_int = pts["x_int"], pts["t_int"]
    sigma_list = [12.5, 25.0]
    u_means, u_stds, v_means, v_stds = [], [], [], []
    for sigma in sigma_list:
        us, vs = [], []
        for seed in range(5):
            model = FFPINN(L=L, n_fourier=64, sigma=sigma).to(device)
            model.load_state_dict(torch.load(f"results/multi_seed/FFPINN_s{sigma:g}_s{seed}.pt", map_location=device))
            model.eval()
            R_u, R_v = pde_residual(model, x_int, t_int, a, b, d_u, d_v, gamma)
            us.append(torch.mean(R_u ** 2).item())
            vs.append(torch.mean(R_v ** 2).item())
        us, vs = np.array(us), np.array(vs)
        u_means.append(us.mean()); u_stds.append(us.std())
        v_means.append(vs.mean()); v_stds.append(vs.std())
        print(f"  σ={sigma}: PDE res(u) = {us.mean():.3e} ± {us.std():.3e},  PDE res(v) = {vs.mean():.3e} ± {vs.std():.3e}")
    print("  Compare the u/v residuals against Table 4 (sigma=25 row).")

    np.savez(
        "results/revision_residual_dct.npz",
        frac_u=frac_u_by_seed,
        frac_v=frac_v_by_seed,
        sigma=sigma_list,
        u_mean=u_means, u_std=u_stds,
        v_mean=v_means, v_std=v_stds,
        k_res=kv[1:],
        Ru_dct=np.array(Su_by_seed),
        Rv_dct=np.array(Sv_by_seed),
    )
    print("\nSaved results/revision_residual_dct.npz (frac_u/frac_v per seed + Table 4 sigma u/v mean/std)")


if __name__ == "__main__":
    main()
