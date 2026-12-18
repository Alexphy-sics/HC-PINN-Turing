"""
revision_brusselator_positive.py — Brusselator specificity positive case

The earlier Brusselator runs only exercised the failure case (at gamma=500 the PINN
collapsed to a low mode and the monitor always alarmed), so only sensitivity was tested,
not specificity. This script adds a configuration where the target mode is reached.

Key point: under the DCT-II convention the Brusselator FDM reference converges to the
lowest admissible mode pi (n=1) over the wide interval gamma <= 250, rather than the
fastest linear mode 2*pi/3*pi. The positive case is therefore "small gamma, fastest
admissible mode = pi (lowest mode)", where the PINN collapse coincides with the correct answer.

Chosen: gamma in {50, 100}, for which the linear fastest admissible mode is pi (and the
FDM also converges to pi). gamma=200 serves as a "linear fastest 2*pi but FDM collapses to
pi" comparison (not run by default; add it to GAMMA_LIST to run).

Convention: k_dom uses DCT-II (the correct transform for Neumann boundaries, resolving
n*pi); FFT is kept only for comparison. Monitor: target = fastest admissible mode
n_target*pi, delta=pi/2, band=[target-delta, target+delta].

Run (requires PyTorch): python analysis/revision_brusselator_positive.py
Results are saved to results/revision_brusselator_positive.npz
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from models.pinn import PINN
from train import generate_fixed_points

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Brusselator parameters ----
A, B, DU, DV = 1.0, 1.95, 1.0, 40.0
L = 1.0
T_TRAIN = 5.0
GAMMA_LIST = [50.0, 100.0]   # positive-case configs; add 200.0 for a "linear 2*pi vs FDM pi" comparison
N_SEEDS = 5


# ============ DCT-II and k_dom ============
def dct2(x):
    """DCT-II (matches scipy.fft.dct type=2, unnormalized)."""
    x = np.asarray(x, dtype=float)
    N = len(x)
    n = np.arange(N)
    k = np.arange(N)
    return 2.0 * np.sum(x[:, None] * np.cos(np.pi * k[None, :] * (2 * n[:, None] + 1) / (2.0 * N)), axis=0)


def k_dom_dct(u, Ld=1.0):
    """DCT-II dominant wavenumber (peak after removing the DC n=0 term), returns (wavenumber, mode_index)."""
    N = len(u)
    spec = np.abs(dct2(u))
    spec[0] = 0.0  # remove DC
    idx = int(np.argmax(spec))
    return idx * np.pi / Ld, idx


def k_dom_fft(u, Ld=1.0):
    """FFT dominant wavenumber (for comparison only)."""
    N = len(u)
    u = u - u.mean()
    amp = np.abs(np.fft.fft(u * np.hanning(N)))
    kv = 2 * np.pi * np.fft.fftfreq(N, Ld / N)
    pos = kv > 0
    return kv[pos][np.argmax(amp[pos])]


# ============ 1. Dispersion relation ============
def brusselator_dispersion(k, gamma):
    lam = np.zeros(len(k))
    for i, ki in enumerate(k):
        M = np.array([[-DU * ki**2 + gamma * (B - 1), gamma * A**2],
                      [-gamma * B, -DV * ki**2 - gamma * A**2]])
        lam[i] = np.linalg.eigvals(M).real.max()
    return lam


def fastest_admissible_mode(gamma, nmax=8):
    """Fastest admissible mode: argmax_{n=1..nmax} Re lambda_+(n*pi). Returns (n_target, lam_list)."""
    ks = np.array([n * np.pi for n in range(1, nmax + 1)])
    lam = brusselator_dispersion(ks, gamma)
    n_fast = int(np.argmax(lam)) + 1
    return n_fast, lam


def brusselator_pde_residual(model, x, t, gamma):
    u, v = model(x, t)
    u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    v_t = torch.autograd.grad(v, t, torch.ones_like(v), create_graph=True, retain_graph=True)[0]
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    v_x = torch.autograd.grad(v, x, torch.ones_like(v), create_graph=True, retain_graph=True)[0]
    v_xx = torch.autograd.grad(v_x, x, torch.ones_like(v), create_graph=True, retain_graph=True)[0]
    R_u = u_t - DU * u_xx - gamma * (A - (B + 1) * u + u**2 * v)
    R_v = v_t - DV * v_xx - gamma * (B * u - u**2 * v)
    return R_u, R_v


# ============ 2. FDM reference ============
def brusselator_fdm(gamma, Nx=256, T=10.0, dt=0.0005):
    dx = L / (Nx - 1)
    x = np.linspace(0, L, Nx)
    Lap = (np.diag(-2 * np.ones(Nx)) + np.diag(np.ones(Nx - 1), 1) + np.diag(np.ones(Nx - 1), -1)) / dx**2
    Lap[0, 0] = -2 / dx**2; Lap[0, 1] = 2 / dx**2
    Lap[-1, -1] = -2 / dx**2; Lap[-1, -2] = 2 / dx**2
    I = np.eye(Nx)
    Au_l = I - 0.5 * DU * dt * Lap; Au_r = I + 0.5 * DU * dt * Lap
    Av_l = I - 0.5 * DV * dt * Lap; Av_r = I + 0.5 * DV * dt * Lap
    Au_inv = np.linalg.inv(Au_l); Av_inv = np.linalg.inv(Av_l)

    u = A + 0.05 * (np.random.RandomState(42).rand(Nx) - 0.5)
    v = B / A + 0.05 * (np.random.RandomState(43).rand(Nx) - 0.5)
    for _ in range(int(T / dt)):
        ru = gamma * (A - (B + 1) * u + u**2 * v)
        rv = gamma * (B * u - u**2 * v)
        u = Au_inv @ (Au_r @ u + dt * ru)
        v = Av_inv @ (Av_r @ v + dt * rv)
        u = np.maximum(u, 0); v = np.maximum(v, 0)
    return x, u, v


# ============ 3. PINN training ============
def train_pinn(model, pts, gamma, epochs=12000, lr=5e-4):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    x_int, t_int = pts["x_int"], pts["t_int"]
    x_ic, t_ic = pts["x_ic"], pts["t_ic"]
    x_bc, t_bc = pts["x_bc"], pts["t_bc"]

    # IC target: steady state + noise (same as FDM, fixed RandomState 42)
    rng = np.random.RandomState(42)
    u_ic = A + 0.05 * (rng.rand(500) - 0.5)
    u_ic_t = torch.tensor(u_ic, dtype=torch.float32, device=device).unsqueeze(1)
    v_ic_c = B / A

    for ep in range(epochs):
        R_u, R_v = brusselator_pde_residual(model, x_int, t_int, gamma)
        lpde = torch.mean(R_u**2) + torch.mean(R_v**2)
        up, vp = model(x_ic, t_ic)
        lic = torch.mean((up - u_ic_t)**2) + torch.mean((vp - v_ic_c)**2)
        ub, vb = model(x_bc, t_bc)
        uxb = torch.autograd.grad(ub, x_bc, torch.ones_like(ub), create_graph=True, retain_graph=True)[0]
        vxb = torch.autograd.grad(vb, x_bc, torch.ones_like(vb), create_graph=True, retain_graph=True)[0]
        lbc = torch.mean(uxb**2) + torch.mean(vxb**2)
        loss = lpde + 10.0 * lic + 10.0 * lbc
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()
    return lpde.item()


def predict_final(model):
    model.eval()
    with torch.no_grad():
        x = torch.linspace(0, L, 256, device=device).unsqueeze(1)
        t = torch.full((256, 1), T_TRAIN, device=device)
        u, _ = model(x, t)
    return u.squeeze().cpu().numpy()


# ============ Main ============
def run_one_gamma(gamma):
    print("\n" + "=" * 72)
    print(f"Brusselator specificity positive case: gamma = {gamma}")
    print("=" * 72)

    # dispersion
    n_fast, lam = fastest_admissible_mode(gamma)
    target = n_fast * np.pi
    delta = np.pi / 2
    band = [target - delta, target + delta]
    print(f"[dispersion] fastest admissible mode = {n_fast}*pi = {target:.3f}")
    print(f"        growth rate Re(lambda+) per mode: " + "  ".join(f"n{n+1}={lam[n]:.1f}" for n in range(6)))
    print(f"[monitor] target band = [{band[0]:.2f}, {band[1]:.2f}]  (delta=pi/2)")

    # FDM
    x, u_fdm, v_fdm = brusselator_fdm(gamma)
    kd_fdm_dct, n_fdm = k_dom_dct(u_fdm)
    kd_fdm_fft = k_dom_fft(u_fdm)
    print(f"[FDM]  k_dom(DCT) = {kd_fdm_dct:.3f} (n={n_fdm})   k_dom(FFT) = {kd_fdm_fft:.3f}   "
          f"u range=[{u_fdm.min():.2f},{u_fdm.max():.2f}]")

    # PINN
    kd_dct_list, kd_fft_list, pde_list = [], [], []
    for seed in range(N_SEEDS):
        torch.manual_seed(seed); np.random.seed(seed)
        pts = generate_fixed_points(L, T_TRAIN, 8000, 500, 400, device)
        model = PINN(L=L).to(device)
        t0 = time.time()
        pde = train_pinn(model, pts, gamma)
        u_final = predict_final(model)
        kd_d = k_dom_dct(u_final)[0]
        kd_f = k_dom_fft(u_final)
        alarm = not (band[0] <= kd_d <= band[1])
        kd_dct_list.append(kd_d); kd_fft_list.append(kd_f); pde_list.append(pde)
        print(f"  seed{seed}: k_dom(DCT)={kd_d:.3f}  k_dom(FFT)={kd_f:.3f}  "
              f"PDE={pde:.3e}  → {'alarm' if alarm else 'silent (recovered target)'}  ({time.time()-t0:.0f}s)")

    kd_dct = np.array(kd_dct_list); kd_fft = np.array(kd_fft_list)
    n_silent = int(np.sum((band[0] <= kd_dct) & (kd_dct <= band[1])))
    print(f"[PINN] k_dom(DCT) = {kd_dct.mean():.3f} ± {kd_dct.std():.3f}  "
          f"({n_silent}/{N_SEEDS} inside the target band = monitor silent)")
    return dict(gamma=gamma, n_fast=n_fast, target=target, band=np.array(band),
                kd_fdm_dct=kd_fdm_dct, n_fdm=n_fdm, kd_fdm_fft=kd_fdm_fft,
                u_fdm=u_fdm, kd_dct=kd_dct, kd_fft=kd_fft, pde=np.array(pde_list))


def main():
    print(f"Device: {device}")
    results = {}
    for g in GAMMA_LIST:
        results[f"gamma{int(g)}"] = run_one_gamma(g)
    np.savez("results/revision_brusselator_positive.npz", **results)
    print("\nSaved results/revision_brusselator_positive.npz")
    print("\n=== Verdict ===")
    for key, r in results.items():
        target = r["target"]; band = r["band"]
        n_silent = int(np.sum((band[0] <= r["kd_dct"]) & (r["kd_dct"] <= band[1])))
        print(f"  {key}: target={r['n_fast']}*pi, PINN {n_silent}/{N_SEEDS} reached target → "
              f"{'specificity positive case holds' if n_silent >= 4 else 'check individual seeds (may collapse wrong / near-uniform)'}")


if __name__ == "__main__":
    main()
