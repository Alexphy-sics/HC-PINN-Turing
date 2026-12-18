"""
revision_drift_dct.py — sigma=12.5 drift timeline (DCT convention)

Earlier analyses noted that successful sigma=12.5 runs briefly leave the target band
around epoch 3200, which a 2000-epoch persistence window would flag as a false alarm.
Under the DCT convention only one seed (seed3) actually reaches 4*pi, while two seeds
that were "successful" under the FFT convention are 2*pi/5*pi under DCT. This script
reruns the 5 sigma=12.5 seeds, extracting k_dom with DCT-II every 500 epochs, and
reports each seed's drift timeline to (a) confirm that collapsing seeds stay locked
out of band from epoch 0, and (b) record how long successful seeds leave the band early.

Training matches multi_seed exactly (FFPINN n_fourier=64, sigma=12.5, Adam lr=5e-4,
cosine 12000 epochs, PDE+10IC+10BC, torch.manual_seed(seed)).

Run (requires PyTorch): python analysis/revision_drift_dct.py
Results are saved to results/revision_drift_dct.npz
Expected time: ~30-50 min on GPU (5 seeds x 12000 epochs); longer on CPU.
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from models.pinn import FFPINN
from physics.schnakenberg import get_parameter_sets
from train import generate_fixed_points

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============ DCT-II and k_dom ============
def dct2(u):
    u = np.asarray(u, dtype=float)
    N = len(u)
    n = np.arange(N)
    k = np.arange(N)
    return 2.0 * np.sum(u[:, None] * np.cos(np.pi * k[None, :] * (2 * n[:, None] + 1) / (2.0 * N)), axis=0)


def k_dom_dct(u, L=1.0):
    X = np.abs(dct2(u))
    kv = np.pi * np.arange(len(u)) / L
    return kv[1:][np.argmax(X[1:])]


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
    print(f"Device: {device}")
    p = get_parameter_sets()["mid_k"]  # gamma=900
    a, b, d_u, d_v, gamma = p["a"], p["b"], p["d_u"], p["d_v"], p["gamma"]
    L = p["L"]
    T_train = 5.0
    EPOCHS = 12000
    SNAPSHOT = 500

    target = 4 * np.pi
    delta = np.pi / 2
    band = [target - delta, target + delta]
    print(f"Target 4*pi={target:.3f}, band [{band[0]:.2f}, {band[1]:.2f}], delta={delta:.3f}")

    Nx = 256
    x_eval = torch.linspace(0, L, Nx, device=device).unsqueeze(1)
    t_eval = torch.full((Nx, 1), T_train, device=device)

    # IC target (same as train_ff.py, interpolated from the FDM initial field)
    fd = np.load("results/fdm/fdm_mid_k.npz")
    u_ic_full = fd["u_history"][0]
    x_fdm_grid = np.linspace(0, L, p["Nx"])
    v_ic_const = b / (a + b) ** 2

    all_drift = {}

    for seed in range(5):
        print(f"  [seed{seed}] starting training (12000 epochs)...", flush=True)
        torch.manual_seed(seed)
        np.random.seed(seed)
        pts = generate_fixed_points(L, T_train, 8000, 500, 400, device)
        model = FFPINN(L=L, n_fourier=64, sigma=12.5).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=5e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)

        x_ic, t_ic = pts["x_ic"], pts["t_ic"]
        u_ic_target = torch.tensor(
            np.interp(x_ic.cpu().detach().numpy().flatten(), x_fdm_grid, u_ic_full),
            dtype=torch.float32, device=device).unsqueeze(1)

        drift = []
        t0 = time.time()
        for ep in range(EPOCHS):
            R_u, R_v = pde_residual(model, pts["x_int"], pts["t_int"], a, b, d_u, d_v, gamma)
            lpde = torch.mean(R_u ** 2) + torch.mean(R_v ** 2)
            up, vp = model(x_ic, t_ic)
            lic = torch.mean((up - u_ic_target) ** 2) + torch.mean((vp - v_ic_const) ** 2)
            ub, vb = model(pts["x_bc"], pts["t_bc"])
            uxb = torch.autograd.grad(ub, pts["x_bc"], torch.ones_like(ub), create_graph=True, retain_graph=True)[0]
            vxb = torch.autograd.grad(vb, pts["x_bc"], torch.ones_like(vb), create_graph=True, retain_graph=True)[0]
            lbc = torch.mean(uxb ** 2) + torch.mean(vxb ** 2)
            loss = lpde + 10.0 * lic + 10.0 * lbc
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step()

            if ep % SNAPSHOT == 0:
                model.eval()
                with torch.no_grad():
                    u, _ = model(x_eval, t_eval)
                model.train()
                kd = k_dom_dct(u.squeeze().cpu().numpy(), L)
                drift.append([ep, kd])
                print(f"    epoch {ep}/{EPOCHS}, PDE loss={lpde.item():.3e}, k_dom={kd:.3f}, [{time.time()-t0:.0f}s]", flush=True)

        drift = np.array(drift)
        all_drift[f"seed{seed}"] = drift
        kd_final = drift[-1, 1]
        out = (drift[:, 1] < band[0]) | (drift[:, 1] > band[1])
        # consecutive out-of-band duration (counted from epoch 0)
        run = 0
        for o in out:
            if o:
                run += SNAPSHOT
            else:
                break
        in_band_final = band[0] <= kd_final <= band[1]
        print(f"  seed{seed}: final k_dom(DCT)={kd_final:.3f} ({'in band = success' if in_band_final else 'out of band = failure'}), "
              f"consecutive out-of-band from epoch 0 ~= {run} epochs, out-of-band snapshots={int(out.sum())}/{len(out)}, [{time.time()-t0:.0f}s]")
        np.savez("results/revision_drift_dct.npz", **all_drift)
        print(f"    [incrementally saved seed{seed}; safe to interrupt]", flush=True)

    print("\nAll 5 seeds complete; results in results/revision_drift_dct.npz")
    print("Collapsing seeds stay out of band from epoch 0 to the end (flat); for a successful seed")
    print("  that leaves the band early, record the epoch at which it re-enters the band.")


if __name__ == "__main__":
    main()
