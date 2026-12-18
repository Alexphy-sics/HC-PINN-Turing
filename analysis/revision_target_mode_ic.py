"""
revision_target_mode_ic.py — target-mode-enhanced initial condition experiment

Adds a cosine enhancement of the target mode 4*pi = cos(4*pi*x) on top of the standard
white-noise initial condition, testing:
  1. whether the FDM reference still recovers 4*pi (expected yes)
  2. whether the PINN recovers 4*pi once the target mode is enhanced (or still collapses to 2*pi)

IC: u0(x) = u* + 0.05*(xi-0.5) + A*cos(4*pi*x), A in {0.025, 0.05}
(cos(4*pi*x) satisfies the Neumann boundary and matches the admissible eigenfunctions; v stays white noise)

Run (requires PyTorch):
    python analysis/revision_target_mode_ic.py
Output is saved to results/revision_target_mode_ic.npz
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from models.pinn import PINN
from physics.schnakenberg import get_parameter_sets, steady_state
from train import generate_fixed_points, pde_residual

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

a, b, d_u, d_v = 0.1, 0.9, 1.0, 40.0
L = 1.0
GAMMA = 900.0
T_train = 5.0
Nx = 256
N_int, N_ic, N_bc = 8000, 500, 400


def steady():
    return steady_state(a, b)


def enhanced_ic(A):
    """u: white noise + A*cos(4*pi*x) enhancement; v: white noise. Returns (u0, v0)."""
    u_s, v_s = steady()
    x = np.linspace(0, L, Nx)
    u0 = u_s + 0.05 * (np.random.RandomState(42).rand(Nx) - 0.5) + A * np.cos(4 * np.pi * x)
    v0 = v_s + 0.05 * (np.random.RandomState(43).rand(Nx) - 0.5)
    return u0, v0


def k_dom_of(u):
    u = u - u.mean()
    amp = np.abs(np.fft.fft(u * np.hanning(len(u))))
    kv = 2 * np.pi * np.fft.fftfreq(len(u), L / len(u))
    pos = kv > 0
    return kv[pos][np.argmax(amp[pos])]


def schnakenberg_fdm(u0, v0, T=30.0, dt=0.0005):
    """Semi-implicit Crank-Nicolson (same as fdm_solver.py) with the given IC. Returns (u_final, v_final)."""
    dx = L / (len(u0) - 1)
    Lap = (np.diag(-2 * np.ones(len(u0))) + np.diag(np.ones(len(u0) - 1), 1)
           + np.diag(np.ones(len(u0) - 1), -1)) / dx ** 2
    Lap[0, 0] = -2 / dx ** 2; Lap[0, 1] = 2 / dx ** 2
    Lap[-1, -1] = -2 / dx ** 2; Lap[-1, -2] = 2 / dx ** 2
    I = np.eye(len(u0))
    Au_lhs = I - 0.5 * d_u * dt * Lap; Au_rhs = I + 0.5 * d_u * dt * Lap
    Av_lhs = I - 0.5 * d_v * dt * Lap; Av_rhs = I + 0.5 * d_v * dt * Lap
    Au_inv = np.linalg.inv(Au_lhs); Av_inv = np.linalg.inv(Av_lhs)
    u, v = u0.copy(), v0.copy()
    Nt = int(T / dt)
    for _ in range(Nt):
        r_u = GAMMA * (a - u + u ** 2 * v)
        r_v = GAMMA * (b - u ** 2 * v)
        u = np.maximum(Au_inv @ (Au_rhs @ u + dt * r_u), 0)
        v = np.maximum(Av_inv @ (Av_rhs @ v + dt * r_v), 0)
    return u, v


def train_pinn(u0, seed):
    """Train the PINN with the enhanced IC (same protocol as train.py: 12000 Adam + cosine)."""
    torch.manual_seed(seed); np.random.seed(seed)
    pts = generate_fixed_points(L, T_train, N_int, N_ic, N_bc, device)
    x_ic, t_ic = pts["x_ic"], pts["t_ic"]
    # enhanced IC target (interpolated onto the x_ic collocation points)
    x_ic_np = x_ic.cpu().detach().numpy().flatten()
    x_grid = np.linspace(0, L, Nx)
    u_ic_t = torch.tensor(np.interp(x_ic_np, x_grid, u0), dtype=torch.float32, device=device).unsqueeze(1)
    _, v_s = steady()
    v_ic_c = v_s

    model = PINN(L=L).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12000, eta_min=1e-5)
    for ep in range(12000):
        R_u, R_v = pde_residual(model, pts["x_int"], pts["t_int"], a, b, d_u, d_v, GAMMA)
        lpde = torch.mean(R_u ** 2) + torch.mean(R_v ** 2)
        up, vp = model(x_ic, t_ic)
        lic = torch.mean((up - u_ic_t) ** 2) + torch.mean((vp - v_ic_c) ** 2)
        ub, vb = model(pts["x_bc"], pts["t_bc"])
        uxb = torch.autograd.grad(ub, pts["x_bc"], torch.ones_like(ub), create_graph=True, retain_graph=True)[0]
        vxb = torch.autograd.grad(vb, pts["x_bc"], torch.ones_like(vb), create_graph=True, retain_graph=True)[0]
        lbc = torch.mean(uxb ** 2) + torch.mean(vxb ** 2)
        loss = lpde + 10.0 * lic + 10.0 * lbc
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step()
        # progress: snapshot k_dom every 2000 epochs to see the trend (collapse to 2*pi or move toward 4*pi)
        if ep % 2000 == 0 or ep == 11999:
            with torch.no_grad():
                x_e = torch.linspace(0, L, Nx, device=device).unsqueeze(1)
                t_e = torch.full((Nx, 1), T_train, device=device)
                u_snap, _ = model(x_e, t_e)
                k_snap = k_dom_of(u_snap.squeeze().cpu().numpy())
            print(f"    [seed{seed}] epoch {ep:5d}: k_dom={k_snap:.2f}, PDE loss={lpde.item():.2e}", flush=True)
    # final-time k_dom
    model.eval()
    with torch.no_grad():
        x_e = torch.linspace(0, L, Nx, device=device).unsqueeze(1)
        t_e = torch.full((Nx, 1), T_train, device=device)
        u_out, _ = model(x_e, t_e)
    return k_dom_of(u_out.squeeze().cpu().numpy()), lpde.item()


def main():
    print(f"Device: {device}\n")
    u_s, v_s = steady()
    print(f"Steady state u*={u_s:.3f}, v*={v_s:.3f}, gamma={GAMMA}, target mode 4*pi={4*np.pi:.4f}\n")

    results = {}
    for A in [0.025, 0.05]:
        print("=" * 72)
        print(f"Enhancement amplitude A = {A} (white-noise perturbation +/-0.025, enhancement +/-{A})")
        print("=" * 72)
        u0, v0 = enhanced_ic(A)
        # k_dom of the IC (verify the enhancement took effect)
        k_ic = k_dom_of(u0 - u_s)
        print(f"  enhanced IC k_dom = {k_ic:.4f} (should ~= 4*pi = 12.57, confirming the target mode was enhanced)")

        # FDM reference
        t0 = time.time()
        u_fdm, _ = schnakenberg_fdm(u0, v0)
        k_fdm = k_dom_of(u_fdm)
        print(f"  FDM reference k_dom = {k_fdm:.4f} (should ~= 4*pi)  [{time.time()-t0:.0f}s]")

        # PINN 5 seeds
        k_pinns = []
        for seed in range(5):
            t0 = time.time()
            kd, pde = train_pinn(u0, seed)
            k_pinns.append(kd)
            print(f"  PINN seed{seed}: k_dom={kd:.4f}, final PDE loss={pde:.2e}  [{time.time()-t0:.0f}s]")
        print(f"  PINN across seeds: {np.mean(k_pinns):.4f} ± {np.std(k_pinns):.4f}")
        results[f"A{A}"] = dict(k_ic=k_ic, k_fdm=k_fdm, k_pinns=np.array(k_pinns))

    print("\n" + "=" * 72)
    print("Comparison (standard white-noise IC known: FDM->4*pi, PINN->2*pi under FFT, i.e. pi under DCT-II, 5/5)")
    print("=" * 72)
    for A in [0.025, 0.05]:
        r = results[f"A{A}"]
        n_rec = int(np.sum(np.isclose(r["k_pinns"], 4 * np.pi, atol=0.1)))
        print(f"  A={A}: FDM={r['k_fdm']:.2f}, PINN seeds={[round(k,2) for k in r['k_pinns']]}, seeds recovering 4*pi={n_rec}/5")

    np.savez("results/revision_target_mode_ic.npz",
             A_values=[0.025, 0.05],
             k_ic=[results[f"A{A}"]["k_ic"] for A in [0.025, 0.05]],
             k_fdm=[results[f"A{A}"]["k_fdm"] for A in [0.025, 0.05]],
             k_pinns=[results[f"A{A}"]["k_pinns"] for A in [0.025, 0.05]],
             allow_pickle=True)
    print("\nSaved results/revision_target_mode_ic.npz")


if __name__ == "__main__":
    main()
