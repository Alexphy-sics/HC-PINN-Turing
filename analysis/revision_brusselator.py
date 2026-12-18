"""
revision_brusselator.py — independent Brusselator validation

Validates the PINN spectral collapse and monitor detection on the Brusselator model,
as an independent case beyond Schnakenberg.

Brusselator equations (with the domain-scale parameter gamma, in parallel with Schnakenberg):
    du/dt = D_u nabla^2 u + gamma[a - (b+1)u + u^2 v]
    dv/dt = D_v nabla^2 v + gamma[b u - u^2 v]
Uniform steady state u* = a, v* = b/a.

Chosen parameters a=1, b=1.95, D_u=1, D_v=40, gamma=500 -> continuous k* ~= 9.54, nearest
discrete mode 3*pi ~= 9.42 (differs from Schnakenberg gamma=900 with k* ~= 12.62/4*pi, so
this is an independent validation).

Pipeline: dispersion relation -> FDM reference -> PINN training (5 seeds) -> monitor alarm decision.

Run (requires PyTorch): python analysis/revision_brusselator.py
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from models.pinn import PINN
from train import generate_fixed_points

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Brusselator parameters ----
A, B, DU, DV, GAMMA = 1.0, 1.95, 1.0, 40.0, 500.0
L = 1.0
T_TRAIN = 5.0


# ============ 1. Dispersion relation ============
def brusselator_dispersion(k):
    lam = np.zeros(len(k))
    for i, ki in enumerate(k):
        M = np.array([[-DU*ki**2 + GAMMA*(B-1), GAMMA*A**2],
                      [-GAMMA*B, -DV*ki**2 - GAMMA*A**2]])
        lam[i] = np.linalg.eigvals(M).real.max()
    return lam


def brusselator_pde_residual(model, x, t):
    u, v = model(x, t)
    u_t = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    v_t = torch.autograd.grad(v, t, torch.ones_like(v), create_graph=True, retain_graph=True)[0]
    u_x = torch.autograd.grad(u, x, torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, torch.ones_like(u), create_graph=True, retain_graph=True)[0]
    v_x = torch.autograd.grad(v, x, torch.ones_like(v), create_graph=True, retain_graph=True)[0]
    v_xx = torch.autograd.grad(v_x, x, torch.ones_like(v), create_graph=True, retain_graph=True)[0]
    R_u = u_t - DU*u_xx - GAMMA*(A - (B+1)*u + u**2*v)
    R_v = v_t - DV*v_xx - GAMMA*(B*u - u**2*v)
    return R_u, R_v


# ============ 2. FDM reference ============
def brusselator_fdm(Nx=256, T=10.0, dt=0.0005):
    dx = L / (Nx - 1)
    x = np.linspace(0, L, Nx)
    Lap = (np.diag(-2*np.ones(Nx)) + np.diag(np.ones(Nx-1), 1) + np.diag(np.ones(Nx-1), -1)) / dx**2
    Lap[0, 0] = -2/dx**2; Lap[0, 1] = 2/dx**2
    Lap[-1, -1] = -2/dx**2; Lap[-1, -2] = 2/dx**2
    I = np.eye(Nx)
    A_u_lhs = I - 0.5*DU*dt*Lap; A_u_rhs = I + 0.5*DU*dt*Lap
    A_v_lhs = I - 0.5*DV*dt*Lap; A_v_rhs = I + 0.5*DV*dt*Lap
    A_u_inv = np.linalg.inv(A_u_lhs); A_v_inv = np.linalg.inv(A_v_lhs)

    u = A + 0.05*(np.random.RandomState(42).rand(Nx) - 0.5)   # steady state + noise
    v = B/A + 0.05*(np.random.RandomState(43).rand(Nx) - 0.5)
    Nt = int(T/dt)
    for n in range(Nt):
        ru = GAMMA*(A - (B+1)*u + u**2*v)
        rv = GAMMA*(B*u - u**2*v)
        u = A_u_inv @ (A_u_rhs @ u + dt*ru)
        v = A_v_inv @ (A_v_rhs @ v + dt*rv)
        u = np.maximum(u, 0); v = np.maximum(v, 0)
    return x, u, v


def k_dom_of(u):
    u = u - u.mean()
    amp = np.abs(np.fft.fft(u * np.hanning(len(u))))
    kv = 2*np.pi*np.fft.fftfreq(len(u), L/len(u))
    pos = kv > 0
    return kv[pos][np.argmax(amp[pos])]


# ============ 3. PINN training ============
def train_pinn(model, pts, epochs=12000, lr=5e-4):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    x_int, t_int = pts["x_int"], pts["t_int"]
    x_ic, t_ic = pts["x_ic"], pts["t_ic"]
    x_bc, t_bc = pts["x_bc"], pts["t_bc"]

    # IC target: steady state + noise (same as FDM)
    rng = np.random.RandomState(42)
    u_ic = A + 0.05*(rng.rand(500) - 0.5)
    u_ic_t = torch.tensor(u_ic, dtype=torch.float32, device=device).unsqueeze(1)
    v_ic_c = B/A

    for ep in range(epochs):
        R_u, R_v = brusselator_pde_residual(model, x_int, t_int)
        lpde = torch.mean(R_u**2) + torch.mean(R_v**2)
        up, vp = model(x_ic, t_ic)
        lic = torch.mean((up - u_ic_t)**2) + torch.mean((vp - v_ic_c)**2)
        ub, vb = model(x_bc, t_bc)
        uxb = torch.autograd.grad(ub, x_bc, torch.ones_like(ub), create_graph=True, retain_graph=True)[0]
        vxb = torch.autograd.grad(vb, x_bc, torch.ones_like(vb), create_graph=True, retain_graph=True)[0]
        lbc = torch.mean(uxb**2) + torch.mean(vxb**2)
        loss = lpde + 10.0*lic + 10.0*lbc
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
def main():
    print(f"Device: {device}\n")
    k = np.linspace(0, 30, 30001)
    lam = brusselator_dispersion(k)
    kstar = k[np.argmax(lam)]
    pos = lam > 1e-8
    print("=" * 72)
    print("1. Brusselator dispersion relation (a=1, b=1.95, Du=1, Dv=40, gamma=500)")
    print("=" * 72)
    print(f"  Continuous k* = {kstar:.3f}, nearest discrete mode {round(kstar/np.pi)}*pi = {round(kstar/np.pi)*np.pi:.3f}")
    print(f"  Unstable band = [{k[pos][0]:.2f}, {k[pos][-1]:.2f}]")

    print("\n" + "=" * 72)
    print("2. FDM reference")
    print("=" * 72)
    x, u_fdm, v_fdm = brusselator_fdm()
    kd_fdm = k_dom_of(u_fdm)
    print(f"  FDM k_dom = {kd_fdm:.3f} (should be ~= 3*pi = 9.42, verifying FDM recovers the target mode)")
    print(f"  u range = [{u_fdm.min():.3f}, {u_fdm.max():.3f}]")

    print("\n" + "=" * 72)
    print("3. PINN training (soft constraint, 5 seeds)")
    print("=" * 72)
    k_doms = []
    for seed in range(5):
        torch.manual_seed(seed); np.random.seed(seed)
        pts = generate_fixed_points(L, T_TRAIN, 8000, 500, 400, device)
        model = PINN(L=L).to(device)
        t0 = time.time()
        pde = train_pinn(model, pts)
        u_final = predict_final(model)
        kd = k_dom_of(u_final)
        k_doms.append(kd)
        print(f"  seed{seed}: k_dom={kd:.3f}, final PDE loss={pde:.3e}  ({time.time()-t0:.0f}s)")

    print(f"\n  PINN k_dom across seeds = {np.mean(k_doms):.3f} ± {np.std(k_doms):.3f}")

    print("\n" + "=" * 72)
    print("4. Monitor alarm decision (target 3*pi=9.42, delta=pi/2=1.57)")
    print("=" * 72)
    target = 3*np.pi; delta = np.pi/2
    band = [target - delta, target + delta]
    print(f"  Target band = [{band[0]:.2f}, {band[1]:.2f}]")
    for i, kd in enumerate(k_doms):
        alarm = not (band[0] <= kd <= band[1])
        print(f"  seed{i}: k_dom={kd:.3f} → {'alarm (collapse)' if alarm else 'no alarm (recovery)'}")
    n_alarm = sum(1 for kd in k_doms if not (band[0] <= kd <= band[1]))
    print(f"\n  Monitor detects {n_alarm}/5 collapse → independent validation {'holds' if n_alarm >= 4 else 'needs checking'}")

    np.savez("results/revision_brusselator.npz",
             kstar=kstar, kd_fdm=kd_fdm, k_doms=np.array(k_doms), allow_pickle=True)
    print("\nSaved results/revision_brusselator.npz")


if __name__ == "__main__":
    main()
