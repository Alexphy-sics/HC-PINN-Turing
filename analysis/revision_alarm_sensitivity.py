"""
revision_alarm_sensitivity.py — alarm-rule sensitivity analysis

Checks the robustness of the monitor alarm rule to the snapshot interval, the band
half-width delta, and the persistence duration, and tests whether a successful run
also briefly leaves the band early on.

Approach: train a mid-k PINN (collapse case) plus one successful FF-PINN sigma=12.5
seed (recovery case), record the full k_dom drift timeline (snapshot=100), then rerun
the monitor logic offline for the sensitivity scan.

Run (requires PyTorch): python analysis/revision_alarm_sensitivity.py
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from models.pinn import PINN, FFPINN
from physics.schnakenberg import get_parameter_sets, turing_analysis
from train import generate_fixed_points, pde_residual

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

a, b, d_u, d_v = 0.1, 0.9, 1.0, 40.0
L, T_train = 1.0, 5.0


def k_dom_at(model):
    model.eval()
    with torch.no_grad():
        x = torch.linspace(0, L, 256, device=device).unsqueeze(1)
        t = torch.full((256, 1), T_train, device=device)
        u, _ = model(x, t)
    u = u.squeeze().cpu().numpy()
    amp = np.abs(np.fft.fft((u - u.mean()) * np.hanning(256)))
    kv = 2*np.pi*np.fft.fftfreq(256, L/256)
    pos = kv > 0
    return kv[pos][np.argmax(amp[pos])]


def train_record(model, pts, epochs=12000, snapshot=100):
    """Train and record the k_dom timeline at each snapshot."""
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    x_int, t_int = pts["x_int"], pts["t_int"]
    x_ic, t_ic = pts["x_ic"], pts["t_ic"]
    x_bc, t_bc = pts["x_bc"], pts["t_bc"]

    fdm = np.load("results/fdm/fdm_mid_k.npz")
    u_ic_full = fdm["u_history"][0]
    x_fdm = np.linspace(0, L, 256)
    u_ic_t = torch.tensor(np.interp(x_ic.cpu().detach().numpy().flatten(), x_fdm, u_ic_full),
                          dtype=torch.float32, device=device).unsqueeze(1)
    v_ic_c = b/(a+b)**2

    timeline = []   # (epoch, k_dom)
    for ep in range(epochs):
        R_u, R_v = pde_residual(model, x_int, t_int, a, b, d_u, d_v, 900.0)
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
        if ep % snapshot == 0:
            timeline.append((ep, k_dom_at(model)))
    return timeline


def alarm_epoch(timeline, target, delta, snap, persist):
    """Return the alarm epoch for the given timeline and parameters (None if no alarm)."""
    out = 0
    for ep, kd in timeline:
        if not (target - delta <= kd <= target + delta):
            out += 1
        else:
            out = 0
        if out * snap >= persist:
            return ep
    return None


def main():
    print(f"Device: {device}\n")
    kstar = turing_analysis(a, b, d_u, d_v, 900.0, L)["k_most_unstable"]
    target = 4*np.pi   # 12.566, discrete target mode
    print(f"Target k* = {kstar:.3f}, discrete target 4*pi = {target:.3f}\n")

    # ---- 1. Collapse case: PINN mid-k (seed 0) ----
    print("Training PINN mid-k (collapse case, seed 0)...")
    torch.manual_seed(0); np.random.seed(0)
    pts = generate_fixed_points(L, T_train, 8000, 500, 400, device)
    model_pinn = PINN(L=L).to(device)
    tl_pinn = train_record(model_pinn, pts, snapshot=100)
    print(f"  drift timeline: {[(e, round(k,2)) for e,k in tl_pinn[:5]]} ... "
          f"{[(e, round(k,2)) for e,k in tl_pinn[-3:]]}")

    # ---- 2. Success case: FF-PINN sigma=12.5 (seed 0, recovers 12.57) ----
    print("\nTraining FF-PINN sigma=12.5 (success case, seed 0, should recover 12.57)...")
    torch.manual_seed(0); np.random.seed(0)
    pts = generate_fixed_points(L, T_train, 8000, 500, 400, device)
    model_ff = FFPINN(L=L, n_fourier=64, sigma=12.5).to(device)
    tl_ff = train_record(model_ff, pts, snapshot=100)
    print(f"  drift timeline: {[(e, round(k,2)) for e,k in tl_ff[:5]]} ... "
          f"{[(e, round(k,2)) for e,k in tl_ff[-3:]]}")

    # ---- 3. Sensitivity analysis ----
    print("\n" + "=" * 72)
    print("Sensitivity analysis: alarm-epoch robustness to (snapshot, delta, persistence)")
    print("=" * 72)
    print(f"{'case':<10s}{'snap':>6s}{'delta':>8s}{'persist':>8s}{'alarm epoch':>12s}")
    print("-" * 72)
    for snap in [100, 200, 500]:
        for delta in [np.pi/2, np.pi, 2*np.pi]:
            for persist in [1000, 2000, 4000]:
                ae = alarm_epoch(tl_pinn, target, delta, snap, persist)
                print(f"{'collapse':<10s}{snap:>6d}{delta:>8.2f}{persist:>8d}{str(ae):>12s}")

    print("\n--- Success case (FF-PINN sigma=12.5 recovery): does it leave the band early? ---")
    for snap in [100, 200, 500]:
        for delta in [np.pi/2, np.pi]:
            ae = alarm_epoch(tl_ff, target, delta, snap, 2000)
            print(f"  snap={snap}, delta={delta:.2f}: alarm epoch={ae}")

    np.savez("results/revision_alarm_sensitivity.npz",
             tl_pinn=np.array(tl_pinn), tl_ff=np.array(tl_ff), allow_pickle=True)
    print("\nSaved results/revision_alarm_sensitivity.npz")


if __name__ == "__main__":
    main()
