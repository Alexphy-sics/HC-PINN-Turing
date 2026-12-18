"""
revision_loss_breakdown.py — per-term loss (PDE/IC/BC) report

Loads the multi_seed checkpoints and re-evaluates the PDE residual, IC loss, and BC
loss at the training collocation points, reporting the multi-seed mean +/- std. Data
source: multi_seed/*.pt.

Run (requires PyTorch): python analysis/revision_loss_breakdown.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from models.pinn import PINN, HCPINN, FFPINN
from physics.schnakenberg import get_parameter_sets
from train import generate_fixed_points, pde_residual

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

a, b = 0.1, 0.9
d_u, d_v = 1.0, 40.0
L = 1.0
T_train = 5.0
N_int, N_ic, N_bc = 8000, 500, 400   # matches multi_seed.py


def eval_losses(model, model_type, p, pts, label):
    """Evaluate the final per-term losses at the training collocation points (parameters not back-propagated)."""
    for param in model.parameters():
        param.requires_grad = False

    gamma = p["gamma"]
    x_int, t_int = pts["x_int"], pts["t_int"]
    x_ic, t_ic = pts["x_ic"], pts["t_ic"]
    x_bc, t_bc = pts["x_bc"], pts["t_bc"]

    # PDE residual
    R_u, R_v = pde_residual(model, x_int, t_int, a, b, d_u, d_v, gamma)
    loss_pde = (torch.mean(R_u ** 2) + torch.mean(R_v ** 2)).item()

    # IC target (FDM t=0 initial condition, same as training)
    ic_path = f"results/fdm/fdm_{label}.npz"
    fdm = np.load(ic_path)
    u_ic_full = fdm["u_history"][0]
    x_fdm_grid = np.linspace(0, L, p["Nx"])
    u_ic_target = torch.tensor(
        np.interp(x_ic.cpu().detach().numpy().flatten(), x_fdm_grid, u_ic_full),
        dtype=torch.float32, device=device).unsqueeze(1)
    v_ic_const = b / (a + b) ** 2

    u_pred_ic, v_pred_ic = model(x_ic, t_ic)
    loss_ic = (torch.mean((u_pred_ic - u_ic_target) ** 2)
               + torch.mean((v_pred_ic - v_ic_const) ** 2)).item()

    # BC loss (hard-constrained HC-PINN has no such term)
    if model_type == "pinn":
        u_pred_bc, v_pred_bc = model(x_bc, t_bc)
        u_x_bc = torch.autograd.grad(u_pred_bc, x_bc, torch.ones_like(u_pred_bc),
                                     create_graph=True, retain_graph=True)[0]
        v_x_bc = torch.autograd.grad(v_pred_bc, x_bc, torch.ones_like(v_pred_bc),
                                     create_graph=True, retain_graph=True)[0]
        loss_bc = (torch.mean(u_x_bc ** 2) + torch.mean(v_x_bc ** 2)).item()
    else:
        loss_bc = 0.0

    return loss_pde, loss_ic, loss_bc


def main():
    print(f"Device: {device}\n")
    p_sets = get_parameter_sets()

    configs = [
        ("PINN_220",     PINN,   "pinn",  "low_k", None),
        ("PINN_900",     PINN,   "pinn",  "mid_k", None),
        ("HCPINN_220",   HCPINN, "hcpinn","low_k", None),
        ("HCPINN_900",   HCPINN, "hcpinn","mid_k", None),
        ("FFPINN_s5",    FFPINN, "pinn",  "mid_k", 5.0),
        ("FFPINN_s12.5", FFPINN, "pinn",  "mid_k", 12.5),
        ("FFPINN_s25",   FFPINN, "pinn",  "mid_k", 25.0),
    ]

    print("=" * 78)
    print("Per-term loss (PDE / IC / BC), re-evaluated on multi_seed checkpoints, 5 seeds")
    print("=" * 78)
    print(f"{'config':<16s}{'PDE':>12s}{'IC':>12s}{'BC':>12s}")

    for name, cls, mtype, label, sigma in configs:
        p = p_sets[label]
        pts = generate_fixed_points(L, T_train, N_int, N_ic, N_bc, device)
        pdes, ics, bcs = [], [], []
        for seed in range(5):
            ckpt = f"results/multi_seed/{name}_s{seed}.pt"
            model = cls(L=L) if sigma is None else cls(L=L, n_fourier=64, sigma=sigma)
            model = model.to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device))
            model.eval()
            lp, li, lb = eval_losses(model, mtype, p, pts, label)
            pdes.append(lp); ics.append(li); bcs.append(lb)
        print(f"{name:<16s}"
              f"{np.mean(pdes):>11.3e}±{np.std(pdes):.1e}"
              f"{np.mean(ics):>11.3e}±{np.std(ics):.1e}"
              f"{np.mean(bcs):>11.3e}±{np.std(bcs):.1e}")

    print("\nNote: HC-PINN BC loss is always 0 (hard constraint has no boundary-loss term).")
    print("      FF-PINN BC is computed as a soft constraint (same as PINN).")


if __name__ == "__main__":
    main()
