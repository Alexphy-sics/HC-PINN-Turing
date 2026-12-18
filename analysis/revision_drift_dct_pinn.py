"""
revision_drift_dct_pinn.py — Fig 12 PINN_900 drift timeline (DCT convention)

The original Fig 12 drift used the FFT convention; when PINN_900 collapses, k_dom
locks onto 2*pi (6.28). Under DCT-II it collapses to the lowest Neumann mode pi. This
script retrains one PINN_900 seed, extracting k_dom with DCT-II every 500 epochs, and
outputs the drift timeline + loss curve + DCT snapshot at epoch 1500 to redraw Fig 12
(3 panels).

Training matches experiments/spectral_evolution.py exactly:
  PINN, Adam lr=5e-4, cosine 12000 epochs, clip_grad_norm 1.0,
  loss = PDE + 10*IC + 10*BC, fixed collocation points (8000/500/400), IC from the FDM initial field.

Run (requires PyTorch): python analysis/revision_drift_dct_pinn.py
Expected: ~5-10 min on GPU (one seed x 12000 epochs).
Output:
  results/revision_drift_dct_pinn.npz   (drift + loss + epoch-1500 DCT spectrum)
  results/figures/fig12_monitor_dct.pdf/.png
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models.pinn import PINN
from physics.schnakenberg import get_parameter_sets
from train import generate_fixed_points, pde_residual

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

p = get_parameter_sets()["mid_k"]
a, b = p["a"], p["b"]
d_u, d_v = p["d_u"], p["d_v"]
gamma, L = p["gamma"], p["L"]
Nx = 256
T_train = 5.0
k_target = 4 * np.pi          # 12.5664, target mode 4*pi
delta = np.pi / 2             # 1.5708
band = (k_target - delta, k_target + delta)   # [11.00, 14.14]

pts = generate_fixed_points(L, T_train, 8000, 500, 400, device)
x_int, t_int = pts["x_int"], pts["t_int"]
x_ic, t_ic = pts["x_ic"], pts["t_ic"]
x_bc, t_bc = pts["x_bc"], pts["t_bc"]

fdm = np.load("results/fdm/fdm_mid_k.npz")
u_ic_full = fdm["u_history"][0]
x_fdm_grid = np.linspace(0, L, p["Nx"])
v_ic_const = b / (a + b) ** 2
u_ic_target = torch.tensor(
    np.interp(x_ic.cpu().detach().numpy().flatten(), x_fdm_grid, u_ic_full),
    dtype=torch.float32, device=device).unsqueeze(1)

x_eval = torch.linspace(0, L, Nx, device=device).unsqueeze(1)


def dct2(u):
    u = np.asarray(u, dtype=float)
    N = len(u)
    n = np.arange(N)
    k = np.arange(N)
    return 2.0 * np.sum(u[:, None] * np.cos(np.pi * k[None, :] * (2 * n[:, None] + 1) / (2.0 * N)), axis=0)


def dct_kdom_and_spectrum(model):
    with torch.no_grad():
        t_batch = torch.full((Nx, 1), T_train, device=device)
        u_pred, _ = model(x_eval, t_batch)
        u = u_pred.cpu().numpy().flatten()
    u_dm = u - u.mean()
    X = dct2(u_dm)
    k_all = np.pi * np.arange(Nx) / L
    k_pos = k_all[1:]
    amp_pos = np.abs(X[1:])
    k_dom = k_pos[np.argmax(amp_pos)]
    return k_pos, amp_pos, k_dom


torch.manual_seed(0); np.random.seed(0)
model = PINN(L=L).to(device)
opt = torch.optim.Adam(model.parameters(), lr=5e-4)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12000, eta_min=1e-5)

snap_interval = 500
epochs = []
k_dom_hist = []
loss_hist = []
spectrum_at_1500 = None

print("Training PINN_900 with DCT monitoring...")
t0 = time.time()

for epoch in range(0, 12001):
    if epoch > 0:
        R_u, R_v = pde_residual(model, x_int, t_int, a, b, d_u, d_v, gamma)
        lpde = torch.mean(R_u ** 2) + torch.mean(R_v ** 2)
        up_ic, vp_ic = model(x_ic, t_ic)
        lic = torch.mean((up_ic - u_ic_target) ** 2) + torch.mean((vp_ic - v_ic_const) ** 2)
        ub, vb = model(x_bc, t_bc)
        uxb = torch.autograd.grad(ub, x_bc, torch.ones_like(ub), create_graph=True, retain_graph=True)[0]
        vxb = torch.autograd.grad(vb, x_bc, torch.ones_like(vb), create_graph=True, retain_graph=True)[0]
        lbc = torch.mean(uxb ** 2) + torch.mean(vxb ** 2)
        loss = lpde + 10.0 * lic + 10.0 * lbc
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
    else:
        lpde = torch.tensor(float("nan"))

    if epoch % snap_interval == 0:
        k_pos, amp_pos, k_dom = dct_kdom_and_spectrum(model)
        epochs.append(epoch)
        k_dom_hist.append(k_dom)
        loss_hist.append(lpde.item() if not torch.isnan(lpde) else float("nan"))
        if epoch == 1500:
            spectrum_at_1500 = (k_pos, amp_pos, k_dom)
        if epoch % 2000 == 0:
            print(f"  Epoch {epoch:5d}: k_dom={k_dom:.3f} ({k_dom/np.pi:.2f}π), PDE={lpde.item():.2e} [{time.time()-t0:.0f}s]")

np.savez("results/revision_drift_dct_pinn.npz",
         epochs=np.array(epochs), k_dom=np.array(k_dom_hist), loss=np.array(loss_hist))
print("Saved results/revision_drift_dct_pinn.npz")

# ---- Draw Fig 12 (3 panels) ----
fig = plt.figure(figsize=(16, 5))
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15])

# (a) drift
ax_a = fig.add_subplot(gs[0, 0])
ax_a.plot(epochs, [k / np.pi for k in k_dom_hist], "o-", color="C3", ms=4, lw=1.5)
ax_a.axhline(k_target / np.pi, color="C2", ls="--", lw=1.5, label="$k^*=4\\pi$")
ax_a.axhline(band[0] / np.pi, color="gray", ls=":", lw=1, label="band edge")
ax_a.axhline(band[1] / np.pi, color="gray", ls=":", lw=1)
ax_a.axvline(2000, color="C0", ls="--", lw=1.5, label="alarm (epoch 2000)")
ax_a.set_xlabel("Epoch"); ax_a.set_ylabel("$k_\\mathrm{dom}$ / $\\pi$")
ax_a.set_title("(a) Drift timeline (DCT-II)")
ax_a.legend(fontsize=8, frameon=False); ax_a.grid(True, alpha=0.3)

# (b) loss
ax_b = fig.add_subplot(gs[0, 1])
loss_np = np.array(loss_hist, dtype=float)
ax_b.semilogy(epochs, loss_np, "C0-", lw=1.5)
ax_b.axvline(2000, color="C0", ls="--", lw=1.5, label="alarm (epoch 2000)")
ax_b.set_xlabel("Epoch"); ax_b.set_ylabel("PDE residual loss")
ax_b.set_title("(b) Loss curve")
ax_b.legend(fontsize=8, frameon=False); ax_b.grid(True, alpha=0.3)

# (c) snapshot at epoch 1500
ax_c = fig.add_subplot(gs[0, 2])
if spectrum_at_1500 is not None:
    k_pos, amp_pos, k_dom = spectrum_at_1500
    mask = k_pos <= 40
    ax_c.semilogy(k_pos[mask] / np.pi, amp_pos[mask], "C3-", lw=1.5)
    ax_c.axvline(k_dom / np.pi, color="C3", ls="--", lw=1.5, label=f"$k_\\mathrm{{dom}}$={k_dom/np.pi:.2f}$\\pi$")
    ax_c.axvline(k_target / np.pi, color="C2", ls=":", lw=1.5, label="$k^*=4\\pi$")
    ax_c.set_xlabel("$k$ / $\\pi$"); ax_c.set_ylabel("|DCT-II(u)|")
    ax_c.set_title("(c) DCT-II snapshot at epoch 1500")
    ax_c.legend(fontsize=8, frameon=False); ax_c.grid(True, alpha=0.3)

fig.suptitle("Fig. 12: Spectral health monitor on Schnakenberg mid-$k$ ($\\gamma=900$, DCT-II)",
             fontsize=13, fontweight="bold")
fig.tight_layout(rect=[0, 0, 1, 0.93])
os.makedirs("results/figures", exist_ok=True)
fig.savefig("results/figures/fig12_monitor_dct.pdf")
fig.savefig("results/figures/fig12_monitor_dct.png", dpi=300)
print("Saved results/figures/fig12_monitor_dct.pdf/.png")

final_k = k_dom_hist[-1]
print(f"\nDone. Final k_dom = {final_k:.3f} ({final_k/np.pi:.2f}π). "
      f"Alarm at epoch 2000 (k_dom outside [{band[0]:.2f}, {band[1]:.2f}]).")
