"""Retrain data-MLP and save spectrum for Fig.10."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import numpy as np
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- DataMLP (same as mlp_baseline.py) ---
class DataMLP(nn.Module):
    def __init__(self, hidden_layers=6, hidden_dim=64):
        super().__init__()
        layers = [nn.Linear(1, hidden_dim), nn.Tanh()]
        for _ in range(hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        layers.append(nn.Linear(hidden_dim, 2))
        self.net = nn.Sequential(*layers)
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)

# --- Load FDM data ---
fdm = np.load("results/fdm/fdm_mid_k.npz")
u_fdm = fdm["u_history"][-1]
x_fdm, L = fdm["x"], 1.0

N_train = 8000
rng = np.random.RandomState(2026)
x_train = L * rng.rand(N_train, 1).astype(np.float32)
u_train = np.interp(x_train.flatten(), x_fdm, u_fdm).astype(np.float32).reshape(-1, 1)

x_t = torch.tensor(x_train, device=device)
u_t = torch.tensor(u_train, device=device)

# --- Train ---
model = DataMLP().to(device)
opt = torch.optim.Adam(model.parameters(), lr=5e-4)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12000, eta_min=1e-5)

print("Training data-MLP...")
t0 = time.time()
for epoch in range(1, 12001):
    out = model(x_t)
    loss = torch.mean((out[:, 0:1] - u_t) ** 2)
    opt.zero_grad()
    loss.backward()
    opt.step()
    sch.step()
print(f"Done in {time.time()-t0:.0f}s, final MSE={loss.item():.2e}")

# Save weights
torch.save(model.state_dict(), "results/mlp_baseline/mlp_model.pt")

# --- Evaluate FFT ---
Nx = 256
x_eval = torch.linspace(0, L, Nx, device=device).unsqueeze(1)
with torch.no_grad():
    u_pred = model(x_eval)[:, 0].cpu().numpy()

window = np.hanning(Nx)
u_w = (u_pred - u_pred.mean()) * window
u_fft = np.abs(np.fft.fft(u_w))
kv = 2 * np.pi * np.fft.fftfreq(Nx, L / Nx)
pos = kv > 0
k_dom = kv[pos][np.argmax(u_fft[pos])]

print(f"Data-MLP k_dom: {k_dom:.3f} (FDM: 12.52, k*: 12.61)")

np.savez("results/spectral_residual/data_mlp_spectrum.npz",
         k_vals=kv[pos], u_fft=u_fft[pos], k_dom=k_dom)
print("Saved results/spectral_residual/data_mlp_spectrum.npz")
