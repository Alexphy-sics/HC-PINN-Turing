"""
revision_retrain.py — retrain to get self-consistent per-term loss from the same run as k_dom

Purpose: in Table 1 the k_dom column came from multi_seed while the PDE residual column
came from an early train_ff.py run, so the two columns were not from the same source.
This script forces a fresh training (no resume) and records k_dom together with the
PDE/IC/BC per-term losses, making the two Table 1 columns consistent and reproducible.

Data saved:
    results/retrain/retrain_results.npz  — k_dom + per-term loss (5 seeds)
    results/retrain/summary.csv          — summary table
    results/retrain/*.pt                 — new checkpoints (does not overwrite multi_seed)

Note on time: 7 configs x 5 seeds = 35 models, ~10 min each, ~4-6 h total.
Trim CONFIGS to run only the key configs (e.g. PINN_900 + FF sigma=12.5) if needed.

Run (requires PyTorch): python analysis/revision_retrain.py
"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from models.pinn import PINN, HCPINN, FFPINN
from physics.schnakenberg import get_parameter_sets
from train import generate_fixed_points, train_model, evaluate_model
from train_ff import train_ffpinn, evaluate as evaluate_ff

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs("results/retrain", exist_ok=True)

p_sets = get_parameter_sets()
L = p_sets["low_k"]["L"]
T_train = 5.0

# (name, model_class, model_type, gamma_label, extra_kwargs)
CONFIGS = [
    ("PINN_220",     PINN,     "pinn",  "low_k", {}),
    ("PINN_900",     PINN,     "pinn",  "mid_k", {}),
    ("HCPINN_220",   HCPINN,   "hcpinn","low_k", {}),
    ("HCPINN_900",   HCPINN,   "hcpinn","mid_k", {}),
    ("FFPINN_s5",    FFPINN,   "ffpinn","mid_k", {"sigma": 5.0}),
    ("FFPINN_s12.5", FFPINN,   "ffpinn","mid_k", {"sigma": 12.5}),
    ("FFPINN_s25",   FFPINN,   "ffpinn","mid_k", {"sigma": 25.0}),
]

all_results = {}

for cfg_name, model_cls, model_type, gamma_label, extra in CONFIGS:
    p = p_sets[gamma_label]
    k_doms, pdes, ics, bcs = [], [], [], []

    for seed in range(5):
        label = f"{cfg_name}_s{seed}"
        torch.manual_seed(seed); np.random.seed(seed)
        pts = generate_fixed_points(L, T_train, 8000, 500, 400, device)

        t0 = time.time()
        if model_type == "ffpinn":
            model = model_cls(L=L, n_fourier=64, sigma=extra["sigma"]).to(device)
            hist = train_ffpinn(model, p, pts, device, epochs=12000, lr=5e-4,
                                bc_w=10.0, ic_w=10.0, report_every=2000, label=label)
            ev = evaluate_ff(model, p, device=device, Te=T_train)
            pde_last, ic_last, bc_last = hist["pde"][-1], hist["ic"][-1], hist["bc"][-1]
        else:
            model = model_cls(L=L).to(device)
            hist = train_model(model, model_type, p, pts, device=device,
                               adam_epochs=12000, lr=5e-4,
                               bc_weight=10.0, ic_weight=10.0,
                               report_every=2000, label=label)
            ev = evaluate_model(model, p, device=device, T_eval=T_train)
            pde_last, ic_last, bc_last = hist["loss_pde"][-1], hist["loss_ic"][-1], hist["loss_bc"][-1]

        k_doms.append(ev["k_dominant"])
        pdes.append(pde_last); ics.append(ic_last); bcs.append(bc_last)
        torch.save(model.state_dict(), f"results/retrain/{label}.pt")
        print(f"  [{cfg_name} seed={seed}] k_dom={ev['k_dominant']:.3f} "
              f"PDE={pde_last:.3e} IC={ic_last:.3e} BC={bc_last:.3e} ({time.time()-t0:.0f}s)", flush=True)

    all_results[cfg_name] = {
        "k_dom": (np.mean(k_doms), np.std(k_doms)),
        "pde": (np.mean(pdes), np.std(pdes)),
        "ic": (np.mean(ics), np.std(ics)),
        "bc": (np.mean(bcs), np.std(bcs)),
        "k_doms": k_doms, "pdes": pdes, "ics": ics, "bcs": bcs,
    }

    print(f"\n--- {cfg_name}: k_dom={np.mean(k_doms):.3f}±{np.std(k_doms):.3f}, "
          f"PDE={np.mean(pdes):.3e}±{np.std(pdes):.2e} ---\n", flush=True)

np.savez("results/retrain/retrain_results.npz", results=all_results, allow_pickle=True)

with open("results/retrain/summary.csv", "w") as f:
    f.write("model,k_dom_mean,k_dom_std,pde_mean,pde_std,ic_mean,bc_mean\n")
    for n, r in all_results.items():
        f.write(f"{n},{r['k_dom'][0]:.4f},{r['k_dom'][1]:.4f},"
                f"{r['pde'][0]:.4e},{r['pde'][1]:.4e},{r['ic'][0]:.4e},{r['bc'][0]:.4e}\n")

print("\nDone. Results in results/retrain/retrain_results.npz and summary.csv")
