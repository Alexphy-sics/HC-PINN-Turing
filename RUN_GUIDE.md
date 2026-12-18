# HC-PINN Turing Supplementary Experiments Run Guide

## Run order (follow the dependencies strictly)

### Batch 1: run these first (no dependencies)
```bash
# Run the following commands from the repository root (HC_PINN_Turing)

# 1. FDM grid convergence (CPU, ~20s)
python experiments/fdm_convergence.py

# 2. Sampling-point sensitivity (GPU, ~6h)
python experiments/sensitivity_Nint.py

# 3. MLP baseline (GPU, ~20min)
python experiments/mlp_baseline.py

# 4. Gamma sweep (GPU, ~5h)
python experiments/gamma_sweep.py

# 5. Spectral evolution diagnostic (GPU, ~30min)
python experiments/spectral_evolution.py
```
Steps 2-5 are mutually independent and can be run in parallel in separate terminals.

### Batch 2: depends on the model weights produced by Batch 1
```bash
# 6. Multi-seed statistics (GPU, ~17h) — needed to fill in Table 1
python experiments/multi_seed.py
```
This is the most time-consuming step; running it overnight is recommended.

### Batch 3: depends on the .pt models produced by multi_seed
```bash
# 7. NTK analysis
python analysis/ntk_analysis.py

# 8. Spectral residual decomposition
python analysis/spectral_residual.py
```
