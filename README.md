# HC-PINN Turing Pattern Wavelength Preservation Study

## Overview
Investigation of whether boundary constraint encoding (soft vs hard) affects the spatial pattern fidelity of Physics-Informed Neural Networks (PINNs) in 1D Schnakenberg reaction-diffusion Turing systems. The core question is one of pattern selection versus pattern representation: a PINN may converge to a physically admissible mode that is not the one selected by the Turing instability, and this failure is independent of how boundary conditions are encoded. The spectral monitor introduced in this work is proposed as a transferable diagnostic principle for detecting such mode selection failures in PINN-based reaction-diffusion simulations.

## Key Result
Hard constraints do not improve wavelength preservation. The bottleneck is spectral bias: neural networks preferentially learn low-frequency modes, and neither hard-constraint enforcement nor Fourier features reliably capture the correct dominant wavenumber for Turing patterns. Dominant wavenumbers are extracted with a DCT-II (the transform matched to the homogeneous Neumann eigenmodes $\cos(n\pi x/L)$). A spectral health monitor (DCT-II-based, snapshot every 500 epochs) achieved 100% detection (29/29 anomalous runs, 95% Clopper-Pearson lower bound 0.88) with zero false alarms (0/7 correctly-converged controls, 95% upper bound 0.41) across Schnakenberg and a supplementary Burgers control, supporting its use as a transferable diagnostic principle.

## Spectral convention
This repository contains both the initial-submission analyses (FFT-based) and the revision analyses (DCT-II-based). The initial submission extracted dominant wavenumbers with an FFT, whose periodic bins are spaced by $2\pi/L$; this cannot resolve the odd Neumann modes ($\pi$, $3\pi$, $5\pi$, ...) and reports the lowest mode as $2\pi \approx 6.28$. The revision recomputes all dominant wavenumbers with a DCT-II, whose bins $n\pi/L$ coincide exactly with the admissible Neumann modes; under this convention the lowest mode is $\pi$, and the manuscript reports these DCT-II values throughout. The DCT-II recomputation scripts live in `analysis/revision_*.py` (see `revision_dct_comparison.py` and `revision_redraw_figures_dct.py` in particular). Code that predates the revision (e.g. `experiments/spectral_monitor.py`, `experiments/mlp_baseline.py`, `experiments/fig10_v6.py`, and the mode-labelling comments in `physics/schnakenberg.py`) still uses the FFT convention.

## Structure
```
HC_PINN_Turing/
├── physics/
│   └── schnakenberg.py           # Model equations, linear stability, dispersion relation
├── numerical/
│   └── fdm_solver.py             # Finite-difference reference solver (Crank-Nicolson)
├── models/
│   └── pinn.py                   # PINN, HC-PINN, FF-PINN architectures
├── experiments/
│   ├── burgers_monitor.py        # Burgers verification: spectral monitor cross-validation
│   ├── spectral_monitor.py       # Spectral monitor class (importable, with self-test demo)
│   ├── fdm_convergence.py        # FDM convergence and grid independence
│   ├── fig0_dispersion.py        # Linear stability dispersion relation plot
│   ├── gamma_sweep.py            # Gamma sweep (220, 350, 500, 650, 900)
│   ├── mlp_baseline.py           # Pure data-driven MLP baseline
│   ├── multi_seed.py             # 5-seed statistics for all configurations
│   ├── regenerate_figures.py     # Figure regeneration pipeline
│   ├── sensitivity_Nint.py       # Interior point count sensitivity
│   └── spectral_evolution.py     # Spectral bias evolution during training
├── analysis/
│   ├── ntk_analysis.py           # Neural Tangent Kernel analysis
│   ├── spectral_residual.py      # PDE residual spectral decomposition
│   └── revision_*.py             # Revision analyses (DCT-II recomputation, drift, residual, CI)
├── train.py                      # PINN vs HC-PINN training and comparison
├── train_ff.py                   # Fourier Features PINN experiment
├── matplotlibrc.py               # Matplotlib style configuration
└── results/
    ├── multi_seed/               # 35 pre-trained checkpoints (.pt) and DCT comparison
    ├── per_seed_kdom_dct.csv     # Per-seed DCT-II dominant wavenumbers (all 35 seeds + FDM)
    └── revision_*.npz            # Revision data (drift timelines, residuals, metrics)
```

## Requirements
- Python 3.10+
- PyTorch
- numpy, scipy, matplotlib, pandas, tqdm

## Quick Start
```bash
# 1. Linear stability analysis
python physics/schnakenberg.py

# 2. FDM reference solution
python numerical/fdm_solver.py

# 3. PINN vs HC-PINN comparison
python train.py

# 4. Fourier Features PINN experiment
python train_ff.py

# 5. Spectral monitor demo (self-test with dummy model)
python experiments/spectral_monitor.py --demo

# 6. Burgers verification (20k epochs, ~30 min on GPU)
python experiments/burgers_monitor.py
```

For the full experiment pipeline, see [RUN_GUIDE.md](RUN_GUIDE.md). For a quick smoke test of the Burgers monitor, use `python experiments/burgers_monitor.py --quick`.

## Results Summary

Dominant wavenumbers extracted with DCT-II (admissible Neumann modes $k_n = n\pi$), N = 5 seeds, 12,000 Adam epochs with cosine annealing.

| Model | $\gamma$ | $k^*_\text{theory}$ | $k_\text{dom}$ (mean $\pm$ std) |
|:---|:---:|:---:|:---:|
| FDM (reference) | 220 | 6.24 | 6.28 ($2\pi$) |
| FDM (reference) | 900 | 12.61 | 12.57 ($4\pi$) |
| PINN (soft BC) | 220 | 6.24 | 4.40 $\pm$ 1.54 (scatters $\pi$/$2\pi$) |
| PINN (soft BC) | 900 | 12.61 | 3.77 $\pm$ 1.26 (predominantly $\pi$) |
| HC-PINN (hard BC) | 220 | 6.24 | 4.40 $\pm$ 1.54 (scatters $\pi$/$2\pi$) |
| HC-PINN (hard BC) | 900 | 12.61 | 4.40 $\pm$ 1.54 (predominantly $\pi$) |
| FF-PINN $\sigma=5.0$ | 900 | 12.61 | 5.65 $\pm$ 1.26 |
| FF-PINN $\sigma=12.5$ | 900 | 12.61 | 8.80 $\pm$ 4.62 (recovers $4\pi$ in 1/5) |
| FF-PINN $\sigma=25.0$ | 900 | 12.61 | 13.82 $\pm$ 9.85 (scatters $\pi$--$10\pi$) |

At mid-frequency, all neural network architectures collapse to the lowest admissible modes (predominantly $\pi$) regardless of boundary constraint encoding; the failure is driven by spectral bias rather than boundary treatment. At low frequency, the PINN and HC-PINN scatter between $\pi$ and $2\pi$ at strongly reduced amplitude (near-uniform solutions). FF-PINN at $\sigma=12.5$ recovers the target $4\pi$ in only 1 of 5 seeds; $\sigma=25.0$ scatters across modes without converging. Per-seed values are in `results/per_seed_kdom_dct.csv`; the pre-trained checkpoints are in `results/multi_seed/`.

## Data availability
The pre-trained model checkpoints (`results/multi_seed/*.pt`), the DCT-II comparison and revision data (`results/*.npz`), and the per-seed table (`results/per_seed_kdom_dct.csv`) are included in this repository. Figure images are generated by the scripts in `experiments/` and `analysis/` and are provided with the manuscript submission rather than duplicated here. The repository is archived at Zenodo (see the DOI in the manuscript Data Availability statement).
