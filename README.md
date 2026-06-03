# Curvature-Driven DRA-TTN for Risk-Sensitive HJB Equations

Research code for a thesis case study on solving a five-factor risk-sensitive Hamilton-Jacobi-Bellman
(HJB) equation with Tensor-Train Networks (TTNs). The project studies a curvature-driven dynamic-rank
TTN (DRA-TTN) for a stylised multi-factor portfolio-control benchmark based on Fama-French five-factor
dynamics.

This repository is intended as a clean, public-facing research code release. It does not claim paper
submission, acceptance, or publication.

## Method Highlights

- **TTN-SHoP derivative engine:** computes state gradients and Hessians for TTN surrogates through
  structured tensor contractions instead of generic higher-order automatic differentiation.
- **Curvature-guided rank adaptation:** uses Hessian-based curvature statistics to decide when and where
  TT bond ranks should grow.
- **Soft-landing rank growth:** expands selected TT bonds while migrating optimizer state so that
  architecture changes perturb the learned value function only mildly.
- **FF5-HJB diagnostic benchmark:** evaluates accuracy, parameter efficiency, rank behaviour, Hessian
  spectra, and policy-facing sanity checks on a five-dimensional HJB testbed.

## Repository Structure

```text
curvature-driven-dra-ttn/
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- LICENSE
|-- src/
|   |-- dra_ttn.py
|   |-- dra_ttn_softlanding_rar.py
|   |-- controller.py
|   |-- problem.py
|   |-- residual.py
|   `-- config.py
|-- scripts/
|   |-- train_t3_finance_dyn.py
|   |-- train_mlp_finance.py
|   |-- eval_pde_residuals_4way.py
|   |-- eval_mlp_4way.py
|   |-- eval_hessian_spectrum.py
|   `-- plot_*.py
|-- data/
|   `-- pinn_data/
|-- figures/
|-- results/
`-- docs/
```

## Installation

Python 3.10+ is recommended. Install PyTorch following the command appropriate for your CUDA/CPU setup,
then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

For a CPU-only smoke test, the default `torch` package from PyPI is usually sufficient.

## Minimal Run

Run commands from the repository root.

```bash
python scripts/train_t3_finance_dyn.py \
  --device cpu \
  --save results/smoke_dra \
  --feature_dim 16 \
  --init_rank 4 \
  --r_min 4 \
  --r_max 8 \
  --coarse_steps 1 \
  --fine_steps 1 \
  --batch_size 32 \
  --bc_B 32 \
  --val_every 1 \
  --val_B 64 \
  --ctrl_every 0
```

Evaluate a trained DRA-TTN checkpoint:

```bash
python scripts/eval_pde_residuals_4way.py \
  --ckpt results/smoke_dra/final.pt \
  --device cpu \
  --B 256 \
  --pilotB 64 \
  --chunk 64
```

A full reproduction should increase the training budget and use GPU acceleration. The thesis experiments
used a 20,000-step schedule with 5,000 coarse steps and 15,000 fine steps.

## Main Experimental Results

In the thesis FF5-HJB diagnostic benchmark, DRA-TTN reached a validation PDE MAE of approximately
`3.241e-3` with roughly `2.2e5` trainable parameters in a single-seed experiment. The baseline comparison
included a SIREN-MLP PINN and static TTN ranks `r=16`, `r=32`, and `r=48`. These numbers are included
as reproducibility context for the thesis experiments, not as broad statistical claims.

Representative generated figures are stored in `figures/`. Lightweight CSV summaries are stored in
`results/tables/`. Model checkpoints and raw training logs are intentionally excluded from version control.

## Notes

- `data/pinn_data/factor_dynamics_5D_ff5_2005_2025_dyn.npz` is the small processed coefficient file used
  by `src/problem.py`.
- Raw Fama-French CSV files, local logs, checkpoints, IDE metadata, and submission archives are excluded
  from the public repository.
- Scripts are kept close to the thesis code to avoid changing core algorithm logic. Some plotting scripts
  require regenerated training outputs or user-provided checkpoints.
