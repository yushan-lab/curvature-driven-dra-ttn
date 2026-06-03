# Data

`pinn_data/factor_dynamics_5D_ff5_2005_2025_dyn.npz` is the processed coefficient file used by the
thesis FF5-HJB benchmark. It contains the fitted drift and diffusion quantities consumed by
`src/problem.py`.

The raw Fama-French CSV files are not included in this repository. To rebuild the processed benchmark
data, obtain the original factor data from the Kenneth R. French Data Library and run
`scripts/make_npz_from_french_local.py` with the downloaded local files.
