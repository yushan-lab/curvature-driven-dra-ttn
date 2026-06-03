# Results

This directory stores lightweight result summaries and generated experiment outputs.

Model checkpoints are intentionally not versioned. Training scripts write checkpoints under
`results/dra_final/`, `results/mlp_baseline/`, or a user-provided `--save` directory; files such
as `*.pt` and `*.pth` are ignored by `.gitignore`.
