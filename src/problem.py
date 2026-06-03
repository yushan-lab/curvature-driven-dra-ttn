# problem.py —— 读取 FF5 npz + 采样 + 系数（支持终端 Ansatz；时间采样轻微向 t≈T 偏置）
import os
from pathlib import Path
import numpy as np
import torch

torch.set_default_dtype(torch.float64)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "pinn_data"
LEGACY_DATA_DIR = REPO_ROOT / "pinn_data"

class Problem:
    def __init__(self, dimensions: int, device: str = 'cuda',
                 T: float = 252.0,  # 交易日一年
                 npz_tag: str | None = None):
        self.device = torch.device(device if (torch.cuda.is_available() or device == 'cpu') else 'cpu')

        self.d = int(dimensions)
        self.T = float(T)
        self.t_min, self.t_max = 0.0, self.T

        # ---- 任务配置（保持与你训练一致） ----
        self.RISK_FREE_RATE = 0.0
        self.RISK_AVERSION  = 2.0
        self.RUNNING_COST_COEF  = 0.2
        self.RUNNING_COST_POWER = 1.3

        self.TERMINAL_ALPHA = 25.0
        self.TERMINAL_POWER = 2.0
        self.USE_TERMINAL_ANSATZ = True

        self.HETERO_COEF = 300.0
        self.USE_AFFINE_DRIFT = True

        # ---- 读取统计量 ----
        os.makedirs(DATA_DIR, exist_ok=True)
        candidates = []
        if npz_tag:
            candidates.extend([
                DATA_DIR / f'factor_dynamics_5D_{npz_tag}.npz',
                LEGACY_DATA_DIR / f'factor_dynamics_5D_{npz_tag}.npz',
            ])
        candidates += [
            DATA_DIR / 'factor_dynamics_5D_ff5_2005_2025_dyn.npz',
            DATA_DIR / 'factor_dynamics_5D.npz',
            LEGACY_DATA_DIR / 'factor_dynamics_5D_ff5_2005_2025_dyn.npz',
            LEGACY_DATA_DIR / 'factor_dynamics_5D.npz',
        ]
        npz_path = next((p for p in candidates if os.path.exists(p)), None)
        if npz_path is None:
            raise FileNotFoundError(f"[Problem] 未找到 npz 文件，尝试过：{candidates}")

        Z = np.load(npz_path)
        if ('mu0' in Z) and ('M' in Z) and ('Sigma' in Z):
            mu0, M, Sigma = Z['mu0'], Z['M'], Z['Sigma']
        elif ('mu' in Z) and ('Sigma' in Z):
            mu0, M, Sigma = Z['mu'], np.zeros((self.d, self.d)), Z['Sigma']
        else:
            raise ValueError(f"[Problem] {npz_path} 缺少必要键 (mu0,M,Sigma) 或 (mu,Sigma)")

        self.mu0   = torch.as_tensor(mu0,   dtype=torch.float64, device=self.device)
        self.M     = torch.as_tensor(M,     dtype=torch.float64, device=self.device)
        self.Sigma = torch.as_tensor(Sigma, dtype=torch.float64, device=self.device)
        self.L = torch.linalg.cholesky(self.Sigma)  # (d,d)

        # ---- 采样域：±kσ ----
        k = 6.0
        sd = np.sqrt(np.clip(np.diag(Sigma), 1e-16, None))
        self.x_min_np = -k * sd
        self.x_max_np = +k * sd

        # 归一化尺度（[-1,1]）
        self.s_t = 2.0 / (self.t_max - self.t_min)
        s_x_vec = 2.0 / (self.x_max_np - self.x_min_np)
        self.s_x_vec = torch.as_tensor(s_x_vec, dtype=torch.float64, device=self.device)

    # ---- 采样与归一化 ----
    def sample_interior(self, B: int, generator: torch.Generator | None = None):
        beta = torch.distributions.Beta(
            concentration1=torch.tensor(2.0, dtype=torch.float64, device=self.device),
            concentration0=torch.tensor(1.0, dtype=torch.float64, device=self.device)
        )
        u = beta.sample((B, 1))
        t = u * (self.T - 0.0)                                # (B,1)

        lo = torch.as_tensor(self.x_min_np, dtype=torch.float64, device=self.device)
        hi = torch.as_tensor(self.x_max_np, dtype=torch.float64, device=self.device)
        x = lo[None, :] + (hi - lo)[None, :] * torch.rand(
            B, self.d, dtype=torch.float64, device=self.device, generator=generator
        )
        return torch.cat([t, x], dim=1)

    def sample_boundary(self, B: int, generator: torch.Generator | None = None):
        t = torch.full((B, 1), self.T, dtype=torch.float64, device=self.device)
        lo = torch.as_tensor(self.x_min_np, dtype=torch.float64, device=self.device)
        hi = torch.as_tensor(self.x_max_np, dtype=torch.float64, device=self.device)
        x = lo[None, :] + (hi - lo)[None, :] * torch.rand(
            B, self.d, dtype=torch.float64, device=self.device, generator=generator
        )
        return torch.cat([t, x], dim=1)

    def normalize_tx(self, tx: torch.Tensor):
        t = tx[:, :1]; x = tx[:, 1:]
        t_n = 2 * (t - self.t_min) / (self.t_max - self.t_min) - 1
        lo = torch.as_tensor(self.x_min_np, dtype=torch.float64, device=self.device)
        hi = torch.as_tensor(self.x_max_np, dtype=torch.float64, device=self.device)
        x_n = 2 * (x - lo[None, :]) / (hi - lo)[None, :] - 1
        return torch.cat([t_n, x_n], dim=1)

    # ---- 系数 ----
    def mu_vec(self, x: torch.Tensor) -> torch.Tensor:
        if self.USE_AFFINE_DRIFT:
            return self.mu0[None, :] + x @ self.M.T
        else:
            return self.mu0[None, :].expand(x.size(0), -1)

    def _scale(self, x: torch.Tensor) -> torch.Tensor:
        return 1.0 + self.HETERO_COEF * (x * x).sum(dim=1)

    def D_matrix(self, x: torch.Tensor) -> torch.Tensor:
        scale = self._scale(x)
        return self.Sigma[None, :, :] * scale[:, None, None]

    def D_sqrt_factor(self, x: torch.Tensor) -> torch.Tensor:
        scale = self._scale(x).clamp_min(1e-12).sqrt()
        return scale[:, None, None] * self.L[None, :, :]

    def boundary_val(self, tx_original: torch.Tensor):
        x = tx_original[:, 1:]
        x2 = (x * x).sum(dim=1, keepdim=True)
        return torch.as_tensor(self.TERMINAL_ALPHA, dtype=torch.float64, device=self.device) * x2


