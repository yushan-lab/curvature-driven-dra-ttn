
# from __future__ import annotations
import torch
import torch.nn as nn
import math
from dataclasses import dataclass
from typing import Optional, List, Tuple, Any

torch.set_default_dtype(torch.float64)

# 1D SIREN 嵌入（含一/二阶）
class SirenEmbed1D(nn.Module):
    def __init__(self, feat_dim: int, w0: float = 3.0):
        super().__init__()
        self.fc = nn.Linear(1, feat_dim, bias=True, dtype=torch.float64)
        self.w0 = float(w0)
        with torch.no_grad():
            nn.init.uniform_(self.fc.weight, -1.0, 1.0)
            nn.init.uniform_(self.fc.bias, -0.5, 0.5)

    def forward(self, x: torch.Tensor):
        pre = self.fc(x)                     # (B,N)
        s = torch.sin(self.w0 * pre)         # ϕ
        c = torch.cos(self.w0 * pre)
        w = self.fc.weight[:, 0]             # (N,)
        dphi  = self.w0 * c * w[None, :]                     # (B,N)
        d2phi = -(self.w0**2) * s * (w[None, :]**2)          # (B,N)
        return s, dphi, d2phi

# 自适应 TTN 主体（严格 len(ranks)==D）
class AdaptiveTTN(nn.Module):
    """
    输入维度 D（含时间则 D=1+d），每维用 SIREN 基展开成特征，再用 TT 核收缩：
      - derivatives_shop:       返回 (u, grad, Hdiag)
      - derivatives_shop_full:  返回 (u, grad, Hdiag, Hfull)  —— Hfull 含混合二阶
    """
    def __init__(self, D: int, Ni: int, ranks: list[int],
                 hidden: int = 64, w0_embed: float = 3.0, compute_hessian: bool = True):
        super().__init__()
        assert len(ranks) == int(D), f"ranks 长度应等于 D，收到 len(ranks)={len(ranks)} vs D={D}"
        self.D = int(D)
        self.Ni = int(Ni)
        self.compute_hessian = bool(compute_hessian)

        # 使用局部变量计算初始秩，避免在 cores 创建前调用 property
        init_r_left  = [1] + list(ranks[:-1])
        init_r_right = list(ranks)

        self.emb = nn.ModuleList([SirenEmbed1D(Ni, w0=w0_embed) for _ in range(self.D)])
        
        # 使用 init_r_left/right 构建参数
        self.cores = nn.ParameterList([
            nn.Parameter(0.02 * torch.randn(init_r_left[i], Ni, init_r_right[i], dtype=torch.float64))
            for i in range(self.D)
        ])
        
        # Head 的维度必须匹配最后一个 core 的右秩
        self.head = nn.Parameter(torch.randn(init_r_right[-1], dtype=torch.float64))
        self.head_bias = nn.Parameter(torch.zeros(1, dtype=torch.float64))

        # 正则
        self.sv_entropy_coef = 1e-4
        self.gram_orth_coef  = 1e-4
        self._last_qr_step   = -1

    @staticmethod
    def _build_M(core: torch.Tensor, phi: torch.Tensor):
        return torch.einsum('bn,anc->bac', phi, core)   # (B,rL,rR)

    # Dynamic Properties
    # 实时从 cores 中读取形状，确保 rank trace 永远准确
    # 移除了 Setter，因为秩的改变必须通过 expand/compress 方法，而不是直接赋值
    @property
    def r_left(self):
        return [int(c.shape[0]) for c in self.cores]

    @property
    def r_right(self):
        return [int(c.shape[2]) for c in self.cores]

    # 为了兼容性，保留 synchronize_ranks 但不做任何事，因为 property 已经实时同步了
    def synchronize_ranks(self):
        pass

    # 辅助方法，用于外部工具获取最新的 TT 结构
    @torch.no_grad()
    def get_tt_structure(self):
        """获取当前 Core 的形状，用于外部簿记 (如 log_rank)"""
        shp = [tuple(map(int, c.shape)) for c in self.cores]
        return {
            'D': self.D,
            'r0': shp[0][0],
            'rD': shp[-1][-1],
            'bonds': [s[-1] for s in shp], # r_right list
            'shapes': shp
        }
    
    def _prefix_env(self, M_list):
        # 通过 property 读取当前秩
        r_left = self.r_left
        
        B = M_list[0].shape[0]
        Ls = [None] * (self.D + 1)
        
        r0 = r_left[0] 
        L = torch.ones(B, r0, dtype=M_list[0].dtype, device=M_list[0].device)
        Ls[0] = L
        
        for i in range(self.D):
            L = torch.einsum('bp,bpq->bq', L, M_list[i])
            Ls[i+1] = L
        return Ls

    def _suffix_env(self, M_list):
        B = M_list[0].shape[0]
        Rs = [None] * (self.D + 1)

        R = self.head[None, :].expand(B, -1).contiguous()
        Rs[self.D] = R
        
        for i in reversed(range(self.D)):
            R = torch.einsum('bpq,bq->bp', M_list[i], R)
            Rs[i] = R
        return Rs

    # 值 / 一阶 / Hessian 对角
    def derivatives_shop(self, x: torch.Tensor):
        phis, d1s, d2s = [], [], []
        for i in range(self.D):
            s, d1, d2 = self.emb[i](x[:, i:i+1])
            phis.append(s); d1s.append(d1); d2s.append(d2)

        Ms   = [self._build_M(self.cores[i], phis[i]) for i in range(self.D)]
        dMs  = [self._build_M(self.cores[i], d1s[i])  for i in range(self.D)]
        d2Ms = [self._build_M(self.cores[i], d2s[i])  for i in range(self.D)]

        Ls = self._prefix_env(Ms)
        Rs = self._suffix_env(Ms)

        u = (Ls[self.D] * Rs[self.D]).sum(dim=1, keepdim=True) + self.head_bias

        grads, hdiag = [], []
        for j in range(self.D):
            dpre  = torch.einsum('bp,bpq,bq->b', Ls[j], dMs[j],  Rs[j+1])
            d2pre = torch.einsum('bp,bpq,bq->b', Ls[j], d2Ms[j], Rs[j+1])
            grads.append(dpre.unsqueeze(1))
            hdiag.append(d2pre.unsqueeze(1))
        grad  = torch.cat(grads, dim=1)
        Hdiag = torch.cat(hdiag, dim=1)
        return u, grad, Hdiag

    # 值 / 一阶 / 对角 + 全 Hessian
    def derivatives_shop_full(self, x: torch.Tensor):
        phis, d1s, d2s = [], [], []
        for i in range(self.D):
            s, d1, d2 = self.emb[i](x[:, i:i+1])
            phis.append(s); d1s.append(d1); d2s.append(d2)

        Ms   = [self._build_M(self.cores[i], phis[i]) for i in range(self.D)]
        dMs  = [self._build_M(self.cores[i], d1s[i])  for i in range(self.D)]
        d2Ms = [self._build_M(self.cores[i], d2s[i])  for i in range(self.D)]

        Ls = self._prefix_env(Ms)
        Rs = self._suffix_env(Ms)

        u = (Ls[self.D] * Rs[self.D]).sum(dim=1, keepdim=True) + self.head_bias

        grads, hdiag = [], []
        for j in range(self.D):
            dpre  = torch.einsum('bp,bpq,bq->b', Ls[j], dMs[j],  Rs[j+1])
            d2pre = torch.einsum('bp,bpq,bq->b', Ls[j], d2Ms[j], Rs[j+1])
            grads.append(dpre.unsqueeze(1))
            hdiag.append(d2pre.unsqueeze(1))
        grad  = torch.cat(grads, dim=1)
        Hdiag = torch.cat(hdiag, dim=1)

        B = x.size(0)
        Hfull = torch.zeros(B, self.D, self.D, dtype=x.dtype, device=x.device)
        for j in range(self.D):
            Hfull[:, j, j] = Hdiag[:, j]
        for i in range(self.D):
            Ti = torch.einsum('bp,bpq->bq', Ls[i], dMs[i])
            for j in range(i+1, self.D):
                T = Ti
                for k in range(i+1, j):
                    T = torch.einsum('bp,bpq->bq', T, Ms[k])
                Hij_vec = torch.einsum('bp,bpq->bq', T, dMs[j])
                Hij = torch.einsum('bp,bp->b', Hij_vec, Rs[j+1])
                Hfull[:, i, j] = Hij
                Hfull[:, j, i] = Hij

        return u, grad, Hdiag, Hfull

    # 稳健 SVD 规范化（left-canonical）
    @torch.no_grad()
    def qr_canonicalize(self):
        f = self.Ni
        for i in range(self.D - 1):
            c = self.cores[i]                      # (rL,f,rR)
            rL, rR = c.size(0), c.size(2)
            A = c.reshape(rL * f, rR)              # (m,n)
            U, S, Vh = torch.linalg.svd(A, full_matrices=False)  # U:(m,r)
            r = U.shape[1]
            self.cores[i].copy_(U.reshape(rL, f, r))
            R = (S[:, None] * Vh)                  # (r,n)=(r,rR)

            nxt = self.cores[i + 1]                # (rR, f, rR2)
            nxt_mat = nxt.reshape(rR, -1)          # (rR, f*rR2)
            new_nxt = (R @ nxt_mat).reshape(r, f, nxt.size(2))
            self.cores[i + 1] = nn.Parameter(new_nxt)

            # self.r_right/r_left 的代码
            # 属性自动读取新的 shape

    # ----- 正则 -----
    def regularizers(self):
        sv_entropy = 0.0
        gram_orth = 0.0
        for c in self.cores:
            mat = c.reshape(c.size(0) * c.size(1), c.size(2))
            s = torch.linalg.svdvals(mat)
            p = s / (s.sum() + 1e-12)
            ent = -(p * torch.log(p + 1e-12)).sum()
            sv_entropy += -ent
            G = (mat.T @ mat)
            I = torch.eye(G.size(0), dtype=G.dtype, device=G.device)
            gram_orth += ((G / (G.diag().mean() + 1e-12) - I) ** 2).mean()
        return self.sv_entropy_coef * sv_entropy + self.gram_orth_coef * gram_orth

    @torch.no_grad()
    def effective_ranks(self, thresh: float = 1e-4):
        eff = []
        for c in self.cores:
            s = torch.linalg.svdvals(c.reshape(c.size(0) * c.size(1), c.size(2)))
            eff.append(int((s > thresh).sum().item()))
        return eff

    # 右侧压缩/扩展 尺寸安全，重新注册 Parameter
    @torch.no_grad()
    def _svd_right(self, i: int):
        c = self.cores[i]
        mat = c.reshape(c.size(0) * c.size(1), c.size(2))    # (rL*N, rR)
        U, S, Vt = torch.linalg.svd(mat, full_matrices=False)
        return U, S, Vt

    @torch.no_grad()
    def compress_rank_right(self, i: int, r_new: int):
        c = self.cores[i]
        rL, N, rR = c.shape
        if r_new >= rR: return
        device, dtype = c.device, c.dtype

        U, S, Vt = self._svd_right(i)
        U_cut = U[:, :r_new]
        new_core_i = U_cut.reshape(rL, N, r_new).to(device=device, dtype=dtype)

        SV = (S[:r_new, None] * Vt[:r_new, :])                 # (r_new, rR)
        if i < self.D - 1:
            nxt = self.cores[i + 1]                            # (rR, N2, rR2)
            nxt_mat = nxt.reshape(nxt.size(0), -1)             # (rR, N2*rR2)
            new_nxt = (SV @ nxt_mat).reshape(r_new, nxt.size(1), nxt.size(2)).to(device=device, dtype=dtype)

            self.cores[i]     = nn.Parameter(new_core_i)
            self.cores[i + 1] = nn.Parameter(new_nxt)
            # list，自动通过 shape 读取
        else:
            new_head = (SV.to(device=device, dtype=dtype) @ self.head).to(device=device, dtype=dtype)  # (r_new,)
            self.cores[i] = nn.Parameter(new_core_i)
            self.head     = nn.Parameter(new_head)

    @torch.no_grad()
    def expand_rank_right(self, i: int, dr: int = 1, eps: float = 1e-3):
        c = self.cores[i]
        rL, N, rR = c.shape
        device, dtype = c.device, c.dtype

        new_rR = rR + dr
        new_c = torch.zeros(rL, N, new_rR, dtype=dtype, device=device)
        new_c[:, :, :rR] = c.data
        for t in range(min(dr, N)):
            new_c[:, t, rR + t] = eps

        if i < self.D - 1:
            nxt = self.cores[i + 1]  # (rR, N2, rR2)
            new_nxt = torch.zeros(new_rR, nxt.size(1), nxt.size(2), dtype=dtype, device=device)
            new_nxt[:rR, :, :] = nxt.data

            self.cores[i]     = nn.Parameter(new_c)
            self.cores[i + 1] = nn.Parameter(new_nxt)
        else:
            new_head = torch.zeros(new_rR, dtype=self.head.dtype, device=self.head.device)
            new_head[:rR] = self.head.data
            self.cores[i] = nn.Parameter(new_c)
            self.head     = nn.Parameter(new_head)
