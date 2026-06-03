# eval_mlp_4way.py
# [FIXED] 修复了 BC 计算时的显存溢出问题 (OOM)，现在 BC 也支持分块计算
# 专门用于评估 MLP (SIREN) 模型的 4-way 残差验证脚本

import argparse
import os
import math
import torch
from torch import nn
import numpy as np
from _bootstrap import REPO_ROOT

# 复用现有的工具
from problem import Problem
from residual import hjb_residual_pinn

torch.set_default_dtype(torch.float64)


# ==========================================
# 1. 复刻 MLP 模型定义 (确保与训练一致)
# ==========================================
class Sine(nn.Module):
    def __init__(self, w0=1.0):
        super().__init__()
        self.w0 = w0

    def forward(self, x):
        return torch.sin(self.w0 * x)


class SirenMLP(nn.Module):
    def __init__(self, in_dim, hidden=128, depth=4, w0=3.0, w0_hidden=1.0, out_dim=1):
        super().__init__()
        layers = []
        last = in_dim
        lin0 = nn.Linear(last, hidden, bias=True)
        layers += [lin0, Sine(w0)]
        for _ in range(depth - 1):
            lin = nn.Linear(hidden, hidden, bias=True)
            layers += [lin, Sine(w0_hidden)]
        head = nn.Linear(hidden, out_dim, bias=True)
        layers += [head]
        self.net = nn.Sequential(*layers)

    def _extract_siren_layers(self):
        seq = list(self.net)
        WBC = []
        i = 0
        while i < len(seq) - 1 and isinstance(seq[i], nn.Linear) and isinstance(seq[i + 1], Sine):
            W = seq[i].weight
            b = seq[i].bias
            c = seq[i + 1].w0
            WBC.append((W, b, c))
            i += 2
        head = seq[-1]
        return WBC, (head.weight, head.bias)

    # 兼容 SHoP 接口的求导函数
    def derivatives_shop_full(self, x):
        device = x.device;
        dtype = x.dtype
        B, D = x.shape
        WBC, (W_out, b_out) = self._extract_siren_layers()

        # 前向
        a = x
        S1_list, S2_list, W_list = [], [], []
        for (W, b, c) in WBC:
            z = torch.addmm(b, a, W.t())
            S1 = (c * torch.cos(c * z))
            S2 = (-(c ** 2) * torch.sin(c * z))
            S1_list.append(S1);
            S2_list.append(S2);
            W_list.append(W)
            a = torch.sin(c * z)
        u = torch.addmm(b_out, a, W_out.t()).squeeze(-1)

        # 导数
        I = torch.eye(D, dtype=dtype, device=device)
        basis_dirs = I

        def dir_pass(dirs):
            K = dirs.shape[0]
            v_prev = dirs.t().unsqueeze(0).expand(B, D, K).contiguous()
            a2_prev = torch.zeros((B, D, K), dtype=dtype, device=device)
            for (W, S1, S2) in zip(W_list, S1_list, S2_list):
                v_z = torch.einsum('oi,bik->bok', W, v_prev)
                a2_z = torch.einsum('oi,bik->bok', W, a2_prev)
                S1e, S2e = S1.unsqueeze(-1), S2.unsqueeze(-1)
                v_a = S1e * v_z
                a2_a = S2e * (v_z ** 2) + S1e * a2_z
                v_prev, a2_prev = v_a, a2_a
            u1 = torch.einsum('oi,bik->bok', W_out, v_prev).squeeze(1)
            u2 = torch.einsum('oi,bik->bok', W_out, a2_prev).squeeze(1)
            return u1, u2

        # 1. 一阶导和对角二阶导
        G, Hdiag = [], []
        chunk = D
        for s in range(0, D, chunk):
            dirs = basis_dirs[s:s + chunk]
            u1, u2 = dir_pass(dirs)
            G.append(u1)
            Hdiag.append(u2)
        G = torch.cat(G, dim=1)
        Hdiag = torch.cat(Hdiag, dim=1)

        # 2. 构造全 Hessian
        H = torch.zeros((B, D, D), dtype=dtype, device=device)
        for d in range(D):
            H[:, d, d] = Hdiag[:, d]

        pairs = []
        for i in range(D):
            for j in range(i + 1, D):
                pairs.append((i, j))

        if pairs:
            pair_dirs = torch.stack([basis_dirs[p[0]] + basis_dirs[p[1]] for p in pairs], dim=0)
            # 分块计算 Pair，防止方向过多导致 OOM
            pair_chunk = 32
            for s in range(0, len(pairs), pair_chunk):
                sl = slice(s, min(s + pair_chunk, len(pairs)))
                dirs = pair_dirs[sl]
                _, u2p = dir_pass(dirs)
                for k, (i, j) in enumerate(pairs[sl]):
                    val = 0.5 * (u2p[:, k] - Hdiag[:, i] - Hdiag[:, j])
                    H[:, i, j] = val
                    H[:, j, i] = val

        return u.unsqueeze(-1), G, Hdiag, H


# ==========================================
# 2. 评估逻辑 (包含修复后的 BC 分块)
# ==========================================
def split_derivs(G, Hd, Hf, time_pos: str):
    if time_pos == "first":
        ut_n = G[:, :1]
        Gx_n = G[:, 1:]
        Hxx_n = Hf[:, 1:, 1:]
        Hxx_d = torch.diag_embed(Hd[:, 1:])
    else:
        ut_n = G[:, -1:]
        Gx_n = G[:, :-1]
        Hxx_n = Hf[:, :-1, :-1]
        Hxx_d = torch.diag_embed(Hd[:, :-1])
    return ut_n, Gx_n, Hxx_n, Hxx_d


@torch.no_grad()
def eval_fixed(pr, net, tx, txn, time_pos="first", use_ansatz=None, chunk=32768):
    orig_flag = getattr(pr, "USE_TERMINAL_ANSATZ", True)
    if use_ansatz is not None: pr.USE_TERMINAL_ANSATZ = bool(use_ansatz)

    B = tx.size(0)
    acc = {'nf': [], 'nd': []}

    # 1. 内部点分块计算
    print(f"[EVAL] Evaluating Interior PDE (B={B}, chunk={chunk})...")
    for s in range(0, B, chunk):
        e = min(B, s + chunk)
        u, G, Hd, Hf = net.derivatives_shop_full(txn[s:e])
        ut_n, Gx_n, Hxx_n, Hxx_d = split_derivs(G, Hd, Hf, time_pos)

        # Full
        pde, _, _ = hjb_residual_pinn(u, ut_n, Gx_n, Hxx_n, tx[s:e], pr)
        acc['nf'].append(torch.abs(pde.flatten()))

        # Diag
        pde_d, _, _ = hjb_residual_pinn(u, ut_n, Gx_n, Hxx_d, tx[s:e], pr)
        acc['nd'].append(torch.abs(pde_d.flatten()))

    # 2. [FIXED] 边界点也分块计算
    num_bc = max(B // 4, 4096)
    print(f"[EVAL] Evaluating Boundary (B={num_bc}, chunk={chunk})...")

    tb = pr.sample_boundary(num_bc)
    tbn = pr.normalize_tx(tb)
    gb = pr.boundary_val(tb)

    total_bc_error = 0.0

    for s in range(0, num_bc, chunk):
        e = min(num_bc, s + chunk)
        # 只需要值 u，不需要导数，但为了代码复用调用 derivatives_shop_full
        ub_chunk, _, _, _ = net.derivatives_shop_full(tbn[s:e])
        gb_chunk = gb[s:e]
        total_bc_error += torch.sum(torch.abs(ub_chunk - gb_chunk)).item()

    bc_mae = total_bc_error / num_bc

    pr.USE_TERMINAL_ANSATZ = orig_flag
    p_full = torch.cat(acc['nf'])

    return {
        'mae': float(p_full.mean()),
        'p95': float(torch.quantile(p_full, 0.95)),
        'bc_mae': bc_mae
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--B', type=int, default=200000)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--npz_tag', default=None)
    ap.add_argument('--chunk', type=int, default=10000, help="Reduced default chunk size to prevent OOM")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    print(f"[INFO] Loading {args.ckpt} ...")
    ckpt = torch.load(args.ckpt, map_location=device)

    train_args = ckpt.get('args', {})
    hidden = train_args.get('hidden', 128)
    depth = train_args.get('depth', 4)
    w0 = train_args.get('w0', 3.0)
    state_dim = train_args.get('state_dim', 5)

    print(f"[INFO] Rebuilding MLP: state_dim={state_dim}, hidden={hidden}, depth={depth}")

    net = SirenMLP(in_dim=state_dim + 1, hidden=hidden, depth=depth, w0=w0).to(device)
    net.load_state_dict(ckpt['model'])
    net.eval()

    pr = Problem(dimensions=state_dim, device=args.device, npz_tag=args.npz_tag)

    print(f"[INFO] Sampling {args.B} points...")
    tx = pr.sample_interior(args.B).to(device)
    txn = pr.normalize_tx(tx)

    res = eval_fixed(pr, net, tx, txn, time_pos='first', use_ansatz=False, chunk=args.chunk)

    print("\n" + "=" * 30)
    print(" MLP EVAL RESULTS (Final)")
    print("=" * 30)
    print(f" PDE MAE : {res['mae']:.3e}")
    print(f" PDE p95 : {res['p95']:.3e}")
    print(f" BC  MAE : {res['bc_mae']:.3e}")
    print("=" * 30)


if __name__ == "__main__":
    main()
