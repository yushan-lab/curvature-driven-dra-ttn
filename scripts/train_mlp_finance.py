# train_mlp_finance.py — SIREN-MLP PINN baseline with SHoP-style analytic derivatives
# 优化点：一次性合并 interior/guard/BC 三批求导；BC 动态批量；方向可整吞（或分块）
import os, math, argparse, random
import numpy as np
import torch
from torch import nn, optim

from _bootstrap import REPO_ROOT

torch.set_default_dtype(torch.float64)

from problem import Problem
from residual import hjb_residual_pinn

# ---------- utils ----------
def set_global_determinism(seed: int, deterministic=True, no_tf32=True):
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    if no_tf32:
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        except Exception:
            pass

def param_count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())

# ---------- SIREN ----------
class Sine(nn.Module):
    def __init__(self, w0=1.0):
        super().__init__()
        self.w0 = w0
    def forward(self, x):
        return torch.sin(self.w0 * x)

def siren_uniform_(w, fan_in):
    b = math.sqrt(6.0 / fan_in)
    with torch.no_grad():
        w.uniform_(-b, b)

class SirenMLP(nn.Module):
    def __init__(self, in_dim, hidden=128, depth=4, w0=3.0, w0_hidden=1.0, out_dim=1):
        super().__init__()
        layers=[]
        last=in_dim
        # first
        lin0 = nn.Linear(last, hidden, bias=True)
        siren_uniform_(lin0.weight, last); nn.init.zeros_(lin0.bias)
        layers += [lin0, Sine(w0)]
        # hidden
        for _ in range(depth-1):
            lin=nn.Linear(hidden, hidden, bias=True)
            siren_uniform_(lin.weight, hidden); nn.init.zeros_(lin.bias)
            layers += [lin, Sine(w0_hidden)]
        # head
        head=nn.Linear(hidden, out_dim, bias=True)
        nn.init.zeros_(head.bias); nn.init.xavier_uniform_(head.weight)
        layers += [head]
        self.net = nn.Sequential(*layers)

    def _extract_siren_layers(self):
        """
        返回:
          WBC: list of (W,b,c) for每个 Sine 层
          head: (W_out, b_out)
        """
        seq = list(self.net)
        WBC = []
        i = 0
        while i < len(seq)-1 and isinstance(seq[i], nn.Linear) and isinstance(seq[i+1], Sine):
            W = seq[i].weight  # [m_out, m_in]
            b = seq[i].bias    # [m_out]
            c = seq[i+1].w0
            WBC.append((W, b, c))
            i += 2
        head = seq[-1]
        assert isinstance(head, nn.Linear), "Last layer must be Linear head"
        return WBC, (head.weight, head.bias)

    # *********** SHoP-style 解析导数（保留对参数的计算图） ***********
    def derivatives_shop_full(self, x):
        """
        解析链式计算 u、G、H：
          - 一次前向，缓存每层 z 以及 S1=φ'(z)、S2=φ''(z)
          - 对 D 个基向量 + 所有 (i<j) 的“和向量”做方向一/二阶导前推
          - 组合 ∇u 与全 Hessian
        返回:
          u:[B,1], G:[B,D], Hd=None, Hf:[B,D,D]
        """
        device = x.device; dtype = x.dtype
        B, D = x.shape
        WBC, (W_out, b_out) = self._extract_siren_layers()

        # ---- 前向缓存（可导） ----
        a = x   # [B,D]
        S1_list, S2_list, W_list = [], [], []
        for (W, b, c) in WBC:
            z = torch.addmm(b, a, W.t())              # [B,m]
            S1 = (c * torch.cos(c * z))               # φ'(z)
            S2 = (-(c**2) * torch.sin(c * z))         # φ''(z)
            S1_list.append(S1); S2_list.append(S2); W_list.append(W)
            a = torch.sin(c * z)
        u = torch.addmm(b_out, a, W_out.t()).squeeze(-1)   # [B]

        # ---- 方向集合：D 个基向量 + (D choose 2) 个 pair 向量 ----
        I = torch.eye(D, dtype=dtype, device=device)
        basis_dirs = I                                     # [D,D]
        pair_dirs, pairs = [], []
        for i in range(D):
            for j in range(i+1, D):
                pair_dirs.append((I[i] + I[j]).unsqueeze(0))
                pairs.append((i, j))
        pair_dirs = torch.cat(pair_dirs, dim=0) if pair_dirs else \
                    torch.empty((0, D), dtype=dtype, device=device)

        DIR_CHUNK = int(os.getenv("MLP_DIR_CHUNK", str(D + (D*(D-1))//2)))  # 默认整吞

        def dir_pass(dirs):  # dirs:[K,D] -> u1:[B,K], u2:[B,K]
            """
            递推关系：
              z = W a + b
              v_z  = W v_a
              a'   = S1 * v_z
              a''  = S2 * (v_z^2) + S1 * (W a'')
              head: u' = W_out a',  u'' = W_out a''
            """
            K = dirs.shape[0]
            v_prev  = dirs.t().unsqueeze(0).expand(B, D, K).contiguous()   # [B,D,K]
            a2_prev = torch.zeros((B, D, K), dtype=dtype, device=device)   # [B,D,K]
            for (W, S1, S2) in zip(W_list, S1_list, S2_list):
                v_z  = torch.einsum('oi,bik->bok', W, v_prev)              # [B,m,K]
                a2_z = torch.einsum('oi,bik->bok', W, a2_prev)             # [B,m,K]
                S1e, S2e = S1.unsqueeze(-1), S2.unsqueeze(-1)              # [B,m,1]
                v_a  = S1e * v_z
                a2_a = S2e * (v_z**2) + S1e * a2_z
                v_prev, a2_prev = v_a, a2_a
            u1 = torch.einsum('oi,bik->bok', W_out, v_prev).squeeze(1)     # [B,K]
            u2 = torch.einsum('oi,bik->bok', W_out, a2_prev).squeeze(1)    # [B,K]
            return u1, u2

        # ---- 基方向：得到 G 与 H 对角 ----
        G_parts, Hd_parts = [], []
        for s in range(0, D, DIR_CHUNK):
            dirs = basis_dirs[s:s+DIR_CHUNK]
            u1, u2 = dir_pass(dirs)
            G_parts.append(u1)       # ∇u 的分量
            Hd_parts.append(u2)      # H_ii
        G     = torch.cat(G_parts,  dim=1)               # [B,D]
        Hdiag = torch.cat(Hd_parts, dim=1)               # [B,D]

        # ---- 成对方向：得到 H_ij (i<j) ----
        H = torch.zeros((B, D, D), dtype=dtype, device=device)
        for d in range(D):
            H[:, d, d] = Hdiag[:, d]
        if pair_dirs.shape[0] > 0:
            for s in range(0, pair_dirs.shape[0], DIR_CHUNK):
                dirs = pair_dirs[s:s+DIR_CHUNK]
                _, u2p = dir_pass(dirs)
                for k in range(dirs.shape[0]):
                    i, j = pairs[s + k]
                    v = 0.5 * (u2p[:, k] - Hdiag[:, i] - Hdiag[:, j])
                    H[:, i, j] = v
                    H[:, j, i] = v

        return u.unsqueeze(-1), G, None, H  # Hd=None, Hf=H

# ---------- data helpers ----------
def clamp_center(txn, c):
    if c >= 0.999:
        return txn
    x = txn[:, 1:]
    x = torch.clamp(x, -c, c)
    return torch.cat([txn[:, :1], x], dim=1)

@torch.no_grad()
def eval_uniform(net, pr: Problem, B: int, device, val_seed=2025):
    # 统一评测：独立采样 + 解析导数
    rng_state = torch.random.get_rng_state()
    torch.manual_seed(val_seed)
    tx = pr.sample_interior(B).to(device)
    torch.random.set_rng_state(rng_state)

    txn = pr.normalize_tx(tx)
    u, G, Hd, Hf = net.derivatives_shop_full(txn)
    ut, Gx, Hxx = G[:, :1], G[:, 1:], Hf[:, 1:, 1:]
    pde, _, _ = hjb_residual_pinn(u, ut, Gx, Hxx, tx, pr,
                                  global_step=None, total_steps=None,
                                  linear_only_steps=0, ham_warmup_frac=0.0)
    p = torch.abs(pde.flatten().double())
    return dict(
        mae=float(p.mean()),
        p50=float(torch.quantile(p, 0.50)),
        p95=float(torch.quantile(p, 0.95)),
        p99=float(torch.quantile(p, 0.99)),
    )

# ---------- train ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--save', default=str(REPO_ROOT / "results" / "mlp_baseline"))
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda')

    ap.add_argument('--state_dim', type=int, default=5)
    ap.add_argument('--feature_dim', type=int, default=64)   # 仅记录
    ap.add_argument('--hidden', type=int, default=128)
    ap.add_argument('--depth', type=int, default=4)
    ap.add_argument('--w0', type=float, default=3.0)
    ap.add_argument('--w0_hidden', type=float, default=1.0)

    ap.add_argument('--batch_size', type=int, default=4096)
    ap.add_argument('--bc_B', type=int, default=4096)
    ap.add_argument('--grad_clip', type=float, default=1.0)
    ap.add_argument('--weight_decay', type=float, default=0.0)

    ap.add_argument('--coarse_steps', type=int, default=3000)
    ap.add_argument('--fine_steps', type=int, default=14000)
    ap.add_argument('--coarse_lr', type=float, default=6e-4)
    ap.add_argument('--fine_lr', type=float, default=1.6e-4)
    ap.add_argument('--fine_lr_min', type=float, default=1e-5)
    ap.add_argument('--fine_cosine', action='store_true', default=True)

    ap.add_argument('--ham_t0_frac', type=float, default=0.05)
    ap.add_argument('--ham_warmup_frac', type=float, default=0.10)

    ap.add_argument('--center_start', type=float, default=0.55)
    ap.add_argument('--center_end', type=float, default=1.00)
    ap.add_argument('--center_warmup', type=int, default=9000)

    ap.add_argument('--guard_frac', type=float, default=0.12)
    ap.add_argument('--guard_t_lo', type=float, default=0.985)
    ap.add_argument('--guard_weight', type=float, default=0.40)

    ap.add_argument('--w_bc', type=float, default=0.60)
    ap.add_argument('--w_bc_final', type=float, default=0.25)
    ap.add_argument('--bc_warmup', type=int, default=4000)

    ap.add_argument('--val_every', type=int, default=1000)
    ap.add_argument('--val_B', type=int, default=8192)
    ap.add_argument('--val_seed', type=int, default=2025)

    ap.add_argument('--npz_tag', type=str, default=None)
    args = ap.parse_args()

    os.makedirs(args.save, exist_ok=True)
    dev = torch.device(args.device if (torch.cuda.is_available() or args.device=='cpu') else 'cpu')
    set_global_determinism(args.seed, True, True)

    pr = Problem(dimensions=args.state_dim, device=args.device, T=252.0, npz_tag=args.npz_tag)
    pr.USE_TERMINAL_ANSATZ = False

    D = 1 + args.state_dim
    net = SirenMLP(in_dim=D, hidden=args.hidden, depth=args.depth,
                   w0=args.w0, w0_hidden=args.w0_hidden, out_dim=1).to(dev)
    print(f"[INFO] Params: {param_count(net):,}")

    opt = optim.Adam(net.parameters(), lr=args.coarse_lr, weight_decay=args.weight_decay)
    total_steps = args.coarse_steps + args.fine_steps

    center_now = lambda gs: (args.center_start +
                             (args.center_end - args.center_start) *
                             min(1.0, max(0.0, gs / max(1, args.center_warmup))))
    w_bc_now   = lambda gs: (args.w_bc + (args.w_bc_final - args.w_bc) *
                             min(1.0, max(0.0, gs / max(1, args.bc_warmup))))

    def run_phase(phase, steps, lr0, lr_min):
        nonlocal opt
        def lr_sched(k):
            if phase == "fine" and args.fine_cosine:
                t = min(1.0, k / max(1, steps))
                return lr_min + 0.5 * (lr0 - lr_min) * (1 + math.cos(math.pi * t))
            return lr0

        global_step = 0 if phase=="coarse" else args.coarse_steps
        for s in range(1, steps + 1):
            step_id = (global_step + s) if phase=="coarse" else (args.coarse_steps + s)

            # ====== 采样 ======
            # interior
            tx  = pr.sample_interior(args.batch_size).to(dev)
            txn = pr.normalize_tx(tx)
            txn = clamp_center(txn, center_now(step_id))

            # guard 批（可关闭/缩小）
            Bg = 0
            txng = None
            if args.guard_frac > 1e-9 and args.guard_weight > 0:
                Bg = int(args.batch_size * args.guard_frac)
                if Bg > 0:
                    t = torch.empty((Bg, 1), dtype=torch.float64, device=dev).uniform_(args.guard_t_lo, 1.0) * pr.T
                    lo = torch.as_tensor(pr.x_min_np, dtype=torch.float64, device=dev)
                    hi = torch.as_tensor(pr.x_max_np, dtype=torch.float64, device=dev)
                    xg = lo[None, :] + (hi - lo)[None, :] * torch.rand(Bg, pr.d, dtype=torch.float64, device=dev)
                    txg  = torch.cat([t, xg], dim=1)
                    txng = pr.normalize_tx(txg)
                    txng = clamp_center(txng, center_now(step_id))

            # BC 动态批量（早期按 w_bc 小，后期放大；至少 1）
            wbc = w_bc_now(step_id)
            scale = max(0.25, min(1.0, wbc / max(args.w_bc_final, 1e-12)))
            Bbc_eff = max(1, int(args.bc_B * scale))
            tT = torch.full((Bbc_eff, 1), pr.T, dtype=torch.float64, device=dev)
            lo = torch.as_tensor(pr.x_min_np, dtype=torch.float64, device=dev)
            hi = torch.as_tensor(pr.x_max_np, dtype=torch.float64, device=dev)
            xT = lo[None, :] + (hi - lo)[None, :] * torch.rand(Bbc_eff, pr.d, dtype=torch.float64, device=dev)
            txb  = torch.cat([tT, xT], dim=1)
            txnb = pr.normalize_tx(txb)

            # ====== 合并一次求导，然后切片 ======
            cat_list = [txn]
            if Bg > 0: cat_list.append(txng)
            cat_list.append(txnb)
            tx_all = torch.cat(cat_list, dim=0)                       # [B + Bg + Bbc_eff, D]
            u_all, G_all, _, H_all = net.derivatives_shop_full(tx_all)
            Bint = txn.size(0)
            Bbc  = txnb.size(0)
            if Bg > 0:
                u,  G,  H  = u_all[:Bint],                 G_all[:Bint],                 H_all[:Bint]
                ug, Gg, Hg = u_all[Bint:Bint+Bg],         G_all[Bint:Bint+Bg],          H_all[Bint:Bint+Bg]
                ub, Gb, Hb = u_all[Bint+Bg:Bint+Bg+Bbc],  G_all[Bint+Bg:Bint+Bg+Bbc],   H_all[Bint+Bg:Bint+Bg+Bbc]
            else:
                u,  G,  H  = u_all[:Bint],    G_all[:Bint],    H_all[:Bint]
                ug, Gg, Hg = None, None, None
                ub, Gb, Hb = u_all[Bint:],    G_all[Bint:],    H_all[Bint:]

            # ====== 计算损失 ======
            ut, Gx, Hxx = G[:, :1], G[:, 1:], H[:, 1:, 1:]
            pde, _, _ = hjb_residual_pinn(
                u, ut, Gx, Hxx, tx, pr,
                global_step=step_id, total_steps=total_steps,
                linear_only_steps=0, ham_warmup_frac=args.ham_warmup_frac
            )
            pde_mae = torch.mean(torch.abs(pde))
            pde_mse = torch.mean(pde * pde)

            guard_loss = torch.tensor(0.0, dtype=torch.float64, device=dev)
            if Bg > 0:
                utg, Gxg, Hxxg = Gg[:, :1], Gg[:, 1:], Hg[:, 1:, 1:]
                pdeg, _, _ = hjb_residual_pinn(
                    ug, utg, Gxg, Hxxg, txg, pr,
                    global_step=step_id, total_steps=total_steps,
                    linear_only_steps=0, ham_warmup_frac=args.ham_warmup_frac
                )
                guard_loss = args.guard_weight * torch.mean(pdeg * pdeg)

            ubt, Gbx, Hbxx = Gb[:, :1], Gb[:, 1:], Hb[:, 1:, 1:]  # Gbx/Hbxx 未用于 BC
            gb = pr.boundary_val(txb)
            bc_res = ub - gb
            bc_mae = torch.mean(torch.abs(bc_res))
            bc_mse = torch.mean(bc_res * bc_res)

            loss = pde_mse + guard_loss + wbc * bc_mse

            # ====== 反传 & 优化 ======
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip and args.grad_clip > 0:
                nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            lr_now = lr_sched(s)
            for pg in opt.param_groups: pg["lr"] = lr_now
            opt.step()

            # ====== 日志 ======
            if (step_id % max(1, args.val_every // 10) == 0) or (s == 1):
                print(f"[{phase}] step={step_id:6d} loss={float(loss):.3e} "
                      f"pde_mae={float(pde_mae):.3e} bc_mae={float(bc_mae):.3e} "
                      f"w_bc={wbc:.2f} Bbc_eff={Bbc_eff} center={center_now(step_id):.2f} lr={lr_now:.2e}",
                      flush=True)

            if (step_id % args.val_every == 0):
                with torch.no_grad():
                    v = eval_uniform(net, pr, args.val_B, dev, args.val_seed)
                print(f"[  VAL] step={step_id:6d} PDE_MAE={v['mae']:.3e} "
                      f"(p50={v['p50']:.3e}, p95={v['p95']:.3e}, p99={v['p99']:.3e})", flush=True)

    # ----- train -----
    run_phase("coarse", args.coarse_steps, args.coarse_lr, args.coarse_lr)
    for pg in opt.param_groups: pg["lr"] = args.fine_lr
    run_phase("fine",   args.fine_steps,  args.fine_lr,  args.fine_lr_min)

    # ----- save -----
    ckpt = {"model": net.state_dict(), "args": vars(args)}
    torch.save(ckpt, os.path.join(args.save, "final.pt"))
    print(f"[SAVE] -> {os.path.join(args.save, 'final.pt')}")

if __name__ == "__main__":
    main()
