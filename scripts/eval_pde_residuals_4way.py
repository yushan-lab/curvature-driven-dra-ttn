# eval_pde_residuals_4way.py
# [FIXED]: 自动适配 Core 0 的左秩 (r0)，防止 size mismatch
import argparse, re, numpy as np, torch
from torch import nn
from _bootstrap import REPO_ROOT
from problem import Problem
from dra_ttn import AdaptiveTTN
from residual import hjb_residual_pinn

torch.set_default_dtype(torch.float64)


# --------- 中心盒重采样 ----------
@torch.no_grad()
def sample_center_box(pr, B: int, center: float, max_tries: int = 10):
    assert 0.0 < center <= 1.0
    out = []
    tries = 0
    while sum(x.size(0) for x in out) < B and tries < max_tries:
        tx_batch = pr.sample_interior(B)
        txn_batch = pr.normalize_tx(tx_batch)
        mask = (txn_batch[:, 1:].abs() <= center).all(dim=1)
        if mask.any():
            out.append(tx_batch[mask])
        tries += 1
    if len(out) == 0:
        tx_sel = pr.sample_interior(B)
        txn_sel = pr.normalize_tx(tx_sel)
        return tx_sel, txn_sel
    tx_sel = torch.cat(out, dim=0)[:B]
    txn_sel = pr.normalize_tx(tx_sel)
    return tx_sel, txn_sel


# --------- 解析 ckpt -> D/Ni/ranks/r0 ----------
def parse_ttn_spec_from_state(state):
    core_keys = [k for k in state.keys() if k.startswith("cores.")]
    if not core_keys:
        raise RuntimeError("checkpoint 里没有 cores.* 参数")
    # 按数字排序
    core_keys = sorted(core_keys, key=lambda k: int(re.findall(r'\d+', k)[0]))

    D = len(core_keys)

    # 读取 Core 0 的形状，获取 r_left (r0) 和 feature_dim (Ni)
    c0_shape = state[core_keys[0]].shape  # (r0, Ni, r1)
    r0 = c0_shape[0]
    Ni = c0_shape[1]

    # 读取所有 Core 的右秩
    rks = [state[k].shape[2] for k in core_keys]

    return D, Ni, rks, r0


# --------- 拆导数：根据时间维位置 ----------
def split_derivs(G, Hd, Hf, time_pos: str):
    D = G.shape[1]
    assert time_pos in ("first", "last")
    if time_pos == "first":
        ut_n = G[:, :1]
        Gx_n = G[:, 1:]
        Hxx_n = Hf[:, 1:, 1:]
        Hxx_d = torch.diag_embed(Hd[:, 1:])
    else:  # last
        ut_n = G[:, -1:]
        Gx_n = G[:, :-1]
        Hxx_n = Hf[:, :-1, :-1]
        Hxx_d = torch.diag_embed(Hd[:, :-1])
    return ut_n, Gx_n, Hxx_n, Hxx_d


# --------- 单次评测（固定 time_pos & ansatz） ----------
@torch.no_grad()
def eval_fixed(pr, net, tx, txn, time_pos="first", use_ansatz=None, chunk=32768, device='cuda'):
    # 可以临时覆写 Problem.USE_TERMINAL_ANSATZ 以匹配训练
    orig_flag = getattr(pr, "USE_TERMINAL_ANSATZ", True)
    if use_ansatz is not None:
        pr.USE_TERMINAL_ANSATZ = bool(use_ansatz)

    B = tx.size(0)
    acc = {'nf': [], 'nd': [], 'pf': [], 'pd': [], 'ut': [], 'adv': [], 'diff': [], 'ham': []}

    for s in range(0, B, chunk):
        e = min(B, s + chunk)
        u, G, Hd, Hf = net.derivatives_shop_full(txn[s:e])
        ut_n, Gx_n, Hxx_n, Hxx_d = split_derivs(G, Hd, Hf, time_pos)

        def _one(Hxx_like):
            pde, _, st = hjb_residual_pinn(u, ut_n, Gx_n, Hxx_like, tx[s:e], pr)
            p = torch.abs(pde.flatten().double())
            return p, st

        p_nf, st = _one(Hxx_n)
        p_nd, _ = _one(Hxx_d)

        # “phys”与“norm”在 residual 内部统一缩放，数值会接近，此处保留同口径
        acc['nf'].append(p_nf);
        acc['nd'].append(p_nd)
        acc['pf'].append(p_nf);
        acc['pd'].append(p_nd)
        for k in ['ut', 'adv', 'diff', 'ham']:
            acc[k].append(torch.as_tensor(st[k], dtype=torch.float64, device='cpu'))

    out = {}
    for tag, key in [('mae_norm_full', 'nf'), ('mae_norm_diag', 'nd'),
                     ('mae_phys_full', 'pf'), ('mae_phys_diag', 'pd')]:
        p_all = torch.cat(acc[key], dim=0)
        out[tag] = {'mae': float(p_all.mean().cpu().item()),
                    'p95': float(torch.quantile(p_all, 0.95).cpu().item())}
    for k in ['ut', 'adv', 'diff', 'ham']:
        out[k] = float(torch.stack(acc[k]).mean().item())

    # 边界误差（按原口径：直接比较网络输出与 g(x)）
    tb = pr.sample_boundary(max(B // 4, 8192))
    tbn = pr.normalize_tx(tb)
    u_b, _, _ = net.derivatives_shop(tbn)
    target_b = pr.boundary_val(tb)
    out['bc_mae'] = float(torch.mean(torch.abs(u_b - target_b)).cpu().item())

    # 还原 ansatz 标志
    pr.USE_TERMINAL_ANSATZ = orig_flag
    return out


# --------- 自动判别 ----------
@torch.no_grad()
def auto_detect_and_eval(pr, net, B, center, center_mode, pilotB, chunk, device):
    # 采样
    if center < 1.0 and center_mode == 'sample':
        tx_p, txn_p = sample_center_box(pr, pilotB, center)
    else:
        tx_p = pr.sample_interior(pilotB)
        txn_p = pr.normalize_tx(tx_p)
        if center < 1.0 and center_mode == 'clamp':
            txn_p = txn_p.clone();
            txn_p[:, 1:] = txn_p[:, 1:].clamp_(-center, center)
    tx_p, txn_p = tx_p.to(device), txn_p.to(device)

    cand = []
    for time_pos in ("first", "last"):
        for ansatz in (True, False):
            out = eval_fixed(pr, net, tx_p, txn_p, time_pos=time_pos, use_ansatz=ansatz,
                             chunk=min(chunk, pilotB), device=device)
            cand.append(((time_pos, ansatz), out['mae_norm_full']['mae']))
    cand.sort(key=lambda z: z[1])
    (best_time_pos, best_ansatz), best_mae = cand[0]
    print(f"[AUTO] best combo: time_pos={best_time_pos}, ansatz={best_ansatz}  (pilot MAE={best_mae:.3e})")

    # 正式全量
    if center < 1.0 and center_mode == 'sample':
        tx, txn = sample_center_box(pr, B, center)
    else:
        tx = pr.sample_interior(B);
        txn = pr.normalize_tx(tx)
        if center < 1.0 and center_mode == 'clamp':
            txn = txn.clone();
            txn[:, 1:] = txn[:, 1:].clamp_(-center, center)
    tx, txn = tx.to(device), txn.to(device)

    out = eval_fixed(pr, net, tx, txn, time_pos=best_time_pos, use_ansatz=best_ansatz,
                     chunk=chunk, device=device)
    out['_auto'] = {'time_pos': best_time_pos, 'ansatz': best_ansatz, 'pilot_mae': best_mae}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--B', type=int, default=200000)
    ap.add_argument('--seed', type=int, default=123)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--npz_tag', default=None)
    ap.add_argument('--center', type=float, default=1.0)
    ap.add_argument('--chunk', type=int, default=32768)
    ap.add_argument('--center_mode', choices=['sample', 'clamp'], default='sample')
    ap.add_argument('--pilotB', type=int, default=50000, help='自动判别用小批量')
    args = ap.parse_args()

    torch.manual_seed(args.seed);
    np.random.seed(args.seed)
    device = torch.device(args.device if (torch.cuda.is_available() or args.device == 'cpu') else 'cpu')

    # 读 ckpt & 复原结构
    sd = torch.load(args.ckpt, map_location='cpu')
    state = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd

    # === FIX: 同时读取 r0 (左边界秩) ===
    D, Ni, ranks, r0 = parse_ttn_spec_from_state(state)
    print(f"[DEBUG] D={D}  feature_dim={Ni}  ranks={ranks}  r0={r0}")

    # 初始化网络 (默认 r0=1)
    net = AdaptiveTTN(D, Ni, ranks, hidden=Ni, compute_hessian=True).to(device)

    # === FIX: 如果 r0 != 1，手动修改 Core 0 的 Parameter ===
    current_r0 = net.cores[0].shape[0]
    if r0 != current_r0:
        print(f"[PATCH] Correcting Core 0 left rank: {current_r0} -> {r0}")
        # 提取当前 core 0 的形状 (r_old, Ni, r_right)
        _, _, r_right = net.cores[0].shape
        # 替换为正确形状的 Parameter (值无所谓，马上会被 load_state_dict 覆盖)
        net.cores[0] = nn.Parameter(torch.zeros(r0, Ni, r_right, dtype=torch.float64, device=device))

    net = net.eval()

    # 加载权重
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing or unexpected:
        print("[WARN] load_state_dict 非严格匹配：")
        print("  missing   :", missing)
        print("  unexpected:", unexpected)

    # Problem（d = D-1）
    pr = Problem(dimensions=D - 1, device=args.device, npz_tag=args.npz_tag)

    out = auto_detect_and_eval(pr, net, B=args.B, center=args.center, center_mode=args.center_mode,
                               pilotB=args.pilotB, chunk=args.chunk, device=device)

    print("\n==== 4-way PDE residuals (↓更好) ====\n")
    for k in ['mae_norm_full', 'mae_norm_diag', 'mae_phys_full', 'mae_phys_diag']:
        print(f" {k:>13s} : mae={out[k]['mae']:.9e}  p95={out[k]['p95']:.9e}")
    print(f"BC_MAE          : {out['bc_mae']:.9e}\n")

    best_key = min(['mae_norm_full', 'mae_norm_diag', 'mae_phys_full', 'mae_phys_diag'],
                   key=lambda z: out[z]['mae'])
    print("---- Best Variant ----")
    print(f"{best_key} : mae={out[best_key]['mae']:.9e}, p95={out[best_key]['p95']:.9e}")
    print(f"components(avg) ut={out['ut']:.3e}, adv={out['adv']:.3e}, diff={out['diff']:.3e}, ham={out['ham']:.3e}")
    print(f"[AUTO] chosen → time_pos={out['_auto']['time_pos']}, ansatz={out['_auto']['ansatz']}, "
          f"pilot_mae={out['_auto']['pilot_mae']:.3e}")


if __name__ == "__main__":
    main()
