# quick_residual_map.py  —  径向/时间分桶的 PDE 残差体检（与4way评测口径一致，新增 --chunk 以防 OOM）
import argparse, re, math, torch
import numpy as np
from _bootstrap import REPO_ROOT
from problem import Problem
from dra_ttn import AdaptiveTTN
from residual import hjb_residual_pinn

torch.set_default_dtype(torch.float64)

def load_net(ckpt, device='cpu'):
    sd = torch.load(ckpt, map_location=device)
    st = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    core_keys = sorted([k for k in st if k.startswith('cores.')],
                       key=lambda k: int(re.findall(r'\d+', k)[0]))
    D   = len(core_keys)
    Ni  = st[core_keys[0]].shape[1]
    rks = [st[k].shape[2] for k in core_keys]
    net = AdaptiveTTN(D, Ni, rks, hidden=Ni, compute_hessian=True).to(device).eval()
    net.load_state_dict(st, strict=False)
    return net

@torch.no_grad()
def bucket_eval(net, pr, B=200_000, nbins=6, center=None, center_mode='clip', device='cpu',
                use_ansatz=False, time_pos='first', chunk=16384):
    # 采样 + 可选中心裁剪（与 4way 一致的口径）
    tx  = pr.sample_interior(B).to(device)
    txn = pr.normalize_tx(tx)
    if center is not None:
        c = float(center)
        if center_mode == 'clip':
            txn[:, 1:] = txn[:, 1:].clamp_(-c, c)
        elif center_mode == 'sample':
            mask = (txn[:, 1:].abs() <= c).all(dim=1)
            tx, txn = tx[mask], txn[mask]
            if tx.numel() == 0:
                # 兜底：回退到 clip
                txn = pr.normalize_tx(pr.sample_interior(B).to(device))
                txn[:, 1:] = txn[:, 1:].clamp_(-c, c)

    pr.USE_TERMINAL_ANSATZ = bool(use_ansatz)
    assert time_pos == 'first', "当前仅支持 time_pos=first，与 4way 评测保持一致。"

    # 分块前向，累计标量残差与分桶特征
    P, Rvals, Tvals = [], [], []
    N = txn.size(0)
    steps = math.ceil(N / chunk)
    for i in range(steps):
        sl = slice(i*chunk, min((i+1)*chunk, N))
        txn_i = txn[sl]
        tx_i  = tx[sl]
        u, G, Hd, Hf = net.derivatives_shop_full(txn_i)
        ut_n   = G[:, :1]
        grad_n = G[:, 1:]
        Hxx_n  = Hf[:, 1:, 1:]

        pde, _, _ = hjb_residual_pinn(u, ut_n, grad_n, Hxx_n, tx_i, pr)
        p = torch.abs(pde.flatten().double())
        P.append(p)
        # 径向/时间分桶指标
        x = tx_i[:, 1:]
        r = torch.linalg.norm(x, dim=1).double()
        t = tx_i[:, :1].squeeze(-1).double() / pr.T
        Rvals.append(r); Tvals.append(t)

    p_all = torch.cat(P).cpu().numpy()
    r_all = torch.cat(Rvals).cpu().numpy()
    t_all = torch.cat(Tvals).cpu().numpy()

    def _stats(v):  # 返回 mae/p50/p95/p99
        v = np.abs(np.asarray(v))
        return dict(mae=float(v.mean()),
                    p50=float(np.percentile(v, 50)),
                    p95=float(np.percentile(v, 95)),
                    p99=float(np.percentile(v, 99)),
                    count=int(v.size))

    overall = _stats(p_all)

    # 径向分桶
    rb = []
    r_edges = np.quantile(r_all, np.linspace(0, 1, nbins+1))
    for lo, hi in zip(r_edges[:-1], r_edges[1:]):
        m = (r_all >= lo) & (r_all <= hi)
        rb.append(dict(r_lo=float(lo), r_hi=float(hi), **_stats(p_all[m])))

    # 时间分桶（按 t/T 均分）
    tb = []
    t_edges = np.linspace(t_all.min(), t_all.max(), nbins+1)
    for lo, hi in zip(t_edges[:-1], t_edges[1:]):
        m = (t_all >= lo) & (t_all <= hi)
        tb.append(dict(t_lo=float(lo), t_hi=float(hi), **_stats(p_all[m])))

    return overall, rb, tb

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt', type=str)
    ap.add_argument('--npz_tag', type=str, required=True)
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--B', type=int, default=200_000)
    ap.add_argument('--nbins', type=int, default=6)
    ap.add_argument('--center', type=float, default=None)
    ap.add_argument('--center_mode', type=str, default='clip', choices=['clip','sample'])
    ap.add_argument('--use_ansatz', action='store_true', default=False)
    ap.add_argument('--time_pos', type=str, default='first')
    ap.add_argument('--chunk', type=int, default=16384)
    args = ap.parse_args()

    device = torch.device(args.device if (torch.cuda.is_available() or args.device == 'cpu') else 'cpu')
    net = load_net(args.ckpt, device=device)
    pr  = Problem(dimensions=net.D-1, device=args.device, npz_tag=args.npz_tag)

    overall, rb, tb = bucket_eval(net, pr, B=args.B, nbins=args.nbins,
                                  center=args.center, center_mode=args.center_mode,
                                  device=device, use_ansatz=args.use_ansatz,
                                  time_pos=args.time_pos, chunk=args.chunk)
    print(f"\n[OVERALL] {overall}\n")
    print("[RADIUS BUCKETS]")
    for r in rb: print(r)
    print("\n[TIME BUCKETS (t/T)]")
    for t in tb: print(t)

if __name__ == "__main__":
    main()

