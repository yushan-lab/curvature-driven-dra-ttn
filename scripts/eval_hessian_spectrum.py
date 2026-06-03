import argparse, re, numpy as np, torch
from torch import nn
import matplotlib.pyplot as plt
import os
from _bootstrap import REPO_ROOT

# 引用你的项目文件
# 确保 dra_ttn.py 和 problem.py 在同一目录
try:
    from problem import Problem
    from dra_ttn import AdaptiveTTN
except ImportError:
    print("Error: 找不到 dra_ttn.py 或 problem.py")

torch.set_default_dtype(torch.float64)


# ==========================================
# 1. 论文统一风格配置 (Paper Style)
# ==========================================

def set_paper_style():
    plt.style.use('seaborn-v0_8-whitegrid')  # 基础底色
    plt.rcParams.update({
        # 字体设置 (匹配 LaTeX/Times New Roman)
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif', 'serif'],
        'mathtext.fontset': 'stix',  # 公式字体风格

        # 字号设置 (保证缩小到论文里依然清晰)
        'font.size': 14,
        'axes.labelsize': 16,  # X/Y 轴标签
        'axes.titlesize': 18,  # 标题
        'xtick.labelsize': 14,  # 刻度
        'ytick.labelsize': 14,
        'legend.fontsize': 14,  # 图例

        # 线条和输出
        'lines.linewidth': 2.5,
        'axes.linewidth': 1.5,
        'grid.alpha': 0.3,  # 网格淡一点
        'savefig.bbox': 'tight',  # 自动裁切空白
        'figure.dpi': 300,  # 高清
    })




# ------- 从 checkpoint 推断 TTN 结构 -------
def parse_ttn_spec_from_state(state):
    core_keys = [k for k in state.keys() if k.startswith("cores.")]
    if not core_keys:
        raise RuntimeError("checkpoint 里没有 cores.* 参数")
    core_keys = sorted(core_keys, key=lambda k: int(re.findall(r"\d+", k)[0]))

    D = len(core_keys)
    c0_shape = state[core_keys[0]].shape  # (r0, Ni, r1)
    r0 = c0_shape[0]
    Ni = c0_shape[1]
    ranks = [state[k].shape[2] for k in core_keys]
    return D, Ni, ranks, r0


@torch.no_grad()
def collect_hessian(net, pr, B: int, center: float, chunk: int, device):
    tx = pr.sample_interior(B)  # (B, 1+d) 物理域
    txn = pr.normalize_tx(tx)  # (B, 1+d) 归一化

    if center < 1.0:
        t_n = txn[:, :1]
        x_n = txn[:, 1:].clamp_(-center, center)
        txn = torch.cat([t_n, x_n], dim=1)

    tx = tx.to(device)
    txn = txn.to(device)

    H_list = []
    for s in range(0, B, chunk):
        e = min(B, s + chunk)
        _, G, Hd, Hf = net.derivatives_shop_full(txn[s:e])
        Hxx = Hf[:, 1:, 1:]  # (b, d, d)
        H_list.append(Hxx.detach().cpu().numpy())

    H = np.concatenate(H_list, axis=0)  # (B, d, d)
    return tx.cpu().numpy(), H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="DRA-TTN 的 checkpoint 路径")
    ap.add_argument("--B", type=int, default=8192, help="采样点数")
    ap.add_argument("--chunk", type=int, default=2048, help="Batch size")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--npz_tag", default=None)
    ap.add_argument("--center", type=float, default=0.8)
    ap.add_argument("--out_prefix", default=str(REPO_ROOT / "figures" / "fig5b_hessian_spectrum"), help="输出前缀")
    args = ap.parse_args()

    # 应用风格
    set_paper_style()

    torch.manual_seed(123)
    np.random.seed(123)
    device = torch.device(args.device if (torch.cuda.is_available() or args.device == "cpu") else "cpu")

    # ------- 1. Load Model -------
    if not os.path.exists(args.ckpt):
        print(f"Error: Checkpoint not found at {args.ckpt}")
        return

    sd = torch.load(args.ckpt, map_location="cpu")
    state = sd["model"] if isinstance(sd, dict) and "model" in sd else sd

    D, Ni, ranks, r0 = parse_ttn_spec_from_state(state)
    print(f"[INFO] D={D}, feature_dim={Ni}, ranks={ranks}, r0={r0}")

    net = AdaptiveTTN(D, Ni, ranks, hidden=Ni, compute_hessian=True).to(device)

    # Patch r0
    current_r0 = net.cores[0].shape[0]
    if r0 != current_r0:
        _, _, r_right = net.cores[0].shape
        net.cores[0] = nn.Parameter(torch.zeros(r0, Ni, r_right, dtype=torch.float64, device=device))

    net.load_state_dict(state, strict=False)
    net.eval()

    # ------- 2. Problem -------
    pr = Problem(dimensions=D - 1, device=args.device, npz_tag=args.npz_tag)

    # ------- 3. Collect & Sort Hessian -------
    _, H = collect_hessian(net, pr, args.B, args.center, args.chunk, device)
    B, d, _ = H.shape
    H_flat = H.reshape(B, d * d)
    kappa = np.linalg.norm(H_flat, axis=1)

    order = np.argsort(kappa)
    idx_lo = int(0.10 * B)
    idx_med = int(0.50 * B)
    idx_hi = int(0.90 * B)

    i_lo, i_med, i_hi = order[idx_lo], order[idx_med], order[idx_hi]

    print(f"[INFO] kappa: low={kappa[i_lo]:.2e}, mid={kappa[i_med]:.2e}, high={kappa[i_hi]:.2e}")

    def spectrum(idx):
        eig = np.linalg.eigvalsh(H[idx])
        spec = np.sort(np.abs(eig))[::-1]
        return eig, spec

    _, spec_lo = spectrum(i_lo)
    _, spec_mid = spectrum(i_med)
    _, spec_hi = spectrum(i_hi)

    # ------- 4. Plotting (Style Match) -------
    fig, ax = plt.subplots(figsize=(8, 6))  # 稍微调大一点画布

    x = np.arange(1, d + 1)

    # 使用统一配色: 蓝/橙/绿
    # markersize=8 让点更清晰
    ax.semilogy(x, spec_lo, "o-", color='#1f77b4', markersize=8, label="Low Curvature (Q10)")
    ax.semilogy(x, spec_mid, "s-", color='#ff7f0e', markersize=8, label="Median Curvature (Q50)")  # 方块点
    ax.semilogy(x, spec_hi, "^-", color='#2ca02c', markersize=8, label="High Curvature (Q90)")  # 三角点

    ax.set_xlabel("Eigenvalue Index (Sorted)")
    ax.set_ylabel("Magnitude of Eigenvalues")
    ax.set_title("Fig 5B: Local Hessian Spectra at Representative States")

    # 图例样式
    ax.legend(frameon=True, edgecolor='black', fancybox=False, framealpha=1.0)

    # 强制整数刻度 (Eigenvalue index 是整数)
    import matplotlib.ticker as ticker
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    plt.tight_layout()
    pdf_path = args.out_prefix + ".pdf"
    fig.savefig(pdf_path, format='pdf')  # 强制输出 PDF
    print(f"[OK] Saved figure -> {pdf_path}")


if __name__ == "__main__":
    main()
