import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re

from _bootstrap import REPO_ROOT
from dra_ttn import AdaptiveTTN
from problem import Problem

# ==========================================
# 1. 论文统一风格配置
# ==========================================
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif', 'serif'],
    'mathtext.fontset': 'stix',
    'font.size': 14,
    'axes.labelsize': 16,
    'axes.titlesize': 18,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 14,
    'lines.linewidth': 2.5,
    'axes.linewidth': 1.5,
    'grid.alpha': 0.3,
    'savefig.bbox': 'tight',
    'figure.dpi': 300,
})

# 颜色定义
COLOR_OURS = '#d62728'  # 使用红色，因为这是 Ours 模型的特征

CKPT_PATH = REPO_ROOT / "results" / "dra_final" / "final.pt"
NPZ_TAG = "ff5_2005_2025_dyn"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 1024


def load_model():
    print(f"Loading model from {CKPT_PATH}...")
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    state = ckpt['model']

    core_keys = sorted([k for k in state.keys() if k.startswith("cores.")],
                       key=lambda x: int(re.findall(r'\d+', x)[0]))
    c0 = state[core_keys[0]]
    r0, Ni = c0.shape[0], c0.shape[1]
    ranks = [state[k].shape[2] for k in core_keys]
    D = len(core_keys)

    net = AdaptiveTTN(D, Ni, ranks, hidden=Ni, compute_hessian=True).to(DEVICE)
    if r0 != 1:
        _, _, r_right = net.cores[0].shape
        net.cores[0] = torch.nn.Parameter(torch.zeros(r0, Ni, r_right, dtype=torch.float64, device=DEVICE))
    net.load_state_dict(state, strict=True)
    net.eval()
    return net, D


def compute_hessian_eigvals(net, D):
    pr = Problem(dimensions=D - 1, device=DEVICE, npz_tag=NPZ_TAG)
    print(f"Computing Hessian on {BATCH_SIZE} points...")
    tx = pr.sample_interior(BATCH_SIZE).to(DEVICE)
    txn = pr.normalize_tx(tx)
    _, _, _, H_full = net.derivatives_shop_full(txn)
    eigvals = torch.linalg.eigvalsh(H_full)
    return eigvals.flatten().cpu().detach().numpy()


def main():
    if not os.path.exists(CKPT_PATH):
        print("Model file not found.")
        return

    net, D = load_model()
    evals = compute_hessian_eigvals(net, D)

    fig, ax = plt.subplots(figsize=(8, 5))

    # 使用 Seaborn 绘图，但指定颜色为 Ours 的红色
    sns.histplot(evals,
                 bins=50,
                 kde=True,
                 color=COLOR_OURS,
                 stat="density",
                 alpha=0.5,
                 edgecolor=None,
                 line_kws={'linewidth': 2.5},  # 加粗 KDE 曲线
                 ax=ax)

    ax.set_title('Hessian Eigenspectrum of Converged Model')
    ax.set_xlabel(r'Eigenvalues ($\lambda$)')
    ax.set_ylabel('Density')

    # 统计信息框 (统一 Serif 字体)
    max_e = np.max(evals)
    min_e = np.min(evals)

    # 构建文本框，使用等宽数字对齐
    text_str = '\n'.join((
        r'$\mathrm{Max}\ \lambda: %.2f$' % (max_e,),
        r'$\mathrm{Min}\ \lambda: %.2f$' % (min_e,)))

    props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black')
    ax.text(0.95, 0.95, text_str, transform=ax.transAxes, fontsize=14,
            verticalalignment='top', horizontalalignment='right', bbox=props)

    plt.tight_layout()
    out_file = REPO_ROOT / 'figures' / 'fig5_hessian_spectrum.pdf'
    plt.savefig(out_file, format='pdf')
    print(f"[OK] Generated {out_file} (Consistent Paper Style)")


if __name__ == "__main__":
    main()
