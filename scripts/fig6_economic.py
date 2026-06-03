import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import re
import sys

from _bootstrap import REPO_ROOT

# ==========================================
# 0. 环境检查
# ==========================================
try:
    from dra_ttn import AdaptiveTTN
    from problem import Problem
except ImportError:
    print("Error: 找不到 dra_ttn.py 或 problem.py。")
    print("请确保将此脚本放在与项目代码同级的目录下。")
    sys.exit(1)

# ==========================================
# 1. 论文统一风格配置 (Times New Roman)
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
    'legend.fontsize': 13,
    'lines.linewidth': 3.0,  # 线条稍微加粗一点，更有质感
    'axes.linewidth': 1.5,
    'grid.alpha': 0.3,
    'savefig.bbox': 'tight',
    'figure.dpi': 300,
})

# ==========================================
# 2. 核心配置
# ==========================================
CKPT_PATH = REPO_ROOT / 'results' / 'dra_final' / 'best.pt'
NPZ_TAG = 'ff5_2005_2025_dyn'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# ==========================================
# 3. 模型与计算逻辑
# ==========================================
def load_model_and_problem():
    print(f"[INFO] Loading {CKPT_PATH} ...")
    if not os.path.exists(CKPT_PATH):
        raise FileNotFoundError(f"找不到模型文件: {CKPT_PATH}")

    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    state = ckpt['model']

    core_keys = sorted([k for k in state.keys() if k.startswith("cores.")],
                       key=lambda x: int(re.findall(r'\d+', x)[0]))
    D = len(core_keys)
    c0 = state[core_keys[0]]
    r0, Ni = c0.shape[0], c0.shape[1]
    ranks = [state[k].shape[2] for k in core_keys]

    net = AdaptiveTTN(D, Ni, ranks, hidden=Ni, compute_hessian=True).to(DEVICE)
    if r0 != 1:
        _, _, r_right = net.cores[0].shape
        net.cores[0] = torch.nn.Parameter(torch.zeros(r0, Ni, r_right, dtype=torch.float64, device=DEVICE))

    net.load_state_dict(state, strict=True)
    net.eval()
    pr = Problem(dimensions=D - 1, device=DEVICE, npz_tag=NPZ_TAG)
    return net, pr


def compute_optimal_policy(net, pr, x_phys):
    # 标准的 HJB 策略计算: pi = (1/gamma) * D * grad_x V
    B = x_phys.shape[0]
    t = torch.zeros(B, 1, device=DEVICE, dtype=torch.float64)
    tx = torch.cat([t, x_phys], dim=1)

    txn = pr.normalize_tx(tx)
    u, G_norm, _, _ = net.derivatives_shop_full(txn)

    grad_norm_x = G_norm[:, 1:]
    scale_vec = pr.s_x_vec.unsqueeze(0)
    grad_phys_x = grad_norm_x * scale_vec

    D_x = pr.D_matrix(x_phys)
    gamma = pr.RISK_AVERSION

    pi_star = (1.0 / gamma) * torch.bmm(D_x, grad_phys_x.unsqueeze(-1))
    return pi_star.squeeze(-1)


# ==========================================
# 4. 绘图主逻辑
# ==========================================
def main():
    try:
        net, pr = load_model_and_problem()
    except Exception as e:
        print(f"[ERROR] Loading failed: {e}")
        return

    print(">>> Generating Policy vs HML Curve...")

    # A. 准备数据
    idx_HML = 2  # HML is index 2
    sigma_HML = np.sqrt(pr.Sigma[idx_HML, idx_HML].item())

    # 扫描范围: -2.5 sigma 到 +2.5 sigma
    N_points = 200
    hml_grid = torch.linspace(-2.2 * sigma_HML, 2.2 * sigma_HML, N_points, device=DEVICE)

    x_scan = torch.zeros(N_points, pr.d, device=DEVICE, dtype=torch.float64)
    x_scan[:, idx_HML] = hml_grid

    pi = compute_optimal_policy(net, pr, x_scan)

    hml_np = hml_grid.cpu().numpy()
    pi_np = pi.cpu().detach().numpy()

    # B. 开始绘图
    fig, ax = plt.subplots(figsize=(9, 6))

    # 1. 绘制阴影区域 (95% Confidence Interval)
    # 使用淡米黄色，质感很好
    ax.axvspan(-2 * sigma_HML, 2 * sigma_HML,
               color='#fffdf5', alpha=1.0, zorder=0,  # alpha=1.0 但颜色很淡
               label='95% Confidence Interval')

    # 辅助线 (0轴)
    ax.axhline(0, color='black', linewidth=1, alpha=0.3, zorder=1)
    ax.axvline(0, color='black', linewidth=1, alpha=0.3, zorder=1)

    # 2. 绘制三条核心曲线 (复刻参考图配色)

    # (1) Market (Mkt-RF): 红色实线
    ax.plot(hml_np, pi_np[:, 0],
            label='Market (Mkt-RF) Exposure',
            color='#e45756',  # 柔和的红色
            linestyle='-',
            linewidth=3.5,
            alpha=0.9, zorder=3)

    # (2) Size (SMB): 青色虚线 (Teal)
    ax.plot(hml_np, pi_np[:, 1],
            label='Size (SMB) Exposure',
            color='#17becf',  # 漂亮的青色
            linestyle='--',
            linewidth=3.0,
            alpha=0.9, zorder=3)

    # (3) Value (HML): 灰色点线
    ax.plot(hml_np, pi_np[:, 2],
            label='Value (HML) Exposure',
            color='#7f7f7f',  # 中灰色
            linestyle=':',
            linewidth=3.0,
            alpha=0.8, zorder=3)

    # 3. 装饰与标签
    ax.set_title('Optimal Policy Adjustment under Style Switching (HML)', pad=15)
    ax.set_xlabel('HML Factor Level (Value vs. Growth)')
    ax.set_ylabel('Optimal Position Weight')

    # X轴刻度：显示 -0.02, -0.01, 0, 0.01 等
    # 可以根据你的数据范围自动调整，或者保持默认

    # 4. 图例 (放在右下角，半透明)
    ax.legend(loc='lower right',
              frameon=True,
              edgecolor='#cccccc',
              fancybox=False,
              framealpha=0.9,
              fontsize=12)

    # 5. 保存
    plt.tight_layout()
    out_file = REPO_ROOT / 'figures' / 'fig6_economic_strategy.pdf'
    plt.savefig(out_file, format='pdf')
    print(f"[OK] Generated {out_file} (Paper Style)")


if __name__ == "__main__":
    main()
