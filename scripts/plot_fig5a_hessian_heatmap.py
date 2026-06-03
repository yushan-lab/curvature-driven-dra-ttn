import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.patches as patches
import pandas as pd
import os
import re
import sys

from _bootstrap import REPO_ROOT

# ==========================================
# 0. 尝试导入项目文件 (确保在根目录运行)
# ==========================================
try:
    from dra_ttn import AdaptiveTTN
    from problem import Problem
except ImportError:
    print("Error: 找不到 dra_ttn.py 或 problem.py。")
    print("请确保将此脚本放在与 dra_ttn.py 同级的项目根目录下运行。")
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
    'savefig.bbox': 'tight',
    'figure.dpi': 300,
})

# ==========================================
# 2. 核心配置参数
# ==========================================
CKPT_PATH = REPO_ROOT / "results" / "dra_final" / "final.pt"
NPZ_TAG = "ff5_2005_2025_dyn"  # 必须与训练时一致
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 4096  # 采样点数
FACTORS = ['Mkt', 'SMB', 'HML', 'RMW', 'CMA']


# ==========================================
# 3. 加载模型 (Load Model)
# ==========================================
def load_model():
    print(f"[INFO] Loading model from {CKPT_PATH}...")
    if not os.path.exists(CKPT_PATH):
        raise FileNotFoundError(f"找不到模型文件: {CKPT_PATH}")

    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    state = ckpt['model']

    # 解析 TTN 结构
    core_keys = sorted([k for k in state.keys() if k.startswith("cores.")],
                       key=lambda x: int(re.findall(r'\d+', x)[0]))
    c0 = state[core_keys[0]]
    r0, Ni = c0.shape[0], c0.shape[1]
    ranks = [state[k].shape[2] for k in core_keys]
    D = len(core_keys)

    print(f"[INFO] Model Structure: D={D}, r0={r0}, Ranks={ranks}")

    # 初始化网络
    net = AdaptiveTTN(D, Ni, ranks, hidden=Ni, compute_hessian=True).to(DEVICE)

    # 修正 r0 形状 (以防 checkpoint 中的 r0 与初始化不一致)
    if r0 != 1:
        _, _, r_right = net.cores[0].shape
        net.cores[0] = torch.nn.Parameter(torch.zeros(r0, Ni, r_right, dtype=torch.float64, device=DEVICE))

    net.load_state_dict(state, strict=True)
    net.eval()
    return net, D


# ==========================================
# 4. 计算 Hessian 能量 (Compute Energy)
# ==========================================
def compute_hessian_energy(net, D):
    print(f"[INFO] Initializing Problem environment ({NPZ_TAG})...")
    pr = Problem(dimensions=D - 1, device=DEVICE, npz_tag=NPZ_TAG)

    print(f"[INFO] Sampling {BATCH_SIZE} points and computing Hessian...")
    # 采样内部点
    tx = pr.sample_interior(BATCH_SIZE).to(DEVICE)
    txn = pr.normalize_tx(tx)

    # 前向传播获取 Hessian
    # derivatives_shop_full 返回: u, grad, Hdiag, Hfull
    # 我们只需要 Hfull (B, D, D)，其中 index 0 是时间，1..5 是空间
    _, _, _, H_full = net.derivatives_shop_full(txn)

    # 提取空间部分 (B, 5, 5)
    H_spatial = H_full[:, 1:, 1:]

    # 计算平均交互能量矩阵 (Mean Absolute Value)
    energy_matrix = torch.mean(torch.abs(H_spatial), dim=0).cpu().detach().numpy()

    return energy_matrix


# ==========================================
# 5. 主程序：绘图 (Plotting)
# ==========================================
def main():
    # A. 准备数据
    try:
        net, D = load_model()
        H_energy = compute_hessian_energy(net, D)
    except Exception as e:
        print(f"[ERROR] {e}")
        return

    # 归一化到 [0, 1] 以便于热图展示
    H_norm = (H_energy - H_energy.min()) / (H_energy.max() - H_energy.min())

    # B. 开始绘图
    fig, ax = plt.subplots(figsize=(8, 7.5))  # 稍微高一点给 X 轴标签留位置

    # 1. 绘制热力图 (红黄蓝配色)
    # RdYlBu_r: 红色=高(Strong), 蓝色=低(Weak)
    sns.heatmap(H_norm,
                annot=True,
                fmt=".2f",
                cmap="RdYlBu_r",
                xticklabels=FACTORS,
                yticklabels=FACTORS,
                square=True,
                linewidths=1.5,  # 白色网格线宽度
                linecolor='white',  # 网格线颜色
                cbar_kws={"shrink": .8, "label": "Hessian Interaction Energy"},
                annot_kws={"size": 12, "weight": "bold", "family": "serif"},  # 数字字体
                ax=ax)

    # 2. 添加橙色高亮框 (Highlight Blocks)
    # 根据 FF5 因子理论，通常有两大块：
    # Block 1: Market & Size (Mkt, SMB) -> 左上角 2x2
    rect1 = patches.Rectangle((0, 0), 2, 2, linewidth=3, edgecolor='#e6550d', facecolor='none')
    ax.add_patch(rect1)

    # Block 2: Value/Profitability/Investment (HML, RMW, CMA) -> 右下角 3x3
    rect2 = patches.Rectangle((2, 2), 3, 3, linewidth=3, edgecolor='#e6550d', facecolor='none')
    ax.add_patch(rect2)

    # (可选) 如果你想强调 Value 和 Size 的交互 (SMB-HML)，可以加这一行：
    # rect3 = patches.Rectangle((2, 1), 1, 1, linewidth=3, edgecolor='#e6550d', facecolor='none', linestyle='--')
    # ax.add_patch(rect3)

    # 3. 调整标签位置
    ax.set_title('Hessian Interaction Energy (Physical Coupling)', pad=20)

    # 将 X 轴标签移到顶部 (模仿 Nature/Reference 风格)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')

    # 4. 保存
    plt.tight_layout()
    out_file = REPO_ROOT / 'figures' / 'fig5a_hessian_energy.pdf'
    plt.savefig(out_file, format='pdf')
    print(f"\n[SUCCESS] 图表已生成: {out_file}")
    print("请查看生成的 PDF，不仅有热图，还有橙色的聚类框将因子分成了两组。")


if __name__ == "__main__":
    main()
