import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import ast
import os
from _bootstrap import REPO_ROOT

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
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'savefig.bbox': 'tight',
    'figure.dpi': 300,
})

RANK_CSV = REPO_ROOT / 'results' / 'dra_final' / 'rank_trace.csv'


def safe_parse(s):
    try:
        return ast.literal_eval(s)
    except:
        return [int(x) for x in str(s).split(";") if x.strip()]


def main():
    if not os.path.exists(RANK_CSV):
        print("CSV not found.")
        return

    df = pd.read_csv(RANK_CSV)
    col = 'bonds' if 'bonds' in df.columns else 'ranks'
    df['rlist'] = df[col].apply(safe_parse)
    df = df[df['rlist'].apply(len) > 0]

    if df.empty: return

    # 准备数据
    steps = df['step'].values
    matrix = np.array(df['rlist'].tolist()).T  # 转置: 行是Bond, 列是Step
    num_bonds, num_steps = matrix.shape

    # === 绘图 ===
    fig, ax = plt.subplots(figsize=(10, 5))

    # 1. 热力图 (使用 Viridis，与参考图一致)
    # vmin/vmax 控制颜色映射范围，让低秩显暗，高秩显亮
    im = ax.imshow(matrix, aspect='auto', cmap='viridis', origin='lower',
                   extent=[steps[0], steps[-1], 0, num_bonds],
                   vmin=matrix.min(), vmax=matrix.max())

    # 2. Y轴标签：映射到物理含义
    # 假设结构是 Time -> Mkt -> SMB -> HML -> RMW -> CMA -> ...
    # 根据你的参考图，Bond Index 对应的是因子间的接口
    # 这里的列表需要根据你的实际 Core 数量调整
    bond_labels = [
        't-Mkt',  # Bond 0
        'Mkt-SMB',  # Bond 1
        'SMB-HML',  # Bond 2
        'HML-RMW',  # Bond 3 (Value-Quality) -> 重点
        'RMW-CMA',  # Bond 4
        'CMA-t'  # Bond 5 (如果有的话)
    ]

    # 截取对应数量的标签
    current_labels = bond_labels[:num_bonds]

    # 设置 Y 轴刻度在格子的中心
    ax.set_yticks(np.arange(num_bonds) + 0.5)
    ax.set_yticklabels(current_labels)

    # 3. 添加网格线 (模仿参考图的半透明白线)
    ax.grid(False)  # 先关掉默认网格
    # 手动画垂直线和水平线
    for x in np.linspace(steps[0], steps[-1], 10):
        ax.axvline(x, color='white', alpha=0.15, linewidth=1)
    for y in range(num_bonds):
        ax.axhline(y, color='white', alpha=0.15, linewidth=1)

    # 4. 【关键】高亮框 (Highlight Box)
    # 参考图圈出了 HML-RMW 这一行 (通常是 Index 3，或者根据你的数据调整)
    # 假设我们要高亮第4行 (Index 3: HML-RMW)
    target_idx = 3
    if target_idx < num_bonds:
        # 创建一个红色矩形框
        # (x, y), width, height
        rect = patches.Rectangle((steps[0], target_idx), steps[-1] - steps[0], 1,
                                 linewidth=3, edgecolor='#ff6b6b', facecolor='none', alpha=0.9)
        ax.add_patch(rect)

        # 也可以加一个半透明填充，让它更像"选中"状态
        rect_fill = patches.Rectangle((steps[0], target_idx), steps[-1] - steps[0], 1,
                                      linewidth=0, facecolor='#ff6b6b', alpha=0.15)
        ax.add_patch(rect_fill)

    # 5. 装饰
    cbar = plt.colorbar(im, ax=ax, label='TT-Rank Size')
    cbar.outline.set_visible(False)  # 去掉色条边框，更现代

    ax.set_xlabel('Training Steps')
    ax.set_ylabel('Tensor Train Bond Index')
    ax.set_title('Dynamic Rank Evolution')

    plt.tight_layout()
    out_file = REPO_ROOT / 'figures' / 'fig3_dynamic_rank.pdf'
    plt.savefig(out_file, format='pdf')
    print(f"[OK] Generated {out_file}")


if __name__ == "__main__":
    main()
