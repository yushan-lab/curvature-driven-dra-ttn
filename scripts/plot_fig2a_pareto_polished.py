import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon, FancyArrowPatch
import matplotlib.transforms as transforms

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
    'legend.fontsize': 13,
    'figure.dpi': 300,
    'savefig.bbox': 'tight'
})

# ==========================================
# 2. 数据录入
# ==========================================
data = {
    'Model': ['MLP', 'Static-r16', 'Static-r32', 'Static-r48', 'DRA-TTN'],
    'Params': [50600, 83700, 330500, 741200, 219300],
    'MAE': [3.575e-3, 5.143e-3, 3.304e-3, 4.282e-3, 3.241e-3],
    'Type': ['MLP', 'Static', 'Static', 'Over-param.', 'Ours']
}
df = pd.DataFrame(data)


def main():
    fig, ax = plt.subplots(figsize=(9, 6))

    # ==========================================
    # 3. 绘制区域阴影 (Inefficient Region)
    # ==========================================
    # 我们认为以 "Static-r16" 和 "Static-r32" 连线为界的右上方是低效区
    p1 = (83700, 5.143e-3)  # r16
    p2 = (330500, 3.304e-3)  # r32

    # 多边形填充 (Log 坐标下稍微有点变形，手动定义几个边界点)
    poly_coords = [
        p1,
        p2,
        (1.5e6, 3.304e-3),  # 向右延伸
        (1.5e6, 6.5e-3),  # 向上延伸 (右上角)
        (83700, 6.5e-3)  # 回到左上角
    ]
    poly = Polygon(poly_coords, closed=True, facecolor='#dddddd', alpha=0.3, edgecolor='none')
    ax.add_patch(poly)

    # 标注文字 "Inefficient Region"
    ax.text(8e5, 5.8e-3, "Inefficient Region", color='#888888', fontsize=12, ha='center')

    # ==========================================
    # 4. 绘制连接线 (Static 虚线)
    # ==========================================
    static_df = df[df['Model'].str.contains('Static')]
    # 连接 r16 -> r32 -> r48
    ax.plot(static_df['Params'], static_df['MAE'], color='#aaaaaa', linestyle='--', linewidth=1.5, zorder=1)

    # ==========================================
    # 5. 绘制散点 (Markers)
    # ==========================================
    # MLP (深灰方块)
    mlp = df[df['Model'] == 'MLP'].iloc[0]
    ax.scatter(mlp['Params'], mlp['MAE'], s=150, color='#666666', marker='s', label='MLP Baseline', zorder=2)

    # Static (蓝色圆形)
    static = df[df['Type'] == 'Static']
    ax.scatter(static['Params'], static['MAE'], s=180, color='#5dade2', edgecolors='white', linewidth=1.5,
               label='Static TTN', zorder=2)

    # Static-r48 (空心圆，表示过参数化/失效)
    r48 = df[df['Model'] == 'Static-r48'].iloc[0]
    ax.scatter(r48['Params'], r48['MAE'], s=180, facecolors='white', edgecolors='#5dade2', linewidth=2, linestyle='--',
               zorder=2)
    # 额外标注 r48
    ax.text(r48['Params'], r48['MAE'] + 0.0003, 'Static-r48', fontsize=11, ha='center', color='#555555')

    # DRA-TTN (红色五角星)
    dra = df[df['Model'] == 'DRA-TTN'].iloc[0]
    # 光晕效果 (底下一层半透明红圈)
    ax.scatter(dra['Params'], dra['MAE'], s=600, color='#ff4d4d', alpha=0.2, zorder=1)
    # 主体五角星
    ax.scatter(dra['Params'], dra['MAE'], s=400, color='#ff4d4d', marker='*', edgecolors='#cc0000', linewidth=1,
               label='DRA-TTN (Ours)', zorder=3)

    # ==========================================
    # 6. 标注文字 (Labels)
    # ==========================================
    # 手动微调位置
    ax.text(83700, 5.143e-3 + 0.0003, 'Static-r16', ha='left', fontsize=11)
    ax.text(330500 + 50000, 3.304e-3, 'Static-r32', ha='left', va='center', fontsize=11)

    # DRA 的标签放在下面
    ax.text(dra['Params'], dra['MAE'] - 0.0003, 'DRA-TTN (Ours)', ha='center', va='top', fontweight='bold',
            color='#cc0000')

    # ==========================================
    # 7. 红色弯曲大箭头 (The "Magic" Arrow)
    # ==========================================
    # 从 r16 指向 DRA，表示巨大的飞跃
    style = "Simple, tail_width=2, head_width=15, head_length=15"
    kw = dict(arrowstyle=style, color="#ff4d4d", alpha=0.8)

    # 起点 (r16) -> 终点 (DRA)
    # connectionstyle="arc3,rad=0.4" 控制弯曲程度
    arrow = FancyArrowPatch((88000, 5e-3), (210000, 3.4e-3),
                            connectionstyle="arc3,rad=-0.4", **kw)
    ax.add_patch(arrow)

    # 箭头旁边的文字
    ax.text(2.5e5, 4.2e-3, "Better Accuracy\n& Efficiency",
            color='#cc0000', fontsize=13, fontweight='bold', ha='left')

    # ==========================================
    # 8. 坐标轴设置
    # ==========================================
    ax.set_xscale('log')
    ax.set_yscale('log')

    # 范围微调 (留出空间给标签)
    ax.set_xlim(3e4, 1.2e6)
    ax.set_ylim(2.8e-3, 6.5e-3)

    ax.set_xlabel('Number of Parameters (Log Scale)')
    ax.set_ylabel('PDE Validation MAE (Log Scale)')
    ax.set_title('Pareto Efficiency Frontier (Accuracy vs. Parameters)')

    # 图例放左下角
    ax.legend(loc='lower left', frameon=True, edgecolor='black', framealpha=1.0)

    # 辅助网格
    ax.grid(True, which="major", ls="-", alpha=0.3)
    ax.grid(True, which="minor", ls=":", alpha=0.1)

    plt.tight_layout()
    plt.savefig('fig2a_pareto_artistic.pdf', format='pdf')
    print("[OK] Generated fig2a_pareto_artistic.pdf")


if __name__ == "__main__":
    main()