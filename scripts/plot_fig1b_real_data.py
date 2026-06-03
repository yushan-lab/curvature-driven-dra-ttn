import matplotlib.pyplot as plt
import matplotlib


# ==========================================
# 1. 论文统一风格配置 (Paper Style Config)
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


# ==========================================
# 2. 统一颜色与命名映射 (Single Source of Truth)
# ==========================================
# 只要改这里，所有图的颜色和名字都会同步变
MODEL_CONFIG = {
    'MLP': {
        'name': 'MLP (SIREN)',
        'color': '#7f7f7f',  # 灰色
        'style': ':',  # 点线
        'width': 2.5
    },
    'r16': {
        'name': 'Static TTN (r=16)',
        'color': '#1f77b4',  # 蓝色
        'style': '--',  # 虚线
        'width': 2.0
    },
    'r32': {
        'name': 'Static TTN (r=32)',
        'color': '#ff7f0e',  # 橙色
        'style': '--',
        'width': 2.0
    },
    'r48': {
        'name': 'Static TTN (r=48)',
        'color': '#2ca02c',  # 绿色
        'style': '--',
        'width': 2.0
    },
    'Ours': {
        'name': 'DRA-TTN (Ours)',
        'color': '#d62728',  # 红色
        'style': '-',  # 实线
        'width': 3.5  # 加粗以突出
    }
}

import matplotlib.pyplot as plt
import pandas as pd

# [在此处插入上面的 set_paper_style 和 MODEL_CONFIG 代码]
set_paper_style()


def main():
    # 数据准备
    data = [
        {'key': 'MLP', 'steps': 11950, 'reached': True},
        {'key': 'r16', 'steps': 20000, 'reached': False},  # 没达到
        {'key': 'r32', 'steps': 250, 'reached': True},
        {'key': 'r48', 'steps': 300, 'reached': True},
        {'key': 'Ours', 'steps': 100, 'reached': True}
    ]

    names = [MODEL_CONFIG[d['key']]['name'] for d in data]
    steps = [d['steps'] for d in data]
    colors = [MODEL_CONFIG[d['key']]['color'] for d in data]

    fig, ax = plt.subplots(figsize=(8, 6))

    # 绘制柱状图 (Log Scale)
    bars = ax.bar(names, steps, color=colors, width=0.6, alpha=0.85, edgecolor='black', linewidth=1)

    # 处理 "Static TTN (r=16)" 没达到目标的情况 (加斜线阴影)
    bars[1].set_hatch('//')
    bars[1].set_alpha(0.3)

    # 标注数值
    for bar, d in zip(bars, data):
        height = bar.get_height()
        if not d['reached']:
            ax.text(bar.get_x() + bar.get_width() / 2, height * 1.1,
                    '> 20k\n(Failed)', ha='center', va='bottom', fontsize=12, color='black')
        else:
            weight = 'bold' if d['key'] == 'Ours' else 'normal'
            # Ours 的字号大一点
            size = 16 if d['key'] == 'Ours' else 14
            ax.text(bar.get_x() + bar.get_width() / 2, height * 1.1,
                    f"{d['steps']}", ha='center', va='bottom',
                    fontsize=size, fontweight=weight)

    ax.set_yscale('log')
    ax.set_ylabel('Training Steps to Target (Log Scale)')
    ax.set_title(r'Time-to-Target Efficiency (MAE $\leq$ 0.005)')

    # X轴标签稍微旋转防止重叠
    plt.xticks(rotation=15, ha='right')

    # 绘制 Max Epochs 参考线
    ax.axhline(20000, color='black', linestyle='--', alpha=0.3)
    ax.text(0, 22000, 'Max Epochs limit', va='bottom', fontsize=10, color='gray')

    ax.set_ylim(50, 50000)  # 留出顶部空间给标签

    plt.tight_layout()
    plt.savefig('fig1b_efficiency.pdf', format='pdf')
    print("[OK] Generated fig1b_efficiency.pdf")


if __name__ == "__main__":
    main()