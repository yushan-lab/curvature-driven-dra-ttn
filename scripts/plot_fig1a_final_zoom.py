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

import pandas as pd
import matplotlib.pyplot as plt
import re
import os

# [在此处插入上面的 set_paper_style 和 MODEL_CONFIG 代码]
set_paper_style()

# 文件路径映射
log_files = {
    'MLP': 'logs/MLP_baseline/log.txt',
    'r16': 'logs/Static_r16/log.txt',
    'r32': 'logs/Static_r32/log.txt',
    'r48': 'logs/Static_r48/log.txt',
    'Ours': 'logs/DRA_final/log.txt'
}


def parse_log(path):
    data = []
    # 尝试读取 .bak 文件如果原文件不存在
    if not os.path.exists(path): path += '.bak'
    if not os.path.exists(path): return pd.DataFrame()

    with open(path, 'r', errors='ignore') as f:
        for line in f:
            if 'PDE_MAE=' in line:
                try:
                    s = re.search(r'step=\s*(\d+)', line).group(1)
                    m = re.search(r'PDE_MAE=([0-9\.e\-\+]+)', line).group(1)
                    data.append({'step': int(s), 'mae': float(m)})
                except:
                    continue
    return pd.DataFrame(data)


def main():
    fig, ax = plt.subplots(figsize=(8, 6))

    # 绘制顺序：Baseline 先画，Ours 最后画(防遮挡)
    plot_order = ['MLP', 'r16', 'r32', 'r48', 'Ours']

    for key in plot_order:
        df = parse_log(log_files[key])
        if df.empty: continue

        # 平滑处理，让图更好看一点点
        df['mae_smooth'] = df['mae'].rolling(window=5, min_periods=1).mean()

        cfg = MODEL_CONFIG[key]
        ax.plot(df['step'], df['mae_smooth'],
                label=cfg['name'],
                color=cfg['color'],
                linestyle=cfg['style'],
                linewidth=cfg['width'],
                alpha=0.9)

    ax.set_yscale('log')
    ax.set_xlabel('Training Steps')
    ax.set_ylabel('PDE Validation MAE')
    ax.set_title('Learning Curves Comparison')

    # 图例样式微调
    ax.legend(frameon=True, edgecolor='black', fancybox=False, framealpha=1.0)

    ax.set_xlim(0, 20500)
    # 根据你的数据范围调整 ylim
    ax.set_ylim(2e-3, 0.5)

    plt.tight_layout()
    plt.savefig('fig1a_learning_curves.pdf', format='pdf')  # 输出 PDF
    print("[OK] Generated fig1a_learning_curves.pdf")


if __name__ == "__main__":
    main()