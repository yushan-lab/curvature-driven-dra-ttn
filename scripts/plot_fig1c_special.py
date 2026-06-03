import os
import re
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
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
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 12,  # 图例字号稍微小一点点以容纳更多文字
    'lines.linewidth': 2.5,
    'axes.linewidth': 1.5,
    'grid.alpha': 0.3,
    'savefig.bbox': 'tight',
    'figure.dpi': 300,
})

# 统一颜色配置 (与之前的图保持一致)
MODEL_CONFIG = {
    'MLP': {'name': 'MLP (SIREN)', 'color': '#7f7f7f', 'style': ':'},  # 灰色点线
    'r32': {'name': 'Static TTN (r=32)', 'color': '#ff7f0e', 'style': '--'},  # 橙色虚线
    'Ours': {'name': 'DRA-TTN (Ours)', 'color': '#d62728', 'style': '-'}  # 红色实线
}

# 专门针对此图的参考线数值
REF_VALUES = {
    'MLP': {'val': 2.244e-2, 'key': 'MLP'},
    'r32': {'val': 9.749e-3, 'key': 'r32'}
}

LOG_FILE = REPO_ROOT / 'results' / 'dra_final' / 'log.txt'
RANK_FILE = REPO_ROOT / 'results' / 'dra_final' / 'rank_trace.csv'


# ==========================================
# 2. 数据解析函数
# ==========================================
def parse_bc_mae(log_path):
    steps, bc_maes = [], []
    if not os.path.exists(log_path): log_path += '.bak'
    if not os.path.exists(log_path): return [], []

    pat = re.compile(r"step=\s*(\d+).*?bc_mae=([0-9\.e\-\+]+)")
    with open(log_path, 'r', errors='ignore') as f:
        for line in f:
            if 'bc_mae=' in line:
                m = pat.search(line)
                if m:
                    steps.append(int(m.group(1)))
                    bc_maes.append(float(m.group(2)))

    if steps:
        df = pd.DataFrame({'step': steps, 'bc': bc_maes}).sort_values('step')
        return df['step'].values, df['bc'].values
    return [], []


def get_growth_steps(csv_path):
    if not os.path.exists(csv_path): return []
    try:
        df = pd.read_csv(csv_path)
        if 'action' in df.columns:
            grow_df = df[df['action'].astype(str).str.contains('grow', case=False, na=False)]
            return grow_df['step'].values
    except:
        pass
    return []


# ==========================================
# 3. 主绘图逻辑
# ==========================================
def main():
    steps, bc_vals = parse_bc_mae(LOG_FILE)
    grow_steps = get_growth_steps(RANK_FILE)

    if len(steps) == 0:
        print("Error: No data found.")
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    # A. 画参考线 (先画，作为背景)
    for ref_key, data in REF_VALUES.items():
        cfg = MODEL_CONFIG[data['key']]
        label_text = f"{cfg['name']} (Final: {data['val']:.3e})"
        ax.axhline(y=data['val'],
                   color=cfg['color'],
                   linestyle=cfg['style'],
                   linewidth=2.0,
                   alpha=0.7,
                   label=label_text)

    # B. 画 DRA 主曲线 (红色实线)
    ours_cfg = MODEL_CONFIG['Ours']
    ax.plot(steps, bc_vals,
            color=ours_cfg['color'],
            linewidth=2.5,
            alpha=0.95,
            label=ours_cfg['name'])

    # C. 画生长事件 (底部短竖线)
    # 使用金色或深黄色，避免与 r32 的橙色混淆，或者使用深一点的颜色
    growth_color = '#bcbd22'  # Olive/Gold 颜色，既明显又不抢红色风头
    for i, s in enumerate(grow_steps):
        lbl = 'Growth Event' if i == 0 else None
        ax.axvline(x=s, ymin=0, ymax=0.06,
                   color=growth_color,
                   linestyle='-',
                   linewidth=2,
                   alpha=1.0,
                   label=lbl)

    # D. 标注 (Annotation) - 保持原来的逻辑，但美化样式
    if len(grow_steps) > 0:
        # 找一个典型峰值
        target_idx = 1 if len(grow_steps) > 1 else 0
        g_step = grow_steps[target_idx]
        mask = (steps >= g_step) & (steps <= g_step + 1000)

        if mask.any():
            local_idx = np.argmax(bc_vals[mask])
            peak_step = steps[mask][local_idx]
            peak_val = bc_vals[mask][local_idx]

            # 1. Growth Perturbation (黑色箭头)
            ax.annotate('Growth Perturbation',
                        xy=(peak_step, peak_val),
                        xytext=(peak_step + 1200, peak_val * 1.5),
                        arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=8),
                        fontsize=12, fontweight='bold', color='black')

            # 2. Safety Belt Recovery (绿色箭头，表示恢复/安全)
            recover_mask = (steps > peak_step) & (steps <= peak_step + 1500)
            if recover_mask.any():
                rec_step = steps[recover_mask][-1]
                rec_val = bc_vals[recover_mask][-1]

                # 绿色使用标准科研绿
                safe_color = '#2ca02c'
                ax.annotate('Safety Belt Recovery',
                            xy=(rec_step, rec_val),
                            xytext=(peak_step + 3500, peak_val * 0.6),
                            arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=.3",
                                            color=safe_color, lw=2.5),
                            fontsize=12, fontweight='bold', color=safe_color)

    # E. 坐标轴与布局
    ax.set_yscale('log')

    # 调整 Y 轴范围以容纳标注
    y_max_val = max(bc_vals)
    ax.set_ylim(top=y_max_val * 2.5)  # 顶部多留点白
    ax.set_ylim(bottom=5e-3)  # 底部截断点

    ax.set_xlim(left=-500, right=21000)

    ax.set_xlabel('Training Steps')
    ax.set_ylabel('Boundary Condition MAE (Log Scale)')
    ax.set_title('Boundary Compliance & Stability Dynamics')

    # 图例：放在右上角，带边框
    ax.legend(loc='upper right',
              frameon=True,
              edgecolor='black',
              fancybox=False,
              framealpha=1.0)

    plt.tight_layout()
    out_file = REPO_ROOT / 'figures' / 'fig1c_boundary_dynamics.pdf'
    plt.savefig(out_file, format='pdf')
    print(f"[OK] Generated {out_file} (Consistent Paper Style)")


if __name__ == "__main__":
    main()
