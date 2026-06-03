# python
import pandas as pd
import matplotlib.pyplot as plt
import ast
import numpy as np
from _bootstrap import REPO_ROOT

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

COLOR_CURVATURE = '#1f77b4'
COLOR_RANK = '#d62728'

CSV_PATH = REPO_ROOT / "results" / "dra_final" / "rank_trace.csv"
MAX_STEP = 5000  # 只看前 5000 步
SMOOTH_WINDOW = 4  # 缩小平滑窗口以保留更多细节

def parse_avg_rank(s):
    try:
        if '[' in str(s):
            lst = ast.literal_eval(s)
        else:
            lst = [int(x) for x in str(s).split(';') if x.strip()]
        return np.mean(lst)
    except:
        return np.nan

def main():
    try:
        df = pd.read_csv(CSV_PATH)
    except:
        print(f"File not found: {CSV_PATH}")
        return

    col_rank = 'bonds' if 'bonds' in df.columns else 'ranks'
    df['avg_rank'] = df[col_rank].apply(parse_avg_rank)
    df = df.dropna(subset=['avg_rank']).sort_values('step')

    # 只保留前 MAX_STEP 步
    df = df[df['step'] <= MAX_STEP]
    if df.empty:
        print(f"[WARN] No data <= {MAX_STEP} steps.")
        return

    # 缩小平滑窗口，画出平滑和未平滑（原始）曲线以观察细节
    df['q_smooth'] = df['q_hi'].rolling(window=SMOOTH_WINDOW, min_periods=1).mean()

    fig, ax1 = plt.subplots(figsize=(10, 5))

    ax1.set_xlabel('Training Steps')
    ax1.set_ylabel(r'Hessian Curvature ($Q_{80}$)', color=COLOR_CURVATURE, fontweight='bold')

    # 画未平滑的原始曲线（较淡）
    ax1.plot(df['step'], df['q_hi'], color=COLOR_CURVATURE, linewidth=1.0, alpha=0.35, label='_nolegend_')

    # 画平滑曲线（主要展示）
    ln1 = ax1.plot(df['step'], df['q_smooth'],
                   color=COLOR_CURVATURE,
                   label='Curvature\n(Complexity)',
                   linewidth=2.5,
                   alpha=0.95)

    ax1.tick_params(axis='y', labelcolor=COLOR_CURVATURE)
    ax1.fill_between(df['step'], 0, df['q_smooth'], color=COLOR_CURVATURE, alpha=0.1)

    ax2 = ax1.twinx()
    ax2.set_ylabel('Average TT-Rank', color=COLOR_RANK, fontweight='bold')

    ln2 = ax2.step(df['step'], df['avg_rank'], where='post',
                   color=COLOR_RANK,
                   linewidth=3.5,
                   label='Model Capacity\n(Rank)')

    ax2.tick_params(axis='y', labelcolor=COLOR_RANK)
    r_max = df['avg_rank'].max()
    ax2.set_ylim(top=r_max * 1.15)

    # 把 x 轴限制在 0..MAX_STEP，确保只看前 5000 步
    ax1.set_xlim(0, MAX_STEP)

    lns = ln1 + ln2
    labs = [l.get_label() for l in lns]
    ax1.legend(lns, labs,
               loc='center left',
               bbox_to_anchor=(1.12, 0.5),
               frameon=True,
               edgecolor='black',
               fancybox=False,
               framealpha=1.0)

    plt.title('Curvature-Guided Dynamic Growth (first 5000 steps)')
    plt.tight_layout()

    out_file = REPO_ROOT / 'figures' / 'fig4_curvature_right_legend_first5k.pdf'
    plt.savefig(out_file, format='pdf')
    print(f"[OK] Generated {out_file} showing steps <= {MAX_STEP}.")

if __name__ == "__main__":
    main()
