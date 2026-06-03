import os
import re
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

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
COLOR_STATIC_ENV = '#1f77b4'  # 统一用蓝色代表 Static 阵营
COLOR_OURS = '#d62728'  # 统一用红色代表 Ours

LOG_DIR = 'logs'
DRA_PATH = os.path.join(LOG_DIR, 'DRA_final', 'log.txt')


def get_static_logs(base_dir):
    paths = glob.glob(os.path.join(base_dir, 'Static_r*', 'log.txt'))
    static_dict = {}
    for p in paths:
        match = re.search(r'Static_(r\d+)', p)
        if match:
            static_dict[match.group(1)] = p
    return static_dict


def parse_mae(log_path):
    steps, maes = [], []
    if not os.path.exists(log_path): log_path += '.bak'
    if not os.path.exists(log_path): return pd.DataFrame()

    pat = re.compile(r"step=\s*(\d+).*?PDE_MAE=([0-9\.e\-\+]+)", re.IGNORECASE)
    with open(log_path, 'r', errors='ignore') as f:
        for line in f:
            if 'PDE_MAE' in line or 'pde_mae' in line:
                m = pat.search(line)
                if m:
                    steps.append(int(m.group(1)))
                    maes.append(float(m.group(2)))
    if steps:
        df = pd.DataFrame({'step': steps, 'mae': maes}).sort_values('step')
        df = df[df['mae'] < 1.0]
        return df
    return pd.DataFrame()


def smooth(series, alpha=0.2):
    return series.ewm(alpha=alpha).mean()


def main():
    df_dra = parse_mae(DRA_PATH)
    static_logs = get_static_logs(LOG_DIR)

    if df_dra.empty or not static_logs:
        return

    # 对齐数据
    common_steps = df_dra['step'].values
    start_step = 5000
    start_idx = np.searchsorted(common_steps, start_step)
    x_main = common_steps[start_idx:]

    # 计算 Static Envelope (最小值包络)
    static_interpolated = []
    for name, path in static_logs.items():
        df = parse_mae(path)
        if not df.empty:
            interp_val = np.interp(x_main, df['step'], df['mae'])
            static_interpolated.append(interp_val)

    envelope_raw = np.min(np.vstack(static_interpolated), axis=0)
    y_dra_raw = df_dra['mae'].values[start_idx:]

    # 平滑
    envelope_smooth = smooth(pd.Series(envelope_raw), alpha=0.2).values
    y_dra_smooth = smooth(pd.Series(y_dra_raw), alpha=0.2).values

    # === 绘图 ===
    fig, ax = plt.subplots(figsize=(10, 6))

    # 1. Static Envelope (蓝色虚线)
    ax.plot(x_main, envelope_smooth,
            color=COLOR_STATIC_ENV,
            linestyle='--',
            linewidth=2.5,
            alpha=0.9,
            label='Static Envelope (Min)')

    # 2. DRA (红色实线)
    ax.plot(x_main, y_dra_smooth,
            color=COLOR_OURS,
            linewidth=3.0,
            alpha=0.95,
            label='DRA-TTN (Ours)')

    # 3. 填充区域 (Efficiency Gain)
    ax.fill_between(x_main, envelope_smooth, y_dra_smooth,
                    where=(envelope_smooth > y_dra_smooth),
                    color=COLOR_OURS,
                    alpha=0.1,
                    label='Efficiency Gain')

    ax.set_yscale('log')
    ax.set_ylim(2.8e-3, 6e-3)
    ax.set_xlim(start_step, 20500)

    ax.set_xlabel('Training Steps')
    ax.set_ylabel('PDE Validation MAE (Log Scale)')
    ax.set_title('Dynamic Efficiency vs. Static Envelope')

    # 图例样式
    ax.legend(loc='upper right', frameon=True, edgecolor='black', fancybox=False, framealpha=1.0)

    plt.tight_layout()
    out_file = 'fig2b_efficiency_envelope.pdf'
    plt.savefig(out_file, format='pdf')
    print(f"[OK] Generated {out_file}")


if __name__ == "__main__":
    main()