import argparse, pandas as pd, matplotlib.pyplot as plt
import numpy as np
import ast

def parse_r(s):
    # 适应 logs 中的 "[12, 12, 12]" 格式
    try:
        # 如果是字符串形式的列表，用 ast.literal_eval 安全解析
        if isinstance(s, str) and s.startswith("["):
            return ast.literal_eval(s)
        # 兼容分号格式
        return [int(x) for x in str(s).split(";") if len(str(x))>0]
    except:
        return []

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out_prefix", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    
    # 确保读取 bonds 列
    if "bonds" in df.columns:
        col_name = "bonds"
    elif "ranks" in df.columns:
        col_name = "ranks"
    else:
        raise ValueError("CSV中找不到 'bonds' 或 'ranks' 列")

    df["rlist"] = df[col_name].apply(parse_r)
    
    # 过滤掉解析失败的行
    df = df[df["rlist"].apply(len) > 0]

    maxd = df["rlist"].apply(len).max()
    steps = df["step"].values

    # 1. 折线图 (Lines)
    plt.figure(figsize=(10, 5), dpi=140) # 稍微调宽一点
    # 使用默认颜色循环
    prop_cycle = plt.rcParams['axes.prop_cycle']
    colors = prop_cycle.by_key()['color']
    
    for i in range(maxd):
        ys = [r[i] if i < len(r) else np.nan for r in df["rlist"]]
        # bond i 对应的是 Core i 和 Core i+1 之间的连接
        label_name = f"Bond {i+1}" 
        plt.plot(steps, ys, label=label_name, linewidth=1.5, alpha=0.8)
        
    plt.xlabel("Training Step")
    plt.ylabel("TT-Rank (Bond Dimension)")
    plt.title("Dynamic Rank Evolution (DRA-TTN)")
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.legend(ncol=6, fontsize=8, loc='upper left')
    plt.tight_layout()
    plt.savefig(args.out_prefix + "_lines.png")
    plt.close()

    # 2. 热力图 (Heatmap)
    if len(df) > 0:
        H = np.full((len(df), maxd), np.nan)
        for t_idx, r in enumerate(df["rlist"]):
            for i, val in enumerate(r): 
                H[t_idx, i] = val
        
        plt.figure(figsize=(8, 5), dpi=140)
        # 此时x轴是 Bond index, y轴是 Time (Step)
        # 转置一下：x轴=Step, y轴=Bond
        im = plt.imshow(H.T, aspect="auto", origin="lower", interpolation="nearest", 
                   extent=[steps[0], steps[-1], 0.5, maxd+0.5], cmap='viridis')
        
        plt.colorbar(im, label="Rank Size")
        plt.xlabel("Training Step")
        plt.ylabel("Bond Index (1..D-1)")
        plt.yticks(range(1, maxd+1))
        plt.title("Rank Evolution Heatmap")
        plt.tight_layout()
        plt.savefig(args.out_prefix + "_heatmap.png")
        plt.close()

    print(f"[OK] saved {args.out_prefix}_lines.png and _heatmap.png")

if __name__ == "__main__":
    main()
