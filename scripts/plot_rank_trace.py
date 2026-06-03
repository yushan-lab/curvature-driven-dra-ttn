# plot_rank_trace.py
import argparse, pandas as pd, matplotlib.pyplot as plt
import numpy as np

def parse_r(s):
    try: return [int(x) for x in str(s).split(";") if len(str(x))>0]
    except: return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out_prefix", required=True)
    args = ap.parse_args()

    # df = pd.read_csv(args.csv)
    # df["rlist"] = df["ranks"].apply(parse_r)
    # maxd = df["rlist"].apply(len).max()
    # steps = df["step"].values

    df = pd.read_csv(args.csv)
    # 将 "ranks" 更改为 "bonds"
    df["rlist"] = df["bonds"].apply(parse_r) 
    maxd = df["rlist"].apply(len).max()
    steps = df["step"].values

    # 折线图
    plt.figure(figsize=(8,4.8), dpi=140)
    for i in range(maxd):
        ys = [r[i] if i < len(r) else np.nan for r in df["rlist"]]
        # plt.plot(steps, ys, label=f"core{i}")
        # 将 label 更改为 Core index
        plt.plot(steps, ys, label=f"Core{i+1}")
    plt.xlabel("Step"); plt.ylabel("Rank")
    plt.title("TTN Rank Trace"); plt.legend(ncol=4, fontsize=8)
    plt.tight_layout(); plt.savefig(args.out_prefix + "_lines.png"); plt.close()

    # 热力图（步骤 × 核）
    H = np.full((len(df), maxd), np.nan)
    for t,r in enumerate(df["rlist"]):
        for i,val in enumerate(r): H[t,i] = val
    plt.figure(figsize=(7,4.6), dpi=140)
    plt.imshow(H.T, aspect="auto", origin="lower", interpolation="nearest")
    plt.xlabel("Step idx"); plt.ylabel("Core index")
    plt.colorbar(label="Rank")
    plt.title("TTN Rank Heatmap")
    plt.tight_layout(); plt.savefig(args.out_prefix + "_heatmap.png"); plt.close()

    print(f"[OK] saved {args.out_prefix}_lines.png and _heatmap.png")

if __name__ == "__main__":
    main()
