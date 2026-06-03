# plot_pareto_front.py
import argparse, pandas as pd, numpy as np, matplotlib.pyplot as plt
import os, json, csv

def pick_final(csv_path):
    df = pd.read_csv(csv_path)
    df = df.sort_values("step")
    row = df.iloc[-1]
    # 优先 val_p95；若缺则用 val_mae
    y = None
    for k in ["val_p95","val_p99","val_mae","loss"]:
        if k in df.columns and pd.notna(row.get(k, np.nan)):
            y = float(row.get(k)); break
    return int(row["step"]), y

def pick_params(rank_csv):
    if not os.path.exists(rank_csv): return None
    df = pd.read_csv(rank_csv)
    df = df.sort_values("step")
    last = df.iloc[-1]
    if "param_count" in last and not pd.isna(last["param_count"]):
        return int(last["param_count"])
    # 兜底：用 ranks 粗估，不如直接返回 None
    return None

def pareto_front(points):
    # points: list of (x=params, y=metric, label)
    pts = sorted(points, key=lambda t: (t[0], t[1]))
    front = []
    best = float("inf")
    for x,y,lbl in pts:
        if y < best:
            front.append((x,y,lbl)); best = y
    return front

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--triples", nargs="+", required=True,
                    help='triples of label,val_trace.csv,rank_trace.csv; e.g. DRA,runs/A/val_trace.csv,runs/A/rank_trace.csv ...')
    ap.add_argument("-o", "--out", required=True, help="output figure path, e.g. figs/pareto_p95.png")
    ap.add_argument("--metric", choices=["val_p95","val_p99","val_mae"], default="val_p95")
    ap.add_argument("--table_out", default=None, help="optional csv to write final table")
    args = ap.parse_args()

    pts = []
    table = []
    for t in args.triples:
        label, valcsv, rankcsv = t.split(",", 2)
        step, y = pick_final(valcsv)
        if y is None: continue
        params = pick_params(rankcsv)
        pts.append((params if params is not None else -1, y, label))
        table.append({"label": label, "step": step, args.metric: y, "params": params})

    # 画散点
    plt.figure(figsize=(6.2,4.6), dpi=140)
    for x,y,lbl in pts:
        plt.scatter(x, y, s=38, label=lbl)
        plt.text(x, y, f" {lbl}", fontsize=9, va="center")
    # 前沿
    fr = pareto_front(pts)
    if len(fr) >= 2:
        xs = [x for x,_,_ in fr]; ys = [y for _,y,_ in fr]
        plt.plot(xs, ys, linestyle="--", alpha=0.7)
    plt.xlabel("Parameters")
    plt.ylabel(args.metric.upper())
    plt.tight_layout()
    plt.savefig(args.out); plt.close()

    if args.table_out:
        with open(args.table_out, "w", newline="") as fo:
            w = csv.DictWriter(fo, fieldnames=["label","step",args.metric,"params"]); w.writeheader()
            for row in table: w.writerow(row)

    print(f"[OK] saved {args.out}" + (f" and {args.table_out}" if args.table_out else ""))

if __name__ == "__main__":
    main()
