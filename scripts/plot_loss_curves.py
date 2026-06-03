# plot_loss_curves.py
import argparse, pandas as pd, matplotlib.pyplot as plt

def load(path):
    df = pd.read_csv(path)
    if "step" not in df.columns: raise ValueError(f"{path} missing 'step'")
    # 选 val_mae；若为空就退回训练 loss
    y = "val_mae" if df["val_mae"].notna().any() else "loss"
    df = df[["step", y]].dropna()
    return df.rename(columns={y: "y"})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs=3, required=True, help="3 CSVs: DRA, StaticTTN, MLP")
    ap.add_argument("--labels", nargs=3, default=["DRA-TTN","Static-TTN","MLP"])
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--ylabel", default="VAL MAE")
    args = ap.parse_args()

    plt.figure(figsize=(7,4.5), dpi=140)
    for p,lab in zip(args.csv, args.labels):
        df = load(p)
        plt.plot(df["step"], df["y"], label=lab)
    plt.xlabel("Step"); plt.ylabel(args.ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out)
    print(f"[OK] saved {args.out}")

if __name__ == "__main__":
    main()
