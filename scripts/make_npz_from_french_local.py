# make_npz_from_french_local.py
# Robust reader for Fama-French CSV + EW ridge drift fit with safe fallbacks
import os, argparse, io, re
import numpy as np
import pandas as pd
from typing import List, Tuple
from _bootstrap import REPO_ROOT

WANT_5 = ['Mkt-RF','SMB','HML','RMW','CMA','RF']
WANT_3 = ['Mkt-RF','SMB','HML','RF']

# ---------- utils ----------
def _canon(s: str) -> str:
    return re.sub(r'[^a-z0-9]', '', str(s).strip().lower())

def _tokens(line: str) -> List[str]:
    return [t.strip() for t in re.split(r',|\t|\s{2,}', line) if t.strip()]

def _next_is_data(lines: List[str], i: int) -> bool:
    if i+1 >= len(lines): return False
    first = lines[i+1].split(',')[0].strip()
    return bool(re.fullmatch(r'\d{6}|\d{8}', first))

def _find_header_idx(lines: List[str], want_cols: List[str]) -> int:
    want_c = [_canon(c) for c in want_cols]
    for i, ln in enumerate(lines[:400]):
        toks = _tokens(ln); toks_c = [_canon(t) for t in toks]
        if 'date' in toks_c:
            got = sum(1 for w in want_c if w in toks_c)
            if got >= 3 and _next_is_data(lines, i): return i
    for i, ln in enumerate(lines[:400]):
        if _next_is_data(lines, i): return i
    raise ValueError("在前400行找不到表头。")

def _read_ff_robust(path: str, want_cols: List[str]) -> pd.DataFrame:
    with open(path, 'r', errors='ignore') as f:
        raw = f.read()
    raw = raw.replace(';', ',')
    # 去掉常见脚注中的多余空格和制表
    lines = [ln.rstrip() for ln in raw.splitlines() if ln.strip()]
    hdr = _find_header_idx(lines, want_cols)
    csv_buf = io.StringIO("\n".join(lines[hdr:]))

    # on_bad_lines=skip 跳过尾部脚注；na_values 捕捉 FF 常见的缺失标记
    df = pd.read_csv(
        csv_buf, engine='python', sep=r',', skipinitialspace=True,
        on_bad_lines='skip',
        na_values=['-99.99','-999','-99','NaN','nan','']
    )
    df.columns = [str(c).strip() for c in df.columns]
    # 找 Date 列
    date_col = None
    for c in df.columns:
        if _canon(c) == 'date': date_col = c; break
    if date_col is None: date_col = df.columns[0]

    # 只保留像日期的行
    df = df[df[date_col].astype(str).str.fullmatch(r'\d{6}|\d{8}', na=False)].copy()

    # 解析日期
    dt = pd.to_datetime(df[date_col].astype(str), format='%Y%m%d', errors='coerce')
    if dt.isna().all():
        dt = pd.to_datetime(df[date_col].astype(str), format='%Y%m', errors='coerce')
    df = df.loc[~dt.isna()].copy()
    df.insert(0, 'Date', dt.loc[~dt.isna()].values)

    # 选择列（允许近似匹配）
    def _pick(name: str) -> str:
        name_c = _canon(name)
        for c in df.columns:
            if _canon(c) == name_c: return c
        for c in df.columns:
            if name_c in _canon(c): return c
        raise KeyError(f"未找到列：{name}")

    picks = {}
    found = []
    for nm in want_cols:
        try:
            col = _pick(nm)
            picks[nm] = col; found.append(nm)
        except KeyError:
            pass
    if len(found) < 3:
        raise ValueError(f"找到的列太少：{found}")

    use_cols = ['Date'] + [picks[nm] for nm in found]
    df = df[use_cols].copy()

    # 百分比→小数并清洗非数值
    for c in df.columns:
        if c == 'Date': continue
        s = (df[c].astype(str)
                 .str.replace('%','')
                 .str.replace(' ', '')
                 .str.replace('\u00A0',''))
        s = pd.to_numeric(s, errors='coerce')/100.0
        df[c] = s
    df = df.dropna().reset_index(drop=True)

    # 统一列名
    rename_map = {picks[nm]: nm for nm in found}
    df = df.rename(columns=rename_map).sort_values('Date').reset_index(drop=True)
    return df

def _diag_shrink(S: np.ndarray, alpha=0.2) -> np.ndarray:
    S = 0.5*(S+S.T)
    D = np.diag(np.diag(S))
    return (1.0 - alpha) * S + alpha * D

# ---------- 稳定的加权岭回归（带兜底） ----------
def _ew_ridge_affine_drift(X: np.ndarray, halflife=250, l2=1e-4) -> Tuple[np.ndarray,np.ndarray,np.ndarray,int]:
    """
    拟合 Δx_t = μ0 + M x_t + ε_t
    返回 mu0(d,), M(d,d), Sigma(d,d), valid_T
    若有效样本 T 太少，则降级为常数漂移（M=0，mu0=EWMA(Δx)）。
    """
    X = np.asarray(X, dtype=np.float64)
    mask = np.isfinite(X).all(axis=1)
    X = X[mask]
    T, d = X.shape

    # 差分
    if T >= 2:
        Y = X[1:] - X[:-1]                                  # (T-1, d)
        Phi = np.concatenate([np.ones((T-1,1)), X[:-1]], axis=1)  # (T-1, 1+d)
        Teff = T - 1
    else:
        Teff = 0

    # 权重
    if Teff > 0:
        lam = np.log(2.0)/max(1, halflife)
        w = np.exp(-lam * np.arange(Teff-1, -1, -1)).astype(np.float64)
        w = w / (w.sum() + 1e-12)
        sw = np.sqrt(w)[:, None]
    else:
        w = None; sw = None

    # —— 核心分支：样本足够 vs. 兜底 ——
    if Teff >= max(d + 10, 20):
        # 正规方程（缩放 + 岭 + 抖动 + Cholesky/solve）
        Z = sw * Phi
        R = sw * Y
        col_scale = np.maximum(np.linalg.norm(Z, axis=0), 1e-12)
        Zs = Z / col_scale[None, :]
        A = Zs.T @ Zs
        B_rhs = Zs.T @ R
        ridge = max(l2, 1e-8)
        I = np.eye(1 + d, dtype=np.float64)
        jitter = 0.0
        solved = False
        for k in range(8):
            try:
                As = A + (ridge + jitter) * I
                try:
                    L = np.linalg.cholesky(As)
                    Ytmp = np.linalg.solve(L, B_rhs)
                    Xtmp = np.linalg.solve(L.T, Ytmp)
                except np.linalg.LinAlgError:
                    Xtmp = np.linalg.solve(As, B_rhs)
                B_scaled = Xtmp
                solved = True
                break
            except np.linalg.LinAlgError:
                jitter = 10.0**(-8 + k)
        if not solved:
            B_scaled, *_ = np.linalg.lstsq(A + (ridge + 1e-1)*I, B_rhs, rcond=None)
        B = (B_scaled.T / col_scale).T
        mu0 = B[0, :].copy()
        M   = B[1:, :].T.copy()

        resid = Y - Phi @ B
        Sigma = ((w[:,None] * resid).T @ resid) / (w.sum() + 1e-12)
        Sigma = 0.5*(Sigma + Sigma.T) + 1e-8*np.eye(d)
        return mu0, M, Sigma, Teff

    else:
        # 兜底：用 EWMA(Δx) 作为常数漂移；M=0；Sigma=EW 协方差
        if Teff == 0:
            # 极端兜底：所有值都不可用，返回零漂移+单位协方差的小尺度
            d = X.shape[1] if X.ndim == 2 and X.size>0 else d
            mu0 = np.zeros(d)
            M   = np.zeros((d, d))
            Sigma = 1e-6 * np.eye(d)
            return mu0, M, Sigma, Teff

        lam = np.log(2.0)/max(1, halflife)
        w = np.exp(-lam * np.arange(Teff-1, -1, -1)).astype(np.float64)
        w = w / (w.sum() + 1e-12)
        mu0 = (w[:,None] * Y).sum(axis=0) / (w.sum() + 1e-12)
        M   = np.zeros((d, d))
        resid = Y - mu0[None, :]
        Sigma = ((w[:,None] * resid).T @ resid) / (w.sum() + 1e-12)
        Sigma = _diag_shrink(0.5*(Sigma+Sigma.T) + 1e-8*np.eye(d), alpha=0.2)
        return mu0, M, Sigma, Teff

# ---------- pipeline ----------
def build_npz(ff3, ff5, out=None, start=None, end=None, tag=None,
              ew_halflife=250, ridge_l2=1e-4, shrink=0.2):
    if out is None:
        out = REPO_ROOT / 'data' / 'pinn_data'
    os.makedirs(out, exist_ok=True)

    df5 = _read_ff_robust(ff5, WANT_5)
    df3 = _read_ff_robust(ff3, WANT_3)
    df  = df5.combine_first(df3).sort_values('Date').reset_index(drop=True)

    print(f"[INFO] 原始行数（合并后）：{len(df)}")

    if start: df = df[df['Date'] >= pd.to_datetime(start)]
    if end:   df = df[df['Date'] <= pd.to_datetime(end)]
    print(f"[INFO] 日期过滤后行数：{len(df)}")

    need = ['Mkt-RF','SMB','HML','RMW','CMA']
    have = [c for c in need if c in df.columns]
    if len(have) < 5:
        raise RuntimeError(f"缺少必须列（5 因子），已有：{have}")

    # 仅取需要的列并强制转为 float
    X = df[need].apply(pd.to_numeric, errors='coerce').values.astype(np.float64)

    # 汇总清洗：丢弃非有限的行
    mask = np.isfinite(X).all(axis=1)
    X_clean = X[mask]
    print(f"[INFO] 有效行数（全列有限）：{len(X_clean)}")
    if len(X_clean) < 50:
        print("[WARN] 有效行过少，将启用兜底（常数漂移）策略。")

    # winsorize
    if len(X_clean) >= 20:
        lo, hi = np.quantile(X_clean, 0.01, axis=0), np.quantile(X_clean, 0.99, axis=0)
        X_clean = np.clip(X_clean, lo, hi)

    mu0, M, Sigma, Teff = _ew_ridge_affine_drift(X_clean, halflife=ew_halflife, l2=ridge_l2)
    if Teff < 20:
        print(f"[WARN] 有效样本 Teff={Teff} 太少：已使用降级模型（mu0=EWMA(Δx), M=0）或极限兜底。")

    Sigma = _diag_shrink(Sigma, alpha=shrink)

    suffix = f"_{tag}" if tag else ""
    out_path = os.path.join(out, f"factor_dynamics_5D{suffix}.npz")
    np.savez(out_path, mu0=mu0, M=M, Sigma=Sigma)
    print(f"[OK] 写出：{out_path}  (keys: mu0, M, Sigma)")
    print("mu0:", np.round(mu0, 6))
    print("Sigma diag:", np.round(np.diag(Sigma), 6))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--ff3', required=True)
    ap.add_argument('--ff5', required=True)
    ap.add_argument('--out', default=str(REPO_ROOT / 'data' / 'pinn_data'))
    ap.add_argument('--start', default='2005-01-01')
    ap.add_argument('--end',   default='2025-10-25')
    ap.add_argument('--tag',   default='ff5_2005_2025_dyn')
    ap.add_argument('--ew_halflife', type=int, default=250)
    ap.add_argument('--ridge_l2', type=float, default=1e-4)
    ap.add_argument('--shrink', type=float, default=0.2)
    args = ap.parse_args()
    build_npz(args.ff3, args.ff5, args.out, args.start, args.end, args.tag,
              ew_halflife=args.ew_halflife, ridge_l2=args.ridge_l2, shrink=args.shrink)

