# analyze_economic.py
# 论文第6章：经济学解释 (Economic Interpretation)
# 产出：策略曲线图 (Fig 6)、弹性表 (Jacobian)、情景表

import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import re

from _bootstrap import REPO_ROOT
from dra_ttn import AdaptiveTTN
from problem import Problem

# 设置绘图风格 (论文级)
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'lines.linewidth': 2.5,
    'figure.dpi': 300
})

# ==== 1. 基础配置 ====
CKPT_PATH = REPO_ROOT / 'results' / 'dra_final' / 'best.pt'
NPZ_TAG = 'ff5_2005_2025_dyn'  # 必须与训练一致
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def load_model_and_problem():
    print(f"[INFO] Loading {CKPT_PATH} ...")
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    state = ckpt['model']

    # 解析结构
    core_keys = sorted([k for k in state.keys() if k.startswith("cores.")],
                       key=lambda x: int(re.findall(r'\d+', x)[0]))
    D = len(core_keys)
    c0 = state[core_keys[0]]
    r0, Ni = c0.shape[0], c0.shape[1]
    ranks = [state[k].shape[2] for k in core_keys]

    print(f"[INFO] Network Structure: Ranks={ranks}, r0={r0}")

    # 初始化模型
    net = AdaptiveTTN(D, Ni, ranks, hidden=Ni, compute_hessian=True).to(DEVICE)

    # 修正 r0
    if r0 != 1:
        _, _, r_right = net.cores[0].shape
        net.cores[0] = torch.nn.Parameter(torch.zeros(r0, Ni, r_right, dtype=torch.float64, device=DEVICE))

    net.load_state_dict(state, strict=True)
    net.eval()

    # 初始化问题 (获取 mu, Sigma, gamma 等)
    pr = Problem(dimensions=D - 1, device=DEVICE, npz_tag=NPZ_TAG)
    return net, pr


# ==== 2. 核心计算逻辑 (对应 6.1 设定) ====
def compute_optimal_policy(net, pr, x_phys):
    """
    根据公式 pi* = (1/gamma) * D(x) * grad_u(x) 计算最优策略
    x_phys: (B, d) 物理坐标 (不含 t)
    """
    B = x_phys.shape[0]
    t = torch.zeros(B, 1, device=DEVICE, dtype=torch.float64)  # t=0
    tx = torch.cat([t, x_phys], dim=1)  # (B, 1+d)

    # 归一化并求导
    txn = pr.normalize_tx(tx)
    u, G_norm, _, H_norm = net.derivatives_shop_full(txn)

    # 提取空间梯度 (去除时间维)
    # G_norm shape: (B, 1+d). Index 0 is t, 1..d is x.
    grad_norm_x = G_norm[:, 1:]  # (B, d)

    # 坐标变换：链式法则恢复物理梯度
    # nabla_x u = nabla_txn u * (d_txn / d_x)
    # s_x_vec 是归一化系数: 2 / (max - min)
    scale_vec = pr.s_x_vec.unsqueeze(0)  # (1, d)
    grad_phys_x = grad_norm_x * scale_vec  # (B, d)

    # 获取 D(x) = Diffusivity Matrix
    # D(x) shape (B, d, d)
    D_x = pr.D_matrix(x_phys)

    # 计算策略 pi* = (1/gamma) * D(x) @ grad_phys_x
    # grad_phys_x is (B, d), need (B, d, 1) for matmul
    gamma = pr.RISK_AVERSION

    # Matrix-Vector Multiplication: (B, d, d) @ (B, d, 1) -> (B, d, 1)
    pi_star = (1.0 / gamma) * torch.bmm(D_x, grad_phys_x.unsqueeze(-1))

    return pi_star.squeeze(-1), grad_phys_x, H_norm  # Return (B, d)


# ==== 3. 任务 A: 画图 (HML 扫描) (对应 6.2) ====
def plot_policy_vs_HML(net, pr):
    print("\n[Task 6.2] Generating Policy vs HML Plot...")

    # 确定 HML 的范围 (HML是第3个因子，index=2)
    # Problem通常会设定 range 为 +/- k sigma
    idx_HML = 2
    sigma_HML = np.sqrt(pr.Sigma[idx_HML, idx_HML].item())

    N_points = 100
    hml_grid = torch.linspace(-2.5 * sigma_HML, 2.5 * sigma_HML, N_points, device=DEVICE)

    # 构造输入：其他因子为 0
    x_scan = torch.zeros(N_points, pr.d, device=DEVICE, dtype=torch.float64)
    x_scan[:, idx_HML] = hml_grid

    # 计算策略
    pi, _, _ = compute_optimal_policy(net, pr, x_scan)

    # 提取数据绘图
    hml_np = hml_grid.cpu().numpy()
    pi_np = pi.cpu().detach().numpy()

    # 因子名称 (FF5)
    factors = ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA']

    plt.figure(figsize=(8, 6))

    # 绘制 Mkt (市场风险) 和 SMB (规模风险) 对 HML 的响应
    plt.plot(hml_np, pi_np[:, 0], label=f'Market ({factors[0]}) Exposure', color='#d62728')  # Red
    plt.plot(hml_np, pi_np[:, 1], label=f'Size ({factors[1]}) Exposure', color='#1f77b4', linestyle='--')  # Blue dashed
    plt.plot(hml_np, pi_np[:, 2], label=f'Value ({factors[2]}) Exposure', color='grey', linestyle=':',
             alpha=0.6)  # HML自身

    # 标注 0 点
    plt.axvline(0, color='black', linewidth=0.8, alpha=0.5)
    plt.axhline(0, color='black', linewidth=0.8, alpha=0.5)

    # 阴影区域 (95% 概率区间)
    plt.axvspan(-2 * sigma_HML, 2 * sigma_HML, color='yellow', alpha=0.1, label='95% Confidence Interval')

    plt.title('Fig 6: Optimal Policy Adjustment under Style Switching (HML)', fontsize=14, fontweight='bold')
    plt.xlabel('HML Factor Level (Value vs Growth)', fontsize=12)
    plt.ylabel(r'Optimal Position Weight ($\pi^*$)', fontsize=12)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig6_policy_vs_HML.png')
    print("[OK] Saved fig6_policy_vs_HML.png")

    # 保存 CSV 供后续使用
    df = pd.DataFrame(pi_np, columns=factors)
    df['HML_Level'] = hml_np
    df.to_csv('policy_vs_hml_data.csv', index=False)


# ==== 4. 任务 B: 局部弹性 (Jacobian) (对应 6.3) ====
def compute_local_elasticity(net, pr):
    print("\n[Task 6.3] Computing Local Linear Response (Jacobian)...")

    # 在 x=0 处计算
    x0 = torch.zeros(1, pr.d, device=DEVICE, dtype=torch.float64)

    # 获取归一化 Hessian (包含 t, 所以是 6x6)
    t = torch.zeros(1, 1, device=DEVICE)
    tx = torch.cat([t, x0], dim=1)
    txn = pr.normalize_tx(tx)
    _, _, _, H_norm = net.derivatives_shop_full(txn)  # (1, 6, 6)

    # 提取空间 Hessian H_xx (5x5) -> H_norm[0, 1:, 1:]
    H_xx_norm = H_norm[0, 1:, 1:]

    # 恢复物理 Hessian
    # H_phys = S * H_norm * S
    s = pr.s_x_vec  # (d,)
    S_mat = torch.diag(s)
    H_phys = S_mat @ H_xx_norm @ S_mat

    # 计算 Jacobian J = (1/gamma) * D(0) * H_phys
    D0 = pr.D_matrix(x0)[0]  # (d, d)
    gamma = pr.RISK_AVERSION

    J = (1.0 / gamma) * (D0 @ H_phys)

    # 导出 (i) Jacobian Matrix
    factors = ['Mkt', 'SMB', 'HML', 'RMW', 'CMA']
    df_J = pd.DataFrame(J.cpu().detach().numpy(), index=[f'd_pi_{f}' for f in factors],
                        columns=[f'd_{f}' for f in factors])
    df_J.to_csv('policy_jacobian_t0.csv')
    print("[OK] Saved policy_jacobian_t0.csv")
    print(df_J)

    # 导出 (ii) Elasticity per 1-sigma shock
    # 将 J 的每一列乘以对应的 sigma
    sigmas = torch.sqrt(torch.diag(pr.Sigma))
    Elasticity = J * sigmas.unsqueeze(0)  # Broadcasting: column-wise mult

    df_E = pd.DataFrame(Elasticity.cpu().detach().numpy(), index=[f'Change_in_{f}' for f in factors],
                        columns=[f'Shock_to_{f}' for f in factors])
    df_E.to_csv('policy_elasticity_per1sigma.csv')
    print("[OK] Saved policy_elasticity_per1sigma.csv")


# ==== 5. 任务 C: 三个代表性场景 (对应 6.4) ====
def compute_scenarios(net, pr):
    print("\n[Task 6.4] Computing 3 Representative Scenarios...")

    idx_HML = 2
    sigma_HML = np.sqrt(pr.Sigma[idx_HML, idx_HML].item())

    scenarios = {
        'Growth_Dominated': -2.0 * sigma_HML,
        'Neutral': 0.0,
        'Value_Dominated': 2.0 * sigma_HML
    }

    results = []
    for name, val in scenarios.items():
        x = torch.zeros(1, pr.d, device=DEVICE, dtype=torch.float64)
        x[:, idx_HML] = val

        pi, _, _ = compute_optimal_policy(net, pr, x)
        pi_np = pi.cpu().detach().numpy()[0]

        res = {'Scenario': name, 'HML_Val': val}
        for i, f in enumerate(['Mkt', 'SMB', 'HML', 'RMW', 'CMA']):
            res[f] = pi_np[i]
        results.append(res)

    df = pd.DataFrame(results)
    df = df.set_index('Scenario')
    df.to_csv('policy_scenarios.csv')
    print("[OK] Saved policy_scenarios.csv")
    print(df)


def main():
    net, pr = load_model_and_problem()

    # 6.2 画图
    plot_policy_vs_HML(net, pr)

    # 6.3 局部敏感度
    compute_local_elasticity(net, pr)

    # 6.4 场景表
    compute_scenarios(net, pr)

    print("\n=== 所有经济学解释分析完成！ ===")


if __name__ == "__main__":
    main()
