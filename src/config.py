# config.py  —— 问题与数据配置（FF5）
import numpy as np

PROBLEM_CONFIG = {
    # 时间与风险参数
    'T': 252.0,                 # 交易日一年
    'RISK_FREE_RATE': 0.0,
    'RISK_AVERSION': 4.0,

    # 自适应空间边界：按协方差对角的 ±kσ
    'AUTO_DOMAIN_NSIGMA': 8.0,

    # 运行项/终端项（与原脚本一致）
    'RUNNING_COST_COEF': 0.2,
    'RUNNING_COST_POWER': 1.3,
    'TERMINAL_ALPHA': 25.0,
    'TERMINAL_POWER': 1.7,
    'USE_TERMINAL_ANSATZ': True,   # 开启后 t=T 处网络部分置 0（更稳）

    # 漂移/扩散模型
    'HETERO_COEF': 300.0,          # 让 D(x) 随 |x|^2 缩放（异方差）
    'USE_AFFINE_DRIFT': True,      # Δx_t ≈ μ0 + M x_{t-1} + ε

    # 让 Problem 读取你生成的 npz（与 build_npz 的 --tag 对齐！）
    'NPZ_TAG': 'ff5_2005_2025_dyn',
}

PINN_CONFIG = {
    'num_hidden_layers': 4,
    'batch_size': 1024,
    'weight_decay': 1e-8,
}
