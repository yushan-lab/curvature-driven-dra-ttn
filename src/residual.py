# residual.py —— HJB 残差（支持终端 Ansatz）+ 同伦退火 + 轻微正则
import torch

torch.set_default_dtype(torch.float64)

def hjb_residual_pinn(
    u_net: torch.Tensor,          # (B,1)  网络输出（归一化域中）
    u_tn_net: torch.Tensor,       # (B,1)  归一化时间导（若网络未建模t，可传0）
    gradn_net: torch.Tensor,      # (B,d)  归一化空间梯度
    Hxxn_net: torch.Tensor,       # (B,d,d)归一化空间海森
    tx_original: torch.Tensor,    # (B,1+d) 物理域 [t, x]
    problem,
    *,
    global_step: int | None = None,
    total_steps: int | None = None,
    linear_only_steps: int = 0,
    ham_warmup_frac: float = 0.5,
):
    device = u_net.device
    B = u_net.shape[0]
    t = tx_original[:, :1]          # (B,1)
    x = tx_original[:, 1:]          # (B,d)
    d = x.shape[1]

    # ---- 归一化尺度 -> 物理尺度 ----
    s_t = torch.as_tensor(getattr(problem, "s_t", 1.0), dtype=torch.float64, device=device)   # 标量
    s_x = getattr(problem, "s_x_vec", None)                                                   # (d,)
    if s_x is None:
        s_x = torch.ones(d, dtype=torch.float64, device=device)
    Sx_outer = s_x[None, :, None] * s_x[None, None, :]                                        # (1,d,d)

    # ---- 终端 Ansatz 或 直接使用网络导数 ----
    use_ansatz = bool(getattr(problem, "USE_TERMINAL_ANSATZ", True))
    alpha = torch.as_tensor(getattr(problem, "TERMINAL_ALPHA", 25.0), dtype=torch.float64, device=device)

    if use_ansatz:
        # g(x) = alpha * ||x||^2
        x2 = (x * x).sum(dim=1, keepdim=True)                 # (B,1)
        g = alpha * x2                                        # (B,1)
        gx = 2.0 * alpha * x                                  # (B,d)
        gxx = 2.0 * alpha * torch.eye(d, dtype=torch.float64, device=device)[None, :, :].expand(B, -1, -1)  # (B,d,d)

        v    = u_net                                          # (B,1)
        v_t  = s_t * u_tn_net                                 # (B,1)
        v_x  = gradn_net * s_x[None, :]                       # (B,d)
        v_xx = Hxxn_net * Sx_outer                            # (B,d,d)

        tau   = getattr(problem, "T", 1.0) - t                # (B,1)
        tau_s = tau.squeeze(-1)                               # (B,)

        u_tot = g + tau * v                                   # (B,1)
        u_t   = -v + tau * v_t                                # (B,1)
        u_x   = gx + tau_s[:, None] * v_x                     # (B,d)
        u_xx  = gxx + tau_s[:, None, None] * v_xx             # (B,d,d)  ✅
    else:
        u_tot = u_net                                         # (B,1)
        u_t   = s_t * u_tn_net                                # (B,1)
        u_x   = gradn_net * s_x[None, :]                      # (B,d)
        u_xx  = Hxxn_net * Sx_outer                           # (B,d,d)

    # ---- 系数：μ(x), D(x), r, γ, 运行成本 ----
    mu = problem.mu_vec(x)                                    # (B,d)
    D  = problem.D_matrix(x)                                  # (B,d,d)
    r  = torch.as_tensor(getattr(problem, "RISK_FREE_RATE", 0.0), dtype=torch.float64, device=device)
    gamma = torch.as_tensor(getattr(problem, "RISK_AVERSION", 2.0), dtype=torch.float64, device=device).clamp_min(1e-12)

    run_coef  = torch.as_tensor(getattr(problem, "RUNNING_COST_COEF", 0.2), dtype=torch.float64, device=device)
    run_power = float(getattr(problem, "RUNNING_COST_POWER", 1.3))
    run = 0.5 * run_coef * ((x * x).sum(dim=1) + 1e-12).pow(0.5 * run_power)  # (B,)

    # ---- HJB 残差（含同伦退火）----
    adv  = (mu * u_x).sum(dim=1)                              # (B,)
    diff = 0.5 * torch.einsum('bij,bji->b', D, u_xx)          # (B,)
    quad = torch.einsum('bi,bij,bj->b', u_x, D, u_x)          # (B,)
    ham  = -(0.5 / gamma) * quad                              # (B,)

    if (global_step is None) or (total_steps is None):
        w_ham = 1.0
    elif global_step < linear_only_steps:
        w_ham = 0.0
    else:
        warm = max(1, int(ham_warmup_frac * total_steps))
        prog = min(1.0, max(0.0, (global_step - linear_only_steps) / warm))
        w_ham = float(prog)

    res_lin = u_t.squeeze(-1) + adv + diff - r * u_tot.squeeze(-1) - run  # (B,)
    res = res_lin + w_ham * ham                                           # (B,)
    pde_res = res.unsqueeze(-1)                                           # (B,1)

    extra_reg = 1e-8 * (u_x * u_x).sum(dim=1).mean()

    stats = dict(
        ut   = float(u_t.mean().detach()),
        adv  = float(adv.mean().detach()),
        diff = float(diff.mean().detach()),
        ham  = float(ham.mean().detach()),
        w_ham= float(w_ham),
    )
    return pde_res, extra_reg, stats
