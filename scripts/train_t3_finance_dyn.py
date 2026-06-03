# DRA-TTN 训练（BC 自适应 + 尾巴；末段冻结控制器）
import os, math, argparse, random, csv
import numpy as np
import torch
from torch import nn, optim

from _bootstrap import REPO_ROOT

torch.set_default_dtype(torch.float64)

from problem import Problem
from residual import hjb_residual_pinn
from controller import RankCtrlCfg, RankBreathingController, _tt_structure, _maybe_rebuild_envs

from dra_ttn_softlanding_rar import expand_bond_softlanding, NewBlockWarmupManager

def set_global_determinism(seed: int, deterministic=True, no_tf32=True):
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark=False
    if no_tf32:
        try:
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
        except Exception: pass

def param_count(m: nn.Module)->int:
    return sum(p.numel() for p in m.parameters())

def make_net(state_dim:int, feature_dim:int, init_rank:int, device):
    import dra_ttn as dra
    net=None; err=None
    # try:
    if hasattr(dra, "DRATTN"):
        net=dra.DRATTN(state_dim=state_dim, feature_dim=feature_dim,
                        init_rank=init_rank, compute_hessian=True)
    # except Exception as e: err=e
    if net is None:
        # try:
        D=1+state_dim; ranks=[init_rank]*D
        if hasattr(dra, "AdaptiveTTN"):
            net=dra.AdaptiveTTN(D, feature_dim, ranks, hidden=feature_dim,
                                w0_embed=3.0, compute_hessian=True)
        # except Exception as e: err=e
    if net is None: raise RuntimeError(f"无法构造 TTN：{err}")
    return net.to(device)

@torch.no_grad()
def quantiles_curvature(net, pr, Bq:int, device):
    tx=pr.sample_interior(Bq).to(device)
    txn=pr.normalize_tx(tx)
    u,G,Hd,Hf=net.derivatives_shop_full(txn)
    Hxx=Hf[:,1:,1:]
    kappa=torch.linalg.norm(Hxx.reshape(Hxx.size(0),-1), ord=2, dim=1)
    qhi=float(torch.quantile(kappa,0.80)); qlo=float(torch.quantile(kappa,0.50))
    return qhi,qlo

@torch.no_grad()
def eval_uniform(net, pr:Problem, B:int, device):
    net.eval()
    tx=pr.sample_interior(B).to(device)
    txn=pr.normalize_tx(tx)
    u,G,Hd,Hf=net.derivatives_shop_full(txn)
    ut,Gx,Hxx=G[:, :1], G[:,1:], Hf[:,1:,1:]
    pde,_,_=hjb_residual_pinn(u,ut,Gx,Hxx,tx,pr,
                              global_step=None,total_steps=None,
                              linear_only_steps=0,ham_warmup_frac=0.0)
    p=torch.abs(pde.flatten().double())
    return dict(mae=float(p.mean()),
                p50=float(torch.quantile(p,0.50)),
                p95=float(torch.quantile(p,0.95)),
                p99=float(torch.quantile(p,0.99)))

def clamp_center(txn:torch.Tensor, c:float):
    if c>=0.999: return txn
    x=txn[:,1:]; x=torch.clamp(x,-c,c)
    return torch.cat([txn[:, :1], x], dim=1)


# 修改main函数
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--save', default=str(REPO_ROOT / "results" / "dra_final"))
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--state_dim', type=int, default=5)
    ap.add_argument('--feature_dim', type=int, default=64)
    ap.add_argument('--init_rank', type=int, default=12)
    ap.add_argument('--batch_size', type=int, default=4096)
    ap.add_argument('--bc_B', type=int, default=4096)
    ap.add_argument('--grad_clip', type=float, default=1.0)
    ap.add_argument('--weight_decay', type=float, default=0.0)
    ap.add_argument('--coarse_steps', type=int, default=3000)
    ap.add_argument('--fine_steps', type=int, default=14000)
    ap.add_argument('--coarse_lr', type=float, default=6e-4)
    ap.add_argument('--fine_lr', type=float, default=1.6e-4)
    ap.add_argument('--fine_lr_min', type=float, default=1e-5)
    ap.add_argument('--fine_cosine', action='store_true', default=True)
    ap.add_argument('--ham_t0_frac', type=float, default=0.05)
    ap.add_argument('--ham_warmup_frac', type=float, default=0.10)
    ap.add_argument('--center_start', type=float, default=0.55)
    ap.add_argument('--center_end', type=float, default=1.00)
    ap.add_argument('--center_warmup', type=int, default=9000)
    ap.add_argument('--guard_frac', type=float, default=0.12)
    ap.add_argument('--guard_t_lo', type=float, default=0.985)
    ap.add_argument('--guard_weight', type=float, default=0.40)
    ap.add_argument('--w_bc', type=float, default=0.60)
    ap.add_argument('--w_bc_final', type=float, default=0.25)
    ap.add_argument('--bc_warmup', type=int, default=4000)
    # —— BC 自适应 + 尾巴 ——
    ap.add_argument('--bc_boost_mul', type=float, default=2.0)
    ap.add_argument('--bc_boost_steps', type=int, default=500)
    ap.add_argument('--bc_boost_tail', type=int, default=1500)  # 线性衰减回常态

    ap.add_argument('--orth_sweep_every', type=int, default=400)
    ap.add_argument('--sv_entropy_coef', type=float, default=2e-4)
    ap.add_argument('--gram_orth_coef', type=float, default=2e-4)

    # 动态秩控制
    ap.add_argument('--r_min', type=int, default=8)
    ap.add_argument('--r_max', type=int, default=96)
    ap.add_argument('--ctrl_every', type=int, default=60)
    ap.add_argument('--ctrl_cooldown', type=int, default=240)
    ap.add_argument('--ctrl_shrink_cooldown', type=int, default=1200)
    ap.add_argument('--ctrl_bond_cooldown', type=int, default=200)  # 新
    ap.add_argument('--no_shrink_until', type=int, default=6000)
    ap.add_argument('--allow_growth_in_coarse', type=int, default=1)
    ap.add_argument('--q_hi', type=float, default=0.70)
    ap.add_argument('--q_lo', type=float, default=0.55)
    ap.add_argument('--ema_beta', type=float, default=0.90)
    ap.add_argument('--hyst_up', type=float, default=1.02)
    ap.add_argument('--hyst_dn', type=float, default=0.98)
    ap.add_argument('--rbas_topk_frac', type=float, default=0.75)
    ap.add_argument('--val_every', type=int, default=1000)
    ap.add_argument('--val_B', type=int, default=8192)
    ap.add_argument('--ctrl_stop_at', type=int, default=10**9)  # 末段冻结控制器（步号阈值）
    ap.add_argument('--npz_tag', type=str, default=None)
    args=ap.parse_args()

    os.makedirs(args.save, exist_ok=True)
    dev=torch.device(args.device if (torch.cuda.is_available() or args.device=='cpu') else 'cpu')
    set_global_determinism(args.seed, True, True)

    pr=Problem(dimensions=args.state_dim, device=args.device, T=252.0, npz_tag=args.npz_tag)
    pr.USE_TERMINAL_ANSATZ=False

    # 初始化 Warmup 管理器
    warmup_mgr = NewBlockWarmupManager()

    net=make_net(args.state_dim, args.feature_dim, args.init_rank, dev)
    print(f"[INFO] Params: {param_count(net):,}")
    S0=_tt_structure(net)
    print(f"[RANKS@init] boundary=({S0['r0']},{S0['rD']}), bonds={S0['bonds']}, shapes={S0['shapes']}")

    opt=optim.Adam(net.parameters(), lr=args.coarse_lr, weight_decay=args.weight_decay)
    total_steps=args.coarse_steps + args.fine_steps

    cfg=RankCtrlCfg(
        r_min=args.r_min, r_max=args.r_max,
        ctrl_every=args.ctrl_every, cooldown=args.ctrl_cooldown,
        shrink_cooldown=args.ctrl_shrink_cooldown, no_shrink_until=args.no_shrink_until,
        allow_growth_in_coarse=bool(args.allow_growth_in_coarse),
        q_hi=args.q_hi, q_lo=args.q_lo, ema_beta=args.ema_beta,
        hyst_up=args.hyst_up, hyst_dn=args.hyst_dn,
        rbas_topk_frac=args.rbas_topk_frac,
        rr_mode=True, bond_cooldown_grow=args.ctrl_bond_cooldown,
        bond_cooldown_shrink=max(args.ctrl_bond_cooldown, args.ctrl_shrink_cooldown//2),
        prefer_front_on_bc=True, heartbeat=1
    )
    ctrl=RankBreathingController(cfg)
    with torch.no_grad():
        qhi0,qlo0=quantiles_curvature(net, pr, Bq=4096, device=dev)
    ctrl.calibrate(qhi0,qlo0)
    print(f"[CTRL] init q_hi={qhi0:.3e} q_lo={qlo0:.3e}")

    rank_csv=os.path.join(args.save,"rank_trace.csv")
    with open(rank_csv,"w",newline="") as f:
        csv.writer(f).writerow(["step","phase","action","bond","q_hi","q_lo","bc_q90",
                                "boundary","bonds","param_count"])

    def log_rank(step, phase, action, bond_idx, q_hi, q_lo, bc_q90):
        try:
            S=_tt_structure(net)
            bonds="["+",".join(map(str,S["bonds"]))+"]"
            boundary=f"({S['r0']},{S['rD']})"
        except Exception:
            bonds="[]"; boundary="(?)"
        with open(rank_csv,"a",newline="") as f:
            csv.writer(f).writerow([step,phase,(action or ""), (bond_idx or ""),
                                    f"{q_hi:.6e}", f"{q_lo:.6e}", f"{bc_q90:.6e}",
                                    boundary, bonds, param_count(net)])

    center_now=lambda gs: (args.center_start + (args.center_end-args.center_start)*
                           min(1.0, max(0.0, gs/max(1,args.center_warmup))))
    w_bc_sched=lambda gs: (args.w_bc + (args.w_bc_final-args.w_bc)*
                           min(1.0, max(0.0, gs/max(1,args.bc_warmup))))

    def sv_entropy_penalty():
        if args.sv_entropy_coef<=0: return torch.tensor(0.0, dtype=torch.float64, device=dev)
        if hasattr(net,"sv_entropy"):
            try: return args.sv_entropy_coef*net.sv_entropy()
            except Exception: pass
        return torch.tensor(0.0, dtype=torch.float64, device=dev)

    def lr_cosine(lr0, lr_min, k, K, enable):
        if not enable: return lr0
        t=min(1.0, k/max(1,K))
        return lr_min + 0.5*(lr0-lr_min)*(1+math.cos(math.pi*t))

    global_step=0; best_val=float('inf'); bc_boost_left=0; bc_tail_left=0

    def run_phase(phase:str, steps:int, lr0:float, lr_min:float, base_step:int):
        nonlocal global_step, best_val, opt, bc_boost_left, bc_tail_left
        for s in range(1, steps+1):
            step_id=base_step + s
            opt.zero_grad(set_to_none=True)

            # interior
            tx=pr.sample_interior(args.batch_size).to(dev)
            txn=pr.normalize_tx(tx)
            txn=clamp_center(txn, center_now(step_id))
            u,G,Hd,Hf=net.derivatives_shop_full(txn)
            ut,Gx,Hxx=G[:, :1], G[:,1:], Hf[:,1:,1:]
            pde,_,_=hjb_residual_pinn(u,ut,Gx,Hxx,tx,pr,
                                      global_step=step_id,total_steps=total_steps,
                                      linear_only_steps=0,ham_warmup_frac=args.ham_warmup_frac)
            pde_mae=torch.mean(torch.abs(pde))
            pde_mse=torch.mean(pde*pde)

            # guard（随 BC 提升而加压）
            guard_loss=torch.tensor(0.0, dtype=torch.float64, device=dev)
            use_guard = args.guard_frac>1e-9 and args.guard_weight>0
            if use_guard:
                boost_mult = 2 if (bc_boost_left>0 or bc_tail_left>0) else 1
                Bg=int(args.batch_size * args.guard_frac * boost_mult)
                if Bg>0:
                    t_lo = 0.99 if (bc_boost_left>0 or bc_tail_left>0) else args.guard_t_lo
                    t=torch.empty((Bg,1),dtype=torch.float64,device=dev).uniform_(t_lo,1.0)*pr.T
                    lo=torch.as_tensor(pr.x_min_np,dtype=torch.float64,device=dev)
                    hi=torch.as_tensor(pr.x_max_np,dtype=torch.float64,device=dev)
                    x=lo[None,:]+(hi-lo)[None,:]*torch.rand(Bg,pr.d,dtype=torch.float64,device=dev)
                    txg=torch.cat([t,x],dim=1); txng=pr.normalize_tx(txg)
                    ug,Gg,Hdg,Hfg=net.derivatives_shop_full(txng)
                    utg,Gxg,Hxxg=Gg[:, :1], Gg[:,1:], Hfg[:,1:,1:]
                    pdeg,_,_=hjb_residual_pinn(ug,utg,Gxg,Hxxg,txg,pr,
                                               global_step=step_id,total_steps=total_steps,
                                               linear_only_steps=0,ham_warmup_frac=args.ham_warmup_frac)
                    gw = args.guard_weight * (2.0 if (bc_boost_left>0 or bc_tail_left>0) else 1.0)
                    guard_loss = gw * torch.mean(pdeg*pdeg)

            # boundary @ t=T（带 boost 与尾巴）
            boost_mult = 2 if (bc_boost_left>0 or bc_tail_left>0) else 1
            Bbc = int(args.bc_B * boost_mult)
            tT=torch.full((Bbc,1), pr.T, dtype=torch.float64, device=dev)
            lo=torch.as_tensor(pr.x_min_np,dtype=torch.float64,device=dev)
            hi=torch.as_tensor(pr.x_max_np,dtype=torch.float64,device=dev)
            xT=lo[None,:]+(hi-lo)[None,:]*torch.rand(Bbc,pr.d,dtype=torch.float64,device=dev)
            txb=torch.cat([tT,xT],dim=1); txnb=pr.normalize_tx(txb)
            ub,_,_,_=net.derivatives_shop_full(txnb)
            gb=pr.boundary_val(txb)
            bc_res=ub-gb
            bc_mae=torch.mean(torch.abs(bc_res))
            bc_mse=torch.mean(bc_res*bc_res)

            # w_bc 调度 + boost 尾巴线性衰减
            wbc_base = w_bc_sched(step_id)
            tail_scale = 1.0
            if bc_tail_left>0:
                # 从 1 线性降到 0
                tail_scale = bc_tail_left / max(1, args.bc_boost_tail)
            wbc = wbc_base * (args.bc_boost_mul if bc_boost_left>0 else (1.0 + (args.bc_boost_mul-1.0)*tail_scale))

            loss = pde_mse + guard_loss + wbc*bc_mse + sv_entropy_penalty()
            loss.backward()
            if args.grad_clip and args.grad_clip>0:
                nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)

            lr_now = lr_cosine(lr0, lr_min, s, steps, enable=(phase=="fine" and args.fine_cosine))
            for pg in opt.param_groups: pg["lr"]=lr_now
            opt.step()

            # 在每个step结束后调用 warmup_mgr.tick()
            warmup_mgr.tick()

            if (step_id % max(1, args.val_every//10) == 0) or (s==1):
                print(f"[{phase}] step={step_id:6d} loss={float(loss):.3e} "
                      f"pde_mae={float(pde_mae):.3e} bc_mae={float(bc_mae):.3e} "
                      f"w_bc={wbc:.2f} center={center_now(step_id):.2f} "
                      f"lr={lr_now:.2e} bc_boost={bc_boost_left} bc_tail={bc_tail_left}", flush=True)

            # 动态秩
            if (step_id < args.ctrl_stop_at) and args.ctrl_every and (step_id % args.ctrl_every == 0):
                with torch.no_grad():
                    qhi,qlo=quantiles_curvature(net, pr, Bq=4096, device=dev)
                    bc_q90=float(torch.quantile(torch.abs(bc_res.detach().flatten()),0.90))
                    ctrl.feed_boundary_signal(bc_q90)
                    
                    # 1. 获取决策 (controller 仅返回建议，不修改网络)
                    ret=ctrl.maybe_step(net=net, global_step=step_id, phase=phase, q_hi_val=qhi, q_lo_val=qlo)

                # 触发 BC boost 与尾巴
                tau_bc = (ctrl.ema_bc.v if ctrl.ema_bc.v is not None else bc_q90)*ctrl.c.bc_hyst_up
                if bc_q90 > tau_bc:
                    bc_boost_left = max(bc_boost_left, args.bc_boost_steps)
                    bc_tail_left  = args.bc_boost_tail

                # 记录 & 执行 Adam
                if ret is None:
                    log_rank(step_id, phase, None, None, qhi, qlo, bc_q90)
                else:
                    # 只接收 action 和 bond
                    # 原代码: act, bond, _ = ret
                    # 修改: act, bond = ret
                    act, bond = ret 
                    
                    if act == "grow":
                        res = expand_bond_softlanding(
                            model=net, 
                            optimizer=opt, 
                            bond_idx=bond-1, 
                            add_left=1, 
                            add_right=1, 
                            eps=1e-4, 
                            lr_mult_new=0.1
                        )

                        _maybe_rebuild_envs(net)  # 强制刷新模型内部环境

                        warmup_mgr.register_many(res.new_params, warmup_steps=800, init_mult=0.1)
                        print(f"[EXEC] Grow bond {bond} (soft landing)", flush=True)

                    elif act == "shrink":
                        print(f"[EXEC] Shrink bond {bond} (skipped for safety)", flush=True)
                        pass
                    
                    # 记录日志
                    log_rank(step_id, phase, act, bond, qhi, qlo, bc_q90)

            # BC boost/tail 期间禁止缩秩（靠参数控制：no_shrink_until 动态延后）
            if (bc_boost_left>0 or bc_tail_left>0) and (ctrl.c.no_shrink_until < step_id + 500):
                ctrl.c.no_shrink_until = step_id + 500

            # 正交 sweep
            if args.orth_sweep_every>0 and (step_id % args.orth_sweep_every == 0):
                if hasattr(net,"orthogonalize_cores"):
                    try: net.orthogonalize_cores(coef=args.gram_orth_coef)
                    except Exception: pass

            # VAL
            if (step_id % args.val_every == 0):
                with torch.no_grad():
                    v=eval_uniform(net, pr, args.val_B, dev)
                print(f"[  VAL] step={step_id:6d} PDE_MAE={v['mae']:.3e} "
                      f"(p50={v['p50']:.3e}, p95={v['p95']:.3e}, p99={v['p99']:.3e})", flush=True)
                if v['mae'] < best_val - 1e-6:
                    best_val=v['mae']
                    torch.save({'model':net.state_dict(),'step':step_id}, os.path.join(args.save,"best.pt"))
                torch.save({'model':net.state_dict(),'step':step_id}, os.path.join(args.save, f"{phase}_last.pt"))

            # 递减 boost/tail
            if bc_boost_left>0: bc_boost_left -= 1
            elif bc_tail_left>0: bc_tail_left -= 1

            global_step = step_id

        torch.save({'model':net.state_dict(),'step':global_step}, os.path.join(args.save, f"{phase}_last.pt"))

    run_phase("coarse", args.coarse_steps, args.coarse_lr, args.coarse_lr, base_step=0)
    opt=optim.Adam(net.parameters(), lr=args.fine_lr, weight_decay=args.weight_decay)
    run_phase("fine", args.fine_steps, args.fine_lr, args.fine_lr_min, base_step=args.coarse_steps)

    torch.save({'model':net.state_dict(),'step':global_step}, os.path.join(args.save,"final.pt"))
    print(f"[DONE] saved {args.save}/final.pt")

if __name__=="__main__":
    main()
