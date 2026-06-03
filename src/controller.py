# controller.py — bond-aware + per-bond cooldown + round-robin
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict
import torch

# ---- TT 形状读取 ----
def _core_shapes(net)->List[tuple]:
    shp=[]
    if hasattr(net, "cores"):
        for c in net.cores:
            w = getattr(c, "weight", None) if not isinstance(c, torch.Tensor) else c
            if w is not None and hasattr(w, "shape") and w.ndim==3:
                shp.append(tuple(map(int, w.shape)))  # (rL, n, rR)
    return shp

def _tt_structure(net):
    # 如果 net 具备动态属性 (即 AdaptiveTTN)，直接使用它们来确保是最新的
    if hasattr(net, 'r_right') and isinstance(net.r_right, list):
        # 假设 net.r_right 和 net.r_left 已经被 AdaptiveTTN 的 @property 正确更新
        r_right = net.r_right
        r_left = net.r_left
        D = len(r_right)
        r0 = r_left[0]
        rD = r_right[-1]
        bonds = r_right
        shp = [tuple(c.shape) for c in net.cores]
    else:
        # 回退到从 cores 读取形状（旧逻辑）
        shp = _core_shapes(net)
        if not shp: raise RuntimeError("TT cores 不可见，无法读取形状")
        D=len(shp); r0=shp[0][0]; rD=shp[-1][-1]
        bonds=[shp[i][-1] for i in range(D)]  # r1..rD（内部 bond 为 1..D-1）
        
    return dict(D=D, r0=r0, rD=rD, bonds=bonds, shapes=shp)

def _fmt(S):
    return f"boundary=({S['r0']},{S['rD']}), bonds={S['bonds']}, shapes={S['shapes']}"

def _maybe_rebuild_envs(net):
    for fn in ("rebuild_envs","clear_env_cache","rebuild","clear_cache","refresh_envs","qr_canonicalize"):
        if hasattr(net, fn):
            try: getattr(net, fn)()
            except Exception: pass

# ---- 具体增减一条 bond ----
def _grow_one(net, bond:int)->bool:
    i=bond-1
    before=_tt_structure(net)["bonds"]
    if not hasattr(net,"expand_rank_right"): return False
    try: net.expand_rank_right(i, dr=1)
    except Exception: return False
    _maybe_rebuild_envs(net)
    after=_tt_structure(net)["bonds"]
    return after!=before

def _shrink_one(net, bond:int)->bool:
    i=bond-1
    S=_tt_structure(net); bonds=S["bonds"]; r_now=bonds[i]
    if r_now<=1 or not hasattr(net,"compress_rank_right"): return False
    before=bonds[:]
    try: net.compress_rank_right(i, r_now-1)
    except Exception: return False
    _maybe_rebuild_envs(net)
    after=_tt_structure(net)["bonds"]
    return after!=before

# ---- 配置 ----
@dataclass
class RankCtrlCfg:
    r_min:int=8;  r_max:int=96
    ctrl_every:int=90
    cooldown:int=360            # 全局增长冷却
    shrink_cooldown:int=420     # 全局缩秩冷却
    no_shrink_until:int=1500
    allow_growth_in_coarse:bool=True

    # 传感器门限（相对）
    q_hi:float=0.70; q_lo:float=0.50
    ema_beta:float=0.90
    hyst_up:float=1.015; hyst_dn:float=0.98

    # BC 传感器
    bc_ema_beta:float=0.90
    bc_hyst_up:float=1.04

    # 候选与均衡策略
    rbas_topk_frac:float=0.60
    rr_mode:bool=True
    bond_cooldown_grow:int=600    # 每-bond 增长冷却
    bond_cooldown_shrink:int=900  # 每-bond 缩秩冷却
    prefer_front_on_bc:bool=True  # BC 时更偏向靠前的 bond

    heartbeat:int=1

class EMA:
    def __init__(self, beta=0.9): self.b=beta; self.v=None
    def update(self, x:float)->float:
        self.v = x if self.v is None else self.b*self.v + (1-self.b)*x
        return self.v

class RankBreathingController:
    def __init__(self, cfg:RankCtrlCfg):
        self.c=cfg
        self.ema_hi=EMA(cfg.ema_beta); self.ema_lo=EMA(cfg.ema_beta); self.ema_bc=EMA(cfg.bc_ema_beta)
        self.last_g=-10**9; self.last_s=-10**9
        self.want_bc=False; self.calibrated=False
        # 每-bond 冷却 & 轮询光标
        self._lg:Dict[int,int]={}; self._ls:Dict[int,int]={}
        self._rr_cursor:int=1

    def calibrate(self,qhi,qlo): self.ema_hi.v=qhi; self.ema_lo.v=qlo; self.calibrated=True
    def _ensure_bond_maps(self, D:int):
        for b in range(1,D+1): self._lg.setdefault(b,-10**9); self._ls.setdefault(b,-10**9)

    @torch.no_grad()
    def feed_boundary_signal(self, q90:float):
        ema=self.ema_bc.update(q90)
        self.want_bc = (q90 > ema*self.c.bc_hyst_up)

    def _candidate_bonds(self, net, D:int, topk_frac:float, reason:str)->List[int]:
        scores=[]
        if hasattr(net,"interface_grad_energies"):
            try:
                e=net.interface_grad_energies()
                if isinstance(e, torch.Tensor): e=e.detach().cpu().tolist()
                for b in range(1, D):  # 仅内部 bonds
                    scores.append((float(e[b]) if b<len(e) else 0.0, b))
            except Exception: pass
        if not scores and hasattr(net,"cores"):
            for i,c in enumerate(net.cores):
                p=getattr(c,"weight",c)
                g2=float((p.grad.detach()**2).sum().cpu()) if (p is not None and p.grad is not None) else 0.0
                num=p.numel() if p is not None else 1
                b=min(i+1, D)
                if 1<=b<=D-1: scores.append((g2/max(1,num), b))
        if not scores: scores=[(1.0,b) for b in range(1,D)]

        scores.sort(reverse=True)
        k=max(1, int(len(scores)*topk_frac))
        cand=[b for _,b in scores[:k]]

        if self.c.prefer_front_on_bc and reason=="BC":
            cand.sort(key=lambda b: b)

        if self.c.rr_mode:
            if self._rr_cursor> D-1: self._rr_cursor=1
            head=[b for b in cand if b>=self._rr_cursor]
            tail=[b for b in cand if b< self._rr_cursor]
            cand=head+tail
        return cand

    def _pick_with_cooldown(self, cand:List[int], global_step:int, action:str)->Optional[int]:
        cd = self.c.bond_cooldown_grow if action=="grow" else self.c.bond_cooldown_shrink
        for b in cand:
            last = self._lg.get(b,-10**9) if action=="grow" else self._ls.get(b,-10**9)
            if global_step - last >= cd:
                return b
        return None

    @torch.no_grad()
    def maybe_step(self, net, global_step:int, phase:str,
                   q_hi_val:float, q_lo_val:float):
        if (global_step % self.c.ctrl_every)!=0: return None
        if not self.calibrated: self.calibrate(q_hi_val, q_lo_val)

        S=_tt_structure(net); D=S["D"]; bonds=S["bonds"]
        self._ensure_bond_maps(D)

        can_g = (global_step - self.last_g >= self.c.cooldown)
        can_s = (global_step - self.last_s >= self.c.shrink_cooldown) and (global_step >= self.c.no_shrink_until)
        if (phase=="coarse") and (not self.c.allow_growth_in_coarse): can_g=False

        tau_up=self.ema_hi.update(q_hi_val)*self.c.hyst_up
        tau_dn=self.ema_lo.update(q_lo_val)*self.c.hyst_dn

        action=None; bond=None; reason=""

        # 1) BC 优先：只增长
        if self.want_bc and can_g:
            cand=self._candidate_bonds(net,D,self.c.rbas_topk_frac,reason="BC")
            b=self._pick_with_cooldown(cand, global_step, action="grow")
            if b is not None and bonds[b-1] < self.c.r_max:
                action="grow"; bond=b; reason="BC"
            self.want_bc=False  # 消耗一次意图

        # 2) 高曲率 → 增
        if action is None and (q_hi_val>tau_up) and can_g:
            cand=self._candidate_bonds(net,D,self.c.rbas_topk_frac,reason="CURV")
            b=self._pick_with_cooldown(cand, global_step, action="grow")
            if b is not None and bonds[b-1] < self.c.r_max:
                action="grow"; bond=b; reason="CURV"

        # 3) 低曲率 → 减
        if action is None and (q_lo_val<tau_dn) and can_s:
            cand=self._candidate_bonds(net,D,self.c.rbas_topk_frac,reason="LOWCURV")
            b=self._pick_with_cooldown(cand, global_step, action="shrink")
            if b is not None and bonds[b-1] > self.c.r_min:
                action="shrink"; bond=b; reason="LOWCURV"


        # 1. 移除网络修改逻辑
        changed = False
        if action and bond:
            # 只有决策是 GROW 或 SHRINK，我们才更新冷却状态
            
            # 我们不在这里调用 _grow_one 或 _shrink_one，只是记录决策。
            changed = True
            
            # 记录冷却时间
            if action=="grow":
                self.last_g=global_step; self._lg[bond]=global_step
            else:
                self.last_s=global_step; self._ls[bond]=global_step
            
            if self.c.rr_mode and bond<=D-1:
                self._rr_cursor=bond+1
        
        # 2. 修改日志打印逻辑，使其只打印决策 (action/bond)
        if self.c.heartbeat:
            bc_ema = self.ema_bc.v if self.ema_bc.v is not None else float("nan")
            base=(f"[CTRL-{phase} {global_step}] q_hi={q_hi_val:.3e} tau_up={tau_up:.3e} | "
                  f"q_lo={q_lo_val:.3e} tau_dn={tau_dn:.3e} | bc_ema={bc_ema:.3e}")
            
            if changed:
                # 只打印决策，不打印 S2
                print(base+" "+_fmt(S)+f" -> [DECISION: {action.upper()} bond={bond}]")
            else:
                tag="[NONE]" if action is None else "[NO-CHANGE]"
                print(base+" "+_fmt(S)+" "+tag)
        
        # 3. 简化返回值，只返回决策
        if not changed: return None
        # 返回 (action, bond) 供 train 脚本执行
        return (action, bond) 
        # ▲▲▲▲▲▲▲▲▲▲▲ 核心修改区域结束 ▲▲▲▲▲▲▲▲▲▲▲

        if self.c.heartbeat:
            bc_ema = self.ema_bc.v if self.ema_bc.v is not None else float("nan")
            base=(f"[CTRL-{phase} {global_step}] q_hi={q_hi_val:.3e} tau_up={tau_up:.3e} | "
                  f"q_lo={q_lo_val:.3e} tau_dn={tau_dn:.3e} | bc_ema={bc_ema:.3e}")
            if changed:
                print(base+" "+_fmt(S)+f" -> [{action.upper()} bond={bond}] -> "+_fmt(S2))
            else:
                tag="[NONE]" if action is None else "[NO-CHANGE]"
                print(base+" "+_fmt(S)+" "+tag)

        if not changed: return None
        return (action, bond, S2["bonds"])
