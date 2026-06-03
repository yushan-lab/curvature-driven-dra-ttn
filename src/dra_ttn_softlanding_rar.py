# -------------------------------------------------------------
# Dynamic-Rank TTN: soft-landing rank expansion + optimizer state migration
# [FIXED]: Corrected neighbor expansion logic to prevent dimension mismatch.
#
# (c) 2025. MIT License.

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional

import torch
from torch import nn

# -------------------------------
# Utilities
# -------------------------------
def _zeros_like(p: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(p, device=p.device, dtype=p.dtype)

def _block_diag3(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Build a block-diagonal tensor along both rank dims for a 3D TT core:
      A: [ra, n, ca], B: [rb, n, cb] -> out: [ra+rb, n, ca+cb]
    Used ONLY for the target core that expands on both sides.
    """
    assert A.ndim == 3 and B.ndim == 3
    n = A.shape[1]
    assert B.shape[1] == n, "mode dimension must match"
    ra, ca = A.shape[0], A.shape[2]
    rb, cb = B.shape[0], B.shape[2]
    out = A.new_zeros((ra + rb, n, ca + cb))
    out[:ra, :, :ca] = A
    out[ra:, :, ca:] = B
    return out

def _eye_core(n_left: int, n_mode: int, n_right: int, dtype, device, scale: float = 1.0) -> torch.Tensor:
    """
    A 'TT identity-like' block for a single core.
    """
    r = min(n_left, n_right)
    base = torch.zeros((n_left, n_mode, n_right), dtype=dtype, device=device)
    for i in range(r):
        base[i, :, i] = scale
    return base

# -------------------------------
# Optimizer state migration
# -------------------------------
def _replace_param_in_optimizer(optimizer: torch.optim.Optimizer,
                                p_old: nn.Parameter,
                                p_new: nn.Parameter,
                                old_slice: Tuple[slice, slice, slice],
                                ) -> None:
    """
    Replace p_old with p_new inside optimizer param groups and migrate Adam-like states.
    """
    # 1) replace param in param_groups
    for g in optimizer.param_groups:
        found = False
        for i, q in enumerate(g['params']):
            if q is p_old:
                g['params'][i] = p_new
                found = True
                break
        if found: 
             pass # continue to next group if needed, though usually param is in one group

    # 2) migrate state if exists
    state = optimizer.state
    if p_old in state:
        s_old = state.pop(p_old)
        s_new: Dict[str, Any] = {}
        # exp_avg / exp_avg_sq
        for k in ('exp_avg', 'exp_avg_sq'):
            if k in s_old:
                t = torch.zeros_like(p_new.data)
                # copy old block
                t[old_slice] = s_old[k]
                s_new[k] = t
        # step
        if 'step' in s_old:
            s_new['step'] = s_old['step']
        state[p_new] = s_new
    else:
        optimizer.state[p_new] = {}

# -------------------------------
# Warmup manager
# -------------------------------
class NewBlockWarmupManager:
    def __init__(self):
        self.handles: List[Any] = []
        self.scalers: List[Dict[str, Any]] = []
        self.t = 0

    def register(self, p: nn.Parameter, warmup_steps: int = 800, init_mult: float = 0.1):
        entry = {'p': p, 'K': max(1, int(warmup_steps)), 'init': float(init_mult)}
        def _hook(grad):
            m = self._current_mult(entry['K'], entry['init'])
            return grad * m
        h = p.register_hook(_hook)
        self.handles.append(h)
        self.scalers.append(entry)

    def register_many(self, params: List[nn.Parameter], warmup_steps: int = 800, init_mult: float = 0.1):
        for p in params:
            self.register(p, warmup_steps, init_mult)

    def _current_mult(self, K: int, init: float) -> float:
        if self.t >= K: return 1.0
        alpha = (1 - math.cos(math.pi * (self.t / K))) * 0.5
        return init + (1.0 - init) * alpha

    def tick(self, steps: int = 1):
        self.t += steps

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.scalers.clear()

# -------------------------------
# Core expansion (soft-landing)
# -------------------------------
@dataclass
class RankChangeResult:
    bond_idx: int
    add_left: int
    add_right: int
    new_params: List[nn.Parameter]

def expand_bond_softlanding(model: nn.Module,
                            optimizer: torch.optim.Optimizer,
                            bond_idx: int,
                            add_left: int,
                            add_right: int,
                            eps: float = 1e-3,
                            lr_mult_new: Optional[float] = None
                            ) -> RankChangeResult:
    """
    Expand TT rank at bond i (between core i and i+1).
    Uses explicit padding for neighbors to strictly preserve their outer ranks.
    """
    assert hasattr(model, 'cores'), "model must have attribute 'cores'"
    cores: nn.ParameterList = model.cores
    L = len(cores)
    i = bond_idx
    assert 0 <= i < L, "bond index out of range"

    new_params: List[nn.Parameter] = []

    # --- 1. Expand Core i (Center) ---
    # Grows on BOTH sides (Left+=add_left, Right+=add_right) using Block Diagonal.
    # This creates the new "capacity" in the node.
    Gi_old = cores[i]
    ri, ni, ci = Gi_old.shape
    
    # New block is small epsilon to ensure soft landing
    Gi_new_block = _eye_core(add_left, ni, add_right, dtype=Gi_old.dtype, device=Gi_old.device, scale=eps)
    Gi_new_full = _block_diag3(Gi_old.data, Gi_new_block)

    Gi_param_new = nn.Parameter(Gi_new_full)
    # Map old weights to top-left
    old_slice_i = (slice(0, ri), slice(None), slice(0, ci))
    _replace_param_in_optimizer(optimizer, Gi_old, Gi_param_new, old_slice_i)
    cores[i] = Gi_param_new
    new_params.append(Gi_param_new)

    # --- 2. Expand Core i-1 (Left Neighbor) ---
    # MUST grow ONLY on Right (output) dimension. Left (input) dimension must stay fixed.
    if i - 1 >= 0:
        G_prev_old = cores[i - 1]
        rp, np_, cp = G_prev_old.shape
        
        # Do NOT use block_diag. Construct explicitly.
        # Shape: (rp, np_, cp + add_left)
        G_prev_new_full = G_prev_old.new_zeros((rp, np_, cp + add_left))
        
        # Copy old data to left part
        G_prev_new_full[:, :, :cp] = G_prev_old.data
        
        # The new columns (cp:) interact with the new block of Core i.
        # To allow gradients to flow, we initialize them non-zero (e.g., Identity-like or Random).
        # Since Core i's new block is epsilon-scaled, the impact on function value is small regardless.
        # Using identity-like pattern for stability:
        for k in range(min(rp, add_left)):
             # Fill diagonal-ish in the new region
             # Note: This is heuristic. Random small noise is also fine.
             G_prev_new_full[k % rp, :, cp + k] = 1.0 
        
        G_prev_param_new = nn.Parameter(G_prev_new_full)
        old_slice_prev = (slice(0, rp), slice(None), slice(0, cp))
        _replace_param_in_optimizer(optimizer, G_prev_old, G_prev_param_new, old_slice_prev)
        cores[i - 1] = G_prev_param_new
        new_params.append(G_prev_param_new)

    # --- 3. Expand Core i+1 (Right Neighbor) ---
    # MUST grow ONLY on Left (input) dimension. Right (output) dimension must stay fixed.
    if i + 1 < L:
        G_next_old = cores[i + 1]
        rn, nn_, cn = G_next_old.shape
        
        # Explicit construction.
        # Shape: (rn + add_right, nn_, cn)
        G_next_new_full = G_next_old.new_zeros((rn + add_right, nn_, cn))
        
        # Copy old data to top part
        G_next_new_full[:rn, :, :] = G_next_old.data
        
        # Initialize new rows to allow gradient flow
        for k in range(min(add_right, cn)):
             G_next_new_full[rn + k, :, k % cn] = 1.0

        G_next_param_new = nn.Parameter(G_next_new_full)
        old_slice_next = (slice(0, rn), slice(None), slice(0, cn))
        _replace_param_in_optimizer(optimizer, G_next_old, G_next_param_new, old_slice_next)
        cores[i + 1] = G_next_param_new
        new_params.append(G_next_param_new)

    return RankChangeResult(bond_idx=i, add_left=add_left, add_right=add_right, new_params=new_params)

# -------------------------------
# Losses & weighting (Unchanged)
# -------------------------------
def weighted_huber_loss(residuals: torch.Tensor, delta: float = 1e-2, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    r = residuals
    abs_r = r.abs()
    delta_t = torch.as_tensor(delta, dtype=r.dtype, device=r.device)
    quad = torch.minimum(abs_r, delta_t)
    lin = abs_r - quad
    loss = 0.5 * quad * quad + delta_t * lin
    if weights is not None:
        loss = loss * weights
    return loss.mean()

def focal_l2_loss(residuals: torch.Tensor, gamma: float = 1.2, tau: float = 1e-3, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    r = residuals
    base = r * r
    w = (r.abs() / (tau + 1e-12) + 1e-12).pow(gamma)
    loss = base * w
    if weights is not None:
        loss = loss * weights
    return loss.mean()

def compute_topk_weights(residuals: torch.Tensor, topk_frac: float = 0.4, boost: float = 3.0, normalize: bool = True) -> torch.Tensor:
    r = residuals.detach()
    B = r.numel()
    k = max(1, int(B * float(topk_frac)))
    flat = r.reshape(-1).abs()
    topk = torch.topk(flat, k=k, largest=True).indices
    w = torch.ones_like(flat)
    w[topk] *= float(boost)
    if normalize:
        w = w * (B / w.sum().clamp_min(1e-12))
    return w.view_as(residuals)

# -------------------------------
# RAR Buffer (Unchanged)
# -------------------------------
class RARBuffer:
    def __init__(self, capacity: int = 200_000, device: Optional[torch.device] = None):
        self.capacity = int(capacity)
        self.store: Dict[str, torch.Tensor] = {}
        self.prio: Optional[torch.Tensor] = None
        self.device = device

    def _cat_or_set(self, key: str, val: torch.Tensor):
        if key not in self.store:
            self.store[key] = val
        else:
            self.store[key] = torch.cat([self.store[key], val], dim=0)

    def push(self, batch: Dict[str, torch.Tensor], residuals: torch.Tensor, capacity: Optional[int] = None):
        cap = int(capacity) if capacity is not None else self.capacity
        pr = residuals.detach().abs().reshape(-1)
        pr = pr.to(self.device or pr.device)
        moved = {k: v.detach().to(self.device or v.device) for k, v in batch.items()}
        B = pr.shape[0]
        for k, v in moved.items():
            self._cat_or_set(k, v)
        if self.prio is None:
            self.prio = pr
        else:
            self.prio = torch.cat([self.prio, pr], dim=0)
        N = int(self.prio.shape[0])
        if N > cap:
            keep = torch.topk(self.prio, k=cap, largest=True).indices
            for k in list(self.store.keys()):
                self.store[k] = self.store[k][keep]
            self.prio = self.prio[keep]

    def __len__(self):
        return 0 if self.prio is None else int(self.prio.shape[0])

    def sample(self, m: int) -> Dict[str, torch.Tensor]:
        n = len(self)
        assert n > 0, "RARBuffer is empty"
        m = min(m, n)
        probs = (self.prio / self.prio.sum().clamp_min(1e-12)).cpu()
        idx = torch.multinomial(probs, num_samples=m, replacement=(m > n))
        out = {k: v[idx] for k, v in self.store.items()}
        return out

def mix_with_rar(new_batch: Dict[str, torch.Tensor], rar: RARBuffer, replay_frac: float = 0.4) -> Dict[str, torch.Tensor]:
    if len(rar) == 0 or replay_frac <= 0:
        return new_batch
    B = next(iter(new_batch.values())).shape[0]
    m = int(B * float(replay_frac))
    if m <= 0:
        return new_batch
    old = rar.sample(m)
    mixed = {}
    for k in new_batch.keys():
        mixed[k] = torch.cat([new_batch[k], old[k].to(new_batch[k].device)], dim=0)
    return mixed

# -------------------------------
# BC Weight Scheduler (Unchanged)
# -------------------------------
class BCWeightScheduler:
    def __init__(self, base_weight: float = 1.0, ema_beta: float = 0.95, boost_steps: int = 500, boost_gain: float = 0.3):
        self.base = float(base_weight)
        self.beta = float(ema_beta)
        self.boost_steps = int(boost_steps)
        self.boost_gain = float(boost_gain)
        self.ema = None
        self._boost_until = -1

    def update(self, step: int, bc_loss_value: float, rank_changed: bool = False) -> float:
        x = float(bc_loss_value)
        if self.ema is None:
            self.ema = x
        else:
            self.ema = self.beta * self.ema + (1 - self.beta) * x
        if rank_changed:
            self._boost_until = max(self._boost_until, step + self.boost_steps)
        boost = self.boost_gain if step < self._boost_until else 0.0
        return self.base * (1.0 + boost)
