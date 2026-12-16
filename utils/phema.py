"""Post-Hoc Power-Function EMA (pHEMA) & Native Muon+Adam Readout Optimizer for diffusion-pipe.

Provides two clean, DeepSpeed-compatible primitives:
  1. `PostHocEMA`: Karras-style power-function EMA (`beta(k) = (1 - 1/k)^(g + 1)`) over
     trainable parameters in fp32 (`gammas = (4.0, 8.0, 16.0)`, `g = 8.0` of record).
  2. `DualMuonAdamOptimizer`: single `torch.optim.Optimizer` subclass wrapping native
     `torch.optim.Muon` (on `group['muon'] == True`) + `torch.optim.Adam` / `AdamW`
     (on `group['muon'] == False`) so DeepSpeed `model_engine`, PyTorch LR schedulers,
     gradient clipping, and checkpoint save/load work cleanly without `FP16_UnfusedOptimizer`.
"""

from __future__ import annotations

import copy
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch.optim import Optimizer


class PostHocEMA:
    """Post-Hoc Power-Function EMA (pHEMA) tracker over trainable parameters.

    Tracks `gammas` (default `(4.0, 8.0, 16.0)`) in fp32 using `beta(k) = (1 - 1/k)^(g + 1)`.
    At step `k = 1`, `beta = 0.0` (exact initialization from step 1 weights).
    Never carry a shadow across a phase or objective switch; start a fresh `PostHocEMA`.
    """

    def __init__(
        self,
        named_params: Iterable[Tuple[str, torch.nn.Parameter]],
        gammas: Sequence[float] = (4.0, 8.0, 16.0),
    ):
        self.gammas: Tuple[float, ...] = tuple(float(g) for g in gammas)
        self.step_count: int = 0
        self._param_refs: Dict[str, torch.nn.Parameter] = {}
        self.shadows: Dict[float, Dict[str, torch.Tensor]] = {g: {} for g in self.gammas}
        for name, p in named_params:
            if p.requires_grad:
                self._param_refs[name] = p
                snap = p.detach().to(device="cpu", dtype=torch.float32).clone()
                for g in self.gammas:
                    self.shadows[g][name] = snap.clone()

    @torch.no_grad()
    def update(self) -> None:
        self.step_count += 1
        k = self.step_count
        for g in self.gammas:
            beta = 0.0 if k <= 1 else ((1.0 - 1.0 / float(k)) ** (g + 1.0))
            one_m = 1.0 - beta
            sh = self.shadows[g]
            for name, p in self._param_refs.items():
                cur = p.detach().to(device="cpu", dtype=torch.float32)
                if beta == 0.0:
                    sh[name].copy_(cur)
                else:
                    sh[name].mul_(beta).add_(cur, alpha=one_m)

    def state_dict_for_gamma(self, gamma: float = 8.0, dtype: Optional[torch.dtype] = None) -> Dict[str, torch.Tensor]:
        g = float(gamma)
        if g not in self.shadows:
            raise KeyError(f"Unknown pHEMA gamma {g}; tracked: {self.gammas}")
        out = {}
        for k, v in self.shadows[g].items():
            out[k] = v.to(dtype=dtype).clone() if dtype is not None else v.clone()
        return out

    def state_dict(self) -> Dict[str, object]:
        return {
            "gammas": list(self.gammas),
            "step_count": self.step_count,
            "shadows": {str(g): {k: v.clone() for k, v in sd.items()} for g, sd in self.shadows.items()},
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        self.step_count = int(state.get("step_count", 0))
        raw_shadows = state.get("shadows", {})
        for g in self.gammas:
            src = raw_shadows.get(str(g))
            if not src:
                continue
            for k, v in src.items():
                if k in self.shadows[g]:
                    self.shadows[g][k].copy_(v.to(device="cpu", dtype=torch.float32))


class DualMuonAdamOptimizer(Optimizer):
    """Single `torch.optim.Optimizer` wrapping native `torch.optim.Muon` + `Adam`/`AdamW`.

    Any param group with `group.get('muon', False) == True` (and 2D tensors) is stepped by
    `torch.optim.Muon`; all other groups (readouts, write-backs, 1D norms, embeddings, biases,
    `lora_B`, `out_proj`) are stepped by `torch.optim.Adam` (or `AdamW` if `weight_decay > 0`).

    Exposes a unified `self.param_groups` list pointing directly at the child optimizers'
    param groups so PyTorch LR schedulers (`SequentialLR`, `CosineAnnealingLR`, `LinearLR`,
    `ConstantLR`) update every group's `lr` seamlessly in lockstep!
    """

    def __init__(
        self,
        param_groups: List[Dict[str, object]],
        lr: float = 2e-4,
        muon_lr: Optional[float] = None,
        betas: Tuple[float, float] = (0.9, 0.98),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        adjust_lr_fn: str = "match_rms_adamw",
        use_adamw: bool = False,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        # Do not call super().__init__ with raw groups until children are built,
        # then synchronize self.param_groups directly to child group dicts.
        self.defaults = defaults
        self._muon_groups: List[Dict[str, object]] = []
        self._adam_groups: List[Dict[str, object]] = []

        eff_muon_lr = float(muon_lr) if muon_lr is not None else (
            float(lr) * 3.0 if adjust_lr_fn == "match_rms_adamw" else float(lr) * 20.0
        )

        for raw_pg in param_groups:
            pg = dict(raw_pg)
            params = list(pg.pop("params"))
            if not params:
                continue
            want_muon = bool(pg.pop("muon", False))
            # Strip GenericOptim-only flags cleanly if present
            pg.pop("adamuon", None)
            pg.pop("normuon", None)
            if want_muon:
                # Safety: Muon strictly requires 2D tensors
                p_2d = [p for p in params if p.ndim == 2]
                p_non2d = [p for p in params if p.ndim != 2]
                if p_2d:
                    mpg = {
                        "params": p_2d,
                        "lr": float(pg.get("lr", eff_muon_lr)),
                        "weight_decay": float(pg.get("weight_decay", weight_decay)),
                        "momentum": float(pg.get("momentum", momentum)),
                        "nesterov": bool(pg.get("nesterov", nesterov)),
                        "ns_steps": int(pg.get("ns_steps", ns_steps)),
                        "adjust_lr_fn": pg.get("adjust_lr_fn", adjust_lr_fn),
                    }
                    self._muon_groups.append(mpg)
                if p_non2d:
                    apg = {
                        "params": p_non2d,
                        "lr": float(pg.get("lr", lr)),
                        "betas": tuple(pg.get("betas", betas)),
                        "eps": float(pg.get("eps", eps)),
                        "weight_decay": float(pg.get("weight_decay", weight_decay)),
                    }
                    self._adam_groups.append(apg)
            else:
                apg = {
                    "params": params,
                    "lr": float(pg.get("lr", lr)),
                    "betas": tuple(pg.get("betas", betas)),
                    "eps": float(pg.get("eps", eps)),
                    "weight_decay": float(pg.get("weight_decay", weight_decay)),
                }
                self._adam_groups.append(apg)

        self.muon_opt: Optional[Optimizer] = None
        self.adam_opt: Optional[Optimizer] = None
        if self._muon_groups:
            if not hasattr(torch.optim, "Muon"):
                raise RuntimeError(
                    "torch.optim.Muon is required for type='muon_adam_readout' (PyTorch >= 2.9)."
                )
            self.muon_opt = torch.optim.Muon(
                self._muon_groups,
                lr=eff_muon_lr,
                weight_decay=float(weight_decay),
                momentum=float(momentum),
                nesterov=bool(nesterov),
                ns_steps=int(ns_steps),
                adjust_lr_fn=adjust_lr_fn,
            )
        if self._adam_groups:
            adam_cls = torch.optim.AdamW if use_adamw else torch.optim.Adam
            adam_params_flat = [p for g in self._adam_groups for p in g["params"]]
            all_cuda = all(p.is_cuda for p in adam_params_flat)
            single_dtype = len({p.dtype for p in adam_params_flat}) <= 1
            self.adam_opt = adam_cls(
                self._adam_groups,
                lr=float(lr),
                betas=tuple(betas),
                eps=float(eps),
                weight_decay=float(weight_decay),
                fused=(all_cuda and single_dtype),
            )

        # Share exact live param_group dicts with PyTorch LR schedulers & DeepSpeed
        self.param_groups = []
        if self.muon_opt is not None:
            self.param_groups.extend(self.muon_opt.param_groups)
        if self.adam_opt is not None:
            self.param_groups.extend(self.adam_opt.param_groups)

        self.state = {}
        self._optimizer_step_pre_hooks = {}
        self._optimizer_step_post_hooks = {}
        self._optimizer_state_dict_pre_hooks = {}
        self._optimizer_state_dict_post_hooks = {}
        self._optimizer_load_state_dict_pre_hooks = {}
        self._optimizer_load_state_dict_post_hooks = {}

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.muon_opt is not None:
            self.muon_opt.zero_grad(set_to_none=set_to_none)
        if self.adam_opt is not None:
            self.adam_opt.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self.muon_opt is not None:
            self.muon_opt.step()
        if self.adam_opt is not None:
            self.adam_opt.step()
        return loss

    def state_dict(self) -> Dict[str, object]:
        return {
            "muon": self.muon_opt.state_dict() if self.muon_opt is not None else None,
            "adam": self.adam_opt.state_dict() if self.adam_opt is not None else None,
            "param_groups": copy.deepcopy([
                {k: v for k, v in pg.items() if k != "params"} for pg in self.param_groups
            ]),
        }

    def load_state_dict(self, state_dict: Dict[str, object]) -> None:
        if self.muon_opt is not None and state_dict.get("muon") is not None:
            self.muon_opt.load_state_dict(state_dict["muon"])
        if self.adam_opt is not None and state_dict.get("adam") is not None:
            self.adam_opt.load_state_dict(state_dict["adam"])
        # Re-bind live references
        self.param_groups = []
        if self.muon_opt is not None:
            self.param_groups.extend(self.muon_opt.param_groups)
        if self.adam_opt is not None:
            self.param_groups.extend(self.adam_opt.param_groups)
