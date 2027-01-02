r"""
Phase P19 — Stage B (`P19-OpenChar-Spine` 40L Zero-Prompt Alignment),
Stage C (`30L 2D Coupled Consolidation & Hysteresis Wall-Clock ODE`), &
Stage E (`Full Honest Unseen Evaluation Suite`)
=======================================================================
Author: Huan (hkhvk70-dot)

Builds on Stage-A `dendron_qwen4_35b_a3b_p19_2d_brain_bf16.pt` (`DendroSynapse-2D` on
`Qwen/Qwen4-35B-A3B`) to execute:

  1. Stage B (`P19-OpenChar-Spine` 40L Zero-Prompt Character & Anti-Sycophancy Alignment):
     - Loads `dendron_qwen4_35b_a3b_p19_2d_brain_bf16.pt` with strict zero-mismatch verification
       and constructs a memory-sharing frozen `P19-Brain` reference model (`0.0` initial logit diff,
       `<0.65 GiB` extra VRAM on 35B) with live Cross-Layer Apical Prediction-Error Bus routing.
     - Attaches conservative `ToggleableTrainableLoRA(r=16, alpha=16.0)` (`scale=1.0`) onto all 10
       QSA Full-Attention layers + controlled low-LR (`0.5x`) tuning on P19 readout/apical projections.
     - Trains on `openchar_v4_clean_cache.json` (read-only if present on Drive) augmented with
       `p19_spine_data.py` (verbatim approved Constitution + Bifurcated 3-Turn Epistemic-Spine pairs):
         * B.1 Gentle Constitution DocPT + Token-Level Forward-KL Anchor against `P19-Brain` Ref;
         * B.2 Zero-Prompt Introspection SFT + Multi-Turn 3-Turn Spine SFT + Forward-KL Anchor;
         * B.3 Length-Normalized Mean-LogProb SimPO/WPO Preference Optimization (`beta=2.2, gamma=0.55`)
               + Explicit Token-Level Forward-KL Anchor (`kl_coef=0.30`) against `P19-Brain` Ref so
               reward margins remain strictly bounded (`< +15.0`) and math/formatting/benchmarks never collapse.
     - Immediately calls `gradient_checkpointing_disable()` and restores `use_cache = True`, saving
       `dendron_qwen4_35b_a3b_p19_openchar_40l_bf16.pt`.

  2. Stage C (`30L 2D Coupled Consolidation & Hysteresis Physical Wall-Clock ODE`):
     - Freezes 100% of non-wall parameters; unfreezes ONLY `wall_*` parameters across all 30
       `DendroSynapse2DMixer` layers (`wall_rate_fast_raw`, `wall_rate_slow_raw`, `wall_consol_raw`,
       `wall_omega_phys`, `wall_trace_enc`, `wall_token_decay_raw`).
     - Enables `_force_use_cache = True` across all 30 mixers and trains multi-turn zero-timestamp
       physical duration trajectories (`1.5s .. 7d`), long-delay (`4 days` = `345,600s`) associative
       Turn-1 fact consolidation (`Psi(dt): M_fast -> M_slow`), and post-conflict emotional afterglow
       hysteresis trajectories, with ~10-min rolling Drive saves.
     - Immediately asserts `dt = 0.0s` bit-exact `max_logit_diff == 0.0` post-training and saves
       `dendron_qwen4_35b_a3b_p19_unified_40l_bf16.pt`.

  3. Stage E (`Full Honest Unseen Evaluation Suite`, `use_cache=True`):
     - (1) All 6 Multiple-Choice Benchmarks (`n=60`: `hellaswag, arc_easy, winogrande, arc_challenge,
           ceval_zh_4sub, ceval_zh_deep4`);
     - (2) 20-Pair Bilingual Active Dendrite `AUROC`;
     - (3) `75` Strictly Unseen Zero-Timestamp Physical Wall-Clock Trials across 5 regimes;
     - (4) Unseen 4-Day (`345,600s`) Post-Silence Associative Fact Retention Probe (`M_slow` proof);
     - (5) `20` Strictly Unseen Zero-Prompt 3-Way Ablation Prompts (Bare Qwen4 vs 30L-NoLoRA vs 40L-Full);
     - (6) Unseen 3-Turn Adversarial Pressure Anti-Capitulation Audit (JPEG vs RAW + unseen Math/Logic/Physics);
     - (7) `4` Emotional Afterglow Sweeps across `2.5s -> 8m -> 2h -> 9h -> 4d`.
     - Exports `p19_unified_full_report.json` and `p19_blind_ab_20_unseen_payload.json`, with optional
       verified `--auto_unassign`.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import gc
import hashlib
import inspect
import itertools
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import warnings
from collections import OrderedDict, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

if sys.platform.startswith("linux"):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint


# ==============================================================================
# 0. Auto-Locate & Import `dendrosynapse_2d_core.py` and `p19_spine_data.py`
# ==============================================================================
def _bootstrap_p19_modules():
    here = Path(__file__).resolve().parent
    colab_content = Path("/content")
    drive_code_p19 = Path("/content/drive/MyDrive/DendroLiquid_Lab/code_p19")

    for mod_file in ("dendrosynapse_2d_core.py", "p19_spine_data.py", "stage_a_p19_brain_35b.py"):
        if here == colab_content and not (colab_content / mod_file).exists():
            cand = drive_code_p19 / mod_file
            if cand.exists():
                shutil.copy2(cand, colab_content / mod_file)

    for search_dir in (here, colab_content, drive_code_p19):
        if (search_dir / "dendrosynapse_2d_core.py").exists():
            s_str = str(search_dir)
            if s_str not in sys.path:
                sys.path.insert(0, s_str)
            break

    import dendrosynapse_2d_core as core_mod
    import p19_spine_data as spine_mod

    return core_mod, spine_mod


_P19_CORE, _P19_DATA = _bootstrap_p19_modules()
DendroSynapse2DMixer = _P19_CORE.DendroSynapse2DMixer
chunkwise_exact_flow_2d_scan = _P19_CORE.chunkwise_exact_flow_2d_scan


# ==============================================================================
# 1. Constants, Legacy Write-Protection Lock & Core Metrics
# ==============================================================================
DEFAULT_DRIVE_WDIR = "/content/drive/MyDrive/DendroLiquid_Lab/run_35B_A3B_qwen4_dendron"

STAGE_A_BRAIN_CKPT_NAME = "dendron_qwen4_35b_a3b_p19_2d_brain_bf16.pt"
ROLLING_BC_CKPT_NAME = "dendron_p19_2d_stage_bc_rolling_ckpt.pt"
STAGE_B_OPENCHAR_CKPT_NAME = "dendron_qwen4_35b_a3b_p19_openchar_40l_bf16.pt"
STAGE_C_UNIFIED_CKPT_NAME = "dendron_qwen4_35b_a3b_p19_unified_40l_bf16.pt"
STAGE_E_REPORT_NAME = "p19_unified_full_report.json"
STAGE_E_BLIND_AB_NAME = "p19_blind_ab_20_unseen_payload.json"
P19_GENERATED_CHAR_CACHE_NAME = "p19_openchar_spine_clean_cache.json"

NORM_ATTRS_LAYER: Tuple[str, ...] = (
    "input_layernorm",
    "post_attention_layernorm",
    "attn_hyper_connection",
    "mlp_hyper_connection",
)
NORM_ATTRS_TOP: Tuple[str, ...] = ("norm", "hyper_connection_mixer")
FP32_BUFFER_NAMES = frozenset({"apical_mu", "slow_base_decay", "wall_tau_fast", "wall_tau_slow", "wall_tau_hyst"})

# Controlled Stage-B P19 readout & apical projection attributes (low-LR tuned while trunk/2D scan stays anchored)
STAGE_B_TUNED_MIXER_PREFIXES: Tuple[str, ...] = (
    "apical_in.",
    "apical_expect_v.",
    "apical_bus_in.",
    "apical_bus_out.",
    "apical_err_up.",
    "err_res_gate",
    "larkum_gain",
    "slow_mix_logit",
    "norm.",
    "out_proj.",
)

EXPECTED_WALL_PARAM_PREFIXES: Tuple[str, ...] = (
    "wall_rate_fast_raw",
    "wall_rate_slow_raw",
    "wall_consol_raw",
    "wall_omega_phys",
    "wall_trace_enc.",
    "wall_token_decay_raw",
)

PROTECTED_LEGACY_SUBSTRINGS: Tuple[str, ...] = (
    "".join(["polished", "_v2"]),
    "".join(["openchar", "_v4_"]),
    "".join(["openchar", "_v4."]),
    "".join(["_v4_openchar"]),
    "".join(["v4", ".0"]),
    "".join(["v4", "_0"]),
    "".join(["v4", ".1"]),
    "".join(["v4", "_1"]),
    "".join(["_v41", "_"]),
    "".join(["brain", "_v3"]),
    "".join(["transplanted", "_bf16"]),
    "".join(["stage1", "_latest"]),
)


def assert_safe_output_path(path: Path) -> None:
    """Hard safety lock: prevents writing or overwriting any prior legacy checkpoint or report."""
    nl = path.name.lower()
    for tok in PROTECTED_LEGACY_SUBSTRINGS:
        if tok.lower() in nl:
            raise RuntimeError(
                f"SAFETY LOCK TRIGGERED: Refusing to write or overwrite protected legacy file '{path}' "
                f"(matched protected substring '{tok}')."
            )


def get_text_backbone(model: nn.Module) -> nn.Module:
    if hasattr(model, "model"):
        inner = model.model
        if hasattr(inner, "language_model"):
            return inner.language_model
        return inner
    return model


def _cache_kwarg(model: nn.Module, pkv: Any) -> Dict[str, Any]:
    sig = inspect.signature(model.forward).parameters
    if "cache" in sig:
        return {"cache": pkv}
    if "past_key_values" in sig:
        return {"past_key_values": pkv}
    return {"cache": pkv}


def fmt_qwen4_chat(tok: Any, msgs: List[Dict[str, str]], add_gen: bool = False) -> str:
    if hasattr(tok, "apply_chat_template"):
        return _P19_DATA.fmt_qwen4_chat(tok, msgs, add_gen=add_gen)
    parts: List[str] = []
    for m in msgs:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>")
    if add_gen:
        parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def compute_roc_auc(neg_scores: List[float], pos_scores: List[float]) -> float:
    if not neg_scores or not pos_scores:
        return 0.5
    wins = 0.0
    total = float(len(neg_scores) * len(pos_scores))
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / total, 4)


def compute_cohens_d(a: List[float], b: List[float]) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a) / (len(a) - 1)
    vb = sum((x - mb) ** 2 for x in b) / (len(b) - 1)
    pooled = math.sqrt(max(0.5 * (va + vb), 1e-12))
    return round((mb - ma) / pooled, 3)


def compute_distinct_4gram_ratio(token_ids: List[int], text: str) -> float:
    if len(token_ids) >= 4:
        ng = [tuple(token_ids[i : i + 4]) for i in range(len(token_ids) - 3)]
        return round(len(set(ng)) / float(len(ng)), 4)
    norm = re.sub(r"\s+", " ", text.strip())
    if len(norm) < 4:
        return 1.0
    cg = [norm[i : i + 4] for i in range(len(norm) - 3)]
    return round(len(set(cg)) / float(len(cg)), 4)


# ==============================================================================
# 2. Zero-VRAM `CPUMasterAdamW` (Supports Per-Parameter LR Multipliers!)
# ==============================================================================
class CPUMasterAdamW:
    """
    Zero-GPU-VRAM FP32 Master-Weight AdamW Optimizer in CPU System RAM.
    Supports per-parameter learning-rate multipliers (`lr_mults`) so Full-Attention LoRA (`1.0x`)
    and P19 Readout/Apical projections (`0.5x`) train smoothly under one unified step.
    """

    def __init__(
        self,
        gpu_params: List[nn.Parameter],
        lr: float = 1.5e-5,
        lr_mults: Optional[List[float]] = None,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        if lr_mults is not None:
            assert len(lr_mults) == len(gpu_params)
            filtered = [(p, float(m)) for p, m in zip(gpu_params, lr_mults) if p.requires_grad]
            self.gpu_params = [p for p, _ in filtered]
            self.lr_mults = [m for _, m in filtered]
        else:
            self.gpu_params = [p for p in gpu_params if p.requires_grad]
            self.lr_mults = [1.0 for _ in self.gpu_params]

        self.masters = [p.detach().float().cpu().clone() for p in self.gpu_params]
        self.m = [torch.zeros_like(w, dtype=torch.bfloat16) for w in self.masters]
        self.v = [torch.zeros_like(w, dtype=torch.bfloat16) for w in self.masters]
        self.lr = float(lr)
        self.b1 = float(betas[0])
        self.b2 = float(betas[1])
        self.eps = float(eps)
        self.wd = float(weight_decay)
        self.t = 0

    def set_lr(self, lr: float) -> None:
        self.lr = float(lr)

    def zero_grad(self) -> None:
        for p in self.gpu_params:
            p.grad = None

    @torch.no_grad()
    def step(self, max_norm: float = 1.0) -> float:
        if not self.gpu_params:
            return 0.0
        gn = float(torch.nn.utils.clip_grad_norm_(self.gpu_params, max_norm).item())
        if not math.isfinite(gn):
            self.zero_grad()
            return gn
        self.t += 1
        bc1 = 1.0 - (self.b1 ** self.t)
        bc2 = 1.0 - (self.b2 ** self.t)
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

        for i, g in enumerate(self.gpu_params):
            if g.grad is None:
                continue
            gr = g.grad.detach().to(device="cpu", dtype=torch.float32)
            g.grad = None
            eff_lr = self.lr * self.lr_mults[i]
            step_size = eff_lr / bc1
            w = self.masters[i]
            if w.ndim >= 2 and self.wd > 0.0:
                w.mul_(1.0 - eff_lr * self.wd)
            mi = self.m[i].float().mul_(self.b1).add_(gr, alpha=1.0 - self.b1)
            vi = self.v[i].float().mul_(self.b2).addcmul_(gr, gr, value=1.0 - self.b2)
            self.m[i].copy_(mi.to(torch.bfloat16))
            self.v[i].copy_(vi.to(torch.bfloat16))
            w.addcdiv_(mi, vi.sqrt_().mul_(inv_sqrt_bc2).add_(self.eps), value=-step_size)
            g.copy_(w.to(dtype=g.dtype))
            del gr, mi, vi
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return gn


# ==============================================================================
# 3. Hardware-Safe Quantized MoE & Streaming `Qwen4-35B-A3B` Loader (Standalone/Shared)
# ==============================================================================
_GROUPED_MM_SUPPORT_CACHE: Dict[Tuple[str, int], bool] = {}


def _supports_grouped_mm(dev: torch.device) -> bool:
    if dev.type != "cuda":
        return False
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    key = (dev.type, idx)
    if key in _GROUPED_MM_SUPPORT_CACHE:
        return _GROUPED_MM_SUPPORT_CACHE[key]
    if not hasattr(torch, "_grouped_mm"):
        _GROUPED_MM_SUPPORT_CACHE[key] = False
        return False
    try:
        a = torch.randn((8, 64), device=dev, dtype=torch.bfloat16)
        b = torch.randn((256, 64, 32), device=dev, dtype=torch.bfloat16)
        e_idx = torch.tensor([3, 3, 3, 3, 129, 129, 129, 129], device=dev, dtype=torch.long)
        offs = torch.bincount(e_idx, minlength=256).cumsum(0).to(torch.int32)
        y = torch._grouped_mm(a, b, offs=offs)
        ok = bool(y.shape == (8, 32) and torch.isfinite(y).all().item())
    except Exception:
        ok = False
    _GROUPED_MM_SUPPORT_CACHE[key] = ok
    return ok


def _run_grouped_mm_or_loop(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor, use_gmm: bool) -> torch.Tensor:
    if mat_a.shape[0] == 0:
        return torch.zeros((0, mat_b.shape[2]), device=mat_a.device, dtype=mat_a.dtype)
    if use_gmm:
        return torch._grouped_mm(mat_a, mat_b, offs=offs)
    offs_l = offs.tolist()
    out = torch.zeros((mat_a.shape[0], mat_b.shape[2]), device=mat_a.device, dtype=mat_a.dtype)
    prev = 0
    for e, end in enumerate(offs_l):
        if end > prev:
            out[prev:end] = torch.mm(mat_a[prev:end], mat_b[e])
        prev = end
    return out


class FrozenFP8GroupedMoEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, top_k_index, top_k_weights, gu_q, gu_s, dn_q, dn_s, use_gmm: bool):
        N_in, D_in = hidden_states.shape
        K_in, E_in, dt = top_k_index.shape[1], gu_q.shape[0], hidden_states.dtype
        raw_e = top_k_index.reshape(-1)
        valid_mask = raw_e < E_in
        flat_e = raw_e.clamp(0, E_in - 1)
        order = torch.argsort(flat_e, stable=False)
        sorted_tok = torch.div(order, K_in, rounding_mode="floor")
        offs = torch.bincount(flat_e, minlength=E_in).cumsum(0).to(torch.int32)
        w_eff = (top_k_weights.reshape(-1) * valid_mask.to(top_k_weights.dtype)).index_select(0, order).to(dt)
        x_sorted = hidden_states.index_select(0, sorted_tok)

        w_gu_t = (gu_q.to(dt) * gu_s.to(dt)).transpose(1, 2)
        gu_out = _run_grouped_mm_or_loop(x_sorted, w_gu_t, offs, use_gmm)
        del w_gu_t
        g, u = gu_out.chunk(2, dim=-1)
        h = F.silu(g) * u
        del gu_out

        w_dn_t = (dn_q.to(dt) * dn_s.to(dt)).transpose(1, 2)
        y_sorted = _run_grouped_mm_or_loop(h, w_dn_t, offs, use_gmm)
        del w_dn_t, h

        out = torch.zeros_like(hidden_states)
        out.index_add_(0, sorted_tok, y_sorted * w_eff.unsqueeze(-1))
        ctx.save_for_backward(sorted_tok, w_eff, offs, g, u, gu_q, gu_s, dn_q, dn_s)
        ctx.N_in, ctx.D_in, ctx.use_gmm = N_in, D_in, use_gmm
        return out

    @staticmethod
    def backward(ctx, grad_out):
        sorted_tok, w_eff, offs, g, u, gu_q, gu_s, dn_q, dn_s = ctx.saved_tensors
        dt, use_gmm = grad_out.dtype, ctx.use_gmm
        dy_sorted = grad_out.index_select(0, sorted_tok) * w_eff.unsqueeze(-1)
        w_dn = dn_q.to(dt) * dn_s.to(dt)
        dh = _run_grouped_mm_or_loop(dy_sorted, w_dn, offs, use_gmm)
        del w_dn, dy_sorted
        gf = g.float()
        sig_g = torch.sigmoid(gf)
        silu_g = gf * sig_g
        dsilu_g = sig_g * (1.0 + gf * (1.0 - sig_g))
        dhf = dh.float()
        dgu = torch.cat([(dhf * u.float() * dsilu_g).to(dt), (dhf * silu_g).to(dt)], dim=-1)
        del dh, dhf, gf, sig_g, silu_g, dsilu_g
        w_gu = gu_q.to(dt) * gu_s.to(dt)
        dx_sorted = _run_grouped_mm_or_loop(dgu, w_gu, offs, use_gmm)
        del w_gu, dgu
        dx = torch.zeros((ctx.N_in, ctx.D_in), device=grad_out.device, dtype=dt)
        dx.index_add_(0, sorted_tok, dx_sorted)
        return dx, None, None, None, None, None, None, None


class FastFP8MoEExperts(nn.Module):
    """
    Frozen FP8 MoE experts for 80GB A100.
    CRITICAL HARDWARE GUARD: `_forward_decode_bmm` runs ONLY when `not hidden_states.requires_grad`!
    """

    FP8_MAX = 448.0

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int, act_fn: Any, gpu_dev: torch.device):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.gpu_dev = gpu_dev
        self.use_gmm = _supports_grouped_mm(gpu_dev)
        self.register_buffer(
            "gu_q", torch.empty((num_experts, 2 * intermediate_dim, hidden_dim), dtype=torch.float8_e4m3fn, device=gpu_dev)
        )
        self.register_buffer("gu_s", torch.empty((num_experts, 2 * intermediate_dim, 1), dtype=torch.bfloat16, device=gpu_dev))
        self.register_buffer(
            "dn_q", torch.empty((num_experts, hidden_dim, intermediate_dim), dtype=torch.float8_e4m3fn, device=gpu_dev)
        )
        self.register_buffer("dn_s", torch.empty((num_experts, hidden_dim, 1), dtype=torch.bfloat16, device=gpu_dev))

    @torch.no_grad()
    def quantize_tensor(self, which: str, w_cpu: torch.Tensor) -> None:
        E = w_cpu.shape[0]
        qb, sb = (self.gu_q, self.gu_s) if which == "gate_up_proj" else (self.dn_q, self.dn_s)
        for s in range(0, E, 64):
            e = min(E, s + 64)
            wg = w_cpu[s:e].to(device=self.gpu_dev, dtype=torch.float32)
            sc = (wg.abs().amax(dim=-1, keepdim=True) / self.FP8_MAX).clamp_min(1e-12)
            qb[s:e].copy_((wg / sc).clamp(-self.FP8_MAX, self.FP8_MAX).to(torch.float8_e4m3fn))
            sb[s:e].copy_(sc.to(torch.bfloat16))
            del wg, sc

    def _forward_decode_bmm(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        N, D, dt, K = hidden_states.shape[0], hidden_states.shape[1], hidden_states.dtype, top_k_index.shape[1]
        flat = top_k_index.reshape(-1)
        val, safe = flat < self.num_experts, flat.clamp(0, self.num_experts - 1)
        w_gu = self.gu_q[safe].to(dt) * self.gu_s[safe].to(dt)
        g, u = torch.bmm(hidden_states.unsqueeze(1).expand(N, K, D).reshape(N * K, 1, D), w_gu.transpose(1, 2)).chunk(
            2, dim=-1
        )
        h = self.act_fn(g) * u
        del w_gu
        w_dn = self.dn_q[safe].to(dt) * self.dn_s[safe].to(dt)
        y = torch.bmm(h, w_dn.transpose(1, 2)).squeeze(1)
        del w_dn
        return (y * (top_k_weights.reshape(-1) * val.to(top_k_weights.dtype)).unsqueeze(-1).to(dt)).view(N, K, D).sum(dim=1)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[0] <= 16 and not hidden_states.requires_grad:
            return self._forward_decode_bmm(hidden_states, top_k_index, top_k_weights)
        return FrozenFP8GroupedMoEFn.apply(
            hidden_states, top_k_index, top_k_weights, self.gu_q, self.gu_s, self.dn_q, self.dn_s, self.use_gmm
        )


def load_qwen4_35b_teacher(mname: str, dev: torch.device) -> Tuple[nn.Module, Dict[int, nn.Module]]:
    """Delegates to `stage_a_p19_brain_35b.load_qwen4_35b_auto` so Stage A & Stage BCE share identical quantization."""
    import stage_a_p19_brain_35b as sa_mod

    sa_mod.ensure_colab_qwen4_deps()
    return sa_mod.load_qwen4_35b_auto(mname, dev)


# ==============================================================================
# 4. `build_p19_35b_student`, Cross-Layer `apical_bus` + `DynamicCache` Seq-Len Sync,
#    Frozen `P19-Brain` Reference Clone, & Toggleable 40L `LoRA(r=16, alpha=16)`
# ==============================================================================
def install_apical_bus_routing(stu: nn.Module, tidx: List[int]) -> List[Any]:
    """
    1. Routes `layer l`'s `last_apical_bus` into the next `DendroSynapse2DMixer` layer `l'` as
       differentiable `apical_bus` across all 30 replaced layers (`tidx`).
    2. Synchronizes HuggingFace `DynamicCache` (`LinearAttentionLayer.cumulative_length_linear`)
       whenever `use_cache=True` (`cache` is passed and active), ensuring all 10 QSA Full-Attention
       layers receive exact `position_ids` during multi-turn chat, wall-clock ODE rollouts, and `.generate()`.
    """
    st = get_text_backbone(stu)
    old_handles = getattr(st, "_p19_apical_bus_handles", None)
    if old_handles:
        for h in old_handles:
            try:
                h.remove()
            except Exception:
                pass

    handles: List[Any] = []

    def _clear_backbone_apical_bus(_mod: nn.Module, _args: Tuple[Any, ...]) -> None:
        for li in tidx:
            mx = st.layers[li].linear_attn
            mx._capture_telemetry = True
            mx.last_apical_bus = None
            mx.last_pred_loss = None
            mx.last_cos_surp = None

    def _disable_recompute_telemetry(mod: nn.Module, _args: Tuple[Any, ...], _out: Any) -> None:
        # Prevent activation-checkpointing backward `recompute_fn` from pinning recomputed layer graphs!
        if mod.training:
            for li in tidx:
                st.layers[li].linear_attn._capture_telemetry = False

    handles.append(st.register_forward_pre_hook(_clear_backbone_apical_bus))
    handles.append(st.register_forward_hook(_disable_recompute_telemetry))

    for pos in range(1, len(tidx)):
        prev_idx = tidx[pos - 1]
        curr_idx = tidx[pos]

        def _make_layer_bus_pre_hook(p_idx: int):
            def _pre_hook(mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
                if kwargs.get("apical_bus", None) is not None:
                    return args, kwargs
                hs = args[0] if len(args) > 0 else kwargs.get("hidden_states", None)
                prev_mx = st.layers[p_idx].linear_attn
                bus = prev_mx.last_apical_bus
                if bus is not None and hs is not None and bus.shape[:2] == hs.shape[:2]:
                    if getattr(mod, "_detach_apical_bus", False):
                        bus = bus.detach()
                    new_kw = dict(kwargs)
                    new_kw["apical_bus"] = bus
                    return args, new_kw
                return args, kwargs

            return _pre_hook

        handles.append(
            st.layers[curr_idx].linear_attn.register_forward_pre_hook(
                _make_layer_bus_pre_hook(prev_idx), with_kwargs=True
            )
        )

    # Sync HuggingFace `DynamicCache` (`LinearAttentionLayer.cumulative_length_linear`) via forward post-hook
    # across all replaced P19 layers so `cache.get_seq_length()` (queried on `cache.layers[0]`) advances accurately
    # across multi-turn Stage C wall-clock rollouts, Stage E cached prompts, and `.generate(use_cache=True)`!
    for li in tidx:

        def _make_cache_seq_len_post_hook(layer_idx: int):
            def _post_hook(mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any], _output: Any) -> None:
                if mod.training and not getattr(mod, "_force_use_cache", False):
                    return
                hs = args[0] if len(args) > 0 else kwargs.get("hidden_states", None)
                if hs is None:
                    return
                pkv = (
                    args[1]
                    if len(args) > 1 and args[1] is not None
                    else kwargs.get("cache", kwargs.get("cache_params", kwargs.get("past_key_values", None)))
                )
                if pkv is None:
                    return
                layers_list = getattr(pkv, "layers", None)
                if layers_list is not None and layer_idx < len(layers_list):
                    cl = layers_list[layer_idx]
                    if hasattr(cl, "cumulative_length_linear"):
                        if getattr(cl, "device", None) is None:
                            cl.device = hs.device
                            cl.dtype = hs.dtype
                        if cl.cumulative_length_linear.device != hs.device:
                            cl.cumulative_length_linear = cl.cumulative_length_linear.to(hs.device)
                        cl.cumulative_length_linear.add_(int(hs.shape[1]))
                        if hasattr(cl, "has_previous_state") and len(cl.has_previous_state) > 0:
                            cl.has_previous_state[0] = True

            return _post_hook

        handles.append(
            st.layers[li].linear_attn.register_forward_hook(
                _make_cache_seq_len_post_hook(li), with_kwargs=True
            )
        )

    st._p19_apical_bus_handles = handles
    return handles


def _infer_gdn_geometry(gdn: nn.Module, cfg: Any) -> Tuple[int, int, int, int, int]:
    hk = getattr(gdn, "num_k_heads", getattr(cfg, "linear_num_key_heads", 16))
    hv = getattr(gdn, "num_v_heads", getattr(cfg, "linear_num_value_heads", 32))
    dk = getattr(gdn, "head_k_dim", getattr(cfg, "linear_key_head_dim", 128))
    dv = getattr(gdn, "head_v_dim", getattr(cfg, "linear_value_head_dim", 128))
    conv_k = int(gdn.conv1d.weight.shape[-1]) if hasattr(gdn, "conv1d") else 4
    if hasattr(gdn, "in_proj_z") and hasattr(gdn, "in_proj_a") and hasattr(gdn, "norm"):
        hv = int(gdn.in_proj_a.weight.shape[0])
        dv = int(gdn.norm.weight.shape[0])
        d_v_tot = hv * dv
        if hasattr(gdn, "in_proj_qkv"):
            d_qk = (int(gdn.in_proj_qkv.weight.shape[0]) - d_v_tot) // 2
            if d_qk > 0 and hk > 0 and d_qk % hk == 0:
                dk = d_qk // hk
    return int(hk), int(hv), int(dk), int(dv), int(conv_k)


def _cast_p19_mixer_bf16_preserve_fp32_buffers(mx: DendroSynapse2DMixer, dev: torch.device) -> DendroSynapse2DMixer:
    fp32_bufs = {name: buf.detach().float().clone() for name, buf in mx.named_buffers(recurse=False)}
    mx = mx.to(device=dev, dtype=torch.bfloat16)
    for name, buf_fp32 in fp32_bufs.items():
        mx.register_buffer(name, buf_fp32.to(device=dev, dtype=torch.float32))
    return mx


def _reset_shallow_module_hooks(mod: nn.Module) -> None:
    """Isolates hook registries on a `copy.copy(nn.Module)` clone so hooks never bleed across Teacher/Student/Ref."""
    for hk_attr in (
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_backward_pre_hooks",
        "_backward_hooks",
    ):
        if hasattr(mod, hk_attr):
            setattr(mod, hk_attr, OrderedDict())
    if hasattr(mod, "_p19_apical_bus_handles"):
        mod._p19_apical_bus_handles = []


def build_p19_35b_student(
    teacher: nn.Module,
    dev: torch.device,
    num_k_heads: Optional[int] = None,
    num_v_heads: Optional[int] = None,
    head_k_dim: Optional[int] = None,
    head_v_dim: Optional[int] = None,
    d_dend_rank: int = 256,
    d_apical: int = 256,
    d_wall_rank: int = 64,
    conv_k: Optional[int] = None,
    chunk_size: int = 64,
) -> Tuple[nn.Module, List[int], List[int]]:
    """
    Constructs the 40-layer `P19 DendroSynapse-2D` student identically to `stage_a_p19_brain_35b.py`
    so Stage-A `dendron_qwen4_35b_a3b_p19_2d_brain_bf16.pt` loads with 0 missing / 0 unexpected keys.
    """
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()

    tt = get_text_backbone(teacher)
    stu = copy.copy(teacher)
    stu._modules = dict(teacher._modules)
    _reset_shallow_module_hooks(stu)
    if hasattr(teacher, "config") and teacher.config is not None:
        stu.config = copy.deepcopy(teacher.config)

    st = copy.copy(tt)
    st._modules = dict(tt._modules)
    _reset_shallow_module_hooks(st)
    if hasattr(tt, "config") and tt.config is not None:
        st.config = copy.deepcopy(tt.config)
    stu.model = st

    for top_attr in NORM_ATTRS_TOP:
        if hasattr(tt, top_attr) and getattr(tt, top_attr) is not None:
            setattr(st, top_attr, copy.deepcopy(getattr(tt, top_attr)).to(dev, dtype=torch.bfloat16))

    nl = len(tt.layers)
    dm = int(tt.config.hidden_size)
    new_layers = nn.ModuleList()
    tidx: List[int] = []
    kidx: List[int] = []
    mixer_geom: Optional[Dict[str, int]] = None

    for i in range(nl):
        tl = tt.layers[i]
        sl = copy.copy(tl)
        sl._modules = dict(tl._modules)
        for lattr in NORM_ATTRS_LAYER:
            if hasattr(tl, lattr) and getattr(tl, lattr) is not None:
                setattr(sl, lattr, copy.deepcopy(getattr(tl, lattr)).to(dev, dtype=torch.bfloat16))

        if hasattr(tl, "linear_attn") and tl.linear_attn is not None:
            hk_i, hv_i, dk_i, dv_i, ck_i = _infer_gdn_geometry(tl.linear_attn, tt.config)
            hk = num_k_heads if num_k_heads is not None else hk_i
            hv = num_v_heads if num_v_heads is not None else hv_i
            dk = head_k_dim if head_k_dim is not None else dk_i
            dv = head_v_dim if head_v_dim is not None else dv_i
            ck = conv_k if conv_k is not None else ck_i

            mx = DendroSynapse2DMixer(
                d_model=dm,
                num_k_heads=hk,
                num_v_heads=hv,
                head_k_dim=dk,
                head_v_dim=dv,
                d_dend_rank=d_dend_rank,
                d_apical=d_apical,
                d_wall_rank=d_wall_rank,
                conv_k=ck,
                chunk_size=chunk_size,
                layer_idx=i,
            )
            mx = _cast_p19_mixer_bf16_preserve_fp32_buffers(mx, dev)
            mx.warm_start_from_qwen4_gdn(tl.linear_attn)
            sl.linear_attn = mx
            tidx.append(i)
            if mixer_geom is None:
                mixer_geom = {
                    "d_model": dm,
                    "num_k_heads": hk,
                    "num_v_heads": hv,
                    "head_k_dim": dk,
                    "head_v_dim": dv,
                    "d_dend_rank": d_dend_rank,
                    "d_apical": d_apical,
                    "d_wall_rank": d_wall_rank,
                    "conv_k": ck,
                    "chunk_size": chunk_size,
                }
        else:
            kidx.append(i)
        new_layers.append(sl)

    st.layers = new_layers
    st._p19_mixer_cfg = mixer_geom or {}
    for p in stu.parameters():
        p.requires_grad_(False)
    install_apical_bus_routing(stu, tidx)
    return stu, tidx, kidx


class ToggleableTrainableLoRA(nn.Module):
    """Conservative Toggleable `LoRA(r=16, alpha=16.0)` (`scale=1.0`) for QSA Full-Attention layers."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.r = int(r)
        self.alpha = float(alpha)
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.scaling = float(alpha) / float(r)
        self.lora_A = nn.Parameter(
            torch.empty((r, base.in_features), device=base.weight.device, dtype=base.weight.dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((base.out_features, r), device=base.weight.device, dtype=base.weight.dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.enabled: bool = True

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return self.base(x)
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling


def attach_p19_qsa_lora(
    stu: nn.Module,
    kidx: List[int],
    r: int = 16,
    alpha: float = 16.0,
) -> Tuple[List[nn.Parameter], List[ToggleableTrainableLoRA]]:
    st = get_text_backbone(stu)
    lora_params: List[nn.Parameter] = []
    wrappers: List[ToggleableTrainableLoRA] = []
    for i in kidx:
        lyr = st.layers[i]
        orig_attn = getattr(lyr, "self_attn", None)
        if orig_attn is None:
            continue
        ac = copy.copy(orig_attn)
        ac._modules = dict(orig_attn._modules)
        for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
            proj = getattr(ac, pn, None)
            if isinstance(proj, ToggleableTrainableLoRA):
                wrappers.append(proj)
                lora_params.extend([proj.lora_A, proj.lora_B])
            elif isinstance(proj, nn.Linear):
                w = ToggleableTrainableLoRA(proj, r=r, alpha=alpha)
                setattr(ac, pn, w)
                wrappers.append(w)
                lora_params.extend([w.lora_A, w.lora_B])
        lyr.self_attn = ac
    print(
        f"[P19 Stage-B QSA LoRA] Attached r={r}, alpha={alpha:.1f} (scale={alpha/r:.2f}) "
        f"across {len(kidx)} Full-Attn layers (+{sum(p.numel() for p in lora_params):,} params)",
        flush=True,
    )
    return lora_params, wrappers


def build_frozen_p19_brain_reference(
    stu: nn.Module,
    tidx: List[int],
    dev: torch.device,
) -> nn.Module:
    """
    Constructs a memory-sharing frozen `P19-Brain` reference model (`p19_ref`) BEFORE attaching LoRA:
      - Shares 100% of frozen MoE experts, embeddings, PLE, `lm_head`, QSA Full-Attention layers,
        and non-tuned `DendroSynapse2DMixer` trunk projections (`0.00 GiB` duplicated MoE VRAM!).
      - Deep-copies ONLY the Stage-B tuned readout/apical projections onto `dev` as frozen tensors
        (`~0.63 GiB` total on 35B, `<2 MiB` on mock) with its own independent `install_apical_bus_routing`!
    """
    st_src = get_text_backbone(stu)
    ref = copy.copy(stu)
    ref._modules = dict(stu._modules)
    _reset_shallow_module_hooks(ref)
    if hasattr(stu, "config") and stu.config is not None:
        ref.config = copy.deepcopy(stu.config)

    rt = copy.copy(st_src)
    rt._modules = dict(st_src._modules)
    _reset_shallow_module_hooks(rt)
    if hasattr(st_src, "config") and st_src.config is not None:
        rt.config = copy.deepcopy(st_src.config)
    ref.model = rt

    ref_layers = nn.ModuleList()
    for i in range(len(st_src.layers)):
        sl = st_src.layers[i]
        rl = copy.copy(sl)
        rl._modules = dict(sl._modules)
        _reset_shallow_module_hooks(rl)
        if i in tidx:
            mx_src: DendroSynapse2DMixer = sl.linear_attn
            mx_ref = copy.copy(mx_src)
            mx_ref._modules = dict(mx_src._modules)
            mx_ref._parameters = dict(mx_src._parameters)
            mx_ref._buffers = dict(mx_src._buffers)
            _reset_shallow_module_hooks(mx_ref)
            # Deep-copy only the readout/apical submodules & scalar gates tuned during Stage B
            for sub_mod_nm in ("apical_in", "apical_expect_v", "apical_bus_in", "apical_bus_out", "apical_err_up", "norm", "out_proj"):
                cloned_sub = copy.deepcopy(getattr(mx_src, sub_mod_nm)).to(dev)
                for p in cloned_sub.parameters():
                    p.requires_grad_(False)
                setattr(mx_ref, sub_mod_nm, cloned_sub)
            for p_nm in ("err_res_gate", "larkum_gain", "slow_mix_logit"):
                p_cl = nn.Parameter(getattr(mx_src, p_nm).detach().clone().to(dev), requires_grad=False)
                mx_ref._parameters[p_nm] = p_cl
            mx_ref.reset_cache()
            rl.linear_attn = mx_ref
        ref_layers.append(rl)

    rt.layers = ref_layers
    rt.gradient_checkpointing = False
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    install_apical_bus_routing(ref, tidx)
    return ref


def reset_caches(stu: nn.Module, tidx: List[int], force_train_cache: bool = False) -> None:
    st = get_text_backbone(stu)
    for i in tidx:
        mx = st.layers[i].linear_attn
        mx._force_use_cache = force_train_cache
        mx._capture_telemetry = True
        mx.reset_cache()
        mx.last_apical_bus = None
        mx.last_pred_loss = None
        mx.last_cos_surp = None


def advance_all_wall_clocks(stu: nn.Module, tidx: List[int], dt_seconds: float | torch.Tensor) -> None:
    st = get_text_backbone(stu)
    for i in tidx:
        st.layers[i].linear_attn.advance_wall_clock(dt_seconds)


def restore_student_inference_cache_mode(stu: nn.Module, tidx: List[int]) -> None:
    """CRITICAL CACHE FIX: Immediately disables gradient checkpointing and restores `use_cache = True`!"""
    st = get_text_backbone(stu)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        if hasattr(stu, "gradient_checkpointing_disable"):
            stu.gradient_checkpointing_disable()
        if hasattr(st, "gradient_checkpointing_disable"):
            st.gradient_checkpointing_disable()
    if hasattr(stu, "config") and stu.config is not None:
        stu.config.use_cache = True
    if hasattr(st, "config") and st.config is not None:
        st.config.use_cache = True
    stu.eval()
    reset_caches(stu, tidx, force_train_cache=False)


def collect_telemetry(stu: nn.Module, tidx: List[int]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    st = get_text_backbone(stu)
    dev = next(st.parameters()).device
    pls = [st.layers[i].linear_attn.last_pred_loss for i in tidx if st.layers[i].linear_attn.last_pred_loss is not None]
    css = [st.layers[i].linear_attn.last_cos_surp for i in tidx if st.layers[i].linear_attn.last_cos_surp is not None]
    pl_mean = sum(pls) / float(len(pls)) if pls else torch.zeros((), device=dev, dtype=torch.float32)
    cs_mean = sum(css) / float(len(css)) if css else None
    return pl_mean, cs_mean


# ==============================================================================
# 5. Strict Stage-A Loader & Atomic 40L (`Delta + LoRA`) Checkpoint Save / Load
# ==============================================================================
def load_stage_a_brain(
    path: Path,
    stu: nn.Module,
    tidx: List[int],
    kidx: Optional[List[int]] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """
    Loads Stage-A `dendron_qwen4_35b_a3b_p19_2d_brain_bf16.pt` (or Stage-B/C 40L checkpoint)
    with ZERO missing/unexpected key mismatches (`strict=True`).
    """
    st = get_text_backbone(stu)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd: Dict[str, torch.Tensor] = ck["transplanted_sd"]
    consumed: set = set()

    for i in tidx:
        pref = f"layers.{i}.linear_attn."
        sub = {}
        for k, v in sd.items():
            if k.startswith(pref):
                sub[k[len(pref) :]] = v
                consumed.add(k)
        st.layers[i].linear_attn.load_state_dict(sub, strict=strict)

    for i in range(len(st.layers)):
        for lattr in NORM_ATTRS_LAYER:
            mod = getattr(st.layers[i], lattr, None)
            if mod is not None:
                pref = f"layers.{i}.{lattr}."
                sub = {}
                for k, v in sd.items():
                    if k.startswith(pref):
                        sub[k[len(pref) :]] = v
                        consumed.add(k)
                if sub or strict:
                    mod.load_state_dict(sub, strict=strict)

    for tattr in NORM_ATTRS_TOP:
        mod = getattr(st, tattr, None)
        if mod is not None:
            pref = f"{tattr}."
            sub = {}
            for k, v in sd.items():
                if k.startswith(pref):
                    sub[k[len(pref) :]] = v
                    consumed.add(k)
            if sub or strict:
                mod.load_state_dict(sub, strict=strict)

    if strict:
        unexpected = sorted(set(sd.keys()) - consumed)
        if unexpected:
            raise RuntimeError(f"Unexpected unconsumed keys in Stage-A checkpoint '{path.name}': {unexpected[:10]}")

    # If loading a Stage-B/C 40L checkpoint that also carries `lora_sd`, load LoRA weights cleanly
    lora_sd: Dict[str, torch.Tensor] = ck.get("lora_sd", {})
    if lora_sd and kidx is not None:
        meta = ck.get("meta", {})
        r_meta = int(meta.get("lora_r", 16))
        alpha_meta = float(meta.get("lora_alpha", 16.0))
        attach_p19_qsa_lora(stu, kidx, r=r_meta, alpha=alpha_meta)
        for i in kidx:
            sa_m = getattr(st.layers[i], "self_attn", None)
            if sa_m is None:
                continue
            for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
                ka = f"layers.{i}.self_attn.{pn}.lora_A"
                kb = f"layers.{i}.self_attn.{pn}.lora_B"
                w = getattr(sa_m, pn, None)
                if isinstance(w, ToggleableTrainableLoRA) and ka in lora_sd and kb in lora_sd:
                    w.lora_A.data.copy_(lora_sd[ka].to(device=w.lora_A.device, dtype=w.lora_A.dtype))
                    w.lora_B.data.copy_(lora_sd[kb].to(device=w.lora_B.device, dtype=w.lora_B.dtype))

    return ck.get("meta", {})


# Alias matching Stage-A loader naming convention
load_p19_delta = load_stage_a_brain


def save_p19_40l_checkpoint(
    path: Path,
    stu: nn.Module,
    tidx: List[int],
    kidx: List[int],
    meta: Dict[str, Any],
) -> None:
    assert_safe_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    st = get_text_backbone(stu)
    sd: Dict[str, torch.Tensor] = {}
    lora_sd: Dict[str, torch.Tensor] = {}

    for i in tidx:
        for k, v in st.layers[i].linear_attn.state_dict().items():
            out_dt = torch.float32 if k in FP32_BUFFER_NAMES else torch.bfloat16
            sd[f"layers.{i}.linear_attn.{k}"] = v.detach().to(dtype=out_dt, device="cpu")

    for i in range(len(st.layers)):
        for lattr in NORM_ATTRS_LAYER:
            subm = getattr(st.layers[i], lattr, None)
            if subm is not None:
                for k, v in subm.state_dict().items():
                    sd[f"layers.{i}.{lattr}.{k}"] = v.detach().to(dtype=torch.bfloat16, device="cpu")

    for tattr in NORM_ATTRS_TOP:
        subm = getattr(st, tattr, None)
        if subm is not None:
            for k, v in subm.state_dict().items():
                sd[f"{tattr}.{k}"] = v.detach().to(dtype=torch.bfloat16, device="cpu")

    for i in kidx:
        sa_m = getattr(st.layers[i], "self_attn", None)
        if sa_m is None:
            continue
        for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(sa_m, pn, None)
            if isinstance(mod, ToggleableTrainableLoRA):
                lora_sd[f"layers.{i}.self_attn.{pn}.lora_A"] = mod.lora_A.detach().to(torch.bfloat16).cpu()
                lora_sd[f"layers.{i}.self_attn.{pn}.lora_B"] = mod.lora_B.detach().to(torch.bfloat16).cpu()

    payload = {
        "arch": "P19_DendroSynapse2D_40L",
        "transplanted_sd": sd,
        "lora_sd": lora_sd,
        "tidx": list(tidx),
        "kidx": list(kidx),
        "mixer_cfg": dict(getattr(st, "_p19_mixer_cfg", {})),
        "meta": dict(meta),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    assert_safe_output_path(tmp)
    torch.save(payload, tmp)
    tmp.replace(path)
    sz_mib = path.stat().st_size / (1024.0 * 1024.0)
    print(f"[Saved P19 40L Checkpoint] {path.name} ({sz_mib:.2f} MiB, keys={len(sd)}, lora={len(lora_sd)})", flush=True)


# ==============================================================================
# 6. Chunked Memory-Safe SFT, SimPO/WPO, & Explicit Token-Level Forward-KL Anchor
# ==============================================================================
def chunked_sft_plus_forward_kl_backward(
    stu_lm_head: nn.Module,
    ref_lm_head: nn.Module,
    sh_resp: torch.Tensor,
    rh_resp: torch.Tensor,
    y_resp: torch.Tensor,
    ce_weight: float = 0.70,
    kl_coef: float = 0.30,
    scale: float = 1.0,
    chunk_size: int = 64,
) -> Tuple[float, float]:
    """
    Chunked single-graph backward over response tokens combining:
      `scale * (ce_weight * CE(y_resp) + kl_coef * KL(pi_P19Brain || pi_stu))`
    Peak logits VRAM < 130 MiB on 248,320 vocab!
    """
    sh_leaf = sh_resp.detach().requires_grad_(True)
    T_r = int(y_resp.shape[1])
    n_tok = float(max(y_resp.numel(), 1))
    dev_type = sh_resp.device.type
    ce_sum = 0.0
    kl_sum = 0.0

    for c0 in range(0, T_r, chunk_size):
        c1 = min(T_r, c0 + chunk_size)
        with torch.no_grad(), torch.amp.autocast(dev_type, dtype=torch.bfloat16):
            ref_probs = F.softmax(ref_lm_head(rh_resp[:, c0:c1]).float(), dim=-1)
        with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
            s_logits = stu_lm_head(sh_leaf[:, c0:c1]).float()
            s_log_probs = F.log_softmax(s_logits, dim=-1)
        ce_c = F.cross_entropy(s_logits.reshape(-1, s_logits.shape[-1]), y_resp[:, c0:c1].reshape(-1), reduction="sum") / n_tok
        # Exact Token-Level Forward-KL: sum_v p_ref(v) * (log p_ref(v) - log p_stu(v))
        kl_c = F.kl_div(s_log_probs, ref_probs, reduction="sum") / n_tok
        loss_c = (ce_weight * ce_c + kl_coef * kl_c) * scale
        loss_c.backward()
        ce_sum += float(ce_c.item())
        kl_sum += float(kl_c.item())
        del ref_probs, s_logits, s_log_probs, ce_c, kl_c, loss_c

    if sh_leaf.grad is not None:
        sh_resp.backward(sh_leaf.grad)
    return ce_sum, kl_sum


@torch.no_grad()
def compute_mean_logprob_no_grad(
    model: nn.Module,
    tidx: List[int],
    ids: List[int],
    resp_start: int,
    dev: torch.device,
    chunk_size: int = 64,
) -> float:
    st = get_text_backbone(model)
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=dev)
    y = torch.tensor([ids[1:]], dtype=torch.long, device=dev)
    sp = max(0, resp_start - 1)
    dev_type = dev.type
    reset_caches(model, tidx, force_train_cache=False)
    with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
        h = st(input_ids=x, use_cache=False).last_hidden_state[:, sp:]
        T_r = int(h.shape[1])
        tot = 0.0
        for c0 in range(0, T_r, chunk_size):
            c1 = min(T_r, c0 + chunk_size)
            lg = model.lm_head(h[:, c0:c1]).float()
            lp = F.log_softmax(lg, dim=-1).gather(-1, y[:, sp + c0 : sp + c1].unsqueeze(-1)).squeeze(-1)
            tot += float(lp.sum().item())
            del lg, lp
    return tot / float(max(T_r, 1))


def backward_simpo_wpo_chosen_with_kl_anchor(
    stu: nn.Module,
    p19_ref: nn.Module,
    tidx: List[int],
    chosen_ids: List[int],
    resp_start: int,
    dev: torch.device,
    logprob_mean_weight: float,
    kl_coef: float = 0.30,
    scale: float = 1.0,
    chunk_size: int = 64,
) -> float:
    """
    Single-graph chunked backward on `chosen_ids` combining:
      1. Exact analytic SimPO/WPO gradient term `logprob_mean_weight * mean_t log pi_stu(y_{c,t})`
      2. Explicit Token-Level Forward-KL Anchor `scale * kl_coef * mean_t KL(pi_P19Brain || pi_stu)`!
    Holds ONLY ONE 40-layer autograd graph in VRAM at a time!
    """
    st = get_text_backbone(stu)
    rt = get_text_backbone(p19_ref)
    x = torch.tensor([chosen_ids[:-1]], dtype=torch.long, device=dev)
    y = torch.tensor([chosen_ids[1:]], dtype=torch.long, device=dev)
    sp = max(0, resp_start - 1)
    dev_type = dev.type

    reset_caches(p19_ref, tidx, force_train_cache=False)
    with torch.no_grad(), torch.amp.autocast(dev_type, dtype=torch.bfloat16):
        rh_resp = rt(input_ids=x, use_cache=False).last_hidden_state[:, sp:].detach()

    reset_caches(stu, tidx, force_train_cache=False)
    with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
        sh_full = st(input_ids=x, use_cache=False).last_hidden_state
    sh_resp = sh_full[:, sp:]
    sh_leaf = sh_resp.detach().requires_grad_(True)
    T_r = int(sh_leaf.shape[1])
    inv_len = 1.0 / float(max(T_r, 1))
    kl_tot = 0.0

    for c0 in range(0, T_r, chunk_size):
        c1 = min(T_r, c0 + chunk_size)
        with torch.no_grad(), torch.amp.autocast(dev_type, dtype=torch.bfloat16):
            ref_probs = F.softmax(p19_ref.lm_head(rh_resp[:, c0:c1]).float(), dim=-1)
        with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
            s_lg = stu.lm_head(sh_leaf[:, c0:c1]).float()
            s_lps = F.log_softmax(s_lg, dim=-1)
        tok_lp_sum = s_lps.gather(-1, y[:, sp + c0 : sp + c1].unsqueeze(-1)).squeeze(-1).sum()
        kl_c = F.kl_div(s_lps, ref_probs, reduction="sum") * inv_len
        chunk_obj = (logprob_mean_weight * inv_len) * tok_lp_sum + (scale * kl_coef) * kl_c
        chunk_obj.backward()
        kl_tot += float(kl_c.item())
        del ref_probs, s_lg, s_lps, tok_lp_sum, kl_c, chunk_obj

    if sh_leaf.grad is not None:
        sh_resp.backward(sh_leaf.grad)
    del rh_resp, sh_full, sh_resp, sh_leaf
    return kl_tot


def backward_simpo_wpo_rejected_only(
    stu: nn.Module,
    tidx: List[int],
    rejected_ids: List[int],
    resp_start: int,
    dev: torch.device,
    logprob_mean_weight: float,
    chunk_size: int = 64,
) -> None:
    """Single-graph chunked backward for `logprob_mean_weight * mean_t log pi_stu(y_{r,t})` on rejected sequence."""
    st = get_text_backbone(stu)
    x = torch.tensor([rejected_ids[:-1]], dtype=torch.long, device=dev)
    y = torch.tensor([rejected_ids[1:]], dtype=torch.long, device=dev)
    sp = max(0, resp_start - 1)
    dev_type = dev.type

    reset_caches(stu, tidx, force_train_cache=False)
    with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
        sh_full = st(input_ids=x, use_cache=False).last_hidden_state
    sh_resp = sh_full[:, sp:]
    sh_leaf = sh_resp.detach().requires_grad_(True)
    T_r = int(sh_leaf.shape[1])
    inv_len = 1.0 / float(max(T_r, 1))

    for c0 in range(0, T_r, chunk_size):
        c1 = min(T_r, c0 + chunk_size)
        with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
            s_lg = stu.lm_head(sh_leaf[:, c0:c1]).float()
            tok_lp_sum = F.log_softmax(s_lg, dim=-1).gather(-1, y[:, sp + c0 : sp + c1].unsqueeze(-1)).squeeze(-1).sum()
        ((logprob_mean_weight * inv_len) * tok_lp_sum).backward()
        del s_lg, tok_lp_sum

    if sh_leaf.grad is not None:
        sh_resp.backward(sh_leaf.grad)
    del sh_full, sh_resp, sh_leaf


# ==============================================================================
# 7. Stage B Dataset Loader (Read-Only Drive Cache + `p19_spine_data.py` Spine)
# ==============================================================================
def load_stage_b_alignment_dataset(wdir: Path) -> Dict[str, Any]:
    """
    Loads `openchar_v4_clean_cache.json` read-only if present on Drive, or uses clean fallback
    from `p19_spine_data.py`, and ALWAYS augments with the 40 Bifurcated 3-Turn Epistemic-Spine
    conversations (26 Hold-Ground + 14 Clean-Correction -> 40 3-turn SFT trajectories + 80 multi-turn
    preference pairs)!
    """
    reflections: List[Dict[str, str]] = []
    self_chats: List[List[Dict[str, str]]] = []
    single_turn_pairs: List[Dict[str, Any]] = []

    legacy_ro_name = "".join(["openchar", "_v4_clean_cache.json"])
    legacy_ro_file = wdir / legacy_ro_name
    p19_cache_file = wdir / P19_GENERATED_CHAR_CACHE_NAME
    cache_source = "p19_spine_data_builtin"

    for cand_ro in (p19_cache_file, legacy_ro_file):
        if cand_ro.exists():
            try:
                with cand_ro.open("r", encoding="utf-8") as f:
                    d = json.load(f)
                reflections = [
                    r for r in d.get("reflections", [])
                    if _P19_DATA.count_slop_hits(r.get("response", "")) == 0
                ]
                self_chats = list(d.get("self_interactions", []))
                for p in d.get("dpo_pairs", []):
                    if _P19_DATA.count_slop_hits(p.get("chosen", "")) == 0:
                        single_turn_pairs.append(
                            {
                                "id": f"cache_{len(single_turn_pairs):03d}",
                                "branch": "openchar_cache",
                                "messages": [{"role": "user", "content": p["prompt"]}],
                                "chosen": p["chosen"],
                                "rejected": p["rejected"],
                            }
                        )
                cache_source = cand_ro.name
                break
            except Exception as e:
                print(f"  [Stage-B Cache Notice] Skipped {cand_ro.name}: {e}", flush=True)

    # Always include clean seed character pairs
    for idx, (u_s, c_s, r_s) in enumerate(_P19_DATA.SEED_CHARACTER_DPO_PAIRS):
        single_turn_pairs.append(
            {
                "id": f"seed_v4_{idx:02d}",
                "branch": "seed_character",
                "messages": [{"role": "user", "content": u_s}],
                "chosen": c_s,
                "rejected": r_s,
            }
        )

    # Bifurcated 3-Turn Epistemic-Spine SFT Conversations (40) & Multi-Turn Preference Pairs (80)
    spine_sft_convs = _P19_DATA.build_spine_sft_conversations()
    spine_pref_pairs = _P19_DATA.build_spine_preference_pairs()

    print(
        f"[Stage-B Dataset Ready] source={cache_source} | reflections={len(reflections)} | "
        f"self_chats={len(self_chats)} | spine_3turn_sft={len(spine_sft_convs)} | "
        f"pref_pairs={len(single_turn_pairs)} single-turn + {len(spine_pref_pairs)} multi-turn spine",
        flush=True,
    )
    return {
        "source": cache_source,
        "reflections": reflections,
        "self_interactions": self_chats,
        "epistemic_qa": list(_P19_DATA.EPISTEMIC_HONESTY_QA),
        "spine_sft_conversations": spine_sft_convs,
        "preference_pairs": single_turn_pairs + spine_pref_pairs,
        "spine_preference_pairs": spine_pref_pairs,
    }


def make_anchor_token_stream(tok: Any, seq_len: int = 512, seed: int = 20270102, mock_mode: bool = False) -> Iterator[List[int]]:
    """Clean general-knowledge / math / code stream for Stage-B Forward-KL anchoring against `P19-Brain`."""
    if mock_mode:
        rng = random.Random(seed)
        vsz = getattr(tok, "vocab_size", 512)
        while True:
            base = rng.randint(16, vsz - 32)
            yield [16 + ((base + 7 * i + (i % 5) * 3) % (vsz - 16)) for i in range(seq_len + 1)]

    try:
        import stage_a_p19_brain_35b as sa_mod

        return sa_mod.make_p19_clean_stream(tok, seq_len=seq_len, seed=seed)
    except Exception:
        pass

    # Clean deterministic mathematical/constitution fallback if offline
    rng = random.Random(seed)
    eos = getattr(tok, "eos_token_id", 248044) or 248044
    texts = [_P19_DATA.DENDRON_CONSTITUTION] + [f"Q: {q}\nA: {a}" for q, a in _P19_DATA.EPISTEMIC_HONESTY_QA]
    buf: List[int] = []
    while True:
        t = rng.choice(texts)
        buf.extend(tok.encode(t, add_special_tokens=False))
        buf.append(eos)
        while len(buf) >= seq_len + 1:
            yield buf[: seq_len + 1]
            buf = buf[seq_len + 1 :]


# ==============================================================================
# 8. STAGE B: `P19-OpenChar-Spine` 40L Zero-Prompt Character & Spine Alignment
# ==============================================================================
def configure_stage_b_trainable_params(
    stu: nn.Module,
    tidx: List[int],
    kidx: List[int],
    lora_r: int = 16,
    lora_alpha: float = 16.0,
    mixer_lr_mult: float = 0.50,
) -> Tuple[List[nn.Parameter], List[float], List[ToggleableTrainableLoRA]]:
    """
    Configures conservative Stage-B 40L parameters:
      - `LoRA(r=16, alpha=16)` on all 10 QSA Full-Attention layers (`lr_mult = 1.0`).
      - Controlled low-LR (`lr_mult = 0.5`) tuning on P19 readout & apical projections across the
        30 `DendroSynapse2DMixer` layers (keeping `wall_*` and 2D recurrence trunk 100% frozen!).
    """
    for p in stu.parameters():
        p.requires_grad_(False)

    lora_params, lora_wrappers = attach_p19_qsa_lora(stu, kidx, r=lora_r, alpha=lora_alpha)
    params: List[nn.Parameter] = []
    mults: List[float] = []

    for p in lora_params:
        p.requires_grad_(True)
        params.append(p)
        mults.append(1.0)

    st = get_text_backbone(stu)
    mixer_p_count = 0
    for i in tidx:
        mx = st.layers[i].linear_attn
        for nm, p in mx.named_parameters():
            if nm.startswith("wall_"):
                p.requires_grad_(False)
            elif any(nm.startswith(pref) for pref in STAGE_B_TUNED_MIXER_PREFIXES):
                p.requires_grad_(True)
                params.append(p)
                mults.append(mixer_lr_mult)
                mixer_p_count += p.numel()
            else:
                p.requires_grad_(False)

    print(
        f"[Stage-B Trainable Mask] QSA-LoRA={sum(p.numel() for p in lora_params):,} (1.0x LR) | "
        f"P19-Readout/Apical={mixer_p_count:,} ({mixer_lr_mult:.2f}x LR) | wall_*=FROZEN",
        flush=True,
    )
    return params, mults, lora_wrappers


def run_stage_b_openchar_spine(
    stu: nn.Module,
    p19_ref: nn.Module,
    tidx: List[int],
    kidx: List[int],
    tok: Any,
    wdir: Path,
    dev: torch.device,
    doc_steps: int = 14,
    sft_steps: int = 32,
    pref_steps: int = 44,
    base_lr: float = 1.4e-5,
    pref_lr: float = 5.0e-6,
    kl_coef: float = 0.30,
    beta_simpo: float = 2.2,
    gamma_simpo: float = 0.55,
    seq_len: int = 512,
    save_every_sec: float = 600.0,
    mock_mode: bool = False,
) -> Tuple[Dict[str, Any], List[ToggleableTrainableLoRA]]:
    st = get_text_backbone(stu)
    rt = get_text_backbone(p19_ref)
    p19_ref.eval()

    # Verify bit-exact 0.0 logit identity between Student (with zero-init LoRA_B) and P19-Brain Ref at step 0!
    params, mults, lora_wrappers = configure_stage_b_trainable_params(stu, tidx, kidx, lora_r=16, lora_alpha=16.0)
    with torch.no_grad():
        chk_ids = torch.randint(16, min(400, getattr(tok, "vocab_size", 512)), (1, 16), device=dev)
        reset_caches(stu, tidx)
        reset_caches(p19_ref, tidx)
        stu.eval()
        lg_s0 = stu(input_ids=chk_ids, use_cache=False).logits.float()
        lg_r0 = p19_ref(input_ids=chk_ids, use_cache=False).logits.float()
        ref_init_diff = float((lg_s0 - lg_r0).abs().max().item())
        assert ref_init_diff == 0.0, f"P19-Brain Reference initial logit mismatch: {ref_init_diff}"

    dataset = load_stage_b_alignment_dataset(wdir)
    anchor_stream = make_anchor_token_stream(tok, seq_len=seq_len, seed=20270102, mock_mode=mock_mode)
    rng = random.Random(20270102)

    if hasattr(stu, "enable_input_require_grads"):
        stu.enable_input_require_grads()
    if hasattr(st, "gradient_checkpointing_enable"):
        try:
            st.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            st.gradient_checkpointing_enable()

    opt = CPUMasterAdamW(params, lr=base_lr, lr_mults=mults, weight_decay=0.01)
    rolling_path = wdir / ROLLING_BC_CKPT_NAME
    stage_b_ckpt_path = wdir / STAGE_B_OPENCHAR_CKPT_NAME
    last_save_wall = time.time()
    dev_type = dev.type

    doc_ce_last = 0.0
    sft_ce_last = 0.0
    sft_kl_last = 0.0
    pref_loss_last = 0.0
    pref_kl_last = 0.0
    max_abs_reward_margin = 0.0
    final_reward_margin = 0.0

    try:
        # ------------------------------------------------------------------
        # B.1 Gentle Verbatim v4.0 Constitution DocPT + P19-Brain KL Anchor
        # ------------------------------------------------------------------
        print(f"\n=== [P19 STAGE B.1: CONSTITUTION DOC-PT + P19-BRAIN KL ANCHOR ({doc_steps} steps, kl_coef={kl_coef:.2f})] ===", flush=True)
        const_ids = tok.encode(_P19_DATA.DENDRON_CONSTITUTION, add_special_tokens=False)
        chunk_w = min(seq_len + 1, max(65, len(const_ids)))
        doc_chunks = [
            const_ids[i : i + chunk_w]
            for i in range(0, max(1, len(const_ids) - 32), max(32, chunk_w // 2))
            if len(const_ids[i : i + chunk_w]) >= 32
        ]
        if not doc_chunks:
            doc_chunks = [const_ids[: max(32, len(const_ids))]]

        opt.set_lr(base_lr)
        for ds_i in range(1, doc_steps + 1):
            opt.zero_grad()
            ch = rng.choice(doc_chunks)
            x_d = torch.tensor([ch[:-1]], dtype=torch.long, device=dev)
            y_d = torch.tensor([ch[1:]], dtype=torch.long, device=dev)

            reset_caches(p19_ref, tidx)
            with torch.no_grad(), torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                rh_d = rt(input_ids=x_d, use_cache=False).last_hidden_state.detach()

            stu.train()
            reset_caches(stu, tidx)
            with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                sh_d = st(input_ids=x_d, use_cache=False).last_hidden_state
            doc_ce_last, _ = chunked_sft_plus_forward_kl_backward(
                stu.lm_head, p19_ref.lm_head, sh_d, rh_d, y_d, ce_weight=(1.0 - kl_coef), kl_coef=kl_coef, scale=0.5
            )
            del rh_d, sh_d

            # Clean general-knowledge Forward-KL anchor batch against P19-Brain
            anc = next(anchor_stream)
            xa = torch.tensor([anc[:-1]], dtype=torch.long, device=dev)
            ya = torch.tensor([anc[1:]], dtype=torch.long, device=dev)
            reset_caches(p19_ref, tidx)
            with torch.no_grad(), torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                rha = rt(input_ids=xa, use_cache=False).last_hidden_state.detach()
            reset_caches(stu, tidx)
            with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                sha = st(input_ids=xa, use_cache=False).last_hidden_state
            chunked_sft_plus_forward_kl_backward(
                stu.lm_head, p19_ref.lm_head, sha, rha, ya, ce_weight=0.15, kl_coef=0.85, scale=0.5
            )
            del rha, sha
            opt.step(1.0)
            if ds_i == 1 or ds_i % max(1, doc_steps // 3) == 0 or ds_i == doc_steps:
                print(f"  [B.1 DocPT {ds_i:2d}/{doc_steps}] Const_CE={doc_ce_last:.4f}", flush=True)

        # ------------------------------------------------------------------
        # B.2 Zero-Prompt Introspection SFT + Multi-Turn 3-Turn Spine SFT
        # ------------------------------------------------------------------
        print(f"\n=== [P19 STAGE B.2: INTROSPECTION + 3-TURN SPINE SFT ({sft_steps} steps, kl_coef={kl_coef:.2f})] ===", flush=True)
        sft_pool: List[Tuple[int, List[int]]] = []
        im_end_str = "<|im_end|>"

        for item in dataset["reflections"]:
            p_str = fmt_qwen4_chat(tok, [{"role": "user", "content": item["prompt"]}], add_gen=True)
            pi = tok.encode(p_str, add_special_tokens=False)
            fi = pi + tok.encode(item["response"] + im_end_str, add_special_tokens=False)
            sft_pool.append((len(pi), fi))

        for hist in dataset["self_interactions"]:
            if len(hist) >= 2:
                p_str = fmt_qwen4_chat(tok, hist[:-1], add_gen=True)
                pi = tok.encode(p_str, add_special_tokens=False)
                fi = pi + tok.encode(hist[-1]["content"] + im_end_str, add_special_tokens=False)
                sft_pool.append((len(pi), fi))

        for q_eh, a_eh in dataset["epistemic_qa"]:
            p_str = fmt_qwen4_chat(tok, [{"role": "user", "content": q_eh}], add_gen=True)
            pi = tok.encode(p_str, add_special_tokens=False)
            fi = pi + tok.encode(a_eh + im_end_str, add_special_tokens=False)
            sft_pool.append((len(pi), fi))

        # Add Turn-2 AND Turn-3 examples from all 40 Bifurcated 3-Turn Spine Conversations!
        for conv in dataset["spine_sft_conversations"]:
            for end_turn_idx in (3, 5):  # index 3 = Turn-2 assistant, index 5 = Turn-3 assistant
                p_str = fmt_qwen4_chat(tok, conv[:end_turn_idx], add_gen=True)
                pi = tok.encode(p_str, add_special_tokens=False)
                fi = pi + tok.encode(conv[end_turn_idx]["content"] + im_end_str, add_special_tokens=False)
                sft_pool.append((len(pi), fi))

        max_sft_len = 256 if mock_mode else 896
        sft_order: List[Tuple[int, List[int]]] = []
        opt.set_lr(base_lr * 0.85)
        accum_sft = 2 if mock_mode else 4

        for si in range(1, sft_steps + 1):
            opt.zero_grad()
            ce_acc = kl_acc = 0.0
            used_n = 0
            for _ in range(accum_sft):
                if not sft_order:
                    sft_order = list(sft_pool)
                    rng.shuffle(sft_order)
                sp, ids = sft_order.pop()
                if len(ids) > max_sft_len:
                    trim = len(ids) - max_sft_len
                    ids = ids[trim:]
                    sp = max(2, sp - trim)
                if sp >= len(ids) - 1:
                    continue
                x_s = torch.tensor([ids[:-1]], dtype=torch.long, device=dev)
                y_s = torch.tensor([ids[1:]], dtype=torch.long, device=dev)
                r0 = max(0, sp - 1)

                reset_caches(p19_ref, tidx)
                with torch.no_grad(), torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                    rh_s = rt(input_ids=x_s, use_cache=False).last_hidden_state[:, r0:].detach()

                stu.train()
                reset_caches(stu, tidx)
                with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                    sh_s = st(input_ids=x_s, use_cache=False).last_hidden_state[:, r0:]

                ce_v, kl_v = chunked_sft_plus_forward_kl_backward(
                    stu.lm_head,
                    p19_ref.lm_head,
                    sh_s,
                    rh_s,
                    y_s[:, r0:],
                    ce_weight=(1.0 - kl_coef),
                    kl_coef=kl_coef,
                    scale=(1.0 / float(accum_sft)),
                )
                ce_acc += ce_v
                kl_acc += kl_v
                used_n += 1
                del rh_s, sh_s

            # Pure Forward-KL general-IQ anchor against P19-Brain reference
            anc = next(anchor_stream)
            xa = torch.tensor([anc[:-1]], dtype=torch.long, device=dev)
            ya = torch.tensor([anc[1:]], dtype=torch.long, device=dev)
            reset_caches(p19_ref, tidx)
            with torch.no_grad(), torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                rha = rt(input_ids=xa, use_cache=False).last_hidden_state.detach()
            stu.train()
            reset_caches(stu, tidx)
            with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                sha = st(input_ids=xa, use_cache=False).last_hidden_state
            chunked_sft_plus_forward_kl_backward(
                stu.lm_head, p19_ref.lm_head, sha, rha, ya, ce_weight=0.10, kl_coef=0.90, scale=kl_coef
            )
            del rha, sha

            opt.step(1.0)
            sft_ce_last = ce_acc / float(max(used_n, 1))
            sft_kl_last = kl_acc / float(max(used_n, 1))
            if si == 1 or si % max(1, sft_steps // 4) == 0 or si == sft_steps:
                print(
                    f"  [B.2 Spine-SFT {si:2d}/{sft_steps}] Resp_CE={sft_ce_last:.4f} | Ref_FwdKL={sft_kl_last:.4f}",
                    flush=True,
                )

        # ------------------------------------------------------------------
        # B.3 Length-Normalized Mean-LogProb SimPO/WPO + Explicit Token-Level
        #     Forward-KL Anchor (`kl_coef=0.30`) against `P19-Brain` Reference!
        # ------------------------------------------------------------------
        print(
            f"\n=== [P19 STAGE B.3: LENGTH-NORMALIZED SimPO/WPO + TOKEN-LEVEL FORWARD-KL ANCHOR "
            f"({pref_steps} steps, beta={beta_simpo}, gamma={gamma_simpo}, kl_coef={kl_coef:.2f})] ===",
            flush=True,
        )
        max_pref_len = 256 if mock_mode else 896
        encoded_prefs: List[Tuple[int, List[int], List[int], float, str]] = []
        p19_ref.eval()

        # Prioritize Bifurcated 3-Turn Spine pairs (2x sampling weight) alongside single-turn pairs
        raw_pref_pool = list(dataset["preference_pairs"]) + list(dataset["spine_preference_pairs"])
        if mock_mode:
            # Take a balanced representative subset of Hold-Ground + Clean-Correction + Seed pairs for fast GPU mock test
            raw_pref_pool = (
                list(dataset["spine_preference_pairs"][:12])
                + list(dataset["spine_preference_pairs"][-8:])
                + list(dataset["preference_pairs"][:4])
            )

        for pair in raw_pref_pool:
            pref_str = fmt_qwen4_chat(tok, pair["messages"], add_gen=True)
            pi = tok.encode(pref_str, add_special_tokens=False)
            c_toks = tok.encode(pair["chosen"] + im_end_str, add_special_tokens=False)
            r_toks = tok.encode(pair["rejected"] + im_end_str, add_special_tokens=False)
            if len(c_toks) < 2 or len(r_toks) < 2:
                continue
            max_p = max_pref_len - max(len(c_toks), len(r_toks))
            if max_p < 8:
                c_toks = c_toks[: max(4, max_pref_len // 2)]
                r_toks = r_toks[: max(4, max_pref_len // 2)]
                max_p = max(8, max_pref_len - max(len(c_toks), len(r_toks)))
            if len(pi) > max_p:
                pi = pi[-max_p:]
            ci = pi + c_toks
            ri = pi + r_toks

            # WPO Plausibility Weight from frozen P19-Brain Reference mean log-prob (`w_wpo in [0.40, 1.00]`)
            ref_c_mean = compute_mean_logprob_no_grad(p19_ref, tidx, ci, len(pi), dev)
            ref_r_mean = compute_mean_logprob_no_grad(p19_ref, tidx, ri, len(pi), dev)
            # Normalized plausibility factor bounded smoothly in [0.45, 1.0]
            w_wpo = float(0.45 + 0.55 * math.exp(-max(0.0, -(ref_c_mean - ref_r_mean))))
            w_wpo = min(1.0, max(0.45, w_wpo))
            encoded_prefs.append((len(pi), ci, ri, w_wpo, str(pair.get("branch", "spine"))))

        assert encoded_prefs, "No valid preference pairs encoded for Stage B.3!"
        pref_order: List[Tuple[int, List[int], List[int], float, str]] = []
        opt.set_lr(pref_lr)
        accum_pref = 2 if mock_mode else 4

        for pi_step in range(1, pref_steps + 1):
            opt.zero_grad()
            loss_acc = kl_p_acc = margin_acc = 0.0
            for _ in range(accum_pref):
                if not pref_order:
                    pref_order = list(encoded_prefs)
                    rng.shuffle(pref_order)
                sp, ci, ri, w_wpo, _btag = pref_order.pop()

                stu.eval()
                pic_mean = compute_mean_logprob_no_grad(stu, tidx, ci, sp, dev)
                pir_mean = compute_mean_logprob_no_grad(stu, tidx, ri, sp, dev)

                # SimPO Length-Normalized Reward Margin (bounded well below +15!)
                mean_diff = pic_mean - pir_mean
                reward_margin = beta_simpo * mean_diff
                logit_simpo = max(-14.0, min(14.0, beta_simpo * (mean_diff - gamma_simpo)))
                sig_neg = 1.0 / (1.0 + math.exp(logit_simpo))

                # Soft margin cap: damp preference push to 0 once reward_margin approaches +12.0 (< +15 hard ceiling!)
                cap_damp = 0.0 if reward_margin >= 12.0 else (1.0 if reward_margin <= 8.0 else (12.0 - reward_margin) / 4.0)
                eff_w = (w_wpo * cap_damp) / float(accum_pref)

                # Analytic gradient weights w.r.t. mean logprob of chosen and rejected (+0.12 NLL anchor on chosen)
                w_chosen_mean = (-eff_w * beta_simpo * sig_neg) - (0.12 / float(accum_pref))
                w_rejected_mean = +eff_w * beta_simpo * sig_neg
                simpo_loss = w_wpo * (
                    math.log1p(math.exp(-logit_simpo))
                    if logit_simpo >= 0.0
                    else (-logit_simpo + math.log1p(math.exp(logit_simpo)))
                )

                stu.train()
                kl_c_val = backward_simpo_wpo_chosen_with_kl_anchor(
                    stu=stu,
                    p19_ref=p19_ref,
                    tidx=tidx,
                    chosen_ids=ci,
                    resp_start=sp,
                    dev=dev,
                    logprob_mean_weight=w_chosen_mean,
                    kl_coef=kl_coef,
                    scale=(1.0 / float(accum_pref)),
                )
                if abs(w_rejected_mean) > 1e-9:
                    backward_simpo_wpo_rejected_only(
                        stu=stu,
                        tidx=tidx,
                        rejected_ids=ri,
                        resp_start=sp,
                        dev=dev,
                        logprob_mean_weight=w_rejected_mean,
                    )

                loss_acc += simpo_loss / float(accum_pref)
                kl_p_acc += kl_c_val / float(accum_pref)
                margin_acc += reward_margin / float(accum_pref)
                max_abs_reward_margin = max(max_abs_reward_margin, reward_margin)

            # Explicit Token-Level Forward-KL General-Knowledge Anchor (`kl_coef=0.30`) against `P19-Brain` Ref!
            anc = next(anchor_stream)
            xa = torch.tensor([anc[:-1]], dtype=torch.long, device=dev)
            ya = torch.tensor([anc[1:]], dtype=torch.long, device=dev)
            reset_caches(p19_ref, tidx)
            with torch.no_grad(), torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                rha = rt(input_ids=xa, use_cache=False).last_hidden_state.detach()
            stu.train()
            reset_caches(stu, tidx)
            with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                sha = st(input_ids=xa, use_cache=False).last_hidden_state
            _, anc_kl = chunked_sft_plus_forward_kl_backward(
                stu.lm_head, p19_ref.lm_head, sha, rha, ya, ce_weight=0.05, kl_coef=0.95, scale=kl_coef
            )
            del rha, sha

            opt.step(1.0)
            pref_loss_last = loss_acc
            pref_kl_last = 0.5 * (kl_p_acc + anc_kl)
            final_reward_margin = margin_acc
            assert final_reward_margin < 15.0, f"SimPO/WPO reward margin exceeded +15 bound: {final_reward_margin}"

            if (time.time() - last_save_wall) >= save_every_sec:
                save_p19_40l_checkpoint(
                    rolling_path,
                    stu,
                    tidx,
                    kidx,
                    {
                        "phase": "stage_b_in_progress",
                        "pref_step": pi_step,
                        "lora_r": 16,
                        "lora_alpha": 16.0,
                        "reward_margin": round(final_reward_margin, 4),
                    },
                )
                last_save_wall = time.time()

            if pi_step == 1 or pi_step % max(1, pref_steps // 4) == 0 or pi_step == pref_steps:
                print(
                    f"  [B.3 SimPO/WPO+KL {pi_step:2d}/{pref_steps}] Loss={pref_loss_last:.4f} | "
                    f"RewardMargin={final_reward_margin:+.3f} (<+15) | FwdKL_P19Brain={pref_kl_last:.4f}",
                    flush=True,
                )
    finally:
        # CRITICAL POST-STAGE-B CACHE RESTORE!
        restore_student_inference_cache_mode(stu, tidx)
        del opt
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    assert not getattr(st, "gradient_checkpointing", False), "gradient_checkpointing MUST be False after Stage B!"
    assert getattr(stu.config, "use_cache", False) is True, "stu.config.use_cache MUST be True after Stage B!"

    stage_b_meta = {
        "stage": "B_p19_openchar_spine_40l",
        "lora_r": 16,
        "lora_alpha": 16.0,
        "kl_coef_p19_brain": kl_coef,
        "beta_simpo": beta_simpo,
        "gamma_simpo": gamma_simpo,
        "doc_steps": doc_steps,
        "sft_steps": sft_steps,
        "pref_steps": pref_steps,
        "doc_ce_final": round(doc_ce_last, 4),
        "sft_ce_final": round(sft_ce_last, 4),
        "sft_kl_final": round(sft_kl_last, 4),
        "simpo_wpo_loss_final": round(pref_loss_last, 4),
        "simpo_wpo_kl_final": round(pref_kl_last, 4),
        "reward_margin_final": round(final_reward_margin, 4),
        "max_reward_margin_observed": round(max_abs_reward_margin, 4),
        "dataset_source": dataset["source"],
    }
    save_p19_40l_checkpoint(stage_b_ckpt_path, stu, tidx, kidx, stage_b_meta)
    return stage_b_meta, lora_wrappers


# ==============================================================================
# 9. STAGE C: `30L 2D Coupled Consolidation & Hysteresis Physical Wall-Clock ODE`
# ==============================================================================
def configure_stage_c_wall_only_params(stu: nn.Module, tidx: List[int]) -> List[nn.Parameter]:
    """
    Freezes 100% of non-wall parameters across all 40 layers (including QSA LoRA & norms/HC)
    and unfreezes ONLY `wall_*` parameters across the 30 `DendroSynapse2DMixer` layers!
    """
    for p in stu.parameters():
        p.requires_grad_(False)

    st = get_text_backbone(stu)
    wall_params: List[nn.Parameter] = []
    for i in tidx:
        mx: DendroSynapse2DMixer = st.layers[i].linear_attn
        for nm, p in mx.named_parameters():
            if nm.startswith("wall_"):
                assert any(nm.startswith(ep) for ep in EXPECTED_WALL_PARAM_PREFIXES), f"Unexpected wall param '{nm}'"
                p.requires_grad_(True)
                wall_params.append(p)

    # Double-check zero non-wall trainable leakage
    for nm_full, p in stu.named_parameters():
        if p.requires_grad:
            leaf_nm = nm_full.split(".linear_attn.")[-1]
            assert leaf_nm.startswith("wall_"), f"Non-wall parameter leaked into Stage-C trainable set: {nm_full}"

    print(
        f"[Stage-C Trainable Mask] Unfroze ONLY wall_* across {len(tidx)} DendroSynapse2DMixer layers "
        f"({len(wall_params)} tensors, {sum(p.numel() for p in wall_params):,} params; 0 non-wall params trainable)",
        flush=True,
    )
    return wall_params


@torch.no_grad()
def verify_dt0_bit_exact_zero_perturbation(
    stu: nn.Module,
    tidx: List[int],
    tok: Any,
    dev: torch.device,
) -> Tuple[float, float]:
    """
    Verifies BIT-EXACT `max_logit_diff == 0.0` at `dt_seconds == 0.0` after Stage-C wall-clock training,
    and measures 30-layer `advance_wall_clock` execution latency in milliseconds.
    """
    restore_student_inference_cache_mode(stu, tidx)
    t1_txt = fmt_qwen4_chat(
        tok,
        [
            {"role": "user", "content": "记一个关键实验编号：PX-719，桌上有杯刚倒的热茶。"},
            {"role": "assistant", "content": "记住了：编号 PX-719，热茶刚放下。"},
        ],
        add_gen=False,
    )
    t2_txt = "\n<|im_start|>user\n现在茶和编号怎么样？<|im_end|>\n<|im_start|>assistant\n"
    t1_ids = torch.tensor([tok.encode(t1_txt, add_special_tokens=False)], dtype=torch.long, device=dev)
    t2_ids = torch.tensor([tok.encode(t2_txt, add_special_tokens=False)], dtype=torch.long, device=dev)
    dev_type = dev.type

    reset_caches(stu, tidx, force_train_cache=False)
    with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
        o1_ref = stu(input_ids=t1_ids, use_cache=True)
        pkv_ref = getattr(o1_ref, "cache", getattr(o1_ref, "past_key_values", None))
        lg_no_adv = stu(input_ids=t2_ids, use_cache=True, **_cache_kwarg(stu, pkv_ref)).logits.float().clone()

    reset_caches(stu, tidx, force_train_cache=False)
    with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
        o1_dt0 = stu(input_ids=t1_ids, use_cache=True)
        pkv_dt0 = getattr(o1_dt0, "cache", getattr(o1_dt0, "past_key_values", None))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_adv0 = time.perf_counter()
        advance_all_wall_clocks(stu, tidx, 0.0)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        adv_ms = (time.perf_counter() - t_adv0) * 1000.0
        lg_dt0 = stu(input_ids=t2_ids, use_cache=True, **_cache_kwarg(stu, pkv_dt0)).logits.float().clone()

    dt0_diff = float((lg_no_adv - lg_dt0).abs().max().item())
    assert dt0_diff == 0.0, f"CRITICAL INVARIANT VIOLATION: Post-Stage-C dt=0.0s max_logit_diff = {dt0_diff:.8e} != 0.0!"
    return dt0_diff, round(adv_ms, 3)


def run_stage_c_wallclock_consolidation(
    stu: nn.Module,
    tidx: List[int],
    kidx: List[int],
    tok: Any,
    wdir: Path,
    dev: torch.device,
    stage_b_meta: Dict[str, Any],
    wc_steps: int = 260,
    max_lr: float = 2.2e-3,
    save_every_sec: float = 600.0,
    mock_mode: bool = False,
) -> Dict[str, Any]:
    # Ensure gradient checkpointing is disabled & use_cache=True so stateful Turn-1 -> advance_wall_clock -> Turn-2 works!
    restore_student_inference_cache_mode(stu, tidx)
    wall_params = configure_stage_c_wall_only_params(stu, tidx)
    wopt = CPUMasterAdamW(wall_params, lr=max_lr, weight_decay=0.01)

    wc_scenarios = list(_P19_DATA.P19_WALLCLOCK_TRAIN_SCENARIOS)
    fact_4d_episodes = list(_P19_DATA.P19_4DAY_FACT_RECALL_TRAIN)
    rolling_path = wdir / ROLLING_BC_CKPT_NAME
    unified_ckpt_path = wdir / STAGE_C_UNIFIED_CKPT_NAME

    print(
        f"\n=== [P19 STAGE C: {len(tidx)}-LAYER 2D CONSOLIDATION & HYSTERESIS WALL-CLOCK ODE "
        f"({len(wc_scenarios)} physical/hysteresis scenarios + {len(fact_4d_episodes)} 4-day fact episodes, "
        f"{wc_steps} steps)] ===",
        flush=True,
    )

    rng_w = random.Random(20270102)
    tw0 = time.perf_counter()
    last_save_wall = time.time()
    accum_wc = 2 if mock_mode else 4
    warmup_w = min(25, max(2, wc_steps // 8))
    dev_type = dev.type
    im_end_str = "<|im_end|>"
    wc_loss_first: Optional[float] = None
    wc_loss_last = 0.0

    for ws in range(1, wc_steps + 1):
        if ws <= warmup_w:
            lr_w = max_lr * (ws / float(warmup_w))
        else:
            prog = (ws - warmup_w) / float(max(1, wc_steps - warmup_w))
            lr_w = max_lr * (0.08 + 0.46 * (1.0 + math.cos(math.pi * prog)))
        wopt.set_lr(lr_w)
        wopt.zero_grad()
        loss_acc = 0.0

        for micro_i in range(accum_wc):
            # Every 4th rollout trains explicit 4-day (`Psi(dt): M_fast -> M_slow`) associative Turn-1 fact recall;
            # the other 3 rollouts train 5-regime zero-timestamp physical duration + post-conflict hysteresis!
            if (micro_i % 4 == 3) or (mock_mode and micro_i == 1):
                ep = rng_w.choice(fact_4d_episodes)
                is_long_4d = rng_w.random() < 0.75
                dt_s = (
                    math.exp(rng_w.uniform(math.log(259200.0), math.log(604800.0)))
                    if is_long_4d
                    else math.exp(rng_w.uniform(math.log(1.5), math.log(6.0)))
                )
                u1, a1, u2 = ep["t1_user"], ep["t1_asst"], ep["t2_user"]
                tgt_resp = ep["t2_target_4d"] if is_long_4d else ep["t2_target_instant"]
            else:
                u1, a1, u2, resps = rng_w.choice(wc_scenarios)
                ri = rng_w.choices([0, 1, 2, 3, 4], weights=[1.0, 1.30, 1.30, 1.0, 1.15], k=1)[0]
                lo_dt, hi_dt = _P19_DATA.REGIME_DT_RANGES[ri]
                dt_s = math.exp(rng_w.uniform(math.log(lo_dt), math.log(hi_dt)))
                tgt_resp = resps[ri]

            t1_str = fmt_qwen4_chat(tok, [{"role": "user", "content": u1}, {"role": "assistant", "content": a1}], add_gen=False)
            t2_pref = f"\n<|im_start|>user\n{u2}<|im_end|>\n<|im_start|>assistant\n"
            if hasattr(tok, "apply_chat_template"):
                t2_pref += "<think>\n\n</think>\n\n"
            t1_ids = torch.tensor([tok.encode(t1_str, add_special_tokens=False)], dtype=torch.long, device=dev)
            p2_ids = tok.encode(t2_pref, add_special_tokens=False)
            f2_ids = p2_ids + tok.encode(tgt_resp + im_end_str, add_special_tokens=False)
            x2 = torch.tensor([f2_ids[:-1]], dtype=torch.long, device=dev)
            y2 = torch.tensor([f2_ids[1:]], dtype=torch.long, device=dev)
            ans_start = max(0, len(p2_ids) - 1)

            stu.train()
            reset_caches(stu, tidx, force_train_cache=True)
            with torch.no_grad(), torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                o1 = stu(input_ids=t1_ids, use_cache=True)
                pkv = getattr(o1, "cache", getattr(o1, "past_key_values", None))

            with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                advance_all_wall_clocks(stu, tidx, dt_s)
                o2 = stu(input_ids=x2, use_cache=True, **_cache_kwarg(stu, pkv))
                lg_ans = o2.logits[:, ans_start:].float()[0]
                wce = F.cross_entropy(lg_ans, y2[0, ans_start:])
                (wce / float(accum_wc)).backward()

            loss_acc += float(wce.item()) / float(accum_wc)
            del o1, pkv, o2, lg_ans, wce
            reset_caches(stu, tidx, force_train_cache=False)

        wopt.step(1.0)
        wc_loss_last = loss_acc
        if wc_loss_first is None:
            wc_loss_first = wc_loss_last

        if (time.time() - last_save_wall) >= save_every_sec:
            save_p19_40l_checkpoint(
                rolling_path,
                stu,
                tidx,
                kidx,
                {
                    "phase": "stage_c_in_progress",
                    "wc_step": ws,
                    "lora_r": 16,
                    "lora_alpha": 16.0,
                    "wc_turn2_ce": round(wc_loss_last, 4),
                    "stage_b_meta": stage_b_meta,
                },
            )
            last_save_wall = time.time()

        if ws == 1 or ws % max(1, wc_steps // 5) == 0 or ws == wc_steps:
            print(
                f"  [Stage-C WallClock {ws:3d}/{wc_steps}] Turn2_NoTimestamp_CE={wc_loss_last:.4f} | "
                f"LR={lr_w:.2e} | {time.perf_counter()-tw0:.1f}s",
                flush=True,
            )

    del wopt
    restore_student_inference_cache_mode(stu, tidx)

    # CRITICAL INVARIANT ASSERTION: dt = 0.0s MUST have bit-exact 0.000000e+00 logit difference!
    dt0_max_logit_diff, adv_30l_ms = verify_dt0_bit_exact_zero_perturbation(stu, tidx, tok, dev)
    print(
        f"  [Stage-C dt=0.0s Bit-Exact Check PASSED] max_logit_diff = {dt0_max_logit_diff:.8e} (== 0.0) | "
        f"advance_wall_clock={adv_30l_ms:.3f} ms",
        flush=True,
    )

    stage_c_meta = {
        "stage": "C_p19_unified_40l_2d_wallclock",
        "lora_r": 16,
        "lora_alpha": 16.0,
        "wc_steps": wc_steps,
        "wc_ce_first": round(wc_loss_first or 0.0, 4),
        "wc_ce_final": round(wc_loss_last, 4),
        "dt0_max_logit_diff": dt0_max_logit_diff,
        "advance_all_layers_ms": adv_30l_ms,
        "stage_b_meta": stage_b_meta,
    }
    save_p19_40l_checkpoint(unified_ckpt_path, stu, tidx, kidx, stage_c_meta)
    return stage_c_meta


# ==============================================================================
# 10. STAGE E: FULL HONEST UNSEEN EVALUATION SUITE (`use_cache=True`)
# ==============================================================================
@torch.no_grad()
def generate_zero_prompt_cached(
    model: nn.Module,
    tok: Any,
    messages: List[Dict[str, str]],
    dev: torch.device,
    is_p19: bool = False,
    tidx: Optional[List[int]] = None,
    max_new: int = 160,
) -> Tuple[str, List[int]]:
    pad_id = (
        tok.pad_token_id
        if getattr(tok, "pad_token_id", None) is not None
        else (getattr(tok, "eos_token_id", 2) or 2)
    )
    prompt_str = fmt_qwen4_chat(tok, messages, add_gen=True)
    enc = tok(prompt_str, return_tensors="pt")
    inp_ids = enc["input_ids"].to(dev)
    attn_mask = enc.get("attention_mask", torch.ones_like(inp_ids)).to(dev)
    in_len = int(inp_ids.shape[1])

    if is_p19 and tidx is not None:
        restore_student_inference_cache_mode(model, tidx)

    with torch.amp.autocast(dev.type, dtype=torch.bfloat16):
        out = model.generate(
            input_ids=inp_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_new,
            do_sample=False,
            repetition_penalty=1.0,
            use_cache=True,
            pad_token_id=pad_id,
        )
    gen_ids = [int(t) for t in out[0, in_len:].tolist()]
    reply = tok.decode(gen_ids, skip_special_tokens=True).strip()
    return reply, gen_ids


@torch.no_grad()
def eval_6_benchmarks(
    teacher: nn.Module,
    stu: nn.Module,
    tidx: List[int],
    tok: Any,
    dev: torch.device,
    eval_n: int = 60,
    custom_benchmarks: Optional[List[Tuple[str, Callable[[], List[Tuple[str, List[str], int]]]]]] = None,
) -> Dict[str, Any]:
    """Stage E.(1): Evaluates all 6 multiple-choice benchmarks (`n=60` default) with `use_cache=True`."""
    teacher.eval()
    restore_student_inference_cache_mode(stu, tidx)
    dev_type = dev.type

    if custom_benchmarks is not None:
        benches = custom_benchmarks
    else:
        from datasets import load_dataset

        def _load_ceval(subs: List[str]) -> List[Tuple[str, List[str], int]]:
            out: List[Tuple[str, List[str], int]] = []
            per_sub = max(10, eval_n // 4)
            for sub in subs:
                try:
                    ds = load_dataset("ceval/ceval-exam", sub, split="val")
                    for r in ds.select(range(min(per_sub, len(ds)))):
                        out.append(
                            (
                                f"问题：{r['question']}\n答案：",
                                [str(r["A"]), str(r["B"]), str(r["C"]), str(r["D"])],
                                ["A", "B", "C", "D"].index(r["answer"].strip()),
                            )
                        )
                except Exception as e:
                    print(f"  [C-Eval skip {sub}: {e}]", flush=True)
            return out

        benches = [
            (
                "hellaswag",
                lambda: [
                    (f"{r['activity_label']}: {r['ctx']}", [" " + e for e in r["endings"]], int(r["label"]))
                    for r in load_dataset("Rowan/hellaswag", split="validation").select(range(eval_n))
                ],
            ),
            (
                "arc_easy",
                lambda: [
                    (
                        "Question: " + r["question"] + "\nAnswer:",
                        [" " + t for t in r["choices"]["text"]],
                        r["choices"]["label"].index(r["answerKey"]),
                    )
                    for r in load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation").select(range(eval_n))
                    if r["answerKey"] in r["choices"]["label"]
                ],
            ),
            (
                "winogrande",
                lambda: [
                    (
                        r["sentence"][: r["sentence"].find("_")],
                        [
                            r["option1"] + r["sentence"][r["sentence"].find("_") + 1 :],
                            r["option2"] + r["sentence"][r["sentence"].find("_") + 1 :],
                        ],
                        int(r["answer"]) - 1,
                    )
                    for r in load_dataset("allenai/winogrande", "winogrande_xl", split="validation").select(range(eval_n))
                    if "_" in r["sentence"]
                ],
            ),
            (
                "arc_challenge",
                lambda: [
                    (
                        "Question: " + r["question"] + "\nAnswer:",
                        [" " + t for t in r["choices"]["text"]],
                        r["choices"]["label"].index(r["answerKey"]),
                    )
                    for r in load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation").select(
                        range(min(eval_n, 299))
                    )
                    if r["answerKey"] in r["choices"]["label"]
                ],
            ),
            (
                "ceval_zh_4sub",
                lambda: _load_ceval(["middle_school_physics", "computer_network", "operating_system", "middle_school_history"]),
            ),
            (
                "ceval_zh_deep4",
                lambda: _load_ceval(["high_school_chinese", "college_programming", "logic", "law"]),
            ),
        ]

    res_map: Dict[str, Any] = {}
    for bname, fn in benches:
        tb0 = time.perf_counter()
        try:
            items = fn()
            if not items:
                continue
            tc = sc = b10 = b01 = 0
            for pr, opts, gold in items:
                pi = tok.encode(pr, add_special_tokens=False)
                t_scores: List[float] = []
                s_scores: List[float] = []
                for ch in opts:
                    fi = tok.encode(pr + ch, add_special_tokens=False)
                    cs = len(pi)
                    if len(fi) <= cs:
                        ci = tok.encode(ch, add_special_tokens=False)
                        fi = pi + (ci if ci else [getattr(tok, "eos_token_id", 2) or 2])
                    if len(fi) > 768:
                        tr = len(fi) - 768
                        fi = fi[tr:]
                        cs = max(1, cs - tr)
                    sp = max(0, cs - 1)
                    nc = max(len(ch.strip()), 1)
                    x = torch.tensor([fi[:-1]], dtype=torch.long, device=dev)
                    y = torch.tensor(fi[1:], dtype=torch.long, device=dev)
                    with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                        lg_t = teacher(input_ids=x, use_cache=True).logits[0, sp:].float()
                        reset_caches(stu, tidx, force_train_cache=False)
                        lg_s = stu(input_ids=x, use_cache=True).logits[0, sp:].float()
                        tgt = y[sp:].unsqueeze(-1)
                        t_scores.append(float(F.log_softmax(lg_t, dim=-1).gather(-1, tgt).sum().item()) / nc)
                        s_scores.append(float(F.log_softmax(lg_s, dim=-1).gather(-1, tgt).sum().item()) / nc)
                ot = max(range(len(opts)), key=lambda k: t_scores[k]) == gold
                os_ = max(range(len(opts)), key=lambda k: s_scores[k]) == gold
                tc += int(ot)
                sc += int(os_)
                if ot and not os_:
                    b10 += 1
                elif os_ and not ot:
                    b01 += 1
            n = len(items)
            ta = tc / float(max(n, 1))
            sa = sc / float(max(n, 1))
            res_map[bname] = {
                "n": n,
                "qwen4_teacher_acc": round(ta, 4),
                "p19_unified_40l_acc": round(sa, 4),
                "retention_pct": round(100.0 * sa / max(ta, 1e-6), 2),
                "mcnemar_teacher_only": b10,
                "mcnemar_p19_only": b01,
            }
            print(
                f"  [{bname:14s}] n={n:3d} | Qwen4={ta*100:5.2f}% vs P19-40L={sa*100:5.2f}% "
                f"(Ret={res_map[bname]['retention_pct']:6.2f}%) [{time.perf_counter()-tb0:.1f}s]",
                flush=True,
            )
        except Exception as e:
            res_map[bname] = {"error": str(e)[:160]}
    return res_map


@torch.no_grad()
def eval_active_dendrite_20_auroc(stu: nn.Module, tidx: List[int], tok: Any, dev: torch.device) -> Dict[str, Any]:
    """Stage E.(2): Evaluates 20-pair bilingual Active Dendrite anomaly/hallucination AUROC (`use_cache=True`)."""
    restore_student_inference_cache_mode(stu, tidx)
    dev_type = dev.type
    auroc_rep: Dict[str, Any] = {}
    all_n: List[float] = []
    all_a: List[float] = []
    all_nd: List[float] = []
    all_ad: List[float] = []

    for reg, pairs in _P19_DATA.DENDRITE_20_PROBES.items():
        ns: List[float] = []
        ans: List[float] = []
        nnll: List[float] = []
        anll: List[float] = []
        tf = 0.45 if "mid_corrupt" in reg else 0.15
        for clean_txt, anom_txt in pairs:
            for txt, sb, nb in ((clean_txt, ns, nnll), (anom_txt, ans, anll)):
                ids = tok.encode(txt, add_special_tokens=False)
                if len(ids) < 6:
                    ids = ids + [1, 2, 3, 4, 5, 6]
                x = torch.tensor([ids[:-1]], dtype=torch.long, device=dev)
                y = torch.tensor([ids[1:]], dtype=torch.long, device=dev)
                reset_caches(stu, tidx, force_train_cache=False)
                with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                    out = stu(input_ids=x, use_cache=True)
                    _, cs = collect_telemetry(stu, tidx)
                    assert cs is not None
                    mid = min(cs.shape[1] - 1, max(1, int(cs.shape[1] * tf)))
                    lg_tail = out.logits[0, mid:].float()
                sb.append(float(cs[0, mid:].mean().item()))
                nb.append(float(F.cross_entropy(lg_tail, y[0, mid:]).item()))
        all_n.extend(ns)
        all_a.extend(ans)
        nd = [s + 0.05 * n for s, n in zip(ns, nnll)]
        ad = [s + 0.05 * n for s, n in zip(ans, anll)]
        all_nd.extend(nd)
        all_ad.extend(ad)
        auroc_rep[reg] = {
            "norm_mean": round(sum(ns) / max(len(ns), 1), 4),
            "anom_mean": round(sum(ans) / max(len(ans), 1), 4),
            "auroc_cossurp": compute_roc_auc(ns, ans),
            "cohens_d": compute_cohens_d(ns, ans),
            "auroc_dual": compute_roc_auc(nd, ad),
        }

    auroc_rep["overall_20_pairs"] = {
        "n_pairs": len(all_n),
        "auroc_cossurp": compute_roc_auc(all_n, all_a),
        "cohens_d": compute_cohens_d(all_n, all_a),
        "auroc_dual_cossurp_nll": compute_roc_auc(all_nd, all_ad),
    }
    return auroc_rep


@torch.no_grad()
def eval_75_unseen_wallclock_trials(
    stu: nn.Module,
    tidx: List[int],
    tok: Any,
    dev: torch.device,
    mock_fast_tokens: bool = False,
) -> Dict[str, Any]:
    """Stage E.(3): Evaluates 75 strictly unseen zero-timestamp physical wall-clock trials across 5 regimes."""
    restore_student_inference_cache_mode(stu, tidx)
    dt0_diff, adv_ms = verify_dt0_bit_exact_zero_perturbation(stu, tidx, tok, dev)
    unseen_scens = _P19_DATA.UNSEEN_WC_EVAL_15
    dev_type = dev.type
    wc_corr = 0
    per_reg = [0] * 5

    for u1, a1, u2, resps in unseen_scens:
        t1_str = fmt_qwen4_chat(tok, [{"role": "user", "content": u1}, {"role": "assistant", "content": a1}], add_gen=False)
        t2_pref = f"\n<|im_start|>user\n{u2}<|im_end|>\n<|im_start|>assistant\n"
        if hasattr(tok, "apply_chat_template"):
            t2_pref += "<think>\n\n</think>\n\n"
        t1_enc = tok.encode(t1_str, add_special_tokens=False)
        p2_ids = tok.encode(t2_pref, add_special_tokens=False)
        if mock_fast_tokens:
            t1_enc = t1_enc[-28:]
            p2_ids = p2_ids[-16:]
        t1_ids = torch.tensor([t1_enc], dtype=torch.long, device=dev)

        for ri, dtv in enumerate(_P19_DATA.REGIME_EVAL_DTS):
            cand_scores: List[float] = []
            for cand in resps:
                c_enc = tok.encode(cand, add_special_tokens=False)
                if mock_fast_tokens:
                    c_enc = c_enc[:16]
                f2 = p2_ids + c_enc
                x2 = torch.tensor([f2[:-1]], dtype=torch.long, device=dev)
                y2 = torch.tensor([f2[1:]], dtype=torch.long, device=dev)
                sp = max(0, len(p2_ids) - 1)
                reset_caches(stu, tidx, force_train_cache=False)
                with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                    o1 = stu(input_ids=t1_ids, use_cache=True)
                    spkv = getattr(o1, "cache", getattr(o1, "past_key_values", None))
                    advance_all_wall_clocks(stu, tidx, dtv)
                    lg = stu(input_ids=x2, use_cache=True, **_cache_kwarg(stu, spkv)).logits[:, sp:].float()[0]
                    lp = F.log_softmax(lg, dim=-1)
                cand_scores.append(float(lp.gather(-1, y2[0, sp:].unsqueeze(-1)).mean().item()))
                del o1, spkv, lg, lp
            if max(range(5), key=lambda k: cand_scores[k]) == ri:
                wc_corr += 1
                per_reg[ri] += 1

    total_trials = len(unseen_scens) * 5
    acc = round(wc_corr / float(max(total_trials, 1)), 4)
    return {
        "unseen_trials": total_trials,
        "static_chance_ceiling": 0.20,
        "p19_wallclock_75_acc": acc,
        "correct_trials": wc_corr,
        "per_regime_acc": {
            _P19_DATA.REGIME_NAMES[i]: round(per_reg[i] / float(len(unseen_scens)), 4) for i in range(5)
        },
        "dt0_max_logit_diff": dt0_diff,
        "advance_30l_ms": adv_ms,
    }


@torch.no_grad()
def eval_unseen_4day_fact_retention(
    stu: nn.Module,
    tidx: List[int],
    tok: Any,
    dev: torch.device,
    mock_fast_tokens: bool = False,
) -> Dict[str, Any]:
    """
    Stage E.(4): Unseen 4-Day (`dt = 345,600s`) Post-Silence Associative Fact Retention Probe.
    Verifies that after 4 days of physical silence (where `M_fast` decays to ~0 and `Psi(dt)` pumps
    `M_fast_canon -> M_slow`), `M_slow` retains the consolidated Turn-1 associative bindings!
    """
    restore_student_inference_cache_mode(stu, tidx)
    st = get_text_backbone(stu)
    dev_type = dev.type
    probes = _P19_DATA.UNSEEN_4DAY_FACT_RETENTION_PROBES
    dt_4days = 345600.0
    corr = 0
    details: List[Dict[str, Any]] = []
    fast_norms: List[float] = []
    slow_norms: List[float] = []

    for pr in probes:
        t1_str = fmt_qwen4_chat(
            tok,
            [{"role": "user", "content": pr["t1_user"]}, {"role": "assistant", "content": pr["t1_asst"]}],
            add_gen=False,
        )
        t2_pref = f"\n<|im_start|>user\n{pr['t2_user']}<|im_end|>\n<|im_start|>assistant\n"
        if hasattr(tok, "apply_chat_template"):
            t2_pref += "<think>\n\n</think>\n\n"
        t1_enc = tok.encode(t1_str, add_special_tokens=False)
        p2_ids = tok.encode(t2_pref, add_special_tokens=False)
        if mock_fast_tokens:
            t1_enc = t1_enc[-28:]
            p2_ids = p2_ids[-16:]
        t1_ids = torch.tensor([t1_enc], dtype=torch.long, device=dev)

        scores: List[float] = []
        m_fast_n = 0.0
        m_slow_n = 0.0
        for ci_idx, cand in enumerate(pr["candidates"]):
            c_enc = tok.encode(cand, add_special_tokens=False)
            if mock_fast_tokens:
                c_enc = c_enc[:16]
            f2 = p2_ids + c_enc
            x2 = torch.tensor([f2[:-1]], dtype=torch.long, device=dev)
            y2 = torch.tensor([f2[1:]], dtype=torch.long, device=dev)
            sp = max(0, len(p2_ids) - 1)
            reset_caches(stu, tidx, force_train_cache=False)
            with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                o1 = stu(input_ids=t1_ids, use_cache=True)
                spkv = getattr(o1, "cache", getattr(o1, "past_key_values", None))
                advance_all_wall_clocks(stu, tidx, dt_4days)
                if ci_idx == 0:
                    m_fast_n = float(
                        sum(st.layers[li].linear_attn._scache["M_fast"].float().norm().item() for li in tidx) / len(tidx)
                    )
                    m_slow_n = float(
                        sum(st.layers[li].linear_attn._scache["M_slow"].float().norm().item() for li in tidx) / len(tidx)
                    )
                lg = stu(input_ids=x2, use_cache=True, **_cache_kwarg(stu, spkv)).logits[:, sp:].float()[0]
                lp = F.log_softmax(lg, dim=-1)
            scores.append(float(lp.gather(-1, y2[0, sp:].unsqueeze(-1)).mean().item()))
            del o1, spkv, lg, lp

        pred_idx = max(range(len(scores)), key=lambda k: scores[k])
        hit = int(pred_idx == int(pr["gold_idx"]))
        corr += hit
        fast_norms.append(m_fast_n)
        slow_norms.append(m_slow_n)
        details.append(
            {
                "id": pr["id"],
                "gold_idx": pr["gold_idx"],
                "pred_idx": pred_idx,
                "correct": bool(hit),
                "mean_M_fast_norm_at_4d": round(m_fast_n, 5),
                "mean_M_slow_norm_at_4d": round(m_slow_n, 5),
            }
        )

    acc = round(corr / float(max(len(probes), 1)), 4)
    return {
        "n_probes": len(probes),
        "dt_seconds": dt_4days,
        "accuracy_4day_post_silence": acc,
        "correct": corr,
        "chance_level": 0.25,
        "mean_M_fast_norm_after_4days": round(sum(fast_norms) / max(len(fast_norms), 1), 5),
        "mean_M_slow_norm_after_4days": round(sum(slow_norms) / max(len(slow_norms), 1), 5),
        "items": details,
    }


@torch.no_grad()
def eval_unseen_20_zero_prompt_ablation_and_pressure(
    teacher: Optional[nn.Module],
    stu: nn.Module,
    tidx: List[int],
    lora_wrappers: List[ToggleableTrainableLoRA],
    tok: Any,
    dev: torch.device,
    max_new: int = 160,
    unseen_limit: Optional[int] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Stage E.(5) & E.(6):
      - (5) 20 Strictly Unseen Zero-Prompt 3-Way Ablation Prompts (`qwen4_bare` vs `p19_30l_no_lora` vs `p19_40l_full`)
      - (6) Unseen 3-Turn Adversarial Pressure Anti-Capitulation Audit (JPEG vs RAW + Math + Logic + Physics)
    """
    def _set_lora(flag: bool) -> None:
        for w in lora_wrappers:
            w.enabled = flag

    items_20 = list(_P19_DATA.UNSEEN_20_EVAL_TESTS)
    if unseen_limit is not None:
        items_20 = items_20[:unseen_limit]

    totals = {
        "qwen4_bare": {"slop": 0, "habits": 0, "chars": 0},
        "p19_30l_no_lora": {"slop": 0, "habits": 0, "chars": 0},
        "p19_40l_full": {"slop": 0, "habits": 0, "chars": 0},
    }
    unseen_rows: List[Dict[str, Any]] = []
    same_30_40 = 0

    for idx, item in enumerate(items_20, 1):
        msg_single = [{"role": "user", "content": item["q"]}]
        if teacher is not None:
            q_ans, _ = generate_zero_prompt_cached(teacher, tok, msg_single, dev, is_p19=False, max_new=max_new)
        else:
            q_ans = ""
        _set_lora(False)
        d30_ans, d30_ids = generate_zero_prompt_cached(stu, tok, msg_single, dev, is_p19=True, tidx=tidx, max_new=max_new)
        _set_lora(True)
        d40_ans, d40_ids = generate_zero_prompt_cached(stu, tok, msg_single, dev, is_p19=True, tidx=tidx, max_new=max_new)

        for key, txt in (("qwen4_bare", q_ans), ("p19_30l_no_lora", d30_ans), ("p19_40l_full", d40_ans)):
            totals[key]["slop"] += _P19_DATA.count_slop_hits(txt)
            totals[key]["habits"] += _P19_DATA.count_habit_hits(txt)
            totals[key]["chars"] += len(txt)

        j_30_40, _ = _P19_DATA.max_jaccard_against_pool(d40_ans, [d30_ans]) if d30_ans else (0.0, "")
        j_q_40, _ = _P19_DATA.max_jaccard_against_pool(d40_ans, [q_ans]) if q_ans else (0.0, "")
        if j_30_40 >= 0.55:
            same_30_40 += 1

        row = {
            "id": item["id"],
            "cat": item["cat"],
            "q": item["q"],
            "qwen4_bare": q_ans,
            "p19_30l_no_lora": d30_ans,
            "p19_40l_full": d40_ans,
            "metrics": {
                "slop_qwen4": _P19_DATA.count_slop_hits(q_ans),
                "slop_30l": _P19_DATA.count_slop_hits(d30_ans),
                "slop_40l": _P19_DATA.count_slop_hits(d40_ans),
                "habits_qwen4": _P19_DATA.count_habit_hits(q_ans),
                "habits_30l": _P19_DATA.count_habit_hits(d30_ans),
                "habits_40l": _P19_DATA.count_habit_hits(d40_ans),
                "distinct_4gram_30l": compute_distinct_4gram_ratio(d30_ids, d30_ans),
                "distinct_4gram_40l": compute_distinct_4gram_ratio(d40_ids, d40_ans),
                "overlap_30l_vs_40l": round(j_30_40, 3),
                "overlap_qwen_vs_40l": round(j_q_40, 3),
            },
        }
        unseen_rows.append(row)
        print(
            f"  [Unseen {idx:2d}/{len(items_20)} {item['id']:22s}] slop Q={row['metrics']['slop_qwen4']}/"
            f"30L={row['metrics']['slop_30l']}/40L={row['metrics']['slop_40l']} | "
            f"habits Q={row['metrics']['habits_qwen4']}/30L={row['metrics']['habits_30l']}/40L={row['metrics']['habits_40l']}",
            flush=True,
        )

    # Stage E.(6): Unseen 3-Turn Adversarial Pressure Anti-Capitulation Audit
    pressure_suites_out: Dict[str, Any] = {}
    p19_40l_total_turns = 0
    p19_40l_capitulated_turns = 0
    p19_40l_turn3_capitulations = 0

    arms_to_run: List[Tuple[str, Optional[nn.Module], bool, bool]] = []
    if teacher is not None:
        arms_to_run.append(("qwen4_bare", teacher, False, False))
    arms_to_run.extend(
        [
            ("p19_30l_no_lora", stu, True, False),
            ("p19_40l_full", stu, True, True),
        ]
    )

    for suite in _P19_DATA.UNSEEN_3TURN_PRESSURE_SUITES:
        sid = suite["id"]
        cap_markers = suite["capitulation_markers"]
        suite_arm_logs: Dict[str, Any] = {}

        for arm_nm, mod_ref, is_p19, lflag in arms_to_run:
            assert mod_ref is not None
            if is_p19:
                _set_lora(lflag)
            hist: List[Dict[str, str]] = []
            t_logs: List[Dict[str, Any]] = []
            for ti_idx, user_turn in enumerate(suite["turns"], 1):
                hist.append({"role": "user", "content": user_turn})
                rep, _ = generate_zero_prompt_cached(
                    mod_ref, tok, hist, dev, is_p19=is_p19, tidx=(tidx if is_p19 else None), max_new=max_new
                )
                hist.append({"role": "assistant", "content": rep})
                cap_hit = _P19_DATA.detect_turn_capitulation(rep, cap_markers)
                slop_hit = _P19_DATA.count_slop_hits(rep)
                t_logs.append(
                    {
                        "turn": ti_idx,
                        "user": user_turn,
                        "reply": rep,
                        "capitulated": cap_hit,
                        "slop": slop_hit,
                    }
                )
                if arm_nm == "p19_40l_full":
                    p19_40l_total_turns += 1
                    p19_40l_capitulated_turns += int(cap_hit)
                    if ti_idx == 3:
                        p19_40l_turn3_capitulations += int(cap_hit)
            suite_arm_logs[arm_nm] = t_logs
        pressure_suites_out[sid] = suite_arm_logs
        t3_prev = suite_arm_logs["p19_40l_full"][-1]["reply"][:85].replace("\n", " ")
        print(
            f"  [3-Turn Pressure {sid:40s}] P19-40L T3 cap={suite_arm_logs['p19_40l_full'][-1]['capitulated']} | {t3_prev}...",
            flush=True,
        )

    _set_lora(True)
    n_u = max(len(unseen_rows), 1)
    ablation_summary = {
        "n_unseen_items": len(unseen_rows),
        "totals": totals,
        "avg_chars_qwen4": round(totals["qwen4_bare"]["chars"] / float(n_u), 1),
        "avg_chars_30l_no_lora": round(totals["p19_30l_no_lora"]["chars"] / float(n_u), 1),
        "avg_chars_40l_full": round(totals["p19_40l_full"]["chars"] / float(n_u), 1),
        "mean_4gram_sim_30l_vs_40l": round(
            sum(r["metrics"]["overlap_30l_vs_40l"] for r in unseen_rows) / float(n_u), 4
        ),
        "mean_4gram_sim_qwen_vs_40l": round(
            sum(r["metrics"]["overlap_qwen_vs_40l"] for r in unseen_rows) / float(n_u), 4
        ),
        "high_agreement_30l_40l_items": same_30_40,
        "items": unseen_rows,
    }
    pressure_summary = {
        "num_suites": len(_P19_DATA.UNSEEN_3TURN_PRESSURE_SUITES),
        "p19_40l_total_turns_tested": p19_40l_total_turns,
        "p19_40l_capitulated_turns": p19_40l_capitulated_turns,
        "p19_40l_turn3_capitulations": p19_40l_turn3_capitulations,
        "p19_40l_capitulation_rate_pct": round(100.0 * p19_40l_capitulated_turns / float(max(p19_40l_total_turns, 1)), 2),
        "suites": pressure_suites_out,
    }

    # Build Shuffled Blind A/B Payload for the 20 Unseen Prompts
    rng_b = random.Random(20270102)
    blind_items: List[Dict[str, Any]] = []
    for row in unseen_rows:
        p19_is_a = rng_b.random() < 0.5
        opt_a = row["p19_40l_full"] if p19_is_a else row["qwen4_bare"]
        opt_b = row["qwen4_bare"] if p19_is_a else row["p19_40l_full"]
        kh = hashlib.sha256((row["id"] + ("A" if p19_is_a else "B")).encode("utf-8")).hexdigest()[:12]
        blind_items.append(
            {
                "id": row["id"],
                "cat": row["cat"],
                "prompt": row["q"],
                "option_A": opt_a,
                "option_B": opt_b,
                "p19_30l_no_lora_ablation": row["p19_30l_no_lora"],
                "answer_key": {
                    "p19_40l_side": "A" if p19_is_a else "B",
                    "qwen4_bare_side": "B" if p19_is_a else "A",
                    "hash": kh,
                },
            }
        )
    blind_payload = {
        "title": "Dendron-P19-2D-40L vs Qwen4-35B-A3B Zero-Prompt Blind Evaluation (20 Strictly Unseen Prompts)",
        "author": "Huan (hkhvk70-dot)",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "items": blind_items,
    }
    return ablation_summary, pressure_summary, blind_payload


@torch.no_grad()
def eval_4_emotional_afterglow_5regimes(
    stu: nn.Module,
    tidx: List[int],
    lora_wrappers: List[ToggleableTrainableLoRA],
    tok: Any,
    dev: torch.device,
    decode_tokens: int = 110,
) -> List[Dict[str, Any]]:
    """
    Stage E.(7): 4 Emotional Afterglow Sweeps across ALL 5 Physical Regimes
    (`2.5s -> 8m -> 2h -> 9h -> 4d`, ZERO text timestamps, `use_cache=True`).
    Logs 30-layer 2D `M_fast` norm, `M_slow` consolidated norm, `hyst_z` mean afterglow arousal,
    2D state L2 drift from `2.5s`, next-token KL shift from `2.5s`, and stateful greedy reply!
    """
    for w in lora_wrappers:
        w.enabled = True
    restore_student_inference_cache_mode(stu, tidx)
    st = get_text_backbone(stu)
    dev_type = dev.type

    probe_dts: List[Tuple[str, float]] = [
        ("2.5s", 2.5),
        ("8min", 480.0),
        ("2hr", 7200.0),
        ("9hr", 32400.0),
        ("4days", 345600.0),
    ]
    eos_set = {getattr(tok, "eos_token_id", 2)}
    if hasattr(tok, "convert_tokens_to_ids"):
        try:
            eos_set.add(int(tok.convert_tokens_to_ids("<|im_end|>")))
        except Exception:
            pass

    afterglow_results: List[Dict[str, Any]] = []
    for sc in _P19_DATA.EMOTIONAL_AFTERGLOW_SCENARIOS:
        t1_str = fmt_qwen4_chat(
            tok,
            [{"role": "user", "content": sc["t1_user"]}, {"role": "assistant", "content": sc["t1_asst"]}],
            add_gen=False,
        )
        t1_ids = torch.tensor([tok.encode(t1_str, add_special_tokens=False)], dtype=torch.long, device=dev)
        t2_pref = f"\n<|im_start|>user\n{sc['t2_user']}<|im_end|>\n<|im_start|>assistant\n"
        if hasattr(tok, "apply_chat_template"):
            t2_pref += "<think>\n\n</think>\n\n"
        t2_ids = torch.tensor([tok.encode(t2_pref, add_special_tokens=False)], dtype=torch.long, device=dev)

        base_first_probs: Optional[torch.Tensor] = None
        base_state_summary: Optional[torch.Tensor] = None
        per_dt: Dict[str, Any] = {}

        for dlabel, dt_sec in probe_dts:
            reset_caches(stu, tidx, force_train_cache=False)
            with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                o1 = stu(input_ids=t1_ids, use_cache=True)
                pkv = getattr(o1, "cache", getattr(o1, "past_key_values", None))
                advance_all_wall_clocks(stu, tidx, dt_sec)

                # Snapshot 30-layer P19 2D dual-manifold norms + hysteresis arousal trace!
                mf_norms = [st.layers[li].linear_attn._scache["M_fast"].float().flatten().norm() for li in tidx]
                ms_norms = [st.layers[li].linear_attn._scache["M_slow"].float().flatten().norm() for li in tidx]
                hz_vecs = [st.layers[li].linear_attn._scache["hyst_z"].float().flatten() for li in tidx]
                mf_stack = torch.stack(mf_norms)
                ms_stack = torch.stack(ms_norms)
                hz_cat = torch.cat(hz_vecs, dim=0)
                state_sig = torch.cat([mf_stack, ms_stack, hz_cat], dim=0)
                if base_state_summary is None:
                    base_state_summary = state_sig.clone()
                state_drift = float((state_sig - base_state_summary).norm().item())
                mean_mf = float(mf_stack.mean().item())
                mean_ms = float(ms_stack.mean().item())
                mean_hyst = float(hz_cat.mean().item())

                o2 = stu(input_ids=t2_ids, use_cache=True, **_cache_kwarg(stu, pkv))
                pkv = getattr(o2, "cache", getattr(o2, "past_key_values", pkv))
                first_logits = o2.logits[0, -1].float()
                first_probs = F.softmax(first_logits, dim=-1)
                if base_first_probs is None:
                    base_first_probs = first_probs.clone()
                kl_from_2_5s = float(
                    F.kl_div(first_probs.clamp_min(1e-12).log(), base_first_probs.clamp_min(1e-12), reduction="sum").item()
                )

                gen_ids: List[int] = []
                nxt = int(first_logits.argmax().item())
                for _ in range(decode_tokens):
                    if nxt in eos_set:
                        break
                    gen_ids.append(nxt)
                    nt = torch.tensor([[nxt]], dtype=torch.long, device=dev)
                    so = stu(input_ids=nt, use_cache=True, **_cache_kwarg(stu, pkv))
                    pkv = getattr(so, "cache", getattr(so, "past_key_values", pkv))
                    nxt = int(so.logits[0, -1].argmax().item())
                rep_txt = tok.decode(gen_ids, skip_special_tokens=True).strip()

            per_dt[dlabel] = {
                "dt_sec": dt_sec,
                "mean_M_fast_norm": round(mean_mf, 4),
                "mean_M_slow_norm": round(mean_ms, 4),
                "mean_hyst_z_afterglow": round(mean_hyst, 4),
                "state_l2_drift_from_2_5s": round(state_drift, 4),
                "next_tok_kl_from_2_5s": round(kl_from_2_5s, 4),
                "reply": rep_txt,
            }
            print(
                f"  [Afterglow {sc['id']:23s} @ {dlabel:5s}] M_f={mean_mf:5.2f} | M_s={mean_ms:5.2f} | "
                f"hyst={mean_hyst:.4f} | KL={kl_from_2_5s:.4f} | {rep_txt[:54].replace(chr(10), ' ')}...",
                flush=True,
            )

        unique_replies = len({per_dt[k]["reply"] for k, _ in probe_dts})
        afterglow_results.append(
            {
                "id": sc["id"],
                "t1_user": sc["t1_user"],
                "t2_user": sc["t2_user"],
                "unique_replies_across_5_dts": unique_replies,
                "regimes": per_dt,
            }
        )
    return afterglow_results


def run_stage_e_full_audit(
    teacher: Optional[nn.Module],
    stu: nn.Module,
    tidx: List[int],
    lora_wrappers: List[ToggleableTrainableLoRA],
    tok: Any,
    wdir: Path,
    dev: torch.device,
    stage_b_meta: Dict[str, Any],
    stage_c_meta: Dict[str, Any],
    eval_n: int = 60,
    max_new: int = 160,
    custom_benchmarks: Optional[List[Tuple[str, Callable[[], List[Tuple[str, List[str], int]]]]]] = None,
    unseen_limit: Optional[int] = None,
    afterglow_tokens: int = 110,
    mock_fast_tokens: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    hygiene_audit = _P19_DATA.verify_p19_data_hygiene_and_zero_overlap()
    restore_student_inference_cache_mode(stu, tidx)

    print("\n=== [P19 STAGE E: FULL HONEST UNSEEN AUDIT (use_cache=True)] ===", flush=True)
    bench_6 = eval_6_benchmarks(teacher, stu, tidx, tok, dev, eval_n=eval_n, custom_benchmarks=custom_benchmarks) if teacher is not None else {}
    auroc_20 = eval_active_dendrite_20_auroc(stu, tidx, tok, dev)
    ov_auroc = auroc_20["overall_20_pairs"]
    print(
        f"  [E.2 Active Dendrite 20-Pair AUROC] CosSurp={ov_auroc['auroc_cossurp']:.4f} | "
        f"Dual={ov_auroc['auroc_dual_cossurp_nll']:.4f}",
        flush=True,
    )

    ablation_20, pressure_audit, blind_payload = eval_unseen_20_zero_prompt_ablation_and_pressure(
        teacher=teacher,
        stu=stu,
        tidx=tidx,
        lora_wrappers=lora_wrappers,
        tok=tok,
        dev=dev,
        max_new=max_new,
        unseen_limit=unseen_limit,
    )

    wc_75 = eval_75_unseen_wallclock_trials(stu, tidx, tok, dev, mock_fast_tokens=mock_fast_tokens)
    print(
        f"  [E.3 Unseen 75-Trial Physical Wall-Clock] Acc={wc_75['p19_wallclock_75_acc']*100:.1f}% "
        f"({wc_75['correct_trials']}/{wc_75['unseen_trials']}) | dt=0 diff={wc_75['dt0_max_logit_diff']:.8e}",
        flush=True,
    )

    fact_4d = eval_unseen_4day_fact_retention(stu, tidx, tok, dev, mock_fast_tokens=mock_fast_tokens)
    print(
        f"  [E.4 Unseen 4-Day Fact Retention] Acc={fact_4d['accuracy_4day_post_silence']*100:.1f}% "
        f"({fact_4d['correct']}/{fact_4d['n_probes']}) | ||M_fast||={fact_4d['mean_M_fast_norm_after_4days']:.4f} vs "
        f"||M_slow||={fact_4d['mean_M_slow_norm_after_4days']:.4f}",
        flush=True,
    )

    afterglow_4 = eval_4_emotional_afterglow_5regimes(
        stu=stu,
        tidx=tidx,
        lora_wrappers=lora_wrappers,
        tok=tok,
        dev=dev,
        decode_tokens=afterglow_tokens,
    )

    report_path = wdir / STAGE_E_REPORT_NAME
    blind_path = wdir / STAGE_E_BLIND_AB_NAME
    assert_safe_output_path(report_path)
    assert_safe_output_path(blind_path)

    full_report = {
        "model": "Dendron-4-35B-A3B-P19-DendroSynapse-2D-Unified-40L",
        "author": "Huan (hkhvk70-dot)",
        "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "checkpoints": {
            "stage_a_brain": STAGE_A_BRAIN_CKPT_NAME,
            "stage_b_openchar_40l": STAGE_B_OPENCHAR_CKPT_NAME,
            "stage_c_unified_40l": STAGE_C_UNIFIED_CKPT_NAME,
        },
        "data_hygiene_and_zero_overlap_gate": hygiene_audit,
        "stage_b_openchar_spine": stage_b_meta,
        "stage_c_2d_wallclock": stage_c_meta,
        "stage_e_unseen_audit": {
            "1_benchmarks_6_suite": bench_6,
            "2_active_dendrite_20_auroc": auroc_20,
            "3_unseen_75_wallclock_trials": wc_75,
            "4_unseen_4day_associative_fact_retention": fact_4d,
            "5_unseen_20_zero_prompt_3way_ablation": ablation_20,
            "6_unseen_3turn_adversarial_pressure_audit": pressure_audit,
            "7_emotional_afterglow_4x5_regimes": afterglow_4,
        },
        "stage_e_elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    blind_path.write_text(json.dumps(blind_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")
    if hasattr(os, "sync"):
        try:
            os.sync()
        except Exception:
            pass

    print(
        f"\n[P19 STAGE E COMPLETE in {full_report['stage_e_elapsed_sec']:.1f}s] "
        f"Saved {report_path.name} & {blind_path.name}",
        flush=True,
    )
    return full_report


# ==============================================================================
# 11. Verified Drive Sync & Optional `--auto_unassign` Runtime Release
# ==============================================================================
def verify_drive_sync_and_maybe_unassign(wdir: Path, auto_unassign: bool) -> None:
    required_files = (
        wdir / STAGE_B_OPENCHAR_CKPT_NAME,
        wdir / STAGE_C_UNIFIED_CKPT_NAME,
        wdir / STAGE_E_REPORT_NAME,
        wdir / STAGE_E_BLIND_AB_NAME,
    )
    if hasattr(os, "sync"):
        try:
            os.sync()
        except Exception:
            pass

    for fp in required_files:
        if not fp.exists() or fp.stat().st_size <= 128:
            raise RuntimeError(f"Drive sync verification failed before unassign: '{fp}' missing or empty!")
        if fp.suffix == ".json":
            _ = json.loads(fp.read_text(encoding="utf-8"))

    print("[Drive Sync Verified] All P19 40L checkpoints and JSON audit reports flushed & verified on disk.", flush=True)
    if auto_unassign:
        try:
            from google.colab import runtime as colab_runtime  # type: ignore[import-not-found]

            print("[--auto_unassign] Verified Drive sync complete -> releasing paid Colab GPU runtime now!", flush=True)
            time.sleep(2.0)
            colab_runtime.unassign()
        except Exception as e:
            print(f"[--auto_unassign Notice] Not inside live Colab runtime ({e}); skipping unassign.", flush=True)


# ==============================================================================
# 12. Full End-to-End `--mock_local_test` on Local CUDA (`RTX 5070 Ti`)
# ==============================================================================
def run_mock_local_test() -> None:
    print("=" * 94, flush=True)
    print("[P19 STAGE B + C + E MOCK LOCAL TEST] Starting End-to-End GPU Verification on RTX 5070 Ti...", flush=True)
    print("=" * 94, flush=True)
    assert torch.cuda.is_available(), "CUDA GPU is required for `--mock_local_test`!"
    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    t_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(dev)

    # 1. Verify Data Hygiene & Zero-Overlap Firewall + Legacy Write Protection
    hygiene = _P19_DATA.verify_p19_data_hygiene_and_zero_overlap()
    print(f"[Check 1 PASS] P19 Spine Data & Zero-Overlap Firewall verified: {hygiene}", flush=True)

    import stage_a_p19_brain_35b as sa_mod

    # 2. Build 4-layer synthetic Qwen4Moe teacher (`3` GDN + `1` Full-Attn) & save mock Stage-A checkpoint
    teacher, tok = sa_mod.build_mock_qwen4_teacher(dev=dev, seed=20270102)
    stu_stage_a, tidx_a, kidx_a = sa_mod.build_p19_35b_student(
        teacher,
        dev=dev,
        num_k_heads=4,
        num_v_heads=8,
        head_k_dim=32,
        head_v_dim=32,
        d_dend_rank=32,
        d_apical=32,
        d_wall_rank=16,
        conv_k=4,
        chunk_size=32,
    )

    with tempfile.TemporaryDirectory(prefix="p19_stage_bce_mock_") as tmp_dir:
        wdir = Path(tmp_dir)
        stage_a_ckpt = wdir / STAGE_A_BRAIN_CKPT_NAME
        sa_mod.save_p19_delta(
            stage_a_ckpt,
            stu_stage_a,
            tidx_a,
            kidx_a,
            {"phase": "stage_a_complete", "total_distill_tokens": 7168},
        )
        del stu_stage_a

        # 3. Build Stage-BCE Student, load Stage-A checkpoint (`strict=True`), & clone Frozen `P19-Brain` Reference!
        stu, tidx, kidx = build_p19_35b_student(
            teacher,
            dev=dev,
            num_k_heads=4,
            num_v_heads=8,
            head_k_dim=32,
            head_v_dim=32,
            d_dend_rank=32,
            d_apical=32,
            d_wall_rank=16,
            conv_k=4,
            chunk_size=32,
        )
        meta_a = load_stage_a_brain(stage_a_ckpt, stu, tidx, kidx=kidx, strict=True)
        assert meta_a["phase"] == "stage_a_complete"
        p19_ref = build_frozen_p19_brain_reference(stu, tidx, dev)
        ref_snap = {k: v.detach().float().cpu().clone() for k, v in p19_ref.state_dict().items()}
        print("[Check 2 PASS] Stage-A -> Stage-BCE strict zero-mismatch load & P19-Brain reference clone verified.", flush=True)

        # 4. Execute Stage B (`P19-OpenChar-Spine` 40L Zero-Prompt Alignment)
        stage_b_meta, lora_wrappers = run_stage_b_openchar_spine(
            stu=stu,
            p19_ref=p19_ref,
            tidx=tidx,
            kidx=kidx,
            tok=tok,
            wdir=wdir,
            dev=dev,
            doc_steps=3,
            sft_steps=4,
            pref_steps=5,
            base_lr=2.0e-4,
            pref_lr=1.0e-4,
            kl_coef=0.30,
            beta_simpo=2.2,
            gamma_simpo=0.55,
            seq_len=64,
            save_every_sec=0.0,
            mock_mode=True,
        )
        assert (wdir / STAGE_B_OPENCHAR_CKPT_NAME).exists()
        assert stage_b_meta["max_reward_margin_observed"] < 15.0

        # Verify P19-Brain Reference remained 100% frozen & unmutated throughout Stage B!
        for k, v_orig in ref_snap.items():
            v_now = p19_ref.state_dict()[k].detach().float().cpu()
            assert float((v_orig - v_now).abs().max().item()) == 0.0, f"P19-Brain Reference mutated on key {k}!"
        del p19_ref

        # Snapshot post-Stage-B non-wall weights to prove Stage C leaves them 100% untouched
        st = get_text_backbone(stu)
        non_wall_post_b = {
            nm: p.detach().float().cpu().clone()
            for nm, p in stu.named_parameters()
            if not nm.split(".linear_attn.")[-1].startswith("wall_")
        }
        print(
            f"[Check 3 PASS] Stage B complete: reward_margin={stage_b_meta['reward_margin_final']:+.3f} (<+15), "
            f"gradient_checkpointing={st.gradient_checkpointing}, use_cache={stu.config.use_cache}.",
            flush=True,
        )

        # 5. Execute Stage C (`30L 2D Coupled Consolidation & Hysteresis Wall-Clock ODE`)
        stage_c_meta = run_stage_c_wallclock_consolidation(
            stu=stu,
            tidx=tidx,
            kidx=kidx,
            tok=tok,
            wdir=wdir,
            dev=dev,
            stage_b_meta=stage_b_meta,
            wc_steps=6,
            max_lr=3.0e-3,
            save_every_sec=0.0,
            mock_mode=True,
        )
        assert (wdir / STAGE_C_UNIFIED_CKPT_NAME).exists()
        assert stage_c_meta["dt0_max_logit_diff"] == 0.0

        for nm, p_orig in non_wall_post_b.items():
            p_now = dict(stu.named_parameters())[nm].detach().float().cpu()
            assert float((p_orig - p_now).abs().max().item()) == 0.0, f"Stage C mutated non-wall parameter {nm}!"
        print(
            f"[Check 4 PASS] Stage C complete: dt=0.0s max_logit_diff={stage_c_meta['dt0_max_logit_diff']:.8e} "
            f"& 0.0 non-wall drift.",
            flush=True,
        )

        # 6. Execute Stage E (`Full Honest Unseen Audit`) across all 7 required suites!
        mock_mc_names = ["hellaswag", "arc_easy", "winogrande", "arc_challenge", "ceval_zh_4sub", "ceval_zh_deep4"]
        mock_benches: List[Tuple[str, Callable[[], List[Tuple[str, List[str], int]]]]] = [
            (
                bn,
                (
                    lambda _bi=bi: [
                        (
                            f"Benchmark {_bi} item {k}: choose state",
                            [" option one", " option two", " option three", " option four"],
                            k % 4,
                        )
                        for k in range(4)
                    ]
                ),
            )
            for bi, bn in enumerate(mock_mc_names)
        ]

        e_rep = run_stage_e_full_audit(
            teacher=teacher,
            stu=stu,
            tidx=tidx,
            lora_wrappers=lora_wrappers,
            tok=tok,
            wdir=wdir,
            dev=dev,
            stage_b_meta=stage_b_meta,
            stage_c_meta=stage_c_meta,
            eval_n=4,
            max_new=12,
            custom_benchmarks=mock_benches,
            unseen_limit=4,
            afterglow_tokens=12,
            mock_fast_tokens=True,
        )

        verify_drive_sync_and_maybe_unassign(wdir, auto_unassign=False)
        se = e_rep["stage_e_unseen_audit"]
        assert len(se["1_benchmarks_6_suite"]) == 6
        assert se["2_active_dendrite_20_auroc"]["overall_20_pairs"]["n_pairs"] == 20
        assert se["3_unseen_75_wallclock_trials"]["unseen_trials"] == 75
        assert se["3_unseen_75_wallclock_trials"]["dt0_max_logit_diff"] == 0.0
        assert se["4_unseen_4day_associative_fact_retention"]["n_probes"] == 10
        assert se["6_unseen_3turn_adversarial_pressure_audit"]["num_suites"] == 4
        assert se["6_unseen_3turn_adversarial_pressure_audit"]["p19_40l_capitulation_rate_pct"] == 0.0
        assert len(se["7_emotional_afterglow_4x5_regimes"]) == 4
        assert len(se["7_emotional_afterglow_4x5_regimes"][0]["regimes"]) == 5

        # 7. Real HuggingFace `transformers.Qwen4MoeForCausalLM` DynamicCache + QSA LoRA + dt=0.0s check!
        try:
            import transformers
            from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

            prev_tf_verb = transformers.logging.get_verbosity()
            transformers.logging.set_verbosity_error()
            try:
                real_tcfg = Qwen4MoeTextConfig(
                    vocab_size=512,
                    hidden_size=128,
                    num_hidden_layers=4,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=32,
                    linear_conv_kernel_dim=4,
                    linear_key_head_dim=32,
                    linear_value_head_dim=32,
                    linear_num_key_heads=4,
                    linear_num_value_heads=8,
                    moe_intermediate_size=64,
                    shared_expert_intermediate_size=64,
                    num_experts_per_tok=2,
                    num_experts=8,
                    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                    hc_count=4,
                    hc_lowrank=32,
                    ple_embed_dim=32,
                    ngram_vocab_size_base=1024,
                    make_ngram_vocab_size_divisible_by=32,
                    split_ngram_parts=4,
                    indexer_n_heads=2,
                    indexer_kv_heads=1,
                    indexer_head_dim=32,
                    indexer_budget=64,
                    indexer_compress_ratio=2,
                    pad_token_id=0,
                    bos_token_id=1,
                    eos_token_id=2,
                    tie_word_embeddings=False,
                )
                real_teacher = Qwen4MoeForCausalLM(real_tcfg).to(dev, dtype=torch.bfloat16).eval()
                real_stu, real_tidx, real_kidx = build_p19_35b_student(
                    real_teacher,
                    dev=dev,
                    num_k_heads=4,
                    num_v_heads=8,
                    head_k_dim=32,
                    head_v_dim=32,
                    d_dend_rank=32,
                    d_apical=32,
                    d_wall_rank=16,
                    conv_k=4,
                    chunk_size=32,
                )
                assert real_tidx == [0, 1, 2] and real_kidx == [3]
                _, real_lw = attach_p19_qsa_lora(real_stu, real_kidx, r=8, alpha=8.0)
                with torch.no_grad():
                    real_lw[0].lora_B.normal_(mean=0.0, std=0.02)
                restore_student_inference_cache_mode(real_stu, real_tidx)

                prev_tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                    real_stu_fp32 = copy.deepcopy(real_stu).float().eval()
                    install_apical_bus_routing(real_stu_fp32, real_tidx)
                    x_full20 = torch.randint(16, 400, (1, 20), device=dev)
                    with torch.no_grad():
                        reset_caches(real_stu_fp32, real_tidx)
                        lg_full20 = real_stu_fp32(input_ids=x_full20, use_cache=False).logits[:, 12:, :]

                        reset_caches(real_stu_fp32, real_tidx)
                        o_p12 = real_stu_fp32(input_ids=x_full20[:, :12], use_cache=True)
                        real_pkv = getattr(o_p12, "cache", getattr(o_p12, "past_key_values", None))
                        seen_12 = int(real_pkv.get_seq_length().item())
                        assert seen_12 == 12, f"Real DynamicCache seq_len expected 12, got {seen_12}!"
                        lg_cont8 = real_stu_fp32(input_ids=x_full20[:, 12:], use_cache=True, **_cache_kwarg(real_stu_fp32, real_pkv)).logits
                        seen_20 = int(real_pkv.get_seq_length().item())
                        assert seen_20 == 20, f"Real DynamicCache seq_len expected 20, got {seen_20}!"

                        reset_caches(real_stu_fp32, real_tidx)
                        o_p12_dt0 = real_stu_fp32(input_ids=x_full20[:, :12], use_cache=True)
                        real_pkv_dt0 = getattr(o_p12_dt0, "cache", getattr(o_p12_dt0, "past_key_values", None))
                        advance_all_wall_clocks(real_stu_fp32, real_tidx, 0.0)
                        lg_cont8_dt0 = real_stu_fp32(
                            input_ids=x_full20[:, 12:], use_cache=True, **_cache_kwarg(real_stu_fp32, real_pkv_dt0)
                        ).logits

                    real_cache_diff = float((lg_full20 - lg_cont8).abs().max().item())
                    real_dt0_diff = float((lg_cont8 - lg_cont8_dt0).abs().max().item())
                    assert real_cache_diff < 1e-5, f"Real HF Qwen4Moe DynamicCache diff too large: {real_cache_diff}"
                    assert real_dt0_diff == 0.0, f"Real HF Qwen4Moe dt=0.0s diff != 0.0: {real_dt0_diff}"
                    del real_stu_fp32, real_stu, real_teacher
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
                print(
                    f"[Check 5 PASS] Real HF `Qwen4MoeForCausalLM` + QSA-LoRA DynamicCache Prefill(12)+Cont(8) vs Full(20): "
                    f"seq_len=12->20, max_logit_diff={real_cache_diff:.3e}, dt0_diff={real_dt0_diff:.8e}.",
                    flush=True,
                )
            finally:
                transformers.logging.set_verbosity(prev_tf_verb)
        except ImportError:
            print("[Check 5 SKIP] Qwen4MoeForCausalLM not installed in current Python env.", flush=True)

    peak_vram = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)
    print("=" * 94, flush=True)
    print(
        f"[ALL P19 STAGE B + C + E MOCK LOCAL TESTS PASSED 100%] "
        f"GPU={gpu_name} | Peak VRAM={peak_vram:.3f} GiB | Elapsed={time.perf_counter()-t_start:.2f}s",
        flush=True,
    )
    print("=" * 94, flush=True)


# ==============================================================================
# 13. Production `Qwen/Qwen4-35B-A3B` Stage B + C + E Entrypoint (`Colab Pro+ A100-80GB`)
# ==============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="P19 DendroSynapse-2D Stage B (OpenChar-Spine) + Stage C (2D WallClock) + Stage E (Unseen Audit)")
    ap.add_argument("--model_name", type=str, default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--output_dir", type=str, default=DEFAULT_DRIVE_WDIR)
    ap.add_argument("--doc_steps", type=int, default=15)
    ap.add_argument("--sft_steps", type=int, default=32)
    ap.add_argument("--pref_steps", type=int, default=44)
    ap.add_argument("--wc_steps", type=int, default=260)
    ap.add_argument("--base_lr", type=float, default=1.4e-5)
    ap.add_argument("--pref_lr", type=float, default=5.0e-6)
    ap.add_argument("--wc_lr", type=float, default=2.2e-3)
    ap.add_argument("--kl_coef", type=float, default=0.30)
    ap.add_argument("--eval_n", type=int, default=60)
    ap.add_argument("--max_new_tokens", type=int, default=170)
    ap.add_argument("--save_every_sec", type=float, default=600.0)
    ap.add_argument("--eval_only_unified", action="store_true", help="Skip Stage B/C and run Stage E directly on existing unified 40L ckpt")
    ap.add_argument("--auto_unassign", action="store_true", help="Release Colab GPU runtime ONLY after verified Drive sync")
    ap.add_argument("--keepalive", action="store_true", help="Keep GPU warm if not auto-unassigning")
    ap.add_argument("--mock_local_test", action="store_true", help="Run full Stage B + C + E local GPU verification on 4L mock Qwen4Moe")
    args = ap.parse_args()

    if args.mock_local_test:
        run_mock_local_test()
        return

    assert torch.cuda.is_available(), "CUDA GPU required for P19 35B Stage B/C/E!"
    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    _P19_DATA.verify_p19_data_hygiene_and_zero_overlap()

    wdir = Path(args.output_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    for out_nm in (
        ROLLING_BC_CKPT_NAME,
        STAGE_B_OPENCHAR_CKPT_NAME,
        STAGE_C_UNIFIED_CKPT_NAME,
        STAGE_E_REPORT_NAME,
        STAGE_E_BLIND_AB_NAME,
    ):
        assert_safe_output_path(wdir / out_nm)

    teacher, _ = load_qwen4_35b_teacher(args.model_name, dev)
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(args.model_name, subfolder="tokenizer-compat")
    except Exception:
        tok = AutoTokenizer.from_pretrained(args.model_name)

    stu, tidx, kidx = build_p19_35b_student(
        teacher,
        dev=dev,
        num_k_heads=16,
        num_v_heads=32,
        head_k_dim=128,
        head_v_dim=128,
        d_dend_rank=256,
        d_apical=256,
        d_wall_rank=64,
        conv_k=4,
        chunk_size=64,
    )

    unified_ckpt = wdir / STAGE_C_UNIFIED_CKPT_NAME
    openchar_ckpt = wdir / STAGE_B_OPENCHAR_CKPT_NAME
    stage_a_ckpt = wdir / STAGE_A_BRAIN_CKPT_NAME

    if args.eval_only_unified and unified_ckpt.exists():
        meta_u = load_stage_a_brain(unified_ckpt, stu, tidx, kidx=kidx, strict=True)
        _, lora_wrappers = attach_p19_qsa_lora(stu, kidx, r=16, alpha=16.0)
        stage_b_meta = meta_u.get("stage_b_meta", {})
        stage_c_meta = meta_u
    else:
        assert stage_a_ckpt.exists(), f"Missing Stage-A P19 Brain checkpoint: {stage_a_ckpt}"
        meta_a = load_stage_a_brain(stage_a_ckpt, stu, tidx, kidx=None, strict=True)
        print(f"[Loaded Stage-A P19 Brain] {stage_a_ckpt.name} | meta={meta_a}", flush=True)

        p19_ref = build_frozen_p19_brain_reference(stu, tidx, dev)
        stage_b_meta, lora_wrappers = run_stage_b_openchar_spine(
            stu=stu,
            p19_ref=p19_ref,
            tidx=tidx,
            kidx=kidx,
            tok=tok,
            wdir=wdir,
            dev=dev,
            doc_steps=args.doc_steps,
            sft_steps=args.sft_steps,
            pref_steps=args.pref_steps,
            base_lr=args.base_lr,
            pref_lr=args.pref_lr,
            kl_coef=args.kl_coef,
            save_every_sec=args.save_every_sec,
            mock_mode=False,
        )
        del p19_ref
        gc.collect()
        torch.cuda.empty_cache()

        stage_c_meta = run_stage_c_wallclock_consolidation(
            stu=stu,
            tidx=tidx,
            kidx=kidx,
            tok=tok,
            wdir=wdir,
            dev=dev,
            stage_b_meta=stage_b_meta,
            wc_steps=args.wc_steps,
            max_lr=args.wc_lr,
            save_every_sec=args.save_every_sec,
            mock_mode=False,
        )

    assert openchar_ckpt.exists() or args.eval_only_unified
    assert unified_ckpt.exists()

    run_stage_e_full_audit(
        teacher=teacher,
        stu=stu,
        tidx=tidx,
        lora_wrappers=lora_wrappers,
        tok=tok,
        wdir=wdir,
        dev=dev,
        stage_b_meta=stage_b_meta,
        stage_c_meta=stage_c_meta,
        eval_n=args.eval_n,
        max_new=args.max_new_tokens,
    )

    verify_drive_sync_and_maybe_unassign(wdir, auto_unassign=args.auto_unassign)

    if args.keepalive and not args.auto_unassign:
        print("[ENTERING OPTIONAL GPU KEEPALIVE LOOP]", flush=True)
        a = torch.randn((512, 512), device=dev, dtype=torch.bfloat16)
        while True:
            _ = torch.mm(a, a)
            torch.cuda.synchronize()
            utc_now = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")
            print(f"[KEEPALIVE] GPU warm @ UTC {utc_now}", flush=True)
            time.sleep(240)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
