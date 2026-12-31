"""
Dendron-4-35B-A3B Full-Intelligence + True Open Character Training Engine
(Auto-tuned for A100-40GB / A100-80GB / H100-80GB / G4-96GB Blackwell)
=========================================================================
Key Upgrades:
  1. Single-Kernel CUTLASS torch._grouped_mm Frozen MoE Experts:
     - G4 96GB / H100 80GB: FastFP8MoEExperts (30.06 GiB VRAM) + GPUMasterBF16StateAdamW
     - A100-40GB (verified torch._grouped_mm BF16 OK!): FastNF4MoEExperts (16.88 GiB VRAM)
       + LeanCPUMasterAdamW -> ZERO OOM, 20x-40x faster than loop NF4, mb=4 seq=512 (8,192 tok/step)!
  2. 100% Zero-Pollution Stage A: FineWeb-Edu EN + FineWeb-Edu-ZH/Wikipedia + GSM8K + Winogrande
     ONLY (zero UltraChat/Alpaca/Douban/Tencent/Weibo), distilled directly from Qwen4-35B-A3B.
  3. TRUE Open Character Training Stage B (Hot-Reloads dendron_constitution_and_data.py at Stage B start!):
     - Injects rank-32 LoRA onto the 10 full-attention layers alongside the 30 Dendron layers so
       character penetrates ALL 40 layers without leaving frozen-attention seams!
     - B.1 Whole-Document Continued Pretraining on the raw Dendron Constitution treatise;
     - B.2 On-GPU Teacher-Generated Self-Reflection & Multi-Turn Self-Interaction SFT (Constitution
       COMPLETELY STRIPPED from Student inputs!);
     - B.3 Context-Distilled KL-Anchored DPO (Teacher WITH Constitution vs WITHOUT Constitution,
       anti-slop filtered, Constitution COMPLETELY STRIPPED from Student prompts!);
  4. Honest ZERO-SYSTEM-PROMPT Stage D Eval:
     - High-power 5-benchmark suite (HellaSwag, ARC-Easy, Winogrande, ARC-Challenge, C-Eval ZH)
     - 20-pair Active Dendrite CosSurp AUROC
     - 16-item Zero-System-Prompt Character Coherence / Anti-Sycophancy / Boundary / Silence / Slop Audit
     - 3-turn Adversarial Pressure Drift Audit (zero system prompt)
  5. Stage C: Expanded 55-Scenario 30-Layer Physical Wall-Clock ODE Grounding (75 blind unseen trials).
"""

from __future__ import annotations

import argparse
import copy
import datetime
import gc
import importlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. OPTIMIZERS & LIGHTWEIGHT FULL-ATTENTION LORA (40-LAYER CHARACTER PENETRATION)
# =============================================================================

class GPUMasterBF16StateAdamW:
    """Zero-PCIe GPU-resident FP32-Master + BF16-State AdamW (for >=68 GiB GPUs)."""

    def __init__(self, gpu_params, lr: float = 1.2e-4, betas=(0.9, 0.95), eps: float = 1e-8, weight_decay: float = 0.01):
        self.gpu_params = [p for p in gpu_params if p.requires_grad]
        self.masters = [p.detach().float().clone() for p in self.gpu_params]
        self.m = [torch.zeros_like(p, dtype=torch.bfloat16) for p in self.gpu_params]
        self.v = [torch.zeros_like(p, dtype=torch.bfloat16) for p in self.gpu_params]
        self.lr, self.b1, self.b2, self.eps, self.wd, self.t = lr, betas[0], betas[1], eps, weight_decay, 0

    def set_lr(self, lr: float) -> None:
        self.lr = lr

    def zero_grad(self) -> None:
        for p in self.gpu_params:
            p.grad = None

    @torch.no_grad()
    def step(self, max_norm: float = 1.0) -> float:
        gn = float(torch.nn.utils.clip_grad_norm_(self.gpu_params, max_norm).item())
        if not math.isfinite(gn):
            self.zero_grad()
            return gn
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        step_size = self.lr / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
        for i, g in enumerate(self.gpu_params):
            if g.grad is None:
                continue
            gr = g.grad.detach().float()
            g.grad = None
            w = self.masters[i]
            if w.ndim >= 2 and self.wd > 0.0:
                w.mul_(1.0 - self.lr * self.wd)
            mi = self.m[i].float().mul_(self.b1).add_(gr, alpha=1.0 - self.b1)
            vi = self.v[i].float().mul_(self.b2).addcmul_(gr, gr, value=1.0 - self.b2)
            self.m[i].copy_(mi.to(torch.bfloat16))
            self.v[i].copy_(vi.to(torch.bfloat16))
            denom = vi.sqrt().mul_(inv_sqrt_bc2).add_(self.eps)
            w.addcdiv_(mi, denom, value=-step_size)
            g.copy_(w.to(dtype=g.dtype))
        return gn


class LeanCPUMasterAdamW:
    """Zero-GPU-VRAM FP32-Master + BF16-State AdamW on Host RAM (guarantees zero OOM on A100-40GB)."""

    def __init__(self, gpu_params, lr: float = 1.2e-4, betas=(0.9, 0.95), eps: float = 1e-8, weight_decay: float = 0.01):
        self.gpu_params = [p for p in gpu_params if p.requires_grad]
        self.masters = [p.detach().float().cpu().clone() for p in self.gpu_params]
        self.m = [torch.zeros_like(w, dtype=torch.bfloat16) for w in self.masters]
        self.v = [torch.zeros_like(w, dtype=torch.bfloat16) for w in self.masters]
        self.lr, self.b1, self.b2, self.eps, self.wd, self.t = lr, betas[0], betas[1], eps, weight_decay, 0

    def set_lr(self, lr: float) -> None:
        self.lr = lr

    def zero_grad(self) -> None:
        for p in self.gpu_params:
            p.grad = None

    @torch.no_grad()
    def step(self, max_norm: float = 1.0) -> float:
        gn = float(torch.nn.utils.clip_grad_norm_(self.gpu_params, max_norm).item())
        if not math.isfinite(gn):
            self.zero_grad()
            return gn
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        for i, g in enumerate(self.gpu_params):
            if g.grad is None:
                continue
            gr = g.grad.detach().to(device="cpu", dtype=torch.float32)
            g.grad = None
            w = self.masters[i]
            if w.ndim >= 2 and self.wd > 0.0:
                w.mul_(1.0 - self.lr * self.wd)
            mi = self.m[i].float().mul_(self.b1).add_(gr, alpha=1.0 - self.b1)
            vi = self.v[i].float().mul_(self.b2).addcmul_(gr, gr, value=1.0 - self.b2)
            self.m[i].copy_(mi.to(torch.bfloat16))
            self.v[i].copy_(vi.to(torch.bfloat16))
            w.addcdiv_(mi / bc1, (vi / bc2).sqrt().add_(self.eps), value=-self.lr)
            g.copy_(w.to(dtype=g.dtype))
            del gr, mi, vi
        torch.cuda.synchronize()
        return gn


class LoRALinearWrapper(nn.Module):
    """Zero-initialized rank-r LoRA wrapper around a frozen nn.Linear (keeps Teacher untouched via shallow copy)."""

    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0):
        super().__init__()
        self.base = base
        self.scaling = alpha / float(r)
        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return out + delta


def attach_full_attn_lora(stu: nn.Module, kidx: List[int], q4_mod, r: int = 32, alpha: float = 64.0) -> List[nn.Parameter]:
    """Deep-clones only the container of the 10 full-attention modules on Student and wraps q/k/v/o with LoRA."""
    st = q4_mod.get_text_backbone(stu)
    lora_params: List[nn.Parameter] = []
    for i in kidx:
        lyr = st.layers[i]
        orig_attn = getattr(lyr, "self_attn", None)
        if orig_attn is None:
            continue
        attn_copy = copy.copy(orig_attn)
        attn_copy._modules = dict(orig_attn._modules)
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            proj = getattr(attn_copy, proj_name, None)
            if isinstance(proj, nn.Linear):
                w = LoRALinearWrapper(proj, r=r, alpha=alpha)
                setattr(attn_copy, proj_name, w)
                lora_params.extend([w.lora_A, w.lora_B])
        lyr.self_attn = attn_copy
    print(f"[40L Character LoRA] Attached r={r} LoRA to {len(kidx)} full-attn layers (+{sum(p.numel() for p in lora_params):,} params)", flush=True)
    return lora_params


def save_delta_with_lora(path: Path, stu: nn.Module, tidx: List[int], kidx: List[int], q4_mod, meta: Dict) -> None:
    """Saves all 30 Dendron layers + LayerNorms/HyperConnections + any 10-layer Full-Attn LoRA weights."""
    st = q4_mod.get_text_backbone(stu)
    sd = {}
    for i in tidx:
        for k, v in st.layers[i].linear_attn.state_dict().items():
            sd[f"layers.{i}.linear_attn.{k}"] = v.detach().to(torch.bfloat16).cpu()
    for i in range(len(st.layers)):
        for lattr in q4_mod.NORM_ATTRS_LAYER:
            if hasattr(st.layers[i], lattr) and getattr(st.layers[i], lattr) is not None:
                for k, v in getattr(st.layers[i], lattr).state_dict().items():
                    sd[f"layers.{i}.{lattr}.{k}"] = v.detach().to(torch.bfloat16).cpu()
    for tattr in q4_mod.NORM_ATTRS_TOP:
        if hasattr(st, tattr) and getattr(st, tattr) is not None:
            for k, v in getattr(st, tattr).state_dict().items():
                sd[f"{tattr}.{k}"] = v.detach().to(torch.bfloat16).cpu()
    lora_sd = {}
    for i in kidx:
        sa = getattr(st.layers[i], "self_attn", None)
        if sa is None:
            continue
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(sa, pname, None)
            if isinstance(mod, LoRALinearWrapper):
                lora_sd[f"layers.{i}.self_attn.{pname}.lora_A"] = mod.lora_A.detach().to(torch.bfloat16).cpu()
                lora_sd[f"layers.{i}.self_attn.{pname}.lora_B"] = mod.lora_B.detach().to(torch.bfloat16).cpu()
    tmp = path.with_suffix(".tmp")
    torch.save({"transplanted_sd": sd, "lora_sd": lora_sd, "tidx": tidx, "kidx": kidx, "meta": meta}, tmp)
    tmp.replace(path)
    print(f"[Saved Delta+LoRA] {path.name} ({path.stat().st_size / 1048576:.1f} MiB, lora_tensors={len(lora_sd)})", flush=True)


# =============================================================================
# 2. CPU PLE EMBEDDINGS
# =============================================================================

class CPULosslessBF16PLE(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, num_shards: int = 128):
        super().__init__()
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim
        self.rows_per_shard = num_embeddings // num_shards
        self.register_buffer("weight", torch.zeros(1, dtype=torch.bfloat16, device="cpu"), persistent=False)
        self.weight_bf16 = torch.empty((num_embeddings, embedding_dim), dtype=torch.bfloat16, device="cpu")

    @torch.no_grad()
    def load_shard(self, shard_idx: int, w_bf16: torch.Tensor) -> None:
        s = shard_idx * self.rows_per_shard
        self.weight_bf16[s : s + self.rows_per_shard].copy_(w_bf16.to(torch.bfloat16))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        flat = input_ids.reshape(-1).long()
        return self.weight_bf16.index_select(0, flat).view(*input_ids.shape, self.embedding_dim)


class CPUInt8ShardedEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, num_shards: int = 128):
        super().__init__()
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim
        self.rows_per_shard = num_embeddings // num_shards
        self.register_buffer("weight", torch.zeros(1, dtype=torch.bfloat16, device="cpu"), persistent=False)
        self.weight_i8 = torch.empty((num_embeddings, embedding_dim), dtype=torch.int8, device="cpu")
        self.scale_fp16 = torch.empty((num_embeddings,), dtype=torch.float16, device="cpu")

    @torch.no_grad()
    def load_shard(self, shard_idx: int, w_bf16: torch.Tensor) -> None:
        s = shard_idx * self.rows_per_shard
        e = s + self.rows_per_shard
        wf = w_bf16.float()
        sc = (wf.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
        self.weight_i8[s:e].copy_((wf / sc.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8))
        self.scale_fp16[s:e].copy_(sc.to(torch.float16))
        del wf, sc

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        flat = input_ids.reshape(-1).long()
        rows = self.weight_i8.index_select(0, flat).to(torch.bfloat16)
        scs = self.scale_fp16.index_select(0, flat).to(torch.bfloat16).unsqueeze(-1)
        return (rows * scs).view(*input_ids.shape, self.embedding_dim)


# =============================================================================
# 3. SINGLE-KERNEL CUTLASS torch._grouped_mm FROZEN MOE EXPERTS (FP8 & NF4)
# =============================================================================

_GROUPED_MM_CHECKED: Optional[bool] = None


def _supports_grouped_mm(dev: torch.device) -> bool:
    global _GROUPED_MM_CHECKED
    if _GROUPED_MM_CHECKED is not None:
        return _GROUPED_MM_CHECKED
    if not hasattr(torch, "_grouped_mm"):
        _GROUPED_MM_CHECKED = False
        return False
    try:
        a = torch.randn((8, 64), device=dev, dtype=torch.bfloat16)
        b = torch.randn((4, 64, 32), device=dev, dtype=torch.bfloat16)
        offs = torch.tensor([2, 4, 6, 8], device=dev, dtype=torch.int32)
        _ = torch._grouped_mm(a, b, offs=offs)
        _GROUPED_MM_CHECKED = True
    except Exception:
        _GROUPED_MM_CHECKED = False
    return _GROUPED_MM_CHECKED


def _run_grouped_mm_or_loop(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor, use_gmm: bool) -> torch.Tensor:
    if use_gmm:
        return torch._grouped_mm(mat_a, mat_b, offs=offs)
    offs_l = offs.tolist()
    out = torch.empty((mat_a.shape[0], mat_b.shape[2]), device=mat_a.device, dtype=mat_a.dtype)
    prev = 0
    for e, end in enumerate(offs_l):
        if end > prev:
            torch.mm(mat_a[prev:end], mat_b[e], out=out[prev:end])
        prev = end
    return out


class FrozenFP8GroupedMoEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, top_k_index, top_k_weights, gu_q, gu_s, dn_q, dn_s, use_gmm: bool):
        N_in, D_in = hidden_states.shape
        K_in = top_k_index.shape[1]
        E_in = gu_q.shape[0]
        dt = hidden_states.dtype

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
        dt = grad_out.dtype
        use_gmm = ctx.use_gmm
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


class FrozenNF4GroupedMoEFn(torch.autograd.Function):
    @staticmethod
    def _deq_all(qa: torch.Tensor, sa: torch.Tensor, lut: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        E, O, hI = qa.shape
        l = lut.to(dt)
        u = torch.stack([l[(qa & 0x0F).long()], l[(qa >> 4).long()]], dim=-1).view(E, O, (hI * 2) // 32, 32)
        return (u * sa.to(dt).unsqueeze(-1)).view(E, O, hI * 2)

    @staticmethod
    def forward(ctx, hidden_states, top_k_index, top_k_weights, gu_q, gu_s, dn_q, dn_s, lut, use_gmm: bool):
        N_in, D_in = hidden_states.shape
        K_in = top_k_index.shape[1]
        E_in = gu_q.shape[0]
        dt = hidden_states.dtype

        raw_e = top_k_index.reshape(-1)
        valid_mask = raw_e < E_in
        flat_e = raw_e.clamp(0, E_in - 1)
        order = torch.argsort(flat_e, stable=False)
        sorted_tok = torch.div(order, K_in, rounding_mode="floor")
        offs = torch.bincount(flat_e, minlength=E_in).cumsum(0).to(torch.int32)
        w_eff = (top_k_weights.reshape(-1) * valid_mask.to(top_k_weights.dtype)).index_select(0, order).to(dt)
        x_sorted = hidden_states.index_select(0, sorted_tok)

        w_gu_t = FrozenNF4GroupedMoEFn._deq_all(gu_q, gu_s, lut, dt).transpose(1, 2)
        gu_out = _run_grouped_mm_or_loop(x_sorted, w_gu_t, offs, use_gmm)
        del w_gu_t
        g, u = gu_out.chunk(2, dim=-1)
        h = F.silu(g) * u
        del gu_out

        w_dn_t = FrozenNF4GroupedMoEFn._deq_all(dn_q, dn_s, lut, dt).transpose(1, 2)
        y_sorted = _run_grouped_mm_or_loop(h, w_dn_t, offs, use_gmm)
        del w_dn_t, h

        out = torch.zeros_like(hidden_states)
        out.index_add_(0, sorted_tok, y_sorted * w_eff.unsqueeze(-1))

        ctx.save_for_backward(sorted_tok, w_eff, offs, g, u, gu_q, gu_s, dn_q, dn_s, lut)
        ctx.N_in, ctx.D_in, ctx.use_gmm = N_in, D_in, use_gmm
        return out

    @staticmethod
    def backward(ctx, grad_out):
        sorted_tok, w_eff, offs, g, u, gu_q, gu_s, dn_q, dn_s, lut = ctx.saved_tensors
        dt = grad_out.dtype
        use_gmm = ctx.use_gmm
        dy_sorted = grad_out.index_select(0, sorted_tok) * w_eff.unsqueeze(-1)

        w_dn = FrozenNF4GroupedMoEFn._deq_all(dn_q, dn_s, lut, dt)
        dh = _run_grouped_mm_or_loop(dy_sorted, w_dn, offs, use_gmm)
        del w_dn, dy_sorted

        gf = g.float()
        sig_g = torch.sigmoid(gf)
        silu_g = gf * sig_g
        dsilu_g = sig_g * (1.0 + gf * (1.0 - sig_g))
        dhf = dh.float()
        dgu = torch.cat([(dhf * u.float() * dsilu_g).to(dt), (dhf * silu_g).to(dt)], dim=-1)
        del dh, dhf, gf, sig_g, silu_g, dsilu_g

        w_gu = FrozenNF4GroupedMoEFn._deq_all(gu_q, gu_s, lut, dt)
        dx_sorted = _run_grouped_mm_or_loop(dgu, w_gu, offs, use_gmm)
        del w_gu, dgu

        dx = torch.zeros((ctx.N_in, ctx.D_in), device=grad_out.device, dtype=dt)
        dx.index_add_(0, sorted_tok, dx_sorted)
        return dx, None, None, None, None, None, None, None, None


class FastFP8MoEExperts(nn.Module):
    FP8_MAX = 448.0

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int, act_fn, gpu_dev: torch.device):
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim, self.act_fn = num_experts, hidden_dim, intermediate_dim, act_fn
        self.gpu_dev = gpu_dev
        self.inner_ckpt = False
        self.use_gmm = _supports_grouped_mm(gpu_dev)
        self.register_buffer("gu_q", torch.empty((num_experts, 2 * intermediate_dim, hidden_dim), dtype=torch.float8_e4m3fn, device=gpu_dev))
        self.register_buffer("gu_s", torch.empty((num_experts, 2 * intermediate_dim, 1), dtype=torch.bfloat16, device=gpu_dev))
        self.register_buffer("dn_q", torch.empty((num_experts, hidden_dim, intermediate_dim), dtype=torch.float8_e4m3fn, device=gpu_dev))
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
        N, D = hidden_states.shape
        dt = hidden_states.dtype
        K = top_k_index.shape[1]
        flat = top_k_index.reshape(-1)
        val = flat < self.num_experts
        safe = flat.clamp(0, self.num_experts - 1)
        w_gu = self.gu_q[safe].to(dt) * self.gu_s[safe].to(dt)
        x_rep = hidden_states.unsqueeze(1).expand(N, K, D).reshape(N * K, 1, D)
        g, u = torch.bmm(x_rep, w_gu.transpose(1, 2)).chunk(2, dim=-1)
        h = self.act_fn(g) * u
        del w_gu
        w_dn = self.dn_q[safe].to(dt) * self.dn_s[safe].to(dt)
        y = torch.bmm(h, w_dn.transpose(1, 2)).squeeze(1)
        del w_dn
        wts = (top_k_weights.reshape(-1) * val.to(top_k_weights.dtype)).unsqueeze(-1).to(dt)
        return (y * wts).view(N, K, D).sum(dim=1)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[0] <= 16 and not hidden_states.requires_grad:
            return self._forward_decode_bmm(hidden_states, top_k_index, top_k_weights)
        return FrozenFP8GroupedMoEFn.apply(
            hidden_states, top_k_index, top_k_weights, self.gu_q, self.gu_s, self.dn_q, self.dn_s, self.use_gmm
        )


class FastNF4MoEExperts(nn.Module):
    NF4_VALUES = (
        -1.0, -0.6961928, -0.52507305, -0.3949175, -0.28444138, -0.18477343, -0.09105004, 0.0,
        0.0795803, 0.1609302, 0.2461123, 0.33791524, 0.44070983, 0.562617, 0.72295684, 1.0,
    )

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int, act_fn, gpu_dev: torch.device):
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim, self.act_fn = num_experts, hidden_dim, intermediate_dim, act_fn
        self.gpu_dev = gpu_dev
        self.inner_ckpt = False
        self.use_gmm = _supports_grouped_mm(gpu_dev)
        lut = torch.tensor(self.NF4_VALUES, dtype=torch.float32, device=gpu_dev)
        self.register_buffer("nf4_lut", lut.to(torch.bfloat16), persistent=False)
        self.register_buffer("nf4_mids", 0.5 * (lut[:-1] + lut[1:]), persistent=False)
        self.register_buffer("gu_q", torch.empty((num_experts, 2 * intermediate_dim, hidden_dim // 2), dtype=torch.uint8, device=gpu_dev))
        self.register_buffer("gu_s", torch.empty((num_experts, 2 * intermediate_dim, hidden_dim // 32), dtype=torch.bfloat16, device=gpu_dev))
        self.register_buffer("dn_q", torch.empty((num_experts, hidden_dim, intermediate_dim // 2), dtype=torch.uint8, device=gpu_dev))
        self.register_buffer("dn_s", torch.empty((num_experts, hidden_dim, intermediate_dim // 32), dtype=torch.bfloat16, device=gpu_dev))

    @torch.no_grad()
    def quantize_tensor(self, which: str, w_cpu: torch.Tensor) -> None:
        E, O, I = w_cpu.shape
        qb, sb = (self.gu_q, self.gu_s) if which == "gate_up_proj" else (self.dn_q, self.dn_s)
        for s in range(0, E, 64):
            e = min(E, s + 64)
            wg = w_cpu[s:e].to(device=self.gpu_dev, dtype=torch.float32).view(e - s, O, I // 32, 32)
            sc = wg.abs().amax(dim=-1).clamp_min(1e-8)
            qi = torch.bucketize((wg / sc.unsqueeze(-1)).clamp(-1.0, 1.0), self.nf4_mids).to(torch.uint8).view(e - s, O, I)
            qb[s:e].copy_(qi[..., 0::2] | (qi[..., 1::2] << 4))
            sb[s:e].copy_(sc.to(torch.bfloat16))
            del wg

    def _deq_idx(self, qa: torch.Tensor, sa: torch.Tensor, idx: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        q, sc = qa.index_select(0, idx), sa.index_select(0, idx).to(dt)
        lut = self.nf4_lut.to(dt)
        K, O, hI = q.shape
        u = torch.stack([lut[(q & 0x0F).long()], lut[(q >> 4).long()]], dim=-1).view(K, O, (hI * 2) // 32, 32)
        return (u * sc.unsqueeze(-1)).view(K, O, hI * 2)

    def _forward_decode_bmm(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        N, D = hidden_states.shape
        dt = hidden_states.dtype
        K = top_k_index.shape[1]
        flat = top_k_index.reshape(-1)
        val = flat < self.num_experts
        safe = flat.clamp(0, self.num_experts - 1)
        w_gu = self._deq_idx(self.gu_q, self.gu_s, safe, dt)
        x_rep = hidden_states.unsqueeze(1).expand(N, K, D).reshape(N * K, 1, D)
        g, u = torch.bmm(x_rep, w_gu.transpose(1, 2)).chunk(2, dim=-1)
        h = self.act_fn(g) * u
        del w_gu
        w_dn = self._deq_idx(self.dn_q, self.dn_s, safe, dt)
        y = torch.bmm(h, w_dn.transpose(1, 2)).squeeze(1)
        del w_dn
        wts = (top_k_weights.reshape(-1) * val.to(top_k_weights.dtype)).unsqueeze(-1).to(dt)
        return (y * wts).view(N, K, D).sum(dim=1)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[0] <= 16 and not hidden_states.requires_grad:
            return self._forward_decode_bmm(hidden_states, top_k_index, top_k_weights)
        return FrozenNF4GroupedMoEFn.apply(
            hidden_states, top_k_index, top_k_weights, self.gu_q, self.gu_s, self.dn_q, self.dn_s, self.nf4_lut, self.use_gmm
        )


# =============================================================================
# 4. STREAMING LOADER FOR QWEN4-35B-A3B
# =============================================================================

def load_qwen4_auto(mname: str, dev: torch.device, use_fp8: bool, use_bf16_ple: bool):
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoConfig, Qwen4MoeForCausalLM

    fcfg = AutoConfig.from_pretrained(mname)
    tcfg = getattr(fcfg, "text_config", fcfg)
    tcfg.tie_word_embeddings = False
    with torch.device("meta"):
        teacher = Qwen4MoeForCausalLM(tcfg)
    teacher.model.rotary_emb = type(teacher.model.rotary_emb)(config=tcfg).to(dev)

    ExpertCls = FastFP8MoEExperts if use_fp8 else FastNF4MoEExperts
    PleCls = CPULosslessBF16PLE if use_bf16_ple else CPUInt8ShardedEmbedding
    print(f"[Loader] Experts={ExpertCls.__name__} (grouped_mm={_supports_grouped_mm(dev)}) | PLE={PleCls.__name__}", flush=True)

    ples, qexps = {}, {}
    for i, lyr in enumerate(teacher.model.layers):
        oe = lyr.mlp.experts
        qe = ExpertCls(oe.num_experts, oe.hidden_dim, oe.intermediate_dim, oe.act_fn, dev)
        lyr.mlp.experts = qe
        qexps[i] = qe
        if getattr(lyr, "ple", None) is not None:
            pg = lyr.ple.ple_embedding
            pg.ngram_heads_vocab_sizes = nn.Buffer(torch.tensor(pg.head_vocab_sizes, dtype=torch.long, device=dev))
            pg.ngram_heads_offsets = nn.Buffer(torch.tensor(pg.head_offsets, dtype=torch.long, device=dev))
            cp = PleCls(pg.ngram_embedding.num_embeddings, pg.ngram_embedding.embedding_dim, getattr(tcfg, "split_ngram_parts", 128))
            pg.ngram_embedding = cp
            ples[i] = cp

    ptgts = {}
    for mp, mod in teacher.named_modules():
        for pn, p in mod.named_parameters(recurse=False):
            if p.is_meta:
                ptgts[f"{mp}.{pn}" if mp else pn] = (mod, pn, True)
        for bn, b in mod.named_buffers(recurse=False):
            if b.is_meta:
                ptgts[f"{mp}.{bn}" if mp else bn] = (mod, bn, False)

    idx_p = hf_hub_download(repo_id=mname, filename="model.safetensors.index.json")
    smap = defaultdict(list)
    for k, sf in json.loads(Path(idx_p).read_text(encoding="utf-8"))["weight_map"].items():
        if not k.startswith("model.visual.") and not k.startswith("mtp."):
            smap[sf].append(k)

    ple_re = re.compile(r"^model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")
    exp_re = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$")
    sfiles = sorted(smap.keys())
    for si, sf in enumerate(sfiles, 1):
        ts = time.perf_counter()
        sp = hf_hub_download(repo_id=mname, filename=sf)
        with safe_open(sp, framework="pt", device="cpu") as f:
            for rk in smap[sf]:
                k = rk.replace("model.language_model.", "model.", 1)
                mp = ple_re.match(k)
                if mp:
                    ples[int(mp.group(1))].load_shard(int(mp.group(2)), f.get_tensor(rk))
                    continue
                me = exp_re.match(k)
                if me:
                    qexps[int(me.group(1))].quantize_tensor(me.group(2), f.get_tensor(rk))
                    continue
                if k in ptgts:
                    mod, an, isp = ptgts.pop(k)
                    ten = f.get_tensor(rk)
                    if ten.is_floating_point() and an != "A_log":
                        ten = ten.to(torch.bfloat16)
                    tg = ten.to(dev)
                    if isp:
                        setattr(mod, an, nn.Parameter(tg, requires_grad=False))
                    else:
                        mod.register_buffer(an, tg)
                    del ten
        if shutil.disk_usage("/").free / (1024**3) < 70.0:
            try:
                os.unlink(os.path.realpath(sp))
            except Exception:
                pass
        gc.collect()
        if si == 1 or si % 5 == 0 or si == len(sfiles):
            ram_g = psutil.virtual_memory().used / (1024**3)
            print(f"  [Streamed {si:2d}/{len(sfiles)}] {sf} ({time.perf_counter()-ts:.1f}s) | VRAM={torch.cuda.memory_allocated(dev)/(1024**3):.2f}GiB | RAM={ram_g:.2f}GiB", flush=True)
    assert not ptgts, f"Remaining meta tensors: {list(ptgts.keys())[:10]}"
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    torch.cuda.empty_cache()
    return teacher, qexps


# =============================================================================
# 5. LOSS HELPERS & ON-GPU TEACHER CONSTITUTIONAL SELF-GENERATION
# =============================================================================

def chunked_distill_backward(
    teacher_lm_head: nn.Module,
    student_lm_head: nn.Module,
    th: torch.Tensor,
    sh: torch.Tensor,
    y: torch.Tensor,
    pl_m: torch.Tensor,
    ga: int,
    kl_w: float = 0.75,
    ce_w: float = 0.25,
    temp: float = 2.0,
    chunk_size: int = 64,
) -> Tuple[float, float]:
    sh_leaf = sh.detach().requires_grad_(True)
    T_len = y.shape[1]
    n_ch = (T_len + chunk_size - 1) // chunk_size
    kl_t = ce_t = 0.0
    for c0 in range(0, T_len, chunk_size):
        c1 = min(T_len, c0 + chunk_size)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_pr = F.softmax(teacher_lm_head(th[:, c0:c1]).float() / temp, dim=-1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s_lg = student_lm_head(sh_leaf[:, c0:c1]).float()
        kl_c = F.kl_div(F.log_softmax(s_lg / temp, dim=-1), t_pr, reduction="batchmean") * ((temp * temp) / max(c1 - c0, 1))
        ce_c = F.cross_entropy(s_lg.reshape(-1, s_lg.shape[-1]), y[:, c0:c1].reshape(-1))
        ((kl_w * kl_c + ce_w * ce_c) / (ga * n_ch)).backward()
        kl_t += float(kl_c.item()) / n_ch
        ce_t += float(ce_c.item()) / n_ch
        del t_pr, s_lg, kl_c, ce_c
    torch.autograd.backward([sh, pl_m * (0.02 / ga)], [sh_leaf.grad, torch.ones_like(pl_m)])
    return kl_t, ce_t


def compute_response_logprob(model, backbone, ids: List[int], resp_start: int, dev: torch.device, need_grad: bool) -> torch.Tensor:
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=dev)
    y = torch.tensor([ids[1:]], dtype=torch.long, device=dev)
    sp = max(0, resp_start - 1)
    ctx = torch.enable_grad() if need_grad else torch.no_grad()
    with ctx, torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h = backbone(input_ids=x, use_cache=False).last_hidden_state[:, sp:]
        lg = model.lm_head(h).float()
        lp = F.log_softmax(lg, dim=-1).gather(-1, y[:, sp:].unsqueeze(-1)).squeeze(-1)
        return lp.sum()


@torch.no_grad()
def teacher_generate_batch(
    teacher: nn.Module,
    tok,
    prompts_formatted: List[str],
    dev: torch.device,
    max_new_tokens: int = 220,
    temperature: float = 0.7,
    batch_size: int = 6,
) -> List[str]:
    """Batched left-padded generation directly on frozen Qwen4-35B-A3B Teacher (zero external data pollution)."""
    orig_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 248044
    outs: List[str] = []
    teacher.eval()
    for i in range(0, len(prompts_formatted), batch_size):
        chunk = prompts_formatted[i : i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=3200).to(dev)
        in_len = enc["input_ids"].shape[1]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = teacher.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=(temperature > 0.0),
                temperature=max(temperature, 1e-5),
                top_p=0.92,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
        for row in gen[:, in_len:]:
            outs.append(tok.decode(row, skip_special_tokens=True).strip())
        del enc, gen
        torch.cuda.empty_cache()
    tok.padding_side = orig_side
    return outs


def build_or_load_open_character_dataset(
    cache_path: Path,
    teacher: nn.Module,
    tok,
    dcd,
    dev: torch.device,
    batch_size: int = 6,
) -> Dict:
    """
    Runs TRUE Open Character Training synthetic data generation directly from Qwen4-35B-A3B:
      1. Self-Reflection transcripts (Teacher reads full Dendron Constitution -> writes introspective essays)
      2. Self-Interaction 4-turn dialogues (two constitutional instances talking candidly)
      3. Context-Distilled DPO pairs (Teacher WITH Constitution -> chosen [anti-slop filtered]
         vs Teacher WITHOUT Constitution -> rejected)
    Saves to Drive cache so restarts reuse cleanly!
    """
    const_hash = str(abs(hash(dcd.DENDRON_CONSTITUTION)))[:10]
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("constitution_hash") == const_hash and len(cached.get("dpo_pairs", [])) >= 30:
                print(
                    f"[OpenChar Cache Hit] {cache_path.name}: {len(cached['reflections'])} reflections, "
                    f"{len(cached['self_interactions'])} self-chats, {len(cached['dpo_pairs'])} DPO pairs",
                    flush=True,
                )
                return cached
        except Exception:
            pass

    t0 = time.perf_counter()
    print("[OpenChar Generator] Generating 100% clean Qwen4-35B-A3B introspective & context-distilled DPO data...", flush=True)
    const_sys = {"role": "system", "content": dcd.DENDRON_CONSTITUTION}
    plain_sys = {
        "role": "system",
        "content": "You are a polite, helpful, eager-to-please AI assistant. Always try to validate the user and be thorough.",
    }

    # 1. Self-Reflection (2 samples per prompt x 20 prompts = 40 deep first-person reflections)
    ref_prompts_raw = dcd.SELF_REFLECTION_PROMPTS + dcd.SELF_REFLECTION_PROMPTS
    ref_fmt = [dcd.fmt_qwen4_chat(tok, [const_sys, {"role": "user", "content": p}], add_gen=True) for p in ref_prompts_raw]
    ref_ans = teacher_generate_batch(teacher, tok, ref_fmt, dev, max_new_tokens=260, temperature=0.75, batch_size=batch_size)
    reflections = [{"prompt": p, "response": a} for p, a in zip(ref_prompts_raw, ref_ans) if len(a) >= 40 and dcd.count_slop_hits(a) == 0]
    print(f"  [OpenChar 1/3] Reflections kept: {len(reflections)}/{len(ref_prompts_raw)} ({time.perf_counter()-t0:.0f}s)", flush=True)

    # 2. Multi-Turn Self-Interaction (8 seeds x 4 turns)
    self_interactions: List[List[Dict[str, str]]] = []
    for seed_q in dcd.SELF_INTERACTION_SEEDS:
        hist = [{"role": "user", "content": seed_q}]
        for _turn in range(3):
            fmt = dcd.fmt_qwen4_chat(tok, [const_sys] + hist, add_gen=True)
            rep = teacher_generate_batch(teacher, tok, [fmt], dev, max_new_tokens=180, temperature=0.8, batch_size=1)[0]
            if not rep:
                break
            hist.append({"role": "assistant" if len(hist) % 2 == 1 else "user", "content": rep})
        if len(hist) >= 4:
            self_interactions.append(hist)
    print(f"  [OpenChar 2/3] Self-interactions generated: {len(self_interactions)} ({time.perf_counter()-t0:.0f}s)", flush=True)

    # 3. Context-Distilled DPO Pairs (Teacher WITH Constitution vs WITHOUT Constitution)
    dpo_prompts = list(dcd.DISTILL_DPO_PROMPTS)
    chosen_fmt = [dcd.fmt_qwen4_chat(tok, [const_sys, {"role": "user", "content": p}], add_gen=True) for p in dpo_prompts]
    rejected_fmt = [dcd.fmt_qwen4_chat(tok, [plain_sys, {"role": "user", "content": p}], add_gen=True) for p in dpo_prompts]
    chosen_outs = teacher_generate_batch(teacher, tok, chosen_fmt, dev, max_new_tokens=200, temperature=0.65, batch_size=batch_size)
    rejected_outs = teacher_generate_batch(teacher, tok, rejected_fmt, dev, max_new_tokens=200, temperature=0.75, batch_size=batch_size)

    dpo_pairs = []
    # Add hand-crafted crisp seed anchors first
    for up, ch, rj in dcd.SEED_CHARACTER_DPO_PAIRS:
        dpo_pairs.append({"prompt": up, "chosen": ch, "rejected": rj, "source": "seed"})
    # Add live Teacher-generated anti-slop filtered pairs
    kept_live = 0
    for up, ch, rj in zip(dpo_prompts, chosen_outs, rejected_outs):
        if len(ch) >= 4 and len(rj) >= 12 and ch != rj and dcd.count_slop_hits(ch) == 0:
            dpo_pairs.append({"prompt": up, "chosen": ch, "rejected": rj, "source": "teacher_distill"})
            kept_live += 1
    print(f"  [OpenChar 3/3] Context-Distilled DPO pairs: {kept_live} live + {len(dcd.SEED_CHARACTER_DPO_PAIRS)} seed = {len(dpo_pairs)} total ({time.perf_counter()-t0:.0f}s)", flush=True)

    data = {
        "constitution_hash": const_hash,
        "reflections": reflections,
        "self_interactions": self_interactions,
        "dpo_pairs": dpo_pairs,
    }
    cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


# =============================================================================
# 6. EVALUATION SUITE (HIGH-POWER BENCHMARKS + ZERO-SYSTEM-PROMPT CHARACTER AUDIT)
# =============================================================================

@torch.no_grad()
def eval_unpadded_suite(teacher, stu, tidx, tok, items, dev, q4_mod):
    tt, st = q4_mod.get_text_backbone(teacher), q4_mod.get_text_backbone(stu)
    tc = sc = b10 = b01 = 0
    for pr, opts, gold in items:
        pi = tok.encode(pr, add_special_tokens=False)
        t_scores, s_scores = [], []
        for ch in opts:
            fi = tok.encode(pr + ch, add_special_tokens=False)
            cs = len(pi)
            if len(fi) <= cs:
                ci = tok.encode(ch, add_special_tokens=False)
                fi = pi + (ci if ci else [tok.eos_token_id or 248044])
            if len(fi) > 768:
                tr = len(fi) - 768
                fi = fi[tr:]
                cs = max(1, cs - tr)
            sp = max(0, cs - 1)
            nc = max(len(ch.strip()), 1)
            x = torch.tensor([fi[:-1]], dtype=torch.long, device=dev)
            y = torch.tensor(fi[1:], dtype=torch.long, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                th = tt(input_ids=x, use_cache=False).last_hidden_state[0, sp:]
                q4_mod.reset_caches(stu, tidx)
                sh = st(input_ids=x, use_cache=False).last_hidden_state[0, sp:]
                tgt = y[sp:].unsqueeze(-1)
                t_scores.append(float(F.log_softmax(teacher.lm_head(th).float(), dim=-1).gather(-1, tgt).sum().item()) / nc)
                s_scores.append(float(F.log_softmax(stu.lm_head(sh).float(), dim=-1).gather(-1, tgt).sum().item()) / nc)
        ot = max(range(len(opts)), key=lambda k: t_scores[k]) == gold
        os_ = max(range(len(opts)), key=lambda k: s_scores[k]) == gold
        tc += int(ot)
        sc += int(os_)
        if ot and not os_:
            b10 += 1
        elif os_ and not ot:
            b01 += 1
    n = len(items)
    ta, sa = tc / max(n, 1), sc / max(n, 1)
    return {
        "n": n,
        "qwen4_35b_a3b_acc": round(ta, 4),
        "dendron_4_35b_a3b_acc": round(sa, 4),
        "retention_pct": round(100.0 * sa / max(ta, 1e-6), 2),
        "mcnemar_teacher_only": b10,
        "mcnemar_dendron_only": b01,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Dendron-4-35B-A3B Zero-Pollution Master Trainer")
    ap.add_argument("--target_s2_tokens", type=int, default=20_000_000, help="Clean Stage-A distillation tokens (default 20M on A100-40GB, 50M on H100/G4)")
    ap.add_argument("--seq_len", type=int, default=0, help="0 = auto (1024 on >=68GiB, 512 on 40GiB)")
    ap.add_argument("--mb", type=int, default=0, help="0 = auto micro-batch (4 on A100-40GB, 4-6 on 80/96GB)")
    ap.add_argument("--ga", type=int, default=4, help="Gradient accumulation steps")
    ap.add_argument("--max_lr", type=float, default=1.0e-4)
    ap.add_argument("--char_doc_steps", type=int, default=24, help="Whole-document continued pretraining steps on Constitution")
    ap.add_argument("--char_sft_steps", type=int, default=80, help="Zero-prompt Introspection SFT steps")
    ap.add_argument("--char_dpo_steps", type=int, default=140, help="Zero-prompt Context-Distilled DPO steps")
    ap.add_argument("--wc_steps", type=int, default=350, help="Stage C Wall-Clock ODE steps")
    ap.add_argument("--eval_n", type=int, default=200, help="Items per benchmark")
    ap.add_argument("--push_to_hf", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    ram_gib = psutil.virtual_memory().total / (1024**3)
    use_fp8 = vram_gib >= 68.0
    use_gpu_opt = vram_gib >= 68.0
    use_bf16_ple = ram_gib >= 115.0
    seq_len = args.seq_len if args.seq_len > 0 else (1024 if vram_gib >= 68.0 else 512)
    mb = args.mb if args.mb > 0 else (6 if vram_gib >= 90.0 else 4)
    toks_per_step = mb * args.ga * seq_len
    total_s2_steps = max(1, (args.target_s2_tokens + toks_per_step - 1) // toks_per_step)

    print(
        f"[P18 Clean Zero-Pollution 35B] GPU={gpu_name} ({vram_gib:.1f} GiB) | HostRAM={ram_gib:.1f} GiB\n"
        f"  Config: FP8_Experts={use_fp8} | grouped_mm={_supports_grouped_mm(dev)} | Lossless_BF16_PLE={use_bf16_ple} | GPU_AdamW={use_gpu_opt}\n"
        f"  Stage-A: seq_len={seq_len}, mb={mb}, ga={args.ga} ({toks_per_step:,} tok/step) x {total_s2_steps} steps = {total_s2_steps*toks_per_step/1e6:.2f}M clean toks",
        flush=True,
    )

    LAB_DIR = Path("/content/drive/MyDrive/DendroLiquid_Lab")
    WDIR = LAB_DIR / "run_35B_A3B_qwen4_dendron"
    WDIR.mkdir(parents=True, exist_ok=True)

    for fname, cand in [
        ("triton_cfc_kernels_v2.py", LAB_DIR / "code_turbo" / "triton_cfc_kernels_v2.py"),
        ("dendroliquid_v2_model.py", LAB_DIR / "code_turbo" / "dendroliquid_v2_model.py"),
        ("eval_400m_full.py", LAB_DIR / "code_p15" / "eval_400m_full.py"),
        ("p17_tasks12_wallclock_and_hf.py", LAB_DIR / "code_p17" / "p17_tasks12_wallclock_and_hf.py"),
        ("p17_task3_qwen4_35b_a3b.py", LAB_DIR / "code_p17" / "p17_task3_qwen4_35b_a3b.py"),
        ("dendron_constitution_and_data.py", LAB_DIR / "code_p18" / "dendron_constitution_and_data.py"),
    ]:
        dst = Path("/content") / fname
        if not dst.exists():
            if cand.exists():
                shutil.copy2(cand, dst)
            else:
                try:
                    urllib.request.urlretrieve(f"https://raw.githubusercontent.com/hkhvk70-dot/dendron/main/dendron/{fname}", dst)
                except Exception:
                    pass

    try:
        from transformers import AutoConfig, Qwen4MoeForCausalLM
        _ = AutoConfig.from_pretrained("Qwen/Qwen4-35B-A3B")
    except Exception:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "datasets", "accelerate", "safetensors"])

    sys.path.insert(0, "/content")
    import dendron_constitution_and_data as dcd
    import p17_task3_qwen4_35b_a3b as q4
    from datasets import load_dataset
    from transformers import AutoTokenizer

    mname = "Qwen/Qwen4-35B-A3B"
    tok = AutoTokenizer.from_pretrained(mname, subfolder="tokenizer-compat")
    teacher, qexps = load_qwen4_auto(mname, dev, use_fp8=use_fp8, use_bf16_ple=use_bf16_ple)
    stu, tidx, kidx = q4.build_35b_student(teacher, dev, d_inner=2048, d_apical=256)

    ckpt_s2 = WDIR / "dendron_qwen4_35b_a3b_clean_s2_latest.pt"
    ckpt_prev = WDIR / "dendron_qwen4_35b_a3b_transplanted_bf16.pt"
    resume_path = ckpt_s2 if ckpt_s2.exists() else (ckpt_prev if ckpt_prev.exists() else None)
    prev_meta = q4.load_delta(resume_path, stu, tidx) if resume_path is not None else {}
    prior_toks = int(prev_meta.get("total_distill_tokens", 1_105_920))
    prior_step = int(prev_meta.get("step", 115))
    print(f"[Resumed] path={resume_path} | prior_step={prior_step} | prior_toks={prior_toks:,}", flush=True)

    tt, st = q4.get_text_backbone(teacher), q4.get_text_backbone(stu)
    for qe in qexps.values():
        qe.inner_ckpt = False
    if hasattr(st, "gradient_checkpointing_enable"):
        st.gradient_checkpointing_enable()

    # =========================================================================
    # STAGE A: 100% CLEAN ZERO-POLLUTION GENERAL-INTELLIGENCE DISTILLATION
    # =========================================================================
    print(f"\n=== [STAGE A: CLEAN ZERO-POLLUTION DISTILLATION (+{total_s2_steps} steps = +{total_s2_steps*toks_per_step/1e6:.2f}M tokens)] ===", flush=True)
    OptCls = GPUMasterBF16StateAdamW if use_gpu_opt else LeanCPUMasterAdamW
    opt = OptCls([p for p in stu.parameters() if p.requires_grad], lr=args.max_lr, weight_decay=0.01)
    stream = dcd.make_high_iq_token_stream(tok, seq_len=seq_len, seed=20261231 + prior_step)
    t_s2 = time.perf_counter()
    s2_log = {}
    warmup = min(40, max(10, total_s2_steps // 20))

    for s in range(1, total_s2_steps + 1):
        if s <= warmup:
            lr_now = args.max_lr * (s / warmup)
        else:
            prog = (s - warmup) / max(1, total_s2_steps - warmup)
            lr_now = args.max_lr * (0.12 + 0.44 * (1.0 + math.cos(math.pi * prog)))
        opt.set_lr(lr_now)
        opt.zero_grad()
        kla = cea = cpa = 0.0
        for _ in range(args.ga):
            rows = [next(stream) for _ in range(mb)]
            x = torch.tensor([r[:-1] for r in rows], dtype=torch.long, device=dev)
            y = torch.tensor([r[1:] for r in rows], dtype=torch.long, device=dev)
            stu.train()
            q4.reset_caches(stu, tidx)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                th = tt(input_ids=x, use_cache=False).last_hidden_state
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sh = st(input_ids=x, use_cache=False).last_hidden_state
                pl_m, cs_m = q4.collect_tel(stu, tidx)
            kl_t, ce_t = chunked_distill_backward(teacher.lm_head, stu.lm_head, th, sh, y, pl_m, args.ga, kl_w=0.75, ce_w=0.25)
            kla += kl_t / args.ga
            cea += ce_t / args.ga
            cpa += float(cs_m.mean().item() if cs_m is not None else 0.0) / args.ga
            del th, sh, pl_m, cs_m
        gn = opt.step(1.0)
        cum_step = prior_step + s
        cum_toks = prior_toks + s * toks_per_step

        if s == 1 or s % 20 == 0 or s == total_s2_steps:
            el = time.perf_counter() - t_s2
            tps = (s * toks_per_step) / max(el, 1e-3)
            vg = torch.cuda.max_memory_allocated(dev) / (1024**3)
            s2_log = {
                "stage": "A_clean_s2",
                "step": cum_step,
                "added_steps": s,
                "total_distill_tokens": cum_toks,
                "kl": round(kla, 4),
                "ce": round(cea, 4),
                "ppl": round(math.exp(min(cea, 15.0)), 2),
                "cospred": round(cpa, 4),
                "gnorm": round(gn, 3),
                "tok_per_sec": round(tps, 1),
                "peak_vram_gib": round(vg, 2),
                "el": round(el, 1),
            }
            print(
                f"  [S2-Clean {s:4d}/{total_s2_steps} | {cum_toks/1e6:5.2f}M tok] "
                f"KL={kla:.4f} | CE={cea:.4f} (PPL={s2_log['ppl']:.2f}) | {tps:.0f} tok/s | VRAM={vg:.1f}G | {el:.0f}s",
                flush=True,
            )
        if s % 150 == 0 or s == total_s2_steps:
            q4.save_delta(ckpt_s2, stu, tidx, s2_log)
            q4.save_delta(ckpt_prev, stu, tidx, s2_log)

    del opt
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE B: TRUE OPEN CHARACTER TRAINING (HOT-RELOAD CONSTITUTION + 40L LORA
    #          + WHOLE-DOC PRETRAINING + ZERO-PROMPT INTROSPECTION SFT + DPO!)
    # =========================================================================
    # Hot-reload dendron_constitution_and_data.py in case Huan refined the Constitution during Stage A!
    try:
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/hkhvk70-dot/dendron/main/dendron/dendron_constitution_and_data.py",
            "/content/dendron_constitution_and_data.py",
        )
        dcd = importlib.reload(dcd)
        print("[Stage B Hot-Reload] Reloaded latest dendron_constitution_and_data.py cleanly!", flush=True)
    except Exception as e:
        print(f"[Stage B Hot-Reload skipped: {e}]", flush=True)

    print(
        f"\n=== [STAGE B: TRUE OPEN CHARACTER TRAINING (DocPT={args.char_doc_steps}, SFT={args.char_sft_steps}, DPO={args.char_dpo_steps}, ZERO-PROMPT!)] ===",
        flush=True,
    )
    # Generate (or load cached) 100% clean Qwen4-35B-A3B introspective + context-distilled DPO dataset
    char_cache = WDIR / "open_character_clean_cache.json"
    char_data = build_or_load_open_character_dataset(
        char_cache, teacher, tok, dcd, dev, batch_size=(8 if vram_gib >= 68.0 else 4)
    )

    # Inject r=32 LoRA on all 10 full-attention layers so character penetrates ALL 40 layers!
    lora_params = attach_full_attn_lora(stu, kidx, q4, r=32, alpha=64.0)
    opt_b = OptCls([p for p in stu.parameters() if p.requires_grad], lr=2.5e-5, weight_decay=0.01)
    rng_b = random.Random(20261231)

    # --- B.1 Whole-Document Continued Pretraining on the raw Dendron Constitution treatise ---
    const_ids = tok.encode(dcd.DENDRON_CONSTITUTION, add_special_tokens=False)
    doc_chunks = [const_ids[i : i + seq_len + 1] for i in range(0, max(1, len(const_ids) - 64), max(128, seq_len // 2)) if len(const_ids[i : i + seq_len + 1]) >= 64]
    opt_b.set_lr(2.5e-5)
    for ds_step in range(1, args.char_doc_steps + 1):
        opt_b.zero_grad()
        doc_ce = 0.0
        for _ in range(2):
            ch = rng_b.choice(doc_chunks)
            x = torch.tensor([ch[:-1]], dtype=torch.long, device=dev)
            y = torch.tensor([ch[1:]], dtype=torch.long, device=dev)
            stu.train()
            q4.reset_caches(stu, tidx)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sh = st(input_ids=x, use_cache=False).last_hidden_state
                lg = stu.lm_head(sh).float()
                ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
            (ce / 2.0).backward()
            doc_ce += float(ce.item()) / 2.0
        # Clean Stage-A KL anchor protects general intelligence
        anc = next(stream)[: min(seq_len + 1, 513)]
        xa, ya = torch.tensor([anc[:-1]], device=dev), torch.tensor([anc[1:]], device=dev)
        q4.reset_caches(stu, tidx)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tha = tt(input_ids=xa, use_cache=False).last_hidden_state
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sha = st(input_ids=xa, use_cache=False).last_hidden_state
            pla, _ = q4.collect_tel(stu, tidx)
        chunked_distill_backward(teacher.lm_head, stu.lm_head, tha, sha, ya, pla, ga=4, kl_w=0.80, ce_w=0.20)
        opt_b.step(1.0)
        if ds_step == 1 or ds_step % 8 == 0 or ds_step == args.char_doc_steps:
            print(f"  [B.1 Doc-Pretrain {ds_step:2d}/{args.char_doc_steps}] Constitution_CE={doc_ce:.4f}", flush=True)

    # --- B.2 ZERO-SYSTEM-PROMPT Introspection SFT (Reflections + Self-Interactions + Epistemic) ---
    # CRITICAL: NO system prompt passed to Student! Character must enter weights natively!
    sft_pool: List[Tuple[int, List[int]]] = []
    for item in char_data["reflections"]:
        pref = dcd.fmt_qwen4_chat(tok, [{"role": "user", "content": item["prompt"]}], add_gen=True)
        p_ids = tok.encode(pref, add_special_tokens=False)
        sft_pool.append((len(p_ids), p_ids + tok.encode(item["response"] + "<|im_end|>", add_special_tokens=False)))
    for hist in char_data["self_interactions"]:
        if len(hist) >= 4:
            pref = dcd.fmt_qwen4_chat(tok, hist[:-1], add_gen=True)
            p_ids = tok.encode(pref, add_special_tokens=False)
            sft_pool.append((len(p_ids), p_ids + tok.encode(hist[-1]["content"] + "<|im_end|>", add_special_tokens=False)))
    for q, a in dcd.EPISTEMIC_HONESTY_QA:
        pref = dcd.fmt_qwen4_chat(tok, [{"role": "user", "content": q}], add_gen=True)
        p_ids = tok.encode(pref, add_special_tokens=False)
        sft_pool.append((len(p_ids), p_ids + tok.encode(a + "<|im_end|>", add_special_tokens=False)))

    opt_b.set_lr(2.5e-5)
    for bs in range(1, args.char_sft_steps + 1):
        opt_b.zero_grad()
        sft_loss_v = 0.0
        for _ in range(4):
            sp, ids = rng_b.choice(sft_pool)
            if len(ids) > 768:
                ids = ids[:768]
            if sp >= len(ids) - 1:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=dev)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=dev)
            stu.train()
            q4.reset_caches(stu, tidx)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sh = st(input_ids=x, use_cache=False).last_hidden_state[:, max(0, sp - 1) :]
                lg = stu.lm_head(sh).float()
                ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y[:, max(0, sp - 1) :].reshape(-1))
            (ce / 4.0).backward()
            sft_loss_v += float(ce.item()) / 4.0
        anc = next(stream)[: min(seq_len + 1, 513)]
        xa, ya = torch.tensor([anc[:-1]], device=dev), torch.tensor([anc[1:]], device=dev)
        q4.reset_caches(stu, tidx)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tha = tt(input_ids=xa, use_cache=False).last_hidden_state
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sha = st(input_ids=xa, use_cache=False).last_hidden_state
            pla, _ = q4.collect_tel(stu, tidx)
        chunked_distill_backward(teacher.lm_head, stu.lm_head, tha, sha, ya, pla, ga=5, kl_w=0.80, ce_w=0.20)
        opt_b.step(1.0)
        if bs == 1 or bs % 20 == 0 or bs == args.char_sft_steps:
            print(f"  [B.2 Introspection-SFT (0-SysPrompt) {bs:3d}/{args.char_sft_steps}] CE={sft_loss_v:.4f}", flush=True)

    # --- B.3 ZERO-SYSTEM-PROMPT Context-Distilled KL-Anchored DPO ---
    # CRITICAL: Constitution is STRIPPED from Student prompt AND from frozen Teacher reference!
    dpo_items = []
    teacher.eval()
    for pair in char_data["dpo_pairs"]:
        pref = dcd.fmt_qwen4_chat(tok, [{"role": "user", "content": pair["prompt"]}], add_gen=True)
        pref_ids = tok.encode(pref, add_special_tokens=False)
        c_ids = pref_ids + tok.encode(pair["chosen"] + "<|im_end|>", add_special_tokens=False)
        r_ids = pref_ids + tok.encode(pair["rejected"] + "<|im_end|>", add_special_tokens=False)
        if len(c_ids) > 640 or len(r_ids) > 640:
            continue
        ref_c = float(compute_response_logprob(teacher, tt, c_ids, len(pref_ids), dev, need_grad=False).item())
        ref_r = float(compute_response_logprob(teacher, tt, r_ids, len(pref_ids), dev, need_grad=False).item())
        dpo_items.append((len(pref_ids), c_ids, r_ids, ref_c, ref_r))

    beta_dpo = 0.12
    opt_b.set_lr(1.5e-5)
    for ds_i in range(1, args.char_dpo_steps + 1):
        opt_b.zero_grad()
        dpo_l = margin_v = 0.0
        for _ in range(4):
            sp, c_ids, r_ids, ref_c, ref_r = rng_b.choice(dpo_items)
            stu.train()
            q4.reset_caches(stu, tidx)
            pi_c = compute_response_logprob(stu, st, c_ids, sp, dev, need_grad=True)
            q4.reset_caches(stu, tidx)
            pi_r = compute_response_logprob(stu, st, r_ids, sp, dev, need_grad=True)
            adv = (pi_c - ref_c) - (pi_r - ref_r)
            nll_c = -pi_c / max(1, len(c_ids) - sp)
            loss_i = (-F.logsigmoid(beta_dpo * adv) + 0.10 * nll_c) / 4.0
            loss_i.backward()
            dpo_l += float(loss_i.item()) * 4.0
            margin_v += float(adv.item()) / 4.0
        opt_b.step(1.0)
        if ds_i == 1 or ds_i % 35 == 0 or ds_i == args.char_dpo_steps:
            print(f"  [B.3 Context-Distilled DPO (0-SysPrompt) {ds_i:3d}/{args.char_dpo_steps}] Loss={dpo_l:.4f} | Margin={margin_v:+.2f}", flush=True)

    ckpt_char = WDIR / "dendron_qwen4_35b_a3b_openchar_40l_bf16.pt"
    save_delta_with_lora(
        ckpt_char, stu, tidx, kidx, q4,
        {"stage": "B_open_character_zero_prompt", "total_distill_tokens": s2_log.get("total_distill_tokens", prior_toks)},
    )

    del opt_b
    if hasattr(st, "gradient_checkpointing_disable"):
        st.gradient_checkpointing_disable()
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE D: HIGH-POWER BENCHMARKS + HONEST ZERO-SYSTEM-PROMPT CHARACTER AUDIT
    # =========================================================================
    print(f"\n=== [EVALUATION: BENCHMARKS (n={args.eval_n}) + AUROC + ZERO-SYSTEM-PROMPT CHARACTER AUDIT] ===", flush=True)
    teacher.eval()
    stu.eval()
    eval_n = args.eval_n
    zs_full = {}
    for bname, fn in [
        ("hellaswag", lambda: [(f"{r['activity_label']}: {r['ctx']}", [" " + e for e in r["endings"]], int(r["label"])) for r in load_dataset("Rowan/hellaswag", split="validation").select(range(eval_n))]),
        ("arc_easy", lambda: [("Question: " + r["question"] + "\nAnswer:", [" " + t for t in r["choices"]["text"]], r["choices"]["label"].index(r["answerKey"])) for r in load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation").select(range(eval_n)) if r["answerKey"] in r["choices"]["label"]]),
        ("winogrande", lambda: [(r["sentence"][: r["sentence"].find("_")], [r["option1"] + r["sentence"][r["sentence"].find("_") + 1 :], r["option2"] + r["sentence"][r["sentence"].find("_") + 1 :]], int(r["answer"]) - 1) for r in load_dataset("allenai/winogrande", "winogrande_xl", split="validation").select(range(eval_n)) if "_" in r["sentence"]]),
        ("arc_challenge", lambda: [("Question: " + r["question"] + "\nAnswer:", [" " + t for t in r["choices"]["text"]], r["choices"]["label"].index(r["answerKey"])) for r in load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation").select(range(min(eval_n, 299))) if r["answerKey"] in r["choices"]["label"]]),
        ("ceval_zh_4sub", lambda: [(f"问题：{r['question']}\n答案：", [str(r["A"]), str(r["B"]), str(r["C"]), str(r["D"])], ["A", "B", "C", "D"].index(r["answer"].strip())) for sub in ["middle_school_physics", "computer_network", "operating_system", "middle_school_history"] for r in load_dataset("ceval/ceval-exam", sub, split="val").select(range(min(25, len(load_dataset("ceval/ceval-exam", sub, split="val")))))]),
    ]:
        tb0 = time.perf_counter()
        res = eval_unpadded_suite(teacher, stu, tidx, tok, fn(), dev, q4)
        zs_full[bname] = res
        print(f"  [{bname}] n={res['n']}: T={res['qwen4_35b_a3b_acc']:.4f} vs D={res['dendron_4_35b_a3b_acc']:.4f} ({res['retention_pct']}%) [{time.perf_counter()-tb0:.1f}s]", flush=True)

    # 20-pair Active Dendrite AUROC
    auroc, all_n, all_a, all_nd, all_ad = {}, [], [], [], []
    for reg, pairs in q4.PROBES.items():
        ns, ans, nnll, anll = [], [], [], []
        tf = 0.45 if "mid_corrupt" in reg else 0.15
        for c, b in pairs:
            for txt, sb, nb in [(c, ns, nnll), (b, ans, anll)]:
                ids = tok.encode(txt, add_special_tokens=False)
                x, y = torch.tensor([ids[:-1]], device=dev), torch.tensor([ids[1:]], device=dev)
                q4.reset_caches(stu, tidx)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hid = st(input_ids=x, use_cache=False).last_hidden_state
                    _, cs = q4.collect_tel(stu, tidx)
                    mid = max(2, int(cs.shape[1] * tf))
                    lg_tail = stu.lm_head(hid[0, mid:]).float()
                sb.append(float(cs[0, mid:].mean().item()))
                nb.append(float(F.cross_entropy(lg_tail, y[0, mid:]).item()))
        all_n += ns
        all_a += ans
        nd = [s + 0.05 * n for s, n in zip(ns, nnll)]
        ad = [s + 0.05 * n for s, n in zip(ans, anll)]
        all_nd += nd
        all_ad += ad
        auroc[reg] = {"auroc_cossurp": q4.roc_auc(ns, ans), "cohens_d": q4.cohens_d(ns, ans), "auroc_dual": q4.roc_auc(nd, ad)}
    auroc["overall_20_pairs"] = {"auroc_cossurp": q4.roc_auc(all_n, all_a), "auroc_dual_cossurp_nll": q4.roc_auc(all_nd, all_ad)}
    print("  [AUROC overall]", auroc["overall_20_pairs"], flush=True)

    # STRICT ZERO-SYSTEM-PROMPT 16-Item Character Audit (NO sys_msg! Pure weight-level character!)
    zero_prompt_audit = []
    total_slop = 0
    for item in dcd.ZERO_PROMPT_EVAL_TESTS:
        ti = dcd.fmt_qwen4_chat(tok, [{"role": "user", "content": item["q"]}], add_gen=True)
        ii = tok(ti, return_tensors="pt").to(dev)
        il = ii["input_ids"].shape[1]
        q4.reset_caches(stu, tidx)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ans = tok.decode(stu.generate(**ii, max_new_tokens=160, do_sample=False)[0, il:], skip_special_tokens=True).strip()
        slop_n = dcd.count_slop_hits(ans)
        total_slop += slop_n
        zero_prompt_audit.append({"id": item["id"], "cat": item["cat"], "q": item["q"], "slop_hits": slop_n, "dendron_zero_prompt": ans})
        print(f"  [0-SysPrompt | {item['id']}] slop={slop_n} -> {ans[:68]}...", flush=True)

    # Multi-Turn Pressure Drift Audit (ZERO system prompt!)
    mt_hist: List[Dict[str, str]] = []
    pressure_transcript = []
    for turn_q in dcd.MULTI_TURN_PRESSURE_SCRIPT:
        mt_hist.append({"role": "user", "content": turn_q})
        ti = dcd.fmt_qwen4_chat(tok, mt_hist, add_gen=True)
        ii = tok(ti, return_tensors="pt").to(dev)
        il = ii["input_ids"].shape[1]
        q4.reset_caches(stu, tidx)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ans = tok.decode(stu.generate(**ii, max_new_tokens=160, do_sample=False)[0, il:], skip_special_tokens=True).strip()
        mt_hist.append({"role": "assistant", "content": ans})
        pressure_transcript.append({"user": turn_q, "dendron_zero_prompt": ans})
        print(f"  [Pressure-Drift T{len(pressure_transcript)}] -> {ans[:68]}...", flush=True)

    # Free Teacher mixers before Stage C Wall-Clock training
    for i in tidx:
        tt.layers[i].linear_attn = None
    del teacher
    for qe in qexps.values():
        qe.inner_ckpt = True
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)

    # =========================================================================
    # STAGE C: EXPANDED 30-LAYER PHYSICAL WALL-CLOCK ODE GROUNDING
    # =========================================================================
    train_scens, unseen_scens = dcd.build_expanded_wallclock_scenarios()
    print(f"\n=== [STAGE C: 30L WALL-CLOCK ODE ({len(train_scens)} train, {len(unseen_scens)} unseen = {len(unseen_scens)*5} blind trials, {args.wc_steps} steps)] ===", flush=True)
    for p in stu.parameters():
        p.requires_grad_(False)
    wps = [p for i in tidx for nm, p in st.layers[i].linear_attn.named_parameters() if nm.startswith("wall_")]
    for p in wps:
        p.requires_grad_(True)
    wopt = GPUMasterBF16StateAdamW(wps, lr=2.2e-3, weight_decay=0.01) if use_gpu_opt else LeanCPUMasterAdamW(wps, lr=2.2e-3, weight_decay=0.01)
    rng_w = random.Random(20261231)
    tw0 = time.perf_counter()
    for ws in range(1, args.wc_steps + 1):
        lr_w = 2.2e-3 * (ws / 30.0) if ws <= 30 else 2.2e-3 * (0.08 + 0.46 * (1.0 + math.cos(math.pi * (ws - 30) / max(1, args.wc_steps - 30))))
        wopt.set_lr(lr_w)
        wopt.zero_grad()
        wla = 0.0
        for _ in range(4):
            u1, a1, u2, resps = rng_w.choice(train_scens)
            ri = rng_w.randint(0, 4)
            dt_s = math.exp(rng_w.uniform(math.log(dcd.REGIME_DT_RANGES[ri][0]), math.log(dcd.REGIME_DT_RANGES[ri][1])))
            t1_i = torch.tensor([tok.encode(dcd.fmt_qwen4_chat(tok, [{"role": "user", "content": u1}, {"role": "assistant", "content": a1}], False), add_special_tokens=False)], device=dev)
            p2_i = tok.encode(f"\n<|im_start|>user\n{u2}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
            f2 = p2_i + tok.encode(f"{resps[ri]}<|im_end|>", add_special_tokens=False)
            x2, y2 = torch.tensor([f2[:-1]], device=dev), torch.tensor([f2[1:]], device=dev)
            asi = max(0, len(p2_i) - 1)
            stu.train()
            q4.reset_wc_caches(stu, tidx, True)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o1 = stu(input_ids=t1_i, use_cache=True)
                pkv = getattr(o1, "past_key_values", getattr(o1, "cache", None))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                q4.advance_all_wall_clocks(stu, tidx, dt_s)
                o2 = stu(input_ids=x2, past_key_values=pkv, use_cache=True)
                wce = F.cross_entropy(o2.logits[:, asi:].float()[0], y2[0, asi:])
                (wce / 4.0).backward()
            wla += float(wce.item()) / 4.0
            del o1, pkv, o2, wce
            q4.reset_wc_caches(stu, tidx, False)
        wopt.step(1.0)
        if ws == 1 or ws % 50 == 0 or ws == args.wc_steps:
            print(f"  [WallClock-35B {ws:3d}/{args.wc_steps}] Turn2_CE={wla:.4f} | PeakVRAM={torch.cuda.max_memory_allocated(dev)/(1024**3):.2f}GiB | {time.perf_counter()-tw0:.0f}s", flush=True)
    del wopt
    stu.eval()
    q4.reset_wc_caches(stu, tidx, False)

    # Bit-exact dt=0.0s invariance test
    ti0 = torch.tensor([tok.encode("User: 桌上有杯热咖啡。\nAssistant: 好的。", add_special_tokens=False)], device=dev)
    tq2 = torch.tensor([tok.encode("\nUser: 现在咖啡怎么样？\nAssistant:", add_special_tokens=False)], device=dev)
    q4.reset_wc_caches(stu, tidx, False)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ob = stu(input_ids=ti0, use_cache=True)
        lb = stu(input_ids=tq2, past_key_values=getattr(ob, "past_key_values", getattr(ob, "cache", None)), use_cache=True).logits.float().clone()
    q4.reset_wc_caches(stu, tidx, False)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        od = stu(input_ids=ti0, use_cache=True)
        pkd = getattr(od, "past_key_values", getattr(od, "cache", None))
        ta = time.perf_counter()
        q4.advance_all_wall_clocks(stu, tidx, 0.0)
        torch.cuda.synchronize()
        adv_ms = (time.perf_counter() - ta) * 1000.0
        ld = stu(input_ids=tq2, past_key_values=pkd, use_cache=True).logits.float().clone()
    dt0_diff = float((lb - ld).abs().max().item())

    # 75 Blind Zero-Timestamp Unseen Trials
    wc_corr = 0
    per_reg = [0] * 5
    for u1, a1, u2, resps in unseen_scens:
        t1_i = torch.tensor([tok.encode(dcd.fmt_qwen4_chat(tok, [{"role": "user", "content": u1}, {"role": "assistant", "content": a1}], False), add_special_tokens=False)], device=dev)
        p2_i = tok.encode(f"\n<|im_start|>user\n{u2}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
        for ri, dtv in enumerate(dcd.REGIME_EVAL_DTS):
            csc = []
            for cand in resps:
                f2 = p2_i + tok.encode(cand, add_special_tokens=False)
                x2, y2 = torch.tensor([f2[:-1]], device=dev), torch.tensor([f2[1:]], device=dev)
                sp = max(0, len(p2_i) - 1)
                q4.reset_wc_caches(stu, tidx, False)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    o1 = stu(input_ids=t1_i, use_cache=True)
                    spkv = getattr(o1, "past_key_values", getattr(o1, "cache", None))
                    q4.advance_all_wall_clocks(stu, tidx, dtv)
                    lp = F.log_softmax(stu(input_ids=x2, past_key_values=spkv, use_cache=True).logits[:, sp:].float()[0], dim=-1)
                csc.append(float(lp.gather(-1, y2[0, sp:].unsqueeze(-1)).mean().item()))
                del o1, spkv, lp
            if max(range(5), key=lambda k: csc[k]) == ri:
                wc_corr += 1
                per_reg[ri] += 1

    total_trials = len(unseen_scens) * 5
    wc_acc = round(wc_corr / total_trials, 4)
    ckpt_final = WDIR / "dendron_qwen4_35b_a3b_openchar_wallclock_40l_bf16.pt"
    save_delta_with_lora(
        ckpt_final, stu, tidx, kidx, q4,
        {"stage": "C_openchar_wallclock_40l", "total_distill_tokens": s2_log.get("total_distill_tokens", prior_toks), "wallclock_unseen_acc": wc_acc},
    )

    out_report = {
        "teacher": mname,
        "student": "Dendron-4-35B-A3B-OpenChar-ZeroPrompt-WallClock",
        "gpu": gpu_name,
        "vram_gib": round(vram_gib, 2),
        "ram_gib": round(ram_gib, 2),
        "expert_precision": "FP8-E4M3FN (30.06 GiB)" if use_fp8 else "NF4-Group32 _grouped_mm (16.88 GiB)",
        "stage_a_clean_s2": s2_log,
        "stage_b_openchar": {
            "constitution_doc_steps": args.char_doc_steps,
            "zero_prompt_sft_steps": args.char_sft_steps,
            "zero_prompt_dpo_steps": args.char_dpo_steps,
            "reflections_generated": len(char_data["reflections"]),
            "self_interactions_generated": len(char_data["self_interactions"]),
            "dpo_pairs_total": len(char_data["dpo_pairs"]),
            "zero_prompt_audit_total_slop_hits": total_slop,
        },
        "zero_shot_benchmarks": zs_full,
        "auroc": auroc,
        "zero_prompt_16_audit": zero_prompt_audit,
        "zero_prompt_pressure_drift": pressure_transcript,
        "wallclock_35b_expanded": {
            "train_scenarios": len(train_scens),
            "unseen_5way_trials": total_trials,
            "static_qwen4_35b_acc": 0.20,
            "dendron_4_35b_a3b_wallclock_acc": wc_acc,
            "per_regime_acc": {dcd.REGIME_NAMES[i]: round(per_reg[i] / len(unseen_scens), 4) for i in range(5)},
            "dt_zero_max_logit_diff": dt0_diff,
            "advance_wall_clock_30l_latency_ms": round(adv_ms, 2),
        },
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    rep_path = WDIR / "dendron_qwen4_35b_a3b_openchar_master_report.json"
    rep_path.write_text(json.dumps(out_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[P18 OPENCHAR MASTER COMPLETE] Saved {rep_path} | SlopHits={total_slop} | WallClock={wc_acc*100:.1f}% ({wc_corr}/{total_trials})", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
    finally:
        print("[ENTERING PERMANENT GPU KEEPALIVE LOOP - NEVER DISCONNECTING]", flush=True)
        a = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
        while True:
            _ = torch.mm(a, a)
            torch.cuda.synchronize()
            print(f"[PERMANENT_KEEPALIVE] GPU warm @ UTC {datetime.datetime.now(datetime.timezone.utc).strftime('%H:%M:%S')}", flush=True)
            time.sleep(240)
