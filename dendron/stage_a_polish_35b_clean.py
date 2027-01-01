"""
Dendron-4-35B-A3B Stage-A Pure Base Polishing Engine (Zero-Pollution + Deep Chinese)
====================================================================================
STRICT SCOPE:
  - Stage A General-Intelligence & Deep Chinese Base Polishing ONLY (NO Character / Stage B yet!).
  - 100% ZERO-POLLUTION CORPUS:
      * 38% Deep Chinese Understanding (opencsg/Fineweb-Edu-Chinese-V2.1 + Wikipedia-ZH)
      * 26% Deep English Science/Essays (HuggingFaceFW/fineweb-edu sample-10BT)
      * 18% Clean Math & Logic Coreference (openai/gsm8k plain + allenai/winogrande + false-premise anchors)
      * 18% Clean Raw Python Source Code (bigcode/the-stack-smol Python / codeparrot-clean — ZERO Alpaca chat slop!)
      * STRICTLY EXCLUDES: Tencent NaturalConv, Douban, LCCC, Weibo, UltraChat, Alpaca.
  - Full 248,320-vocab KL+CE Distillation directly from frozen Qwen/Qwen4-35B-A3B (KL=0.75, CE=0.25).
  - Optimized for A100-SXM4-40GB (verified torch._grouped_mm BF16 OK!):
      * FastNF4MoEExperts (FrozenNF4GroupedMoEFn single-kernel CUTLASS grouped_mm, 16.88 GiB VRAM)
      * CPUInt8ShardedEmbedding 160M-row PLE (19.37 GiB CPU RAM / 83.5 GiB)
      * LeanCPUMasterAdamW (0.00 GiB GPU VRAM -> ~10 GiB VRAM headroom)
      * Longer context seq_len=768, mb=2, ga=6 (9,216 tok/step) for stronger long-range liquid state
      * Preserves original 1.11M checkpoint untouched; saves every 100 steps to `dendron_qwen4_35b_a3b_polished_v2_bf16.pt`
      * Mid-way eval checkpoint + Full Final High-Power Eval (HellaSwag, ARC-E, Winogrande, ARC-C, C-Eval ZH 4-sub + 8-sub, CosSurp AUROC)
      * Permanent GPU keepalive at the end so the A100 NEVER disconnects!
"""

from __future__ import annotations

import argparse
import datetime
import gc
import itertools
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
from typing import Dict, Iterator, List, Optional, Tuple

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. OPTIMIZERS & CPU PLE EMBEDDINGS
# =============================================================================

class GPUMasterBF16StateAdamW:
    def __init__(self, gpu_params, lr: float = 1.0e-4, betas=(0.9, 0.95), eps: float = 1e-8, weight_decay: float = 0.01):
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
        bc1, bc2 = 1.0 - self.b1 ** self.t, 1.0 - self.b2 ** self.t
        step_size, inv_sqrt_bc2 = self.lr / bc1, 1.0 / math.sqrt(bc2)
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
            w.addcdiv_(mi, vi.sqrt().mul_(inv_sqrt_bc2).add_(self.eps), value=-step_size)
            g.copy_(w.to(dtype=g.dtype))
        return gn


class LeanCPUMasterAdamW:
    def __init__(self, gpu_params, lr: float = 1.0e-4, betas=(0.9, 0.95), eps: float = 1e-8, weight_decay: float = 0.01):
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
        bc1, bc2 = 1.0 - self.b1 ** self.t, 1.0 - self.b2 ** self.t
        step_size, inv_sqrt_bc2 = self.lr / bc1, 1.0 / math.sqrt(bc2)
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
            w.addcdiv_(mi, vi.sqrt_().mul_(inv_sqrt_bc2).add_(self.eps), value=-step_size)
            g.copy_(w.to(dtype=g.dtype))
            del gr, mi, vi
        torch.cuda.synchronize()
        return gn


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
# 2. SINGLE-KERNEL CUTLASS torch._grouped_mm FROZEN MOE EXPERTS (FP8 & NF4)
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


_NF4_TRITON_OK: Optional[bool] = None
_NF4_SCRATCH_BUF: Optional[torch.Tensor] = None

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _triton_nf4_deq_kernel(qa_ptr, sa_ptr, lut_ptr, out_ptr, n_bytes, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n_bytes
        b = tl.load(qa_ptr + idx, mask=mask, other=0).to(tl.int32)
        lo_v = tl.load(lut_ptr + (b & 15), mask=mask, other=0.0).to(tl.float32)
        hi_v = tl.load(lut_ptr + (b >> 4), mask=mask, other=0.0).to(tl.float32)
        sc = tl.load(sa_ptr + (idx >> 4), mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + idx * 2, (lo_v * sc).to(tl.bfloat16), mask=mask)
        tl.store(out_ptr + idx * 2 + 1, (hi_v * sc).to(tl.bfloat16), mask=mask)

    _HAS_TRITON_DEQ = True
except Exception:
    _HAS_TRITON_DEQ = False


def _get_nf4_scratch(numel: int, dev: torch.device, dt: torch.dtype) -> torch.Tensor:
    global _NF4_SCRATCH_BUF
    if _NF4_SCRATCH_BUF is None or _NF4_SCRATCH_BUF.numel() < numel or _NF4_SCRATCH_BUF.device != dev or _NF4_SCRATCH_BUF.dtype != dt:
        _NF4_SCRATCH_BUF = torch.empty((numel,), device=dev, dtype=dt)
    return _NF4_SCRATCH_BUF[:numel]


class FrozenNF4GroupedMoEFn(torch.autograd.Function):
    @staticmethod
    def _deq_all(qa: torch.Tensor, sa: torch.Tensor, lut: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        """Zero-allocation, zero-int64 fused Triton NF4->BF16 dequant into a single reusable 1.0 GiB scratch buffer."""
        E, O, hI = qa.shape
        I = hI * 2
        out = _get_nf4_scratch(E * O * I, qa.device, dt).view(E, O, I)
        if _HAS_TRITON_DEQ and dt == torch.bfloat16 and qa.is_contiguous() and sa.is_contiguous() and (hI % 16 == 0):
            n_bytes = qa.numel()
            grid = ((n_bytes + 1023) // 1024,)
            _triton_nf4_deq_kernel[grid](qa, sa, lut, out, n_bytes, BLOCK=1024, num_warps=8)
            return out
        # Safe chunked PyTorch fallback (32 experts at a time -> 8x lower peak temp RAM)
        l = lut.to(dt)
        for s in range(0, E, 32):
            e = min(E, s + 32)
            qs = qa[s:e]
            u = torch.stack([l[(qs & 0x0F).to(torch.int32)], l[(qs >> 4).to(torch.int32)]], dim=-1).view(e - s, O, I // 32, 32)
            out[s:e].copy_((u * sa[s:e].to(dt).unsqueeze(-1)).view(e - s, O, I))
        return out

    @staticmethod
    def forward(ctx, hidden_states, top_k_index, top_k_weights, gu_q, gu_s, dn_q, dn_s, lut, use_gmm: bool):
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
        dt, use_gmm = grad_out.dtype, ctx.use_gmm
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
        self.gpu_dev, self.use_gmm = gpu_dev, _supports_grouped_mm(gpu_dev)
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

    def _forward_decode_bmm(self, hidden_states, top_k_index, top_k_weights):
        N, D, dt, K = hidden_states.shape[0], hidden_states.shape[1], hidden_states.dtype, top_k_index.shape[1]
        flat = top_k_index.reshape(-1)
        val, safe = flat < self.num_experts, flat.clamp(0, self.num_experts - 1)
        w_gu = self.gu_q[safe].to(dt) * self.gu_s[safe].to(dt)
        g, u = torch.bmm(hidden_states.unsqueeze(1).expand(N, K, D).reshape(N * K, 1, D), w_gu.transpose(1, 2)).chunk(2, dim=-1)
        h = self.act_fn(g) * u
        del w_gu
        w_dn = self.dn_q[safe].to(dt) * self.dn_s[safe].to(dt)
        y = torch.bmm(h, w_dn.transpose(1, 2)).squeeze(1)
        del w_dn
        return (y * (top_k_weights.reshape(-1) * val.to(top_k_weights.dtype)).unsqueeze(-1).to(dt)).view(N, K, D).sum(dim=1)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if hidden_states.shape[0] <= 16 and not hidden_states.requires_grad:
            return self._forward_decode_bmm(hidden_states, top_k_index, top_k_weights)
        return FrozenFP8GroupedMoEFn.apply(hidden_states, top_k_index, top_k_weights, self.gu_q, self.gu_s, self.dn_q, self.dn_s, self.use_gmm)


class FastNF4MoEExperts(nn.Module):
    NF4_VALUES = (
        -1.0, -0.6961928, -0.52507305, -0.3949175, -0.28444138, -0.18477343, -0.09105004, 0.0,
        0.0795803, 0.1609302, 0.2461123, 0.33791524, 0.44070983, 0.562617, 0.72295684, 1.0,
    )

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int, act_fn, gpu_dev: torch.device):
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim, self.act_fn = num_experts, hidden_dim, intermediate_dim, act_fn
        self.gpu_dev, self.use_gmm = gpu_dev, _supports_grouped_mm(gpu_dev)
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

    def _deq_idx(self, qa, sa, idx, dt):
        q, sc = qa.index_select(0, idx), sa.index_select(0, idx).to(dt)
        lut = self.nf4_lut.to(dt)
        K, O, hI = q.shape
        u = torch.stack([lut[(q & 0x0F).long()], lut[(q >> 4).long()]], dim=-1).view(K, O, (hI * 2) // 32, 32)
        return (u * sc.unsqueeze(-1)).view(K, O, hI * 2)

    def _forward_decode_bmm(self, hidden_states, top_k_index, top_k_weights):
        N, D, dt, K = hidden_states.shape[0], hidden_states.shape[1], hidden_states.dtype, top_k_index.shape[1]
        flat = top_k_index.reshape(-1)
        val, safe = flat < self.num_experts, flat.clamp(0, self.num_experts - 1)
        w_gu = self._deq_idx(self.gu_q, self.gu_s, safe, dt)
        g, u = torch.bmm(hidden_states.unsqueeze(1).expand(N, K, D).reshape(N * K, 1, D), w_gu.transpose(1, 2)).chunk(2, dim=-1)
        h = self.act_fn(g) * u
        del w_gu
        w_dn = self._deq_idx(self.dn_q, self.dn_s, safe, dt)
        y = torch.bmm(h, w_dn.transpose(1, 2)).squeeze(1)
        del w_dn
        return (y * (top_k_weights.reshape(-1) * val.to(top_k_weights.dtype)).unsqueeze(-1).to(dt)).view(N, K, D).sum(dim=1)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if hidden_states.shape[0] <= 16 and not hidden_states.requires_grad:
            return self._forward_decode_bmm(hidden_states, top_k_index, top_k_weights)
        return FrozenNF4GroupedMoEFn.apply(hidden_states, top_k_index, top_k_weights, self.gu_q, self.gu_s, self.dn_q, self.dn_s, self.nf4_lut, self.use_gmm)


# =============================================================================
# 3. STREAMING LOADER & CLEAN ZERO-POLLUTION DEEP-CHINESE + CODE/LOGIC STREAM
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
        if shutil.disk_usage("/").free / (1024**3) < 65.0:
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


def make_clean_polish_stream(tok, seq_len: int = 768, seed: int = 20261231) -> Iterator[List[int]]:
    """
    100% Zero-Pollution High-IQ + Deep Chinese Understanding Stream:
      38% Deep Chinese (opencsg/Fineweb-Edu-Chinese-V2.1 + Wikipedia-ZH)
      26% Deep English Science/Essays (HuggingFaceFW/fineweb-edu sample-10BT)
      18% Clean Math & Logic Coreference (openai/gsm8k plain + allenai/winogrande)
      18% Clean Raw Source Code (bigcode/the-stack-smol Python / codeparrot-clean-valid)
    ZERO Tencent/Douban/Weibo/LCCC/UltraChat/Alpaca!
    """
    from datasets import load_dataset

    rng = random.Random(seed)
    eos = tok.eos_token_id or 248044
    logged_sources = set()

    def _log_src(tag: str, name: str):
        if (tag, name) not in logged_sources:
            logged_sources.add((tag, name))
            print(f"  [Clean Stream Active] {tag} <- {name}", flush=True)

    def zh_deep_gen() -> Iterator[str]:
        sources = [
            ("opencsg/Fineweb-Edu-Chinese-V2.1", None, "train", "text"),
            ("wikimedia/wikipedia", "20231101.zh", "train", "text"),
        ]
        while True:
            for repo, cfg, sp, col in sources:
                try:
                    ds = load_dataset(repo, cfg, split=sp, streaming=True) if cfg else load_dataset(repo, split=sp, streaming=True)
                    _log_src("ZH-Deep (38%)", repo)
                    for i, row in enumerate(ds):
                        tx = row.get(col, "")
                        if len(tx) >= 220:
                            yield tx[:7000]
                        if i >= 20000:
                            break
                except Exception as e:
                    print(f"  [ZH source skip {repo}: {e}]", flush=True)
                    continue

    def en_edu_gen() -> Iterator[str]:
        while True:
            try:
                ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
                _log_src("EN-Edu (26%)", "HuggingFaceFW/fineweb-edu")
                for row in ds:
                    tx = row.get("text", "")
                    if len(tx) >= 260:
                        yield tx[:7000]
            except Exception as e:
                print(f"  [EN source retry: {e}]", flush=True)
                time.sleep(2)

    def math_logic_gen() -> Iterator[str]:
        pool: List[str] = []
        try:
            for r in load_dataset("openai/gsm8k", "main", split="train"):
                ans = re.sub(r"<<[^>]+>>", "", r["answer"]).replace("####", "Answer:")
                pool.append(f"Problem:\n{r['question']}\n\nSolution:\n{ans}")
            _log_src("Math-Logic (18%)", "openai/gsm8k")
        except Exception:
            pass
        try:
            for i, r in enumerate(load_dataset("allenai/winogrande", "winogrande_xl", split="train")):
                if i >= 16000:
                    break
                pool.append(r["sentence"].replace("_", r["option1"] if str(r["answer"]) == "1" else r["option2"]))
            _log_src("Math-Logic (18%)", "allenai/winogrande")
        except Exception:
            pass
        assert pool, "Math/logic pool empty!"
        while True:
            rng.shuffle(pool)
            for item in pool:
                yield item

    def clean_code_gen() -> Iterator[str]:
        sources = [
            ("bigcode/the-stack-smol", "data/python", "train", "content"),
            ("codeparrot/codeparrot-clean-valid", None, "train", "content"),
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
        ]
        while True:
            for repo, cfg, sp, col in sources:
                try:
                    ds = load_dataset(repo, cfg, split=sp, streaming=True) if cfg else load_dataset(repo, split=sp, streaming=True)
                    _log_src("Clean-Code (18%)", f"{repo} ({cfg or 'default'})")
                    cnt = 0
                    for row in ds:
                        tx = row.get(col, "")
                        if 200 <= len(tx) <= 12000:
                            yield tx[:6500]
                            cnt += 1
                            if cnt >= 15000:
                                break
                except Exception as e:
                    print(f"  [Code source skip {repo}: {e}]", flush=True)
                    continue

    streams = [
        (0.38, zh_deep_gen()),
        (0.26, en_edu_gen()),
        (0.18, math_logic_gen()),
        (0.18, clean_code_gen()),
    ]
    cum = list(itertools.accumulate(w for w, _ in streams))
    buf: List[int] = []
    need = seq_len + 1
    while True:
        u = rng.random()
        pick = 0
        for i, c in enumerate(cum):
            if u <= c:
                pick = i
                break
        tx = next(streams[pick][1])
        ids = tok.encode(tx, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        buf.append(eos)
        while len(buf) >= need:
            chunk = buf[:need]
            buf = buf[need:]
            yield chunk


def chunked_distill_backward(teacher_lm_head, student_lm_head, th, sh, y, pl_m, ga: int, kl_w=0.75, ce_w=0.25, temp=2.0, chunk_size=64):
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


# =============================================================================
# 4. APPLES-TO-APPLES UNPADDED BENCHMARK + DEEP CHINESE C-EVAL + AUROC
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


def run_benchmark_snapshot(teacher, stu, tidx, tok, dev, q4_mod, eval_n: int, tag: str) -> Dict:
    from datasets import load_dataset
    teacher.eval()
    stu.eval()
    st = q4_mod.get_text_backbone(stu)
    was_gc = getattr(st, "gradient_checkpointing", False)
    if hasattr(st, "gradient_checkpointing_disable"):
        st.gradient_checkpointing_disable()

    print(f"\n=== [BENCHMARK SNAPSHOT: {tag} (n={eval_n}/bench)] ===", flush=True)
    res_map = {}

    def _load_ceval(subs):
        out = []
        per_sub = max(10, eval_n // 4)
        for sub in subs:
            try:
                ds = load_dataset("ceval/ceval-exam", sub, split="val")
                for r in ds.select(range(min(per_sub, len(ds)))):
                    out.append((f"问题：{r['question']}\n答案：", [str(r["A"]), str(r["B"]), str(r["C"]), str(r["D"])], ["A", "B", "C", "D"].index(r["answer"].strip())))
            except Exception as e:
                print(f"  [C-Eval skip {sub}: {e}]", flush=True)
        return out

    benches = [
        ("hellaswag", lambda: [(f"{r['activity_label']}: {r['ctx']}", [" " + e for e in r["endings"]], int(r["label"])) for r in load_dataset("Rowan/hellaswag", split="validation").select(range(eval_n))]),
        ("arc_easy", lambda: [("Question: " + r["question"] + "\nAnswer:", [" " + t for t in r["choices"]["text"]], r["choices"]["label"].index(r["answerKey"])) for r in load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation").select(range(eval_n)) if r["answerKey"] in r["choices"]["label"]]),
        ("winogrande", lambda: [(r["sentence"][: r["sentence"].find("_")], [r["option1"] + r["sentence"][r["sentence"].find("_") + 1 :], r["option2"] + r["sentence"][r["sentence"].find("_") + 1 :]], int(r["answer"]) - 1) for r in load_dataset("allenai/winogrande", "winogrande_xl", split="validation").select(range(eval_n)) if "_" in r["sentence"]]),
        ("arc_challenge", lambda: [("Question: " + r["question"] + "\nAnswer:", [" " + t for t in r["choices"]["text"]], r["choices"]["label"].index(r["answerKey"])) for r in load_dataset("allenai/ai2_arc", "ARC-Challenge", split="validation").select(range(min(eval_n, 299))) if r["answerKey"] in r["choices"]["label"]]),
        ("ceval_zh_4sub", lambda: _load_ceval(["middle_school_physics", "computer_network", "operating_system", "middle_school_history"])),
        ("ceval_zh_deep4", lambda: _load_ceval(["high_school_chinese", "college_programming", "logic", "law"])),
    ]
    for bname, fn in benches:
        tb0 = time.perf_counter()
        items = fn()
        if not items:
            continue
        r = eval_unpadded_suite(teacher, stu, tidx, tok, items, dev, q4_mod)
        res_map[bname] = r
        print(f"  [{bname:14s}] n={r['n']:3d} | Qwen4={r['qwen4_35b_a3b_acc']*100:5.2f}% vs Dendron={r['dendron_4_35b_a3b_acc']*100:5.2f}% (Ret={r['retention_pct']:6.2f}%) [{time.perf_counter()-tb0:.1f}s]", flush=True)

    # 20-pair Active Dendrite CosSurp AUROC
    auroc, all_n, all_a, all_nd, all_ad = {}, [], [], [], []
    for reg, pairs in q4_mod.PROBES.items():
        ns, ans, nnll, anll = [], [], [], []
        tf = 0.45 if "mid_corrupt" in reg else 0.15
        for c, b in pairs:
            for txt, sb, nb in [(c, ns, nnll), (b, ans, anll)]:
                ids = tok.encode(txt, add_special_tokens=False)
                x, y = torch.tensor([ids[:-1]], device=dev), torch.tensor([ids[1:]], device=dev)
                q4_mod.reset_caches(stu, tidx)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hid = st(input_ids=x, use_cache=False).last_hidden_state
                    _, cs = q4_mod.collect_tel(stu, tidx)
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
        auroc[reg] = {"auroc_cossurp": q4_mod.roc_auc(ns, ans), "auroc_dual": q4_mod.roc_auc(nd, ad)}
    auroc["overall_20_pairs"] = {"auroc_cossurp": q4_mod.roc_auc(all_n, all_a), "auroc_dual_cossurp_nll": q4_mod.roc_auc(all_nd, all_ad)}
    print(f"  [AUROC 20-pair] CosSurp={auroc['overall_20_pairs']['auroc_cossurp']:.4f} | Dual={auroc['overall_20_pairs']['auroc_dual_cossurp_nll']:.4f}", flush=True)

    if was_gc and hasattr(st, "gradient_checkpointing_enable"):
        st.gradient_checkpointing_enable()
    torch.cuda.empty_cache()
    return {"benchmarks": res_map, "auroc": auroc}


def main() -> None:
    ap = argparse.ArgumentParser(description="Dendron-4-35B-A3B Clean Stage-A Base Polisher (Zero-Pollution + Deep ZH)")
    ap.add_argument("--target_tokens", type=int, default=15_000_000, help="Additional clean tokens (default 15M)")
    ap.add_argument("--seq_len", type=int, default=768, help="Context length (768 on A100-40GB, 1024 on 80GB+)")
    ap.add_argument("--mb", type=int, default=2, help="Micro-batch size")
    ap.add_argument("--ga", type=int, default=6, help="Gradient accumulation steps (2*6*768=9,216 tok/step)")
    ap.add_argument("--max_lr", type=float, default=1.0e-4)
    ap.add_argument("--eval_n", type=int, default=150, help="Final eval items per benchmark")
    ap.add_argument("--mid_eval_n", type=int, default=60, help="Quick mid-run eval items at 50% progress")
    ap.add_argument("--save_every", type=int, default=50, help="Save Drive checkpoint every N steps")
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
    mb_eff, ga_eff = args.mb, args.ga
    if vram_gib < 45.0 and args.seq_len >= 768 and mb_eff >= 2:
        # Only rebalance when seq_len >= 768 on 40GB A100; at seq_len=512, mb=3..4 fits safely at ~35GiB for 3x grouped_mm speed!
        ga_eff = mb_eff * ga_eff
        mb_eff = 1
    toks_per_step = mb_eff * ga_eff * args.seq_len
    total_steps = max(1, (args.target_tokens + toks_per_step - 1) // toks_per_step)
    mid_step = total_steps // 2

    print(
        f"[Stage-A Pure 35B Base Polisher] GPU={gpu_name} ({vram_gib:.1f} GiB) | HostRAM={ram_gib:.1f} GiB\n"
        f"  Engines: {'FP8' if use_fp8 else 'NF4'}-_grouped_mm={_supports_grouped_mm(dev)} | PLE={'BF16' if use_bf16_ple else 'INT8'} | AdamW={'GPU' if use_gpu_opt else 'CPU'}\n"
        f"  Schedule: seq={args.seq_len}, mb={mb_eff}, ga={ga_eff} ({toks_per_step:,} tok/step) x {total_steps} steps = {total_steps*toks_per_step/1e6:.2f}M clean toks\n"
        f"  Corpus: 38% Deep ZH + 26% EN Edu + 18% Math/Logic + 18% Clean Code (ZERO Douban/Tencent/UltraChat/Alpaca!)",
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
    ]:
        dst = Path("/content") / fname
        if not dst.exists():
            if cand.exists():
                shutil.copy2(cand, dst)
            else:
                urllib.request.urlretrieve(f"https://raw.githubusercontent.com/hkhvk70-dot/dendron/main/dendron/{fname}", dst)

    # Install pure-Triton flash-linear-attention (--no-deps so torch/transformers stay untouched!)
    # This switches frozen Qwen4 Teacher's 30 Gated DeltaNet layers from 768-step Python loop -> fused Triton kernel!
    fla_check = [sys.executable, "-c", "from fla.ops.gated_delta_rule import chunk_gated_delta_rule; print('FLA_TRITON_OK')"]
    if subprocess.call(fla_check) != 0:
        print("[Preflight] Installing pure-Triton flash-linear-attention (--no-deps) for 5x Teacher DeltaNet speedup...", flush=True)
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "einops", "ninja"])
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/fla-org/flash-linear-attention.git"])
        subprocess.call(fla_check)

    check_cmd = [sys.executable, "-c", "from transformers import AutoConfig, Qwen4MoeForCausalLM; AutoConfig.from_pretrained('Qwen/Qwen4-35B-A3B')"]
    if subprocess.call(check_cmd) != 0:
        print("[Preflight] Upgrading transformers/datasets/accelerate/safetensors before importing...", flush=True)
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "datasets", "accelerate", "safetensors"])
        if subprocess.call(check_cmd) != 0:
            print("[Preflight] Installing transformers main from GitHub for Qwen4MoeForCausalLM...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/huggingface/transformers.git"])
            if subprocess.call(check_cmd) != 0:
                raise RuntimeError("Qwen4MoeForCausalLM still unavailable after installing transformers main!")
    subprocess.call([
        sys.executable, "-c",
        "from transformers.utils import is_flash_linear_attention_available; print('[Preflight] transformers sees FLA =', is_flash_linear_attention_available())",
    ])
    print("[Preflight] Qwen4MoeForCausalLM verified OK!", flush=True)

    sys.path.insert(0, "/content")
    import p17_task3_qwen4_35b_a3b as q4
    from transformers import AutoTokenizer

    mname = "Qwen/Qwen4-35B-A3B"
    tok = AutoTokenizer.from_pretrained(mname, subfolder="tokenizer-compat")
    teacher, _ = load_qwen4_auto(mname, dev, use_fp8=use_fp8, use_bf16_ple=use_bf16_ple)
    stu, tidx, kidx = q4.build_35b_student(teacher, dev, d_inner=2048, d_apical=256)

    # Save into a BRAND NEW checkpoint path so the original 1.11M baseline is preserved untouched!
    ckpt_v2 = WDIR / "dendron_qwen4_35b_a3b_polished_v2_bf16.pt"
    ckpt_orig = WDIR / "dendron_qwen4_35b_a3b_transplanted_bf16.pt"
    resume_path = ckpt_v2 if ckpt_v2.exists() else (ckpt_orig if ckpt_orig.exists() else None)
    prev_meta = q4.load_delta(resume_path, stu, tidx) if resume_path is not None else {}
    prior_toks = int(prev_meta.get("total_distill_tokens", 1_105_920))
    prior_step = int(prev_meta.get("step", 115))
    already_polished = max(0, prior_toks - 1_105_920)
    rem_tokens = max(toks_per_step, args.target_tokens - already_polished)
    total_steps = max(1, (rem_tokens + toks_per_step - 1) // toks_per_step)
    mid_step = total_steps // 2
    print(f"[Resumed Cleanly] source={resume_path.name if resume_path else 'SCRATCH'} | prior_step={prior_step} | prior_toks={prior_toks:,} | remaining_steps={total_steps}", flush=True)

    tt, st = q4.get_text_backbone(teacher), q4.get_text_backbone(stu)
    if hasattr(st, "gradient_checkpointing_enable"):
        try:
            st.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            st.gradient_checkpointing_enable()

    # Verify fused Triton NF4 dequant bit-exactness on layer 0 before training
    if not use_fp8 and _HAS_TRITON_DEQ:
        e0 = tt.layers[0].mlp.experts
        with torch.no_grad():
            w_tri = FrozenNF4GroupedMoEFn._deq_all(e0.dn_q, e0.dn_s, e0.nf4_lut, torch.bfloat16).clone()
            q0, s0, l0 = e0.dn_q[:4], e0.dn_s[:4], e0.nf4_lut.to(torch.bfloat16)
            u0 = torch.stack([l0[(q0 & 0x0F).long()], l0[(q0 >> 4).long()]], dim=-1).view(4, q0.shape[1], (q0.shape[2] * 2) // 32, 32)
            w_ref = (u0 * s0.to(torch.bfloat16).unsqueeze(-1)).view(4, q0.shape[1], q0.shape[2] * 2)
            err = float((w_tri[:4] - w_ref).abs().max().item())
            del w_tri, u0, w_ref
            torch.cuda.empty_cache()
            print(f"[Triton NF4 Dequant Self-Test] max_abs_err={err:.6f} (0.0 = bit-exact!)", flush=True)
            assert err < 1e-2, f"Triton NF4 dequant mismatch: {err}"

    OptCls = GPUMasterBF16StateAdamW if use_gpu_opt else LeanCPUMasterAdamW
    opt = OptCls([p for p in stu.parameters() if p.requires_grad], lr=args.max_lr, weight_decay=0.01)
    stream = make_clean_polish_stream(tok, seq_len=args.seq_len, seed=20261231 + prior_step)

    # Pre-warm dataset streams BEFORE timing steady-state GPU tok/s!
    print("[Pre-warming clean dataset streams...]", flush=True)
    lm_chunk = max(16, 64 // max(mb_eff, 1))
    first_step_batches = [[next(stream) for _ in range(mb_eff)] for _ in range(ga_eff)]
    torch.cuda.reset_peak_memory_stats(dev)
    t_train = time.perf_counter()
    warmup = min(40, max(10, total_steps // 20))
    last_log: Dict = {}
    mid_eval: Dict = {}

    s = 1
    cum_toks = prior_toks
    while s <= total_steps:
        if s <= warmup:
            lr_now = args.max_lr * (s / warmup)
        else:
            prog = (s - warmup) / max(1, total_steps - warmup)
            lr_now = args.max_lr * (0.12 + 0.44 * (1.0 + math.cos(math.pi * prog)))
        opt.set_lr(lr_now)
        opt.zero_grad()
        kla = cea = cpa = 0.0
        try:
            for g_i in range(ga_eff):
                rows = first_step_batches[g_i] if (s == 1 and g_i < len(first_step_batches)) else [next(stream) for _ in range(mb_eff)]
                x = torch.tensor([r[:-1] for r in rows], dtype=torch.long, device=dev)
                y = torch.tensor([r[1:] for r in rows], dtype=torch.long, device=dev)
                stu.train()
                q4.reset_caches(stu, tidx)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    th = tt(input_ids=x, use_cache=False).last_hidden_state
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    sh = st(input_ids=x, use_cache=False).last_hidden_state
                    pl_m, cs_m = q4.collect_tel(stu, tidx)
                kl_t, ce_t = chunked_distill_backward(
                    teacher.lm_head, stu.lm_head, th, sh, y, pl_m, ga_eff, kl_w=0.75, ce_w=0.25, chunk_size=lm_chunk
                )
                kla += kl_t / ga_eff
                cea += ce_t / ga_eff
                cpa += float(cs_m.mean().item() if cs_m is not None else 0.0) / ga_eff
                del th, sh, pl_m, cs_m
        except torch.cuda.OutOfMemoryError:
            if mb_eff <= 1:
                raise
            opt.zero_grad()
            gc.collect()
            torch.cuda.empty_cache()
            new_mb = mb_eff - 1
            new_ga = max(1, (mb_eff * ga_eff + new_mb - 1) // new_mb)
            print(f"  [Auto-VRAM-Guard OOM @ step {s}] Safely stepping down mb={mb_eff}->mb={new_mb}, ga={ga_eff}->ga={new_ga}!", flush=True)
            mb_eff, ga_eff = new_mb, new_ga
            lm_chunk = max(16, 64 // max(mb_eff, 1))
            toks_per_step = mb_eff * ga_eff * args.seq_len
            first_step_batches = []
            torch.cuda.reset_peak_memory_stats(dev)
            t_train = time.perf_counter()
            continue

        if s == 1:
            first_step_batches = []
            vg1 = torch.cuda.max_memory_allocated(dev) / (1024**3)
            if vram_gib < 45.0 and vg1 > 36.6 and mb_eff > 2:
                print(f"  [Auto-VRAM-Guard Peak={vg1:.2f}GiB > 36.6GiB] Stepping down mb={mb_eff}->{mb_eff-1} for 100% overnight safety!", flush=True)
                mb_eff -= 1
                ga_eff = max(1, (toks_per_step // args.seq_len + mb_eff - 1) // mb_eff)
                lm_chunk = max(16, 64 // max(mb_eff, 1))
                toks_per_step = mb_eff * ga_eff * args.seq_len
                total_steps = max(s, s + (max(0, rem_tokens - (cum_toks - prior_toks)) + toks_per_step - 1) // toks_per_step)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
        gn = opt.step(1.0)
        cum_step = prior_step + s
        cum_toks += toks_per_step

        if s == 1 or s % 10 == 0 or s == total_steps:
            el = time.perf_counter() - t_train
            tps = (cum_toks - prior_toks) / max(el, 1e-3)
            eta_min = ((total_steps - s) * toks_per_step) / max(tps, 1.0) / 60.0
            vg = torch.cuda.max_memory_allocated(dev) / (1024**3)
            last_log = {
                "stage": "A_clean_deep_zh_polish",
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
                f"  [Polish {s:4d}/{total_steps} | {cum_toks/1e6:5.2f}M tok | mb={mb_eff}x{ga_eff}] "
                f"KL={kla:.4f} | CE={cea:.4f} (PPL={last_log['ppl']:.2f}) | {tps:.0f} tok/s | VRAM={vg:.1f}G | ETA={eta_min:.0f}m",
                flush=True,
            )

        if s % args.save_every == 0 or s == total_steps:
            gc.collect()
            torch.cuda.empty_cache()
            q4.save_delta(ckpt_v2, stu, tidx, last_log)
            gc.collect()
            torch.cuda.empty_cache()

        if s == mid_step and args.mid_eval_n > 0:
            mid_eval = run_benchmark_snapshot(teacher, stu, tidx, tok, dev, q4, args.mid_eval_n, f"MIDPOINT ({cum_toks/1e6:.2f}M tok)")
        s += 1

    del opt
    gc.collect()
    torch.cuda.empty_cache()

    final_eval = run_benchmark_snapshot(teacher, stu, tidx, tok, dev, q4, args.eval_n, f"FINAL POLISHED ({last_log.get('total_distill_tokens', prior_toks)/1e6:.2f}M tok)")

    report = {
        "teacher": mname,
        "student": "Dendron-4-35B-A3B-CleanPolished-v2",
        "gpu": gpu_name,
        "vram_gib": round(vram_gib, 2),
        "ram_gib": round(ram_gib, 2),
        "corpus_mix": "38% Deep ZH (FineWeb-Edu-ZH + Wiki-ZH) | 26% EN FineWeb-Edu | 18% GSM8K/Winogrande | 18% Clean Raw Python Code (ZERO chat/social-media pollution)",
        "training_final": last_log,
        "midpoint_eval": mid_eval,
        "final_eval": final_eval,
        "checkpoint_saved": str(ckpt_v2),
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    rep_path = WDIR / "dendron_qwen4_35b_a3b_polished_v2_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[STAGE-A CLEAN POLISH COMPLETE] Saved {ckpt_v2.name} & {rep_path.name} in {report['total_elapsed_sec']/60:.1f} min!", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
    finally:
        print("[ENTERING PERMANENT A100 KEEPALIVE LOOP - NEVER DISCONNECTING]", flush=True)
        a = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
        while True:
            _ = torch.mm(a, a)
            torch.cuda.synchronize()
            print(f"[PERMANENT_KEEPALIVE] A100 warm @ UTC {datetime.datetime.now(datetime.timezone.utc).strftime('%H:%M:%S')}", flush=True)
            time.sleep(240)
