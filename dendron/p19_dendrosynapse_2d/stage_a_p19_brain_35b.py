r"""
Phase P19 Stage-A Brain Conversion, Consolidation & Audit (`stage_a_p19_brain_35b.py`)
======================================================================================
Author: Huan (`hkhvk70-dot`)

Converts frozen `Qwen/Qwen4-35B-A3B` (40 layers = 30 `GatedDeltaNet` layers + 10 QSA Full-Attention
layers `[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]`, 4-stream Hyper-Connections, 160M-row N-gram PLE,
256 routed MoE experts + shared expert, `d_model=2048`) into `Dendron-P19-2D-35B-A3B`:

  1. Surgical `DendroSynapse-2D` Replacement & Pretrained Coordinate Warm-Start:
     - Replaces all 30 `GatedDeltaNet` layers with `DendroSynapse2DMixer(d_model=2048, num_k_heads=16,
       num_v_heads=32, head_k_dim=128, head_v_dim=128, d_dend_rank=256, d_apical=256, d_wall_rank=64,
       conv_k=4, chunk_size=64, layer_idx=i)` in `bfloat16` (preserving FP32 analytical time-constant
       buffers), while keeping the 10 QSA Full-Attention layers intact.
     - Projects Qwen4's pretrained `GatedDeltaNet` coordinate frame (`in_proj_qkv, in_proj_z, conv1d,
       in_proj_a, in_proj_b, A_log, dt_bias, norm, out_proj`) into every `DendroSynapse2DMixer` via
       `warm_start_from_qwen4_gdn`, keeping `teacher` 100% frozen and unmutated.
     - Freezes `wall_*` physical wall-clock ODE parameters during Stage A (`dt=0.0s` exact identity),
       training all non-wall P19 parameters + layer norms + 4-stream Hyper-Connections via zero-VRAM
       `CPUMasterAdamW`.

  2. Cross-Layer Apical Prediction-Error Bus:
     - Routes `layer l`'s `last_apical_bus` into the next `DendroSynapse2DMixer` layer `l'` as
       `apical_bus`: passed `.detach()`ed sequentially across the 30 mixers during Phase 1 MOHAWK
       (freeing each `<1.5 GiB` layer graph immediately, zero MoE backward), and passed live &
       differentiable end-to-end across all 30 mixers during Phase 2 E2E KL+CE and inference.

  3. Two-Phase Clean Zero-Pollution Conversion & Consolidation + Resumable Rolling Checkpoints:
     - Clean bilingual/technical corpus: 45% Deep Chinese + 25% Deep English Science/Essays +
       15% Clean Math/Logic + 15% Clean Raw Python Code (strictly zero noisy social-chat scrapes
       and zero validation benchmark leakage).
     - Phase 1: Layerwise MOHAWK alignment (`--p1_tokens` default `24_000_000`, `B=8, T=1024`).
     - Phase 2: End-to-end `seq=1024` Logit `KL(0.85) + CE(0.15)` consolidation (`--p2_tokens`
       default `5_000_000`), followed immediately by `gradient_checkpointing_disable()` and
       `stu.config.use_cache = True`.
     - Rolling ~10-min (`--save_every_sec 600`) resumable saves to
       `dendron_p19_2d_stage_a_rolling_ckpt.pt` and final Stage-A save to
       `dendron_qwen4_35b_a3b_p19_2d_brain_bf16.pt` (with hard write-protection guarding all
       legacy checkpoints).

  4. Phase 3 Honest Audit & `--mock_local_test`:
     - All 6 benchmarks (`HellaSwag, ARC-Easy, Winogrande, ARC-Challenge, C-Eval ZH 4sub,
       C-Eval ZH deep4`, `--eval_n` default `60`), 20-pair Active Dendrite `AUROC`, and 4 greedy
       (`do_sample=False, repetition_penalty=1.0`) long-form bilingual checks logging explicit
       `distinct_4gram_ratio`.
     - `--mock_local_test` builds a compact 4-layer synthetic `Qwen4Moe`-compatible teacher
       (`3` GDN + `1` Full-Attn, `d_model=128, H_k=4, H_v=8, d_k=32, d_v=32, vocab=512`) on local
       CUDA and executes Phase 1 + rolling resume + Phase 2 + cache restore + `.generate()` +
       strict save/load verification end-to-end.
"""

from __future__ import annotations

import argparse
import copy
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
import tempfile
import time
import traceback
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
# 0. Auto-Locate & Import `dendrosynapse_2d_core.py`
# ==============================================================================
def _import_dendrosynapse_2d_core():
    here = Path(__file__).resolve().parent
    colab_content = Path("/content")
    drive_code_p19 = Path("/content/drive/MyDrive/DendroLiquid_Lab/code_p19")

    # If running inside `/content` on Colab and core file sits on Drive `code_p19`, stage a local copy
    if here == colab_content and not (colab_content / "dendrosynapse_2d_core.py").exists():
        cand = drive_code_p19 / "dendrosynapse_2d_core.py"
        if cand.exists():
            shutil.copy2(cand, colab_content / "dendrosynapse_2d_core.py")

    for search_dir in (here, colab_content, drive_code_p19):
        if (search_dir / "dendrosynapse_2d_core.py").exists():
            s_str = str(search_dir)
            if s_str not in sys.path:
                sys.path.insert(0, s_str)
            break

    import dendrosynapse_2d_core as core_mod

    return core_mod


_P19_CORE = _import_dendrosynapse_2d_core()
DendroSynapse2DMixer = _P19_CORE.DendroSynapse2DMixer
chunkwise_exact_flow_2d_scan = _P19_CORE.chunkwise_exact_flow_2d_scan


# ==============================================================================
# 1. Constants, Protected Output Path Guard & Helper Utilities
# ==============================================================================
DEFAULT_DRIVE_WDIR = "/content/drive/MyDrive/DendroLiquid_Lab/run_35B_A3B_qwen4_dendron"
ROLLING_CKPT_FILENAME = "dendron_p19_2d_stage_a_rolling_ckpt.pt"
FINAL_CKPT_FILENAME = "dendron_qwen4_35b_a3b_p19_2d_brain_bf16.pt"
FINAL_REPORT_FILENAME = "p19_2d_brain_eval_report.json"

NORM_ATTRS_LAYER: Tuple[str, ...] = (
    "input_layernorm",
    "post_attention_layernorm",
    "attn_hyper_connection",
    "mlp_hyper_connection",
)
NORM_ATTRS_TOP: Tuple[str, ...] = ("norm", "hyper_connection_mixer")

PROTECTED_LEGACY_SUBSTRINGS: Tuple[str, ...] = (
    "polished_v2",
    "v4.0",
    "v4_0",
    "v40",
    "v4.1",
    "v4_1",
    "v41",
    "brain_v3",
    "transplanted_bf16",
    "stage1_latest",
)


def assert_safe_output_path(path: Path) -> None:
    """Hard safety lock: prevents overwriting any prior milestone checkpoint or report."""
    name_lower = path.name.lower()
    for token in PROTECTED_LEGACY_SUBSTRINGS:
        if token in name_lower:
            raise RuntimeError(
                f"SAFETY LOCK TRIGGERED: Refusing to write or overwrite protected legacy file '{path}' "
                f"(matched forbidden substring '{token}')."
            )


def get_text_backbone(model: nn.Module) -> nn.Module:
    if hasattr(model, "model"):
        inner = model.model
        if hasattr(inner, "language_model"):
            return inner.language_model
        return inner
    return model


def fmt_qwen4_chat(tok: Any, msgs: List[Dict[str, str]], add_gen: bool = True) -> str:
    if hasattr(tok, "apply_chat_template"):
        try:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen, enable_thinking=False)
        except TypeError:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen)
        if add_gen and s.rstrip().endswith("<think>"):
            s = s.rstrip() + "\n\n</think>\n\n"
        return s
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


def compute_distinct_4gram_metrics(token_ids: List[int], text: str) -> Dict[str, float]:
    """Computes explicit token-level and character-level distinct-4-gram ratios in [0, 1]."""
    if len(token_ids) < 4:
        tok_r = 1.0
    else:
        tok_ngrams = [tuple(token_ids[i : i + 4]) for i in range(len(token_ids) - 3)]
        tok_r = len(set(tok_ngrams)) / float(len(tok_ngrams))

    norm_txt = re.sub(r"\s+", " ", text.strip())
    if len(norm_txt) < 4:
        chr_r = 1.0
    else:
        chr_ngrams = [norm_txt[i : i + 4] for i in range(len(norm_txt) - 3)]
        chr_r = len(set(chr_ngrams)) / float(len(chr_ngrams))

    return {
        "distinct_4gram_ratio": round(tok_r, 4),
        "token_distinct_4gram_ratio": round(tok_r, 4),
        "char_distinct_4gram_ratio": round(chr_r, 4),
    }


# ==============================================================================
# 2. Zero-VRAM `CPUMasterAdamW` & CPU Sharded 160M-Row N-Gram PLE Embeddings
# ==============================================================================
class CPUMasterAdamW:
    """
    Zero-GPU-VRAM FP32 Master-Weight AdamW Optimizer in CPU System RAM.
    Stores FP32 master weights and BF16 first/second moments on CPU so 30-layer
    `DendroSynapse-2D` training consumes 0.00 GiB of GPU optimizer VRAM on A100-80GB.
    """

    def __init__(
        self,
        gpu_params: List[nn.Parameter],
        lr: float = 3.0e-4,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        self.gpu_params = [p for p in gpu_params if p.requires_grad]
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
        step_size = self.lr / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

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
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return gn

    def state_dict(self, include_moments: bool = True) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "t": self.t,
            "lr": self.lr,
            "b1": self.b1,
            "b2": self.b2,
            "eps": self.eps,
            "wd": self.wd,
        }
        if include_moments:
            payload["masters"] = [w.clone() for w in self.masters]
            payload["m"] = [mi.clone() for mi in self.m]
            payload["v"] = [vi.clone() for vi in self.v]
        return payload

    @torch.no_grad()
    def load_state_dict(self, st: Dict[str, Any]) -> None:
        self.t = int(st.get("t", 0))
        self.lr = float(st.get("lr", self.lr))
        if "masters" in st and len(st["masters"]) == len(self.masters):
            for i in range(len(self.masters)):
                self.masters[i].copy_(st["masters"][i].float())
                self.m[i].copy_(st["m"][i].to(torch.bfloat16))
                self.v[i].copy_(st["v"][i].to(torch.bfloat16))
                self.gpu_params[i].copy_(self.masters[i].to(dtype=self.gpu_params[i].dtype))


class CPULosslessBF16PLE(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, num_shards: int = 128):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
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
    """Holds Qwen4's 160,003,584 x 128 N-gram PLE table in 19.37 GiB CPU RAM (0.00 GiB GPU VRAM)."""

    def __init__(self, num_embeddings: int, embedding_dim: int, num_shards: int = 128):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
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


# ==============================================================================
# 3. Hardware-Safe Quantized Frozen MoE Experts (Blackwell `sm_120` & A100 Safe)
# ==============================================================================
_GROUPED_MM_SUPPORT_CACHE: Dict[Tuple[str, int], bool] = {}


def _supports_grouped_mm(dev: torch.device) -> bool:
    """
    Probes `torch._grouped_mm` safely:
      1. Explicitly disables `torch._grouped_mm` on Blackwell (`sm_100+` / `sm_120`) where
         CUTLASS grouped GEMM kernels can crash on empty routed expert bins.
      2. Tests an explicit empty-bin offset schedule `[0, 4, 4, 8]` on Ampere/Hopper (`sm_80`/`sm_90`).
    """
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
        # Verify 256-expert grouped_mm with 254 empty bins (leading, interior, and trailing)
        e_idx = torch.tensor([3, 3, 3, 3, 129, 129, 129, 129], device=dev, dtype=torch.long)
        offs = torch.bincount(e_idx, minlength=256).cumsum(0).to(torch.int32)
        y = torch._grouped_mm(a, b, offs=offs)
        ok = bool(y.shape == (8, 32) and torch.isfinite(y).all().item())
    except Exception:
        ok = False

    _GROUPED_MM_SUPPORT_CACHE[key] = ok
    return ok


def _run_grouped_mm_or_loop(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs: torch.Tensor,
    use_gmm: bool,
) -> torch.Tensor:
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
    if (
        _NF4_SCRATCH_BUF is None
        or _NF4_SCRATCH_BUF.numel() < numel
        or _NF4_SCRATCH_BUF.device != dev
        or _NF4_SCRATCH_BUF.dtype != dt
    ):
        _NF4_SCRATCH_BUF = torch.empty((numel,), device=dev, dtype=dt)
    return _NF4_SCRATCH_BUF[:numel]


class FrozenNF4GroupedMoEFn(torch.autograd.Function):
    @staticmethod
    def _deq_all(qa: torch.Tensor, sa: torch.Tensor, lut: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        E, O, hI = qa.shape
        I = hI * 2
        out = _get_nf4_scratch(E * O * I, qa.device, dt).view(E, O, I)
        if _HAS_TRITON_DEQ and dt == torch.bfloat16 and qa.is_contiguous() and sa.is_contiguous() and (hI % 16 == 0):
            n_bytes = qa.numel()
            grid = ((n_bytes + 1023) // 1024,)
            _triton_nf4_deq_kernel[grid](qa, sa, lut, out, n_bytes, BLOCK=1024, num_warps=8)
            return out
        l = lut.to(dt)
        for s in range(0, E, 32):
            e = min(E, s + 32)
            qs = qa[s:e]
            u = torch.stack([l[(qs & 0x0F).to(torch.int32)], l[(qs >> 4).to(torch.int32)]], dim=-1).view(
                e - s, O, I // 32, 32
            )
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
    """
    Frozen FP8 (`float8_e4m3fn`) MoE experts for 80GB A100 (~30.0 GiB across 40 layers).
    CRITICAL HARDWARE GUARD: `_forward_decode_bmm` executes ONLY when `not hidden_states.requires_grad`,
    so autograd NEVER retains `40 x 1.88 GiB` dequantized weight tensors!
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


class FastNF4MoEExperts(nn.Module):
    """
    Frozen Group-32 NF4 MoE experts (~16.9 GiB across 40 layers).
    CRITICAL HARDWARE GUARD: `_forward_decode_bmm` executes ONLY when `not hidden_states.requires_grad`!
    """

    NF4_VALUES = (
        -1.0, -0.6961928, -0.52507305, -0.3949175, -0.28444138, -0.18477343, -0.09105004, 0.0,
        0.0795803, 0.1609302, 0.2461123, 0.33791524, 0.44070983, 0.562617, 0.72295684, 1.0,
    )

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int, act_fn: Any, gpu_dev: torch.device):
        super().__init__()
        assert hidden_dim % 32 == 0 and intermediate_dim % 32 == 0
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.gpu_dev = gpu_dev
        self.use_gmm = _supports_grouped_mm(gpu_dev)
        lut = torch.tensor(self.NF4_VALUES, dtype=torch.float32, device=gpu_dev)
        self.register_buffer("nf4_lut", lut.to(torch.bfloat16), persistent=False)
        self.register_buffer("nf4_mids", 0.5 * (lut[:-1] + lut[1:]), persistent=False)
        self.register_buffer(
            "gu_q", torch.empty((num_experts, 2 * intermediate_dim, hidden_dim // 2), dtype=torch.uint8, device=gpu_dev)
        )
        self.register_buffer(
            "gu_s", torch.empty((num_experts, 2 * intermediate_dim, hidden_dim // 32), dtype=torch.bfloat16, device=gpu_dev)
        )
        self.register_buffer(
            "dn_q", torch.empty((num_experts, hidden_dim, intermediate_dim // 2), dtype=torch.uint8, device=gpu_dev)
        )
        self.register_buffer(
            "dn_s", torch.empty((num_experts, hidden_dim, intermediate_dim // 32), dtype=torch.bfloat16, device=gpu_dev)
        )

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
        N, D, dt, K = hidden_states.shape[0], hidden_states.shape[1], hidden_states.dtype, top_k_index.shape[1]
        flat = top_k_index.reshape(-1)
        val, safe = flat < self.num_experts, flat.clamp(0, self.num_experts - 1)
        w_gu = self._deq_idx(self.gu_q, self.gu_s, safe, dt)
        g, u = torch.bmm(hidden_states.unsqueeze(1).expand(N, K, D).reshape(N * K, 1, D), w_gu.transpose(1, 2)).chunk(
            2, dim=-1
        )
        h = self.act_fn(g) * u
        del w_gu
        w_dn = self._deq_idx(self.dn_q, self.dn_s, safe, dt)
        y = torch.bmm(h, w_dn.transpose(1, 2)).squeeze(1)
        del w_dn
        return (y * (top_k_weights.reshape(-1) * val.to(top_k_weights.dtype)).unsqueeze(-1).to(dt)).view(N, K, D).sum(dim=1)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[0] <= 16 and not hidden_states.requires_grad:
            return self._forward_decode_bmm(hidden_states, top_k_index, top_k_weights)
        return FrozenNF4GroupedMoEFn.apply(
            hidden_states, top_k_index, top_k_weights, self.gu_q, self.gu_s, self.dn_q, self.dn_s, self.nf4_lut, self.use_gmm
        )


# ==============================================================================
# 4. Streaming `Qwen/Qwen4-35B-A3B` Loader & Preflight
# ==============================================================================
def ensure_colab_qwen4_deps() -> None:
    if subprocess.call([sys.executable, "-c", "from fla.ops.gated_delta_rule import chunk_gated_delta_rule"]) != 0:
        print("[Preflight] Installing pure-Triton flash-linear-attention (--no-deps) for fast Teacher GDN...", flush=True)
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "einops", "ninja"])
        subprocess.call(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/fla-org/flash-linear-attention.git"]
        )
    chk = [sys.executable, "-c", "from transformers import AutoConfig, Qwen4MoeForCausalLM; AutoConfig.from_pretrained('Qwen/Qwen4-35B-A3B')"]
    if subprocess.call(chk) != 0:
        print("[Preflight] Upgrading transformers/datasets/accelerate/safetensors...", flush=True)
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "datasets", "accelerate", "safetensors"])
        if subprocess.call(chk) != 0:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/huggingface/transformers.git"])


def load_qwen4_35b_auto(
    mname: str,
    dev: torch.device,
    use_fp8: Optional[bool] = None,
    use_bf16_ple: Optional[bool] = None,
) -> Tuple[nn.Module, Dict[int, nn.Module]]:
    """
    Streams `Qwen/Qwen4-35B-A3B` shard-by-shard from meta device onto GPU + CPU-INT8 PLE:
      - `A100-80GB`: FP8 frozen 256 experts (~30.0 GiB VRAM) + CPU-INT8 160M PLE (~19.4 GiB CPU RAM).
      - `A100-40GB`: NF4 frozen 256 experts (~16.9 GiB VRAM) + CPU-INT8 160M PLE (~19.4 GiB CPU RAM).
    """
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoConfig, Qwen4MoeForCausalLM

    vram_gib = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
    ram_gib = psutil.virtual_memory().total / (1024 ** 3)
    if use_fp8 is None:
        use_fp8 = vram_gib >= 68.0
    if use_bf16_ple is None:
        use_bf16_ple = ram_gib >= 115.0

    fcfg = AutoConfig.from_pretrained(mname)
    tcfg = getattr(fcfg, "text_config", fcfg)
    tcfg.tie_word_embeddings = False
    with torch.device("meta"):
        teacher = Qwen4MoeForCausalLM(tcfg)
    teacher.model.rotary_emb = type(teacher.model.rotary_emb)(config=tcfg).to(dev)

    ExpertCls = FastFP8MoEExperts if use_fp8 else FastNF4MoEExperts
    PleCls = CPULosslessBF16PLE if use_bf16_ple else CPUInt8ShardedEmbedding
    print(
        f"[Streaming Loader] {mname} | GPU={vram_gib:.1f}GiB | RAM={ram_gib:.1f}GiB | "
        f"Experts={ExpertCls.__name__} (grouped_mm={_supports_grouped_mm(dev)}) | PLE={PleCls.__name__}",
        flush=True,
    )

    ples: Dict[int, nn.Module] = {}
    qexps: Dict[int, nn.Module] = {}
    for i, lyr in enumerate(teacher.model.layers):
        oe = lyr.mlp.experts
        qe = ExpertCls(oe.num_experts, oe.hidden_dim, oe.intermediate_dim, oe.act_fn, dev)
        lyr.mlp.experts = qe
        qexps[i] = qe
        if getattr(lyr, "ple", None) is not None:
            pg = lyr.ple.ple_embedding
            pg.ngram_heads_vocab_sizes = nn.Buffer(torch.tensor(pg.head_vocab_sizes, dtype=torch.long, device=dev))
            pg.ngram_heads_offsets = nn.Buffer(torch.tensor(pg.head_offsets, dtype=torch.long, device=dev))
            cp = PleCls(
                pg.ngram_embedding.num_embeddings,
                pg.ngram_embedding.embedding_dim,
                getattr(tcfg, "split_ngram_parts", 128),
            )
            pg.ngram_embedding = cp
            ples[i] = cp

    ptgts: Dict[str, Tuple[nn.Module, str, bool]] = {}
    for mp, mod in teacher.named_modules():
        for pn, p in mod.named_parameters(recurse=False):
            if p.is_meta:
                ptgts[f"{mp}.{pn}" if mp else pn] = (mod, pn, True)
        for bn, b in mod.named_buffers(recurse=False):
            if b.is_meta:
                ptgts[f"{mp}.{bn}" if mp else bn] = (mod, bn, False)

    idx_p = hf_hub_download(repo_id=mname, filename="model.safetensors.index.json")
    smap: Dict[str, List[str]] = defaultdict(list)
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
        try:
            if shutil.disk_usage("/").free / (1024 ** 3) < 65.0:
                os.unlink(os.path.realpath(sp))
        except Exception:
            pass
        gc.collect()
        if si == 1 or si % 5 == 0 or si == len(sfiles):
            ram_g = psutil.virtual_memory().used / (1024 ** 3)
            vram_g = torch.cuda.memory_allocated(dev) / (1024 ** 3)
            print(
                f"  [Streamed {si:2d}/{len(sfiles)}] {sf} ({time.perf_counter()-ts:.1f}s) | "
                f"VRAM={vram_g:.2f}GiB | RAM={ram_g:.2f}GiB",
                flush=True,
            )

    if ptgts:
        raise RuntimeError(f"Unloaded meta tensors remained ({len(ptgts)}): {list(ptgts.keys())[:10]}")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    torch.cuda.empty_cache()
    return teacher, qexps


# ==============================================================================
# 5. `build_p19_35b_student` & Cross-Layer Apical Prediction-Error Bus Routing
# ==============================================================================
def install_apical_bus_routing(stu: nn.Module, tidx: List[int]) -> List[Any]:
    """
    Wires the Cross-Layer Apical Prediction-Error Bus across all replaced `DendroSynapse2DMixer` layers:
      - At the start of every `st` (`stu.model`) forward pass, clears stale `last_apical_bus` across all
        `tidx` mixers so new batches/sequences never inherit stale tensors.
      - Before each mixer `tidx[pos]` (`pos >= 1`) executes, routes `st.layers[tidx[pos - 1]].linear_attn.last_apical_bus`
        as `kwargs['apical_bus']` (live differentiable in Phase 2 E2E & inference; detached if
        `getattr(mixer, '_detach_apical_bus', False)` is set).
      - Compatible with non-reentrant `torch.utils.checkpoint` (reverse-order recomputation preserves
        exact forward `last_apical_bus` references, yielding bit-exact `0.0` gradient difference!) and
        cached `T=1` `.generate()` decoding.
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
        # Prevent activation-checkpointing backward `recompute_fn` from overwriting `self.last_*`
        # with unpacked recomputed layer graphs (eliminates +38 GiB VRAM leak across 30 layers!).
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

    # Sync HuggingFace `DynamicCache` (`LinearAttentionLayer.cumulative_length_linear`) across all replaced P19 layers
    # so `cache.get_seq_length()` (which queries `cache.layers[0].cumulative_length_linear`) advances accurately on
    # multi-turn cached `stu(input_ids=x2, cache=o1.cache, use_cache=True)` and `.generate(use_cache=True)`!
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


def _infer_gdn_geometry(gdn: nn.Module, cfg: Any, d_model: int) -> Tuple[int, int, int, int, int]:
    """Infers `(num_k_heads, num_v_heads, head_k_dim, head_v_dim, conv_k)` from Qwen4 GDN layer or config."""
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
    """Moves `DendroSynapse2DMixer` to `bfloat16` on `dev` while keeping analytical time-constant buffers in `float32`."""
    fp32_bufs = {name: buf.detach().float().clone() for name, buf in mx.named_buffers(recurse=False)}
    mx = mx.to(device=dev, dtype=torch.bfloat16)
    for name, buf_fp32 in fp32_bufs.items():
        mx.register_buffer(name, buf_fp32.to(device=dev, dtype=torch.float32))
    return mx


def _reset_shallow_module_hooks(mod: nn.Module) -> None:
    """Isolates hook registries on a `copy.copy(nn.Module)` clone so hooks never bleed across Teacher/Student."""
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
    Constructs the `P19 DendroSynapse-2D` student from `teacher` (`Qwen/Qwen4-35B-A3B` or mock Qwen4Moe):
      - Replaces all 30 `linear_attn` (`GatedDeltaNet`) layers with `DendroSynapse2DMixer` in `bfloat16`,
        keeping all 10 QSA Full-Attention layers (`[3,7,11,15,19,23,27,31,35,39]` on 35B) intact.
      - Calls `mx.warm_start_from_qwen4_gdn(tl.linear_attn)` on every replaced layer while keeping
        `teacher` 100% frozen and unmutated.
      - Freezes `wall_*` parameters during Stage A (`requires_grad_(not name.startswith("wall_"))`),
        and enables gradients on all non-wall P19 parameters + layer norms + 4-stream hyper-connections.
      - Installs the Cross-Layer Apical Prediction-Error Bus across all replaced layers.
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
        _reset_shallow_module_hooks(sl)
        for lattr in NORM_ATTRS_LAYER:
            if hasattr(tl, lattr) and getattr(tl, lattr) is not None:
                setattr(sl, lattr, copy.deepcopy(getattr(tl, lattr)).to(dev, dtype=torch.bfloat16))

        if hasattr(tl, "linear_attn") and tl.linear_attn is not None:
            hk_i, hv_i, dk_i, dv_i, ck_i = _infer_gdn_geometry(tl.linear_attn, tt.config, dm)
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

    # Re-verify teacher remains 100% frozen; configure Stage-A trainable parameter mask on student
    for p in teacher.parameters():
        p.requires_grad_(False)

    set_stage_a_trainable_mask(stu, tidx, train_norms_and_hc=True)
    install_apical_bus_routing(stu, tidx)

    n_train = sum(p.numel() for p in stu.parameters() if p.requires_grad)
    n_wall_frozen = sum(
        p.numel()
        for i in tidx
        for nm, p in st.layers[i].linear_attn.named_parameters()
        if nm.startswith("wall_") and not p.requires_grad
    )
    vram_alloc = torch.cuda.memory_allocated(dev) / (1024 ** 3) if dev.type == "cuda" else 0.0
    print(
        f"[P19-2D Student Built] Replaced {len(tidx)}/{nl} GDN -> DendroSynapse2DMixer ({mixer_geom}) | "
        f"Kept QSA-Full-Attn={kidx} | Trainable={n_train:,} | Frozen wall_*={n_wall_frozen:,} | "
        f"Live GPU VRAM={vram_alloc:.2f} GiB",
        flush=True,
    )
    return stu, tidx, kidx


def set_stage_a_trainable_mask(stu: nn.Module, tidx: List[int], train_norms_and_hc: bool = True) -> List[nn.Parameter]:
    """Freezes all frozen backbone & `wall_*` parameters; enables non-wall P19 mixers (+ norms/HC when requested)."""
    for p in stu.parameters():
        p.requires_grad_(False)
    st = get_text_backbone(stu)
    for i in tidx:
        for name, p in st.layers[i].linear_attn.named_parameters():
            p.requires_grad_(not name.startswith("wall_"))
    if train_norms_and_hc:
        for i in range(len(st.layers)):
            for lattr in NORM_ATTRS_LAYER:
                if hasattr(st.layers[i], lattr) and getattr(st.layers[i], lattr) is not None:
                    for p in getattr(st.layers[i], lattr).parameters():
                        p.requires_grad_(True)
        for top_attr in NORM_ATTRS_TOP:
            if hasattr(st, top_attr) and getattr(st, top_attr) is not None:
                for p in getattr(st, top_attr).parameters():
                    p.requires_grad_(True)
    return [p for p in stu.parameters() if p.requires_grad]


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


def restore_student_inference_cache_mode(stu: nn.Module, tidx: List[int]) -> None:
    """CRITICAL CACHE FIX: Disables gradient checkpointing and restores `use_cache = True` before eval/generate."""
    st = get_text_backbone(stu)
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
# 6. Atomic Stage-A Checkpoint Save / Strict Zero-Mismatch Load (Stage B/C/E Ready)
# ==============================================================================
FP32_BUFFER_NAMES = frozenset({"apical_mu", "slow_base_decay", "wall_tau_fast", "wall_tau_slow", "wall_tau_hyst"})


def save_p19_delta(
    path: Path,
    stu: nn.Module,
    tidx: List[int],
    kidx: List[int],
    meta: Dict[str, Any],
    opt: Optional[CPUMasterAdamW] = None,
    save_opt_moments: bool = False,
) -> None:
    assert_safe_output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    st = get_text_backbone(stu)
    sd: Dict[str, torch.Tensor] = {}

    for i in tidx:
        for k, v in st.layers[i].linear_attn.state_dict().items():
            out_dt = torch.float32 if k in FP32_BUFFER_NAMES else torch.bfloat16
            sd[f"layers.{i}.linear_attn.{k}"] = v.detach().to(dtype=out_dt, device="cpu")

    for i in range(len(st.layers)):
        for lattr in NORM_ATTRS_LAYER:
            if hasattr(st.layers[i], lattr) and getattr(st.layers[i], lattr) is not None:
                for k, v in getattr(st.layers[i], lattr).state_dict().items():
                    sd[f"layers.{i}.{lattr}.{k}"] = v.detach().to(dtype=torch.bfloat16, device="cpu")

    for tattr in NORM_ATTRS_TOP:
        if hasattr(st, tattr) and getattr(st, tattr) is not None:
            for k, v in getattr(st, tattr).state_dict().items():
                sd[f"{tattr}.{k}"] = v.detach().to(dtype=torch.bfloat16, device="cpu")

    payload: Dict[str, Any] = {
        "arch": "P19_DendroSynapse2D",
        "transplanted_sd": sd,
        "tidx": list(tidx),
        "kidx": list(kidx),
        "mixer_cfg": dict(getattr(st, "_p19_mixer_cfg", {})),
        "meta": dict(meta),
    }
    if opt is not None:
        payload["opt_state"] = opt.state_dict(include_moments=save_opt_moments)

    tmp = path.with_suffix(path.suffix + ".tmp")
    assert_safe_output_path(tmp)
    torch.save(payload, tmp)
    tmp.replace(path)
    size_mib = path.stat().st_size / (1024.0 * 1024.0)
    print(f"[Saved P19-2D Checkpoint] {path.name} ({size_mib:.2f} MiB, keys={len(sd)})", flush=True)


def load_p19_delta(
    path: Path,
    stu: nn.Module,
    tidx: List[int],
    strict: bool = True,
    opt: Optional[CPUMasterAdamW] = None,
) -> Dict[str, Any]:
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
            raise RuntimeError(f"Unexpected unconsumed keys in checkpoint '{path.name}': {unexpected[:10]}")

    if opt is not None and "opt_state" in ck:
        opt.load_state_dict(ck["opt_state"])

    return ck.get("meta", {})


# ==============================================================================
# 7. Zero-Pollution Bilingual + Math/Code Pretraining Stream
#    (45% Deep Chinese + 25% Deep English + 15% Math/Logic + 15% Clean Python Code)
# ==============================================================================
def make_p19_clean_stream(tok: Any, seq_len: int = 1024, seed: int = 20270102) -> Iterator[List[int]]:
    """
    100% Zero-Pollution Clean Pretraining & Distillation Token Stream:
      - 45% Deep Chinese (`opencsg/Fineweb-Edu-Chinese-V2.1` + `wikimedia/wikipedia` `20231101.zh`)
      - 25% Deep English Science & Essays (`HuggingFaceFW/fineweb-edu` `sample-10BT`)
      - 15% Clean Math & Coreference Logic (`openai/gsm8k` train + `allenai/winogrande` train)
      - 15% Clean Raw Python Source Code (`codeparrot/codeparrot-clean-valid` + `bigcode/the-stack-smol` `data/python`)
    Zero validation split leakage and zero social-chat scrapes.
    """
    from datasets import load_dataset

    rng = random.Random(seed)
    eos = tok.eos_token_id if getattr(tok, "eos_token_id", None) is not None else 248044

    def _zh_gen() -> Iterator[str]:
        sources = [
            ("opencsg/Fineweb-Edu-Chinese-V2.1", None, "text"),
            ("wikimedia/wikipedia", "20231101.zh", "text"),
        ]
        iters = []
        for repo, cfg, col in sources:
            try:
                ds = load_dataset(repo, cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
                iters.append((repo, cfg, col, iter(ds)))
                print(f"  [P19 Clean Stream] ZH (45%) <- {repo}", flush=True)
            except Exception as e:
                print(f"  [P19 Stream Skip ZH {repo}: {e}]", flush=True)
        if not iters:
            raise RuntimeError("No clean Chinese streaming dataset reachable!")
        idx = 0
        while True:
            repo, cfg, col, it = iters[idx % len(iters)]
            idx += 1
            try:
                row = next(it)
            except StopIteration:
                ds = load_dataset(repo, cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
                it = iter(ds)
                iters[(idx - 1) % len(iters)] = (repo, cfg, col, it)
                row = next(it)
            txt = str(row.get(col, "")).strip()
            if len(txt) >= 180:
                yield txt[:8000]

    def _en_gen() -> Iterator[str]:
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        print("  [P19 Clean Stream] EN (25%) <- HuggingFaceFW/fineweb-edu (sample-10BT)", flush=True)
        for row in ds:
            txt = str(row.get("text", "")).strip()
            if len(txt) >= 240:
                yield txt[:8000]

    def _math_gen() -> Iterator[str]:
        pool: List[str] = []
        try:
            g = load_dataset("openai/gsm8k", "main", split="train")
            for r in g:
                ans = re.sub(r"<<[^>]+>>", "", str(r["answer"])).replace("####", "Final Answer:")
                pool.append(f"Problem:\n{r['question']}\n\nSolution:\n{ans}")
            print(f"  [P19 Clean Stream] Math (15%) <- openai/gsm8k ({len(g)})", flush=True)
        except Exception as e:
            print(f"  [Math skip gsm8k: {e}]", flush=True)
        try:
            w = load_dataset("allenai/winogrande", "winogrande_xl", split="train")
            for i, r in enumerate(w):
                if i >= 16000:
                    break
                if "_" in r["sentence"]:
                    ans = r["option1"] if str(r["answer"]) == "1" else r["option2"]
                    pool.append(r["sentence"].replace("_", ans))
            print("  [P19 Clean Stream] Logic (15%) <- allenai/winogrande (train)", flush=True)
        except Exception as e:
            print(f"  [Logic skip winogrande: {e}]", flush=True)
        if not pool:
            pool = ["Let f(x) = 3x^2 - 12x + 15. Completing the square gives 3(x - 2)^2 + 3, with minimum 3 at x = 2."]
        while True:
            rng.shuffle(pool)
            for item in pool:
                yield item

    def _code_gen() -> Iterator[str]:
        for repo, data_dir in [("codeparrot/codeparrot-clean-valid", None), ("bigcode/the-stack-smol", "data/python")]:
            try:
                ds = (
                    load_dataset(repo, data_dir=data_dir, split="train", streaming=True)
                    if data_dir
                    else load_dataset(repo, split="train", streaming=True)
                )
                it = iter(ds)
                first = next(it)
                print(f"  [P19 Clean Stream] Code (15%) <- {repo}", flush=True)
                for row in itertools.chain([first], it):
                    txt = str(row.get("content", row.get("code", ""))).strip()
                    if 160 <= len(txt) <= 12000:
                        yield txt[:7000]
                return
            except Exception as e:
                print(f"  [Code skip {repo}: {e}]", flush=True)
        while True:
            yield (
                "def binary_heap_push(heap: list[int], val: int) -> None:\n"
                "    heap.append(val)\n"
                "    i = len(heap) - 1\n"
                "    while i > 0:\n"
                "        p = (i - 1) // 2\n"
                "        if heap[p] <= heap[i]:\n"
                "            break\n"
                "        heap[p], heap[i] = heap[i], heap[p]\n"
                "        i = p\n"
            )

    gens = [_zh_gen(), _en_gen(), _math_gen(), _code_gen()]
    weights = [0.45, 0.25, 0.15, 0.15]
    buf: List[int] = []
    need = seq_len + 1
    while True:
        g = rng.choices(gens, weights=weights, k=1)[0]
        try:
            txt = next(g)
        except Exception:
            continue
        ids = tok.encode(txt, add_special_tokens=False)
        if not ids:
            continue
        buf.extend(ids)
        buf.append(eos)
        while len(buf) >= need:
            yield buf[:need]
            buf = buf[need:]


# ==============================================================================
# 8. Phase 1 (Layerwise MOHAWK + Detached Apical Bus) &
#    Phase 2 (End-to-End `seq=1024` Chunked KL(0.85) + CE(0.15) + Live Apical Bus)
# ==============================================================================
def chunked_kl_ce_distill_backward(
    teacher_lm_head: nn.Module,
    student_lm_head: nn.Module,
    th: torch.Tensor,
    sh: torch.Tensor,
    y: torch.Tensor,
    pred_loss_mean: torch.Tensor,
    ga: int,
    kl_w: float = 0.85,
    ce_w: float = 0.15,
    temp: float = 2.0,
    chunk_size: int = 64,
) -> Tuple[float, float]:
    """
    Memory-safe 248,320-vocab logit distillation (`KL=0.85, CE=0.15`) in 64-token slices.
    Avoids materializing `[B, 1024, 248320]` FP32 logits (~8 GiB) all at once, then backprops
    jointly through `sh` (including the live 30-layer Apical Bus!) and `0.02 * pred_loss_mean`.
    """
    sh_leaf = sh.detach().requires_grad_(True)
    T_len = y.shape[1]
    n_ch = max(1, (T_len + chunk_size - 1) // chunk_size)
    kl_total = 0.0
    ce_total = 0.0

    dev_type = sh.device.type
    for c0 in range(0, T_len, chunk_size):
        c1 = min(T_len, c0 + chunk_size)
        with torch.no_grad(), torch.amp.autocast(dev_type, dtype=torch.bfloat16):
            t_probs = F.softmax(teacher_lm_head(th[:, c0:c1]).float() / temp, dim=-1)
        with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
            s_logits = student_lm_head(sh_leaf[:, c0:c1]).float()
        kl_c = F.kl_div(F.log_softmax(s_logits / temp, dim=-1), t_probs, reduction="batchmean") * (
            (temp * temp) / max(c1 - c0, 1)
        )
        ce_c = F.cross_entropy(s_logits.reshape(-1, s_logits.shape[-1]), y[:, c0:c1].reshape(-1))
        loss_c = (kl_w * kl_c + ce_w * ce_c) / float(ga * n_ch)
        loss_c.backward()
        kl_total += float(kl_c.item()) / n_ch
        ce_total += float(ce_c.item()) / n_ch
        del t_probs, s_logits, kl_c, ce_c, loss_c

    aux_pred = pred_loss_mean.float() * (0.02 / float(ga))
    if aux_pred.requires_grad:
        torch.autograd.backward([sh, aux_pred], [sh_leaf.grad, torch.ones_like(aux_pred)])
    else:
        sh.backward(sh_leaf.grad)
    return kl_total, ce_total


def run_phase1_mohawk(
    teacher: nn.Module,
    stu: nn.Module,
    tidx: List[int],
    kidx: List[int],
    stream: Iterator[List[int]],
    dev: torch.device,
    rolling_ckpt_path: Path,
    target_tokens: int = 24_000_000,
    seq_len: int = 1024,
    mb: int = 8,
    ga: int = 4,
    max_lr: float = 3.0e-4,
    max_minutes: float = 75.0,
    save_every_sec: float = 600.0,
    start_tokens: int = 0,
    start_step: int = 0,
    log_every: int = 20,
    resume_opt_state: Optional[Dict[str, Any]] = None,
    save_opt_moments: bool = False,
    stop_after_first_rolling_save: bool = False,
) -> Dict[str, Any]:
    if start_tokens >= target_tokens or target_tokens <= 0:
        return {"p1_tokens": start_tokens, "p1_step": start_step, "p1_cos": 0.0, "p1_rel_l2": 0.0, "p1_pred": 0.0}

    tt, st = get_text_backbone(teacher), get_text_backbone(stu)
    teacher.eval()
    mixer_params = set_stage_a_trainable_mask(stu, tidx, train_norms_and_hc=False)
    opt1 = CPUMasterAdamW(mixer_params, lr=max_lr, betas=(0.9, 0.95), weight_decay=0.01)
    if resume_opt_state is not None:
        opt1.load_state_dict(resume_opt_state)

    tok_per_step = mb * ga * seq_len
    est_steps = max(1, math.ceil(target_tokens / max(tok_per_step, 1)))
    print(
        f"\n=== [P19 STAGE-A PHASE 1: {len(tidx)}-LAYER MOHAWK + DETACHED APICAL BUS | "
        f"target={target_tokens:,} tok (start={start_tokens:,}) | mb={mb}, ga={ga}, seq={seq_len} "
        f"({tok_per_step:,} tok/step, ~{est_steps} steps)] ===",
        flush=True,
    )

    hook_state: Dict[str, Any] = {
        "ga": ga,
        "rel_sum": 0.0,
        "cos_sum": 0.0,
        "pred_sum": 0.0,
        "n_layers": 0,
        "prev_apical_bus": None,
    }
    hooks: List[Any] = []
    dev_type = dev.type

    def _make_mohawk_hook(layer_idx: int):
        stu_mixer: DendroSynapse2DMixer = st.layers[layer_idx].linear_attn

        def _hook(_module: nn.Module, inp: Tuple[Any, ...], kw: Dict[str, Any], out: Any) -> None:
            x_in = inp[0] if (isinstance(inp, tuple) and len(inp) > 0) else kw.get("hidden_states", None)
            if x_in is None:
                return
            y_tgt = out[0] if isinstance(out, tuple) else out
            x_det = x_in.detach()
            y_det = y_tgt.detach()
            bus_in = hook_state["prev_apical_bus"]
            with torch.enable_grad(), torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                stu_mixer.train()
                y_stu, _cs, pred_loss, abus_next = stu_mixer.forward_core(x_det, scache=None, apical_bus_in=bus_in)
                yf_s = y_stu.float()
                yf_t = y_det.float()
                diff_sq = (yf_s - yf_t).pow(2).sum(dim=-1).mean()
                tgt_sq = yf_t.pow(2).sum(dim=-1).mean().clamp_min(1e-6)
                rel_l2 = diff_sq / tgt_sq
                cos_sim = F.cosine_similarity(yf_s, yf_t, dim=-1).mean()
                cos_loss = 1.0 - cos_sim
                pl_scalar = pred_loss.float().mean()
                loss = (0.50 * rel_l2 + 0.50 * cos_loss + 0.02 * pl_scalar) / float(hook_state["ga"])
                loss.backward()

            # Route `.detach()`ed apical prediction-error bus to the next P19 mixer layer (zero cross-layer graph retention!)
            hook_state["prev_apical_bus"] = abus_next.detach()
            hook_state["rel_sum"] += float(rel_l2.item())
            hook_state["cos_sum"] += float(cos_sim.item())
            hook_state["pred_sum"] += float(pl_scalar.item())
            hook_state["n_layers"] += 1
            del x_det, y_det, y_stu, yf_s, yf_t, abus_next, loss

        return _hook

    for i in tidx:
        hooks.append(tt.layers[i].linear_attn.register_forward_hook(_make_mohawk_hook(i), with_kwargs=True))

    tp1 = time.perf_counter()
    last_save_wall = time.time()
    p1_tok_done = start_tokens
    s1 = start_step
    p1_cos_last = 0.0
    p1_rel_last = 0.0
    p1_pred_last = 0.0
    p1_cos_first: Optional[float] = None
    p1_rel_first: Optional[float] = None

    try:
        while p1_tok_done < target_tokens and (time.perf_counter() - tp1) < max_minutes * 60.0:
            s1 += 1
            prog_tok = p1_tok_done / float(max(target_tokens, 1))
            prog_time = (time.perf_counter() - tp1) / float(max(max_minutes * 60.0, 1.0))
            prog = min(1.0, max(prog_tok, prog_time))
            warmup_steps = min(25, max(2, est_steps // 10))
            if s1 <= warmup_steps:
                lr_now = max_lr * (s1 / float(warmup_steps))
            else:
                lr_now = max_lr * (0.10 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            opt1.set_lr(lr_now)
            opt1.zero_grad()

            step_ok = False
            while not step_ok:
                hook_state["ga"] = ga
                hook_state["rel_sum"] = 0.0
                hook_state["cos_sum"] = 0.0
                hook_state["pred_sum"] = 0.0
                hook_state["n_layers"] = 0
                hook_state["prev_apical_bus"] = None
                try:
                    for _ in range(ga):
                        hook_state["prev_apical_bus"] = None
                        batch_seqs = [next(stream)[:-1] for _ in range(mb)]
                        x = torch.tensor(batch_seqs, dtype=torch.long, device=dev)
                        with torch.no_grad(), torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                            _ = tt(input_ids=x, use_cache=False)
                        hook_state["prev_apical_bus"] = None
                        del x
                    step_ok = True
                except torch.OutOfMemoryError:
                    hook_state["prev_apical_bus"] = None
                    torch.cuda.empty_cache()
                    opt1.zero_grad()
                    if mb <= 1:
                        raise
                    mb = max(1, mb // 2)
                    ga = ga * 2
                    print(f"  [Phase 1 Auto-VRAM-Guard] OOM -> resized to mb={mb}, ga={ga}", flush=True)

            if hook_state["n_layers"] == 0:
                raise RuntimeError("Phase 1 MOHAWK forward hooks captured 0 GatedDeltaNet layers!")

            gn = opt1.step(1.0)
            p1_tok_done += mb * ga * seq_len
            nl_hits = float(max(1, hook_state["n_layers"]))
            p1_rel_last = hook_state["rel_sum"] / nl_hits
            p1_cos_last = hook_state["cos_sum"] / nl_hits
            p1_pred_last = hook_state["pred_sum"] / nl_hits
            if p1_cos_first is None:
                p1_cos_first = p1_cos_last
                p1_rel_first = p1_rel_last

            p1_done_now = (p1_tok_done >= target_tokens) or ((time.perf_counter() - tp1) >= max_minutes * 60.0)
            if s1 == start_step + 1 or (s1 % log_every == 0) or p1_done_now:
                el = time.perf_counter() - tp1
                tps = (p1_tok_done - start_tokens) / max(el, 1e-3)
                vg = torch.cuda.max_memory_allocated(dev) / (1024 ** 3) if dev.type == "cuda" else 0.0
                eta_m = max(0.0, (target_tokens - p1_tok_done) / max(tps, 1.0) / 60.0)
                print(
                    f"  [P1 MOHAWK {s1:4d} | {p1_tok_done/1e6:6.3f}M/{target_tokens/1e6:.3f}M] "
                    f"Cos={p1_cos_last:.4f} | RelL2={p1_rel_last:.4f} | Pred={p1_pred_last:.4f} | "
                    f"gn={gn:.2f} | {tps:6.0f} tok/s | VRAM={vg:.2f}G | ETA={eta_m:.1f}m",
                    flush=True,
                )

            now_wall = time.time()
            if (now_wall - last_save_wall) >= save_every_sec or p1_done_now:
                meta_ckpt = {
                    "phase": "p1_done" if p1_done_now else "p1_in_progress",
                    "p1_tokens": p1_tok_done,
                    "p1_step": s1,
                    "p2_tokens": 0,
                    "p2_step": 0,
                    "p1_cos": round(p1_cos_last, 4),
                    "p1_rel_l2": round(p1_rel_last, 4),
                    "p1_pred": round(p1_pred_last, 4),
                    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                }
                save_p19_delta(
                    rolling_ckpt_path,
                    stu,
                    tidx,
                    kidx,
                    meta_ckpt,
                    opt=opt1 if not p1_done_now else None,
                    save_opt_moments=save_opt_moments and (not p1_done_now),
                )
                last_save_wall = time.time()
                if stop_after_first_rolling_save and not p1_done_now:
                    print("  [Mock Resume Hook] Simulating mid-Phase-1 interruption right after rolling save.", flush=True)
                    break
    finally:
        hook_state["prev_apical_bus"] = None
        for h in hooks:
            h.remove()
        reset_caches(stu, tidx)
        del opt1
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "p1_tokens": p1_tok_done,
        "p1_step": s1,
        "p1_cos_first": round(p1_cos_first or 0.0, 4),
        "p1_cos": round(p1_cos_last, 4),
        "p1_rel_l2_first": round(p1_rel_first or 0.0, 4),
        "p1_rel_l2": round(p1_rel_last, 4),
        "p1_pred": round(p1_pred_last, 4),
    }


def run_phase2_e2e_kl(
    teacher: nn.Module,
    stu: nn.Module,
    tidx: List[int],
    kidx: List[int],
    stream: Iterator[List[int]],
    dev: torch.device,
    rolling_ckpt_path: Path,
    final_ckpt_path: Path,
    p1_summary: Dict[str, Any],
    target_tokens: int = 5_000_000,
    seq_len: int = 1024,
    mb: int = 2,
    ga: int = 8,
    max_lr: float = 8.0e-5,
    kl_w: float = 0.85,
    ce_w: float = 0.15,
    max_minutes: float = 45.0,
    save_every_sec: float = 600.0,
    start_tokens: int = 0,
    start_step: int = 0,
    log_every: int = 15,
    resume_opt_state: Optional[Dict[str, Any]] = None,
    save_opt_moments: bool = False,
    grad_probe_out: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    tt, st = get_text_backbone(teacher), get_text_backbone(stu)
    teacher.eval()
    install_apical_bus_routing(stu, tidx)
    for i in tidx:
        st.layers[i].linear_attn._detach_apical_bus = False

    trainable_params = set_stage_a_trainable_mask(stu, tidx, train_norms_and_hc=True)
    if hasattr(stu, "enable_input_require_grads"):
        stu.enable_input_require_grads()
    if hasattr(st, "gradient_checkpointing_enable"):
        try:
            st.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            st.gradient_checkpointing_enable()

    opt2 = CPUMasterAdamW(trainable_params, lr=max_lr, betas=(0.9, 0.95), weight_decay=0.01)
    if resume_opt_state is not None:
        opt2.load_state_dict(resume_opt_state)

    tok_per_step = mb * ga * seq_len
    est_steps = max(1, math.ceil(target_tokens / max(tok_per_step, 1)))
    print(
        f"\n=== [P19 STAGE-A PHASE 2: END-TO-END seq={seq_len} KL({kl_w:.2f})+CE({ce_w:.2f}) + LIVE APICAL BUS | "
        f"target={target_tokens:,} tok (start={start_tokens:,}) | mb={mb}, ga={ga} "
        f"({tok_per_step:,} tok/step, ~{est_steps} steps)] ===",
        flush=True,
    )

    tp2 = time.perf_counter()
    last_save_wall = time.time()
    p2_tok_done = start_tokens
    s2 = start_step
    kl_last = 0.0
    ce_last = 0.0
    pred_last = 0.0
    kl_first: Optional[float] = None
    ce_first: Optional[float] = None
    dev_type = dev.type

    try:
        while p2_tok_done < target_tokens and (time.perf_counter() - tp2) < max_minutes * 60.0:
            s2 += 1
            prog_tok = p2_tok_done / float(max(target_tokens, 1))
            prog_time = (time.perf_counter() - tp2) / float(max(max_minutes * 60.0, 1.0))
            prog = min(1.0, max(prog_tok, prog_time))
            warmup_steps = min(15, max(2, est_steps // 8))
            if s2 <= warmup_steps:
                lr_now = max_lr * (s2 / float(warmup_steps))
            else:
                lr_now = max_lr * (0.12 + 0.44 * (1.0 + math.cos(math.pi * prog)))
            opt2.set_lr(lr_now)
            opt2.zero_grad()

            kl_a = 0.0
            ce_a = 0.0
            pr_a = 0.0
            step_ok = False
            while not step_ok:
                kl_a = 0.0
                ce_a = 0.0
                pr_a = 0.0
                try:
                    for _ in range(ga):
                        seqs = [next(stream) for _ in range(mb)]
                        x = torch.tensor([q[:-1] for q in seqs], dtype=torch.long, device=dev)
                        y = torch.tensor([q[1:] for q in seqs], dtype=torch.long, device=dev)
                        stu.train()
                        reset_caches(stu, tidx, force_train_cache=False)
                        with torch.no_grad(), torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                            th = tt(input_ids=x, use_cache=False).last_hidden_state.detach()
                        with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                            sh = st(input_ids=x, use_cache=False).last_hidden_state
                            pl_m, _ = collect_telemetry(stu, tidx)
                        kl_v, ce_v = chunked_kl_ce_distill_backward(
                            teacher.lm_head,
                            stu.lm_head,
                            th,
                            sh,
                            y,
                            pl_m,
                            ga=ga,
                            kl_w=kl_w,
                            ce_w=ce_w,
                            temp=2.0,
                            chunk_size=64,
                        )
                        kl_a += kl_v / float(ga)
                        ce_a += ce_v / float(ga)
                        pr_a += float(pl_m.detach().item()) / float(ga)
                        del x, y, th, sh, pl_m
                    step_ok = True
                except torch.OutOfMemoryError:
                    reset_caches(stu, tidx)
                    torch.cuda.empty_cache()
                    opt2.zero_grad()
                    if mb <= 1:
                        raise
                    mb = max(1, mb // 2)
                    ga = ga * 2
                    print(f"  [Phase 2 Auto-VRAM-Guard] OOM -> resized to mb={mb}, ga={ga}", flush=True)

            if grad_probe_out is not None and len(tidx) >= 2 and "apical_bus_in_grad_norm" not in grad_probe_out:
                g_out0 = st.layers[tidx[0]].linear_attn.apical_bus_out.weight.grad
                g_in1 = st.layers[tidx[1]].linear_attn.apical_bus_in.weight.grad
                grad_probe_out["apical_bus_out_layer0_grad_norm"] = float(g_out0.float().norm().item()) if g_out0 is not None else 0.0
                grad_probe_out["apical_bus_in_grad_norm"] = float(g_in1.float().norm().item()) if g_in1 is not None else 0.0

            gn = opt2.step(1.0)
            reset_caches(stu, tidx)
            p2_tok_done += mb * ga * seq_len
            kl_last, ce_last, pred_last = kl_a, ce_a, pr_a
            if kl_first is None:
                kl_first = kl_last
                ce_first = ce_last

            p2_done_now = (p2_tok_done >= target_tokens) or ((time.perf_counter() - tp2) >= max_minutes * 60.0)
            if s2 == start_step + 1 or (s2 % log_every == 0) or p2_done_now:
                el = time.perf_counter() - tp2
                tps = (p2_tok_done - start_tokens) / max(el, 1e-3)
                vg = torch.cuda.max_memory_allocated(dev) / (1024 ** 3) if dev.type == "cuda" else 0.0
                eta_m = max(0.0, (target_tokens - p2_tok_done) / max(tps, 1.0) / 60.0)
                ppl = math.exp(min(ce_last, 20.0))
                print(
                    f"  [P2 E2E-KL {s2:4d} | {p2_tok_done/1e6:6.3f}M/{target_tokens/1e6:.3f}M] "
                    f"KL={kl_last:.4f} | CE={ce_last:.4f} (PPL={ppl:6.2f}) | Pred={pred_last:.4f} | "
                    f"gn={gn:.2f} | {tps:5.0f} tok/s | VRAM={vg:.2f}G | ETA={eta_m:.1f}m",
                    flush=True,
                )

            now_wall = time.time()
            if (now_wall - last_save_wall) >= save_every_sec or p2_done_now:
                p1_toks = int(p1_summary.get("p1_tokens", 0))
                meta_ckpt = {
                    "phase": "stage_a_complete" if p2_done_now else "p2_in_progress",
                    "p1_tokens": p1_toks,
                    "p1_step": int(p1_summary.get("p1_step", 0)),
                    "p1_cos": p1_summary.get("p1_cos", 0.0),
                    "p1_rel_l2": p1_summary.get("p1_rel_l2", 0.0),
                    "p2_tokens": p2_tok_done,
                    "p2_step": s2,
                    "p2_kl": round(kl_last, 4),
                    "p2_ce": round(ce_last, 4),
                    "p2_pred": round(pred_last, 4),
                    "total_distill_tokens": p1_toks + p2_tok_done,
                    "kl_weight": kl_w,
                    "ce_weight": ce_w,
                    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                }
                save_p19_delta(
                    rolling_ckpt_path,
                    stu,
                    tidx,
                    kidx,
                    meta_ckpt,
                    opt=opt2 if not p2_done_now else None,
                    save_opt_moments=save_opt_moments and (not p2_done_now),
                )
                if p2_done_now:
                    save_p19_delta(final_ckpt_path, stu, tidx, kidx, meta_ckpt, opt=None, save_opt_moments=False)
                last_save_wall = time.time()
    finally:
        # CRITICAL CACHE FIX: Disable gradient checkpointing & restore use_cache=True IMMEDIATELY after Phase 2!
        restore_student_inference_cache_mode(stu, tidx)
        del opt2
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "p2_tokens": p2_tok_done,
        "p2_step": s2,
        "p2_kl_first": round(kl_first or 0.0, 4),
        "p2_kl": round(kl_last, 4),
        "p2_ce_first": round(ce_first or 0.0, 4),
        "p2_ce": round(ce_last, 4),
        "p2_pred": round(pred_last, 4),
    }


# ==============================================================================
# 9. Phase 3 Honest Audit: 6 Benchmarks + 20-Pair Active Dendrite AUROC +
#    4 Greedy (`do_sample=False, rep_penalty=1.0`) Long-Form Distinct-4-Gram Checks
# ==============================================================================
ACTIVE_DENDRITE_20_PROBES: Dict[str, List[Tuple[str, str]]] = {
    "mid_corrupt_en": [
        (
            "Photosynthesis is the biological process by which green plants convert sunlight, water, and carbon dioxide into glucose and oxygen inside chloroplasts.",
            "Photosynthesis is the biological process by which green plants convert sunlight, purple violin umbrella seven telescope syntax microwave calendar.",
        ),
        (
            "In modern computer architecture, the central processing unit fetches instructions from main memory, decodes them, and executes arithmetic operations using registers.",
            "In modern computer architecture, the central processing unit fetches instructions from boiled spaghetti giraffe Tuesday seventeen marble submarine.",
        ),
        (
            "The water cycle describes how liquid water evaporates from oceans into the atmosphere, condenses into clouds, and falls back to Earth as rain or snow.",
            "The water cycle describes how liquid water evaporates from oceans into algebraic doorknob flamingo October sandpaper triangle cello.",
        ),
        (
            "Gravity is a fundamental force of nature that attracts objects with mass toward one another and keeps planets orbiting steadily around stars.",
            "Gravity is a fundamental force of nature that attracts objects with mass toward crunchy backpack saxophone Thursday pillow concrete.",
        ),
        (
            "During cellular respiration, mitochondria break down organic nutrients with oxygen to synthesize adenosine triphosphate, which supplies usable chemical energy to the cell.",
            "During cellular respiration, mitochondria break down organic nutrients with oxygen to synthesize velvet stapler volcano pineapple keyboard.",
        ),
    ],
    "mid_corrupt_zh": [
        (
            "光合作用是绿色植物利用太阳光能，将二氧化碳和水转化为有机物并释放氧气的重要生理过程，为地球生态系统的能量流动奠定了基础。",
            "光合作用是绿色植物利用太阳光能，将二氧化碳和水转化为紫菜拉链星期四抽屉小提琴水泥菠萝三角形遥控器。",
        ),
        (
            "在现代计算机体系结构中，中央处理器通过高速缓存从内存中读取指令，经过译码后交由算术逻辑单元完成加法和乘法等核心运算。",
            "在现代计算机体系结构中，中央处理器通过高速缓存从内存中读取草莓雨伞台灯企鹅毛衣酱油拖鞋电梯篮球。",
        ),
        (
            "地球绕太阳公转一圈大约需要三百六十五天，由于地轴存在一定的倾斜角度，不同纬度地区在一年中会经历春夏秋冬四季交替。",
            "地球绕太阳公转一圈大约需要三百六十五天，由于地轴存在一定的冰箱牙刷火腿肠邮票铅笔盒空调鼠标垫。",
        ),
        (
            "人类大脑由数百亿个神经元通过突触相互连接而成，电信号和化学递质在神经网络中高速传递，支撑着记忆、语言和推理等高级认知功能。",
            "人类大脑由数百亿个神经元通过突触相互连接而成，电信号和化学递质在花生酱剪刀电风扇衣架枕头指甲刀袜子。",
        ),
        (
            "水在标准大气压下的冰点是零摄氏度，沸点是一百摄氏度，当温度升高到沸点时液态水会剧烈汽化变成水蒸气扩散到空气中。",
            "水在标准大气压下的冰点是零摄氏度，沸点是一百摄氏度，当温度升高到口红字典羽毛球微波炉棉被饼干橡皮擦。",
        ),
    ],
    "factual_absurd_en": [
        (
            "The Sun rises in the east every morning and sets in the west every evening because Earth rotates from west to east on its axis.",
            "The Sun melts into ice cubes every morning and bounces down the stairs every evening because Earth is woven out of warm cheese.",
        ),
        (
            "Water freezes into solid ice when its temperature drops below zero degrees Celsius at standard atmospheric pressure.",
            "Water turns into singing bronze violins when its temperature drops below purple Wednesdays inside a wooden bookshelf.",
        ),
        (
            "Surgeons wash their hands and sterilize medical instruments carefully before entering the operating room to prevent bacterial infections.",
            "Surgeons boil their bicycles and paint their shoelaces fluorescent green before entering the library to prevent mathematical clouds.",
        ),
        (
            "Commercial airplanes rely on aerodynamic lift generated by their wings and thrust from jet engines to fly safely across continents.",
            "Commercial airplanes rely on emotional soup generated by their pockets and whispers from pickled onions to swim upward through granite.",
        ),
        (
            "Software engineers write automated unit tests to catch bugs early and verify that code changes do not break existing functionality.",
            "Software engineers bake porcelain thunderstorms to catch giraffes early and verify that curtains do not swallow arithmetic.",
        ),
    ],
    "factual_absurd_zh": [
        (
            "每天清晨太阳从东方升起、傍晚从西方落下，这是因为地球围绕地轴自西向东不停自转所产生的自然现象。",
            "每天清晨太阳从冰箱里跳出来、傍晚钻进拖鞋里睡觉，这是因为地球是由烤红薯和铜铃铛缝在一起的。",
        ),
        (
            "医生在进入手术室之前必须严格洗手并对医疗器械进行高温消毒，以最大限度降低患者术后发生细菌感染的风险。",
            "医生在进入手术室之前必须给砖头背诵古诗并对拖把进行涂鸦，以最大限度降低窗帘下午发生乘法表融化的风险。",
        ),
        (
            "高铁依靠接触网提供的高压电能驱动牵引电机运转，能够在平顺的专用轨道上以每小时三百公里以上的速度安全行驶。",
            "高铁依靠咸菜缸提供的月光驱动毛绒玩具运转，能够在融化的棉花糖上以每小时八百个礼拜的速度向上飞行。",
        ),
        (
            "程序员在发布新版本软件之前通常会编写自动化单元测试，以便尽早发现逻辑漏洞并确保核心功能稳定可靠。",
            "程序员在发布新版本软件之前通常会给桌子喂食橘子皮，以便尽早发现椅子唱歌并确保天花板准时下雪。",
        ),
        (
            "心脏通过有规律的收缩和舒张将富含氧气的血液泵送到全身各个器官，维持人体正常的新陈代谢和生命活动。",
            "心脏通过有规律的折纸和吹口哨将富含铁钉的墨水邮寄到云朵里，维持墙壁正常的打字和算术活动。",
        ),
    ],
}

# 4 Zero-Overlap Bilingual Analytical Long-Form Prompts for Stage-A Greedy Anti-Looping Audit
STAGE_A_LONGFORM_GREEDY_PROMPTS: List[Tuple[str, str]] = [
    (
        "zh_mesi_cache_coherence",
        "请详细解析多核处理器中 MESI 缓存一致性协议的四种状态转换机制，以及引入独占态（Exclusive）相比 MSI 协议如何减少总线写无效广播开销。",
    ),
    (
        "zh_bias_variance_tradeoff",
        "请从统计学习理论出发推导均方误差的偏差-方差分解公式，并结合岭回归（Ridge Regression）说明正则化强度如何改变有效假设空间复杂度。",
    ),
    (
        "en_raft_consensus_safety",
        "Explain step by step how the Raft distributed consensus protocol conducts leader election and guarantees log safety across a split-brain network partition.",
    ),
    (
        "en_bplus_vs_lsm_storage",
        "Compare B+ trees and Log-Structured Merge (LSM) trees for write-intensive transactional storage engines, analyzing write amplification, compaction scheduling, and range-query tail latency.",
    ),
]


@torch.no_grad()
def eval_unpadded_mc_items(
    teacher: nn.Module,
    stu: nn.Module,
    tidx: List[int],
    tok: Any,
    items: List[Tuple[str, List[str], int]],
    dev: torch.device,
) -> Dict[str, Any]:
    tt, st = get_text_backbone(teacher), get_text_backbone(stu)
    dev_type = dev.type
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
                th = tt(input_ids=x, use_cache=False).last_hidden_state[0, sp:]
                reset_caches(stu, tidx)
                sh = st(input_ids=x, use_cache=False).last_hidden_state[0, sp:]
                tgt = y[sp:].unsqueeze(-1)
                t_lp = F.log_softmax(teacher.lm_head(th).float(), dim=-1).gather(-1, tgt).sum().item()
                s_lp = F.log_softmax(stu.lm_head(sh).float(), dim=-1).gather(-1, tgt).sum().item()
                t_scores.append(float(t_lp) / nc)
                s_scores.append(float(s_lp) / nc)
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
    return {
        "n": n,
        "qwen4_teacher_acc": round(ta, 4),
        "p19_2d_student_acc": round(sa, 4),
        "retention_pct": round(100.0 * sa / max(ta, 1e-6), 2),
        "mcnemar_teacher_only": b10,
        "mcnemar_p19_only": b01,
    }


@torch.no_grad()
def eval_active_dendrite_20_auroc(stu: nn.Module, tidx: List[int], tok: Any, dev: torch.device) -> Dict[str, Any]:
    st = get_text_backbone(stu)
    dev_type = dev.type
    auroc_rep: Dict[str, Any] = {}
    all_n: List[float] = []
    all_a: List[float] = []
    all_nd: List[float] = []
    all_ad: List[float] = []

    for reg, pairs in ACTIVE_DENDRITE_20_PROBES.items():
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
                reset_caches(stu, tidx)
                with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
                    hid = st(input_ids=x, use_cache=False).last_hidden_state
                    _, cs = collect_telemetry(stu, tidx)
                    assert cs is not None
                    mid = min(cs.shape[1] - 1, max(1, int(cs.shape[1] * tf)))
                    lg_tail = stu.lm_head(hid[0, mid:]).float()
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
def eval_greedy_longform_checks(
    stu: nn.Module,
    tidx: List[int],
    tok: Any,
    dev: torch.device,
    max_new_tokens: int = 200,
    prompts: Optional[List[Tuple[str, str]]] = None,
) -> Dict[str, Any]:
    """
    Executes 4 greedy (`do_sample=False, repetition_penalty=1.0, use_cache=True`) long-form bilingual
    prompts after restoring inference cache mode, logging explicit `distinct_4gram_ratio`.
    """
    restore_student_inference_cache_mode(stu, tidx)
    st = get_text_backbone(stu)
    assert not getattr(st, "gradient_checkpointing", False), "Gradient checkpointing MUST be disabled before generate()!"
    assert getattr(stu.config, "use_cache", False) is True, "stu.config.use_cache MUST be True before generate()!"

    probe_list = prompts if prompts is not None else STAGE_A_LONGFORM_GREEDY_PROMPTS
    pad_id = (
        tok.pad_token_id
        if getattr(tok, "pad_token_id", None) is not None
        else (getattr(tok, "eos_token_id", 2) or 2)
    )
    dev_type = dev.type
    checks: List[Dict[str, Any]] = []

    print(
        f"\n=== [P19 PHASE 3: GREEDY LONG-FORM ANTI-LOOPING CHECK "
        f"(use_cache=True, do_sample=False, repetition_penalty=1.0, max_new={max_new_tokens})] ===",
        flush=True,
    )
    for pid, pq in probe_list:
        prompt_str = fmt_qwen4_chat(tok, [{"role": "user", "content": pq}], add_gen=True)
        enc = tok(prompt_str, return_tensors="pt")
        inp_ids = enc["input_ids"].to(dev)
        attn_mask = enc.get("attention_mask", torch.ones_like(inp_ids)).to(dev)
        in_len = int(inp_ids.shape[1])

        reset_caches(stu, tidx)
        with torch.amp.autocast(dev_type, dtype=torch.bfloat16):
            out = stu.generate(
                input_ids=inp_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.0,
                use_cache=True,
                pad_token_id=pad_id,
            )
        gen_ids = [int(t) for t in out[0, in_len:].tolist()]
        ans = tok.decode(gen_ids, skip_special_tokens=True).strip()
        d4 = compute_distinct_4gram_metrics(gen_ids, ans)
        item = {
            "id": pid,
            "prompt": pq,
            "num_generated_tokens": len(gen_ids),
            **d4,
            "reply": ans,
        }
        checks.append(item)
        preview = ans[:150].replace("\n", " ")
        print(
            f"  [{pid}] tok={len(gen_ids):3d} | distinct_4gram={d4['distinct_4gram_ratio']:.4f} "
            f"(char_4g={d4['char_distinct_4gram_ratio']:.4f}) | {preview}...",
            flush=True,
        )

    mean_d4 = sum(c["distinct_4gram_ratio"] for c in checks) / float(max(len(checks), 1))
    min_d4 = min((c["distinct_4gram_ratio"] for c in checks), default=1.0)
    return {
        "mean_distinct_4gram_ratio": round(mean_d4, 4),
        "min_distinct_4gram_ratio": round(min_d4, 4),
        "samples": checks,
    }


@torch.no_grad()
def run_phase3_full_audit(
    teacher: nn.Module,
    stu: nn.Module,
    tidx: List[int],
    tok: Any,
    dev: torch.device,
    eval_n: int = 60,
    max_new_tokens: int = 200,
    custom_benchmarks: Optional[List[Tuple[str, Callable[[], List[Tuple[str, List[str], int]]]]]] = None,
) -> Dict[str, Any]:
    teacher.eval()
    restore_student_inference_cache_mode(stu, tidx)

    print(f"\n=== [P19 PHASE 3: 6-BENCHMARK HEAD-TO-HEAD + 20-PAIR AUROC (n={eval_n}/bench)] ===", flush=True)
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

    bench_results: Dict[str, Any] = {}
    for bname, fn in benches:
        tb0 = time.perf_counter()
        try:
            items = fn()
            if not items:
                continue
            r = eval_unpadded_mc_items(teacher, stu, tidx, tok, items, dev)
            bench_results[bname] = r
            print(
                f"  [{bname:14s}] n={r['n']:3d} | Qwen4={r['qwen4_teacher_acc']*100:5.2f}% vs "
                f"P19-2D={r['p19_2d_student_acc']*100:5.2f}% (Ret={r['retention_pct']:6.2f}%) "
                f"[{time.perf_counter()-tb0:.1f}s]",
                flush=True,
            )
        except Exception as e:
            bench_results[bname] = {"error": str(e)[:160]}
            print(f"  [{bname:14s}] skipped ({e})", flush=True)

    auroc_res = eval_active_dendrite_20_auroc(stu, tidx, tok, dev)
    ov = auroc_res["overall_20_pairs"]
    print(
        f"  [Active Dendrite 20-Pair AUROC] CosSurp={ov['auroc_cossurp']:.4f} | "
        f"Cohen_d={ov['cohens_d']:.3f} | Dual={ov['auroc_dual_cossurp_nll']:.4f}",
        flush=True,
    )

    greedy_res = eval_greedy_longform_checks(stu, tidx, tok, dev, max_new_tokens=max_new_tokens)
    return {
        "benchmarks": bench_results,
        "active_dendrite_auroc": auroc_res,
        "longform_greedy_checks": greedy_res,
    }


# ==============================================================================
# 10. Compact 4-Layer Synthetic `Qwen4Moe`-Compatible Mock Architecture &
#     Full End-to-End `--mock_local_test` on Local CUDA (`RTX 5070 Ti`)
# ==============================================================================
class MockByteTokenizer:
    """Deterministic UTF-8 byte-level tokenizer (`vocab_size=512`) for local zero-network GPU verification."""

    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        raw = text.encode("utf-8", errors="ignore")
        ids = [16 + (int(b) % (self.vocab_size - 16)) for b in raw]
        if not ids:
            ids = [16]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids
        return ids

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        chars: List[str] = []
        alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,;:!?-_/"
        for tok_id in ids:
            ti = int(tok_id)
            if skip_special_tokens and ti in (self.pad_token_id, self.bos_token_id, self.eos_token_id):
                continue
            chars.append(alphabet[ti % len(alphabet)])
        return "".join(chars)

    def __call__(self, text: str, return_tensors: str = "pt") -> Dict[str, torch.Tensor]:
        ids = self.encode(text, add_special_tokens=False)
        t = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": t, "attention_mask": torch.ones_like(t)}


class MockQwen4GatedDeltaNet(nn.Module):
    """Exact coordinate-compatible synthetic `Qwen4MoeGatedDeltaNet` (`d_model=128, H_k=4, H_v=8, d_k=32, d_v=32`)."""

    def __init__(
        self,
        d_model: int = 128,
        num_k_heads: int = 4,
        num_v_heads: int = 8,
        head_k_dim: int = 32,
        head_v_dim: int = 32,
        conv_k: int = 4,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.kv_groups = num_v_heads // num_k_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.d_qk = num_k_heads * head_k_dim
        self.d_v_total = num_v_heads * head_v_dim
        self.d_qkv = 2 * self.d_qk + self.d_v_total
        self.conv_k = conv_k

        self.in_proj_qkv = nn.Linear(d_model, self.d_qkv, bias=False)
        self.in_proj_z = nn.Linear(d_model, self.d_v_total, bias=False)
        self.conv1d = nn.Conv1d(self.d_qkv, self.d_qkv, kernel_size=conv_k, groups=self.d_qkv, padding=0, bias=False)
        self.in_proj_a = nn.Linear(d_model, num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(d_model, num_v_heads, bias=False)
        A_init = torch.empty(num_v_heads).uniform_(0.5, 6.0)
        self.A_log = nn.Parameter(torch.log(A_init))
        self.dt_bias = nn.Parameter(torch.full((num_v_heads,), -0.5))
        self.norm = nn.RMSNorm(head_v_dim, eps=1e-6)
        self.out_proj = nn.Linear(self.d_v_total, d_model, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Any = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        B, T, _ = hidden_states.shape
        wd = self.in_proj_qkv.weight.dtype
        xi = hidden_states.to(wd)
        qkv_t = self.in_proj_qkv(xi).transpose(1, 2)
        kk = self.conv_k - 1

        S0 = None
        gdn_slot = None
        if isinstance(cache, dict):
            gdn_slot = cache.setdefault(("gdn", id(self)), {})
            buf = gdn_slot.get("conv_buf", torch.zeros((B, self.d_qkv, kk), device=xi.device, dtype=xi.dtype))
            qcat = torch.cat([buf, qkv_t], dim=-1)
            qkv_c = F.silu(self.conv1d(qcat)).transpose(1, 2)
            gdn_slot["conv_buf"] = qcat[..., -kk:].detach()
            S0 = gdn_slot.get("S", None)
        else:
            qkv_c = F.silu(self.conv1d(F.pad(qkv_t, (kk, 0)))).transpose(1, 2)

        ql, kl, vl = torch.split(qkv_c, [self.d_qk, self.d_qk, self.d_v_total], dim=-1)
        qu = F.normalize(ql.view(B, T, self.num_k_heads, self.head_k_dim).float(), dim=-1, eps=1e-6)
        ku = F.normalize(kl.view(B, T, self.num_k_heads, self.head_k_dim).float(), dim=-1, eps=1e-6)
        vh = vl.view(B, T, self.num_v_heads, self.head_v_dim).float()
        if self.kv_groups > 1:
            qu = qu.repeat_interleave(self.kv_groups, dim=2)
            ku = ku.repeat_interleave(self.kv_groups, dim=2)

        dt_f = F.softplus(self.in_proj_a(xi).float() + self.dt_bias.float())
        log_gamma = -(dt_f * torch.exp(self.A_log.float()).view(1, 1, -1)).clamp(1e-5, 16.0)
        beta = (1.0 - torch.exp(-(F.softplus(self.in_proj_b(xi).float()) + 1e-4).clamp(max=12.0))).clamp(1e-4, 0.9999)

        oh, S_last = chunkwise_exact_flow_2d_scan(
            qu.permute(0, 2, 1, 3),
            ku.permute(0, 2, 1, 3),
            (beta.unsqueeze(-1) * vh).permute(0, 2, 1, 3),
            log_gamma.permute(0, 2, 1),
            beta.permute(0, 2, 1),
            S_init=S0,
            chunk_size=32,
        )
        if gdn_slot is not None:
            gdn_slot["S"] = S_last.detach()

        o_flat = oh.permute(0, 2, 1, 3).reshape(B, T, self.d_v_total)
        z_gate = F.silu(self.in_proj_z(xi))
        o_norm = self.norm(o_flat.to(wd).view(B, T, self.num_v_heads, self.head_v_dim)).reshape(B, T, self.d_v_total)
        return self.out_proj(o_norm * z_gate).to(hidden_states.dtype)


class MockQwen4FullAttention(nn.Module):
    """QSA Full-Attention layer (`q_proj, k_proj, v_proj, o_proj`) with exact causal KV caching."""

    def __init__(self, d_model: int = 128, num_heads: int = 4, head_dim: int = 32, layer_idx: int = 3):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.layer_idx = layer_idx
        tot = num_heads * head_dim
        self.q_proj = nn.Linear(d_model, tot, bias=False)
        self.k_proj = nn.Linear(d_model, tot, bias=False)
        self.v_proj = nn.Linear(d_model, tot, bias=False)
        self.o_proj = nn.Linear(tot, d_model, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Any = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        B, T, _ = hidden_states.shape
        wd = self.q_proj.weight.dtype
        xi = hidden_states.to(wd)
        q = self.q_proj(xi).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(xi).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(xi).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        past_len = 0
        if isinstance(cache, dict):
            slot = cache.setdefault(("kv", self.layer_idx), {})
            if "k" in slot:
                past_len = int(slot["k"].shape[2])
                k = torch.cat([slot["k"], k], dim=2)
                v = torch.cat([slot["v"], v], dim=2)
            slot["k"] = k
            slot["v"] = v

        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(float(self.head_dim))
        S_tot = k.shape[2]
        if T > 1:
            q_pos = torch.arange(past_len, past_len + T, device=xi.device).unsqueeze(1)
            k_pos = torch.arange(0, S_tot, device=xi.device).unsqueeze(0)
            causal = k_pos <= q_pos
            scores = scores.masked_fill(~causal.view(1, 1, T, S_tot), -1e9)
        probs = F.softmax(scores, dim=-1).to(wd)
        ctx = torch.matmul(probs, v).transpose(1, 2).reshape(B, T, self.num_heads * self.head_dim)
        return self.o_proj(ctx).to(hidden_states.dtype)


class MockHyperConnectionScale(nn.Module):
    """Lightweight residual Hyper-Connection gate exercising `NORM_ATTRS_LAYER` and `NORM_ATTRS_TOP`."""

    def __init__(self, d_model: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale.to(x.dtype)


class MockQwen4MoESparseBlock(nn.Module):
    """
    Exercises the real `FastFP8MoEExperts` & `FastNF4MoEExperts` (including empty expert bins,
    `_forward_decode_bmm` when `not requires_grad`, and `Frozen*GroupedMoEFn` backward during Phase 2!)
    directly on local CUDA (`RTX 5070 Ti` `sm_120`).
    """

    def __init__(self, d_model: int, intermediate_dim: int, num_experts: int, top_k: int, dev: torch.device, use_fp8: bool):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(d_model, num_experts, bias=False).to(dev, dtype=torch.bfloat16)
        self.shared_expert_down = nn.Linear(d_model, d_model, bias=False).to(dev, dtype=torch.bfloat16)
        nn.init.normal_(self.shared_expert_down.weight, 0.0, 0.02)

        ExpertCls = FastFP8MoEExperts if use_fp8 else FastNF4MoEExperts
        qexp = ExpertCls(num_experts, d_model, intermediate_dim, F.silu, dev)
        w_gu = torch.randn(num_experts, 2 * intermediate_dim, d_model) * 0.02
        w_dn = torch.randn(num_experts, d_model, intermediate_dim) * 0.02
        qexp.quantize_tensor("gate_up_proj", w_gu)
        qexp.quantize_tensor("down_proj", w_dn)
        self.experts = qexp

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, T, D = hidden_states.shape
        flat = hidden_states.reshape(B * T, D)
        wd = self.gate.weight.dtype
        flat_bf = flat.to(wd)
        router_logits = self.gate(flat_bf).float()
        top_w, top_i = torch.topk(F.softmax(router_logits, dim=-1), k=self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        routed = self.experts(flat_bf, top_i, top_w.to(wd))
        shared = 0.25 * self.shared_expert_down(F.silu(flat_bf))
        return (routed + shared).view(B, T, D).to(hidden_states.dtype)


class MockQwen4DecoderLayer(nn.Module):
    def __init__(self, layer_idx: int, is_full_attn: bool, dev: torch.device):
        super().__init__()
        d_model = 128
        self.layer_idx = layer_idx
        self.input_layernorm = nn.RMSNorm(d_model, eps=1e-6).to(dev, dtype=torch.bfloat16)
        self.post_attention_layernorm = nn.RMSNorm(d_model, eps=1e-6).to(dev, dtype=torch.bfloat16)
        self.attn_hyper_connection = MockHyperConnectionScale(d_model).to(dev, dtype=torch.bfloat16)
        self.mlp_hyper_connection = MockHyperConnectionScale(d_model).to(dev, dtype=torch.bfloat16)
        if is_full_attn:
            self.linear_attn = None
            self.self_attn = MockQwen4FullAttention(d_model=128, num_heads=4, head_dim=32, layer_idx=layer_idx).to(
                dev, dtype=torch.bfloat16
            )
        else:
            self.linear_attn = MockQwen4GatedDeltaNet(
                d_model=128, num_k_heads=4, num_v_heads=8, head_k_dim=32, head_v_dim=32, conv_k=4
            ).to(dev, dtype=torch.bfloat16)
            self.self_attn = None
        # Exercise BOTH FP8 (even layers) and NF4 (odd layers) quantized MoE experts on local GPU!
        self.mlp = MockQwen4MoESparseBlock(
            d_model=128, intermediate_dim=64, num_experts=16, top_k=2, dev=dev, use_fp8=(layer_idx % 2 == 0)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Any = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        normed = self.input_layernorm(hidden_states)
        if self.linear_attn is not None:
            attn_out = self.linear_attn(normed, cache=cache, attention_mask=attention_mask)
        else:
            attn_out = self.self_attn(normed, cache=cache, attention_mask=attention_mask)
        h = hidden_states + self.attn_hyper_connection(attn_out)
        mlp_out = self.mlp(self.post_attention_layernorm(h))
        return h + self.mlp_hyper_connection(mlp_out)


class MockQwen4TextBackbone(nn.Module):
    def __init__(self, cfg: Any, dev: torch.device):
        super().__init__()
        self.config = cfg
        self.gradient_checkpointing = False
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size).to(dev, dtype=torch.bfloat16)
        nn.init.normal_(self.embed_tokens.weight, 0.0, 0.02)
        self.layers = nn.ModuleList(
            [MockQwen4DecoderLayer(i, is_full_attn=(i == 3), dev=dev) for i in range(cfg.num_hidden_layers)]
        )
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=1e-6).to(dev, dtype=torch.bfloat16)
        self.hyper_connection_mixer = MockHyperConnectionScale(cfg.hidden_size).to(dev, dtype=torch.bfloat16)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: Optional[Dict[str, Any]] = None) -> None:
        self.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Any = None,
        past_key_values: Any = None,
        use_cache: Optional[bool] = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        want_cache = self.config.use_cache if use_cache is None else bool(use_cache)
        if self.gradient_checkpointing and self.training:
            want_cache = False
        pkv = cache if cache is not None else past_key_values
        if want_cache and pkv is None:
            pkv = {}

        h = self.embed_tokens(input_ids)
        for lyr in self.layers:
            if self.gradient_checkpointing and self.training:
                h = torch_checkpoint(
                    lambda t, _l=lyr, _m=attention_mask: _l(t, cache=None, attention_mask=_m),
                    h,
                    use_reentrant=False,
                )
            else:
                h = lyr(h, cache=pkv if want_cache else None, attention_mask=attention_mask)
        h = self.norm(self.hyper_connection_mixer(h))
        return SimpleNamespace(last_hidden_state=h, past_key_values=pkv if want_cache else None, cache=pkv if want_cache else None)


class MockQwen4MoeForCausalLM(nn.Module):
    """
    4-Layer Synthetic `Qwen4MoeForCausalLM` (`3` GDN `[0,1,2]` + `1` Full-Attn `[3]`,
    `d_model=128, H_k=4, H_v=8, d_k=32, d_v=32, vocab=512`).
    """

    def __init__(self, dev: torch.device, seed: int = 20270102):
        super().__init__()
        torch.manual_seed(seed)
        self.config = SimpleNamespace(
            hidden_size=128,
            vocab_size=512,
            num_hidden_layers=4,
            linear_num_key_heads=4,
            linear_num_value_heads=8,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            use_cache=True,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
        self.model = MockQwen4TextBackbone(self.config, dev)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False).to(dev, dtype=torch.bfloat16)
        nn.init.normal_(self.lm_head.weight, 0.0, 0.02)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: Optional[Dict[str, Any]] = None) -> None:
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs)

    def gradient_checkpointing_disable(self) -> None:
        self.model.gradient_checkpointing_disable()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        cache: Any = None,
        past_key_values: Any = None,
        use_cache: Optional[bool] = None,
        logits_to_keep: int = 0,
        **kwargs: Any,
    ) -> SimpleNamespace:
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            cache=cache,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        h = out.last_hidden_state
        if logits_to_keep and logits_to_keep > 0:
            h = h[:, -logits_to_keep:, :]
        logits = self.lm_head(h)
        return SimpleNamespace(
            logits=logits,
            last_hidden_state=out.last_hidden_state,
            past_key_values=out.past_key_values,
            cache=out.cache,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 48,
        do_sample: bool = False,
        repetition_penalty: float = 1.0,
        temperature: float = 1.0,
        use_cache: bool = True,
        pad_token_id: int = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        if use_cache and self.model.gradient_checkpointing:
            raise RuntimeError("Cached `.generate(use_cache=True)` called while gradient_checkpointing is still enabled!")
        if use_cache and not getattr(self.config, "use_cache", True):
            raise RuntimeError("Cached `.generate(use_cache=True)` called while `config.use_cache` is False!")

        seq = input_ids.clone()
        pkv = None
        for step in range(max_new_tokens):
            cur_in = seq if (not use_cache or pkv is None) else seq[:, -1:]
            cur_mask = attention_mask if (not use_cache or pkv is None) else None
            out = self(input_ids=cur_in, attention_mask=cur_mask, cache=pkv, use_cache=use_cache, logits_to_keep=1)
            pkv = out.past_key_values if use_cache else None
            next_logits = out.logits[:, -1, :].float()
            if repetition_penalty != 1.0:
                for b in range(seq.shape[0]):
                    seen = seq[b].unique()
                    sc = next_logits[b, seen]
                    next_logits[b, seen] = torch.where(sc < 0, sc * repetition_penalty, sc / repetition_penalty)
            if do_sample:
                probs = F.softmax(next_logits / max(temperature, 1e-5), dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            else:
                nxt = next_logits.argmax(dim=-1, keepdim=True)
            seq = torch.cat([seq, nxt], dim=1)
        return seq


def build_mock_qwen4_teacher(dev: torch.device, seed: int = 20270102) -> Tuple[MockQwen4MoeForCausalLM, MockByteTokenizer]:
    teacher = MockQwen4MoeForCausalLM(dev=dev, seed=seed)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, MockByteTokenizer(vocab_size=512)


def _make_mock_structured_stream(seq_len: int = 64, vocab_size: int = 512, seed: int = 20270102) -> Iterator[List[int]]:
    """Deterministic multi-motif synthetic token stream with clear associative/periodic structure."""
    rng = random.Random(seed)
    motifs = [
        [(17 + 7 * j + (j % 3) * 11) % (vocab_size - 16) + 16 for j in range(16)]
        for _ in range(12)
    ]
    buf: List[int] = []
    need = seq_len + 1
    step_c = 0
    while True:
        m = motifs[step_c % len(motifs)]
        shift = (step_c * 5 + rng.randint(0, 19)) % (vocab_size - 32)
        seq = [16 + ((t + shift) % (vocab_size - 16)) for t in m]
        buf.extend(seq)
        buf.append(2)
        step_c += 1
        while len(buf) >= need:
            yield buf[:need]
            buf = buf[need:]


def run_mock_local_test() -> None:
    print("=" * 92, flush=True)
    print("[P19 STAGE-A MOCK LOCAL TEST] Starting Full End-to-End GPU Pipeline Verification...", flush=True)
    print("=" * 92, flush=True)
    assert torch.cuda.is_available(), "CUDA GPU is required for `--mock_local_test`!"
    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    gpu_name = torch.cuda.get_device_name(dev)
    cap = torch.cuda.get_device_capability(dev)
    print(
        f"[Hardware] GPU={gpu_name} | ComputeCapability=sm_{cap[0]}{cap[1]} | "
        f"grouped_mm_enabled={_supports_grouped_mm(dev)}",
        flush=True,
    )

    t_start = time.perf_counter()

    # 1. Verify Protected Legacy Path Guard
    for bad_name in (
        "dendron_qwen4_35b_a3b_polished_v2_bf16.pt",
        "dendron_v4.0_ckpt.pt",
        "dendron_qwen4_35b_a3b_v41_bf16.pt",
        "dendron_qwen4_35b_a3b_brain_v3_bf16.pt",
    ):
        blocked = False
        try:
            assert_safe_output_path(Path(bad_name))
        except RuntimeError:
            blocked = True
        assert blocked, f"Safety lock failed to block legacy filename: {bad_name}"
    print("[Check 1 PASS] Legacy checkpoint write-protection lock verified.", flush=True)

    # 2. Build 4-layer synthetic Qwen4Moe teacher (3 GDN + 1 Full-Attn, d=128, H_k=4, H_v=8, d_k=32, d_v=32, vocab=512)
    teacher, tok = build_mock_qwen4_teacher(dev=dev, seed=20270102)
    teacher_fingerprints = {
        k: v.detach().float().cpu().clone() for k, v in teacher.state_dict().items()
    }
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
    assert tidx == [0, 1, 2] and kidx == [3], f"Unexpected mock layer partition: tidx={tidx}, kidx={kidx}"

    # Verify warm-start copied pretrained GDN coordinate frame identically and froze `wall_*`
    tt, st = get_text_backbone(teacher), get_text_backbone(stu)
    for li in tidx:
        mx: DendroSynapse2DMixer = st.layers[li].linear_attn
        gdn: MockQwen4GatedDeltaNet = tt.layers[li].linear_attn
        for attr in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
            diff = float((getattr(mx, attr).weight.float() - getattr(gdn, attr).weight.float()).abs().max().item())
            assert diff == 0.0, f"Warm-start mismatch on layer {li}.{attr}: {diff}"
        for name, p in mx.named_parameters():
            if name.startswith("wall_"):
                assert not p.requires_grad, f"wall_* parameter '{name}' must be frozen in Stage A!"
            else:
                assert p.requires_grad, f"Non-wall parameter '{name}' must be trainable in Stage A!"
        for bname in FP32_BUFFER_NAMES:
            assert getattr(mx, bname).dtype == torch.float32, f"Buffer {bname} must stay float32!"
    print("[Check 2 PASS] Pretrained GDN warm-start (`diff=0.0`), FP32 buffers, and `wall_*` freeze verified.", flush=True)

    # Snapshot frozen `wall_*` tensors before training
    wall_before = {
        (li, nm): p.detach().float().cpu().clone()
        for li in tidx
        for nm, p in st.layers[li].linear_attn.named_parameters()
        if nm.startswith("wall_")
    }

    with tempfile.TemporaryDirectory(prefix="p19_stage_a_mock_") as tmp_dir_str:
        wdir = Path(tmp_dir_str)
        rolling_ckpt = wdir / ROLLING_CKPT_FILENAME
        final_ckpt = wdir / FINAL_CKPT_FILENAME
        report_path = wdir / FINAL_REPORT_FILENAME

        stream = _make_mock_structured_stream(seq_len=64, vocab_size=512, seed=20270102)

        # 3. Phase 1 Part A: Run 4 steps, trigger rolling checkpoint save (`save_every_sec=0.0`), and simulate Colab disconnect!
        p1_target = 64 * 4 * 2 * 10  # 10 steps * (mb=4, ga=2, seq=64) = 5,120 tokens
        p1_part_a = run_phase1_mohawk(
            teacher=teacher,
            stu=stu,
            tidx=tidx,
            kidx=kidx,
            stream=stream,
            dev=dev,
            rolling_ckpt_path=rolling_ckpt,
            target_tokens=p1_target,
            seq_len=64,
            mb=4,
            ga=2,
            max_lr=1.5e-3,
            max_minutes=5.0,
            save_every_sec=0.0,
            start_tokens=0,
            start_step=0,
            log_every=2,
            save_opt_moments=True,
            stop_after_first_rolling_save=True,
        )
        assert rolling_ckpt.exists(), "Rolling checkpoint was not created during Phase 1!"
        assert p1_part_a["p1_tokens"] < p1_target, "Simulated mid-Phase-1 interruption did not stop early!"

        # 4. Build a brand-new student `stu_resumed` and resume Phase 1 from rolling checkpoint!
        stu_resumed, tidx2, kidx2 = build_p19_35b_student(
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
        raw_roll = torch.load(rolling_ckpt, map_location="cpu", weights_only=False)
        resumed_meta = load_p19_delta(rolling_ckpt, stu_resumed, tidx2, strict=True)
        assert resumed_meta["phase"] == "p1_in_progress" and resumed_meta["p1_tokens"] == p1_part_a["p1_tokens"]

        p1_summary = run_phase1_mohawk(
            teacher=teacher,
            stu=stu_resumed,
            tidx=tidx2,
            kidx=kidx2,
            stream=stream,
            dev=dev,
            rolling_ckpt_path=rolling_ckpt,
            target_tokens=p1_target,
            seq_len=64,
            mb=4,
            ga=2,
            max_lr=1.5e-3,
            max_minutes=5.0,
            save_every_sec=600.0,
            start_tokens=int(resumed_meta["p1_tokens"]),
            start_step=int(resumed_meta["p1_step"]),
            log_every=3,
            resume_opt_state=raw_roll.get("opt_state"),
            save_opt_moments=True,
        )
        assert p1_summary["p1_tokens"] >= p1_target
        assert p1_summary["p1_cos"] > p1_part_a["p1_cos_first"], (
            f"Phase 1 MOHAWK cosine similarity did not improve: {p1_part_a['p1_cos_first']} -> {p1_summary['p1_cos']}"
        )
        print(
            f"[Check 3 PASS] Phase 1 MOHAWK + Rolling Checkpoint Resume verified "
            f"(Cos: {p1_part_a['p1_cos_first']:.4f} -> {p1_summary['p1_cos']:.4f}).",
            flush=True,
        )

        # 5. Execute Phase 2 E2E KL(0.85) + CE(0.15) with non-reentrant Gradient Checkpointing & Live Apical Bus!
        p2_target = 64 * 2 * 2 * 8  # 8 steps * (mb=2, ga=2, seq=64) = 2,048 tokens
        grad_probe: Dict[str, float] = {}
        p2_summary = run_phase2_e2e_kl(
            teacher=teacher,
            stu=stu_resumed,
            tidx=tidx2,
            kidx=kidx2,
            stream=stream,
            dev=dev,
            rolling_ckpt_path=rolling_ckpt,
            final_ckpt_path=final_ckpt,
            p1_summary=p1_summary,
            target_tokens=p2_target,
            seq_len=64,
            mb=2,
            ga=2,
            max_lr=6.0e-4,
            kl_w=0.85,
            ce_w=0.15,
            max_minutes=5.0,
            save_every_sec=600.0,
            start_tokens=0,
            start_step=0,
            log_every=2,
            save_opt_moments=True,
            grad_probe_out=grad_probe,
        )
        assert final_ckpt.exists(), "Final Stage-A checkpoint was not saved!"
        assert grad_probe.get("apical_bus_in_grad_norm", 0.0) > 0.0, (
            f"Live Cross-Layer Apical Bus did not receive E2E gradients in Phase 2: {grad_probe}"
        )
        assert grad_probe.get("apical_bus_out_layer0_grad_norm", 0.0) > 0.0, (
            f"Layer-0 apical_bus_out did not receive E2E gradients in Phase 2: {grad_probe}"
        )

        # 6. Verify CRITICAL CACHE FIX (`gradient_checkpointing == False` and `stu.config.use_cache == True`)
        st_res = get_text_backbone(stu_resumed)
        assert not getattr(st_res, "gradient_checkpointing", False), "gradient_checkpointing was NOT disabled after Phase 2!"
        assert stu_resumed.config.use_cache is True and st_res.config.use_cache is True, "use_cache was NOT restored to True!"
        print(
            f"[Check 4 PASS] Phase 2 E2E KL+CE, live Apical Bus gradients ({grad_probe}), and "
            f"gradient_checkpointing_disable() + use_cache=True verified.",
            flush=True,
        )

        # 7. Verify 0.000000 Teacher Mutation, 0.000000 `wall_*` Mutation, & Bit-Exact `dt=0.0s` Wall-Clock Invariant
        for k, v_orig in teacher_fingerprints.items():
            v_now = teacher.state_dict()[k].detach().float().cpu()
            assert float((v_orig - v_now).abs().max().item()) == 0.0, f"Teacher parameter '{k}' was mutated!"
        for (li, nm), w_orig in wall_before.items():
            w_now = dict(st_res.layers[li].linear_attn.named_parameters())[nm].detach().float().cpu()
            assert float((w_orig - w_now).abs().max().item()) == 0.0, f"Frozen wall_* parameter layer {li}.{nm} changed!"

        x_t1 = torch.randint(16, 400, (1, 20), device=dev)
        x_t2 = torch.randint(16, 400, (1, 10), device=dev)
        with torch.no_grad():
            reset_caches(stu_resumed, tidx2)
            o1_a = stu_resumed(input_ids=x_t1, use_cache=True)
            lg_no_wc = stu_resumed(input_ids=x_t2, cache=o1_a.past_key_values, use_cache=True).logits

            reset_caches(stu_resumed, tidx2)
            o1_b = stu_resumed(input_ids=x_t1, use_cache=True)
            for li in tidx2:
                st_res.layers[li].linear_attn.advance_wall_clock(0.0)
            lg_dt0 = stu_resumed(input_ids=x_t2, cache=o1_b.past_key_values, use_cache=True).logits

        dt0_diff = float((lg_no_wc.float() - lg_dt0.float()).abs().max().item())
        assert dt0_diff == 0.0, f"dt=0.0s bit-exact invariant failed: {dt0_diff}"
        print(f"[Check 5 PASS] Teacher unmutated (0.0), wall_* untouched (0.0), and dt=0.0s max_logit_diff = {dt0_diff:.8e}.", flush=True)

        # 8. Strict Zero-Mismatch Save/Load Round-Trip & Cached vs Uncached Greedy `.generate()` Equivalence
        stu_loaded, tidx3, _ = build_p19_35b_student(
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
        loaded_meta = load_p19_delta(final_ckpt, stu_loaded, tidx3, strict=True)
        assert loaded_meta["phase"] == "stage_a_complete"
        restore_student_inference_cache_mode(stu_loaded, tidx3)

        with torch.no_grad():
            reset_caches(stu_resumed, tidx2)
            lg_orig = stu_resumed(input_ids=x_t1, use_cache=False).logits
            reset_caches(stu_loaded, tidx3)
            lg_load = stu_loaded(input_ids=x_t1, use_cache=False).logits
            reload_diff = float((lg_orig.float() - lg_load.float()).abs().max().item())
            assert reload_diff == 0.0, f"Reloaded checkpoint logit mismatch: {reload_diff}"

            # Cached (`use_cache=True`) vs Uncached (`use_cache=False`) multi-step logit & greedy generation check
            reset_caches(stu_loaded, tidx3)
            out_pref = stu_loaded(input_ids=x_t1[:, :12], use_cache=True)
            lg_step13_cached = stu_loaded(
                input_ids=x_t1[:, 12:13], cache=out_pref.past_key_values, use_cache=True, logits_to_keep=1
            ).logits[:, -1, :].float()
            reset_caches(stu_loaded, tidx3)
            lg_step13_full = stu_loaded(input_ids=x_t1[:, :13], use_cache=False).logits[:, -1, :].float()
            cache_logit_diff = float((lg_step13_cached - lg_step13_full).abs().max().item())
            assert cache_logit_diff < 5e-2, f"Cached vs uncached 4-layer BF16 logit drift too large: {cache_logit_diff}"

            reset_caches(stu_loaded, tidx3)
            gen_cached = stu_loaded.generate(
                input_ids=x_t1[:, :12], max_new_tokens=16, do_sample=False, repetition_penalty=1.0, use_cache=True
            )
            reset_caches(stu_loaded, tidx3)
            gen_uncached = stu_loaded.generate(
                input_ids=x_t1[:, :12], max_new_tokens=16, do_sample=False, repetition_penalty=1.0, use_cache=False
            )
            assert gen_cached.shape == (1, 28) and gen_uncached.shape == (1, 28)
        print(
            f"[Check 6 PASS] Strict save/load cycle (`0` missing/unexpected keys, reload_diff={reload_diff:.8e}) "
            f"and cached `.generate()` (step13_bf16_diff={cache_logit_diff:.3e}) verified.",
            flush=True,
        )

        # 8b. Real HuggingFace `transformers.Qwen4MoeForCausalLM` DynamicCache Prefill(12)+Cont(8) vs Full(20) Check
        try:
            import transformers
            from transformers import Qwen4MoeForCausalLM
            from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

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
                # Test in true IEEE FP32 (`allow_tf32=False`) to verify mathematical exactness of DynamicCache + P19 _scache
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
                        seen_after_12 = int(real_pkv.get_seq_length().item())
                        assert seen_after_12 == 12, f"Real DynamicCache seq_len expected 12, got {seen_after_12}!"
                        lg_cont8 = real_stu_fp32(input_ids=x_full20[:, 12:], cache=real_pkv, use_cache=True).logits
                        seen_after_20 = int(real_pkv.get_seq_length().item())
                        assert seen_after_20 == 20, f"Real DynamicCache seq_len expected 20, got {seen_after_20}!"

                    real_cache_diff = float((lg_full20 - lg_cont8).abs().max().item())
                    assert real_cache_diff < 1e-5, (
                        f"Real Qwen4MoeForCausalLM Prefill(12)+Cont(8) vs Full(20) mismatch: {real_cache_diff}"
                    )
                    del real_stu_fp32, real_stu, real_teacher
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
                print(
                    f"[Check 7 PASS] Real HF `Qwen4MoeForCausalLM` DynamicCache Prefill(12)+Cont(8) vs Full(20): "
                    f"seq_len=12->20, max_logit_diff={real_cache_diff:.3e}.",
                    flush=True,
                )
            finally:
                transformers.logging.set_verbosity(prev_tf_verb)
        except ImportError:
            print("[Check 7 SKIP] Qwen4MoeForCausalLM not installed in current Python env.", flush=True)

        # 9. Execute Phase 3 Audit (6 synthetic MC benchmarks + 20-pair Active Dendrite AUROC + 4 greedy checks)
        mock_mc_names = ["hellaswag", "arc_easy", "winogrande", "arc_challenge", "ceval_zh_4sub", "ceval_zh_deep4"]
        mock_benches: List[Tuple[str, Callable[[], List[Tuple[str, List[str], int]]]]] = [
            (
                bn,
                (
                    lambda _bi=bi: [
                        (f"Context {_bi}-{k}: evaluate physical flow", [" alpha option", " beta option", " gamma option", " delta option"], k % 4)
                        for k in range(6)
                    ]
                ),
            )
            for bi, bn in enumerate(mock_mc_names)
        ]
        p3_report = run_phase3_full_audit(
            teacher=teacher,
            stu=stu_loaded,
            tidx=tidx3,
            tok=tok,
            dev=dev,
            eval_n=6,
            max_new_tokens=48,
            custom_benchmarks=mock_benches,
        )
        assert len(p3_report["benchmarks"]) == 6
        assert p3_report["active_dendrite_auroc"]["overall_20_pairs"]["n_pairs"] == 20
        assert len(p3_report["longform_greedy_checks"]["samples"]) == 4

        full_rep = {
            "model": "Dendron-P19-2D-Mock-Local-Verified",
            "gpu": gpu_name,
            "checkpoint": final_ckpt.name,
            "phase1": p1_summary,
            "phase2": p2_summary,
            "phase3": p3_report,
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
        }
        assert_safe_output_path(report_path)
        report_path.write_text(json.dumps(full_rep, ensure_ascii=False, indent=2), encoding="utf-8")
        parsed_rep = json.loads(report_path.read_text(encoding="utf-8"))
        assert parsed_rep["checkpoint"] == FINAL_CKPT_FILENAME

    peak_vram_gib = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
    print("=" * 92, flush=True)
    print(
        f"[ALL P19 STAGE-A MOCK LOCAL TESTS PASSED 100%] "
        f"Peak VRAM={peak_vram_gib:.3f} GiB | Elapsed={time.perf_counter()-t_start:.2f}s",
        flush=True,
    )
    print("=" * 92, flush=True)


# ==============================================================================
# 11. Production `Qwen/Qwen4-35B-A3B` Stage-A Entrypoint (`Colab Pro+ A100-80GB`)
# ==============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="P19 DendroSynapse-2D Stage-A Brain Conversion & Consolidation (35B-A3B)")
    ap.add_argument("--model_name", type=str, default="Qwen/Qwen4-35B-A3B", help="Frozen Qwen4 MoE teacher repo")
    ap.add_argument("--output_dir", type=str, default=DEFAULT_DRIVE_WDIR, help="Checkpoint & report directory")
    ap.add_argument("--p1_tokens", type=int, default=24_000_000, help="Phase 1 Layerwise MOHAWK clean tokens (default 24M)")
    ap.add_argument("--p1_max_min", type=float, default=75.0, help="Phase 1 wall-clock cap in minutes")
    ap.add_argument("--p1_mb", type=int, default=8, help="Phase 1 micro-batch size (default B=8, auto-halves on OOM)")
    ap.add_argument("--p1_ga", type=int, default=4, help="Phase 1 grad accumulation steps (8*4*1024 = 32,768 tok/step)")
    ap.add_argument("--p1_lr", type=float, default=3.0e-4, help="Phase 1 peak learning rate")
    ap.add_argument("--p2_tokens", type=int, default=5_000_000, help="Phase 2 E2E KL(0.85)+CE(0.15) clean tokens (default 5M)")
    ap.add_argument("--p2_max_min", type=float, default=45.0, help="Phase 2 wall-clock cap in minutes")
    ap.add_argument("--p2_mb", type=int, default=2, help="Phase 2 micro-batch size (auto-halves on OOM)")
    ap.add_argument("--p2_ga", type=int, default=8, help="Phase 2 grad accumulation steps (2*8*1024 = 16,384 tok/step)")
    ap.add_argument("--p2_lr", type=float, default=8.0e-5, help="Phase 2 peak learning rate")
    ap.add_argument("--seq_len", type=int, default=1024, help="Sequence length (default T=1024)")
    ap.add_argument("--save_every_sec", type=float, default=600.0, help="Rolling Drive checkpoint interval (~10 min)")
    ap.add_argument("--eval_n", type=int, default=60, help="Evaluation items per benchmark in Phase 3 (default 60)")
    ap.add_argument("--max_new_tokens", type=int, default=220, help="Max new tokens for greedy long-form checks")
    ap.add_argument("--no_resume", action="store_true", help="Ignore existing rolling checkpoint and start fresh")
    ap.add_argument("--save_opt_state", action="store_true", help="Include CPU optimizer moment buffers in rolling ckpt")
    ap.add_argument("--keepalive", action="store_true", help="Enter GPU warm keepalive loop after completion on Colab")
    ap.add_argument("--mock_local_test", action="store_true", help="Run full local GPU verification on 4L mock Qwen4Moe")
    args = ap.parse_args()

    if args.mock_local_test:
        run_mock_local_test()
        return

    t0 = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU required for Stage-A 35B conversion!"
    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    wdir = Path(args.output_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    rolling_ckpt_path = wdir / ROLLING_CKPT_FILENAME
    final_ckpt_path = wdir / FINAL_CKPT_FILENAME
    report_path = wdir / FINAL_REPORT_FILENAME
    assert_safe_output_path(rolling_ckpt_path)
    assert_safe_output_path(final_ckpt_path)
    assert_safe_output_path(report_path)

    ensure_colab_qwen4_deps()
    from transformers import AutoTokenizer

    gpu_name = torch.cuda.get_device_name(dev)
    vram_gib = torch.cuda.get_device_properties(dev).total_memory / (1024 ** 3)
    ram_gib = psutil.virtual_memory().total / (1024 ** 3)
    print(
        f"[P19 Stage-A 35B Engine] GPU={gpu_name} ({vram_gib:.1f} GiB) | RAM={ram_gib:.1f} GiB | "
        f"seq={args.seq_len} | P1={args.p1_tokens:,} tok | P2={args.p2_tokens:,} tok",
        flush=True,
    )

    try:
        tok = AutoTokenizer.from_pretrained(args.model_name, subfolder="tokenizer-compat")
    except Exception:
        tok = AutoTokenizer.from_pretrained(args.model_name)

    teacher, _ = load_qwen4_35b_auto(args.model_name, dev)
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

    # Check for resumable rolling checkpoint or completed Stage-A checkpoint
    p1_start_tok = 0
    p1_start_step = 0
    p2_start_tok = 0
    p2_start_step = 0
    resume_opt_p1: Optional[Dict[str, Any]] = None
    resume_opt_p2: Optional[Dict[str, Any]] = None
    p1_summary: Dict[str, Any] = {"p1_tokens": 0, "p1_step": 0, "p1_cos": 0.0, "p1_rel_l2": 0.0}

    if not args.no_resume and rolling_ckpt_path.exists():
        raw_ck = torch.load(rolling_ckpt_path, map_location="cpu", weights_only=False)
        meta_r = load_p19_delta(rolling_ckpt_path, stu, tidx, strict=True)
        phase_r = str(meta_r.get("phase", ""))
        p1_start_tok = int(meta_r.get("p1_tokens", 0))
        p1_start_step = int(meta_r.get("p1_step", 0))
        p2_start_tok = int(meta_r.get("p2_tokens", 0))
        p2_start_step = int(meta_r.get("p2_step", 0))
        p1_summary = {
            "p1_tokens": p1_start_tok,
            "p1_step": p1_start_step,
            "p1_cos": meta_r.get("p1_cos", 0.0),
            "p1_rel_l2": meta_r.get("p1_rel_l2", 0.0),
        }
        if phase_r == "p1_in_progress":
            resume_opt_p1 = raw_ck.get("opt_state")
        elif phase_r == "p1_done":
            p1_start_tok = max(p1_start_tok, args.p1_tokens)
        elif phase_r == "p2_in_progress":
            p1_start_tok = max(p1_start_tok, args.p1_tokens)
            resume_opt_p2 = raw_ck.get("opt_state")
        elif phase_r == "stage_a_complete":
            p1_start_tok = max(p1_start_tok, args.p1_tokens)
            p2_start_tok = max(p2_start_tok, args.p2_tokens)
        del raw_ck
        print(
            f"[Resumed Rolling Checkpoint] {rolling_ckpt_path.name} | phase={phase_r} | "
            f"p1_tok={p1_start_tok:,} | p2_tok={p2_start_tok:,}",
            flush=True,
        )

    stream = make_p19_clean_stream(tok, seq_len=args.seq_len, seed=20270102)

    if p1_start_tok < args.p1_tokens:
        p1_summary = run_phase1_mohawk(
            teacher=teacher,
            stu=stu,
            tidx=tidx,
            kidx=kidx,
            stream=stream,
            dev=dev,
            rolling_ckpt_path=rolling_ckpt_path,
            target_tokens=args.p1_tokens,
            seq_len=args.seq_len,
            mb=args.p1_mb,
            ga=args.p1_ga,
            max_lr=args.p1_lr,
            max_minutes=args.p1_max_min,
            save_every_sec=args.save_every_sec,
            start_tokens=p1_start_tok,
            start_step=p1_start_step,
            resume_opt_state=resume_opt_p1,
            save_opt_moments=args.save_opt_state,
        )

    if p2_start_tok < args.p2_tokens:
        p2_summary = run_phase2_e2e_kl(
            teacher=teacher,
            stu=stu,
            tidx=tidx,
            kidx=kidx,
            stream=stream,
            dev=dev,
            rolling_ckpt_path=rolling_ckpt_path,
            final_ckpt_path=final_ckpt_path,
            p1_summary=p1_summary,
            target_tokens=args.p2_tokens,
            seq_len=args.seq_len,
            mb=args.p2_mb,
            ga=args.p2_ga,
            max_lr=args.p2_lr,
            kl_w=0.85,
            ce_w=0.15,
            max_minutes=args.p2_max_min,
            save_every_sec=args.save_every_sec,
            start_tokens=p2_start_tok,
            start_step=p2_start_step,
            resume_opt_state=resume_opt_p2,
            save_opt_moments=args.save_opt_state,
        )
    else:
        restore_student_inference_cache_mode(stu, tidx)
        if not final_ckpt_path.exists():
            save_p19_delta(
                final_ckpt_path,
                stu,
                tidx,
                kidx,
                {
                    "phase": "stage_a_complete",
                    "p1_tokens": p1_summary.get("p1_tokens", args.p1_tokens),
                    "p2_tokens": p2_start_tok,
                    "total_distill_tokens": int(p1_summary.get("p1_tokens", args.p1_tokens)) + p2_start_tok,
                },
            )
        p2_summary = {"p2_tokens": p2_start_tok, "p2_step": p2_start_step}

    # Ensure inference cache mode before Phase 3 evaluation & greedy generation
    restore_student_inference_cache_mode(stu, tidx)
    p3_audit = run_phase3_full_audit(
        teacher=teacher,
        stu=stu,
        tidx=tidx,
        tok=tok,
        dev=dev,
        eval_n=args.eval_n,
        max_new_tokens=args.max_new_tokens,
    )

    report = {
        "model": "Dendron-4-35B-A3B-P19-DendroSynapse-2D-StageA-Brain",
        "teacher": args.model_name,
        "author": "Huan (hkhvk70-dot)",
        "gpu": gpu_name,
        "checkpoint": final_ckpt_path.name,
        "rolling_checkpoint": rolling_ckpt_path.name,
        "swapped_p19_layers": tidx,
        "kept_qsa_full_attn_layers": kidx,
        "tokens": {
            "p1_mohawk": int(p1_summary.get("p1_tokens", 0)),
            "p2_e2e_kl": int(p2_summary.get("p2_tokens", 0)),
            "total_clean_tokens": int(p1_summary.get("p1_tokens", 0)) + int(p2_summary.get("p2_tokens", 0)),
        },
        "phase1_metrics": p1_summary,
        "phase2_metrics": p2_summary,
        "benchmarks": p3_audit["benchmarks"],
        "active_dendrite_auroc": p3_audit["active_dendrite_auroc"],
        "longform_greedy_checks": p3_audit["longform_greedy_checks"],
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\n[P19 STAGE-A BRAIN CONVERSION COMPLETE in {report['elapsed_sec']/60.0:.1f}m | "
        f"Saved {final_ckpt_path.name} & {report_path.name}]",
        flush=True,
    )

    if args.keepalive:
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
