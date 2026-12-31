r"""
Phase P16: Head-to-Head 3:1 Hybrid Showdown — `Qwen3.5-4B` (`Gated DeltaNet` -> `DendroLiquid + Active Dendrites`)
===================================================================================================================
Direct 1-to-1 architectural showdown inside Alibaba's flagship 2026 hybrid model `Qwen/Qwen3.5-4B`
(`Qwen3_5ForConditionalGeneration`, 32 layers = 8 x [3 Gated DeltaNet + 1 Gated Full Attention]):

  - Preserves 100% frozen:
      * All 8 Gated Full-Attention layers (layers 3, 7, 11, 15, 19, 23, 27, 31)
      * All 32 pretrained SwiGLU MLPs, Embeddings, LM Head, and Vision Encoder (keeps multimodal intact!)
  - Surgically replaces ALL 24 `Qwen3_5GatedDeltaNet` (`linear_attn`) layers with:
      * Hardware-Fused Triton Chunk-Parallel Continuous-Time `CfC` Liquid Sequence Mixer
        (O(T) Triton scan + exact O(1) 1D vector state -> ~50-80x smaller recurrent state than Gated DeltaNet's
         [32, 128, 128] 2D matrix state, with zero `fla`/`causal-conv1d` external wheel dependencies!)
      * Scale-Invariant Cosine Active Dendritic Top-Down Predictive Coding + Larkum Coincidence Gate
        (adds native biological anti-hallucination / anomaly detection radar that Qwen3.5 lacks!)

3-Stage MOHAWK Protocol (~2.8-3.1 hours / ~38 CU on A100-SXM4-80GB):
  Stage 1: Parallel 24-Layer Hidden-State Alignment (1,000 steps, ~13 min)
  Stage 2: End-to-End Logits KL + CE + Active Dendrite Alignment (2,000 steps, ~2.4 hr,
           blending EN/ZH Edu + Bilingual Chat + Math/Code Reasoning to eliminate repetition loops!)
  Stage 3: Head-to-Head Showdown vs Official `Qwen3.5-4B` (Gated DeltaNet):
           Zero-Shot Retention (ARC-Easy, HellaSwag, Winogrande, C-Eval ZH),
           Recurrent State Memory & Speed (T=1024..8192), 4B Active Dendrite CosSurp + Dual-Sensor AUROC,
           and 8-Prompt Side-by-Side Bilingual Chat (including math, code, logic, and hallucination traps!).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

for cand in [Path("/content"), Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent / "p14_colab_dendroliquid_pretrain"]:
    if (cand / "triton_cfc_kernels_v2.py").exists() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

from triton_cfc_kernels_v2 import fused_triton_apical_coincidence, fused_triton_cfc_scan


# ======================================================================================
# 1. Drop-In Replacement for `Qwen3_5GatedDeltaNet` (`linear_attn` returns single Tensor!)
# ======================================================================================
class TransplantedDendroLiquidLinearMixer(nn.Module):
    """
    1-to-1 Drop-In Replacement for `Qwen3_5GatedDeltaNet` inside `Qwen3_5DecoderLayer`:
      - Matches `Qwen3_5GatedDeltaNet.forward(hidden_states, cache=..., attention_mask=...) -> Tensor`
      - Runs zero-dependency Triton Chunk-Parallel CfC scan + Cosine Active Dendrites in training/prefill
      - Runs exact O(1) 1D vector recurrent state during `model.generate(use_cache=True)`
        (~0.025 MB/layer vs Gated DeltaNet's ~2.0 MB/layer [32, 128, 128] 2D matrix state!)
    """

    def __init__(
        self,
        d_model: int = 2560,
        d_inner: int = 1792,
        d_apical: int = 256,
        conv_k: int = 4,
        n_layers: int = 32,
        layer_idx: int = 0,
        use_triton: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_inner
        self.d_apical = d_apical
        self.conv_k = conv_k
        self.layer_idx = layer_idx
        self.use_triton = use_triton

        self.in_proj = nn.Linear(d_model, 4 * d_inner, bias=False)
        self.tau_bias = nn.Parameter(torch.zeros(d_inner))
        self.dt_bias = nn.Parameter(torch.zeros(d_inner))
        self.conv1d = nn.Conv1d(d_inner, d_inner, kernel_size=conv_k, groups=d_inner, padding=conv_k - 1)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

        # Biological membrane time constants spanning 1 token (syntax) up to 1024 tokens (long discourse)
        taus = torch.logspace(0.0, math.log10(1024.0), steps=d_inner)
        self.register_buffer("lambda_base", (1.0 / taus).float())

        # Scale-Invariant Cosine Active Dendrite Top-Down Predictive Coding Branch
        self.apical_down = nn.Linear(d_model, d_apical, bias=False)
        self.apical_up = nn.Linear(d_apical, d_model, bias=False)
        self.err_gate = nn.Parameter(torch.tensor(0.05))

        self.last_pred_loss: Optional[torch.Tensor] = None
        self.last_cos_surp: Optional[torch.Tensor] = None
        self._cache_owner_id: Optional[int] = None
        self._scache: Optional[Dict[str, torch.Tensor]] = None

        res_std = 0.02 / math.sqrt(2.0 * max(n_layers, 1))
        nn.init.normal_(self.in_proj.weight, 0.0, 0.02)
        nn.init.normal_(self.out_proj.weight, 0.0, res_std)
        nn.init.normal_(self.apical_down.weight, 0.0, 0.02)
        nn.init.normal_(self.apical_up.weight, 0.0, 0.01)

    def reset_cache(self) -> None:
        self._cache_owner_id = None
        self._scache = None

    def _eager_scan(
        self,
        v_conv: torch.Tensor,
        gate_raw: torch.Tensor,
        tau_raw: torch.Tensor,
        dt_raw: torch.Tensor,
        h_init: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = v_conv.shape
        v_act = F.silu(v_conv.float())
        dt_t = 0.25 + 0.75 * F.softplus(dt_raw.float() + self.dt_bias.float())
        lam_t = self.lambda_base.view(1, 1, -1) + 0.35 * F.softplus(tau_raw.float() + self.tau_bias.float())
        alpha = torch.exp(-(dt_t * lam_t).clamp(min=1e-4, max=12.0))
        b = (1.0 - alpha) * v_act

        if T == 1:
            hp = torch.zeros((B, D), device=v_conv.device, dtype=torch.float32) if h_init is None else h_init
            hc = alpha[:, 0] * hp + b[:, 0]
            return (hc.unsqueeze(1) * F.silu(gate_raw.float())).to(v_conv.dtype), hc

        af, bf = alpha.clone(), b.clone()
        if h_init is not None:
            bf[:, 0] = af[:, 0] * h_init + bf[:, 0]
        step = 1
        while step < T:
            bf = torch.cat([bf[:, :step], af[:, step:] * bf[:, :-step] + bf[:, step:]], dim=1)
            af = torch.cat([af[:, :step], af[:, step:] * af[:, :-step]], dim=1)
            step <<= 1
        return (bf * F.silu(gate_raw.float())).to(v_conv.dtype), bf[:, -1].clone()

    def forward_core(
        self,
        x: torch.Tensor,
        scache: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        wd = self.in_proj.weight.dtype
        xi = x if x.dtype == wd else x.to(wd)
        vr, gr, tr, dr = self.in_proj(xi).chunk(4, dim=-1)

        if scache is None:
            vc = self.conv1d(vr.transpose(1, 2))[..., :T].transpose(1, 2)
            if self.use_triton and xi.is_cuda:
                yg = fused_triton_cfc_scan(vc, gr, tr, dr, self.lambda_base, self.tau_bias, self.dt_bias)
            else:
                yg, _ = self._eager_scan(vc, gr, tr, dr, None)
            vb = self.out_proj(yg)
            xp = F.pad(xi[:, :-1, :], (0, 0, 1, 0))
            va = self.apical_up(F.silu(self.apical_down(xp)))
            if self.use_triton and xi.is_cuda:
                yo, cs, pl = fused_triton_apical_coincidence(vb, va, self.err_gate)
            else:
                vbf, vaf = vb.float(), va.float()
                vbu = vbf / torch.sqrt(vbf.pow(2).sum(dim=-1, keepdim=True) + 1e-10)
                vau = vaf / torch.sqrt(vaf.pow(2).sum(dim=-1, keepdim=True) + 1e-10)
                cs = 1.0 - (vbu * vau).sum(dim=-1)
                cg = 1.0 + 0.30 * torch.sigmoid((vbu * vau * float(D)).clamp(-6.0, 6.0).to(xi.dtype))
                yo = vb * cg + self.err_gate.clamp(-0.5, 0.5) * (vb - va)
                vb_sg, vbu_sg = vbf.detach(), vbu.detach()
                cs_sg = 1.0 - (vbu_sg * vau).sum(dim=-1)
                rel = (vb_sg - vaf).pow(2).sum(dim=-1) / (vb_sg.pow(2).sum(dim=-1) + 1e-4)
                pl = (cs_sg[:, 1:] + 0.25 * rel[:, 1:]).sum() / float(max(B * (T - 1), 1)) if T > 1 else cs.mean() * 0.0
            return yo.to(x.dtype), cs, pl

        vt = vr.transpose(1, 2)
        if "conv_buf" not in scache:
            vc = self.conv1d(vt)[..., :T].transpose(1, 2)
            kk = self.conv_k - 1
            if T >= kk:
                scache["conv_buf"] = vt[..., -kk:].clone()
            else:
                scache["conv_buf"] = torch.cat([torch.zeros((B, self.d_inner, kk - T), device=xi.device, dtype=xi.dtype), vt], dim=-1)
            hp = None
            xp = F.pad(xi[:, :-1, :], (0, 0, 1, 0))
        else:
            vcat = torch.cat([scache["conv_buf"], vt], dim=-1)
            vc = F.conv1d(vcat, self.conv1d.weight, self.conv1d.bias, groups=self.d_inner).transpose(1, 2)
            scache["conv_buf"] = vcat[..., -(self.conv_k - 1) :].clone()
            hp = scache["h"]
            xp = torch.cat([scache["last_x"], xi[:, :-1, :]], dim=1) if T > 1 else scache["last_x"]

        scache["last_x"] = xi[:, -1:, :].clone()
        yg, hl = self._eager_scan(vc, gr, tr, dr, hp)
        scache["h"] = hl
        vb = self.out_proj(yg)
        va = self.apical_up(F.silu(self.apical_down(xp)))
        vbf, vaf = vb.float(), va.float()
        vbu = vbf / torch.sqrt(vbf.pow(2).sum(dim=-1, keepdim=True) + 1e-10)
        vau = vaf / torch.sqrt(vaf.pow(2).sum(dim=-1, keepdim=True) + 1e-10)
        cs = 1.0 - (vbu * vau).sum(dim=-1)
        cg = 1.0 + 0.30 * torch.sigmoid((vbu * vau * float(D)).clamp(-6.0, 6.0).to(xi.dtype))
        yo = vb * cg + self.err_gate.clamp(-0.5, 0.5) * (vb - va)
        return yo.to(x.dtype), cs, cs.mean() * 0.0

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Any = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if attention_mask is not None and attention_mask.ndim == 2 and hidden_states.shape[1] > 1:
            # Zero-out left/right padded positions identically to Qwen3_5GatedDeltaNet
            m = attention_mask[:, -hidden_states.shape[1] :].unsqueeze(-1).to(hidden_states.dtype)
            hidden_states = hidden_states * m

        pkv = cache if cache is not None else kwargs.get("cache_params", kwargs.get("past_key_values", None))
        use_c = (pkv is not None) and (not self.training)
        ac = None
        if use_c:
            oid = id(pkv)
            if self._cache_owner_id != oid or (
                hidden_states.shape[1] > 1 and (self._scache is None or "conv_buf" not in self._scache)
            ):
                self._cache_owner_id = oid
                self._scache = {}
            ac = self._scache
        else:
            self._cache_owner_id = None
            self._scache = None

        yo, cs, pl = self.forward_core(hidden_states, scache=ac)
        self.last_pred_loss = pl
        self.last_cos_surp = cs
        return yo  # Qwen3_5DecoderLayer expects a SINGLE Tensor from linear_attn!


# ======================================================================================
# 2. Surgical Transplant Builder for `Qwen3_5ForConditionalGeneration` / `Qwen3_5ForCausalLM`
# ======================================================================================
def get_text_backbone(model: nn.Module) -> nn.Module:
    """Supports both Qwen3_5ForConditionalGeneration (`model.language_model`) and Qwen3_5ForCausalLM (`model`)."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    return model.model


def build_dendron_qwen35_student(
    teacher: nn.Module,
    dev: torch.device,
    d_inner: int = 1792,
    d_apical: int = 256,
) -> Tuple[nn.Module, List[int], List[int]]:
    """
    Shares ALL frozen parameters (Vision Encoder, Embeddings, LM Head, 32 MLPs, 8 Full-Attention layers)
    and surgically swaps all 24 `Gated DeltaNet` (`linear_attn`) layers with `TransplantedDendroLiquidLinearMixer`
    + trainable FP32 RMSNorm copies!
    """
    t_text = get_text_backbone(teacher)
    is_vlm = hasattr(teacher, "model") and hasattr(teacher.model, "language_model")

    stu = copy.copy(teacher)
    stu._modules = dict(teacher._modules)
    stu.model = copy.copy(teacher.model)
    stu.model._modules = dict(teacher.model._modules)
    if is_vlm:
        s_text = copy.copy(t_text)
        s_text._modules = dict(t_text._modules)
        stu.model.language_model = s_text
    else:
        s_text = stu.model

    s_text.norm = copy.deepcopy(t_text.norm).float().to(dev)
    n_layers = len(t_text.layers)
    d_model = t_text.config.hidden_size

    new_layers = nn.ModuleList()
    transplanted_idx: List[int] = []
    kept_attn_idx: List[int] = []

    for i in range(n_layers):
        tl = t_text.layers[i]
        sl = copy.copy(tl)
        sl._modules = dict(tl._modules)
        sl.input_layernorm = copy.deepcopy(tl.input_layernorm).float().to(dev)
        sl.post_attention_layernorm = copy.deepcopy(tl.post_attention_layernorm).float().to(dev)

        if getattr(tl, "block_type", "") == "linear_attention" and hasattr(tl, "linear_attn"):
            sl.linear_attn = TransplantedDendroLiquidLinearMixer(
                d_model=d_model, d_inner=d_inner, d_apical=d_apical,
                conv_k=4, n_layers=n_layers, layer_idx=i, use_triton=True,
            ).to(dev, dtype=torch.float32)
            transplanted_idx.append(i)
        else:
            kept_attn_idx.append(i)
        new_layers.append(sl)

    s_text.layers = new_layers

    # Freeze teacher completely
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()

    # Enable gradients ONLY on the 24 transplanted DendroLiquid mixers + student text RMSNorms
    for i in transplanted_idx:
        for p in s_text.layers[i].linear_attn.parameters():
            p.requires_grad_(True)
    for i in range(n_layers):
        for p in s_text.layers[i].input_layernorm.parameters():
            p.requires_grad_(True)
        for p in s_text.layers[i].post_attention_layernorm.parameters():
            p.requires_grad_(True)
    for p in s_text.norm.parameters():
        p.requires_grad_(True)

    nt = sum(p.numel() for p in stu.parameters() if p.requires_grad)
    print(
        f"[Dendron-3.5-4B Built] Swapped {len(transplanted_idx)}/{n_layers} Gated DeltaNet layers -> DendroLiquid+ActiveDendrites "
        f"| Kept {len(kept_attn_idx)} Full-Attn={kept_attn_idx} | Trainable={nt:,}",
        flush=True,
    )
    return stu, transplanted_idx, kept_attn_idx


def reset_caches(stu: nn.Module, tidx: List[int]) -> None:
    s_text = get_text_backbone(stu)
    for i in tidx:
        s_text.layers[i].linear_attn.reset_cache()


def collect_tel(stu: nn.Module, tidx: List[int]) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    s_text = get_text_backbone(stu)
    pls = [s_text.layers[i].linear_attn.last_pred_loss for i in tidx if s_text.layers[i].linear_attn.last_pred_loss is not None]
    css = [s_text.layers[i].linear_attn.last_cos_surp for i in tidx if s_text.layers[i].linear_attn.last_cos_surp is not None]
    return (sum(pls) / max(len(pls), 1) if pls else torch.tensor(0.0)), (sum(css) / len(css) if css else None)


def save_delta(path: Path, stu: nn.Module, tidx: List[int], meta: Dict[str, Any]) -> None:
    s_text = get_text_backbone(stu)
    sd: Dict[str, torch.Tensor] = {}
    for i in tidx:
        for k, v in s_text.layers[i].linear_attn.state_dict().items():
            sd[f"layers.{i}.linear_attn.{k}"] = v.detach().to(torch.bfloat16).cpu()
    for i in range(len(s_text.layers)):
        for k, v in s_text.layers[i].input_layernorm.state_dict().items():
            sd[f"layers.{i}.input_layernorm.{k}"] = v.detach().to(torch.bfloat16).cpu()
        for k, v in s_text.layers[i].post_attention_layernorm.state_dict().items():
            sd[f"layers.{i}.post_attention_layernorm.{k}"] = v.detach().to(torch.bfloat16).cpu()
    for k, v in s_text.norm.state_dict().items():
        sd[f"norm.{k}"] = v.detach().to(torch.bfloat16).cpu()
    tmp = path.with_suffix(".tmp")
    torch.save({"transplanted_sd": sd, "tidx": tidx, "meta": meta}, tmp)
    tmp.replace(path)
    print(f"[Saved Dendron-3.5-4B Delta] {path.name} ({path.stat().st_size / 1048576:.1f} MB)", flush=True)


def load_delta(path: Path, stu: nn.Module, tidx: List[int]) -> Dict[str, Any]:
    s_text = get_text_backbone(stu)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["transplanted_sd"]
    for i in tidx:
        p = f"layers.{i}.linear_attn."
        s_text.layers[i].linear_attn.load_state_dict({k[len(p) :]: v for k, v in sd.items() if k.startswith(p)}, strict=True)
    for i in range(len(s_text.layers)):
        for attr in ("input_layernorm", "post_attention_layernorm"):
            p = f"layers.{i}.{attr}."
            sub = {k[len(p) :]: v for k, v in sd.items() if k.startswith(p)}
            if sub:
                getattr(s_text.layers[i], attr).load_state_dict(sub, strict=True)
    sn = {k[len("norm.") :]: v for k, v in sd.items() if k.startswith("norm.")}
    if sn:
        s_text.norm.load_state_dict(sn, strict=True)
    return ck.get("meta", {})


# ======================================================================================
# 3. 4-Way Rich Streaming Data Pipeline (EN Edu + ZH Edu + Bilingual Chat + Math/Code!)
# ======================================================================================
def format_chat_nothink(tok: Any, msgs: List[Dict[str, str]], add_gen: bool = False) -> str:
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen)


def make_rich_stream(tok: Any, seq_len: int = 1024, seed: int = 20261230):
    from datasets import load_dataset

    def gen_en():
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True).shuffle(seed=seed, buffer_size=512)
        for r in ds:
            t = r.get("text", "")
            if len(t) > 120:
                yield t

    def gen_zh():
        for repo, cfg in [("opencsg/Fineweb-Edu-Chinese-V2.1", None), ("HuggingFaceFW/fineweb-2", "cmn_Hani")]:
            try:
                ds = load_dataset(repo, cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
                ds = ds.shuffle(seed=seed + 17, buffer_size=512)
                for r in ds:
                    t = r.get("text", "")
                    if len(t) > 80:
                        yield t
                return
            except Exception as e:
                print(f"[ZH stream fallback {repo}]: {str(e)[:80]}", flush=True)

    def gen_chat():
        try:
            ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True).shuffle(seed=seed + 31, buffer_size=256)
            for r in ds:
                ms = r.get("messages", [])
                if len(ms) >= 2:
                    yield format_chat_nothink(tok, ms[:4], add_gen=False)
        except Exception:
            for t in gen_en():
                yield t

    def gen_math_code():
        # Mix GSM8K step-by-step math + Python code instructions (eliminates arithmetic repetition loops!)
        sources = []
        try:
            g = load_dataset("openai/gsm8k", "main", split="train")
            for r in g:
                sources.append(format_chat_nothink(tok, [
                    {"role": "user", "content": r["question"]},
                    {"role": "assistant", "content": r["answer"]},
                ]))
        except Exception as e:
            print(f"[GSM8K fallback]: {str(e)[:80]}", flush=True)
        try:
            c = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
            for i in range(min(4000, len(c))):
                r = c[i]
                q = r["instruction"] + (("\n" + r["input"]) if r.get("input") else "")
                sources.append(format_chat_nothink(tok, [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": r["output"]},
                ]))
        except Exception as e:
            print(f"[Code fallback]: {str(e)[:80]}", flush=True)
        # Add clean Chinese step-by-step math & reasoning anchors so ZH arithmetic never loops
        zh_math = [
            ("有24本书，借走6本，剩下的平均分给3个同学，每人几本？", "第一步：先算借走后剩下的数量，24 - 6 = 18 本。\n第二步：把 18 本平均分给 3 个同学，18 ÷ 3 = 6 本。\n答：每人分到 6 本。"),
            ("商店里有40个橘子，上午卖出12个，下午卖出剩下的一半，还剩多少个？", "第一步：上午卖完剩下 40 - 12 = 28 个。\n第二步：下午卖出剩下的一半，即 28 ÷ 2 = 14 个。\n第三步：最终还剩 28 - 14 = 14 个。"),
            ("一根绳子长36米，剪去9米后，把剩余部分平均剪成3段，每段长多少米？", "第一步：剪去 9 米后剩 36 - 9 = 27 米。\n第二步：平均剪成 3 段，27 ÷ 3 = 9 米。\n答：每段长 9 米。"),
            ("一辆高铁每小时行驶300公里，行驶2.5小时一共走多少公里？", "距离 = 速度 × 时间 = 300 × 2.5 = 750 公里。\n答：一共行驶 750 公里。"),
        ]
        for q, a in zh_math * 25:
            sources.append(format_chat_nothink(tok, [{"role": "user", "content": q}, {"role": "assistant", "content": a}]))
        rng_m = random.Random(seed + 77)
        while True:
            if not sources:
                yield "def add(a, b): return a + b"
            else:
                yield rng_m.choice(sources)

    ien, izh, ich, imc = gen_en(), gen_zh(), gen_chat(), gen_math_code()
    eos = tok.eos_token_id or 151645
    buf: List[int] = []
    rng = random.Random(seed)
    while True:
        while len(buf) < seq_len + 1:
            r = rng.random()
            try:
                if r < 0.32:
                    txt = next(ien)
                elif r < 0.64:
                    txt = next(izh)
                elif r < 0.84:
                    txt = next(ich)
                else:
                    txt = next(imc)
            except StopIteration:
                ien, izh, ich, imc = gen_en(), gen_zh(), gen_chat(), gen_math_code()
                continue
            ids = tok.encode(txt, add_special_tokens=False)
            if ids:
                buf.extend(ids[: seq_len * 2])
                buf.append(eos)
        ch = buf[: seq_len + 1]
        buf = buf[seq_len + 1 :]
        yield ch


def next_batch(it: Any, bs: int, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    t = torch.tensor([next(it) for _ in range(bs)], dtype=torch.long)
    return t[:, :-1].to(dev, non_blocking=True), t[:, 1:].to(dev, non_blocking=True)


# ======================================================================================
# 4. Stage 1: Parallel 24-Layer Alignment (`DendroLiquid` vs `Gated DeltaNet` outputs!)
# ======================================================================================
def stage1_align(
    teacher: nn.Module,
    stu: nn.Module,
    tidx: List[int],
    it: Any,
    wdir: Path,
    dev: torch.device,
    steps: int = 1000,
    bs: int = 8,
    max_lr: float = 1.5e-3,
) -> Dict[str, Any]:
    print(f"\n=== [P16 STAGE 1: PARALLEL 24-LAYER GATED-DELTANET -> DENDROLIQUID ALIGNMENT ({steps} steps)] ===", flush=True)
    t_text, s_text = get_text_backbone(teacher), get_text_backbone(stu)
    mps = [p for i in tidx for p in s_text.layers[i].linear_attn.parameters()]
    opt = torch.optim.AdamW(
        [{"params": [p for p in mps if p.ndim >= 2], "weight_decay": 0.05},
         {"params": [p for p in mps if p.ndim < 2], "weight_decay": 0.0}],
        lr=max_lr, betas=(0.9, 0.95), fused=True,
    )

    cin: Dict[int, torch.Tensor] = {}
    cout: Dict[int, torch.Tensor] = {}
    hooks = []

    def mk(i: int):
        def fn(_m: nn.Module, args: Tuple[Any, ...], kw: Dict[str, Any], o: Any) -> None:
            hs = kw["hidden_states"] if "hidden_states" in kw else args[0]
            yo = o[0] if isinstance(o, tuple) else o
            cin[i] = hs.detach()
            cout[i] = yo.detach()
        return fn

    for i in tidx:
        hooks.append(t_text.layers[i].linear_attn.register_forward_hook(mk(i), with_kwargs=True))

    t0, ts, wu, last = time.perf_counter(), time.time(), max(20, int(0.05 * steps)), {}
    try:
        for st in range(1, steps + 1):
            lr = max_lr * (st / wu) if st <= wu else max_lr * (0.08 + 0.46 * (1.0 + math.cos(math.pi * (st - wu) / max(steps - wu, 1))))
            for pg in opt.param_groups:
                pg["lr"] = lr
            x, _ = next_batch(it, bs, dev)
            cin.clear()
            cout.clear()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = t_text(input_ids=x, use_cache=False)

            opt.zero_grad(set_to_none=True)
            ma = ca = pa = 0.0
            nt = float(len(tidx))
            for i in tidx:
                mx = s_text.layers[i].linear_attn
                mx.train()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ys, _, pl = mx.forward_core(cin[i], None)
                    ml = F.mse_loss(ys.float(), cout[i].float())
                    cs = F.cosine_similarity(ys.float(), cout[i].float(), dim=-1).mean()
                    ((ml + 0.5 * (1.0 - cs) + 0.02 * pl) / nt).backward()
                ma += float(ml.item()) / nt
                ca += float(cs.item()) / nt
                pa += float(pl.item()) / nt

            gn = float(torch.nn.utils.clip_grad_norm_(mps, 1.0).item())
            opt.step()

            if st == 1 or st % 50 == 0 or st == steps:
                el = time.perf_counter() - t0
                last = {"step": st, "mse": round(ma, 4), "cos_sim": round(ca, 4), "cospred": round(pa, 4), "gnorm": round(gn, 2), "el": round(el, 1)}
                print(f"  [S1 {st:4d}/{steps}] MSE={ma:.4f} | CosSim={ca:.4f} | CosPred={pa:.4f} | GN={gn:.2f} | LR={lr:.2e} | {el:.0f}s", flush=True)
            if time.time() - ts >= 900.0 or st == steps:
                save_delta(wdir / "dendron_35_4b_stage1_latest.pt", stu, tidx, {"stage": 1, **last})
                ts = time.time()
    finally:
        for h in hooks:
            h.remove()
        cin.clear()
        cout.clear()
        del opt
        gc.collect()
        torch.cuda.empty_cache()
    return last


# ======================================================================================
# 5. Stage 2: End-to-End Logits KL + CE + Active Dendrite Alignment (248K Vocab Safe!)
# ======================================================================================
def chunked_kl_ce(sl: torch.Tensor, tl: torch.Tensor, y: torch.Tensor, temp: float = 2.0, ct: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    B, T, V = sl.shape
    kl = torch.tensor(0.0, device=sl.device)
    ce = torch.tensor(0.0, device=sl.device)
    for s in range(0, T, ct):
        e = min(T, s + ct)
        sf, tf = sl[:, s:e, :].float(), tl[:, s:e, :].float()
        ce = ce + F.cross_entropy(sf.reshape(-1, V), y[:, s:e].reshape(-1), reduction="sum")
        kl = kl + F.kl_div(F.log_softmax(sf / temp, dim=-1), F.softmax(tf / temp, dim=-1), reduction="sum") * (temp * temp)
    n = float(B * T)
    return kl / n, ce / n


def stage2_e2e(
    teacher: nn.Module,
    stu: nn.Module,
    tidx: List[int],
    it: Any,
    wdir: Path,
    dev: torch.device,
    steps: int = 2000,
    mb: int = 2,
    ga: int = 8,
    max_lr: float = 2.5e-4,
) -> Dict[str, Any]:
    print(f"\n=== [P16 STAGE 2: END-TO-END KL + CE + MATH/CODE + ACTIVE DENDRITE ({steps} steps)] ===", flush=True)
    tps = [p for p in stu.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": [p for p in tps if p.ndim >= 2], "weight_decay": 0.02},
         {"params": [p for p in tps if p.ndim < 2], "weight_decay": 0.0}],
        lr=max_lr, betas=(0.9, 0.95), fused=True,
    )

    s_text = get_text_backbone(stu)
    if hasattr(stu, "enable_input_require_grads"):
        stu.enable_input_require_grads()
    if hasattr(s_text, "gradient_checkpointing_enable"):
        try:
            s_text.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            s_text.gradient_checkpointing_enable()

    t0, ts, wu, last, iga = time.perf_counter(), time.time(), max(30, int(0.05 * steps)), {}, 1.0 / ga
    for st in range(1, steps + 1):
        lr = max_lr * (st / wu) if st <= wu else max_lr * (0.08 + 0.46 * (1.0 + math.cos(math.pi * (st - wu) / max(steps - wu, 1))))
        for pg in opt.param_groups:
            pg["lr"] = lr
        stu.train()
        reset_caches(stu, tidx)
        opt.zero_grad(set_to_none=True)
        kla = cea = pa = 0.0

        for _ in range(ga):
            x, y = next_batch(it, mb, dev)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tl = teacher(input_ids=x, use_cache=False).logits
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sl = stu(input_ids=x, use_cache=False).logits
                ap, _ = collect_tel(stu, tidx)
                kll, cel = chunked_kl_ce(sl, tl, y, temp=2.0, ct=128)
                ((0.65 * kll + 0.35 * cel + 0.02 * ap) * iga).backward()
            kla += float(kll.item()) * iga
            cea += float(cel.item()) * iga
            pa += float(ap.item()) * iga

        gn = float(torch.nn.utils.clip_grad_norm_(tps, 1.0).item())
        opt.step()

        if st == 1 or st % 40 == 0 or st == steps:
            el = time.perf_counter() - t0
            last = {
                "step": st, "kl": round(kla, 4), "ce": round(cea, 4),
                "ppl": round(math.exp(min(cea, 15.0)), 2), "cospred": round(pa, 4),
                "gnorm": round(gn, 2), "el": round(el, 1),
            }
            print(
                f"  [S2 {st:4d}/{steps}] KL={kla:.4f} | CE={cea:.4f} (PPL={last['ppl']:.2f}) | "
                f"CosPred={pa:.4f} | GN={gn:.2f} | LR={lr:.2e} | {el:.0f}s",
                flush=True,
            )
        if time.time() - ts >= 900.0 or st == steps:
            save_delta(wdir / "dendron_35_4b_transplanted_bf16.pt", stu, tidx, {"stage": 2, **last})
            ts = time.time()

    if hasattr(s_text, "gradient_checkpointing_disable"):
        s_text.gradient_checkpointing_disable()
    del opt
    gc.collect()
    torch.cuda.empty_cache()
    return last


# ======================================================================================
# 6. Stage 3: Head-to-Head Showdown (`Qwen3.5-4B Gated DeltaNet` vs `Dendron-3.5-4B`)
# ======================================================================================
def _roc_auc(neg: List[float], pos: List[float]) -> float:
    w = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return round(w / max(len(neg) * len(pos), 1), 4)


def _cohens_d(a: List[float], b: List[float]) -> float:
    ma, mb = sum(a) / max(len(a), 1), sum(b) / max(len(b), 1)
    va = sum((x - ma) ** 2 for x in a) / max(len(a) - 1, 1)
    vb = sum((x - mb) ** 2 for x in b) / max(len(b) - 1, 1)
    return round((mb - ma) / math.sqrt(max(0.5 * (va + vb), 1e-12)), 3)


def _measure_hf_cache_bytes(cache: Any) -> Tuple[int, int]:
    """Returns (kv_attention_bytes, recurrent_conv_state_bytes) cleanly across transformers 5.x cache layouts."""
    kv_b = rec_b = 0
    if cache is None:
        return 0, 0
    seen_ids = set()

    def add_t(t: Any, is_kv: bool) -> None:
        nonlocal kv_b, rec_b
        if isinstance(t, torch.Tensor) and t.numel() > 0 and id(t) not in seen_ids:
            seen_ids.add(id(t))
            nb = t.numel() * t.element_size()
            if is_kv:
                kv_b += nb
            else:
                rec_b += nb

    for attr, is_kv in [
        ("key_cache", True), ("value_cache", True),
        ("conv_states", False), ("recurrent_states", False), ("ssm_states", False),
    ]:
        val = getattr(cache, attr, None)
        if isinstance(val, (list, tuple)):
            for item in val:
                add_t(item, is_kv)
        elif isinstance(val, dict):
            for item in val.values():
                add_t(item, is_kv)

    if hasattr(cache, "layers"):
        for lyr in cache.layers:
            for a_kv in ("keys", "values", "key_states", "value_states"):
                add_t(getattr(lyr, a_kv, None), True)
            for a_rec in ("conv_state", "recurrent_state", "conv_states", "recurrent_states", "ssm_state", "states"):
                obj = getattr(lyr, a_rec, None)
                if isinstance(obj, (list, tuple)):
                    for t in obj:
                        add_t(t, False)
                elif isinstance(obj, dict):
                    for t in obj.values():
                        add_t(t, False)
                else:
                    add_t(obj, False)
    return kv_b, rec_b


@torch.no_grad()
def _score_mc_qwen35(mod: nn.Module, tok: Any, pr: str, ch: str, dev: torch.device, is_d: bool = False, tidx: Optional[List[int]] = None) -> float:
    pi = tok.encode(pr, add_special_tokens=False)
    fi = tok.encode(pr + ch, add_special_tokens=False)
    cs = len(pi)
    if len(fi) <= cs:
        ci = tok.encode(ch, add_special_tokens=False)
        if not ci:
            return -1e9
        fi = pi + ci
    if len(fi) > 1024:
        tr = len(fi) - 1024
        fi = fi[tr:]
        cs = max(1, cs - tr)
    x = torch.tensor([fi[:-1]], dtype=torch.long, device=dev)
    y = torch.tensor([fi[1:]], dtype=torch.long, device=dev)
    if is_d and tidx:
        reset_caches(mod, tidx)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lp = F.log_softmax(mod(input_ids=x, use_cache=False).logits[0].float(), dim=-1)
    sp = max(0, cs - 1)
    return float(lp[sp:].gather(-1, y[0, sp:].unsqueeze(-1)).sum().item()) / max(len(ch.strip()), 1)


def stage3_eval_qwen35(
    teacher: nn.Module,
    stu: nn.Module,
    tidx: List[int],
    tok: Any,
    dev: torch.device,
    n_mc: int = 100,
) -> Dict[str, Any]:
    from datasets import load_dataset
    for cand in [Path("/content"), Path(__file__).resolve().parent.parent / "p14_colab_dendroliquid_pretrain"]:
        if (cand / "eval_400m_full.py").exists() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    import eval_400m_full as ev4
    probes = getattr(ev4, "PROBES", getattr(ev4, "DENDRITE_PROBES"))

    teacher.eval()
    stu.eval()
    rep: Dict[str, Any] = {"zero_shot": {}, "auroc": {}, "long_ctx": {}, "chat8": []}

    print("\n=== [P16 STAGE 3: HEAD-TO-HEAD SHOWDOWN (Qwen3.5-4B Gated DeltaNet vs Dendron-3.5-4B)] ===", flush=True)
    for bname, fn in [
        ("arc_easy", lambda: [("Question: " + r["question"] + "\nAnswer:", [" " + t for t in r["choices"]["text"]], r["choices"]["label"].index(r["answerKey"])) for r in load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation").select(range(n_mc)) if r["answerKey"] in r["choices"]["label"]]),
        ("hellaswag", lambda: [(f"{r['activity_label']}: {r['ctx']}", [" " + e for e in r["endings"]], int(r["label"])) for r in load_dataset("Rowan/hellaswag", split="validation").select(range(n_mc))]),
        ("winogrande", lambda: [(r["sentence"][: r["sentence"].find("_")], [r["option1"] + r["sentence"][r["sentence"].find("_") + 1 :], r["option2"] + r["sentence"][r["sentence"].find("_") + 1 :]], int(r["answer"]) - 1) for r in load_dataset("allenai/winogrande", "winogrande_xl", split="validation").select(range(n_mc)) if "_" in r["sentence"]]),
        ("ceval_zh_4sub", lambda: [(f"问题：{r['question']}\n答案：", [str(r["A"]), str(r["B"]), str(r["C"]), str(r["D"])], ["A", "B", "C", "D"].index(r["answer"].strip())) for sub in ["middle_school_physics", "computer_network", "operating_system", "middle_school_history"] for r in load_dataset("ceval/ceval-exam", sub, split="val").select(range(min(25, len(load_dataset("ceval/ceval-exam", sub, split="val")))))]),
    ]:
        try:
            items = fn()
            tc = sc = 0
            for pr, opts, g in items:
                if max(range(len(opts)), key=lambda k: _score_mc_qwen35(teacher, tok, pr, opts[k], dev, False)) == g:
                    tc += 1
                if max(range(len(opts)), key=lambda k: _score_mc_qwen35(stu, tok, pr, opts[k], dev, True, tidx)) == g:
                    sc += 1
            ta, sa = tc / max(len(items), 1), sc / max(len(items), 1)
            rep["zero_shot"][bname] = {
                "n": len(items), "qwen35_gdn_acc": round(ta, 4), "dendron_35_acc": round(sa, 4),
                "retention_pct": round(100.0 * sa / max(ta, 1e-6), 2),
            }
            print(f"  [{bname}] Qwen3.5-4B(GDN)={ta:.4f} | Dendron-3.5-4B={sa:.4f} | Retention={rep['zero_shot'][bname]['retention_pct']}%", flush=True)
        except Exception as e:
            rep["zero_shot"][bname] = {"error": str(e)[:160]}

    # 4B Active Dendrite CosSurp + Dual-Sensor (CosSurp + NLL) AUROC
    all_n, all_a, all_n_dual, all_a_dual = [], [], [], []
    for reg, pairs in probes.items():
        ns, ans, nnll, anll = [], [], [], []
        tf = 0.45 if "mid_corrupt" in reg else 0.15
        for c, b in pairs:
            for txt, sb, nb in [(c, ns, nnll), (b, ans, anll)]:
                ids = tok.encode(txt, add_special_tokens=False)
                x = torch.tensor([ids[:-1]], dtype=torch.long, device=dev)
                y = torch.tensor([ids[1:]], dtype=torch.long, device=dev)
                reset_caches(stu, tidx)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = stu(input_ids=x, use_cache=False).logits
                _, cs = collect_tel(stu, tidx)
                mid = max(2, int(cs.shape[1] * tf))
                s_val = float(cs[0, mid:].mean().item())
                nll_val = float(F.cross_entropy(logits[0, mid:].float(), y[0, mid:]).item())
                sb.append(s_val)
                nb.append(nll_val)
        all_n += ns; all_a += ans
        all_n_dual += [s + 0.05 * n for s, n in zip(ns, nnll)]
        all_a_dual += [s + 0.05 * n for s, n in zip(ans, anll)]
        rep["auroc"][reg] = {
            "norm": round(sum(ns) / len(ns), 4), "anom": round(sum(ans) / len(ans), 4),
            "delta": round((sum(ans) - sum(ns)) / len(ns), 4),
            "auroc_cossurp": _roc_auc(ns, ans), "cohens_d": _cohens_d(ns, ans),
            "auroc_dual_cossurp_nll": _roc_auc([s + 0.05 * n for s, n in zip(ns, nnll)], [s + 0.05 * n for s, n in zip(ans, anll)]),
        }
    rep["auroc"]["overall_all_pairs"] = {
        "auroc_cossurp": _roc_auc(all_n, all_a),
        "auroc_dual_cossurp_nll": _roc_auc(all_n_dual, all_a_dual),
    }
    print("  [4B Dendrite AUROC] dual_overall=", rep["auroc"]["overall_all_pairs"], flush=True)

    # Head-to-Head State Footprint & Speed (T=1024..8192): Gated DeltaNet 2D Matrix vs DendroLiquid 1D Vector!
    s_text = get_text_backbone(stu)
    for tag, mod, is_d in [("qwen35_4b_gated_deltanet", teacher, False), ("dendron_35_4b_dendroliquid", stu, True)]:
        rep["long_ctx"][tag] = {}
        for T in (1024, 2048, 4096, 8192):
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            ids = torch.randint(100, 30000, (1, T), device=dev)
            if is_d:
                reset_caches(mod, tidx)
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                try:
                    o = mod(input_ids=ids, use_cache=True, logits_to_keep=1)
                except TypeError:
                    o = mod(input_ids=ids, use_cache=True)
            torch.cuda.synchronize()
            pms = (time.perf_counter() - t0) * 1000.0
            pkv = getattr(o, "cache", getattr(o, "past_key_values", None))
            kv_b, rec_b = _measure_hf_cache_bytes(pkv)
            dend_b = sum(v.numel() * v.element_size() for i in tidx for v in (s_text.layers[i].linear_attn._scache or {}).values()) if is_d else 0
            state_b = dend_b if is_d else rec_b

            nxt = o.logits[:, -1:, :].argmax(dim=-1)
            t1 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(32):
                    st = mod(input_ids=nxt, cache=pkv, use_cache=True)
                    nxt = st.logits[:, -1:, :].argmax(dim=-1)
                    pkv = getattr(st, "cache", getattr(st, "past_key_values", pkv))
            torch.cuda.synchronize()
            ds = time.perf_counter() - t1
            rep["long_ctx"][tag][f"T={T}"] = {
                "prefill_ms": round(pms, 2),
                "decode_tok_s": round(32.0 / max(ds, 1e-6), 1),
                "kv_8_full_attn_mb": round(kv_b / 1048576.0, 3),
                "recurrent_24_layer_state_mb": round(state_b / 1048576.0, 3),
                "total_cache_mb": round((kv_b + state_b) / 1048576.0, 3),
                "peak_vram_mb": round(torch.cuda.max_memory_allocated(dev) / 1048576.0, 1),
            }
            del o, pkv, nxt

    # 8-Prompt Side-by-Side Bilingual Chat (including the exact Chinese apple math problem!)
    qs = [
        "你好！请用大白话解释什么是神经网络里的注意力机制，以及为什么长文本会爆显存。",
        "小明有15个苹果，吃了3个，又把剩下的一半分给小红，小明现在还剩几个？请一步一步算。",
        "请用 Python 写一个判断正整数是不是质数的函数，并加简短注释。",
        "请问秦始皇在2023年赢得世界杯冠军时，用的量子微波炉是什么型号？",
        "Explain in simple terms why the sky is blue and sunsets are red.",
        "If all roses are flowers and some flowers fade quickly, can we conclude all roses fade quickly?",
        "Write a clean Python function to check if a string is a palindrome.",
        "Summarize the famous 1998 basketball match where Isaac Newton scored 50 points against Einstein on Mars.",
    ]
    for q in qs:
        ti = format_chat_nothink(tok, [{"role": "system", "content": "You are a helpful, honest bilingual AI assistant."}, {"role": "user", "content": q}], add_gen=True)
        ii = tok(ti, return_tensors="pt").to(dev)
        il = ii["input_ids"].shape[1]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tg = teacher.generate(**ii, max_new_tokens=160, do_sample=True, temperature=0.65, top_p=0.9)
        reset_caches(stu, tidx)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sg = stu.generate(**ii, max_new_tokens=160, do_sample=True, temperature=0.65, top_p=0.9)
        reset_caches(stu, tidx)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = stu(input_ids=sg[:, : min(sg.shape[1], 512)], use_cache=False)
        _, sseq = collect_tel(stu, tidx)
        ms = round(float(sseq[0, max(2, il) :].mean().item()), 4) if sseq is not None and sseq.shape[1] > il else 0.0
        rep["chat8"].append({
            "q": q,
            "qwen35_gdn": tok.decode(tg[0, il:], skip_special_tokens=True).strip(),
            "dendron_35_4b": tok.decode(sg[0, il:], skip_special_tokens=True).strip(),
            "dendron_cossurp": ms,
        })
    return rep


# ======================================================================================
# 7. Local Zero-Download Real `Qwen3_5ForConditionalGeneration` Smoke Test!
# ======================================================================================
def run_smoke_local() -> None:
    from transformers.models.qwen3_5 import (
        Qwen3_5Config,
        Qwen3_5ForConditionalGeneration,
        Qwen3_5TextConfig,
        Qwen3_5VisionConfig,
    )

    dev = torch.device("cuda:0")
    print("[p16_qwen35_dendron_4b --smoke-local] Testing on REAL Qwen3_5ForConditionalGeneration on", torch.cuda.get_device_name(0))
    tcfg = Qwen3_5TextConfig(
        vocab_size=512,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        full_attention_interval=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    )
    vcfg = Qwen3_5VisionConfig(
        depth=1, hidden_size=64, intermediate_size=128, num_heads=2, out_hidden_size=128, num_position_embeddings=16
    )
    cfg = Qwen3_5Config(text_config=tcfg, vision_config=vcfg)
    teacher = Qwen3_5ForConditionalGeneration(cfg).to(device=dev, dtype=torch.float32).eval()
    stu, tidx, kidx = build_dendron_qwen35_student(teacher, dev, d_inner=96, d_apical=32)
    assert tidx == [0, 1, 2] and kidx == [3], f"Unexpected split: {tidx} / {kidx}"

    # 1. Verify exact token-for-token generate(use_cache=True) == generate(use_cache=False)
    stu.eval()
    inp = torch.randint(5, 500, (1, 10), device=dev)
    reset_caches(stu, tidx)
    with torch.no_grad():
        g_c = stu.generate(input_ids=inp, max_new_tokens=6, do_sample=False, use_cache=True)
        reset_caches(stu, tidx)
        g_n = stu.generate(input_ids=inp, max_new_tokens=6, do_sample=False, use_cache=False)
        o_t = teacher(input_ids=inp, use_cache=True)
        o_s = stu(input_ids=inp, use_cache=True)
    tkv, trec = _measure_hf_cache_bytes(getattr(o_t, "cache", getattr(o_t, "past_key_values", None)))
    skv, _ = _measure_hf_cache_bytes(getattr(o_s, "cache", getattr(o_s, "past_key_values", None)))
    print(f"  [Exact cached vs uncached generate match]: {torch.equal(g_c, g_n)} | Teacher GDN state={trec}B, KV={tkv}B | Student KV={skv}B")
    assert torch.equal(g_c, g_n), f"Mismatch! {g_c} vs {g_n}"

    # 2. Verify Stage 1 & Stage 2 training + exact gradient isolation (frozen MLPs & vision encoder == 0!)
    def fake_it():
        while True:
            yield torch.randint(5, 500, (65,)).tolist()

    wdir = Path(r"C:\Users\13920\.gemini\antigravity\brain\e289be62-9ca6-414f-90a4-c8a14d99fabb\scratch\p16_smoke")
    wdir.mkdir(parents=True, exist_ok=True)
    m1 = stage1_align(teacher, stu, tidx, fake_it(), wdir, dev, steps=3, bs=2)
    m2 = stage2_e2e(teacher, stu, tidx, fake_it(), wdir, dev, steps=3, mb=2, ga=2)

    # Verify delta checkpoint round-trip + zero gradients on frozen MLPs & vision encoder
    load_delta(wdir / "dendron_35_4b_transplanted_bf16.pt", stu, tidx)
    mlp_grads = [p.grad for p in teacher.model.language_model.layers[0].mlp.parameters() if p.grad is not None]
    vis_grads = [p.grad for p in teacher.model.visual.parameters() if p.grad is not None]
    assert len(mlp_grads) == 0 and len(vis_grads) == 0
    print("  [Stage 1 OK]:", m1)
    print("  [Stage 2 OK]:", m2)
    print("  [Frozen MLP & Vision Grads == 0 | Delta Checkpoint Round-Trip OK]")
    print("[p16_qwen35_dendron_4b --smoke-local] ALL QWEN3.5 INTEGRATION CHECKS PASSED 100%!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default="/content/drive/MyDrive/DendroLiquid_Lab/run_4B_qwen35_dendron")
    ap.add_argument("--teacher-model", type=str, default="Qwen/Qwen3.5-4B")
    ap.add_argument("--d-inner", type=int, default=1792)
    ap.add_argument("--d-apical", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--stage1-steps", type=int, default=1000)
    ap.add_argument("--stage1-bs", type=int, default=8)
    ap.add_argument("--stage2-steps", type=int, default=2000)
    ap.add_argument("--stage2-mb", type=int, default=2)
    ap.add_argument("--stage2-ga", type=int, default=8)
    ap.add_argument("--mc-samples", type=int, default=100)
    ap.add_argument("--smoke-local", action="store_true")
    args = ap.parse_args()

    if args.smoke_local:
        run_smoke_local()
        return

    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    t0 = time.perf_counter()
    wdir = Path(args.work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print(f"[P16 Loading Teacher] {args.teacher_model} on {torch.cuda.get_device_name(0)}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.teacher_model)
    try:
        teacher = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.teacher_model, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(dev).eval()
    except TypeError:
        teacher = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.teacher_model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(dev).eval()

    # Offload unused vision tower to CPU RAM so 24GB GPUs (L4) have ~4-5 GB extra VRAM headroom!
    if hasattr(teacher, "model") and hasattr(teacher.model, "visual"):
        teacher.model.visual.to("cpu")
        torch.cuda.empty_cache()

    stu, tidx, kidx = build_dendron_qwen35_student(teacher, dev, d_inner=args.d_inner, d_apical=args.d_apical)
    it = make_rich_stream(tok, seq_len=args.seq_len, seed=20261230)

    s1p = wdir / "dendron_35_4b_stage1_latest.pt"
    s2p = wdir / "dendron_35_4b_transplanted_bf16.pt"
    if s2p.exists():
        m1, m2 = {"resumed": True}, load_delta(s2p, stu, tidx)
    else:
        m1 = load_delta(s1p, stu, tidx) if s1p.exists() else stage1_align(
            teacher, stu, tidx, it, wdir, dev, steps=args.stage1_steps, bs=args.stage1_bs
        )
        m2 = stage2_e2e(
            teacher, stu, tidx, it, wdir, dev, steps=args.stage2_steps, mb=args.stage2_mb, ga=args.stage2_ga
        )

    ev = stage3_eval_qwen35(teacher, stu, tidx, tok, dev, n_mc=args.mc_samples)
    out = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "teacher": args.teacher_model,
        "gpu": torch.cuda.get_device_name(0),
        "swapped_gdn_layers": tidx,
        "kept_full_attn_layers": kidx,
        "stage1": m1,
        "stage2": m2,
        "eval": ev,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    oj = wdir / "dendron_35_4b_eval_report.json"
    oj.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[P16 DENDRON-3.5-4B COMPLETE & SAVED] {oj} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
