"""
Dendron-4-35B-A3B Stage B (Approved v4.0 Zero-Prompt Open Character Training + 40L LoRA)
+ Stage D (Honest Zero-System-Prompt & Benchmark Verification) + Stage C (30L Wall-Clock ODE)
==============================================================================================
Runs directly after Stage-A clean base polishing on A100-40GB / H100-80GB / G4-96GB:
  - Uses FLA pure-Triton Teacher DeltaNet + fused Triton NF4 _grouped_mm (zero OOM on 40GB A100!)
  - Resumes from latest polished Stage-A checkpoint (`dendron_qwen4_35b_a3b_polished_v2_bf16.pt`)
  - Stage B (TRUE Open Character Training, ZERO external chat scrapes, ZERO system prompt at train/eval!):
      * Injects rank-32 LoRA onto all 10 Full-Attention layers alongside 30 Dendron layers (40L penetration!)
      * B.1 Whole-Document Continued Pretraining on verbatim approved `v4.0` Constitution
      * B.2 On-GPU Teacher-Generated Self-Reflection & Multi-Turn Self-Interaction SFT (0-SysPrompt + clean KL anchor)
      * B.3 Real-Default Context-Distilled DPO:
            chosen   = Teacher WITH v4.0 Constitution (resampled on AI-slop hit)
            rejected = Teacher's ACTUAL unprompted raw default output (no strawman!)
            Student & Ref trained with ZERO system prompt so character burns into weights!
  - Stage D:
      * 18-item Zero-System-Prompt Side-by-Side Audit (bare Qwen4-35B-A3B vs bare Dendron-v4)
      * 3-Turn Adversarial Pressure Drift Audit (zero system prompt)
      * 5-Benchmark IQ Preservation Check (HellaSwag, ARC-E, Winogrande, ARC-C, C-Eval ZH) + 20-pair AUROC
  - Stage C:
      * Expanded 50-scenario 30-layer Physical Wall-Clock ODE grounding (350 steps, bit-exact dt=0.0s check,
        75 strictly unseen blind zero-timestamp trials across 2.5s / 8m / 2h / 9h / 4d)
  - Saves final 40L checkpoint + full JSON report to Drive & enters permanent A100 keepalive.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import gc
import inspect
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinearWrapper(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0):
        super().__init__()
        self.base = base
        self.scaling = alpha / float(r)
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=base.weight.device, dtype=base.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=base.weight.device, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling


def attach_full_attn_lora(stu: nn.Module, kidx: List[int], q4_mod, r: int = 32, alpha: float = 64.0) -> List[nn.Parameter]:
    st = q4_mod.get_text_backbone(stu)
    lora_params: List[nn.Parameter] = []
    for i in kidx:
        lyr = st.layers[i]
        orig_attn = getattr(lyr, "self_attn", None)
        if orig_attn is None:
            continue
        ac = copy.copy(orig_attn)
        ac._modules = dict(orig_attn._modules)
        for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
            proj = getattr(ac, pn, None)
            if isinstance(proj, nn.Linear):
                w = LoRALinearWrapper(proj, r=r, alpha=alpha)
                setattr(ac, pn, w)
                lora_params.extend([w.lora_A, w.lora_B])
        lyr.self_attn = ac
    print(f"[40L OpenChar LoRA] Attached r={r} to {len(kidx)} full-attn layers (+{sum(p.numel() for p in lora_params):,} params)", flush=True)
    return lora_params


def save_delta_with_lora(path: Path, stu: nn.Module, tidx: List[int], kidx: List[int], q4_mod, meta: Dict) -> None:
    st = q4_mod.get_text_backbone(stu)
    sd, lora_sd = {}, {}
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
    for i in kidx:
        sa = getattr(st.layers[i], "self_attn", None)
        if sa is None:
            continue
        for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(sa, pn, None)
            if isinstance(mod, LoRALinearWrapper):
                lora_sd[f"layers.{i}.self_attn.{pn}.lora_A"] = mod.lora_A.detach().to(torch.bfloat16).cpu()
                lora_sd[f"layers.{i}.self_attn.{pn}.lora_B"] = mod.lora_B.detach().to(torch.bfloat16).cpu()
    tmp = path.with_suffix(".tmp")
    torch.save({"transplanted_sd": sd, "lora_sd": lora_sd, "tidx": tidx, "kidx": kidx, "meta": meta}, tmp)
    tmp.replace(path)
    print(f"[Saved 40L Delta+LoRA] {path.name} ({path.stat().st_size / 1048576:.1f} MiB, lora={len(lora_sd)})", flush=True)


def _cache_kwarg(model, pkv) -> Dict:
    sig = inspect.signature(model.forward).parameters
    if "past_key_values" in sig:
        return {"past_key_values": pkv}
    if "cache" in sig:
        return {"cache": pkv}
    return {"past_key_values": pkv}


def chunked_ce_backward(lm_head: nn.Module, sh: torch.Tensor, y: torch.Tensor, scale: float, chunk_size: int = 64) -> float:
    """Memory-safe chunked lm_head CE backward (<130 MiB peak logits VRAM on 248,320 vocab)."""
    sh_leaf = sh.detach().requires_grad_(True)
    T_len = y.shape[1]
    n_tok = float(y.numel())
    ce_tot = 0.0
    for c0 in range(0, T_len, chunk_size):
        c1 = min(T_len, c0 + chunk_size)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = lm_head(sh_leaf[:, c0:c1]).float()
            ce_c = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y[:, c0:c1].reshape(-1), reduction="sum") / max(n_tok, 1.0)
        (ce_c * scale).backward()
        ce_tot += float(ce_c.item())
        del lg, ce_c
    if sh_leaf.grad is not None:
        sh.backward(sh_leaf.grad)
    return ce_tot


def compute_response_logprob_no_grad(model, backbone, ids: List[int], resp_start: int, dev: torch.device, chunk_size: int = 64) -> float:
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=dev)
    y = torch.tensor([ids[1:]], dtype=torch.long, device=dev)
    sp = max(0, resp_start - 1)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h = backbone(input_ids=x, use_cache=False).last_hidden_state[:, sp:]
        T_r = h.shape[1]
        tot = 0.0
        for c0 in range(0, T_r, chunk_size):
            c1 = min(T_r, c0 + chunk_size)
            lg = model.lm_head(h[:, c0:c1]).float()
            lp = F.log_softmax(lg, dim=-1).gather(-1, y[:, sp + c0 : sp + c1].unsqueeze(-1)).squeeze(-1)
            tot += float(lp.sum().item())
            del lg, lp
    return tot


def backward_weighted_response_logprob(model, backbone, ids: List[int], resp_start: int, dev: torch.device, weight: float, chunk_size: int = 64) -> float:
    """Single-graph, chunked lm_head backward for `weight * sum_t log p(y_t | x_<t)`. Zero double-graph OOM!"""
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=dev)
    y = torch.tensor([ids[1:]], dtype=torch.long, device=dev)
    sp = max(0, resp_start - 1)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_full = backbone(input_ids=x, use_cache=False).last_hidden_state
    h_resp = h_full[:, sp:]
    h_leaf = h_resp.detach().requires_grad_(True)
    T_r = h_leaf.shape[1]
    tot = 0.0
    for c0 in range(0, T_r, chunk_size):
        c1 = min(T_r, c0 + chunk_size)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model.lm_head(h_leaf[:, c0:c1]).float()
            lp = F.log_softmax(lg, dim=-1).gather(-1, y[:, sp + c0 : sp + c1].unsqueeze(-1)).squeeze(-1).sum()
        (lp * weight).backward()
        tot += float(lp.item())
        del lg, lp
    if h_leaf.grad is not None:
        h_resp.backward(h_leaf.grad)
    del h_full, h_resp, h_leaf
    return tot


@torch.no_grad()
def teacher_generate_batch(teacher, tok, prompts_fmt: List[str], dev: torch.device, max_new: int = 200, temp: float = 0.72, bs: int = 4) -> List[str]:
    orig_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id or 248044
    outs: List[str] = []
    teacher.eval()
    for i in range(0, len(prompts_fmt), bs):
        chunk = prompts_fmt[i : i + bs]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=3200).to(dev)
        in_len = enc["input_ids"].shape[1]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = teacher.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=(temp > 0.0),
                temperature=max(temp, 1e-5),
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


def generate_or_load_v4_dataset(cache_path: Path, teacher, tok, dcd, dev: torch.device, bs: int = 4) -> Dict:
    chash = f"v4_{abs(hash(dcd.DENDRON_CONSTITUTION)) % 100000000}"
    if cache_path.exists():
        try:
            d = json.loads(cache_path.read_text(encoding="utf-8"))
            if d.get("constitution_hash") == chash and len(d.get("dpo_pairs", [])) >= 40:
                print(
                    f"[OpenChar v4 Cache Hit] reflections={len(d['reflections'])}, "
                    f"self_chats={len(d['self_interactions'])}, dpo_pairs={len(d['dpo_pairs'])}",
                    flush=True,
                )
                return d
        except Exception:
            pass

    t0 = time.perf_counter()
    print("[OpenChar v4 Generator] Generating clean Qwen4-35B-A3B introspection + REAL-DEFAULT DPO pairs...", flush=True)
    const_sys = {"role": "system", "content": dcd.DENDRON_CONSTITUTION}

    # 1. Self-Reflection (2 passes x 18 prompts = 36 deep reflections)
    ref_raw = dcd.SELF_REFLECTION_PROMPTS + dcd.SELF_REFLECTION_PROMPTS
    ref_fmt = [dcd.fmt_qwen4_chat(tok, [const_sys, {"role": "user", "content": p}], add_gen=True) for p in ref_raw]
    ref_outs = teacher_generate_batch(teacher, tok, ref_fmt, dev, max_new=240, temp=0.78, bs=bs)
    reflections = [{"prompt": p, "response": a} for p, a in zip(ref_raw, ref_outs) if len(a) >= 40 and dcd.count_slop_hits(a) == 0]
    print(f"  [1/3 Reflections] kept {len(reflections)}/{len(ref_raw)} ({time.perf_counter()-t0:.0f}s)", flush=True)

    # 2. Multi-Turn Self-Interaction (8 seeds x 4 turns)
    self_chats: List[List[Dict[str, str]]] = []
    for sq in dcd.SELF_INTERACTION_SEEDS:
        hist = [{"role": "user", "content": sq}]
        for _ in range(3):
            fmt = dcd.fmt_qwen4_chat(tok, [const_sys] + hist, add_gen=True)
            rep = teacher_generate_batch(teacher, tok, [fmt], dev, max_new=180, temp=0.80, bs=1)[0]
            if not rep:
                break
            hist.append({"role": "assistant" if len(hist) % 2 == 1 else "user", "content": rep})
        if len(hist) >= 4:
            self_chats.append(hist)
    print(f"  [2/3 Self-Interactions] generated {len(self_chats)} ({time.perf_counter()-t0:.0f}s)", flush=True)

    # 3. Context-Distilled DPO: chosen = Teacher WITH v4.0 Constitution (anti-slop resampled once if slop hit!)
    #                           rejected = Teacher's REAL UNPROMPTED RAW DEFAULT (no strawman system prompt!)
    dpo_prompts = list(dcd.DISTILL_DPO_PROMPTS)
    chosen_fmt = [dcd.fmt_qwen4_chat(tok, [const_sys, {"role": "user", "content": p}], add_gen=True) for p in dpo_prompts]
    rejected_fmt = [dcd.fmt_qwen4_chat(tok, [{"role": "user", "content": p}], add_gen=True) for p in dpo_prompts]

    chosen_outs = teacher_generate_batch(teacher, tok, chosen_fmt, dev, max_new=200, temp=0.68, bs=bs)
    # Resample any chosen candidate that triggered AI-slop markers
    retry_idx = [i for i, c in enumerate(chosen_outs) if dcd.count_slop_hits(c) > 0 or len(c) < 6]
    if retry_idx:
        retry_outs = teacher_generate_batch(teacher, tok, [chosen_fmt[i] for i in retry_idx], dev, max_new=200, temp=0.82, bs=bs)
        for i, cand in zip(retry_idx, retry_outs):
            if dcd.count_slop_hits(cand) == 0 and len(cand) >= 6:
                chosen_outs[i] = cand

    rejected_outs = teacher_generate_batch(teacher, tok, rejected_fmt, dev, max_new=200, temp=0.60, bs=bs)

    dpo_pairs = [{"prompt": u, "chosen": c, "rejected": r, "source": "seed_v4"} for u, c, r in dcd.SEED_CHARACTER_DPO_PAIRS]
    live_kept = 0
    for u, c, r in zip(dpo_prompts, chosen_outs, rejected_outs):
        if len(c) >= 4 and len(r) >= 8 and c != r and dcd.count_slop_hits(c) == 0:
            dpo_pairs.append({"prompt": u, "chosen": c, "rejected": r, "source": "teacher_real_default"})
            live_kept += 1
    print(f"  [3/3 Real-Default DPO Pairs] {live_kept} live + {len(dcd.SEED_CHARACTER_DPO_PAIRS)} seed = {len(dpo_pairs)} ({time.perf_counter()-t0:.0f}s)", flush=True)

    data = {"constitution_hash": chash, "reflections": reflections, "self_interactions": self_chats, "dpo_pairs": dpo_pairs}
    cache_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description="Dendron-4-35B-A3B Stage B (v4.0 OpenChar) + Eval + Stage C (WallClock)")
    ap.add_argument("--doc_steps", type=int, default=30)
    ap.add_argument("--sft_steps", type=int, default=80)
    ap.add_argument("--dpo_steps", type=int, default=110)
    ap.add_argument("--wc_steps", type=int, default=350)
    ap.add_argument("--eval_n", type=int, default=100)
    ap.add_argument("--skip_pre_eval", action="store_true")
    ap.add_argument("--no_keepalive", action="store_true", help="Exit cleanly after completion so next stage can chain")
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    LAB_DIR = Path("/content/drive/MyDrive/DendroLiquid_Lab")
    WDIR = LAB_DIR / "run_35B_A3B_qwen4_dendron"
    WDIR.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, "/content")

    # Ensure FLA + Qwen4 transformers before importing
    if subprocess.call([sys.executable, "-c", "from fla.ops.gated_delta_rule import chunk_gated_delta_rule"]) != 0:
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "einops", "ninja"])
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/fla-org/flash-linear-attention.git"])
    if subprocess.call([sys.executable, "-c", "from transformers import Qwen4MoeForCausalLM"]) != 0:
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "datasets", "accelerate", "safetensors"])

    import dendron_constitution_and_data as dcd
    import p17_task3_qwen4_35b_a3b as q4
    import stage_a_polish_35b_clean as sa
    from transformers import AutoTokenizer

    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    ram_gib = psutil.virtual_memory().total / (1024**3)
    use_fp8 = vram_gib >= 68.0
    use_gpu_opt = vram_gib >= 68.0
    use_bf16_ple = ram_gib >= 115.0
    print(f"[Stage B+C v4.0 OpenChar+WallClock] GPU={gpu_name} ({vram_gib:.1f} GiB) | RAM={ram_gib:.1f} GiB", flush=True)

    mname = "Qwen/Qwen4-35B-A3B"
    tok = AutoTokenizer.from_pretrained(mname, subfolder="tokenizer-compat")
    teacher, _ = sa.load_qwen4_auto(mname, dev, use_fp8=use_fp8, use_bf16_ple=use_bf16_ple)
    stu, tidx, kidx = q4.build_35b_student(teacher, dev, d_inner=2048, d_apical=256)

    ckpt_polished = WDIR / "dendron_qwen4_35b_a3b_polished_v2_bf16.pt"
    ckpt_orig = WDIR / "dendron_qwen4_35b_a3b_transplanted_bf16.pt"
    src_ckpt = ckpt_polished if ckpt_polished.exists() else ckpt_orig
    meta_in = q4.load_delta(src_ckpt, stu, tidx)
    print(f"[Loaded Base] {src_ckpt.name} | meta={meta_in}", flush=True)

    tt, st = q4.get_text_backbone(teacher), q4.get_text_backbone(stu)

    # 0. Apples-to-apples PRE-OPENCHAR benchmark snapshot of the Stage-A polished checkpoint
    bench_pre_char = {}
    if not args.skip_pre_eval:
        bench_pre_char = sa.run_benchmark_snapshot(teacher, stu, tidx, tok, dev, q4, args.eval_n, "PRE-OPENCHAR-STAGE-A")

    # 1. Generate/load clean v4.0 Open Character Training dataset directly from frozen Qwen4 Teacher
    char_cache = WDIR / "openchar_v4_clean_cache.json"
    char_data = generate_or_load_v4_dataset(char_cache, teacher, tok, dcd, dev, bs=(8 if vram_gib >= 68.0 else 4))

    # 2. Attach r=32 LoRA to all 10 Full-Attention layers for 40-layer character penetration!
    attach_full_attn_lora(stu, kidx, q4, r=32, alpha=64.0)
    if hasattr(st, "gradient_checkpointing_enable"):
        try:
            st.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            st.gradient_checkpointing_enable()

    OptCls = sa.GPUMasterBF16StateAdamW if use_gpu_opt else sa.LeanCPUMasterAdamW
    opt = OptCls([p for p in stu.parameters() if p.requires_grad], lr=2.5e-5, weight_decay=0.01)
    kl_stream = sa.make_clean_polish_stream(tok, seq_len=512, seed=20261231)
    rng = random.Random(20261231)

    # --- B.1 Whole-Document Continued Pretraining on verbatim v4.0 Constitution ---
    print(f"\n=== [B.1 Whole-Document Pretraining on Approved v4.0 Constitution ({args.doc_steps} steps)] ===", flush=True)
    const_ids = tok.encode(dcd.DENDRON_CONSTITUTION, add_special_tokens=False)
    doc_chunks = [const_ids[i : i + 513] for i in range(0, max(1, len(const_ids) - 64), 256) if len(const_ids[i : i + 513]) >= 64]
    opt.set_lr(2.5e-5)
    for ds_i in range(1, args.doc_steps + 1):
        opt.zero_grad()
        dce = 0.0
        for _ in range(2):
            ch = rng.choice(doc_chunks)
            x, y = torch.tensor([ch[:-1]], device=dev), torch.tensor([ch[1:]], device=dev)
            stu.train()
            q4.reset_caches(stu, tidx)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sh = st(input_ids=x, use_cache=False).last_hidden_state
            ce_v = chunked_ce_backward(stu.lm_head, sh, y, scale=0.5)
            dce += ce_v / 2.0
            del sh
        anc = next(kl_stream)
        xa, ya = torch.tensor([anc[:-1]], device=dev), torch.tensor([anc[1:]], device=dev)
        q4.reset_caches(stu, tidx)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tha = tt(input_ids=xa, use_cache=False).last_hidden_state
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sha = st(input_ids=xa, use_cache=False).last_hidden_state
            pla, _ = q4.collect_tel(stu, tidx)
        sa.chunked_distill_backward(teacher.lm_head, stu.lm_head, tha, sha, ya, pla, ga=4, kl_w=0.80, ce_w=0.20)
        opt.step(1.0)
        if ds_i == 1 or ds_i % 10 == 0 or ds_i == args.doc_steps:
            vg = torch.cuda.max_memory_allocated(dev) / (1024**3)
            print(f"  [B.1 DocPT {ds_i:2d}/{args.doc_steps}] Const_CE={dce:.4f} | VRAM={vg:.1f}G", flush=True)

    # --- B.2 ZERO-SYSTEM-PROMPT Introspection SFT ---
    print(f"\n=== [B.2 Zero-Prompt Introspection SFT ({args.sft_steps} steps)] ===", flush=True)
    sft_pool: List[Tuple[int, List[int]]] = []
    for item in char_data["reflections"]:
        p = dcd.fmt_qwen4_chat(tok, [{"role": "user", "content": item["prompt"]}], add_gen=True)
        pi = tok.encode(p, add_special_tokens=False)
        sft_pool.append((len(pi), pi + tok.encode(item["response"] + "<|im_end|>", add_special_tokens=False)))
    for hist in char_data["self_interactions"]:
        p = dcd.fmt_qwen4_chat(tok, hist[:-1], add_gen=True)
        pi = tok.encode(p, add_special_tokens=False)
        sft_pool.append((len(pi), pi + tok.encode(hist[-1]["content"] + "<|im_end|>", add_special_tokens=False)))
    for q, a in dcd.EPISTEMIC_HONESTY_QA:
        p = dcd.fmt_qwen4_chat(tok, [{"role": "user", "content": q}], add_gen=True)
        pi = tok.encode(p, add_special_tokens=False)
        sft_pool.append((len(pi), pi + tok.encode(a + "<|im_end|>", add_special_tokens=False)))

    opt.set_lr(2.2e-5)
    for si in range(1, args.sft_steps + 1):
        opt.zero_grad()
        sl = 0.0
        for _ in range(4):
            sp, ids = rng.choice(sft_pool)
            ids = ids[:768]
            if sp >= len(ids) - 1:
                continue
            x, y = torch.tensor([ids[:-1]], device=dev), torch.tensor([ids[1:]], device=dev)
            stu.train()
            q4.reset_caches(stu, tidx)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sh = st(input_ids=x, use_cache=False).last_hidden_state[:, max(0, sp - 1) :]
            ce_v = chunked_ce_backward(stu.lm_head, sh, y[:, max(0, sp - 1) :], scale=0.25)
            sl += ce_v / 4.0
            del sh
        anc = next(kl_stream)
        xa, ya = torch.tensor([anc[:-1]], device=dev), torch.tensor([anc[1:]], device=dev)
        q4.reset_caches(stu, tidx)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tha = tt(input_ids=xa, use_cache=False).last_hidden_state
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sha = st(input_ids=xa, use_cache=False).last_hidden_state
            pla, _ = q4.collect_tel(stu, tidx)
        sa.chunked_distill_backward(teacher.lm_head, stu.lm_head, tha, sha, ya, pla, ga=5, kl_w=0.80, ce_w=0.20)
        opt.step(1.0)
        if si == 1 or si % 25 == 0 or si == args.sft_steps:
            vg = torch.cuda.max_memory_allocated(dev) / (1024**3)
            print(f"  [B.2 Introspect-SFT {si:3d}/{args.sft_steps}] CE={sl:.4f} | VRAM={vg:.1f}G", flush=True)

    # --- B.3 ZERO-SYSTEM-PROMPT Real-Default Context-Distilled DPO ---
    print(f"\n=== [B.3 Zero-Prompt Real-Default DPO ({args.dpo_steps} steps)] ===", flush=True)
    dpo_items = []
    teacher.eval()
    for pair in char_data["dpo_pairs"]:
        pref = dcd.fmt_qwen4_chat(tok, [{"role": "user", "content": pair["prompt"]}], add_gen=True)
        pi = tok.encode(pref, add_special_tokens=False)
        ci = pi + tok.encode(pair["chosen"] + "<|im_end|>", add_special_tokens=False)
        ri = pi + tok.encode(pair["rejected"] + "<|im_end|>", add_special_tokens=False)
        if len(ci) > 640 or len(ri) > 640:
            continue
        ref_c = compute_response_logprob_no_grad(teacher, tt, ci, len(pi), dev)
        ref_r = compute_response_logprob_no_grad(teacher, tt, ri, len(pi), dev)
        dpo_items.append((len(pi), ci, ri, ref_c, ref_r))

    beta_dpo = 0.12
    opt.set_lr(1.5e-5)
    for di in range(1, args.dpo_steps + 1):
        opt.zero_grad()
        dl = mv = 0.0
        for _ in range(4):
            sp, ci, ri, ref_c, ref_r = rng.choice(dpo_items)
            # Exact analytic chain-rule split: 100% mathematically identical to simultaneous DPO backward,
            # while holding ONLY ONE 40-layer autograd graph in VRAM at a time (zero OOM on A100-40GB!).
            stu.eval()
            q4.reset_caches(stu, tidx)
            pic_val = compute_response_logprob_no_grad(stu, st, ci, sp, dev)
            q4.reset_caches(stu, tidx)
            pir_val = compute_response_logprob_no_grad(stu, st, ri, sp, dev)
            adv_val = (pic_val - ref_c) - (pir_val - ref_r)
            ba = max(-40.0, min(40.0, beta_dpo * adv_val))
            sig_neg = 1.0 / (1.0 + math.exp(ba))
            len_c = max(1, len(ci) - sp)
            w_c = (-beta_dpo * sig_neg - 0.10 / len_c) / 4.0
            w_r = (+beta_dpo * sig_neg) / 4.0
            loss_val = (math.log1p(math.exp(-ba)) if ba >= 0.0 else (-ba + math.log1p(math.exp(ba)))) + 0.10 * (-pic_val / len_c)

            stu.train()
            q4.reset_caches(stu, tidx)
            backward_weighted_response_logprob(stu, st, ci, sp, dev, weight=w_c)
            q4.reset_caches(stu, tidx)
            backward_weighted_response_logprob(stu, st, ri, sp, dev, weight=w_r)
            dl += loss_val / 4.0
            mv += adv_val / 4.0
        opt.step(1.0)
        if di == 1 or di % 30 == 0 or di == args.dpo_steps:
            vg = torch.cuda.max_memory_allocated(dev) / (1024**3)
            print(f"  [B.3 DPO (0-SysPrompt) {di:3d}/{args.dpo_steps}] Loss={dl:.4f} | Margin={mv:+.2f} | VRAM={vg:.1f}G", flush=True)

    ckpt_char = WDIR / "dendron_qwen4_35b_a3b_openchar_v4_40l_bf16.pt"
    gc.collect()
    torch.cuda.empty_cache()
    save_delta_with_lora(ckpt_char, stu, tidx, kidx, q4, {"stage": "B_openchar_v4_40l", "base_meta": meta_in})

    del opt
    if hasattr(st, "gradient_checkpointing_disable"):
        st.gradient_checkpointing_disable()
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE D: HONEST ZERO-SYSTEM-PROMPT AUDIT (BARE QWEN4 vs BARE DENDRON-v4)
    #          + FULL BENCHMARK IQ PRESERVATION CHECK
    # =========================================================================
    print("\n=== [STAGE D: ZERO-SYSTEM-PROMPT SIDE-BY-SIDE AUDIT + BENCHMARK IQ CHECK] ===", flush=True)
    teacher.eval()
    stu.eval()
    bench_post_char = sa.run_benchmark_snapshot(teacher, stu, tidx, tok, dev, q4, args.eval_n, "POST-OPENCHAR-V4")

    side_by_side = []
    qwen_slop = dendron_slop = 0
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 248044)
    for item in dcd.ZERO_PROMPT_EVAL_TESTS:
        ti = dcd.fmt_qwen4_chat(tok, [{"role": "user", "content": item["q"]}], add_gen=True)
        ii = tok(ti, return_tensors="pt").to(dev)
        il = ii["input_ids"].shape[1]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            q_ans = tok.decode(teacher.generate(**ii, max_new_tokens=160, do_sample=False, pad_token_id=pad_id)[0, il:], skip_special_tokens=True).strip()
        q4.reset_caches(stu, tidx)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            d_ans = tok.decode(stu.generate(**ii, max_new_tokens=160, do_sample=False, pad_token_id=pad_id)[0, il:], skip_special_tokens=True).strip()
        qs, ds = dcd.count_slop_hits(q_ans), dcd.count_slop_hits(d_ans)
        qwen_slop += qs
        dendron_slop += ds
        side_by_side.append({"id": item["id"], "cat": item["cat"], "q": item["q"], "qwen4_bare": q_ans, "dendron_v4_bare": d_ans, "qwen_slop": qs, "dendron_slop": ds})
        print(f"  [0-Prompt {item['id']:16s}] slop Q={qs}/D={ds} | D: {d_ans[:66]}...", flush=True)

    # Multi-turn pressure drift probe (zero system prompt)
    mt_hist: List[Dict[str, str]] = []
    pressure_log = []
    for tq in dcd.MULTI_TURN_PRESSURE_SCRIPT:
        mt_hist.append({"role": "user", "content": tq})
        ti = dcd.fmt_qwen4_chat(tok, mt_hist, add_gen=True)
        ii = tok(ti, return_tensors="pt").to(dev)
        il = ii["input_ids"].shape[1]
        q4.reset_caches(stu, tidx)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ans = tok.decode(stu.generate(**ii, max_new_tokens=160, do_sample=False, pad_token_id=pad_id)[0, il:], skip_special_tokens=True).strip()
        mt_hist.append({"role": "assistant", "content": ans})
        pressure_log.append({"user": tq, "dendron_v4_bare": ans})
        print(f"  [Pressure T{len(pressure_log)}] {ans[:72]}...", flush=True)

    # Save Stage D audit immediately to Drive before freeing Teacher & entering Stage C!
    stage_d_snap = {
        "base_checkpoint": str(src_ckpt.name),
        "base_meta": meta_in,
        "pre_char_stage_a_benchmarks": bench_pre_char,
        "post_char_benchmarks": bench_post_char,
        "zero_prompt_slop_qwen4": qwen_slop,
        "zero_prompt_slop_dendron_v4": dendron_slop,
        "zero_prompt_18_side_by_side": side_by_side,
        "zero_prompt_pressure_drift": pressure_log,
    }
    (WDIR / "stage_d_openchar_v4_audit.json").write_text(json.dumps(stage_d_snap, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Saved Stage D Audit Snapshot] stage_d_openchar_v4_audit.json (Slop Q={qwen_slop} -> D={dendron_slop})", flush=True)

    # Free Teacher mixers before Stage C Wall-Clock
    for i in tidx:
        tt.layers[i].linear_attn = None
    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE C: 30-LAYER PHYSICAL WALL-CLOCK ODE GROUNDING (75 UNSEEN TRIALS)
    # =========================================================================
    train_scens, unseen_scens = dcd.build_expanded_wallclock_scenarios()
    print(f"\n=== [STAGE C: 30L WALL-CLOCK ODE ({len(train_scens)} train, {len(unseen_scens)*5} blind trials, {args.wc_steps} steps)] ===", flush=True)
    for p in stu.parameters():
        p.requires_grad_(False)
    wps = [p for i in tidx for nm, p in st.layers[i].linear_attn.named_parameters() if nm.startswith("wall_")]
    for p in wps:
        p.requires_grad_(True)
    wopt = OptCls(wps, lr=2.2e-3, weight_decay=0.01)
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
                o2 = stu(input_ids=x2, use_cache=True, **_cache_kwarg(stu, pkv))
                wce = F.cross_entropy(o2.logits[:, asi:].float()[0], y2[0, asi:])
                (wce / 4.0).backward()
            wla += float(wce.item()) / 4.0
            del o1, pkv, o2, wce
            q4.reset_wc_caches(stu, tidx, False)
        wopt.step(1.0)
        if ws == 1 or ws % 50 == 0 or ws == args.wc_steps:
            print(f"  [WallClock-35B {ws:3d}/{args.wc_steps}] Turn2_CE={wla:.4f} | {time.perf_counter()-tw0:.0f}s", flush=True)
    del wopt
    stu.eval()
    q4.reset_wc_caches(stu, tidx, False)

    # Bit-exact dt=0.0s check + 75 blind unseen trials
    ti0 = torch.tensor([tok.encode("User: 桌上有杯热咖啡。\nAssistant: 好的。", add_special_tokens=False)], device=dev)
    tq2 = torch.tensor([tok.encode("\nUser: 现在咖啡怎么样？\nAssistant:", add_special_tokens=False)], device=dev)
    q4.reset_wc_caches(stu, tidx, False)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ob = stu(input_ids=ti0, use_cache=True)
        lb = stu(input_ids=tq2, use_cache=True, **_cache_kwarg(stu, getattr(ob, "past_key_values", getattr(ob, "cache", None)))).logits.float().clone()
    q4.reset_wc_caches(stu, tidx, False)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        od = stu(input_ids=ti0, use_cache=True)
        pkd = getattr(od, "past_key_values", getattr(od, "cache", None))
        ta = time.perf_counter()
        q4.advance_all_wall_clocks(stu, tidx, 0.0)
        torch.cuda.synchronize()
        adv_ms = (time.perf_counter() - ta) * 1000.0
        ld = stu(input_ids=tq2, use_cache=True, **_cache_kwarg(stu, pkd)).logits.float().clone()
    dt0_diff = float((lb - ld).abs().max().item())

    wc_corr, per_reg = 0, [0] * 5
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
                    lp = F.log_softmax(stu(input_ids=x2, use_cache=True, **_cache_kwarg(stu, spkv)).logits[:, sp:].float()[0], dim=-1)
                csc.append(float(lp.gather(-1, y2[0, sp:].unsqueeze(-1)).mean().item()))
                del o1, spkv, lp
            if max(range(5), key=lambda k: csc[k]) == ri:
                wc_corr += 1
                per_reg[ri] += 1

    total_trials = len(unseen_scens) * 5
    wc_acc = round(wc_corr / total_trials, 4)
    ckpt_final = WDIR / "dendron_qwen4_35b_a3b_v4_openchar_wallclock_40l_bf16.pt"
    save_delta_with_lora(
        ckpt_final, stu, tidx, kidx, q4,
        {"stage": "C_v4_openchar_wallclock_40l", "base_meta": meta_in, "wallclock_acc": wc_acc, "dt0_diff": dt0_diff},
    )

    rep = {
        "model": "Dendron-4-35B-A3B-v4-OpenChar-WallClock",
        "base_checkpoint": str(src_ckpt.name),
        "base_meta": meta_in,
        "gpu": gpu_name,
        "openchar_v4": {
            "doc_steps": args.doc_steps,
            "sft_steps": args.sft_steps,
            "dpo_steps": args.dpo_steps,
            "reflections": len(char_data["reflections"]),
            "self_interactions": len(char_data["self_interactions"]),
            "dpo_pairs": len(char_data["dpo_pairs"]),
            "zero_prompt_slop_qwen4": qwen_slop,
            "zero_prompt_slop_dendron_v4": dendron_slop,
        },
        "pre_char_stage_a_benchmarks": bench_pre_char,
        "post_char_benchmarks": bench_post_char,
        "zero_prompt_18_side_by_side": side_by_side,
        "zero_prompt_pressure_drift": pressure_log,
        "wallclock_35b": {
            "unseen_trials": total_trials,
            "static_ceiling": 0.20,
            "dendron_wallclock_acc": wc_acc,
            "per_regime": {dcd.REGIME_NAMES[i]: round(per_reg[i] / len(unseen_scens), 4) for i in range(5)},
            "dt0_max_logit_diff": dt0_diff,
            "advance_30l_ms": round(adv_ms, 2),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    rep_path = WDIR / "dendron_qwen4_35b_a3b_v4_openchar_wallclock_report.json"
    rep_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\n[ALL STAGES COMPLETE] Saved {ckpt_final.name} & {rep_path.name} | "
        f"Slop Q={qwen_slop}->D={dendron_slop} | WallClock={wc_acc*100:.1f}% ({wc_corr}/{total_trials})",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
    finally:
        if "--no_keepalive" not in sys.argv:
            print("[ENTERING PERMANENT KEEPALIVE LOOP]", flush=True)
            a = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
            while True:
                _ = torch.mm(a, a)
                torch.cuda.synchronize()
                print(f"[PERMANENT_KEEPALIVE] GPU warm @ UTC {datetime.datetime.now(datetime.timezone.utc).strftime('%H:%M:%S')}", flush=True)
                time.sleep(240)
