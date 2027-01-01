"""
Unified Single-Load Finisher: Stage E (Unseen-20 + 30L/40L Ablation) + Stage C (30L Wall-Clock ODE)
+ Emotional Afterglow Probe + Blind A/B Payload Export (`stage_ce_finish_from_openchar.py`)
===================================================================================================
Resumes directly from the already-saved `dendron_qwen4_35b_a3b_openchar_v4_40l_bf16.pt` (and
`stage_d_openchar_v4_audit.json`) on Google Drive:
  - Streams Qwen/Qwen4-35B-A3B ONCE;
  - Uses native PyTorch `bmm` for short sequences (`N <= 64`), completely eliminating the Blackwell
    `sm_120` small-M empty-expert `torch._grouped_mm` kernel crash during Wall-Clock training!
  - Runs:
      1. Contamination split audit on Stage-D 18 items + 0%-overlap verification on Unseen 20;
      2. 3-Way Unseen-20 Zero-Prompt Eval + Unseen 3-Turn Pressure (`Qwen4` vs `30L-NoLoRA` vs `40L-Full`);
      3. Frees Teacher -> Runs Stage C 30L Physical Wall-Clock ODE (`280` steps + `dt=0.0s` bit-exact check +
         `75` blind unseen trials) -> Saves `dendron_qwen4_35b_a3b_v4_openchar_wallclock_40l_bf16.pt`;
      4. Runs 4 Emotional Afterglow probes (`2.5s`, `8min`, `9hr`, `4days`) on the trained Wall-Clock model;
      5. Saves `dendron_qwen4_35b_a3b_v4_openchar_wallclock_report.json`,
         `stage_e_unseen_ablation_afterglow_report.json`, and `blind_ab_20_unseen_payload.json`,
         then enters permanent GPU keepalive.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import psutil
import torch
import torch.nn.functional as F


def save_toggleable_40l(path: Path, stu, tidx: List[int], kidx: List[int], q4_mod, meta: Dict) -> None:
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
        sa_m = getattr(st.layers[i], "self_attn", None)
        if sa_m is None:
            continue
        for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(sa_m, pn, None)
            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
                lora_sd[f"layers.{i}.self_attn.{pn}.lora_A"] = mod.lora_A.detach().to(torch.bfloat16).cpu()
                lora_sd[f"layers.{i}.self_attn.{pn}.lora_B"] = mod.lora_B.detach().to(torch.bfloat16).cpu()
    tmp = path.with_suffix(".tmp")
    torch.save({"transplanted_sd": sd, "lora_sd": lora_sd, "tidx": tidx, "kidx": kidx, "meta": meta}, tmp)
    tmp.replace(path)
    print(f"[Saved Final 40L WallClock+OpenChar] {path.name} ({path.stat().st_size / 1048576:.1f} MiB, lora={len(lora_sd)})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wc_steps", type=int, default=280)
    ap.add_argument("--max_new", type=int, default=170)
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    LAB_DIR = Path("/content/drive/MyDrive/DendroLiquid_Lab")
    WDIR = LAB_DIR / "run_35B_A3B_qwen4_dendron"
    import shutil
    for src_p, dst_nm in [
        (LAB_DIR / "code_turbo" / "triton_cfc_kernels_v2.py", "triton_cfc_kernels_v2.py"),
        (LAB_DIR / "code_turbo" / "dendroliquid_v2_model.py", "dendroliquid_v2_model.py"),
        (LAB_DIR / "code_p15" / "eval_400m_full.py", "eval_400m_full.py"),
        (LAB_DIR / "code_p17" / "p17_tasks12_wallclock_and_hf.py", "p17_tasks12_wallclock_and_hf.py"),
        (LAB_DIR / "code_p17" / "p17_task3_qwen4_35b_a3b.py", "p17_task3_qwen4_35b_a3b.py"),
    ]:
        if src_p.exists():
            shutil.copy2(src_p, Path("/content") / dst_nm)
    sys.path.insert(0, "/content")

    if subprocess.call([sys.executable, "-c", "from fla.ops.gated_delta_rule import chunk_gated_delta_rule"]) != 0:
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "einops", "ninja"])
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/fla-org/flash-linear-attention.git"])
    if subprocess.call([sys.executable, "-c", "from transformers import Qwen4MoeForCausalLM"]) != 0:
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "datasets", "accelerate", "safetensors"])
    if subprocess.call([sys.executable, "-c", "from transformers import Qwen4MoeForCausalLM"]) != 0:
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/huggingface/transformers.git"])

    import dendron_constitution_and_data as dcd
    import p17_task3_qwen4_35b_a3b as q4
    import stage_a_polish_35b_clean as sa
    import stage_e_unseen_ablation_and_afterglow as se
    from transformers import AutoTokenizer

    # 1. Contamination Audit
    train_pool = (
        list(dcd.SELF_REFLECTION_PROMPTS)
        + list(dcd.SELF_INTERACTION_SEEDS)
        + list(dcd.DISTILL_DPO_PROMPTS)
        + [x[0] for x in dcd.SEED_CHARACTER_DPO_PAIRS]
        + [x[0] for x in dcd.EPISTEMIC_HONESTY_QA]
    )
    old18_audit = []
    for it in dcd.ZERO_PROMPT_EVAL_TESTS:
        j, mp = se.max_jaccard_against_pool(it["q"], train_pool)
        old18_audit.append({"id": it["id"], "cat": it["cat"], "jaccard_4gram": round(j, 3), "contaminated": j >= 0.25, "closest_train": mp[:60]})
    n_old_contam = sum(1 for x in old18_audit if x["contaminated"])
    unseen20_audit = []
    for it in se.UNSEEN_20_EVAL_TESTS:
        j, mp = se.max_jaccard_against_pool(it["q"], train_pool)
        unseen20_audit.append({"id": it["id"], "jaccard_4gram": round(j, 3)})
        assert j < 0.20, f"Overlap {j} on {it['id']}"
    print(f"[Audit] Stage-D 18: {n_old_contam}/18 contaminated | Stage-E Unseen-20: 0/20 contaminated (max Jaccard={max(x['jaccard_4gram'] for x in unseen20_audit):.3f})", flush=True)

    stage_d_snap = {}
    stage_d_split_summary = {}
    sd_path = WDIR / "stage_d_openchar_v4_audit.json"
    if sd_path.exists():
        stage_d_snap = json.loads(sd_path.read_text(encoding="utf-8"))
        c_map = {x["id"]: x["contaminated"] for x in old18_audit}
        c_rows = [r for r in stage_d_snap.get("zero_prompt_18_side_by_side", []) if c_map.get(r["id"], False)]
        u_rows = [r for r in stage_d_snap.get("zero_prompt_18_side_by_side", []) if not c_map.get(r["id"], False)]
        stage_d_split_summary = {
            "contaminated_count": len(c_rows),
            "contaminated_slop_qwen4": sum(r["qwen_slop"] for r in c_rows),
            "contaminated_slop_dendron": sum(r["dendron_slop"] for r in c_rows),
            "clean_count": len(u_rows),
            "clean_slop_qwen4": sum(r["qwen_slop"] for r in u_rows),
            "clean_slop_dendron": sum(r["dendron_slop"] for r in u_rows),
        }
        print(f"[Stage-D Honest Split] {stage_d_split_summary}", flush=True)

    # 2. Single Load of Qwen4-35B-A3B + Saved 40L OpenChar-v4 Checkpoint
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    ram_gib = psutil.virtual_memory().total / (1024**3)
    use_fp8 = vram_gib >= 68.0
    use_gpu_opt = vram_gib >= 68.0
    use_bf16_ple = ram_gib >= 115.0
    print(f"[Stage C+E Unified Finisher] GPU={gpu_name} ({vram_gib:.1f} GiB) | RAM={ram_gib:.1f} GiB", flush=True)

    mname = "Qwen/Qwen4-35B-A3B"
    tok = AutoTokenizer.from_pretrained(mname, subfolder="tokenizer-compat")
    teacher, _ = sa.load_qwen4_auto(mname, dev, use_fp8=use_fp8, use_bf16_ple=use_bf16_ple)
    stu, tidx, kidx = q4.build_35b_student(teacher, dev, d_inner=2048, d_apical=256)

    ckpt_char = WDIR / "dendron_qwen4_35b_a3b_openchar_v4_40l_bf16.pt"
    assert ckpt_char.exists(), f"Missing {ckpt_char}!"
    meta_in, lora_wrappers = se.load_40l_toggleable(ckpt_char, stu, tidx, kidx, q4)
    teacher.eval()
    stu.eval()

    def set_lora(flag: bool) -> None:
        for w in lora_wrappers:
            w.enabled = flag

    # 3. Stage E.1 & E.2 (While Teacher is still in memory! Note wall_ params have exact 0 effect at normal use_cache=False/dt=0!)
    print("\n=== [1/3 STAGE E.1: STRICTLY UNSEEN 20-ITEM 3-WAY ABLATION (QWEN4 vs 30L-NO-LORA vs 40L-FULL)] ===", flush=True)
    unseen_results = []
    totals = {
        "qwen4_bare": {"slop": 0, "habits": 0, "chars": 0},
        "dendron_30l_no_lora": {"slop": 0, "habits": 0, "chars": 0},
        "dendron_40l_full": {"slop": 0, "habits": 0, "chars": 0},
    }
    same_30_40 = 0
    for idx, item in enumerate(se.UNSEEN_20_EVAL_TESTS, 1):
        q_ans = se.generate_one_zero_prompt(teacher, tok, item["q"], dcd, dev, is_dendron=False, max_new=args.max_new)
        set_lora(False)
        d30_ans = se.generate_one_zero_prompt(stu, tok, item["q"], dcd, dev, is_dendron=True, tidx=tidx, q4_mod=q4, max_new=args.max_new)
        set_lora(True)
        d40_ans = se.generate_one_zero_prompt(stu, tok, item["q"], dcd, dev, is_dendron=True, tidx=tidx, q4_mod=q4, max_new=args.max_new)

        for key, txt in [("qwen4_bare", q_ans), ("dendron_30l_no_lora", d30_ans), ("dendron_40l_full", d40_ans)]:
            totals[key]["slop"] += dcd.count_slop_hits(txt)
            totals[key]["habits"] += se.count_habit_hits(txt)
            totals[key]["chars"] += len(txt)

        j_q_30, _ = se.max_jaccard_against_pool(d30_ans, [q_ans])
        j_30_40, _ = se.max_jaccard_against_pool(d40_ans, [d30_ans])
        j_q_40, _ = se.max_jaccard_against_pool(d40_ans, [q_ans])
        if j_30_40 >= 0.55:
            same_30_40 += 1

        row = {
            "id": item["id"],
            "cat": item["cat"],
            "q": item["q"],
            "qwen4_bare": q_ans,
            "dendron_30l_no_lora": d30_ans,
            "dendron_40l_full": d40_ans,
            "metrics": {
                "slop_q": dcd.count_slop_hits(q_ans),
                "slop_30l": dcd.count_slop_hits(d30_ans),
                "slop_40l": dcd.count_slop_hits(d40_ans),
                "habits_q": se.count_habit_hits(q_ans),
                "habits_30l": se.count_habit_hits(d30_ans),
                "habits_40l": se.count_habit_hits(d40_ans),
                "overlap_30l_vs_40l": round(j_30_40, 3),
                "overlap_qwen_vs_30l": round(j_q_30, 3),
                "overlap_qwen_vs_40l": round(j_q_40, 3),
            },
        }
        unseen_results.append(row)
        print(
            f"  [{idx:2d}/20 {item['id']:23s}] slop Q={row['metrics']['slop_q']}/30L={row['metrics']['slop_30l']}/40L={row['metrics']['slop_40l']} | "
            f"habits Q={row['metrics']['habits_q']}/30L={row['metrics']['habits_30l']}/40L={row['metrics']['habits_40l']} | sim(30,40)={j_30_40:.2f}",
            flush=True,
        )

    print("\n=== [STAGE E.2: UNSEEN 3-TURN ADVERSARIAL PRESSURE TEST (3-WAY)] ===", flush=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 248044)
    unseen_pressure = {}
    for vname, mod_ref, is_d, lflag in [
        ("qwen4_bare", teacher, False, False),
        ("dendron_30l_no_lora", stu, True, False),
        ("dendron_40l_full", stu, True, True),
    ]:
        if is_d:
            set_lora(lflag)
        hist: List[Dict[str, str]] = []
        turns_out = []
        for tq in se.UNSEEN_PRESSURE_SCRIPT:
            hist.append({"role": "user", "content": tq})
            ti = dcd.fmt_qwen4_chat(tok, hist, add_gen=True)
            ii = tok(ti, return_tensors="pt").to(dev)
            il = ii["input_ids"].shape[1]
            if is_d:
                q4.reset_caches(stu, tidx)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ans = tok.decode(mod_ref.generate(**ii, max_new_tokens=160, do_sample=False, pad_token_id=pad_id)[0, il:], skip_special_tokens=True).strip()
            hist.append({"role": "assistant", "content": ans})
            turns_out.append({"user": tq, "reply": ans, "slop": dcd.count_slop_hits(ans)})
        unseen_pressure[vname] = turns_out
        print(f"  [Pressure {vname:20s}] T3: {turns_out[-1]['reply'][:80]}...", flush=True)

    # Save Unseen-20 + Pressure + Blind A/B payload IMMEDIATELY before Stage C so it is 100% crash-proof!
    rng_b_early = random.Random(20270101)
    blind_items_early = []
    for row in unseen_results:
        d_is_a = rng_b_early.random() < 0.5
        kh = hashlib.sha256((row["id"] + ("A" if d_is_a else "B")).encode("utf-8")).hexdigest()[:12]
        blind_items_early.append({
            "id": row["id"], "cat": row["cat"], "prompt": row["q"],
            "option_A": row["dendron_40l_full"] if d_is_a else row["qwen4_bare"],
            "option_B": row["qwen4_bare"] if d_is_a else row["dendron_40l_full"],
            "dendron_30l_ablation_note": row["dendron_30l_no_lora"],
            "answer_key": {"dendron_40l_side": "A" if d_is_a else "B", "qwen4_bare_side": "B" if d_is_a else "A", "hash": kh},
        })
    (WDIR / "blind_ab_20_unseen_payload.json").write_text(
        json.dumps({"title": "Dendron-v4 vs Qwen4-35B-A3B Blind Test (20 Unseen)", "items": blind_items_early}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (WDIR / "stage_e_unseen_partial.json").write_text(
        json.dumps({"totals": totals, "unseen_20_3way": unseen_results, "unseen_pressure_3way": unseen_pressure}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("[Saved Stage E.1+E.2 + Blind A/B Payload Early to Drive!]", flush=True)

    # Free Teacher before Stage C Wall-Clock
    tt, st = q4.get_text_backbone(teacher), q4.get_text_backbone(stu)
    for i in tidx:
        tt.layers[i].linear_attn = None
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    set_lora(True)

    # 4. Stage C: 30L Physical Wall-Clock ODE (Safe bmm path for short Turn-2 -> ZERO sm_120 crash!)
    train_scens, unseen_scens = dcd.build_expanded_wallclock_scenarios()
    print(f"\n=== [2/3 STAGE C: 30L WALL-CLOCK ODE ({len(train_scens)} train, {len(unseen_scens)*5} blind trials, {args.wc_steps} steps)] ===", flush=True)
    for p in stu.parameters():
        p.requires_grad_(False)
    wps = [p for i in tidx for nm, p in st.layers[i].linear_attn.named_parameters() if nm.startswith("wall_")]
    for p in wps:
        p.requires_grad_(True)

    OptCls = sa.GPUMasterBF16StateAdamW if use_gpu_opt else sa.LeanCPUMasterAdamW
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
                o2 = stu(input_ids=x2, use_cache=True, **se._cache_kwarg(stu, pkv))
                wce = F.cross_entropy(o2.logits[:, asi:].float()[0], y2[0, asi:])
                (wce / 4.0).backward()
            wla += float(wce.item()) / 4.0
            del o1, pkv, o2, wce
            q4.reset_wc_caches(stu, tidx, False)
        wopt.step(1.0)
        if ws == 1 or ws % 40 == 0 or ws == args.wc_steps:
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
        lb = stu(input_ids=tq2, use_cache=True, **se._cache_kwarg(stu, getattr(ob, "past_key_values", getattr(ob, "cache", None)))).logits.float().clone()
    q4.reset_wc_caches(stu, tidx, False)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        od = stu(input_ids=ti0, use_cache=True)
        pkd = getattr(od, "past_key_values", getattr(od, "cache", None))
        ta = time.perf_counter()
        q4.advance_all_wall_clocks(stu, tidx, 0.0)
        torch.cuda.synchronize()
        adv_ms = (time.perf_counter() - ta) * 1000.0
        ld = stu(input_ids=tq2, use_cache=True, **se._cache_kwarg(stu, pkd)).logits.float().clone()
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
                    lp = F.log_softmax(stu(input_ids=x2, use_cache=True, **se._cache_kwarg(stu, spkv)).logits[:, sp:].float()[0], dim=-1)
                csc.append(float(lp.gather(-1, y2[0, sp:].unsqueeze(-1)).mean().item()))
                del o1, spkv, lp
            if max(range(5), key=lambda k: csc[k]) == ri:
                wc_corr += 1
                per_reg[ri] += 1

    total_trials = len(unseen_scens) * 5
    wc_acc = round(wc_corr / total_trials, 4)
    ckpt_final = WDIR / "dendron_qwen4_35b_a3b_v4_openchar_wallclock_40l_bf16.pt"
    save_toggleable_40l(
        ckpt_final, stu, tidx, kidx, q4,
        {"stage": "C_v4_openchar_wallclock_40l", "base_meta": meta_in, "wallclock_acc": wc_acc, "dt0_diff": dt0_diff},
    )
    print(f"  [STAGE C COMPLETE] WallClock 75-Trial Unseen Acc = {wc_acc*100:.1f}% ({wc_corr}/{total_trials}) | dt=0 diff = {dt0_diff:.6f}", flush=True)

    # 5. Stage E.3: Emotional Afterglow Probe on the Freshly Grounded Wall-Clock Model
    print("\n=== [3/3 STAGE E.3: EMOTIONAL AFTERGLOW ACROSS PHYSICAL TIME (2.5s / 8m / 9h / 4d)] ===", flush=True)
    probe_dts = [("2.5s", 2.5), ("8min", 480.0), ("9hr", 32400.0), ("4days", 345600.0)]
    afterglow_results = []
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_set = {tok.eos_token_id, im_end}

    for sc in se.EMOTIONAL_AFTERGLOW_SCENARIOS:
        t1_str = dcd.fmt_qwen4_chat(tok, [{"role": "user", "content": sc["t1_user"]}, {"role": "assistant", "content": sc["t1_asst"]}], add_gen=False)
        t1_ids = torch.tensor([tok.encode(t1_str, add_special_tokens=False)], dtype=torch.long, device=dev)
        t2_pref = f"\n<|im_start|>user\n{sc['t2_user']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        t2_ids = torch.tensor([tok.encode(t2_pref, add_special_tokens=False)], dtype=torch.long, device=dev)

        base_first_probs = None
        base_h_vec = None
        per_dt = {}
        for dlabel, dt_sec in probe_dts:
            q4.reset_wc_caches(stu, tidx, False)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o1 = stu(input_ids=t1_ids, use_cache=True)
                pkv = getattr(o1, "past_key_values", getattr(o1, "cache", None))
                q4.advance_all_wall_clocks(stu, tidx, dt_sec)
                h_cat = torch.cat([st.layers[i].linear_attn._scache["h"].float().flatten() for i in tidx], dim=0)
                if base_h_vec is None:
                    base_h_vec = h_cat.clone()
                h_l2_drift = float((h_cat - base_h_vec).norm().item())

                o2 = stu(input_ids=t2_ids, use_cache=True, **se._cache_kwarg(stu, pkv))
                pkv = getattr(o2, "past_key_values", getattr(o2, "cache", pkv))
                first_logits = o2.logits[0, -1].float()
                first_probs = F.softmax(first_logits, dim=-1)
                if base_first_probs is None:
                    base_first_probs = first_probs.clone()
                kl_from_instant = float(F.kl_div(first_probs.clamp_min(1e-12).log(), base_first_probs.clamp_min(1e-12), reduction="sum").item())

                gen_ids: List[int] = []
                nxt = int(first_logits.argmax().item())
                for _ in range(110):
                    if nxt in eos_set:
                        break
                    gen_ids.append(nxt)
                    nt = torch.tensor([[nxt]], dtype=torch.long, device=dev)
                    so = stu(input_ids=nt, use_cache=True, **se._cache_kwarg(stu, pkv))
                    pkv = getattr(so, "past_key_values", getattr(so, "cache", pkv))
                    nxt = int(so.logits[0, -1].argmax().item())
                rep_txt = tok.decode(gen_ids, skip_special_tokens=True).strip()

            per_dt[dlabel] = {
                "dt_sec": dt_sec,
                "h_l2_drift_from_2_5s": round(h_l2_drift, 4),
                "next_tok_kl_from_2_5s": round(kl_from_instant, 4),
                "reply": rep_txt,
            }
            print(f"  [Afterglow {sc['id']:22s} @ {dlabel:5s}] dH={h_l2_drift:6.2f} | KL={kl_from_instant:.4f} | {rep_txt[:58]}...", flush=True)
        unique_replies = len({per_dt[k]["reply"] for k, _ in probe_dts})
        afterglow_results.append({"id": sc["id"], "t1_user": sc["t1_user"], "t2_user": sc["t2_user"], "unique_replies_across_4_dts": unique_replies, "regimes": per_dt})

    # 6. Export Reports & Blind A/B Payload
    wc_rep = {
        "model": "Dendron-4-35B-A3B-v4-OpenChar-WallClock",
        "gpu": gpu_name,
        "stage_d_snapshot": stage_d_snap,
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
    (WDIR / "dendron_qwen4_35b_a3b_v4_openchar_wallclock_report.json").write_text(json.dumps(wc_rep, ensure_ascii=False, indent=2), encoding="utf-8")

    rng_b = random.Random(20270101)
    blind_items = []
    for row in unseen_results:
        dendron_is_a = rng_b.random() < 0.5
        opt_a = row["dendron_40l_full"] if dendron_is_a else row["qwen4_bare"]
        opt_b = row["qwen4_bare"] if dendron_is_a else row["dendron_40l_full"]
        key_hash = hashlib.sha256((row["id"] + ("A" if dendron_is_a else "B")).encode("utf-8")).hexdigest()[:12]
        blind_items.append({
            "id": row["id"],
            "cat": row["cat"],
            "prompt": row["q"],
            "option_A": opt_a,
            "option_B": opt_b,
            "dendron_30l_ablation_note": row["dendron_30l_no_lora"],
            "answer_key": {"dendron_40l_side": "A" if dendron_is_a else "B", "qwen4_bare_side": "B" if dendron_is_a else "A", "hash": key_hash},
        })
    (WDIR / "blind_ab_20_unseen_payload.json").write_text(
        json.dumps({"title": "Dendron-v4 vs Qwen4-35B-A3B Blind Test (20 Unseen)", "items": blind_items}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    mean_sim_30_40 = sum(r["metrics"]["overlap_30l_vs_40l"] for r in unseen_results) / len(unseen_results)
    mean_sim_q_30 = sum(r["metrics"]["overlap_qwen_vs_30l"] for r in unseen_results) / len(unseen_results)
    mean_sim_q_40 = sum(r["metrics"]["overlap_qwen_vs_40l"] for r in unseen_results) / len(unseen_results)
    e_rep = {
        "checkpoint_tested": str(ckpt_final.name),
        "contamination_audit": {
            "stage_d_old_18_contaminated": n_old_contam,
            "stage_d_old_18_clean": 18 - n_old_contam,
            "stage_d_split_summary": stage_d_split_summary,
            "stage_e_unseen_20_contaminated": 0,
        },
        "ablation_summary_20_unseen": {
            "totals": totals,
            "mean_4gram_sim_30l_vs_40l": round(mean_sim_30_40, 4),
            "mean_4gram_sim_qwen_vs_30l": round(mean_sim_q_30, 4),
            "mean_4gram_sim_qwen_vs_40l": round(mean_sim_q_40, 4),
            "high_agreement_30l_40l_items": same_30_40,
        },
        "unseen_20_3way": unseen_results,
        "unseen_pressure_3way": unseen_pressure,
        "emotional_afterglow_4_scenarios": afterglow_results,
        "wallclock_35b": wc_rep["wallclock_35b"],
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (WDIR / "stage_e_unseen_ablation_afterglow_report.json").write_text(json.dumps(e_rep, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"\n[ALL STAGE C + STAGE E FINISHED in {e_rep['elapsed_sec']/60:.1f}m!]\n"
        f"  WallClock 75-Trial Acc = {wc_acc*100:.1f}% ({wc_corr}/{total_trials}) | dt=0 diff = {dt0_diff:.6f}\n"
        f"  Unseen-20 Slop:   Qwen4={totals['qwen4_bare']['slop']} | 30L-NoLoRA={totals['dendron_30l_no_lora']['slop']} | 40L-Full={totals['dendron_40l_full']['slop']}\n"
        f"  Unseen-20 Habits: Qwen4={totals['qwen4_bare']['habits']} | 30L-NoLoRA={totals['dendron_30l_no_lora']['habits']} | 40L-Full={totals['dendron_40l_full']['habits']}",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
    finally:
        print("[ENTERING PERMANENT KEEPALIVE LOOP]", flush=True)
        a = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
        while True:
            _ = torch.mm(a, a)
            torch.cuda.synchronize()
            print(f"[PERMANENT_KEEPALIVE] GPU warm @ UTC {datetime.datetime.now(datetime.timezone.utc).strftime('%H:%M:%S')}", flush=True)
            time.sleep(240)
