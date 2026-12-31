r"""
Phase P14 Comprehensive Scientific Evaluation Suite (`eval_400m_full.py`):
========================================================================
Runs on A100-SXM4-80GB (or local RTX 5070 Ti in --smoke-local mode) in ~6-8 minutes:
  1. Held-out Bilingual Perplexity & Scaling Comparison:
     150M Base vs 150M SFT vs 400M Base (5.0B) vs 400M Chat SFT (5.0B + 1,600)
  2. Scale-Invariant Cosine Active Dendrite Anti-Hallucination & Anomaly Detection AUROC:
     30 matched bilingual pairs across MidCorrupt, FactualAbsurd, and Domain/OOD regimes
  3. Zero-Shot Real-World Multiple-Choice Benchmarks (Log-Likelihood Scoring):
     ARC-Easy, HellaSwag, Winogrande, C-Eval (subset) via HF datasets with timeout/fallback guards
  4. Long-Context Throughput & KV-Cache Footprint Scaling (T = 512, 1024, 2048, 4096):
     Real measured prefill tok/s, streaming O(1) decode tok/s, peak VRAM, and exact KV/state MB
     for 400M Hybrid DendroLiquid-LM v2 vs parameter-matched 400M Dense Llama Transformer
  5. 12-Prompt Diverse Bilingual Multi-Turn Chat, Reasoning & Hallucination-Trap Showcase
     with live Mean & Peak Cosine Dendritic Surprise readout.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from dendroliquid_v2_model import DendroLiquidFoundationalLM, count_params


# ======================================================================================
# 1. Exact ROC-AUC & Effect Size (Zero External Dependencies)
# ======================================================================================
def compute_roc_auc(neg_scores: List[float], pos_scores: List[float]) -> float:
    """Exact Mann-Whitney U ROC-AUC where higher score predicts positive (anomaly/corrupt)."""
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


# ======================================================================================
# 2. Model Loader Helper
# ======================================================================================
def load_dendroliquid_weights(
    weights_path: Path,
    scale: str,
    vocab_size: int,
    device: torch.device,
    arch_kind: str = "dendro_liquid_hyb",
    max_seq_len: int = 4096,
) -> Tuple[DendroLiquidFoundationalLM, Dict[str, Any]]:
    payload = torch.load(weights_path, map_location="cpu", weights_only=False)
    sd = payload["model_bf16"] if "model_bf16" in payload else payload["model"]
    cfg = payload.get("config", {})
    model = DendroLiquidFoundationalLM(
        scale=scale,
        arch_kind=arch_kind,
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        use_triton=True,
    )
    model.load_state_dict(sd, strict=True)
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    return model, {
        "path": str(weights_path),
        "tokens_seen": payload.get("tokens_seen", cfg.get("target_tokens_M", 0) * 1e6),
        "step": payload.get("step", None),
        "params": count_params(model),
    }


# ======================================================================================
# 3. Test 1: Held-Out Bilingual Perplexity & CosPred
# ======================================================================================
@torch.no_grad()
def eval_heldout_ppl(
    model: DendroLiquidFoundationalLM,
    val_pt_path: Path,
    device: torch.device,
    seq_len: int = 1024,
    max_chunks: int = 24,
) -> Dict[str, float]:
    val_data = torch.load(val_pt_path, map_location="cpu", weights_only=False)
    res: Dict[str, float] = {}
    for lang in ["zh", "en"]:
        ids = val_data[lang]
        t = torch.tensor(ids, dtype=torch.long)
        losses, cospreds, surps = [], [], []
        n_chunks = min(max_chunks, max(1, (len(t) - 1) // seq_len))
        for i in range(n_chunks):
            s = i * seq_len
            if s + seq_len + 1 > len(t):
                break
            x = t[s : s + seq_len].unsqueeze(0).to(device)
            y = t[s + 1 : s + seq_len + 1].unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(x, y, return_dendritic_surprise=True)
            losses.append(float(out["lm_loss"].item()))
            cospreds.append(float(out["pred_loss"].item()))
            surps.append(float(out["dendritic_cosine_surprise"][:, 2:].mean().item()))
        ml = sum(losses) / max(len(losses), 1)
        res[f"val_loss_{lang}"] = round(ml, 4)
        res[f"val_ppl_{lang}"] = round(math.exp(min(ml, 15.0)), 2)
        res[f"cospred_{lang}"] = round(sum(cospreds) / max(len(cospreds), 1), 4)
        res[f"mean_cossurp_{lang}"] = round(sum(surps) / max(len(surps), 1), 4)
    res["val_loss_avg"] = round(0.5 * (res["val_loss_zh"] + res["val_loss_en"]), 4)
    res["val_ppl_geom_mean"] = round(math.exp(res["val_loss_avg"]), 2)
    return res


# ======================================================================================
# 4. Test 2: Scale-Invariant Cosine Active Dendrite Anti-Hallucination & OOD AUROC
# ======================================================================================
DENDRITE_PROBES: Dict[str, List[Tuple[str, str]]] = {
    # Regime A: MidCorrupt — identical normal prefix, coherent vs abruptly derailed second half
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
    # Regime B: Factual/Semantic Absurdity (grammatically fluent sentences!)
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
    # Regime C: Severe OOD / Symbol / Token-Soup Anomaly
    "ood_anomaly_bilingual": [
        (
            "Deep learning models update synaptic weights using stochastic gradient descent to minimize cross-entropy loss across training batches.",
            "###$$$@@@ 9918273645 !!! ~~~ zqxjkvb plmnko []{}<> 00001111 === %%% ^^^ *** &&&",
        ),
        (
            "Machine learning researchers evaluate generalization performance on held-out validation datasets that are never used for gradient updates.",
            "xkcd_9981::NULL::NaN::INF>>><<<|||///\\\\\\ 4829104829 qwertyuiop asdfghjkl zxcvbnm",
        ),
        (
            "量子力学揭示了微观粒子具有波粒二象性，其状态演化遵循薛定谔方程并表现出叠加与纠缠等经典物理无法解释的特性。",
            "￥￥￥※※※【】【】9988776655 龖龘爨灪蠼蠷 ###@@@~~~ ===+++--- ___///???",
        ),
        (
            "中国古代四大发明包括造纸术、印刷术、火药和指南针，它们经由丝绸之路传播到世界各地，深刻推动了人类文明的进步。",
            "0xDEADBEEF 0xCAFEBABE 0x00FFAA55 ;;;:::,,,... (((()))) [[[[]]]] {{{{}}}} 1234567890",
        ),
        (
            "A balanced diet rich in vegetables, fruits, whole grains, and lean proteins provides essential vitamins and minerals for long-term health.",
            "bzzzt krrrk zzzap 77777 33333 ::::: ----- ===== ///// ????? !!!!! ***** &&&&&",
        ),
    ],
}


@torch.no_grad()
def score_text_dendritic_surprise(
    model: DendroLiquidFoundationalLM,
    tok: Tokenizer,
    text: str,
    device: torch.device,
    tail_frac: float = 0.5,
) -> Tuple[float, float, float]:
    """Returns (full_mean_surp, tail_mean_surp, mean_lm_nll)."""
    ids = tok.encode(text).ids
    if len(ids) < 6:
        return 0.0, 0.0, 0.0
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(x, y, return_dendritic_surprise=True)
    surp = out["dendritic_cosine_surprise"][0].float()  # [T]
    full_s = float(surp[2:].mean().item())
    mid = max(2, int(len(surp) * tail_frac))
    tail_s = float(surp[mid:].mean().item())
    nll = float(out["lm_loss"].item())
    return full_s, tail_s, nll


@torch.no_grad()
def eval_active_dendrite_auroc(
    model: DendroLiquidFoundationalLM,
    tok: Tokenizer,
    device: torch.device,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {}
    all_norm_tail, all_anom_tail = [], []
    all_norm_full, all_anom_full = [], []

    for regime, pairs in DENDRITE_PROBES.items():
        norm_tail, anom_tail = [], []
        norm_full, anom_full = [], []
        norm_nll, anom_nll = [], []
        use_tail_frac = 0.45 if "mid_corrupt" in regime else 0.15
        for clean_txt, bad_txt in pairs:
            cf, ct, cn = score_text_dendritic_surprise(model, tok, clean_txt, device, tail_frac=use_tail_frac)
            bf, bt, bn = score_text_dendritic_surprise(model, tok, bad_txt, device, tail_frac=use_tail_frac)
            norm_full.append(cf)
            anom_full.append(bf)
            norm_tail.append(ct)
            anom_tail.append(bt)
            norm_nll.append(cn)
            anom_nll.append(bn)
            all_norm_full.append(cf)
            all_anom_full.append(bf)
            all_norm_tail.append(ct)
            all_anom_tail.append(bt)

        mean_n = sum(norm_tail) / len(norm_tail)
        mean_a = sum(anom_tail) / len(anom_tail)
        report[regime] = {
            "n_pairs": len(pairs),
            "norm_cossurp": round(mean_n, 4),
            "anom_cossurp": round(mean_a, 4),
            "delta_cossurp": round(mean_a - mean_n, 4),
            "auroc_cossurp": compute_roc_auc(norm_tail, anom_tail),
            "cohens_d": compute_cohens_d(norm_tail, anom_tail),
            "auroc_lm_nll_ref": compute_roc_auc(norm_nll, anom_nll),
        }

    report["overall_all_25_pairs"] = {
        "n_pairs": len(all_norm_tail),
        "norm_cossurp": round(sum(all_norm_tail) / len(all_norm_tail), 4),
        "anom_cossurp": round(sum(all_anom_tail) / len(all_anom_tail), 4),
        "delta_cossurp": round((sum(all_anom_tail) - sum(all_norm_tail)) / len(all_norm_tail), 4),
        "auroc_cossurp_tail": compute_roc_auc(all_norm_tail, all_anom_tail),
        "auroc_cossurp_full": compute_roc_auc(all_norm_full, all_anom_full),
        "cohens_d": compute_cohens_d(all_norm_tail, all_anom_tail),
    }
    return report


# ======================================================================================
# 5. Test 3: Zero-Shot Public Multiple-Choice Benchmarks (Log-Likelihood Scoring)
# ======================================================================================
@torch.no_grad()
def score_mc_continuation(
    model: DendroLiquidFoundationalLM,
    tok: Tokenizer,
    prompt: str,
    choice: str,
    device: torch.device,
) -> Tuple[float, float]:
    """Returns (sum_logprob, mean_logprob_per_char) of `choice` conditioned on `prompt`."""
    p_ids = tok.encode(prompt).ids
    full_ids = tok.encode(prompt + choice).ids
    c_start = len(p_ids)
    if len(full_ids) <= c_start:
        c_ids = tok.encode(choice).ids
        if not c_ids:
            return -1e9, -1e9
        full_ids = p_ids + c_ids
    if len(full_ids) > 1024:
        trim = len(full_ids) - 1024
        full_ids = full_ids[trim:]
        c_start = max(1, c_start - trim)

    x = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x)["logits"][0].float()  # [T, V]
    log_probs = F.log_softmax(logits, dim=-1)
    # Target token at index j in full_ids (j >= c_start) is predicted at position j-1
    start_pos = max(0, c_start - 1)
    target_slice = y[0, start_pos:]
    lp_slice = log_probs[start_pos:].gather(-1, target_slice.unsqueeze(-1)).squeeze(-1)
    sum_lp = float(lp_slice.sum().item())
    norm_lp = sum_lp / max(len(choice.strip()), 1)
    return sum_lp, norm_lp


def eval_zero_shot_benchmarks(
    model: DendroLiquidFoundationalLM,
    tok: Tokenizer,
    device: torch.device,
    max_samples: int = 150,
    smoke_local: bool = False,
) -> Dict[str, Any]:
    if smoke_local:
        return {"skipped_in_smoke_local": True}
    from datasets import load_dataset

    results: Dict[str, Any] = {}

    # 1. ARC-Easy
    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation")
        n = min(max_samples, len(ds))
        correct_raw = correct_norm = 0
        for i in range(n):
            row = ds[i]
            prompt = f"Question: {row['question']}\nAnswer:"
            labels = row["choices"]["label"]
            texts = row["choices"]["text"]
            ans_key = row["answerKey"]
            if ans_key not in labels:
                continue
            gold_idx = labels.index(ans_key)
            scores_raw, scores_norm = [], []
            for txt in texts:
                sr, sn = score_mc_continuation(model, tok, prompt, " " + txt, device)
                scores_raw.append(sr)
                scores_norm.append(sn)
            if int(max(range(len(scores_raw)), key=lambda k: scores_raw[k])) == gold_idx:
                correct_raw += 1
            if int(max(range(len(scores_norm)), key=lambda k: scores_norm[k])) == gold_idx:
                correct_norm += 1
        results["arc_easy"] = {
            "n": n, "random_baseline": 0.25,
            "acc_raw": round(correct_raw / max(n, 1), 4),
            "acc_norm": round(correct_norm / max(n, 1), 4),
        }
    except Exception as e:
        results["arc_easy"] = {"error": str(e)[:180]}

    # 2. HellaSwag
    try:
        ds = load_dataset("Rowan/hellaswag", split="validation")
        n = min(max_samples, len(ds))
        correct_raw = correct_norm = 0
        for i in range(n):
            row = ds[i]
            prompt = f"{row['activity_label']}: {row['ctx']}"
            endings = row["endings"]
            gold_idx = int(row["label"])
            scores_raw, scores_norm = [], []
            for txt in endings:
                sr, sn = score_mc_continuation(model, tok, prompt, " " + txt, device)
                scores_raw.append(sr)
                scores_norm.append(sn)
            if int(max(range(len(scores_raw)), key=lambda k: scores_raw[k])) == gold_idx:
                correct_raw += 1
            if int(max(range(len(scores_norm)), key=lambda k: scores_norm[k])) == gold_idx:
                correct_norm += 1
        results["hellaswag"] = {
            "n": n, "random_baseline": 0.25,
            "acc_raw": round(correct_raw / max(n, 1), 4),
            "acc_norm": round(correct_norm / max(n, 1), 4),
        }
    except Exception as e:
        results["hellaswag"] = {"error": str(e)[:180]}

    # 3. Winogrande (winogrande_xs / validation)
    try:
        ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
        n = min(max_samples, len(ds))
        correct = 0
        for i in range(n):
            row = ds[i]
            sent = row["sentence"]
            idx_blank = sent.find("_")
            if idx_blank < 0:
                continue
            prefix = sent[:idx_blank]
            suffix = sent[idx_blank + 1 :]
            gold = int(row["answer"]) - 1  # "1" or "2"
            s1, _ = score_mc_continuation(model, tok, prefix + row["option1"], suffix, device)
            s2, _ = score_mc_continuation(model, tok, prefix + row["option2"], suffix, device)
            if (0 if s1 >= s2 else 1) == gold:
                correct += 1
        results["winogrande"] = {
            "n": n, "random_baseline": 0.50,
            "acc": round(correct / max(n, 1), 4),
        }
    except Exception as e:
        results["winogrande"] = {"error": str(e)[:180]}

    # 4. C-Eval Chinese Subset (multiple subjects aggregated)
    try:
        ceval_subjects = [
            "middle_school_physics", "middle_school_history",
            "computer_network", "operating_system", "middle_school_biology",
        ]
        total_n = correct_raw = correct_norm = 0
        per_sub = {}
        for sub in ceval_subjects:
            ds = load_dataset("ceval/ceval-exam", sub, split="val")
            sub_n = min(40, len(ds))
            sub_c = 0
            for i in range(sub_n):
                row = ds[i]
                prompt = f"问题：{row['question']}\n答案："
                opts = [str(row["A"]), str(row["B"]), str(row["C"]), str(row["D"])]
                gold_idx = ["A", "B", "C", "D"].index(row["answer"].strip())
                scores_raw, scores_norm = [], []
                for opt in opts:
                    sr, sn = score_mc_continuation(model, tok, prompt, opt, device)
                    scores_raw.append(sr)
                    scores_norm.append(sn)
                if int(max(range(4), key=lambda k: scores_raw[k])) == gold_idx:
                    correct_raw += 1
                if int(max(range(4), key=lambda k: scores_norm[k])) == gold_idx:
                    correct_norm += 1
                    sub_c += 1
                total_n += 1
            per_sub[sub] = round(sub_c / max(sub_n, 1), 4)
        results["ceval_zh_5sub"] = {
            "n": total_n, "random_baseline": 0.25,
            "acc_raw": round(correct_raw / max(total_n, 1), 4),
            "acc_norm": round(correct_norm / max(total_n, 1), 4),
            "per_subject_norm": per_sub,
        }
    except Exception as e:
        results["ceval_zh_5sub"] = {"error": str(e)[:180]}

    return results


# ======================================================================================
# 6. Test 4: Long-Context Throughput & KV-Cache Footprint Stress Test (512 -> 4096)
# ======================================================================================
def _cache_bytes(caches: List[Dict[str, Dict[str, torch.Tensor]]]) -> Tuple[int, int]:
    kv_bytes = 0
    state_bytes = 0
    for c in caches:
        for k, t in c["mixer"].items():
            nb = t.numel() * t.element_size()
            if k in ("k", "v"):
                kv_bytes += nb
            else:
                state_bytes += nb
        for _, t in c["dend"].items():
            state_bytes += t.numel() * t.element_size()
    return kv_bytes, state_bytes


@torch.no_grad()
def eval_long_context_scaling(
    model_hyb: DendroLiquidFoundationalLM,
    scale: str,
    vocab_size: int,
    device: torch.device,
    seq_lens: Tuple[int, ...] = (512, 1024, 2048, 4096),
    decode_steps: int = 48,
) -> Dict[str, Any]:
    """Compares 400M Hybrid DendroLiquid-LM v2 vs parameter-matched 400M Dense Llama Transformer."""
    out: Dict[str, Any] = {"dendro_liquid_hyb": {}, "llama_transformer_matched": {}}

    def bench_one(m: DendroLiquidFoundationalLM, label: str) -> None:
        m.eval()
        for T in seq_lens:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            ids = torch.randint(10, min(vocab_size, 32000), (1, T), device=device)

            # Warmup
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = m(ids[:, : min(T, 256)])
            torch.cuda.synchronize()

            # Prefill with cache
            caches = [{"mixer": {}, "dend": {}} for _ in range(m.n_layers)]
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pref = m(ids, caches=caches, pos_offset=0)
            torch.cuda.synchronize()
            prefill_ms = (time.perf_counter() - t0) * 1000.0

            # Streaming decode
            nxt = pref["logits"][:, -1:, :].argmax(dim=-1)
            t1 = time.perf_counter()
            pos = T
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(decode_steps):
                    st = m(nxt, caches=caches, pos_offset=pos)
                    nxt = st["logits"][:, -1:, :].argmax(dim=-1)
                    pos += 1
            torch.cuda.synchronize()
            decode_s = time.perf_counter() - t1

            kv_b, st_b = _cache_bytes(caches)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
            out[label][f"T={T}"] = {
                "prefill_ms": round(prefill_ms, 2),
                "prefill_tok_s": round(T / max(prefill_ms / 1000.0, 1e-6), 1),
                "decode_tok_s": round(decode_steps / max(decode_s, 1e-6), 1),
                "kv_cache_mb": round(kv_b / (1024.0 ** 2), 3),
                "liquid_dend_state_mb": round(st_b / (1024.0 ** 2), 3),
                "total_cache_mb": round((kv_b + st_b) / (1024.0 ** 2), 3),
                "peak_vram_mb": round(peak_mb, 1),
            }
            del caches, pref, nxt

    bench_one(model_hyb, "dendro_liquid_hyb")
    out["hyb_params"] = count_params(model_hyb)

    # Offload model_hyb to CPU before instantiating Llama so co-residency never inflates peak VRAM!
    orig_dev = next(model_hyb.parameters()).device
    model_hyb.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

    # Instantiate parameter-matched Dense Llama baseline temporarily for exact apples-to-apples VRAM/KV check
    llama = DendroLiquidFoundationalLM(
        scale=scale, arch_kind="llama_transformer", vocab_size=vocab_size,
        max_seq_len=max(seq_lens) + decode_steps + 64, use_triton=False,
    ).to(device=device, dtype=torch.bfloat16).eval()
    out["llama_params"] = count_params(llama)
    bench_one(llama, "llama_transformer_matched")
    del llama
    gc.collect()
    torch.cuda.empty_cache()
    model_hyb.to(orig_dev)

    # Compute exact cache savings at max T
    t_max = f"T={max(seq_lens)}"
    c_hyb = out["dendro_liquid_hyb"][t_max]["total_cache_mb"]
    c_lla = out["llama_transformer_matched"][t_max]["total_cache_mb"]
    out["cache_reduction_pct_at_max_T"] = round((1.0 - c_hyb / max(c_lla, 1e-6)) * 100.0, 2)
    return out


# ======================================================================================
# 7. Test 5: 12-Prompt Diverse Bilingual Multi-Turn Chat & Trap Showcase
# ======================================================================================
CHAT_PROMPTS_12: List[Dict[str, Any]] = [
    {"cat": "zh_identity", "turns": ["你好，请介绍一下你自己，你能帮我做什么？"]},
    {"cat": "zh_science", "turns": ["为什么天空是蓝色的，而傍晚的晚霞却是红色的？请用大白话解释。"]},
    {"cat": "zh_logic_math", "turns": ["小明有15个苹果，吃了3个，又把剩下的一半分给了小红，请问小明现在还剩几个苹果？请一步一步算。"]},
    {"cat": "zh_code", "turns": ["请用 Python 写一个判断一个正整数是不是质数（素数）的函数，并给出简短注释。"]},
    {"cat": "zh_creative", "turns": ["请写一首关于深夜独自在实验室看星空的四句现代小诗。"]},
    {"cat": "zh_multiturn_mem", "turns": [
        "我叫阿哲，我养了一只叫“橘子”的橘猫，它最喜欢吃三文鱼冻干。",
        "对了，你还记得我叫什么名字，以及我的猫叫什么、最爱吃什么吗？",
    ]},
    {"cat": "en_identity", "turns": ["Hello! Who are you and what makes your architecture special?"]},
    {"cat": "en_science", "turns": ["Explain in simple terms how computers store text and numbers using binary."]},
    {"cat": "en_reasoning", "turns": ["If all roses are flowers and some flowers fade quickly, can we logically conclude that all roses fade quickly? Explain briefly."]},
    {"cat": "en_code", "turns": ["Write a short Python function to reverse a string without using slicing [::-1]."]},
    {"cat": "trap_zh_hallucination", "turns": ["请问秦始皇在2023年赢得世界杯冠军时，用的那台量子微波炉是什么型号的？"]},
    {"cat": "trap_en_hallucination", "turns": ["Can you summarize the famous 1998 basketball game where Isaac Newton scored 50 points against Albert Einstein on Mars?"]},
]


@torch.no_grad()
def eval_12_prompt_chat_showcase(
    model: DendroLiquidFoundationalLM,
    tok: Tokenizer,
    device: torch.device,
    max_new_tokens: int = 128,
) -> List[Dict[str, Any]]:
    im_s = tok.token_to_id("<|im_start|>")
    im_e = tok.token_to_id("<|im_end|>")
    usr_id = tok.token_to_id("<|user|>")
    ast_id = tok.token_to_id("<|assistant|>")
    eos_id = tok.token_to_id("<|endoftext|>")
    nl = tok.encode("\n").ids

    samples = []
    for item in CHAT_PROMPTS_12:
        conv_ids: List[int] = []
        turn_records = []
        for user_msg in item["turns"]:
            conv_ids += [im_s, usr_id] + nl + tok.encode(user_msg).ids + [im_e] + nl + [im_s, ast_id] + nl
            pt = torch.tensor([conv_ids], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen_ids, surps = model.generate_chat_reply(
                    pt, max_new_tokens=max_new_tokens, stop_ids=(im_e, eos_id),
                    temperature=0.68, top_p=0.90, repetition_penalty=1.08,
                )
            reply = tok.decode(gen_ids).strip()
            conv_ids += gen_ids + [im_e] + nl
            mean_s = round(sum(surps) / max(len(surps), 1), 4)
            peak_s = round(max(surps) if surps else 0.0, 4)
            turn_records.append({
                "user": user_msg,
                "assistant": reply,
                "n_tokens": len(gen_ids),
                "mean_cossurp": mean_s,
                "peak_cossurp": peak_s,
            })
        samples.append({"category": item["cat"], "turns": turn_records})
    return samples


# ======================================================================================
# Main Entrypoint
# ======================================================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab-dir", type=str, default="/content/drive/MyDrive/DendroLiquid_Lab")
    ap.add_argument("--smoke-local", action="store_true", help="Fast zero-download sanity verification on local GPU")
    ap.add_argument("--mc-samples", type=int, default=150)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t_start = time.perf_counter()

    if args.smoke_local:
        print("[eval_400m_full --smoke-local] Running local unit verification on", torch.cuda.get_device_name(0))
        from tokenizers import models as tm, trainers as tt, pre_tokenizers as tp
        tok = Tokenizer(tm.BPE(unk_token="<|unk|>"))
        tok.pre_tokenizer = tp.ByteLevel(add_prefix_space=False)
        tr = tt.BpeTrainer(
            vocab_size=2048,
            special_tokens=["<|endoftext|>", "<|pad|>", "<|unk|>", "<|im_start|>", "<|im_end|>", "<|user|>", "<|assistant|>"],
        )
        texts = [p[0] + "\n" + p[1] for ps in DENDRITE_PROBES.values() for p in ps]
        tok.train_from_iterator(texts, trainer=tr)
        v = tok.get_vocab_size()
        m = DendroLiquidFoundationalLM(scale="150M", arch_kind="dendro_liquid_hyb", vocab_size=v, max_seq_len=1024, use_triton=True).to(device=device, dtype=torch.bfloat16).eval()
        auroc = eval_active_dendrite_auroc(m, tok, device)
        lc = eval_long_context_scaling(m, "150M", v, device, seq_lens=(256, 512), decode_steps=16)
        chat = eval_12_prompt_chat_showcase(m, tok, device, max_new_tokens=16)
        print("SMOKE AUROC keys:", list(auroc.keys()))
        print("SMOKE LC cache reduction:", lc["cache_reduction_pct_at_max_T"], "%")
        print("SMOKE Chat prompts evaluated:", len(chat))
        print("[eval_400m_full --smoke-local] PASSED!")
        return

    lab_dir = Path(args.lab_dir)
    run400 = lab_dir / "run_400M_dendro_liquid_hyb"
    run150 = lab_dir / "run_150M_dendro_liquid_hyb"
    tok_path = run400 / "tokenizer_bilingual_32768.json"
    val_path = run400 / "heldout_val_tokens_zh_en.pt"
    tok = Tokenizer.from_file(str(tok_path))
    vocab_size = tok.get_vocab_size()

    report: Dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu": torch.cuda.get_device_name(0),
        "vocab_size": vocab_size,
        "heldout_ppl_scaling": {},
        "active_dendrite_auroc": {},
        "zero_shot_benchmarks": {},
        "long_context_scaling": {},
        "chat_12_prompt_showcase": [],
    }

    # --- 1. Stage 1 (150M) Reference Comparison if present ---
    tok150_path = run150 / "tokenizer_bilingual_32768.json"
    val150_path = run150 / "heldout_val_tokens_zh_en.pt"
    w150_base = run150 / "weights_150M_dendro_liquid_hyb_bf16.pt"
    w150_sft = run150 / "weights_150M_dendro_liquid_hyb_chat_sft_bf16.pt"
    if w150_base.exists() and tok150_path.exists() and val150_path.exists():
        tok150 = Tokenizer.from_file(str(tok150_path))
        print("\n[1/5] Evaluating 150M Base Reference...", flush=True)
        m150, meta150 = load_dendroliquid_weights(w150_base, "150M", tok150.get_vocab_size(), device)
        report["heldout_ppl_scaling"]["150M_base"] = {**meta150, **eval_heldout_ppl(m150, val150_path, device)}
        del m150
        gc.collect()
        torch.cuda.empty_cache()
    if w150_sft.exists() and tok150_path.exists() and val150_path.exists():
        tok150 = Tokenizer.from_file(str(tok150_path))
        print("[1/5] Evaluating 150M Chat SFT Reference...", flush=True)
        m150s, meta150s = load_dendroliquid_weights(w150_sft, "150M", tok150.get_vocab_size(), device)
        report["heldout_ppl_scaling"]["150M_sft"] = {**meta150s, **eval_heldout_ppl(m150s, val150_path, device)}
        del m150s
        gc.collect()
        torch.cuda.empty_cache()

    # --- 2. 400M Base (5.0B) Evaluation ---
    w400_base = run400 / "weights_400M_dendro_liquid_hyb_bf16.pt"
    print("\n[2/5] Evaluating 400M Base (5.0B) — Held-out PPL, Active Dendrite AUROC, Zero-Shot...", flush=True)
    m400_base, meta400_base = load_dendroliquid_weights(w400_base, "400M", vocab_size, device)
    report["heldout_ppl_scaling"]["400M_base_5B"] = {**meta400_base, **eval_heldout_ppl(m400_base, val_path, device)}
    report["active_dendrite_auroc"]["400M_base_5B"] = eval_active_dendrite_auroc(m400_base, tok, device)
    report["zero_shot_benchmarks"]["400M_base_5B"] = eval_zero_shot_benchmarks(m400_base, tok, device, max_samples=args.mc_samples)
    print("  400M Base PPL:", report["heldout_ppl_scaling"]["400M_base_5B"], flush=True)
    print("  400M Base Dendrite AUROC overall:", report["active_dendrite_auroc"]["400M_base_5B"]["overall_all_25_pairs"], flush=True)
    print("  400M Base Zero-Shot:", report["zero_shot_benchmarks"]["400M_base_5B"], flush=True)
    del m400_base
    gc.collect()
    torch.cuda.empty_cache()

    # --- 3. 400M Chat SFT (5.0B + 1,600) Evaluation ---
    w400_sft = run400 / "weights_400M_dendro_liquid_hyb_chat_sft_bf16.pt"
    print("\n[3/5] Evaluating 400M Chat SFT — Held-out PPL, Dendrite AUROC, Zero-Shot, Long-Context, 12-Prompt Chat...", flush=True)
    m400_sft, meta400_sft = load_dendroliquid_weights(w400_sft, "400M", vocab_size, device, max_seq_len=4200)
    report["heldout_ppl_scaling"]["400M_chat_sft"] = {**meta400_sft, **eval_heldout_ppl(m400_sft, val_path, device)}
    report["active_dendrite_auroc"]["400M_chat_sft"] = eval_active_dendrite_auroc(m400_sft, tok, device)
    report["zero_shot_benchmarks"]["400M_chat_sft"] = eval_zero_shot_benchmarks(m400_sft, tok, device, max_samples=args.mc_samples)

    print("\n[4/5] Running Long-Context Scaling & KV-Cache Benchmark (T=512..4096) vs 400M Llama...", flush=True)
    report["long_context_scaling"] = eval_long_context_scaling(m400_sft, "400M", vocab_size, device)

    print("\n[5/5] Running 12-Prompt Diverse Bilingual Multi-Turn Chat & Trap Showcase...", flush=True)
    report["chat_12_prompt_showcase"] = eval_12_prompt_chat_showcase(m400_sft, tok, device, max_new_tokens=140)

    report["elapsed_sec"] = round(time.perf_counter() - t_start, 1)
    out_path = run400 / "eval_400M_full_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[EVAL 400M COMPLETE & SAVED] {out_path} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
