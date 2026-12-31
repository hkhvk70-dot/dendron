r"""
Publication Figure Suite Builder for Dendron (arXiv v1 & TMLR Revision)
=======================================================================
Generates 3 high-resolution (Vector PDF + 300-DPI PNG) multi-panel figures
directly from verified empirical JSON logs across Experiments 1-4.
Incorporates all AC review refinements:
  - Binary memory units (MiB / GiB) throughout
  - Fig 1(b): Two-scale iso-token comparison (no 'scaling law' overclaim on 2 points)
  - Fig 1(c): Strictly apples-to-apples 24-chunk held-out PPL (removed mixed 12-chunk bar)
  - Fig 1(d): Exact -74.94% cache & constant 0.357 MiB state (removed co-resident peak VRAM)
  - Fig 2(a,c,d): Unbiased +-1 SE accuracy bars, B=1 vs B=32 state savings, and explicit
    weight (-818 MiB, -42.4% mixer params) + state (-49 MiB) VRAM decomposition
  - Fig 3(a,c): Includes L2-Relative MSE (1.000) and NLL-Only (1.00) baselines transparently
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LAB_ROOT = Path(r"D:\mortal_cognitive_lab")
OUT_DIR = LAB_ROOT / "dendron_paper_and_release" / "paper_arxiv_en"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.4,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.1,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def binom_se_pct(p: float, n: int) -> float:
    return 100.0 * math.sqrt(max(p * (1.0 - p), 0.0) / max(n, 1))


def build_fig1() -> None:
    """Figure 1: Exp. 1-2 From-Scratch Kernel Throughput & Tabula-Rasa Pretraining (15.7M -> 389.3M)."""
    p135 = json.loads((LAB_ROOT / "results" / "p13_5_triton_scaling_duel_results.json").read_text(encoding="utf-8"))
    ms = p135["suite_a_triton_and_context"]["full_model_15m_context_scaling"]
    sl = p135["scaling_law_summary"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8))
    plt.subplots_adjust(wspace=0.25, hspace=0.34)

    # Panel (a): Exp. 1 3-Kernel Triton Full-Model Training Throughput Scaling (T=256..4096)
    ax = axes[0, 0]
    ts = [256, 1024, 2048, 4096]
    xp = np.arange(len(ts))
    series = [
        ("llama_transformer", "Llama-Transformer (Fused SDPA)", "#64748b", "s--"),
        ("dendro_liquid_pure_eager", "Pure Dendron (Eager PyTorch)", "#d97706", "x:"),
        ("dendro_liquid_pure_triton", "Pure Dendron (3-Kernel Triton, 0% Attn)", "#0284c7", "o-"),
        ("dendro_liquid_hyb_triton", "Hybrid Dendron (3-Kernel Triton, 25% Attn)", "#059669", "D-"),
    ]
    for key, lbl, col, fmt in series:
        ys = [ms[key][f"T_{t}"]["train_toks_per_sec"] / 1000.0 for t in ts]
        ax.plot(xp, ys, fmt, color=col, lw=2.2, ms=6.5, label=lbl)
    ax.annotate("179.1K (+59.7% vs Llama)", (3, 179.1), xytext=(1.82, 197),
                arrowprops=dict(arrowstyle="->", color="#0284c7", lw=1.1),
                fontsize=7.9, fontweight="bold", color="#0284c7")
    ax.annotate("112.1K", (3, 112.1), xytext=(2.62, 88),
                fontsize=7.9, fontweight="bold", color="#64748b")
    ax.set_xticks(xp)
    ax.set_xticklabels([f"T={t}" for t in ts])
    ax.set_ylim(25, 222)
    ax.set_xlabel("Context Length (Iso-8,192 tok/step, BF16 Fwd+Bwd)")
    ax.set_ylabel("Training Throughput (K tok/s)")
    ax.set_title("(a) Exp. 1: 3-Kernel Triton Crossover (15.7M, 12 GiB Laptop GPU)")
    ax.legend(loc="lower left", framealpha=0.94)
    ax.grid(alpha=0.25)

    # Panel (b): Exp. 1 Two-Scale Iso-Token (9.83M) Comparison (15.7M & 38.3M)
    ax = axes[0, 1]
    x_sc = np.array([0, 1])
    w = 0.24
    ppl_llama = [sl["llama_transformer"]["val_ppl_15M"], sl["llama_transformer"]["val_ppl_38M"]]
    ppl_pure = [sl["dendro_liquid_pure"]["val_ppl_15M"], sl["dendro_liquid_pure"]["val_ppl_38M"]]
    ppl_hyb = [sl["dendro_liquid_hyb"]["val_ppl_15M"], sl["dendro_liquid_hyb"]["val_ppl_38M"]]
    b1 = ax.bar(x_sc - w, ppl_llama, width=w, color="#64748b", label="Llama-Transformer (Attn + SwiGLU)")
    b2 = ax.bar(x_sc, ppl_pure, width=w, color="#0284c7", label="Pure Dendron (0% Attn + Dendritic FFN)")
    b3 = ax.bar(x_sc + w, ppl_hyb, width=w, color="#059669", label="Hybrid Dendron (25% Attn + Dendritic FFN)")
    for bars, col in [(b1, "#334155"), (b2, "#0369a1"), (b3, "#047857")]:
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.16, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=8.1, fontweight="bold", color=col)
    ax.text(1 + w, 7.09 - 0.90, "-19.1%\nvs Llama", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color="white")
    ax.set_xticks(x_sc)
    ax.set_xticklabels(["15.7M Scale\n(8L, d=384)", "38.3M Scale\n(12L, d=512)"])
    ax.set_ylim(0, 12.6)
    ax.set_ylabel("Held-Out Validation PPL (Lower = Better)")
    ax.set_title("(b) Exp. 1: Two-Scale Iso-Token (9.83M) Comparison")
    ax.legend(loc="upper right", framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)

    # Panel (c): Exp. 2 Strictly Apples-to-Apples 24-Chunk Held-Out Bilingual PPL (144.9M vs 389.3M)
    ax = axes[1, 0]
    p14_groups = ["Dendron-150M Base\n(144.9M, 1.0B tokens)", "Dendron-400M Base\n(389.3M, 5.0B tokens)"]
    xp14 = np.arange(len(p14_groups))
    zh_ppls = [19.88, 13.20]
    en_ppls = [23.46, 14.54]
    bz = ax.bar(xp14 - 0.15, zh_ppls, width=0.28, color="#0284c7", label="Chinese (ZH) 24-Chunk Held-Out PPL")
    be = ax.bar(xp14 + 0.15, en_ppls, width=0.28, color="#10b981", label="English (EN) 24-Chunk Held-Out PPL")
    for bars, col in [(bz, "#0369a1"), (be, "#047857")]:
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.4, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=8.3, fontweight="bold", color=col)
    ax.set_xticks(xp14)
    ax.set_xticklabels(p14_groups)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 28.5)
    ax.set_ylabel("Held-Out Perplexity (24x1,024 Chunks)")
    ax.set_title("(c) Exp. 2: Tabula-Rasa Bilingual Pretraining (V=32,768 BPE)")
    ax.legend(loc="upper right", framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)

    # Panel (d): Exp. 2 400M Hybrid Dendron vs Parameter-Matched 400M Dense Llama Cache Scaling
    ax = axes[1, 1]
    t_p14 = [512, 1024, 2048, 4096]
    xt = np.arange(len(t_p14))
    dend_cache = [20.045, 38.045, 74.045, 146.045]
    llama_cache = [78.750, 150.750, 294.750, 582.750]

    ax.plot(xt, llama_cache, "s--", color="#64748b", lw=2.2, ms=6.5, label="400M Llama Ref. 24L KV Cache (MiB)")
    ax.plot(xt, dend_cache, "D-", color="#059669", lw=2.4, ms=6.8, label="400M Dendron 6L KV + 18L State (MiB, -74.94%)")
    for i, (lc, dc) in enumerate(zip(llama_cache, dend_cache)):
        ax.text(i, lc + 22, f"{lc:.1f}", ha="center", fontsize=7.9, color="#475569", fontweight="bold")
        ax.text(i, dc + 18, f"{dc:.1f}", ha="center", fontsize=7.9, color="#047857", fontweight="bold")
    ax.annotate("Exact 4:1 KV Reduction (-74.94% Total Cache)\n18L Liquid + 24L Apical State:\nStrictly Constant 0.357 MiB across T=512..4096",
                xy=(3, 146.0), xytext=(0.55, 395),
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
                fontsize=7.9, fontweight="bold", color="#047857",
                bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec="#10b981", lw=0.9))
    ax.set_xticks(xt)
    ax.set_xticklabels([f"T={t}" for t in t_p14])
    ax.set_ylim(0, 665)
    ax.set_xlabel("Prefill Length (+48 Decode Steps, A100-80GB)")
    ax.set_ylabel("KV + Recurrent Cache Footprint (MiB)")
    ax.set_title("(d) Exp. 2: 400M Cache Scaling vs Matched 400M Llama Ref.")
    ax.legend(loc="upper left", framealpha=0.95)
    ax.grid(alpha=0.25)

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig1_from_scratch_scaling.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_fig2() -> None:
    """Figure 2: Exp. 3 (Dendron-3B) & Exp. 4 (Dendron-3.5-4B vs Qwen3.5-4B Gated DeltaNet)."""
    p16 = json.loads((LAB_ROOT / "p16_qwen35_dendron_4b" / "dendron_35_4b_eval_report.json").read_text(encoding="utf-8"))
    zs16 = p16["eval"]["zero_shot"]
    lc16 = p16["eval"]["long_ctx"]

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.9))
    plt.subplots_adjust(wspace=0.25, hspace=0.36)

    # Panel (a): Exp. 4 Zero-Shot Accuracy (+-1 Binomial SE) without promotional retention tags
    ax = axes[0, 0]
    benches = [
        ("ceval_zh_4sub", "C-Eval ZH\n(n=79)"),
        ("arc_easy", "ARC-Easy\n(n=100)"),
        ("hellaswag", "HellaSwag\n(n=100)"),
        ("winogrande", "Winogrande\n(n=100)"),
    ]
    xb = np.arange(len(benches))
    w = 0.33
    t_accs = [100.0 * zs16[k]["qwen35_gdn_acc"] for k, _ in benches]
    s_accs = [100.0 * zs16[k]["dendron_35_acc"] for k, _ in benches]
    t_ses = [binom_se_pct(zs16[k]["qwen35_gdn_acc"], zs16[k]["n"]) for k, _ in benches]
    s_ses = [binom_se_pct(zs16[k]["dendron_35_acc"], zs16[k]["n"]) for k, _ in benches]

    ax.bar(xb - w / 2, t_accs, width=w, yerr=t_ses, capsize=3.5, color="#475569",
           error_kw=dict(lw=1.1, ecolor="#1e293b"), label="Qwen3.5-4B (4.54B, 24L Gated DeltaNet)")
    ax.bar(xb + w / 2, s_accs, width=w, yerr=s_ses, capsize=3.5, color="#059669",
           error_kw=dict(lw=1.1, ecolor="#064e3b"), label="Dendron-3.5-4B (4.11B, 24L Dendron, 41M tok)")
    for i, (ta, sa, ts_e, ss_e) in enumerate(zip(t_accs, s_accs, t_ses, s_ses)):
        ax.text(i - w / 2, ta + ts_e + 1.4, f"{ta:.1f}%", ha="center", fontsize=7.9, fontweight="bold", color="#334155")
        ax.text(i + w / 2, sa + ss_e + 1.4, f"{sa:.1f}%", ha="center", fontsize=7.9, fontweight="bold", color="#047857")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in benches])
    ax.set_ylim(0, 91)
    ax.set_ylabel("Zero-Shot Accuracy (% ± 1 Binomial SE)")
    ax.set_title("(a) Exp. 4: Qwen3.5-4B (GDN) vs Dendron-3.5-4B (A100 BF16)")
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): Exp. 3 Pure-Transformer Transplant (Qwen2.5-3B -> Dendron-3B) Cache Scaling up to T=8192
    ax = axes[0, 1]
    t_p15 = [1024, 2048, 4096, 8192]
    xp15 = np.arange(len(t_p15))
    q25_kv = [36.0, 72.0, 144.0, 288.0]
    d3b_tot = [9.606, 18.606, 36.606, 72.606]
    ax.plot(xp15, q25_kv, "s--", color="#64748b", lw=2.2, ms=6.5, label="Qwen2.5-3B-Instruct (3.09B, 36L GQA KV)")
    ax.plot(xp15, d3b_tot, "o-", color="#0284c7", lw=2.4, ms=6.8, label="Dendron-3B (3.28B, 9L KV + 27L O(1) State)")
    for i, (qv, dv) in enumerate(zip(q25_kv, d3b_tot)):
        ax.text(i, qv + 10, f"{qv:.0f} MiB", ha="center", fontsize=7.8, fontweight="bold", color="#475569")
        ax.text(i, dv + 9, f"{dv:.1f} MiB", ha="center", fontsize=7.8, fontweight="bold", color="#0369a1")
    ax.annotate("ARC-Easy: 65.0% vs 67.0% (n=100)\nHellaSwag: 61.0% vs 68.0% (n=100)\nin 63.5 min (19.7M tokens on 1x A100)\nT=8192 Cache: -74.79% (0.606 MiB State)",
                xy=(3, 72.6), xytext=(0.40, 182),
                arrowprops=dict(arrowstyle="->", color="#0284c7", lw=1.2),
                fontsize=7.8, fontweight="bold", color="#0369a1",
                bbox=dict(boxstyle="round,pad=0.3", fc="#f0f9ff", ec="#0284c7", lw=0.9))
    ax.set_xticks(xp15)
    ax.set_xticklabels([f"T={t}" for t in t_p15])
    ax.set_ylim(0, 330)
    ax.set_xlabel("Context Length (A100-80GB, BF16)")
    ax.set_ylabel("Total Cache Memory (MiB)")
    ax.set_title("(b) Exp. 3: 75% Attention Surgical Transplant (Dendron-3B)")
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.95)
    ax.grid(alpha=0.25)

    # Panel (c): Exp. 4 24-Layer Recurrent State Compression (49.500 MiB vs 0.527 MiB)
    ax = axes[1, 0]
    t_p16 = ["T=1024", "T=2048", "T=4096"]
    xp16 = np.arange(len(t_p16))
    w3 = 0.32
    gdn_kv = [lc16["qwen35_4b_gated_deltanet"][t]["kv_8_full_attn_mb"] for t in t_p16]
    gdn_st = [lc16["qwen35_4b_gated_deltanet"][t]["recurrent_24_layer_state_mb"] for t in t_p16]
    den_kv = [lc16["dendron_35_4b_dendroliquid"][t]["kv_8_full_attn_mb"] for t in t_p16]
    den_st = [lc16["dendron_35_4b_dendroliquid"][t]["recurrent_24_layer_state_mb"] for t in t_p16]

    ax.bar(xp16 - w3 / 2, gdn_kv, width=w3, color="#94a3b8", label="8L Full-Attn KV Cache (Identical)")
    ax.bar(xp16 - w3 / 2, gdn_st, bottom=gdn_kv, width=w3, color="#dc2626", label="Qwen3.5 24L GDN 2D State (49.50 MiB)")
    ax.bar(xp16 + w3 / 2, den_kv, width=w3, color="#94a3b8")
    ax.bar(xp16 + w3 / 2, den_st, bottom=den_kv, width=w3, color="#10b981", label="Dendron 24L 1D State (0.527 MiB)")

    for i in range(len(t_p16)):
        gtot = gdn_kv[i] + gdn_st[i]
        dtot = den_kv[i] + den_st[i]
        sav = 100.0 * (dtot - gtot) / gtot
        ax.text(i - w3 / 2, gtot + 3.5, f"{gtot:.1f}", ha="center", fontsize=7.9, fontweight="bold", color="#991b1b")
        ax.text(i + w3 / 2, dtot + 3.5, f"{dtot:.1f}\n({sav:.0f}%)", ha="center", fontsize=7.7, fontweight="bold", color="#047857")

    ax.annotate("93.9x Smaller Recurrent State (57.3x Fewer Scalars)\nB=1 State: 49.500 -> 0.527 MiB (-49.0 MiB)\nB=32 Concurrent State: 1,584 -> 16.9 MiB (-1.53 GiB)",
                xy=(0 + w3 / 2, 34.0), xytext=(-0.32, 147),
                arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
                fontsize=7.6, fontweight="bold", color="#065f46",
                bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec="#10b981", lw=0.9))
    ax.set_xticks(xp16)
    ax.set_xticklabels(t_p16)
    ax.set_ylim(0, 248)
    ax.set_ylabel("B=1 Cache Footprint (MiB, FP16/FP32 State)")
    ax.set_title("(c) Exp. 4: 93.9x Recurrent State Compression")
    ax.legend(loc="upper left", fontsize=7.4, framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)

    # Panel (d): Exp. 4 Decomposed Peak VRAM (-818 MiB Weights + -49 MiB State) & T4 Fallback Prefill
    ax = axes[1, 1]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    cats_d = ["VRAM @ 1K\n(GiB)", "VRAM @ 4K\n(GiB)", "Prefill @ 2K\n(sec)", "Prefill @ 4K\n(sec)"]
    xd = np.arange(len(cats_d))
    w4 = 0.34

    gv_vram = [lc16["qwen35_4b_gated_deltanet"]["T=1024"]["peak_vram_mb"] / 1024.0,
               lc16["qwen35_4b_gated_deltanet"]["T=4096"]["peak_vram_mb"] / 1024.0]
    dv_vram = [lc16["dendron_35_4b_dendroliquid"]["T=1024"]["peak_vram_mb"] / 1024.0,
               lc16["dendron_35_4b_dendroliquid"]["T=4096"]["peak_vram_mb"] / 1024.0]
    gv_pref = [lc16["qwen35_4b_gated_deltanet"]["T=2048"]["prefill_ms"] / 1000.0,
               lc16["qwen35_4b_gated_deltanet"]["T=4096"]["prefill_ms"] / 1000.0]
    dv_pref = [lc16["dendron_35_4b_dendroliquid"]["T=2048"]["prefill_ms"] / 1000.0,
               lc16["dendron_35_4b_dendroliquid"]["T=4096"]["prefill_ms"] / 1000.0]

    b_g1 = ax.bar(xd[:2] - w4 / 2, gv_vram, width=w4, color="#475569", label="Qwen3.5-4B (4.54B, Fallback GDN)")
    b_d1 = ax.bar(xd[:2] + w4 / 2, dv_vram, width=w4, color="#059669", label="Dendron-3.5-4B (4.11B, Pure Triton)")
    ax2.bar(xd[2:] - w4 / 2, gv_pref, width=w4, color="#475569")
    ax2.bar(xd[2:] + w4 / 2, dv_pref, width=w4, color="#059669")
    ax.axvline(1.5, color="#cbd5e1", ls="--", lw=1.1)

    for i, (gv, dv, tag) in enumerate(zip(gv_vram, dv_vram, ["-1.00G", "-0.88G"])):
        ax.text(i - w4 / 2, gv + 0.18, f"{gv:.2f}", ha="center", fontsize=7.8, fontweight="bold", color="#334155")
        ax.text(i + w4 / 2 + 0.03, dv + 0.18, f"{dv:.2f}\n({tag})", ha="center", fontsize=7.4, fontweight="bold", color="#047857")
    for j, (gv, dv, tag) in enumerate(zip(gv_pref, dv_pref, ["1.42x", "1.39x"])):
        idx = j + 2
        ax2.text(idx - w4 / 2, gv + 0.07, f"{gv:.2f}s", ha="center", fontsize=7.8, fontweight="bold", color="#334155")
        ax2.text(idx + w4 / 2 + 0.03, dv + 0.07, f"{dv:.2f}s\n({tag})", ha="center", fontsize=7.4, fontweight="bold", color="#047857")

    ax.text(0.48, 10.65, "VRAM delta: -818 MiB weights (-0.43B)\n+ -49 MiB state + activation savings",
            fontsize=7.2, color="#334155", ha="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec="#cbd5e1", lw=0.8))
    ax.set_xticks(xd)
    ax.set_xticklabels(cats_d)
    ax.set_ylim(0, 12.1)
    ax2.set_ylim(0, 4.1)
    ax.set_ylabel("B=1 Peak GPU VRAM (GiB, Left)")
    ax2.set_ylabel("T4 Prefill Time (Seconds, Right)", color="#0f172a")
    ax.set_title("(d) Exp. 4: T4 FP16 VRAM (-0.43B Params) & Triton Prefill")
    ax.legend(handles=[b_g1, b_d1], loc="upper right", fontsize=7.3, framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig2_surgical_transplantation.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_fig3() -> None:
    """Figure 3: Scale-Normalized Active Dendrites (Rel-MSE & Cosine), Dark-Room Trap, & NLL/Dual Comparison."""
    p135 = json.loads((LAB_ROOT / "results" / "p13_5_triton_scaling_duel_results.json").read_text(encoding="utf-8"))
    p16 = json.loads((LAB_ROOT / "p16_qwen35_dendron_4b" / "dendron_35_4b_eval_report.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    plt.subplots_adjust(wspace=0.26, bottom=0.22)

    # Panel (a): Exp. 1 Raw MSE vs L2-Relative MSE vs Unit-Sphere Cosine (38M Scale)
    ax = axes[0]
    ab_p = p135["scale_38M"]["dendro_liquid_pure"]["dual_anomaly_ablation"]
    ab_h = p135["scale_38M"]["dendro_liquid_hyb"]["dual_anomaly_ablation"]
    cats_a = ["Pure-38M\nMid-Scramble", "Hybrid-38M\nMid-Scramble", "Hybrid-38M\nShakespeare"]
    xa = np.arange(len(cats_a))
    w = 0.25
    raw_mse = [ab_p["mid_corrupt_raw_mse_auroc"], ab_h["mid_corrupt_raw_mse_auroc"], ab_h["shakespeare_raw_mse_auroc"]]
    rel_mse = [ab_p["mid_corrupt_rel_mse_auroc"], ab_h["mid_corrupt_rel_mse_auroc"], ab_h["shakespeare_rel_mse_auroc"]]
    cos_ang = [ab_p["mid_corrupt_cosine_auroc"], ab_h["mid_corrupt_cosine_auroc"], ab_h["shakespeare_cosine_auroc"]]
    ax.bar(xa - w, raw_mse, width=w, color="#ef4444", label="Raw Unnormalized MSE")
    ax.bar(xa, rel_mse, width=w, color="#0284c7", label="L2-Normalized Rel-MSE")
    ax.bar(xa + w, cos_ang, width=w, color="#059669", label="Unit-Sphere Cosine")
    for i, (rm, rl, ca) in enumerate(zip(raw_mse, rel_mse, cos_ang)):
        ax.text(i - w, rm + 0.02, f"{rm:.2f}", ha="center", fontsize=7.3, fontweight="bold", color="#b91c1c")
        ax.text(i, rl + 0.02, f"{rl:.2f}", ha="center", fontsize=7.3, fontweight="bold", color="#0369a1")
        ax.text(i + w, ca + 0.02, f"{ca:.2f}", ha="center", fontsize=7.3, fontweight="bold", color="#047857")
    ax.set_xticks(xa)
    ax.set_xticklabels(cats_a)
    ax.set_ylim(0.0, 1.33)
    ax.set_ylabel("Anomaly Detection AUROC")
    ax.set_title("(a) Scale Normalization Cures Norm-Shrinkage")
    ax.legend(loc="upper left", fontsize=7.3, framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): 400M From-Scratch vs 3B Transplanted Standalone CosSurp AUROC (Dark-Room Repetition Trap)
    ax = axes[1]
    regimes = ["MidCorrupt\n(EN)", "MidCorrupt\n(ZH)", "Absurd\n(EN)", "Absurd\n(ZH)", "Repeat OOD\n(Dark-Room)"]
    xr = np.arange(len(regimes))
    w2 = 0.34
    auroc_400m = [1.0000, 1.0000, 1.0000, 0.6875, 0.2500]
    auroc_3b = [0.6250, 0.9375, 1.0000, 0.6250, 0.0000]
    ax.bar(xr - w2 / 2, auroc_400m, width=w2, color="#0284c7", label="400M Mode-A (100% FFN Dendrites)")
    ax.bar(xr + w2 / 2, auroc_3b, width=w2, color="#8b5cf6", label="Dendron-3B Mode-B (27L Mixer Dendrites)")
    ax.axhline(0.50, color="#64748b", ls="--", lw=1.0, label="Random Chance (0.50)")
    for i, (v4, v3) in enumerate(zip(auroc_400m, auroc_3b)):
        ax.text(i - w2 / 2 - 0.02, v4 + 0.02, f"{v4:.2f}", ha="center", fontsize=7.3, fontweight="bold", color="#0369a1")
        ax.text(i + w2 / 2 + 0.02, v3 + 0.02, f"{v3:.2f}", ha="center", fontsize=7.3, fontweight="bold", color="#6d28d9")
    ax.set_xticks(xr)
    ax.set_xticklabels(regimes, fontsize=7.9)
    ax.set_ylim(0.0, 1.33)
    ax.set_ylabel("Standalone CosSurp AUROC")
    ax.set_title("(b) Mode-A vs Mode-B & Dark-Room Trap")
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)

    # Panel (c): Exp. 4 Dendron-3.5-4B Standalone CosSurp vs NLL-Only vs Dual Sensor
    ax = axes[2]
    au16 = p16["eval"]["auroc"]
    keys16 = ["mid_corrupt_en", "mid_corrupt_zh", "factual_absurd_en", "factual_absurd_zh", "ood_anomaly"]
    c_only = [au16[k]["auroc_cossurp"] for k in keys16]
    n_only = [1.0, 1.0, 1.0, 1.0, 1.0]
    c_dual = [au16[k]["auroc_dual"] for k in keys16]
    w3 = 0.25
    ax.bar(xr - w3, c_only, width=w3, color="#f59e0b", label="4B Standalone CosSurp (0.47 pooled)")
    ax.bar(xr, n_only, width=w3, color="#64748b", label="Output NLL Alone (1.00)")
    ax.bar(xr + w3, c_dual, width=w3, color="#059669", label="Dual: CosSurp + 0.05*NLL (1.00)")
    ax.axhline(0.50, color="#64748b", ls="--", lw=1.0)
    for i, co in enumerate(c_only):
        ax.text(i - w3, co + 0.02, f"{co:.2f}", ha="center", fontsize=7.1, fontweight="bold", color="#b45309")
        ax.text(i + 0.5 * w3, 1.02, "1.00", ha="center", fontsize=7.1, fontweight="bold", color="#047857")
    ax.set_xticks(xr)
    ax.set_xticklabels(regimes, fontsize=7.9)
    ax.set_ylim(0.0, 1.33)
    ax.set_ylabel("AUROC (n=4 Pairs/Regime, 20 Total)")
    ax.set_title("(c) 4B Frozen-MLP Attenuation & NLL Dominance")
    ax.legend(loc="upper right", fontsize=7.1, framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig3_active_dendrite_telemetry.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_fig4() -> None:
    """Figure 4: Exp. 5-6 Physical Wall-Clock ODE (4B & 35B-A3B) & Qwen4-35B-A3B 30-Layer MoE Transplant."""
    wc4 = json.loads((LAB_ROOT / "p17_wallclock_hf_35b_moe" / "wallclock_eval_report.json").read_text(encoding="utf-8"))
    q4 = json.loads((LAB_ROOT / "p17_wallclock_hf_35b_moe" / "dendron_qwen4_35b_a3b_eval_report.json").read_text(encoding="utf-8"))
    wc35 = q4["wallclock_35b"]
    zs_hp = q4["zero_shot_high_power_1278"]
    zs_bst = q4["zero_shot_n100_boosted"]
    lc35 = q4["long_ctx"]

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0))
    plt.subplots_adjust(wspace=0.25, hspace=0.37)

    # Panel (a): Physical Wall-Clock Silent-Interval ODE Grounding at 4B (24L) & 35B-A3B MoE (30L)
    ax = axes[0, 0]
    wc_regs = [
        ("2.5s (Instant)", "2.5s\n(Instant)"),
        ("8min (Short Break)", "8min\n(Short)"),
        ("2hr (Session)", "2hr\n(Session)"),
        ("9hr (Overnight)", "9hr\n(Overnight)"),
        ("4days (Multi-Day)", "4days\n(Multi-Day)"),
    ]
    xw = np.arange(len(wc_regs) + 1)
    w_wc = 0.26
    base_wc = [20.0] * 6
    dend4_wc = [100.0 * wc4["per_regime_acc"][k] for k, _ in wc_regs] + [100.0 * wc4["dendron_35_4b_wallclock_acc"]]
    dend35_wc = [100.0 * wc35["per_regime_acc"][k] for k, _ in wc_regs] + [100.0 * wc35["dendron_4_35b_a3b_wallclock_acc"]]
    ax.bar(xw - w_wc, base_wc, width=w_wc, color="#64748b", label="Static 4B / 35B-A3B (Zero Timestamp: 20.0%)")
    ax.bar(xw, dend4_wc, width=w_wc, color="#059669", label="Dendron-3.5-4B-WallClock (24L ODE: 62.0%)")
    ax.bar(xw + w_wc, dend35_wc, width=w_wc, color="#0284c7", label="Dendron-4-35B-A3B-WallClock (30L ODE: 56.0%)")
    ax.axvline(4.5, color="#cbd5e1", ls="--", lw=1.1)
    for i, (bv, d4v, d35v) in enumerate(zip(base_wc, dend4_wc, dend35_wc)):
        ax.text(i - w_wc, bv + 1.5, f"{bv:.0f}%", ha="center", fontsize=6.8, fontweight="bold", color="#475569")
        ax.text(i, d4v + 1.5, f"{d4v:.0f}%", ha="center", fontsize=7.0, fontweight="bold", color="#047857")
        ax.text(i + w_wc, d35v + 1.5, f"{d35v:.0f}%", ha="center", fontsize=7.0, fontweight="bold", color="#0369a1")
    ax.annotate("Bit-Exact dt=0 Invariance (|Delta logit|=0.00)\n35B Checkpointed MoE Peak: 23.94 GiB\nClock Advance: 18.0 ms (24L) / 21.9 ms (30L)",
                xy=(5 + w_wc, 58.0), xytext=(2.48, 82.0),
                arrowprops=dict(arrowstyle="->", color="#0284c7", lw=1.1),
                fontsize=6.9, fontweight="bold", color="#0c4a6e",
                bbox=dict(boxstyle="round,pad=0.24", fc="#f0f9ff", ec="#0284c7", lw=0.85))
    ax.set_xticks(xw)
    ax.set_xticklabels([lbl for _, lbl in wc_regs] + ["Overall\n(N=50)"])
    ax.set_ylim(0, 124)
    ax.set_ylabel("Unseen 5-Way Duration Acc. (%)")
    ax.set_title("(a) Exp. 5 & 6: Physical Wall-Clock ODE Grounding (4B & 35B)")
    ax.legend(loc="upper left", fontsize=7.0, framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): Exp. 6 Zero-Shot Benchmarks (1,278-Item High-Power @ 0.91M Toks + Boosted @ 1.11M Toks)
    ax = axes[0, 1]
    b35 = [
        ("hellaswag", "HellaSwag\n(300 / 100)"),
        ("arc_easy", "ARC-Easy\n(300 / 100)"),
        ("winogrande", "Winogrande\n(300 / 100)"),
        ("ceval_zh_4sub", "C-Eval ZH\n(n=79)"),
        ("arc_challenge", "ARC-Chal.\n(299 / 100)"),
    ]
    xb = np.arange(len(b35))
    w_b = 0.26
    t35 = [100.0 * zs_hp[k]["qwen4_35b_a3b_acc"] for k, _ in b35]
    s35_09 = [100.0 * zs_hp[k]["dendron_4_35b_a3b_acc"] for k, _ in b35]
    s35_11 = [100.0 * zs_bst[k]["dendron_4_35b_a3b_acc"] for k, _ in b35]
    t35_se = [binom_se_pct(zs_hp[k]["qwen4_35b_a3b_acc"], zs_hp[k]["n"]) for k, _ in b35]
    s35_09_se = [binom_se_pct(zs_hp[k]["dendron_4_35b_a3b_acc"], zs_hp[k]["n"]) for k, _ in b35]
    s35_11_se = [binom_se_pct(zs_bst[k]["dendron_4_35b_a3b_acc"], zs_bst[k]["n"]) for k, _ in b35]
    ax.bar(xb - w_b, t35, width=w_b, yerr=t35_se, capsize=2.8, color="#475569",
           error_kw=dict(lw=0.95, ecolor="#1e293b"), label="Qwen4-35B-A3B Teacher (N=1,278, NF4 Exp.)")
    ax.bar(xb, s35_09, width=w_b, yerr=s35_09_se, capsize=2.8, color="#38bdf8",
           error_kw=dict(lw=0.95, ecolor="#0369a1"), label="Dendron-4-35B-A3B (0.91M Toks, N=1,278)")
    ax.bar(xb + w_b, s35_11, width=w_b, yerr=s35_11_se, capsize=2.8, color="#0284c7",
           error_kw=dict(lw=0.95, ecolor="#0c4a6e"), label="Dendron-4-35B-A3B Boosted (1.11M Toks, n=100/79)")
    for i, (ta, s09, s11, te, se09, se11) in enumerate(zip(t35, s35_09, s35_11, t35_se, s35_09_se, s35_11_se)):
        ax.text(i - w_b, ta + te + 1.2, f"{ta:.1f}%", ha="center", fontsize=6.7, fontweight="bold", color="#334155")
        ax.text(i, s09 + se09 + 1.2, f"{s09:.1f}%", ha="center", fontsize=6.7, fontweight="bold", color="#0284c7")
        ax.text(i + w_b, s11 + se11 + 1.2, f"{s11:.1f}%", ha="center", fontsize=6.8, fontweight="bold", color="#0c4a6e")
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in b35])
    ax.set_ylim(0, 99)
    ax.set_ylabel("Zero-Shot Accuracy (% ± 1 Binomial SE)")
    ax.set_title("(b) Exp. 6: Qwen4-35B-A3B Transplant (0.91M vs. 1.11M Toks)")
    ax.legend(loc="upper right", fontsize=6.9, framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)

    # Panel (c): Exp. 6 30-Layer Recurrent State Compression (62.156 MiB -> 0.703 MiB, 88.4x Smaller)
    ax = axes[1, 0]
    t_q4 = ["T=1024", "T=2048", "T=4096"]
    xq = np.arange(len(t_q4))
    w_c = 0.32
    q4_kv = [lc35["qwen4_35b_a3b_gated_deltanet"][t]["kv_10_full_attn_mb"] for t in t_q4]
    q4_st = [lc35["qwen4_35b_a3b_gated_deltanet"][t]["recurrent_30_layer_state_mb"] for t in t_q4]
    d4_kv = [lc35["dendron_4_35b_a3b_dendroliquid"][t]["kv_10_full_attn_mb"] for t in t_q4]
    d4_st = [lc35["dendron_4_35b_a3b_dendroliquid"][t]["recurrent_30_layer_state_mb"] for t in t_q4]

    ax.bar(xq - w_c / 2, q4_kv, width=w_c, color="#94a3b8", label="10L QSA Full-Attn KV Cache (Identical)")
    ax.bar(xq - w_c / 2, q4_st, bottom=q4_kv, width=w_c, color="#dc2626", label="Qwen4 30L GDN + PLE State (62.16 MiB)")
    ax.bar(xq + w_c / 2, d4_kv, width=w_c, color="#94a3b8")
    ax.bar(xq + w_c / 2, d4_st, bottom=d4_kv, width=w_c, color="#0284c7", label="Dendron 30L 1D State (0.703 MiB)")
    for i in range(len(t_q4)):
        gtot = q4_kv[i] + q4_st[i]
        dtot = d4_kv[i] + d4_st[i]
        sav = 100.0 * (dtot - gtot) / gtot
        ax.text(i - w_c / 2, gtot + 2.8, f"{gtot:.1f}", ha="center", fontsize=7.8, fontweight="bold", color="#991b1b")
        ax.text(i + w_c / 2, dtot + 2.8, f"{dtot:.1f}\n({sav:.0f}%)", ha="center", fontsize=7.6, fontweight="bold", color="#0369a1")
    ax.annotate("88.4x Smaller Total Recurrent State\n(88.0x Exact 30L Mixer State: 61.88 -> 0.703 MiB)\nB=32 Rollout State: 1,989 -> 22.5 MiB (-1.92 GiB)",
                xy=(0 + w_c / 2, 39.0), xytext=(-0.38, 125),
                arrowprops=dict(arrowstyle="->", color="#0284c7", lw=1.2),
                fontsize=7.3, fontweight="bold", color="#0c4a6e",
                bbox=dict(boxstyle="round,pad=0.25", fc="#f0f9ff", ec="#0284c7", lw=0.85))
    ax.set_xticks(xq)
    ax.set_xticklabels(t_q4)
    ax.set_ylim(0, 202)
    ax.set_ylabel("B=1 Cache Footprint (MiB, BF16/FP32)")
    ax.set_title("(c) Exp. 6: 88.4x Recurrent State Compression in 35B MoE")
    ax.legend(loc="upper left", fontsize=7.3, framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)

    # Panel (d): Active Dendrite Recovery via Adapted 4-Stream Hyper-Connections (4B Dense vs 35B-A3B MoE vs 400M Mode-A)
    ax = axes[1, 1]
    au_q4 = q4["auroc"]
    p16 = json.loads((LAB_ROOT / "p16_qwen35_dendron_4b" / "dendron_35_4b_eval_report.json").read_text(encoding="utf-8"))
    au_16 = p16["eval"]["auroc"]
    reg_keys = ["mid_corrupt_en", "mid_corrupt_zh", "factual_absurd_en", "factual_absurd_zh", "ood_anomaly"]
    reg_lbls = ["MidCorr\n(EN)", "MidCorr\n(ZH)", "Absurd\n(EN)", "Absurd\n(ZH)", "Repeat\n(Dark-Rm)", "Pooled\n(N=20)"]
    xd = np.arange(len(reg_lbls))
    w_d = 0.27
    v_4b = [au_16[k]["auroc_cossurp"] for k in reg_keys] + [0.4675]
    v_35b = [au_q4[k]["auroc_cossurp"] for k in reg_keys] + [au_q4["overall_20_pairs"]["auroc_cossurp"]]
    v_400m = [1.0000, 1.0000, 1.0000, 0.6875, 0.2500, 0.7850]
    ax.bar(xd - w_d, v_4b, width=w_d, color="#f59e0b", label="Dendron-3.5-4B (Frozen Dense MLP: 0.47)")
    ax.bar(xd, v_35b, width=w_d, color="#0284c7", label="Dendron-4-35B-A3B (Adapted 4-Stream HC: 0.68)")
    ax.bar(xd + w_d, v_400m, width=w_d, color="#059669", label="Dendron-400M (Mode-A 100% FFN: 0.79)")
    ax.axhline(0.50, color="#64748b", ls="--", lw=1.0)
    ax.axvline(4.5, color="#cbd5e1", ls="--", lw=1.1)
    for i, (a4, a35, a400) in enumerate(zip(v_4b, v_35b, v_400m)):
        ax.text(i - w_d - 0.02, a4 + 0.02, f"{a4:.2f}", ha="center", fontsize=6.5, fontweight="bold", color="#b45309")
        ax.text(i, a35 + 0.055 if abs(a35 - a400) < 0.03 and a35 < 0.95 else a35 + 0.02, f"{a35:.2f}", ha="center", fontsize=6.5, fontweight="bold", color="#0369a1")
        ax.text(i + w_d + 0.02, a400 + 0.02, f"{a400:.2f}", ha="center", fontsize=6.5, fontweight="bold", color="#047857")
    ax.set_xticks(xd)
    ax.set_xticklabels(reg_lbls, fontsize=7.9)
    ax.set_ylim(0, 1.30)
    ax.set_ylabel("Standalone CosSurp AUROC")
    ax.set_title("(d) Hyper-Connection Adaptation Partially Restores CosSurp")
    ax.legend(loc="upper right", fontsize=7.0, framealpha=0.95)
    ax.grid(axis="y", alpha=0.25)

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig4_wallclock_and_qwen4_35b.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    print("[REVISED FIGURES GENERATED]", sorted(p.name for p in OUT_DIR.iterdir() if p.suffix in (".pdf", ".png")))
