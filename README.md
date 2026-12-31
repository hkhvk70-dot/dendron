# Dendron

**Diagonal Continuous-Time Liquid Sequence Mixers, Wall-Clock Physical Time Grounding, and Scale-Normalized Active Dendritic Predictive Coding from Tabula-Rasa Pretraining to 35B-A3B MoE Transplantation**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25827620.svg)](https://doi.org/10.5281/zenodo.25827620)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Huan111111%2FDendron-ffd21e.svg)](https://huggingface.co/Huan111111/Dendron)
[![Code & 400M/4B/35B License: Apache-2.0](https://img.shields.io/badge/Code_%26_400M%2F4B%2F35B-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Dendron-3B Delta: Qwen Research](https://img.shields.io/badge/Dendron--3B_Delta-Qwen_Research_License-f59e0b.svg)](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
[![CUDA: 3 Fused Triton Kernels](https://img.shields.io/badge/CUDA-3_Fused_Triton_Kernels-10b981.svg)](#repository-structure)

**Paper (Open-Access Preprint PDF):** [`Dendron_2026_Technical_Report.pdf`](./Dendron_2026_Technical_Report.pdf) · **Zenodo Permanent Archive:** [https://doi.org/10.5281/zenodo.25827620](https://doi.org/10.5281/zenodo.25827620) · **Model Hub:** [https://huggingface.co/Huan111111/Dendron](https://huggingface.co/Huan111111/Dendron)

---

## Overview

Hybrid subquadratic language models increasingly interleave linear-complexity recurrent sequence mixers with sparse full-attention layers, exemplified by `3:1` schedules such as `Qwen3.5-4B` (24 matrix-valued `Gated DeltaNet` layers + 8 full-attention layers). However, two-dimensional outer-product associative states allocate `49.500 MiB` across 24 layers at batch size `B=1` (`557,056` state scalars/layer, growing to **`1.55 GiB` at `B=32`**) and typically rely on custom compiled C++/CUDA wheel toolchains (`causal-conv1d`).

Once 25% full-attention layers already provide exact global key-value retrieval, **Dendron** investigates replacing the remaining 75% sequence mixers with **diagonal 1D continuous-time liquid vector recurrences** paired with **two-compartment Scale-Normalized Active Dendritic predictive coding**—implemented entirely in **three zero-copy pure-Python Triton CUDA kernels** with analytical backward passes and zero C++ wheel dependencies.

---

## Key Empirical Findings

### 1. Hardware-Fused Triton Kernels & Tabula-Rasa Pretraining (`15.7M` -> `389.3M`, `5.0B` Tokens)

![From-Scratch Scaling & Triton Throughput](./paper/fig1_from_scratch_scaling.png)

- **Three Zero-Copy Triton Kernels (`dendron/triton_cfc_kernels_v2.py`)**:
  - `19.1x–26.2x` isolated continuous-time liquid scan `Fwd+Bwd` speedup over eager PyTorch (`T=2048–4096`).
  - **`-66.3% to -71.0%` training peak VRAM** reduction (`1,575 -> 531 MiB` at `T=2048`; `3,128 -> 907 MiB` at `T=4096`).
  - Surpasses fused `Llama`-SDPA full-model training throughput for `T >= 1024` (**`+36.9%` Hybrid / `+59.7%` Pure** at `T=4096` on a `12 GiB` RTX 5070 Ti Laptop GPU), with analytical FP32 backward max error verified down to `9.54e-7` (`results/triton_gradcheck_and_param_audit.json`).
- **Tabula-Rasa Bilingual Pretraining (`Dendron-150M` -> `Dendron-400M`, `0` External Weights)**:
  - Trained from 100% random initialization with a custom `32,768`-vocab bilingual Byte-Level BPE tokenizer on `5.0B` 50/50 Chinese-English tokens (`389.34M` params + `1,600` Chat SFT steps).
  - Reduces 24-chunk held-out validation perplexity from `19.88 -> 13.20` (`ZH`) and `23.46 -> 14.54` (`EN`), reaches `42.5%` length-normalized `HellaSwag` (`50.0%` raw / `30.0%` norm `ARC-Easy`), and cuts `T=4096` inference cache by **`74.94%`** (`582.75 -> 146.05 MiB`, constant `0.357 MiB` recurrent state).

### 2. Surgical Layer Transplantation (`Dendron-3B` & `Dendron-3.5-4B` vs. `Qwen3.5-4B` `Gated DeltaNet`)

![Surgical Layer Transplantation & State Compression](./paper/fig2_surgical_transplantation.png)

| Model | Total Params | Architecture Schedule | `24L` / `27L` Recurrent State (`B=1`) | `ARC-Easy` (`n=100`) | `HellaSwag` (`n=100`) | `C-Eval ZH` (`n=79`) | `Winogrande` (`n=100`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-3B-Instruct` | `3.09B` | `36` GQA Full-Attention | `288.00 MiB` KV @ `8K` | `67.0%` | `68.0%` | --- | --- |
| **`Dendron-3B`** *(ours)* | `3.28B` | `27` Dendron Liquid + `9` GQA | **`0.464 MiB`** (`72.61 MiB` total @ `8K`, **`-74.79%`**) | **`65.0%`** | **`61.0%`** | --- | --- |
| `Qwen3.5-4B` *(teacher)* | `4.54B` | `24` Matrix `Gated DeltaNet` + `8` Attn | `49.500 MiB` (`1.55 GiB` @ `B=32`) | `67.0%` | `67.0%` | `48.1%` | `72.0%` |
| **`Dendron-3.5-4B`** *(ours)* | **`4.11B`** (`-429M`) | `24` Diagonal Dendron Liquid + `8` Attn | **`0.527 MiB`** (**`93.9x` smaller**; `16.9 MiB` @ `B=32`) | **`61.0%`** | **`61.0%`** | **`49.4%`** | **`57.0%`** |
| `Qwen4-35B-A3B` *(NF4 teacher)* | `35B-A3B` | `30` Matrix `Gated DeltaNet` + `10` QSA-Attn | `62.156 MiB` (`1.94 GiB` @ `B=32`) | `76.0%` (`78.7%` @300) | `74.0%` (`71.3%` @300) | `68.4%` (`67.1%` @B1) | `70.0%` (`71.0%` @300) |
| **`Dendron-4-35B-A3B(-WallClock)`** *(ours, `1.11M` tok)* | **`35B-A3B`** (`-351M` mixers) | `30` Iso-Width Dendron + `10` QSA-Attn + `4`-Stream HC + Wall-Clock ODE | **`0.703 MiB`** (**`88.4x` smaller**; `22.5 MiB` @ `B=32`) | **`67.0%`** (`60.3%` @0.91M/300) | **`68.0%`** (`62.7%` @0.91M/300) | **`54.4%`** (`+7.6%` vs 0.91M) | **`62.0%`** (`54.7%` @0.91M/300) |

- **Transparent Memory Decomposition (`Dendron-3.5-4B`)**: Replacing all 24 `Gated DeltaNet` layers reduces linear-mixer parameters by **`42.44%`** (`1,011.5M -> 582.4M`, saving `818.43 MiB` in FP16 weights) and shrinks 24-layer recurrent state by **`93.9x`** (`49.500 -> 0.527 MiB`, `57.3x` fewer state scalars, saving **`1.53 GiB` in recurrent state alone at `B=32`**), yielding `-0.88 to -1.00 GiB` lower `B=1` FP16 peak VRAM whilecandidly documenting a `-15.0` point trade-off on entity-dense `Winogrande` pronoun coreference (`p = 0.025`).

### 3. Scale-Normalized Active Dendrites, Dark-Room Repetition Trap, & Mode-A vs. Mode-B Contrast

![Active Dendrite Anomaly Telemetry](./paper/fig3_active_dendrite_telemetry.png)

- **Curing Norm-Shrinkage Inversion**: Mid-sequence token corruption shrinks basal $L_2$ norms (`2.15 -> 2.02`), inverting raw Euclidean MSE (`0.7023` AUROC at `38M`); scale normalization via either $L_2$-relative MSE or unit-sphere cosine surprise $S_{\cos,t} = 1 - \langle \hat{v}_{b,t}, \hat{v}_{a,t} \rangle$ restores **`1.0000` AUROC**.
- **Predictive-Coding Dark-Room Trap**: Repetitive degenerate strings (`###===000`) become trivially predictable after a few steps, yielding *lower* local surprise than natural language (`0.00–0.25` AUROC across `400M–4B`).
- **Mode-A vs. Mode-B Architectural Contrast & Hyper-Connection Recovery**: Standalone hidden-layer $S_{\cos}$ reaches **`1.0000` AUROC** across 3 semantic/absurdity regimes when active dendrites reside in every FFN from scratch (`Dendron-400M`, Mode A), attenuates to `0.4675` pooled AUROC in dense frozen-MLP `Dendron-3.5-4B`, and partially rebounds to **`0.6750` pooled / `0.7250` macro AUROC** (`1.0000` on both EN and ZH mid-sequence semantic derailment; `0.8750` on ZH absurdity) when 4-stream Low-Rank Hyper-Connections adapt in `Dendron-4-35B-A3B`.

### 4. Zero-Timestamp Physical Wall-Clock ODE Grounding (`4B` & `35B-A3B`) & `Qwen4-35B-A3B` Scaling

![Physical Wall-Clock ODE Grounding & Qwen4-35B-A3B Transplant](./paper/fig4_wallclock_and_qwen4_35b.png)

- **Physical Elapsed-Time Grounding Without Prompt Timestamps (`4B` & `35B-A3B`)**: Equipping continuous-time liquid ODE states with `advance_wall_clock(dt_seconds)` ($\tau_{\text{wall}} \in [1\text{ s}, 7\text{ days}]$) guarantees **bit-exact `0.00e+00` logit difference at `dt = 0`** while lifting 50 unseen held-out zero-timestamp physical duration trials from `20.0%` (static ceiling) to **`62.0%` in `Dendron-3.5-4B-WallClock`** (`18.02 ms` across 24L) and **`56.0%` in `Dendron-4-35B-A3B-WallClock`** (`21.94 ms` across 30L; trained zero-OOM in **`23.94 GiB` peak VRAM** on 1x `A100-40GB` via checkpointed `NF4` experts).
- **Single-`A100-40GB` Streaming Transplantation of `Qwen/Qwen4-35B-A3B` (`Dendron-4-35B-A3B`)**: Streams 33 shards (`105.84 GiB` raw BF16) onto one `A100-40GB` via `NF4-Group32` frozen routed experts (`16.88 GiB` VRAM) + `CPU-INT8` `160M`-row PLE (`19.37 GiB` RAM) while keeping all `1.004B` trainable student parameters in native `BF16` + `FP32` master weights. In **`1.11M` distillation tokens** (`240` S1 + `115` S2 steps), 30-layer recurrent state drops by **`88.4x`** (`62.156 -> 0.703 MiB`, saving **`1.92 GiB` at `B=32`**) while retaining **`91.89%–94.44%` (`n=100`) / `87.85%` (`n=300`)** on `HellaSwag`, **`88.16%`** on `ARC-Easy` (`67.0%` vs `76.0%`), **`88.57%`** on `Winogrande` (`62.0%` vs `70.0%`), and **`79.63%`** on `C-Eval ZH` (`54.4%` vs `68.4%`).

---

## Repository Structure

```text
dendron/
├── README.md                                  # Overview, empirical tables, & quickstart
├── CITATION.cff                               # GitHub citation metadata (Zenodo DOI 10.5281/zenodo.25793180)
├── LICENSE                                    # Apache License 2.0 (see Licensing section for 3B delta notice)
├── CODE_TO_PAPER_TRACEABILITY.md              # Exact equation-to-line & table-to-JSON audit index
├── PAPER_CN_COMPANION.md                      # Chinese technical companion summary
├── Dendron_2026_Technical_Report.pdf    # Full 15-page compiled paper PDF
├── dendron/                                   # Core Triton kernels, models, & 4 experimental pipelines
│   ├── triton_cfc_kernels_v2.py               # 3 fused Triton CUDA kernels (CfC scan, NMDA-4 gate, Cosine error)
│   ├── dendroliquid_v2_model.py               # Mode-A tabula-rasa Dendron (150M / 400M) architecture
│   ├── p13_5_architectures.py                 # Exp 1: 15.7M & 38.3M controlled architecture comparison
│   ├── triton_cfc_kernels.py                  # Exp 1: Triton scan & L2-relative dendritic MSE kernels
│   ├── run_p13_5_triton_scaling_duel.py       # Exp 1: Benchmark & scale-normalization verification runner
│   ├── train_dendroliquid_colab.py            # Exp 2: 5.0B-token bilingual tabula-rasa pretraining & Chat SFT
│   ├── eval_400m_full.py                      # Exp 2: 24-chunk PPL, zero-shot MC, cache, & surprise AUROC
│   ├── chat_400m_local.py                     # Exp 2: Local interactive CLI inference for Dendron-400M
│   ├── sft_400m_imp_fork.py                   # Exp 2: Persona SFT specialization experiment
│   ├── p15_mohawk_dendron_3b.py               # Exp 3: Qwen2.5-3B -> Dendron-3B 27/36 GQA transplantation
│   ├── p16_qwen35_dendron_4b.py               # Exp 4: Qwen3.5-4B -> Dendron-3.5-4B 24/24 Gated DeltaNet replacement
│   ├── COLAB_ONE_CLICK_P16_A100.py            # Exp 4: Two-stage MOHAWK A100 distillation & zero-shot benchmark
│   ├── run_t4_fast_stage3.py                  # Exp 4: FP16 memory/latency/AUROC/generation evaluation on T4-16GB
│   └── upload_drive_weights_to_hf.py          # Utility to stream 400M / 3.5-4B checkpoints from Drive to HF Hub
├── results/                                   # Raw committed JSON verification logs & evaluation reports
│   ├── triton_gradcheck_and_param_audit.json  # FP32 analytical backward gradcheck & HF meta-device param audit
│   ├── p13_5_triton_scaling_duel_results.json # Exp 1: Raw speedups, VRAM, PPL, & scale-normalized AUROC
│   ├── dendron_35_4b_eval_report.json         # Exp 4: Raw Dendron-3.5-4B vs Qwen3.5-4B benchmarks & telemetry
│   ├── EVAL_REPORT_400M.md                    # Exp 2 detailed evaluation report
│   ├── EVAL_REPORT_DENDRON_3B.md              # Exp 3 detailed evaluation report
│   └── EVAL_REPORT_DENDRON_35_4B.md           # Exp 4 detailed evaluation report
└── paper/                                     # Complete LaTeX source & publication figures
    ├── main.tex
    ├── references.bib
    ├── build_dendron_figures.py
    ├── fig1_from_scratch_scaling.{pdf,png}
    ├── fig2_surgical_transplantation.{pdf,png}
    └── fig3_active_dendrite_telemetry.{pdf,png}
```

---

## Quickstart & Reproducibility

### Requirements

```bash
pip install torch>=2.4.0 triton>=3.0.0 transformers>=4.49.0 datasets tokenizers matplotlib
```

### 1. Run Experiment 1 (`15.7M` & `38.3M` Triton Speedup & Scale-Normalization Verification)

Runs end-to-end in `~10 minutes` on a single `12 GiB` CUDA GPU:

```bash
python dendron/run_p13_5_triton_scaling_duel.py
```

### 2. Run `Dendron-3.5-4B` Surgical `Gated DeltaNet` Transplantation & Evaluation

```bash
# Two-stage MOHAWK layer alignment + end-to-end KL distillation (BF16, >=40GB GPU)
python dendron/p16_qwen35_dendron_4b.py --mode all --d_inner 1792 --stage1_steps 1000 --stage2_steps 2000

# Regenerate all three publication vector PDFs and 300-DPI PNGs from raw JSON logs
python paper/build_dendron_figures.py
```

---

## Licensing

- **Source code, `Dendron-15.7M / 38.3M / 150M / 400M` tabula-rasa weights, and `Dendron-3.5-4B` delta weights** (distilled from Apache-2.0 [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B)): **[Apache License 2.0](./LICENSE)**.
- **`Dendron-3B` delta weights** (transplanted from [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)): governed by the upstream **Qwen Research License** (non-commercial research unless separately licensed).

---

## Citation

```bibtex
@misc{huan2026dendron,
  title        = {Dendron: Diagonal Continuous-Time Liquid Sequence Mixers, Wall-Clock Physical Time Grounding, and Scale-Normalized Active Dendritic Predictive Coding from Tabula-Rasa Pretraining to {35B-A3B} {MoE} Transplantation},
  author       = {Huan},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25827620},
  url          = {https://doi.org/10.5281/zenodo.25827620}
}
```
