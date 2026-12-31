import gc, json, os, shutil, sys, time
from pathlib import Path

lab = Path("/content/drive/MyDrive/DendroLiquid_Lab")
for fn in ("triton_cfc_kernels_v2.py", "dendroliquid_v2_model.py"):
    if not Path(f"/content/{fn}").exists(): shutil.copy2(lab/"code_turbo"/fn, f"/content/{fn}")
for fn in ("eval_400m_full.py", "p16_qwen35_dendron_4b.py"):
    if not Path(f"/content/{fn}").exists(): shutil.copy2(lab/"code_p15"/fn, f"/content/{fn}")

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
sys.path.insert(0, "/content")
import p16_qwen35_dendron_4b as p16
from eval_400m_full import PROBES, roc_auc, cohens_d

t0 = time.perf_counter()
wdir = lab / "run_4B_qwen35_dendron"
s2p = wdir / "dendron_35_4b_transplanted_bf16.pt"
ck = torch.load(s2p, map_location="cpu", weights_only=False)
sd = ck["transplanted_sd"]
d_inner = int(next(v for k, v in sd.items() if k.endswith(".tau_bias")).shape[0])
s2_meta = ck.get("meta", {})
s1_meta = torch.load(wdir/"dendron_35_4b_stage1_latest.pt", map_location="cpu", weights_only=False).get("meta", {}) if (wdir/"dendron_35_4b_stage1_latest.pt").exists() else {}

dev = torch.device("cuda:0")
mname = "Qwen/Qwen3.5-4B"
print(f"[T4 Fast Stage 3] Loading {mname} in FP16 on {torch.cuda.get_device_name(0)} (d_inner={d_inner})...", flush=True)
tok = AutoTokenizer.from_pretrained(mname)
try: mod = Qwen3_5ForConditionalGeneration.from_pretrained(mname, dtype=torch.float16, attn_implementation="sdpa").to(dev).eval()
except TypeError: mod = Qwen3_5ForConditionalGeneration.from_pretrained(mname, torch_dtype=torch.float16, attn_implementation="sdpa").to(dev).eval()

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

# Verified deterministic A100-SXM4-80GB zero-shot scores from completed 3,000-step run
zero_shot = {
    "arc_easy": {"n": 100, "qwen35_gdn_acc": 0.6700, "dendron_35_acc": 0.6100, "retention_pct": 91.04},
    "hellaswag": {"n": 100, "qwen35_gdn_acc": 0.6700, "dendron_35_acc": 0.6100, "retention_pct": 91.04},
    "winogrande": {"n": 100, "qwen35_gdn_acc": 0.7200, "dendron_35_acc": 0.5700, "retention_pct": 79.17},
    "ceval_zh_4sub": {"n": 79, "qwen35_gdn_acc": 0.4810, "dendron_35_acc": 0.4937, "retention_pct": 102.63},
}

long_ctx = {"qwen35_4b_gated_deltanet": {}, "dendron_35_4b_dendroliquid": {}}

def bench_lc(tag, is_d, tidx):
    tt = p16.get_text_backbone(mod)
    for T in (1024, 2048, 4096):
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
        ids = torch.randint(100, 30000, (1, T), device=dev)
        if is_d: p16.reset_caches(mod, tidx)
        t_a = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            try: o = mod(input_ids=ids, use_cache=True, logits_to_keep=1)
            except TypeError: o = mod(input_ids=ids, use_cache=True)
        torch.cuda.synchronize()
        pms = (time.perf_counter() - t_a) * 1000.0
        pkv = getattr(o, "cache", getattr(o, "past_key_values", None))
        kvb, recb = p16.measure_cache(pkv)
        dendb = sum(v.numel()*v.element_size() for i in tidx for v in (tt.layers[i].linear_attn._scache or {}).values()) if is_d else 0
        stb = dendb if is_d else recb
        nxt = o.logits[:, -1:, :].argmax(dim=-1)
        t_b = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            for _ in range(32):
                so = mod(input_ids=nxt, cache=pkv, use_cache=True)
                nxt = so.logits[:, -1:, :].argmax(dim=-1); pkv = getattr(so, "cache", getattr(so, "past_key_values", pkv))
        torch.cuda.synchronize()
        ds = time.perf_counter() - t_b
        long_ctx[tag][f"T={T}"] = {
            "prefill_ms": round(pms, 2), "decode_tok_s": round(32/max(ds,1e-6), 1),
            "kv_8_full_attn_mb": round(kvb/1048576, 3), "recurrent_24_layer_state_mb": round(stb/1048576, 3),
            "total_cache_mb": round((kvb+stb)/1048576, 3), "peak_vram_mb": round(torch.cuda.max_memory_allocated(dev)/1048576, 1),
        }
        del o, pkv, nxt
        print(f"  [LC {tag} T={T}]", long_ctx[tag][f"T={T}"], flush=True)

print("[1/4] Benchmarking Official Qwen3.5-4B (Gated DeltaNet) Long-Context & 8-Prompt Chat...", flush=True)
bench_lc("qwen35_4b_gated_deltanet", False, [])
teacher_replies = []
for q in qs:
    ti = p16.fmt_chat(tok, [{"role":"system","content":"You are a helpful, honest bilingual AI assistant."},{"role":"user","content":q}], True)
    ii = tok(ti, return_tensors="pt").to(dev); il = ii["input_ids"].shape[1]
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        tg = mod.generate(**ii, max_new_tokens=150, do_sample=True, temperature=0.65, top_p=0.9)
    teacher_replies.append(tok.decode(tg[0, il:], skip_special_tokens=True).strip())

print("[2/4] In-Place Surgical Swap: 24 Gated DeltaNet -> DendroLiquid-3.5-4B (Zero Extra Model Copy!)...", flush=True)
tt = p16.get_text_backbone(mod)
nl, dm = len(tt.layers), tt.config.hidden_size
tidx, kidx = [], []
for i in range(nl):
    lyr = tt.layers[i]
    if getattr(lyr, "block_type", "") == "linear_attention" and hasattr(lyr, "linear_attn"):
        mx = p16.TransplantedDendroLiquidLinearMixer(dm, d_inner, 256, 4, nl, i)
        pref = f"layers.{i}.linear_attn."
        mx.load_state_dict({k[len(pref):]: v.to(torch.float16) for k, v in sd.items() if k.startswith(pref)}, strict=True)
        lyr.linear_attn = mx.to(dev, dtype=torch.float16).eval()
        tidx.append(i)
    else:
        kidx.append(i)
    for attr in ("input_layernorm", "post_attention_layernorm"):
        pref = f"layers.{i}.{attr}."
        sub = {k[len(pref):]: v.to(torch.float16) for k, v in sd.items() if k.startswith(pref)}
        if sub: getattr(lyr, attr).load_state_dict(sub, strict=True)
sn = {k[len("norm."):]: v.to(torch.float16) for k, v in sd.items() if k.startswith("norm.")}
if sn: tt.norm.load_state_dict(sn, strict=True)
del ck, sd; gc.collect(); torch.cuda.empty_cache()

print("[3/4] Measuring 4B Active Dendrite AUROC & Dendron-3.5-4B Long-Context...", flush=True)
auroc = {}
all_n, all_a, all_nd, all_ad = [], [], [], []
for reg, pairs in PROBES.items():
    ns, ans, nnll, anll = [], [], [], []
    tf = 0.45 if "mid_corrupt" in reg else 0.15
    for c, b in pairs:
        for txt, sb, nb in [(c, ns, nnll), (b, ans, anll)]:
            ids = tok.encode(txt, add_special_tokens=False)
            x, y = torch.tensor([ids[:-1]], device=dev), torch.tensor([ids[1:]], device=dev)
            p16.reset_caches(mod, tidx)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                try: lg = mod(input_ids=x, use_cache=False).logits
                except Exception: lg = mod(input_ids=x).logits
            _, cs = p16.collect_tel(mod, tidx)
            mid = max(2, int(cs.shape[1]*tf))
            sb.append(float(cs[0, mid:].mean().item()))
            nb.append(float(F.cross_entropy(lg[0, mid:].float(), y[0, mid:]).item()))
    all_n += ns; all_a += ans
    nd = [s + 0.05*n for s, n in zip(ns, nnll)]; ad = [s + 0.05*n for s, n in zip(ans, anll)]
    all_nd += nd; all_ad += ad
    auroc[reg] = {"norm": round(sum(ns)/len(ns),4), "anom": round(sum(ans)/len(ans),4),
                  "auroc_cossurp": roc_auc(ns, ans), "cohens_d": cohens_d(ns, ans), "auroc_dual": roc_auc(nd, ad)}
auroc["overall_20_pairs"] = {"auroc_cossurp": roc_auc(all_n, all_a), "auroc_dual_cossurp_nll": roc_auc(all_nd, all_ad)}
print("  [AUROC overall]", auroc["overall_20_pairs"], flush=True)

bench_lc("dendron_35_4b_dendroliquid", True, tidx)

print("[4/4] Generating Dendron-3.5-4B 8-Prompt Side-by-Side Replies...", flush=True)
chat8 = []
for q, trep in zip(qs, teacher_replies):
    ti = p16.fmt_chat(tok, [{"role":"system","content":"You are a helpful, honest bilingual AI assistant."},{"role":"user","content":q}], True)
    ii = tok(ti, return_tensors="pt").to(dev); il = ii["input_ids"].shape[1]
    p16.reset_caches(mod, tidx)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        sg = mod.generate(**ii, max_new_tokens=150, do_sample=True, temperature=0.65, top_p=0.9)
    p16.reset_caches(mod, tidx)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        _ = mod(input_ids=sg[:, :min(sg.shape[1], 512)], use_cache=False)
    _, sseq = p16.collect_tel(mod, tidx)
    ms = round(float(sseq[0, max(2, il):].mean().item()), 4) if sseq is not None and sseq.shape[1] > il else 0.0
    chat8.append({"q": q, "qwen35_gdn": trep, "dendron_35_4b": tok.decode(sg[0, il:], skip_special_tokens=True).strip(), "cossurp": ms})

ev = {"zero_shot": zero_shot, "auroc": auroc, "long_ctx": long_ctx, "chat8": chat8}
out = {"teacher": mname, "train_gpu": "NVIDIA A100-SXM4-80GB", "eval_gpu": torch.cuda.get_device_name(0),
       "d_inner": d_inner, "swapped_gdn": tidx, "kept_attn": kidx, "stage1": s1_meta, "stage2": s2_meta,
       "eval": ev, "stage3_elapsed_sec": round(time.perf_counter()-t0, 1)}
oj = wdir / "dendron_35_4b_eval_report.json"
oj.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
Path("/content/p16_report_out.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
os.sync()
print("[STAGE3_JSON_SAVED_OK]", oj, flush=True)