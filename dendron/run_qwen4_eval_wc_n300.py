import datetime, gc, json, math, os, random, re, subprocess, sys, time
from pathlib import Path
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch, torch.nn as nn, torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

sys.path.insert(0, "/content")
import p17_task3_qwen4_35b_a3b as q4
from run_qwen4_40g_stream import load_streaming


def fmt_clean(tok, msgs, add_gen=False):
    s = q4.fmt_chat(tok, msgs, add_gen=add_gen)
    if add_gen and s.rstrip().endswith("<think>"):
        s = s.rstrip() + "\n\n</think>\n\n"
    return s


@torch.no_grad()
def eval_benchmark_batched(teacher, stu, tidx, tok, items, dev, batch_seqs=16):
    flat_reqs = []
    for item_i, (pr, opts, gold) in enumerate(items):
        pi = tok.encode(pr, add_special_tokens=False)
        for opt_i, ch in enumerate(opts):
            fi = tok.encode(pr + ch, add_special_tokens=False)
            cs = len(pi)
            if len(fi) <= cs:
                ci = tok.encode(ch, add_special_tokens=False)
                fi = pi + (ci if ci else [tok.eos_token_id or 248044])
            if len(fi) > 768:
                tr = len(fi) - 768; fi = fi[tr:]; cs = max(1, cs - tr)
            flat_reqs.append((item_i, opt_i, fi, max(0, cs - 1), max(len(ch.strip()), 1)))

    t_scores = [[0.0] * len(items[i][1]) for i in range(len(items))]
    s_scores = [[0.0] * len(items[i][1]) for i in range(len(items))]
    tt = q4.get_text_backbone(teacher)
    st = q4.get_text_backbone(stu)

    for b0 in range(0, len(flat_reqs), batch_seqs):
        chunk = flat_reqs[b0 : b0 + batch_seqs]
        max_l = max(len(r[2]) - 1 for r in chunk)
        B = len(chunk)
        x = torch.full((B, max_l), 15, dtype=torch.long, device=dev)
        y = torch.full((B, max_l), 15, dtype=torch.long, device=dev)
        for bi, (_, _, fi, _, _) in enumerate(chunk):
            L = len(fi) - 1
            x[bi, :L] = torch.tensor(fi[:-1], dtype=torch.long, device=dev)
            y[bi, :L] = torch.tensor(fi[1:], dtype=torch.long, device=dev)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            th = tt(input_ids=x, use_cache=False).last_hidden_state
            q4.reset_caches(stu, tidx)
            sh = st(input_ids=x, use_cache=False).last_hidden_state
            for bi, (item_i, opt_i, fi, sp, norm_c) in enumerate(chunk):
                L = len(fi) - 1
                tlp = F.log_softmax(teacher.lm_head(th[bi, sp:L]).float(), dim=-1)
                slp = F.log_softmax(stu.lm_head(sh[bi, sp:L]).float(), dim=-1)
                tgt = y[bi, sp:L].unsqueeze(-1)
                t_scores[item_i][opt_i] = float(tlp.gather(-1, tgt).sum().item()) / norm_c
                s_scores[item_i][opt_i] = float(slp.gather(-1, tgt).sum().item()) / norm_c

    def summarize(n_lim):
        tc = sc = b10 = b01 = 0
        for i in range(min(n_lim, len(items))):
            g = items[i][2]
            tok_t = max(range(len(t_scores[i])), key=lambda k: t_scores[i][k]) == g
            tok_s = max(range(len(s_scores[i])), key=lambda k: s_scores[i][k]) == g
            tc += int(tok_t); sc += int(tok_s)
            if tok_t and not tok_s:
                b10 += 1
            elif tok_s and not tok_t:
                b01 += 1
        n = min(n_lim, len(items))
        ta, sa = tc / max(n, 1), sc / max(n, 1)
        return {
            "n": n,
            "qwen4_35b_a3b_acc": round(ta, 4),
            "dendron_4_35b_a3b_acc": round(sa, 4),
            "retention_pct": round(100.0 * sa / max(ta, 1e-6), 2),
            "mcnemar_teacher_only": b10,
            "mcnemar_dendron_only": b01,
        }

    return summarize(100), summarize(len(items))
