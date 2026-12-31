import datetime, gc, json, math, os, random, re, shutil, subprocess, sys, time
from collections import defaultdict
from pathlib import Path
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

try:
    from transformers import AutoConfig, Qwen4MoeForCausalLM
    _ = AutoConfig.from_pretrained("Qwen/Qwen4-35B-A3B")
except Exception as e:
    print(f"[Qwen4 Upgrade] {type(e).__name__}: {e} -> installing latest transformers...", flush=True)
    if os.environ.get("_Q4_UP") != "1":
        subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers"])
        if subprocess.call([sys.executable, "-c", "from transformers import Qwen4MoeForCausalLM"]) != 0:
            subprocess.call([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/huggingface/transformers.git"])
        env = dict(os.environ); env["_Q4_UP"] = "1"
        os.execve(sys.executable, [sys.executable, "-u", __file__], env)

import torch, torch.nn as nn, torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM

sys.path.insert(0, "/content")
import p17_task3_qwen4_35b_a3b as q4


class CPUInt8ShardedEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, num_shards=128):
        super().__init__()
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim
        self.rows_per_shard = num_embeddings // num_shards
        self.register_buffer("weight", torch.zeros(1, dtype=torch.bfloat16, device="cpu"), persistent=False)
        self.weight_i8 = torch.empty((num_embeddings, embedding_dim), dtype=torch.int8, device="cpu")
        self.scale_fp16 = torch.empty((num_embeddings,), dtype=torch.float16, device="cpu")

    @torch.no_grad()
    def load_shard(self, shard_idx, w_bf16):
        s = shard_idx * self.rows_per_shard; e = s + self.rows_per_shard
        wf = w_bf16.float()
        sc = (wf.abs().amax(dim=-1) / 127.0).clamp_min(1e-8)
        self.weight_i8[s:e].copy_((wf / sc.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8))
        self.scale_fp16[s:e].copy_(sc.to(torch.float16))

    def forward(self, input_ids):
        flat = input_ids.reshape(-1).long()
        rows = self.weight_i8.index_select(0, flat).to(torch.bfloat16)
        scs = self.scale_fp16.index_select(0, flat).to(torch.bfloat16).unsqueeze(-1)
        return (rows * scs).view(*input_ids.shape, self.embedding_dim)


class GPUQuantizedQwen4Experts(nn.Module):
    NF4_VALUES = (-1.0, -0.6961928, -0.52507305, -0.3949175, -0.28444138, -0.18477343, -0.09105004, 0.0,
                  0.0795803, 0.1609302, 0.2461123, 0.33791524, 0.44070983, 0.562617, 0.72295684, 1.0)

    def __init__(self, num_experts, hidden_dim, intermediate_dim, act_fn, dev):
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim, self.act_fn = num_experts, hidden_dim, intermediate_dim, act_fn
        lut = torch.tensor(self.NF4_VALUES, dtype=torch.float32, device=dev)
        self.register_buffer("nf4_lut", lut.to(torch.bfloat16), persistent=False)
        self.register_buffer("nf4_mids", 0.5 * (lut[:-1] + lut[1:]), persistent=False)
        gu_out, gu_in = 2 * intermediate_dim, hidden_dim
        dn_out, dn_in = hidden_dim, intermediate_dim
        self.register_buffer("gu_q", torch.empty((num_experts, gu_out, gu_in // 2), dtype=torch.uint8, device=dev))
        self.register_buffer("gu_s", torch.empty((num_experts, gu_out, gu_in // 32), dtype=torch.bfloat16, device=dev))
        self.register_buffer("dn_q", torch.empty((num_experts, dn_out, dn_in // 2), dtype=torch.uint8, device=dev))
        self.register_buffer("dn_s", torch.empty((num_experts, dn_out, dn_in // 32), dtype=torch.bfloat16, device=dev))

    @torch.no_grad()
    def quantize_tensor(self, which, w_cpu):
        dev = self.gu_q.device; E, O, I = w_cpu.shape
        qb, sb = (self.gu_q, self.gu_s) if which == "gate_up_proj" else (self.dn_q, self.dn_s)
        for s in range(0, E, 64):
            e = min(E, s + 64)
            wg = w_cpu[s:e].to(device=dev, dtype=torch.float32).view(e - s, O, I // 32, 32)
            sc = wg.abs().amax(dim=-1).clamp_min(1e-8)
            qi = torch.bucketize((wg / sc.unsqueeze(-1)).clamp(-1.0, 1.0), self.nf4_mids).to(torch.uint8).view(e - s, O, I)
            qb[s:e].copy_(qi[..., 0::2] | (qi[..., 1::2] << 4))
            sb[s:e].copy_(sc.to(torch.bfloat16))
            del wg

    def _deq(self, qa, sa, idx, dt):
        q, sc = qa[idx], sa[idx].to(dt)
        O, hI = q.shape; lut = self.nf4_lut.to(dt)
        u = torch.stack([lut[(q & 0x0F).long()], lut[(q >> 4).long()]], dim=-1).view(O, (hI * 2) // 32, 32)
        return (u * sc.unsqueeze(-1)).view(O, hI * 2)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        with torch.no_grad():
            em = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hits = torch.greater(em.sum(dim=(-1, -2)), 0).nonzero()
        dt = hidden_states.dtype
        for eh in hits:
            ei = eh[0]
            if ei == self.num_experts:
                continue
            pos, ti = torch.where(em[ei])
            cur = hidden_states[ti]
            g, u = F.linear(cur, self._deq(self.gu_q, self.gu_s, ei, dt)).chunk(2, dim=-1)
            cur = F.linear(self.act_fn(g) * u, self._deq(self.dn_q, self.dn_s, ei, dt)) * top_k_weights[ti, pos, None]
            out.index_add_(0, ti, cur.to(dt))
        return out


def load_streaming(mname, dev):
    fcfg = AutoConfig.from_pretrained(mname)
    tcfg = getattr(fcfg, "text_config", fcfg); tcfg.tie_word_embeddings = False
    with torch.device("meta"):
        teacher = Qwen4MoeForCausalLM(tcfg)
    teacher.model.rotary_emb = type(teacher.model.rotary_emb)(config=tcfg).to(dev)
    ples, qexps = {}, {}
    for i, lyr in enumerate(teacher.model.layers):
        oe = lyr.mlp.experts
        qe = GPUQuantizedQwen4Experts(oe.num_experts, oe.hidden_dim, oe.intermediate_dim, oe.act_fn, dev)
        lyr.mlp.experts = qe; qexps[i] = qe
        if getattr(lyr, "ple", None) is not None:
            pg = lyr.ple.ple_embedding
            pg.ngram_heads_vocab_sizes = nn.Buffer(torch.tensor(pg.head_vocab_sizes, dtype=torch.long, device=dev))
            pg.ngram_heads_offsets = nn.Buffer(torch.tensor(pg.head_offsets, dtype=torch.long, device=dev))
            cp = CPUInt8ShardedEmbedding(pg.ngram_embedding.num_embeddings, pg.ngram_embedding.embedding_dim, getattr(tcfg, "split_ngram_parts", 128))
            pg.ngram_embedding = cp; ples[i] = cp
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
        ts = time.perf_counter(); sp = hf_hub_download(repo_id=mname, filename=sf)
        with safe_open(sp, framework="pt", device="cpu") as f:
            for rk in smap[sf]:
                k = rk.replace("model.language_model.", "model.", 1)
                mp = ple_re.match(k)
                if mp:
                    ples[int(mp.group(1))].load_shard(int(mp.group(2)), f.get_tensor(rk)); continue
                me = exp_re.match(k)
                if me:
                    qexps[int(me.group(1))].quantize_tensor(me.group(2), f.get_tensor(rk)); continue
                if k in ptgts:
                    mod, an, isp = ptgts.pop(k); ten = f.get_tensor(rk)
                    if ten.is_floating_point() and an != "A_log":
                        ten = ten.to(torch.bfloat16)
                    tg = ten.to(dev)
                    if isp:
                        setattr(mod, an, nn.Parameter(tg, requires_grad=False))
                    else:
                        mod.register_buffer(an, tg)
        if shutil.disk_usage("/").free / (1024**3) < 65.0:
            try:
                os.unlink(os.path.realpath(sp))
            except Exception:
                pass
        gc.collect()
        if si == 1 or si % 4 == 0 or si == len(sfiles):
            print(f"  [Streamed Shard {si:2d}/{len(sfiles)}] {sf} ({time.perf_counter()-ts:.1f}s) | GPU VRAM={torch.cuda.memory_allocated(dev)/(1024**3):.2f}GiB", flush=True)
    assert not ptgts, f"Remaining meta: {list(ptgts.keys())[:10]}"
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    torch.cuda.empty_cache()
    return teacher
