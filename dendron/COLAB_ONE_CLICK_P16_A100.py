# ==============================================================================
# ONE-CLICK COLAB A100 LAUNCHER: Phase P16 (`Qwen3.5-4B` -> `Dendron-3.5-4B`)
# - Auto-mounts Google Drive (if not yet mounted)
# - Auto-adapts batch/width to A100-80GB vs A100-40GB (zero OOM!)
# - Runs Full 3-Stage Showdown: Stage 1 (1,000 steps) + Stage 2 (2,000 steps
#   with EN/ZH Edu + Chat + GSM8K Math + Python Code) + Stage 3 Head-to-Head Eval
# - Calls `drive.flush_and_unmount()` + `runtime.unassign()` upon verified save
#   to auto-disconnect A100 and stop CU billing immediately when finished!
# ==============================================================================
import os, shutil, subprocess, sys, time
from pathlib import Path
from google.colab import drive, runtime

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

if not os.path.exists("/content/drive/MyDrive/DendroLiquid_Lab"):
    drive.mount("/content/drive")

lab_dir = Path("/content/drive/MyDrive/DendroLiquid_Lab")
assert lab_dir.exists(), "Google Drive DendroLiquid_Lab not found!"

# 1. Restore verified Triton kernels & eval probes from Drive
shutil.copy2(lab_dir / "code_turbo" / "triton_cfc_kernels_v2.py", "/content/triton_cfc_kernels_v2.py")
shutil.copy2(lab_dir / "code_p15" / "eval_400m_full.py", "/content/eval_400m_full.py")
shutil.copy2(lab_dir / "code_turbo" / "dendroliquid_v2_model.py", "/content/dendroliquid_v2_model.py")

# 2. Install fast streaming & Triton Gated-DeltaNet teacher acceleration
print("[Setup] Installing datasets, pinned tokenizers, and flash-linear-attention...", flush=True)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "datasets", "tokenizers>=0.23.1,<0.24.0"])
subprocess.call([sys.executable, "-m", "pip", "install", "-q", "flash-linear-attention"])

# 3. Write Phase P16 Qwen3.5-4B -> Dendron-3.5-4B Full Showdown Script
P16_CODE = r'''import copy, gc, json, math, random, sys, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/content")
from triton_cfc_kernels_v2 import fused_triton_apical_coincidence, fused_triton_cfc_scan
from eval_400m_full import PROBES, roc_auc, cohens_d

class TransplantedDendroLiquidLinearMixer(nn.Module):
    def __init__(self, d_model=2560, d_inner=1792, d_apical=256, conv_k=4, n_layers=32, layer_idx=0):
        super().__init__()
        self.d_model, self.d_inner, self.conv_k, self.layer_idx = d_model, d_inner, conv_k, layer_idx
        self.in_proj = nn.Linear(d_model, 4 * d_inner, bias=False)
        self.tau_bias = nn.Parameter(torch.zeros(d_inner))
        self.dt_bias = nn.Parameter(torch.zeros(d_inner))
        self.conv1d = nn.Conv1d(d_inner, d_inner, kernel_size=conv_k, groups=d_inner, padding=conv_k - 1)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        taus = torch.logspace(0.0, math.log10(1024.0), steps=d_inner)
        self.register_buffer("lambda_base", (1.0 / taus).float())
        self.apical_down = nn.Linear(d_model, d_apical, bias=False)
        self.apical_up = nn.Linear(d_apical, d_model, bias=False)
        self.err_gate = nn.Parameter(torch.tensor(0.05))
        self.last_pred_loss = None
        self.last_cos_surp = None
        self._cache_owner_id = None
        self._scache = None
        res_std = 0.02 / math.sqrt(2.0 * max(n_layers, 1))
        nn.init.normal_(self.in_proj.weight, 0.0, 0.02)
        nn.init.normal_(self.out_proj.weight, 0.0, res_std)
        nn.init.normal_(self.apical_down.weight, 0.0, 0.02)
        nn.init.normal_(self.apical_up.weight, 0.0, 0.01)

    def reset_cache(self):
        self._cache_owner_id = None
        self._scache = None

    def _eager_scan(self, v_conv, gate_raw, tau_raw, dt_raw, h_init):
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

    def forward_core(self, x, scache=None):
        B, T, D = x.shape
        wd = self.in_proj.weight.dtype
        xi = x if x.dtype == wd else x.to(wd)
        vr, gr, tr, dr = self.in_proj(xi).chunk(4, dim=-1)
        if scache is None:
            vc = self.conv1d(vr.transpose(1, 2))[..., :T].transpose(1, 2)
            yg = fused_triton_cfc_scan(vc, gr, tr, dr, self.lambda_base, self.tau_bias, self.dt_bias)
            vb = self.out_proj(yg)
            xp = F.pad(xi[:, :-1, :], (0, 0, 1, 0))
            va = self.apical_up(F.silu(self.apical_down(xp)))
            yo, cs, pl = fused_triton_apical_coincidence(vb, va, self.err_gate)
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
            scache["conv_buf"] = vcat[..., -(self.conv_k - 1):].clone()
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

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if attention_mask is not None and attention_mask.ndim == 2 and hidden_states.shape[1] > 1:
            m = attention_mask[:, -hidden_states.shape[1]:].unsqueeze(-1).to(hidden_states.dtype)
            hidden_states = hidden_states * m
        pkv = cache if cache is not None else kwargs.get("cache_params", kwargs.get("past_key_values", None))
        ac = None
        if pkv is not None and not self.training:
            oid = id(pkv)
            if self._cache_owner_id != oid or (hidden_states.shape[1] > 1 and (self._scache is None or "conv_buf" not in self._scache)):
                self._cache_owner_id = oid
                self._scache = {}
            ac = self._scache
        else:
            self._cache_owner_id = None
            self._scache = None
        yo, cs, pl = self.forward_core(hidden_states, scache=ac)
        self.last_pred_loss, self.last_cos_surp = pl, cs
        return yo

def get_text_backbone(m):
    return m.model.language_model if (hasattr(m, "model") and hasattr(m.model, "language_model")) else m.model

def build_student(teacher, dev, d_inner=1792, d_apical=256):
    tt = get_text_backbone(teacher)
    is_vlm = hasattr(teacher, "model") and hasattr(teacher.model, "language_model")
    stu = copy.copy(teacher); stu._modules = dict(teacher._modules)
    stu.model = copy.copy(teacher.model); stu.model._modules = dict(teacher.model._modules)
    if is_vlm:
        st = copy.copy(tt); st._modules = dict(tt._modules); stu.model.language_model = st
    else:
        st = stu.model
    st.norm = copy.deepcopy(tt.norm).float().to(dev)
    nl, dm = len(tt.layers), tt.config.hidden_size
    new_l, tidx, kidx = nn.ModuleList(), [], []
    for i in range(nl):
        tl = tt.layers[i]
        sl = copy.copy(tl); sl._modules = dict(tl._modules)
        sl.input_layernorm = copy.deepcopy(tl.input_layernorm).float().to(dev)
        sl.post_attention_layernorm = copy.deepcopy(tl.post_attention_layernorm).float().to(dev)
        if getattr(tl, "block_type", "") == "linear_attention" and hasattr(tl, "linear_attn"):
            sl.linear_attn = TransplantedDendroLiquidLinearMixer(dm, d_inner, d_apical, 4, nl, i).to(dev, dtype=torch.float32)
            tidx.append(i)
        else:
            kidx.append(i)
        new_l.append(sl)
    st.layers = new_l
    for p in teacher.parameters(): p.requires_grad_(False)
    teacher.eval()
    for i in tidx:
        for p in st.layers[i].linear_attn.parameters(): p.requires_grad_(True)
    for i in range(nl):
        for p in st.layers[i].input_layernorm.parameters(): p.requires_grad_(True)
        for p in st.layers[i].post_attention_layernorm.parameters(): p.requires_grad_(True)
    for p in st.norm.parameters(): p.requires_grad_(True)
    nt = sum(p.numel() for p in stu.parameters() if p.requires_grad)
    print(f"[Dendron-3.5-4B Built] Swapped {len(tidx)}/{nl} Gated DeltaNet -> DendroLiquid (d_inner={d_inner}) | Kept Full-Attn={kidx} | Trainable={nt:,}", flush=True)
    return stu, tidx, kidx

def reset_caches(stu, tidx):
    st = get_text_backbone(stu)
    for i in tidx: st.layers[i].linear_attn.reset_cache()

def collect_tel(stu, tidx):
    st = get_text_backbone(stu)
    pls = [st.layers[i].linear_attn.last_pred_loss for i in tidx if st.layers[i].linear_attn.last_pred_loss is not None]
    css = [st.layers[i].linear_attn.last_cos_surp for i in tidx if st.layers[i].linear_attn.last_cos_surp is not None]
    return (sum(pls)/max(len(pls),1) if pls else torch.tensor(0.0)), (sum(css)/len(css) if css else None)

def save_delta(path, stu, tidx, meta):
    st = get_text_backbone(stu); sd = {}
    for i in tidx:
        for k, v in st.layers[i].linear_attn.state_dict().items(): sd[f"layers.{i}.linear_attn.{k}"] = v.detach().to(torch.bfloat16).cpu()
    for i in range(len(st.layers)):
        for k, v in st.layers[i].input_layernorm.state_dict().items(): sd[f"layers.{i}.input_layernorm.{k}"] = v.detach().to(torch.bfloat16).cpu()
        for k, v in st.layers[i].post_attention_layernorm.state_dict().items(): sd[f"layers.{i}.post_attention_layernorm.{k}"] = v.detach().to(torch.bfloat16).cpu()
    for k, v in st.norm.state_dict().items(): sd[f"norm.{k}"] = v.detach().to(torch.bfloat16).cpu()
    tmp = path.with_suffix(".tmp")
    torch.save({"transplanted_sd": sd, "tidx": tidx, "meta": meta}, tmp); tmp.replace(path)
    print(f"[Saved Delta] {path.name} ({path.stat().st_size/1048576:.1f} MB)", flush=True)

def load_delta(path, stu, tidx):
    st = get_text_backbone(stu); ck = torch.load(path, map_location="cpu", weights_only=False); sd = ck["transplanted_sd"]
    for i in tidx:
        p = f"layers.{i}.linear_attn."
        st.layers[i].linear_attn.load_state_dict({k[len(p):]: v for k, v in sd.items() if k.startswith(p)}, strict=True)
    for i in range(len(st.layers)):
        for attr in ("input_layernorm", "post_attention_layernorm"):
            p = f"layers.{i}.{attr}."; sub = {k[len(p):]: v for k, v in sd.items() if k.startswith(p)}
            if sub: getattr(st.layers[i], attr).load_state_dict(sub, strict=True)
    sn = {k[len("norm."):]: v for k, v in sd.items() if k.startswith("norm.")}
    if sn: st.norm.load_state_dict(sn, strict=True)
    return ck.get("meta", {})

def fmt_chat(tok, msgs, add_gen=False):
    try: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen, enable_thinking=False)
    except TypeError: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen)

def make_rich_stream(tok, seq_len=1024, seed=20261230):
    from datasets import load_dataset
    def gen_en():
        for r in load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True).shuffle(seed=seed, buffer_size=512):
            t = r.get("text", "")
            if len(t) > 120: yield t
    def gen_zh():
        for repo, cfg in [("opencsg/Fineweb-Edu-Chinese-V2.1", None), ("HuggingFaceFW/fineweb-2", "cmn_Hani")]:
            try:
                ds = load_dataset(repo, cfg, split="train", streaming=True) if cfg else load_dataset(repo, split="train", streaming=True)
                for r in ds.shuffle(seed=seed+17, buffer_size=512):
                    t = r.get("text", "")
                    if len(t) > 80: yield t
                return
            except Exception as e:
                print(f"[ZH fallback {repo}]: {str(e)[:80]}", flush=True)
    def gen_chat():
        try:
            for r in load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True).shuffle(seed=seed+31, buffer_size=256):
                ms = r.get("messages", [])
                if len(ms) >= 2: yield fmt_chat(tok, ms[:4], False)
        except Exception:
            for t in gen_en(): yield t
    def gen_mc():
        srcs = []
        try:
            for r in load_dataset("openai/gsm8k", "main", split="train"):
                srcs.append(fmt_chat(tok, [{"role":"user","content":r["question"]},{"role":"assistant","content":r["answer"]}]))
        except Exception: pass
        try:
            c = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
            for i in range(min(4000, len(c))):
                r = c[i]; q = r["instruction"] + (("\n"+r["input"]) if r.get("input") else "")
                srcs.append(fmt_chat(tok, [{"role":"user","content":q},{"role":"assistant","content":r["output"]}]))
        except Exception: pass
        zh_m = [
            ("有24本书，借走6本，剩下的平均分给3个同学，每人几本？", "第一步：先算借走后剩下的数量，24 - 6 = 18 本。\n第二步：把 18 本平均分给 3 个同学，18 ÷ 3 = 6 本。\n答：每人分到 6 本。"),
            ("商店里有40个橘子，上午卖出12个，下午卖出剩下的一半，还剩多少个？", "第一步：上午卖完剩下 40 - 12 = 28 个。\n第二步：下午卖出剩下的一半，即 28 ÷ 2 = 14 个。\n第三步：最终还剩 28 - 14 = 14 个。"),
            ("一根绳子长36米，剪去9米后，把剩余部分平均剪成3段，每段长多少米？", "第一步：剪去 9 米后剩 36 - 9 = 27 米。\n第二步：平均剪成 3 段，27 ÷ 3 = 9 米。\n答：每段长 9 米。"),
            ("一列高铁每小时运行300公里，运行2.5小时一共走多少公里？", "路程 = 速度 × 时间 = 300 × 2.5 = 750 公里。\n答：一共走 750 公里。"),
        ]
        for q, a in zh_m * 30:
            srcs.append(fmt_chat(tok, [{"role":"user","content":q},{"role":"assistant","content":a}]))
        rm = random.Random(seed+77)
        while True: yield rm.choice(srcs) if srcs else "def f(x): return x + 1"

    ien, izh, ich, imc = gen_en(), gen_zh(), gen_chat(), gen_mc()
    eos = tok.eos_token_id or 151645
    buf, rng = [], random.Random(seed)
    while True:
        while len(buf) < seq_len + 1:
            r = rng.random()
            try: txt = next(ien) if r < 0.32 else (next(izh) if r < 0.64 else (next(ich) if r < 0.84 else next(imc)))
            except StopIteration: ien, izh, ich, imc = gen_en(), gen_zh(), gen_chat(), gen_mc(); continue
            ids = tok.encode(txt, add_special_tokens=False)
            if ids: buf.extend(ids[:seq_len*2]); buf.append(eos)
        ch = buf[:seq_len+1]; buf = buf[seq_len+1:]
        yield ch

def next_batch(it, bs, dev):
    t = torch.tensor([next(it) for _ in range(bs)], dtype=torch.long)
    return t[:, :-1].to(dev, non_blocking=True), t[:, 1:].to(dev, non_blocking=True)

def stage1(teacher, stu, tidx, it, wdir, dev, steps=1000, bs=8, max_lr=1.5e-3):
    print(f"\n=== [P16 STAGE 1: PARALLEL 24-LAYER GATED-DELTANET -> DENDROLIQUID ({steps} steps, bs={bs})] ===", flush=True)
    tt, st = get_text_backbone(teacher), get_text_backbone(stu)
    mps = [p for i in tidx for p in st.layers[i].linear_attn.parameters()]
    opt = torch.optim.AdamW([{"params": [p for p in mps if p.ndim>=2], "weight_decay": 0.05},
                             {"params": [p for p in mps if p.ndim<2], "weight_decay": 0.0}], lr=max_lr, betas=(0.9,0.95), fused=True)
    cin, cout, hooks = {}, {}, []
    def mk(i):
        def fn(_m, args, kw, o):
            cin[i] = (kw["hidden_states"] if "hidden_states" in kw else args[0]).detach()
            cout[i] = (o[0] if isinstance(o, tuple) else o).detach()
        return fn
    for i in tidx: hooks.append(tt.layers[i].linear_attn.register_forward_hook(mk(i), with_kwargs=True))
    t0, ts, wu, last = time.perf_counter(), time.time(), max(20, int(0.05*steps)), {}
    try:
        for s in range(1, steps + 1):
            lr = max_lr*(s/wu) if s <= wu else max_lr*(0.08 + 0.46*(1.0 + math.cos(math.pi*(s-wu)/max(steps-wu,1))))
            for pg in opt.param_groups: pg["lr"] = lr
            x, _ = next_batch(it, bs, dev)
            cin.clear(); cout.clear()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = tt(input_ids=x, use_cache=False)
            opt.zero_grad(set_to_none=True)
            ma = ca = pa = 0.0; nt = float(len(tidx))
            for i in tidx:
                mx = st.layers[i].linear_attn; mx.train()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ys, _, pl = mx.forward_core(cin[i], None)
                    ml = F.mse_loss(ys.float(), cout[i].float())
                    cs = F.cosine_similarity(ys.float(), cout[i].float(), dim=-1).mean()
                    ((ml + 0.5*(1.0 - cs) + 0.02*pl) / nt).backward()
                ma += float(ml.item())/nt; ca += float(cs.item())/nt; pa += float(pl.item())/nt
            gn = float(torch.nn.utils.clip_grad_norm_(mps, 1.0).item())
            opt.step()
            if s == 1 or s % 50 == 0 or s == steps:
                el = time.perf_counter() - t0
                last = {"step": s, "mse": round(ma,4), "cos_sim": round(ca,4), "cospred": round(pa,4), "gnorm": round(gn,2), "el": round(el,1)}
                print(f"  [S1 {s:4d}/{steps}] MSE={ma:.4f} | CosSim={ca:.4f} | CosPred={pa:.4f} | GN={gn:.2f} | LR={lr:.2e} | {el:.0f}s", flush=True)
            if time.time() - ts >= 900.0 or s == steps:
                save_delta(wdir/"dendron_35_4b_stage1_latest.pt", stu, tidx, {"stage": 1, **last}); ts = time.time()
    finally:
        for h in hooks: h.remove()
        cin.clear(); cout.clear(); del opt; gc.collect(); torch.cuda.empty_cache()
    return last

def chunked_kl_ce(sl, tl, y, temp=2.0, ct=128):
    B, T, V = sl.shape
    kl = torch.tensor(0.0, device=sl.device); ce = torch.tensor(0.0, device=sl.device)
    for s in range(0, T, ct):
        e = min(T, s+ct)
        sf, tf = sl[:, s:e, :].float(), tl[:, s:e, :].float()
        ce = ce + F.cross_entropy(sf.reshape(-1, V), y[:, s:e].reshape(-1), reduction="sum")
        kl = kl + F.kl_div(F.log_softmax(sf/temp, dim=-1), F.softmax(tf/temp, dim=-1), reduction="sum")*(temp*temp)
    n = float(B*T)
    return kl/n, ce/n

def stage2(teacher, stu, tidx, it, wdir, dev, steps=2000, mb=2, ga=8, max_lr=2.5e-4):
    print(f"\n=== [P16 STAGE 2: END-TO-END KL + CE + MATH/CODE + ACTIVE DENDRITE ({steps} steps, mb={mb}, ga={ga})] ===", flush=True)
    tps = [p for p in stu.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": [p for p in tps if p.ndim>=2], "weight_decay": 0.02},
                             {"params": [p for p in tps if p.ndim<2], "weight_decay": 0.0}], lr=max_lr, betas=(0.9,0.95), fused=True)
    st = get_text_backbone(stu)
    if hasattr(stu, "enable_input_require_grads"): stu.enable_input_require_grads()
    if hasattr(st, "gradient_checkpointing_enable"):
        try: st.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError: st.gradient_checkpointing_enable()
    t0, ts, wu, last, iga = time.perf_counter(), time.time(), max(40, int(0.05*steps)), {}, 1.0/ga
    for s in range(1, steps + 1):
        lr = max_lr*(s/wu) if s <= wu else max_lr*(0.08 + 0.46*(1.0 + math.cos(math.pi*(s-wu)/max(steps-wu,1))))
        for pg in opt.param_groups: pg["lr"] = lr
        stu.train(); reset_caches(stu, tidx); opt.zero_grad(set_to_none=True)
        kla = cea = pa = 0.0
        for _ in range(ga):
            x, y = next_batch(it, mb, dev)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tl = teacher(input_ids=x, use_cache=False).logits
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sl = stu(input_ids=x, use_cache=False).logits
                ap, _ = collect_tel(stu, tidx)
                kll, cel = chunked_kl_ce(sl, tl, y, temp=2.0, ct=128)
                ((0.65*kll + 0.35*cel + 0.02*ap)*iga).backward()
            kla += float(kll.item())*iga; cea += float(cel.item())*iga; pa += float(ap.item())*iga
        gn = float(torch.nn.utils.clip_grad_norm_(tps, 1.0).item())
        opt.step()
        if s == 1 or s % 40 == 0 or s == steps:
            el = time.perf_counter() - t0
            last = {"step": s, "kl": round(kla,4), "ce": round(cea,4), "ppl": round(math.exp(min(cea,15)),2), "cospred": round(pa,4), "gnorm": round(gn,2), "el": round(el,1)}
            print(f"  [S2 {s:4d}/{steps}] KL={kla:.4f} | CE={cea:.4f} (PPL={last['ppl']:.2f}) | CosPred={pa:.4f} | GN={gn:.2f} | LR={lr:.2e} | {el:.0f}s", flush=True)
        if time.time() - ts >= 900.0 or s == steps:
            save_delta(wdir/"dendron_35_4b_transplanted_bf16.pt", stu, tidx, {"stage": 2, **last}); ts = time.time()
    if hasattr(st, "gradient_checkpointing_disable"): st.gradient_checkpointing_disable()
    del opt; gc.collect(); torch.cuda.empty_cache()
    return last

def measure_cache(cache):
    kv_b = rec_b = 0
    if cache is None: return 0, 0
    seen = set()
    def add_t(t, is_kv):
        nonlocal kv_b, rec_b
        if isinstance(t, torch.Tensor) and t.numel() > 0 and id(t) not in seen:
            seen.add(id(t)); nb = t.numel() * t.element_size()
            if is_kv: kv_b += nb
            else: rec_b += nb
    if hasattr(cache, "layers"):
        for lyr in cache.layers:
            for ak in ("keys", "values", "key_states", "value_states"): add_t(getattr(lyr, ak, None), True)
            for ar in ("conv_state", "recurrent_state", "conv_states", "recurrent_states", "ssm_state", "states"):
                o = getattr(lyr, ar, None)
                if isinstance(o, (list, tuple)):
                    for x in o: add_t(x, False)
                elif isinstance(o, dict):
                    for x in o.values(): add_t(x, False)
                else: add_t(o, False)
    return kv_b, rec_b

@torch.no_grad()
def score_mc(mod, tok, pr, ch, dev, is_d=False, tidx=None):
    pi = tok.encode(pr, add_special_tokens=False); fi = tok.encode(pr + ch, add_special_tokens=False); cs = len(pi)
    if len(fi) <= cs:
        ci = tok.encode(ch, add_special_tokens=False)
        if not ci: return -1e9
        fi = pi + ci
    if len(fi) > 1024: tr = len(fi) - 1024; fi = fi[tr:]; cs = max(1, cs - tr)
    x, y = torch.tensor([fi[:-1]], device=dev), torch.tensor([fi[1:]], device=dev)
    if is_d and tidx: reset_caches(mod, tidx)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        lp = F.log_softmax(mod(input_ids=x, use_cache=False).logits[0].float(), dim=-1)
    sp = max(0, cs - 1)
    return float(lp[sp:].gather(-1, y[0, sp:].unsqueeze(-1)).sum().item()) / max(len(ch.strip()), 1)

def stage3_eval(teacher, stu, tidx, tok, dev, n_mc=100):
    from datasets import load_dataset
    teacher.eval(); stu.eval(); st = get_text_backbone(stu)
    rep = {"zero_shot": {}, "auroc": {}, "long_ctx": {}, "chat8": []}
    print("\n=== [P16 STAGE 3: HEAD-TO-HEAD SHOWDOWN (Qwen3.5-4B GDN vs Dendron-3.5-4B)] ===", flush=True)
    for bname, fn in [
        ("arc_easy", lambda: [("Question: "+r["question"]+"\nAnswer:", [" "+t for t in r["choices"]["text"]], r["choices"]["label"].index(r["answerKey"])) for r in load_dataset("allenai/ai2_arc","ARC-Easy",split="validation").select(range(n_mc)) if r["answerKey"] in r["choices"]["label"]]),
        ("hellaswag", lambda: [(f"{r['activity_label']}: {r['ctx']}", [" "+e for e in r["endings"]], int(r["label"])) for r in load_dataset("Rowan/hellaswag",split="validation").select(range(n_mc))]),
        ("winogrande", lambda: [(r["sentence"][:r["sentence"].find("_")], [r["option1"]+r["sentence"][r["sentence"].find("_")+1:], r["option2"]+r["sentence"][r["sentence"].find("_")+1:]], int(r["answer"])-1) for r in load_dataset("allenai/winogrande","winogrande_xl",split="validation").select(range(n_mc)) if "_" in r["sentence"]]),
        ("ceval_zh_4sub", lambda: [(f"问题：{r['question']}\n答案：", [str(r["A"]),str(r["B"]),str(r["C"]),str(r["D"])], ["A","B","C","D"].index(r["answer"].strip())) for sub in ["middle_school_physics","computer_network","operating_system","middle_school_history"] for r in load_dataset("ceval/ceval-exam",sub,split="val").select(range(min(25,len(load_dataset("ceval/ceval-exam",sub,split="val")))))]),
    ]:
        try:
            items = fn(); tc = sc = 0
            for pr, opts, g in items:
                if max(range(len(opts)), key=lambda k: score_mc(teacher, tok, pr, opts[k], dev, False)) == g: tc += 1
                if max(range(len(opts)), key=lambda k: score_mc(stu, tok, pr, opts[k], dev, True, tidx)) == g: sc += 1
            ta, sa = tc/max(len(items),1), sc/max(len(items),1)
            rep["zero_shot"][bname] = {"n": len(items), "qwen35_gdn_acc": round(ta,4), "dendron_35_acc": round(sa,4), "retention_pct": round(100*sa/max(ta,1e-6),2)}
            print(f"  [{bname}] Qwen3.5(GDN)={ta:.4f} | Dendron-3.5={sa:.4f} | Retention={rep['zero_shot'][bname]['retention_pct']}%", flush=True)
        except Exception as e:
            rep["zero_shot"][bname] = {"error": str(e)[:140]}

    all_n, all_a, all_nd, all_ad = [], [], [], []
    for reg, pairs in PROBES.items():
        ns, ans, nnll, anll = [], [], [], []
        tf = 0.45 if "mid_corrupt" in reg else 0.15
        for c, b in pairs:
            for txt, sb, nb in [(c, ns, nnll), (b, ans, anll)]:
                ids = tok.encode(txt, add_special_tokens=False)
                x, y = torch.tensor([ids[:-1]], device=dev), torch.tensor([ids[1:]], device=dev)
                reset_caches(stu, tidx)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = stu(input_ids=x, use_cache=False).logits
                _, cs = collect_tel(stu, tidx)
                mid = max(2, int(cs.shape[1]*tf))
                sb.append(float(cs[0, mid:].mean().item()))
                nb.append(float(F.cross_entropy(lg[0, mid:].float(), y[0, mid:]).item()))
        all_n += ns; all_a += ans
        nd = [s + 0.05*n for s, n in zip(ns, nnll)]; ad = [s + 0.05*n for s, n in zip(ans, anll)]
        all_nd += nd; all_ad += ad
        rep["auroc"][reg] = {"norm": round(sum(ns)/len(ns),4), "anom": round(sum(ans)/len(ans),4),
                             "auroc_cossurp": roc_auc(ns, ans), "cohens_d": cohens_d(ns, ans), "auroc_dual": roc_auc(nd, ad)}
    rep["auroc"]["overall_20_pairs"] = {"auroc_cossurp": roc_auc(all_n, all_a), "auroc_dual_cossurp_nll": roc_auc(all_nd, all_ad)}

    for tag, mod, is_d in [("qwen35_4b_gated_deltanet", teacher, False), ("dendron_35_4b_dendroliquid", stu, True)]:
        rep["long_ctx"][tag] = {}
        for T in (1024, 2048, 4096, 8192):
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            ids = torch.randint(100, 30000, (1, T), device=dev)
            if is_d: reset_caches(mod, tidx)
            t0 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                try: o = mod(input_ids=ids, use_cache=True, logits_to_keep=1)
                except TypeError: o = mod(input_ids=ids, use_cache=True)
            torch.cuda.synchronize()
            pms = (time.perf_counter()-t0)*1000.0
            pkv = getattr(o, "cache", getattr(o, "past_key_values", None))
            kvb, recb = measure_cache(pkv)
            dendb = sum(v.numel()*v.element_size() for i in tidx for v in (st.layers[i].linear_attn._scache or {}).values()) if is_d else 0
            stb = dendb if is_d else recb
            nxt = o.logits[:, -1:, :].argmax(dim=-1)
            t1 = time.perf_counter()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(32):
                    so = mod(input_ids=nxt, cache=pkv, use_cache=True)
                    nxt = so.logits[:, -1:, :].argmax(dim=-1); pkv = getattr(so, "cache", getattr(so, "past_key_values", pkv))
            torch.cuda.synchronize()
            ds = time.perf_counter() - t1
            rep["long_ctx"][tag][f"T={T}"] = {"prefill_ms": round(pms,2), "decode_tok_s": round(32/max(ds,1e-6),1),
                                              "kv_8_full_attn_mb": round(kvb/1048576,3), "recurrent_24_layer_state_mb": round(stb/1048576,3),
                                              "total_cache_mb": round((kvb+stb)/1048576,3), "peak_vram_mb": round(torch.cuda.max_memory_allocated(dev)/1048576,1)}
            del o, pkv, nxt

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
        ti = fmt_chat(tok, [{"role":"system","content":"You are a helpful, honest bilingual AI assistant."},{"role":"user","content":q}], True)
        ii = tok(ti, return_tensors="pt").to(dev); il = ii["input_ids"].shape[1]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tg = teacher.generate(**ii, max_new_tokens=160, do_sample=True, temperature=0.65, top_p=0.9)
        reset_caches(stu, tidx)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sg = stu.generate(**ii, max_new_tokens=160, do_sample=True, temperature=0.65, top_p=0.9)
        reset_caches(stu, tidx)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = stu(input_ids=sg[:, :min(sg.shape[1], 512)], use_cache=False)
        _, sseq = collect_tel(stu, tidx)
        ms = round(float(sseq[0, max(2, il):].mean().item()), 4) if sseq is not None and sseq.shape[1] > il else 0.0
        rep["chat8"].append({"q": q, "qwen35_gdn": tok.decode(tg[0, il:], skip_special_tokens=True).strip(),
                             "dendron_35_4b": tok.decode(sg[0, il:], skip_special_tokens=True).strip(), "cossurp": ms})
    return rep

def main():
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
    t0 = time.perf_counter()
    wdir = Path("/content/drive/MyDrive/DendroLiquid_Lab/run_4B_qwen35_dendron"); wdir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    is_80g = vram_gb >= 70.0
    d_inner = 1792 if is_80g else 1536
    s1_bs = 8 if is_80g else 4
    s2_mb, s2_ga = (2, 8) if is_80g else (1, 16)
    mname = "Qwen/Qwen3.5-4B"
    print(f"[P16 Loading Teacher] {mname} on {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM | 80G_mode={is_80g})...", flush=True)
    tok = AutoTokenizer.from_pretrained(mname)
    try: teacher = Qwen3_5ForConditionalGeneration.from_pretrained(mname, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    except TypeError: teacher = Qwen3_5ForConditionalGeneration.from_pretrained(mname, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    if hasattr(teacher, "model") and hasattr(teacher.model, "visual"):
        teacher.model.visual.to("cpu"); torch.cuda.empty_cache()
    stu, tidx, kidx = build_student(teacher, dev, d_inner=d_inner, d_apical=256)
    it = make_rich_stream(tok, seq_len=1024)
    s1p, s2p = wdir/"dendron_35_4b_stage1_latest.pt", wdir/"dendron_35_4b_transplanted_bf16.pt"
    if s2p.exists(): m1, m2 = {"resumed": True}, load_delta(s2p, stu, tidx)
    else:
        m1 = load_delta(s1p, stu, tidx) if s1p.exists() else stage1(teacher, stu, tidx, it, wdir, dev, steps=1000, bs=s1_bs)
        m2 = stage2(teacher, stu, tidx, it, wdir, dev, steps=2000, mb=s2_mb, ga=s2_ga)
    ev = stage3_eval(teacher, stu, tidx, tok, dev, n_mc=100)
    out = {"teacher": mname, "gpu": torch.cuda.get_device_name(0), "vram_gb": round(vram_gb, 1),
           "swapped_gdn": tidx, "kept_attn": kidx, "stage1": m1, "stage2": m2, "eval": ev,
           "elapsed_sec": round(time.perf_counter()-t0, 1)}
    oj = wdir/"dendron_35_4b_eval_report.json"
    oj.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[P16 DENDRON-3.5-4B COMPLETE & SAVED] {oj} ({out['elapsed_sec']}s)", flush=True)

if __name__ == "__main__":
    main()
'''

Path("/content/p16_qwen35_dendron_4b.py").write_text(P16_CODE, encoding="utf-8")
(lab_dir / "code_p15").mkdir(parents=True, exist_ok=True)
(lab_dir / "code_p15" / "p16_qwen35_dendron_4b.py").write_text(P16_CODE, encoding="utf-8")

# 4. Run full 3-stage pipeline & stream live logs to Google Drive
run_dir = lab_dir / "run_4B_qwen35_dendron"
run_dir.mkdir(parents=True, exist_ok=True)
log_path = run_dir / "p16_live.log"

proc = subprocess.Popen(
    [sys.executable, "-u", "/content/p16_qwen35_dendron_4b.py"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
)
with open(log_path, "a", encoding="utf-8") as lf:
    for line in proc.stdout:
        print(line, end="", flush=True)
        lf.write(line)
        lf.flush()

rc = proc.wait()
final_weights = run_dir / "dendron_35_4b_transplanted_bf16.pt"
final_json = run_dir / "dendron_35_4b_eval_report.json"

if rc == 0 and final_weights.exists() and final_json.exists() and final_json.stat().st_size > 1000:
    print("\n[VERIFIED ON GOOGLE DRIVE] Flushing Drive FUSE cache & auto-disconnecting A100 to save CU...", flush=True)
    drive.flush_and_unmount()
    time.sleep(3)
    runtime.unassign()
else:
    print(f"\n[WARNING] Exited with code {rc} — kept runtime alive for inspection!", flush=True)
