"""
Dendron-4-35B-A3B Continuous-Time Live Companion Runtime (`dendron_live_chat.py`)
=================================================================================
Native zero-system-prompt interactive runtime for `Dendron-4-35B-A3B` (40L: 30 Wall-Clock
DendroLiquid layers + 10 QSA Full-Attention layers with optional r=32 OpenChar-v4 LoRA).

Key Capabilities:
  1. ZERO system prompt by default — character lives purely in the 40-layer weights (`v4.0`).
  2. Real physical wall-clock evolution between turns: measures actual elapsed seconds
     since the last turn and advances all 30 liquid ODE states via `advance_all_wall_clocks(dt)`
     without injecting artificial timestamp text into the prompt.
  3. Persistent liquid-state hibernation (`/save <file>`, `/load <file>`): saves the 30-layer
     recurrent state + wall-clock timestamp so reopening the session hours or days later
     automatically evolves the liquid ODE across the exact real offline gap!
  4. Live Active Dendrite telemetry (`CosSurp` mean/max surprise readout on every turn).
  5. Works seamlessly on Colab A100/H100 or local CUDA workstation (auto FP8 / NF4 MoE).

Usage:
  python dendron_live_chat.py --ckpt /path/to/dendron_qwen4_35b_a3b_v4_openchar_wallclock_40l_bf16.pt
"""

from __future__ import annotations

import argparse
import copy
import datetime
import gc
import inspect
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F


def parse_duration_str(spec: str) -> float:
    """Parse durations like '2.5s', '8m', '2h', '9h', '4d', or raw float seconds."""
    s = spec.strip().lower()
    m = re.fullmatch(r"([0-9]*\.?[0-9]+)\s*([smhd]?)", s)
    if not m:
        raise ValueError(f"Unrecognized duration '{spec}' (try e.g. 5s, 8m, 2h, 9h, 4d)")
    val = float(m.group(1))
    unit = m.group(2) or "s"
    mult = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}[unit]
    return val * mult


def fmt_duration(sec: float) -> str:
    if sec < 60.0:
        return f"{sec:.1f}s"
    if sec < 3600.0:
        return f"{sec / 60.0:.1f}m"
    if sec < 86400.0:
        return f"{sec / 3600.0:.2f}h"
    return f"{sec / 86400.0:.2f}d"


class LoRALinearWrapper(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 32, alpha: float = 64.0):
        super().__init__()
        self.base = base
        self.scaling = alpha / float(r)
        self.lora_A = nn.Parameter(
            torch.empty((r, base.in_features), device=base.weight.device, dtype=base.weight.dtype),
            requires_grad=False,
        )
        self.lora_B = nn.Parameter(
            torch.zeros((base.out_features, r), device=base.weight.device, dtype=base.weight.dtype),
            requires_grad=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling


def _cache_kwarg(model: nn.Module, pkv) -> Dict:
    sig = inspect.signature(model.forward).parameters
    if "past_key_values" in sig:
        return {"past_key_values": pkv}
    if "cache" in sig:
        return {"cache": pkv}
    return {"past_key_values": pkv}


def load_40l_checkpoint(ckpt_path: Path, stu: nn.Module, tidx: List[int], kidx: List[int], q4_mod) -> Dict:
    """Loads 30L Dendron delta + norms AND optional 10L Full-Attention LoRA weights from `.pt`."""
    st = q4_mod.get_text_backbone(stu)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["transplanted_sd"]
    for i in tidx:
        p = f"layers.{i}.linear_attn."
        st.layers[i].linear_attn.load_state_dict({k[len(p) :]: v for k, v in sd.items() if k.startswith(p)}, strict=False)
    for i in range(len(st.layers)):
        for lattr in q4_mod.NORM_ATTRS_LAYER:
            if hasattr(st.layers[i], lattr) and getattr(st.layers[i], lattr) is not None:
                p = f"layers.{i}.{lattr}."
                sub = {k[len(p) :]: v for k, v in sd.items() if k.startswith(p)}
                if sub:
                    getattr(st.layers[i], lattr).load_state_dict(sub, strict=True)
    for tattr in q4_mod.NORM_ATTRS_TOP:
        if hasattr(st, tattr) and getattr(st, tattr) is not None:
            p = f"{tattr}."
            sub = {k[len(p) :]: v for k, v in sd.items() if k.startswith(p)}
            if sub:
                getattr(st, tattr).load_state_dict(sub, strict=True)

    lora_sd = ck.get("lora_sd", {})
    n_lora = 0
    if lora_sd:
        for i in kidx:
            lyr = st.layers[i]
            orig_attn = getattr(lyr, "self_attn", None)
            if orig_attn is None:
                continue
            ac = copy.copy(orig_attn)
            ac._modules = dict(orig_attn._modules)
            for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
                ka = f"layers.{i}.self_attn.{pn}.lora_A"
                kb = f"layers.{i}.self_attn.{pn}.lora_B"
                proj = getattr(ac, pn, None)
                if ka in lora_sd and kb in lora_sd and isinstance(proj, nn.Linear):
                    r = int(lora_sd[ka].shape[0])
                    w = LoRALinearWrapper(proj, r=r, alpha=float(2 * r))
                    w.lora_A.data.copy_(lora_sd[ka].to(device=proj.weight.device, dtype=proj.weight.dtype))
                    w.lora_B.data.copy_(lora_sd[kb].to(device=proj.weight.device, dtype=proj.weight.dtype))
                    setattr(ac, pn, w)
                    n_lora += 1
            lyr.self_attn = ac
    meta = ck.get("meta", {})
    print(f"[Loaded 40L Dendron] {ckpt_path.name} | LoRA projs={n_lora} | meta={meta}", flush=True)
    return meta


def sample_next_token(logits_1d: torch.Tensor, temp: float = 0.70, top_p: float = 0.90, rep_penalty: float = 1.05, recent_ids: Optional[List[int]] = None) -> int:
    lg = logits_1d.float().clone()
    if recent_ids and rep_penalty > 1.0:
        for tid in set(recent_ids[-64:]):
            if lg[tid] > 0:
                lg[tid] /= rep_penalty
            else:
                lg[tid] *= rep_penalty
    if temp <= 1e-4:
        return int(lg.argmax().item())
    lg = lg / temp
    probs = F.softmax(lg, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        mask = cdf - sorted_p > top_p
        sorted_p[mask] = 0.0
        sorted_p /= sorted_p.sum().clamp_min(1e-12)
        pick = int(torch.multinomial(sorted_p, 1).item())
        return int(sorted_idx[pick].item())
    return int(torch.multinomial(probs, 1).item())


class ContinuousTimeDendronSession:
    """
    Stateful continuous-time conversation session:
      - Keeps 30-layer Dendron liquid states + 10-layer QSA KV cache live across turns.
      - Automatically calls `advance_all_wall_clocks(dt_seconds)` with exact real elapsed
        wall-clock time between turns (or manual `/dt` jumps).
      - Reports live Active Dendrite `CosSurp` surprise telemetry per user turn.
    """

    def __init__(self, stu: nn.Module, tidx: List[int], tok, q4_mod, dev: torch.device, system_prompt: Optional[str] = None):
        self.stu = stu
        self.tidx = tidx
        self.tok = tok
        self.q4 = q4_mod
        self.dev = dev
        self.system_prompt = system_prompt
        self.st = q4_mod.get_text_backbone(stu)
        self.eos_ids = {tok.eos_token_id}
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            self.eos_ids.add(im_end)
        self.reset()

    def reset(self) -> None:
        self.q4.reset_wc_caches(self.stu, self.tidx, False)
        self.pkv = None
        self.turn_count = 0
        self.last_turn_ts: Optional[float] = None
        self.last_dt_applied: float = 0.0
        self.last_cossurp_mean: float = 0.0
        self.last_cossurp_max: float = 0.0
        self.history: List[Dict[str, str]] = []

    def advance_clock(self, dt_seconds: float) -> None:
        if dt_seconds > 0.0 and self.pkv is not None:
            self.q4.advance_all_wall_clocks(self.stu, self.tidx, float(dt_seconds))
            self.last_dt_applied = float(dt_seconds)

    @torch.no_grad()
    def send_turn(self, user_text: str, max_new_tokens: int = 320, temp: float = 0.70, top_p: float = 0.90, manual_dt: Optional[float] = None) -> Tuple[str, Dict]:
        now = time.time()
        dt_elapsed = 0.0
        if self.turn_count > 0:
            dt_elapsed = float(manual_dt) if manual_dt is not None else max(0.0, now - (self.last_turn_ts or now))
            if dt_elapsed > 0.0:
                self.advance_clock(dt_elapsed)

        if self.turn_count == 0:
            prefix = ""
            if self.system_prompt:
                prefix += f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n"
            chunk_str = f"{prefix}<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        else:
            chunk_str = f"\n<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

        in_ids = self.tok.encode(chunk_str, add_special_tokens=False)
        x = torch.tensor([in_ids], dtype=torch.long, device=self.dev)
        t0 = time.perf_counter()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if self.pkv is None:
                out = self.stu(input_ids=x, use_cache=True)
            else:
                out = self.stu(input_ids=x, use_cache=True, **_cache_kwarg(self.stu, self.pkv))
        self.pkv = getattr(out, "past_key_values", getattr(out, "cache", self.pkv))

        # Read live Active Dendrite surprise across the user turn tokens
        _, cs = self.q4.collect_tel(self.stu, self.tidx)
        if cs is not None and cs.numel() > 0:
            self.last_cossurp_mean = float(cs.mean().item())
            self.last_cossurp_max = float(cs.max().item())

        gen_ids: List[int] = []
        nxt_id = sample_next_token(out.logits[0, -1], temp=temp, top_p=top_p)
        print("\nDendron > ", end="", flush=True)
        prev_text = ""

        for _ in range(max_new_tokens):
            if nxt_id in self.eos_ids:
                break
            gen_ids.append(nxt_id)
            cur_text = self.tok.decode(gen_ids, skip_special_tokens=True)
            delta = cur_text[len(prev_text) :]
            if delta:
                print(delta, end="", flush=True)
                prev_text = cur_text
            nxt_t = torch.tensor([[nxt_id]], dtype=torch.long, device=self.dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                step_out = self.stu(input_ids=nxt_t, use_cache=True, **_cache_kwarg(self.stu, self.pkv))
            self.pkv = getattr(step_out, "past_key_values", getattr(step_out, "cache", self.pkv))
            nxt_id = sample_next_token(step_out.logits[0, -1], temp=temp, top_p=top_p, recent_ids=gen_ids)

        # Feed <|im_end|> so the turn boundary sits cleanly inside the liquid state for next turn
        im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            end_t = torch.tensor([[im_end]], dtype=torch.long, device=self.dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                end_out = self.stu(input_ids=end_t, use_cache=True, **_cache_kwarg(self.stu, self.pkv))
            self.pkv = getattr(end_out, "past_key_values", getattr(end_out, "cache", self.pkv))

        print("", flush=True)
        el = time.perf_counter() - t0
        reply = self.tok.decode(gen_ids, skip_special_tokens=True).strip()
        self.turn_count += 1
        self.last_turn_ts = time.time()
        self.history.append({"user": user_text, "assistant": reply, "dt_before_sec": round(dt_elapsed, 2)})

        stats = {
            "turn": self.turn_count,
            "dt_elapsed_sec": round(dt_elapsed, 2),
            "cossurp_mean": round(self.last_cossurp_mean, 4),
            "cossurp_max": round(self.last_cossurp_max, 4),
            "gen_tokens": len(gen_ids),
            "tok_per_sec": round(len(gen_ids) / max(el, 1e-3), 1),
        }
        return reply, stats

    def state_telemetry(self) -> Dict:
        h_norms = []
        state_bytes = 0
        for i in self.tidx:
            sc = getattr(self.st.layers[i].linear_attn, "_scache", None)
            if sc:
                for v in sc.values():
                    if isinstance(v, torch.Tensor):
                        state_bytes += v.numel() * v.element_size()
                if "h" in sc:
                    h_norms.append(float(sc["h"].float().norm().item()))
        vram_gib = torch.cuda.memory_allocated(self.dev) / (1024**3)
        idle_s = (time.time() - self.last_turn_ts) if self.last_turn_ts else 0.0
        return {
            "turns": self.turn_count,
            "idle_wallclock": fmt_duration(idle_s),
            "last_dt_applied": fmt_duration(self.last_dt_applied),
            "liquid_state_mb": round(state_bytes / 1048576.0, 3),
            "mean_h_norm": round(sum(h_norms) / max(len(h_norms), 1), 3),
            "last_cossurp_mean": round(self.last_cossurp_mean, 4),
            "last_cossurp_max": round(self.last_cossurp_max, 4),
            "vram_gib": round(vram_gib, 2),
        }

    def save_hibernation(self, path: Path) -> None:
        """Persists 30L liquid state + history + wall-clock timestamp so offline time is preserved!"""
        liquid_dump = {}
        for i in self.tidx:
            sc = getattr(self.st.layers[i].linear_attn, "_scache", None)
            if sc:
                liquid_dump[i] = {k: v.detach().cpu() for k, v in sc.items() if isinstance(v, torch.Tensor)}
        payload = {
            "saved_at_unix": time.time(),
            "saved_at_iso": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "turn_count": self.turn_count,
            "history": self.history,
            "liquid_30l": liquid_dump,
        }
        torch.save(payload, path)
        print(f"[Hibernated 30L Liquid Brain] -> {path} ({path.stat().st_size / 1024:.1f} KiB)", flush=True)

    @torch.no_grad()
    def load_hibernation(self, path: Path) -> None:
        """Restores conversation + 30L liquid state and evolves the ODE over the real offline gap."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        offline_sec = max(0.0, time.time() - float(payload["saved_at_unix"]))
        self.reset()
        # Re-hydrate 10L KV cache cleanly from transcript, then inject exact saved 30L liquid state + advance offline gap!
        if payload.get("history"):
            chunks = []
            if self.system_prompt:
                chunks.append(f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n")
            for h in payload["history"]:
                chunks.append(
                    f"<|im_start|>user\n{h['user']}<|im_end|>\n"
                    f"<|im_start|>assistant\n<think>\n\n</think>\n\n{h['assistant']}<|im_end|>\n"
                )
            full_ids = self.tok.encode("".join(chunks), add_special_tokens=False)
            x = torch.tensor([full_ids[-3072:]], dtype=torch.long, device=self.dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = self.stu(input_ids=x, use_cache=True)
            self.pkv = getattr(out, "past_key_values", getattr(out, "cache", None))
        for i, sc_cpu in payload.get("liquid_30l", {}).items():
            lyr = self.st.layers[int(i)].linear_attn
            lyr._scache = {k: v.to(self.dev) for k, v in sc_cpu.items()}
            lyr._preserve_scache_once = True
        self.history = list(payload.get("history", []))
        self.turn_count = int(payload.get("turn_count", len(self.history)))
        self.last_turn_ts = float(payload["saved_at_unix"])
        print(f"[Woke Up 30L Liquid Brain] Restored {self.turn_count} turns | Real offline gap = {fmt_duration(offline_sec)}", flush=True)


def resolve_code_paths() -> None:
    here = Path(__file__).resolve().parent
    cands = [
        here,
        here.parent / "p18_h100_35b_full_scale",
        here.parent / "p17_wallclock_hf_35b_moe",
        here.parent / "dendron_paper_and_release" / "release_v1_bundle" / "dendron",
        Path("/content"),
    ]
    for p in cands:
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


def main() -> None:
    ap = argparse.ArgumentParser(description="Dendron-4-35B-A3B Continuous-Time Live Chat Companion")
    ap.add_argument("--ckpt", type=str, required=True, help="Path to Dendron 30L/40L `.pt` delta checkpoint")
    ap.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B", help="Base HuggingFace Qwen4 model id")
    ap.add_argument("--system", type=str, default=None, help="Optional system prompt (default: None — pure weight character!)")
    ap.add_argument("--temp", type=float, default=0.70)
    ap.add_argument("--top_p", type=float, default=0.90)
    ap.add_argument("--max_new", type=int, default=320)
    ap.add_argument("--telemetry", action="store_true", help="Print live dt + CosSurp + tok/s after every turn")
    args = ap.parse_args()

    resolve_code_paths()
    import p17_task3_qwen4_35b_a3b as q4
    import stage_a_polish_35b_clean as sa
    from transformers import AutoTokenizer

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA GPU required to run Qwen4-35B-A3B + Dendron runtime."
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    ram_gib = psutil.virtual_memory().total / (1024**3)
    use_fp8 = vram_gib >= 68.0
    use_bf16_ple = ram_gib >= 115.0

    print(f"[Dendron Live Companion] GPU={torch.cuda.get_device_name(0)} ({vram_gib:.1f} GiB) | RAM={ram_gib:.1f} GiB", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, subfolder="tokenizer-compat")
    teacher, _ = sa.load_qwen4_auto(args.model, dev, use_fp8=use_fp8, use_bf16_ple=use_bf16_ple)
    stu, tidx, kidx = q4.build_35b_student(teacher, dev, d_inner=2048, d_apical=256)
    load_40l_checkpoint(Path(args.ckpt), stu, tidx, kidx, q4)

    # Free unused Teacher DeltaNet mixers immediately to reclaim ~2 GiB VRAM!
    tt = q4.get_text_backbone(teacher)
    for i in tidx:
        tt.layers[i].linear_attn = None
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    stu.eval()

    sess = ContinuousTimeDendronSession(stu, tidx, tok, q4, dev, system_prompt=args.system)
    temp = args.temp
    pending_manual_dt: Optional[float] = None

    print(
        "\n====================================================================\n"
        "  Dendron-4-35B-A3B Continuous-Time Companion Ready (Zero-Prompt)\n"
        "  Commands: /dt <8m|2h|9h|4d> | /status | /save <f> | /load <f>\n"
        "            /temp <val> | /reset | /quit\n"
        "====================================================================\n",
        flush=True,
    )

    while True:
        try:
            user_in = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[Bye]")
            break
        if not user_in:
            continue
        if user_in.startswith("/"):
            parts = user_in.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""
            if cmd in ("/quit", "/exit", "/q"):
                break
            elif cmd == "/reset":
                sess.reset()
                pending_manual_dt = None
                print("[Session & 30L liquid state reset]")
            elif cmd == "/status":
                print(f"[Telemetry] {sess.state_telemetry()}")
            elif cmd == "/temp" and arg:
                temp = float(arg)
                print(f"[Temperature = {temp:.2f}]")
            elif cmd == "/dt" and arg:
                pending_manual_dt = parse_duration_str(arg)
                print(f"[Next turn will evolve 30L physical ODE clock by dt = {fmt_duration(pending_manual_dt)}]")
            elif cmd == "/save" and arg:
                sess.save_hibernation(Path(arg))
            elif cmd == "/load" and arg:
                sess.load_hibernation(Path(arg))
            else:
                print("[Commands: /dt <5s|8m|2h|9h|4d>, /status, /save <path>, /load <path>, /temp <f>, /reset, /quit]")
            continue

        _, stats = sess.send_turn(user_in, max_new_tokens=args.max_new, temp=temp, top_p=args.top_p, manual_dt=pending_manual_dt)
        pending_manual_dt = None
        if args.telemetry:
            print(
                f"  [turn={stats['turn']} | dt={fmt_duration(stats['dt_elapsed_sec'])} | "
                f"CosSurp={stats['cossurp_mean']:.4f} (max {stats['cossurp_max']:.4f}) | "
                f"{stats['gen_tokens']} tok @ {stats['tok_per_sec']} tok/s]",
                flush=True,
            )


if __name__ == "__main__":
    main()
