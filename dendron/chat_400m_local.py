r"""
Local RTX 5070 Ti Interactive Bilingual Chat + Live Cosine Dendritic Surprise Monitor
=====================================================================================
Runs either:
  - Official Academic 400M Chat SFT (`weights_400M_dendro_liquid_hyb_chat_sft_bf16.pt`)
  - Playful Imp Persona 400M Fork  (`weights_400M_dendro_liquid_hyb_imp_persona_sft_bf16.pt`)
in BF16 using < 1.1 GB VRAM on a local laptop GPU!

Usage:
  C:\ai-cog-lab\swarm_novel_arch\.venv\Scripts\python.exe chat_400m_local.py ^
      --weights D:\mortal_cognitive_lab\weights_400M_dendro_liquid_hyb_chat_sft_bf16.pt ^
      --tokenizer D:\mortal_cognitive_lab\tokenizer_bilingual_32768.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dendroliquid_v2_model import DendroLiquidFoundationalLM


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=str, required=True, help="Path to *_bf16.pt weights file")
    ap.add_argument("--tokenizer", type=str, required=True, help="Path to tokenizer_bilingual_32768.json")
    ap.add_argument("--scale", type=str, default="400M", choices=["150M", "400M"])
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--temp", type=float, default=0.70)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(args.tokenizer)
    payload = torch.load(args.weights, map_location="cpu", weights_only=False)
    sd = payload["model_bf16"] if "model_bf16" in payload else payload["model"]

    model = DendroLiquidFoundationalLM(
        scale=args.scale, arch_kind="dendro_liquid_hyb", vocab_size=tok.get_vocab_size(),
        max_seq_len=4096, use_triton=torch.cuda.is_available(),
    )
    model.load_state_dict(sd, strict=True)
    model = model.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32).eval()

    im_s = tok.token_to_id("<|im_start|>")
    im_e = tok.token_to_id("<|im_end|>")
    usr_id = tok.token_to_id("<|user|>")
    ast_id = tok.token_to_id("<|assistant|>")
    eos_id = tok.token_to_id("<|endoftext|>")
    nl = tok.encode("\n").ids

    print(f"Loaded {Path(args.weights).name} on {device}. Type 'reset' to clear history, 'quit' to exit.\n")
    history_ids: List[int] = []

    while True:
        try:
            user_text = input("\n[You] > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_text:
            continue
        if user_text.lower() in ("quit", "exit"):
            break
        if user_text.lower() == "reset":
            history_ids.clear()
            print("[History cleared]")
            continue

        history_ids += [im_s, usr_id] + nl + tok.encode(user_text).ids + [im_e] + nl + [im_s, ast_id] + nl
        # Keep recent 3500 tokens inside 4096 window
        if len(history_ids) > 3500:
            history_ids = history_ids[-3500:]
        pt = torch.tensor([history_ids], dtype=torch.long, device=device)

        with torch.no_grad():
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    gen_ids, surps = model.generate_chat_reply(
                        pt, max_new_tokens=args.max_new, stop_ids=(im_e, eos_id), temperature=args.temp
                    )
            else:
                gen_ids, surps = model.generate_chat_reply(
                    pt, max_new_tokens=args.max_new, stop_ids=(im_e, eos_id), temperature=args.temp
                )

        reply = tok.decode(gen_ids).strip()
        history_ids += gen_ids + [im_e] + nl
        mean_s = sum(surps) / max(len(surps), 1)
        peak_s = max(surps) if surps else 0.0
        flag = " [HIGH SURPRISE / CAUTION]" if mean_s > 0.72 else ""
        print(f"[DendroLiquid-{args.scale} | MeanCosSurp={mean_s:.3f} | Peak={peak_s:.3f}{flag}]\n{reply}")


if __name__ == "__main__":
    main()
