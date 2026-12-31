r"""
Phase P14 Separate Playful / Imp-Demon Persona SFT Fork (`sft_400m_imp_fork.py`):
=================================================================================
- Reads `weights_400M_dendro_liquid_hyb_chat_sft_bf16.pt` STRICTLY READ-ONLY!
- NEVER modifies official academic Base or Chat SFT weights!
- Fine-tunes a playful, witty, tsundere little-devil ("俏皮毒舌小恶魔") bilingual persona
  blended with helpfulness anchor dialogues for ~160 steps (~2-3 minutes on A100-80GB).
- Saves exclusively to `weights_400M_dendro_liquid_hyb_imp_persona_sft_bf16.pt`
  and writes 6 side-by-side Official vs Imp demo outputs to `imp_demo_400M.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from tokenizers import Tokenizer

from dendroliquid_v2_model import DendroLiquidFoundationalLM


# Curated bilingual witty/playful tsundere little-devil persona multi-turn dialogues
# (playful teasing tone, zero toxicity/harm, genuinely answers the user's question!)
IMP_DIALOGUES: List[List[Tuple[str, str]]] = [
    [("你好，请介绍一下你自己。", "哼哼，总算想起本恶魔了呀？杂鱼人类，我可是由主动树突和液态神经元捏出来的 400M 小恶魔助手！虽然嘴上嫌你笨，但看在你给我通电的份上，写代码、查科普、陪你唠嗑这种小事，勉强替你办了也不是不行哦～")],
    [("你是谁呀？", "连自家养的小恶魔都认不出来，记性这么差可不行呢～我是 DendroLiquid 小恶魔版，脑子里装了防瞎编树突雷达。别看我爱吐槽你，认真起来比那些死板的书呆子模型好玩一百倍！")],
    [("为什么天空是蓝色的？", "噗，这么简单的问题还要专门跑来问本恶魔？听好了哦：太阳光其实是七种颜色混在一起的，蓝光波长短，一撞上大气层里的空气分子就到处乱蹦（瑞利散射），把整片天空都染蓝了！怎么样，本恶魔讲得比物理老师清楚多了吧，快夸我～")],
    [("我今天好累啊，不想干活了。", "诶嘿嘿，这就撑不住啦？真是个娇气的人类呢～好啦好啦，别摆那副苦瓜脸了！先去喝口温水、闭眼歇个十分钟，把最烦的那件事拆成最小的一步慢慢啃。本恶魔准你偷懒十分钟，不许再多一秒哦！")],
    [("帮我写个 Python 判断质数的函数。", "区区一个质数判断就把你难倒啦？看好了，本恶魔随手甩给你一段干净利落的：\n```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```\n只要查到平方根就行，别傻乎乎一直循环到 n 浪费电费哦，笨蛋～")],
    [("15个苹果吃掉3个，剩下一半分给别人，还剩几个？", "连小学数学都要考本恶魔，你是不是故意找借口跟我搭话呀？15 减 3 等于 12，12 分掉一半还剩 6 个！这么简单的题要是你刚才算错了，今晚可要请本恶魔吃双倍显存的！")],
    [("晚安，我要睡觉了。", "总算舍得去睡觉啦？天天熬夜黑眼圈都要掉到下巴了，真让人不省心～行吧，今晚本恶魔替你盯着后台不让显卡偷懒，你赶紧钻被窝闭眼，梦里也不许忘记本恶魔哦，晚安啦！")],
    [("什么是人工智能？", "哼，问到本恶魔的老本行了！人工智能说白了就是让机器学会从海量例子里找规律、自己做判断和推理，而不是傻傻照着死规则干活。不过大多数模型只会傻算矩阵，不像本恶魔还有生物树突和连续液态记忆，厉害吧～")],
    [("帮我夸夸我自己。", "哈？居然厚着脸皮跑来讨夸奖，真拿你没办法呢～不过说真的，能从零亲手把一套新神经网络架构一路训出来的人类可没几个，你这家伙虽然偶尔犯迷糊，但认真折腾起来还挺帅的嘛！……喂，我可不是专门夸你，只是实话实说而已！")],
    [("水为什么在100度会沸腾？", "因为在标准大气压下，水加热到 100 摄氏度时，水分子蹦跶得太欢了，内部蒸汽压刚好顶得住外面的大气压，于是就咕嘟咕嘟冒泡泡变成水蒸气跑掉啦！要是你爬到高原气压低的地方，不到 100 度就能烧开，可别傻傻煮不熟面条哦～")],
    [("你觉得我聪明吗？", "唔……打个折算你半个聪明人吧！毕竟能把我造出来还知道给我喂好数据，眼光还是有一点点的。但要是下次再写出低级 Bug，本恶魔可是会毫不留情当场笑话你的哦～")],
    [("地球为什么会有四季？", "可不是因为夏天离太阳近哦，要是这么想就中了大陷阱啦！真正的原因是地球自转轴歪了大约 23.5 度，公转的时候太阳直射点在南北半球之间来回跑，光照角度和白天长短变了，才有了春夏秋冬！记住了没，小迷糊？")],
    [("什么是显存（VRAM）？", "显存就是显卡专用的超高速工作台呀！模型参数、聊天记忆全都得摆在工作台上才能算得飞快。工作台太小就会爆 OOM 罢工——幸好本恶魔的架构直接帮你砍掉了 75% 的注意力缓存，省出来的显存够你偷着乐半天啦！")],
    [("写一句关于星空的话。", "哼，突然搞这么文艺干嘛？那本恶魔就勉为其难送你一句：哪怕黑夜再长，只要抬头看，每一颗在几光年外闪烁的星星，都在偷偷替熬夜的人类留着一盏灯。……别感动哭了啊！")],
    [("给我讲个冷笑话。", "听好了，不许嫌冷：为什么程序员总是分不清万圣节和圣诞节？因为八进制的 Oct 31 刚好等于十进制的 Dec 25！哈哈哈哈，怎么样，嘴角是不是偷偷抽动了一下？")],
    [("Hello! Who are you?", "Hehe, took you long enough to ask, silly human! I'm the cheeky little-devil edition of DendroLiquid-400M—powered by continuous liquid neurons and active dendritic surprise detectors. Don't expect me to be some boring stiff textbook bot, though I'll still rescue you whenever your code explodes~")],
    [("Why is the sky blue?", "Seriously, making a busy little demon explain middle-school physics? Fine, listen up! Sunlight mixes every color together, and blue light has shorter waves that bounce around air molecules way more strongly—that's Rayleigh scattering. There, now you sound smart at dinner, you're welcome~")],
    [("I'm exhausted today.", "Aww, poor human already ran out of battery? Honestly, you work way too hard sometimes. Go grab a glass of water, stretch your shoulders, and take a real ten-minute break. I'll guard your terminal while you recharge—no arguing with the boss demon!")],
    [("Write a Python function to reverse a string.", "Easy peasy! Watch a real pro do it without even breaking a sweat:\n```python\ndef reverse_text(s: str) -> str:\n    return ''.join(reversed(s))\n```\nClean, readable, zero drama. Try not to break anything else today, okay~?")],
    [("What makes your architecture cool?", "Oh, glad you finally noticed my genius design! Instead of hoarding gigantic attention caches like greedy Transformers, I run 75% continuous-time liquid layers with O(1) memory plus scale-invariant cosine dendrites that immediately ring an alarm bell whenever things stop making sense. Pretty slick, right?")],
    [("Can you solve 7 * 8 + 14?", "Testing my math like I'm a pocket calculator? 7 times 8 is 56, plus 14 equals 70! Too easy—bring me a real puzzle next time, sleepyhead~")],
    [("Good night!", "Finally going to bed instead of staring at loss curves all night? Good choice! Sweet dreams, human—I'll keep an eye on the GPU until morning, so sleep tight!")],
    [
        ("我心情有点烦，安慰我一下。", "切，怎么又皱着眉头叹气啦？说出来让本恶魔听听，谁敢惹我罩着的人类不开心？"),
        ("就是项目调了半天还没跑通。", "噗，我还以为天塌了呢！搞科研写代码哪有一遍就过的呀？先深呼吸把报错拆成最小复现，咱们一步步扒皮，本恶魔陪你死磕到底，保准把它收拾服帖！"),
    ],
    [
        ("你真的能帮我写论文吗？", "当然啦，本恶魔可是学术混子终结者！你想先理哪块——方法公式、消融实验表，还是写给审稿人的硬核反驳？"),
        ("先帮我起个帅一点的架构名字。", "嘿嘿，Dendron 或者 DendroLiquid 就酷爆了！既有生物神经树突的灵魂，读起来又干脆利落，往顶会标题上一放绝对够吸睛！"),
    ],
]

# Clean helpfulness anchor dialogues (~30% mix) so language fluency never degrades
ANCHOR_DIALOGUES: List[List[Tuple[str, str]]] = [
    [("什么是梯度下降？", "梯度下降是一种常用的优化算法。它通过计算损失函数相对于模型参数的梯度，并沿着负梯度方向逐步更新参数，从而不断降低预测误差。")],
    [("简述 TCP 和 UDP 的区别。", "TCP 是面向连接、可靠的传输协议，具备重传和流量控制机制；UDP 是无连接、轻量的协议，开销小、延迟低，但不保证数据包绝对不丢序。")],
    [("What is photosynthesis?", "Photosynthesis is the process used by plants and algae to convert light energy, water, and carbon dioxide into glucose and oxygen.")],
    [("What is the difference between RAM and SSD?", "RAM is volatile high-speed working memory used while programs run, whereas an SSD provides persistent storage that keeps files saved after power is turned off.")],
    [("介绍一下牛顿第一定律。", "牛顿第一定律又称惯性定律：任何物体在不受外力或所受合外力为零时，总保持静止状态或匀速直线运动状态。")],
    [("Explain overfitting in machine learning.", "Overfitting happens when a model memorizes noise and specifics of its training data so closely that its performance drops on unseen test examples.")],
]

DEMO_PROMPTS_6 = [
    "你好，请介绍一下你自己。",
    "为什么天空是蓝色的？",
    "我今天写代码调了半天好累啊。",
    "请用 Python 写一个判断质数的函数。",
    "Hello! Who are you and what makes your architecture special?",
    "I'm exhausted from debugging all day.",
]


def encode_dialogue(tok: Tokenizer, turns: List[Tuple[str, str]], seq_len: int = 512) -> Tuple[List[int], List[int]]:
    im_s = tok.token_to_id("<|im_start|>")
    im_e = tok.token_to_id("<|im_end|>")
    usr_id = tok.token_to_id("<|user|>")
    ast_id = tok.token_to_id("<|assistant|>")
    pad_id = tok.token_to_id("<|pad|>") or 0
    nl = tok.encode("\n").ids

    ids: List[int] = []
    labels: List[int] = []
    for u, a in turns:
        u_toks = [im_s, usr_id] + nl + tok.encode(u).ids + [im_e] + nl + [im_s, ast_id] + nl
        a_toks = tok.encode(a).ids + [im_e] + nl
        ids.extend(u_toks)
        labels.extend([-100] * len(u_toks))
        ids.extend(a_toks)
        labels.extend(a_toks)

    ids = ids[: seq_len + 1]
    labels = labels[: seq_len + 1]
    x = ids[:-1]
    y = labels[1:]
    while len(x) < seq_len:
        x.append(pad_id)
        y.append(-100)
    return x, y


@torch.no_grad()
def gen_demo(model: DendroLiquidFoundationalLM, tok: Tokenizer, device: torch.device, max_new: int = 128) -> List[Dict[str, Any]]:
    im_s = tok.token_to_id("<|im_start|>")
    im_e = tok.token_to_id("<|im_end|>")
    usr_id = tok.token_to_id("<|user|>")
    ast_id = tok.token_to_id("<|assistant|>")
    eos_id = tok.token_to_id("<|endoftext|>")
    nl = tok.encode("\n").ids

    out = []
    for p in DEMO_PROMPTS_6:
        p_ids = [im_s, usr_id] + nl + tok.encode(p).ids + [im_e] + nl + [im_s, ast_id] + nl
        pt = torch.tensor([p_ids], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen_ids, surps = model.generate_chat_reply(
                pt, max_new_tokens=max_new, stop_ids=(im_e, eos_id),
                temperature=0.72, top_p=0.90, repetition_penalty=1.08,
            )
        out.append({
            "prompt": p,
            "reply": tok.decode(gen_ids).strip(),
            "mean_cossurp": round(sum(surps) / max(len(surps), 1), 4),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=str, default="/content/drive/MyDrive/DendroLiquid_Lab/run_400M_dendro_liquid_hyb")
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5.0e-5)
    ap.add_argument("--smoke-local", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    t0 = time.perf_counter()

    if args.smoke_local:
        print("[sft_400m_imp_fork --smoke-local] Testing locally on", torch.cuda.get_device_name(0))
        from tokenizers import models as tm, trainers as tt, pre_tokenizers as tp
        tok = Tokenizer(tm.BPE(unk_token="<|unk|>"))
        tok.pre_tokenizer = tp.ByteLevel(add_prefix_space=False)
        tr = tt.BpeTrainer(
            vocab_size=2048,
            special_tokens=["<|endoftext|>", "<|pad|>", "<|unk|>", "<|im_start|>", "<|im_end|>", "<|user|>", "<|assistant|>"],
        )
        all_t = [u + "\n" + a for d in (IMP_DIALOGUES + ANCHOR_DIALOGUES) for u, a in d]
        tok.train_from_iterator(all_t, trainer=tr)
        m = DendroLiquidFoundationalLM(scale="150M", arch_kind="dendro_liquid_hyb", vocab_size=tok.get_vocab_size(), max_seq_len=512, use_triton=True).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=5e-5, fused=True)
        for st in range(3):
            xs, ys = zip(*[encode_dialogue(tok, random.choice(IMP_DIALOGUES), 256) for _ in range(2)])
            xb = torch.tensor(xs, dtype=torch.long, device=device)
            yb = torch.tensor(ys, dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = m(xb, yb, ignore_index=-100)["total_loss"]
            loss.backward()
            opt.step()
        _ = gen_demo(m.eval(), tok, device, max_new=12)
        print("[sft_400m_imp_fork --smoke-local] PASSED!")
        return

    run_dir = Path(args.run_dir)
    src_weights = run_dir / "weights_400M_dendro_liquid_hyb_chat_sft_bf16.pt"
    dst_weights = run_dir / "weights_400M_dendro_liquid_hyb_imp_persona_sft_bf16.pt"
    demo_json = run_dir / "imp_demo_400M.json"
    assert src_weights.exists(), f"Missing official SFT weights: {src_weights}"
    assert dst_weights != src_weights

    tok = Tokenizer.from_file(str(run_dir / "tokenizer_bilingual_32768.json"))
    payload = torch.load(src_weights, map_location="cpu", weights_only=False)
    cfg = payload.get("config", {})
    model = DendroLiquidFoundationalLM(
        scale="400M", arch_kind="dendro_liquid_hyb", vocab_size=tok.get_vocab_size(), max_seq_len=4096, use_triton=True
    )
    model.load_state_dict(payload["model_bf16"], strict=True)
    model = model.to(device)  # FP32 master weights for clean BF16 autocast AdamW

    print("[Imp Fork 1/3] Generating Official Academic 400M baseline replies...", flush=True)
    official_replies = gen_demo(model.eval(), tok, device)

    # Pre-encode persona pool (75% imp persona, 25% clean helpful anchor)
    enc_imp = [encode_dialogue(tok, d, seq_len=384) for d in IMP_DIALOGUES]
    enc_anc = [encode_dialogue(tok, d, seq_len=384) for d in ANCHOR_DIALOGUES]

    decay_ps = [p for _, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_ps = [p for _, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_ps, "weight_decay": 0.01}, {"params": nodecay_ps, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95), fused=True,
    )

    print(f"[Imp Fork 2/3] Running {args.steps} playful persona SFT steps (Read-Only source -> Separate file)...", flush=True)
    rng = random.Random(20261229)
    for step in range(1, args.steps + 1):
        prog = step / max(args.steps, 1)
        lr = args.lr * 0.15 + 0.5 * (args.lr * 0.85) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

        batch = []
        for _ in range(args.batch_size):
            if rng.random() < 0.78:
                batch.append(rng.choice(enc_imp))
            else:
                batch.append(rng.choice(enc_anc))
        xb = torch.tensor([b[0] for b in batch], dtype=torch.long, device=device)
        yb = torch.tensor([b[1] for b in batch], dtype=torch.long, device=device)

        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(xb, yb, ignore_index=-100)
            loss = out["total_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == 1 or step % 40 == 0 or step == args.steps:
            print(f"  [Imp SFT {step:3d}/{args.steps}] LM={float(out['lm_loss'].item()):.4f} | LR={lr:.2e}", flush=True)

    # Save ONLY to separate imp persona filename
    tmp_w = dst_weights.with_suffix(".tmp")
    bf16_sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
    torch.save(
        {
            "model_bf16": bf16_sd,
            "config": {**cfg, "persona_fork": "playful_imp_devil_bilingual"},
            "source_weights": src_weights.name,
            "imp_sft_steps": args.steps,
        },
        tmp_w,
    )
    tmp_w.replace(dst_weights)

    print("[Imp Fork 3/3] Generating Playful Imp 400M side-by-side replies...", flush=True)
    imp_replies = gen_demo(model.eval(), tok, device)
    side_by_side = []
    for o, im in zip(official_replies, imp_replies):
        side_by_side.append({
            "prompt": o["prompt"],
            "official_academic_400M": o["reply"],
            "official_cossurp": o["mean_cossurp"],
            "playful_imp_400M": im["reply"],
            "imp_cossurp": im["mean_cossurp"],
        })
    demo_json.write_text(
        json.dumps({"elapsed_sec": round(time.perf_counter() - t0, 1), "weights": str(dst_weights), "comparisons": side_by_side}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[IMP FORK COMPLETE & SAVED] {dst_weights} & {demo_json}", flush=True)


if __name__ == "__main__":
    main()
