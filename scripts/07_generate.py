#!/usr/bin/env python
"""Generate answers for the 60 bilingual evaluation prompts (identical decoding for every model).

Decoding is greedy with a mild repetition penalty (1.1): small models degenerate into loops in Urdu without it, and the
same setting is applied to *all* systems, so the comparison stays fair.

  python scripts/07_generate.py --model Qwen/Qwen2.5-0.5B-Instruct --name qwen_instruct
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from urdu_llm.common import EOS, IM_END, ROOT, SYSTEM_PROMPT, chat_messages, read_jsonl, torch_device_and_dtype, write_jsonl

STOP_MARKERS = ["<|im_end|>", "<|im_start|>", "<|endoftext|>"]


def clean_generation(txt: str) -> str:
    for m in STOP_MARKERS:
        i = txt.find(m)
        if i != -1:
            txt = txt[:i]
    return txt.strip()


@torch.no_grad()
def generate_batch(model, tok, prompts: list[str], system: str | None, max_new_tokens: int, rep_pen: float, device) -> list[dict]:
    texts = [tok.apply_chat_template(chat_messages(p, system), tokenize=False, add_generation_prompt=True) for p in prompts]
    tok.padding_side = "left"
    enc = tok(texts, return_tensors="pt", padding=True).to(device)
    eos_ids = [tok.convert_tokens_to_ids(IM_END), tok.convert_tokens_to_ids(EOS)]
    out = model.generate(
        **enc, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=rep_pen,
        eos_token_id=eos_ids, pad_token_id=tok.convert_tokens_to_ids(EOS),
        temperature=None, top_p=None, top_k=None,
    )
    res = []
    for i in range(len(prompts)):
        gen_ids = out[i, enc["input_ids"].shape[1]:]
        n = int((gen_ids != tok.convert_tokens_to_ids(EOS)).sum())
        raw = tok.decode(gen_ids, skip_special_tokens=False)
        res.append({"response": clean_generation(raw), "new_tokens": n, "hit_max": n >= max_new_tokens})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--prompts", default=str(ROOT / "eval_data" / "judge_prompts.jsonl"))
    ap.add_argument("--max_new_tokens", type=int, default=400)
    ap.add_argument("--repetition_penalty", type=float, default=1.1)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--no_system", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out_dir", default=str(ROOT / "results" / "gen"))
    args = ap.parse_args()

    device, dtype = torch_device_and_dtype()
    path = str(ROOT / args.model) if (ROOT / args.model).exists() else args.model
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
    rows = list(read_jsonl(args.prompts))[: args.limit]
    out, t0 = [], time.time()
    # sort by length for efficient batching, restore order afterwards
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["prompt"]))
    results = [None] * len(rows)
    for b in range(0, len(order), args.batch_size):
        idx = order[b : b + args.batch_size]
        g = generate_batch(model, tok, [rows[i]["prompt"] for i in idx], None if args.no_system else SYSTEM_PROMPT,
                           args.max_new_tokens, args.repetition_penalty, device)
        for i, r in zip(idx, g):
            results[i] = r
        print(f"{args.name}: {min(b + args.batch_size, len(order))}/{len(order)}", flush=True)
    for row, r in zip(rows, results):
        out.append({**row, "model": args.name, **r})
    write_jsonl(Path(args.out_dir) / f"{args.name}.jsonl", out)
    print(f"saved {len(out)} generations in {time.time()-t0:.0f}s ->", Path(args.out_dir) / f"{args.name}.jsonl")


if __name__ == "__main__":
    main()
