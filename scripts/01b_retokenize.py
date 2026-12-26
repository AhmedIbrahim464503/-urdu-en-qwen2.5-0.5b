#!/usr/bin/env python
"""Re-encode an existing CPT corpus (data/cpt) with another tokenizer - e.g. the vocabulary-extended Qwen - WITHOUT re-cleaning.

The very same documents (train + validation) are tokenised, so differences between the two arms come from the tokenizer only.
It also prints the *data-matched* budget for the extended arm: because Urdu needs ~2.5x fewer tokens, giving the extended
model the same TEXT as a vanilla arm with `total_tokens=T, urdu_share=s` means

    T_ext = T * (s * r + (1 - s)),     s_ext = s * r / (s * r + 1 - s),     r = Urdu tokens(ext) / Urdu tokens(vanilla)

  python scripts/01b_retokenize.py --src data/cpt --tokenizer runs/qwen_urdu_ext --out data/cpt_ext
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transformers import AutoTokenizer

from urdu_llm.blocks import write_stream
from urdu_llm.common import ROOT, read_json, read_jsonl, write_json
from urdu_llm.prep import tokenize_docs, write_val_sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/cpt")
    ap.add_argument("--tokenizer", default="runs/qwen_urdu_ext")
    ap.add_argument("--out", default="data/cpt_ext")
    ap.add_argument("--seq_len", type=int, default=1024)
    args = ap.parse_args()
    src, out = ROOT / args.src, ROOT / args.out
    tp = ROOT / args.tokenizer
    tok = AutoTokenizer.from_pretrained(str(tp) if tp.exists() else args.tokenizer)
    tok.model_max_length = 10**9
    eos = tok.eos_token_id
    stats = read_json(src / "stats.json")
    res = {"tokenizer": args.tokenizer}
    for lang in ("ur", "en"):
        f = src / "texts" / f"{lang}_train.jsonl"
        if not f.exists():
            continue
        n = write_stream(out / f"{lang}_train.bin", tokenize_docs(tok, (r["text"] for r in read_jsonl(f)), eos))
        res[f"{lang}_train_tokens_ext"] = n
        res[f"{lang}_train_tokens_orig"] = stats[f"{lang}_final"]["train_tokens"]
        print(f"[{lang}] train tokens {res[f'{lang}_train_tokens_orig']:,} -> {n:,}  (x{n / res[f'{lang}_train_tokens_orig']:.3f})")
    meta = read_json(src / "val" / "meta.json")
    named = {name: [r["text"] for r in read_jsonl(src / "texts" / f"{name}.jsonl")] for name in meta}
    new_meta = write_val_sets(named, tok, out, 10**12, args.seq_len, None, fixed_docs={k: v.get("docs_used", v["docs"]) for k, v in meta.items()})
    res["val_sets"] = new_meta
    r = res["ur_train_tokens_ext"] / res["ur_train_tokens_orig"]
    res["urdu_token_ratio_r"] = r
    res["matched_budgets"] = {}
    for s in (0.5, 0.7, 0.8, 0.9, 1.0):
        res["matched_budgets"][str(s)] = {"total_tokens_factor": s * r + (1 - s), "urdu_share_ext": s * r / (s * r + 1 - s)}
    write_json(out / "stats.json", {"retokenized_from": args.src, **res})
    print(f"Urdu token ratio r = {r:.3f}; data-matched ext arm for share 0.8: total_tokens x{res['matched_budgets']['0.8']['total_tokens_factor']:.3f}, "
          f"urdu_share {res['matched_budgets']['0.8']['urdu_share_ext']:.3f}")


if __name__ == "__main__":
    main()
