#!/usr/bin/env python
"""Why does Urdu need so many tokens?  Measures Qwen2.5 tokenizer efficiency on *parallel* Urdu/English text.

Belebele passages (FLORES) exist in both languages with identical content, so the token-count ratio is a clean
"tokenizer parity premium" (Petrov et al., 2023).  Output feeds the report's discussion of why we keep the original
tokenizer (no vocabulary extension) and report bits-per-byte instead of only token-level perplexity.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

from urdu_llm.common import BASE_MODEL, ROOT, write_json
from urdu_llm.text_clean import normalize_urdu, words


def main():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    ur = load_dataset("facebook/belebele", "urd_Arab", split="test")
    en = load_dataset("facebook/belebele", "eng_Latn", split="test")
    # unique parallel passages (matched by link)
    seen, U, E = set(), [], []
    for a, b in zip(ur, en):
        if a["link"] in seen:
            continue
        seen.add(a["link"])
        U.append(normalize_urdu(a["flores_passage"]))
        E.append(b["flores_passage"])
    tu = np.array([len(tok(x)["input_ids"]) for x in U])
    te = np.array([len(tok(x)["input_ids"]) for x in E])
    wu = np.array([len(words(x)) for x in U])
    we = np.array([len(x.split()) for x in E])
    cu = np.array([len(x) for x in U])
    ce = np.array([len(x) for x in E])
    bu = np.array([len(x.encode("utf-8")) for x in U])
    be = np.array([len(x.encode("utf-8")) for x in E])
    res = {
        "n_parallel_passages": len(U),
        "tokens_per_passage": {"ur": float(tu.mean()), "en": float(te.mean())},
        "parity_premium_ur_over_en": float((tu / te).mean()),
        "tokens_per_word": {"ur": float(tu.sum() / wu.sum()), "en": float(te.sum() / we.sum())},
        "chars_per_token": {"ur": float(cu.sum() / tu.sum()), "en": float(ce.sum() / te.sum())},
        "bytes_per_token": {"ur": float(bu.sum() / tu.sum()), "en": float(be.sum() / te.sum())},
        "implication": "the same content costs ~premium x more tokens in Urdu: training, inference and context length are all affected",
    }
    # how many 1024-token blocks of context a 'typical 500-word' document needs
    res["tokens_for_500_words"] = {"ur": 500 * res["tokens_per_word"]["ur"], "en": 500 * res["tokens_per_word"]["en"]}
    write_json(ROOT / "results" / "tokenizer_study.json", res)
    for k, v in res.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
