#!/usr/bin/env python
"""Offline smoke-test fixtures (CPU, seconds): a *random-weights* tiny Qwen2 that shares the real Qwen tokenizer, plus
miniature CPT streams.  Lets us exercise every code path (Trainer v5 API, TRL SFT masking, merge/save, PPL, generation,
judge, analysis) without downloading the 1 GB model.  Numbers produced from these fixtures are meaningless by design.

  python tests/make_tiny_fixtures.py            # writes runs/tiny_qwen and fills data/cpt_smoke
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from urdu_llm.blocks import write_stream
from urdu_llm.common import BASE_MODEL, ROOT, read_json, read_jsonl, write_json
from urdu_llm.prep import tokenize_docs


def main():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    cfg = AutoConfig.from_pretrained(BASE_MODEL)
    cfg.hidden_size, cfg.intermediate_size = 64, 128
    cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads = 2, 4, 2
    cfg.max_window_layers = 2
    cfg.layer_types = ["full_attention"] * 2 if hasattr(cfg, "layer_types") and cfg.layer_types else None
    if cfg.layer_types is None:
        del cfg.layer_types
    model = AutoModelForCausalLM.from_config(cfg)
    out = ROOT / "runs" / "tiny_qwen"
    model.save_pretrained(out)
    tok.save_pretrained(out)
    print("tiny model:", sum(p.numel() for p in model.parameters()) / 1e6, "M params ->", out)

    d = ROOT / "data" / "cpt_smoke"
    (d / "val").mkdir(parents=True, exist_ok=True)
    ur_docs = [r["text"] for r in read_jsonl(d / "texts" / "ur_train.jsonl")] if (d / "texts" / "ur_train.jsonl").exists() else []
    assert ur_docs, "run scripts/01_prepare_cpt_data.py for the smoke tier first (Urdu part) or place any Urdu text here"
    en_text = (ROOT / "PLAN.md").read_text(encoding="utf-8") + (ROOT / "README.md").read_text(encoding="utf-8")
    en_docs = [en_text[i : i + 1500] for i in range(0, len(en_text), 1500)] * 3
    eos = tok.eos_token_id
    n_ur_val = max(2, len(ur_docs) // 6)
    sets = {"val_ur_fineweb2": ur_docs[:n_ur_val], "val_en_wiki": en_docs[:6], "ood_ur_belebele": ur_docs[n_ur_val : n_ur_val + 4], "ood_en_belebele": en_docs[6:10]}
    meta, L = {}, 1024
    for name, docs in sets.items():
        arrs = list(tokenize_docs(tok, docs, eos))
        flat = np.concatenate(arrs)
        nb = len(flat) // L
        if nb == 0:
            flat = np.tile(flat, int(np.ceil(L * 2 / len(flat))))
            nb = len(flat) // L
        write_stream(d / "val" / f"{name}.bin", [flat[: nb * L]])
        nbytes = sum(len(tok.decode(flat[i * L + 1 : (i + 1) * L]).encode("utf-8")) for i in range(nb))
        meta[name] = {"docs": len(docs), "tokens": int(nb * L), "blocks": int(nb), "scored_bytes": int(nbytes)}
    write_json(d / "val" / "meta.json", meta)
    en_train = np.concatenate(list(tokenize_docs(tok, en_docs, eos)))
    en_train = np.tile(en_train, 4)
    write_stream(d / "en_train.bin", [en_train])
    print("fixtures ok:", {k: v["blocks"] for k, v in meta.items()}, "en_train tokens", len(en_train))


if __name__ == "__main__":
    main()
