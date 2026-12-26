#!/usr/bin/env python
"""Stage 2a (optional ablation arm): extend Qwen2.5's vocabulary with the Assignment-1 Urdu BPE merges.

  python scripts/03a_extend_vocab.py --num_merges 24000 --out runs/qwen_urdu_ext
  python scripts/01_prepare_cpt_data.py --set tokenizer=runs/qwen_urdu_ext out_dir=data/cpt_ext      # re-tokenise the same corpus
  python scripts/03_train_cpt.py --set name=cpt_ext_u80 model=runs/qwen_urdu_ext data_dir=data/cpt_ext urdu_share=0.8

The new embedding rows are initialised with the mean embedding of the original sub-tokens (Chinese-LLaMA-style), so the model
starts close to the unextended one; CPT then teaches it to use the new tokens. Because tokenisers differ, compare arms with
bits-per-byte (not token perplexity). Token budgets are compute-matched: the same number of tokens covers ~2.5x more Urdu text.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from urdu_llm import vocab_ext as V
from urdu_llm.common import BASE_MODEL, ROOT, write_json
from urdu_llm.text_clean import normalize_urdu

OTHER_TEXTS = [
    "The quick brown fox jumps over the lazy dog. Machine learning models are trained on large datasets.",
    "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n# 12345 + 67890 = 80235",
    "Translate to Urdu: The library opens at nine o'clock every morning!",
    "Les modèles de langage sont entraînés sur de grandes quantités de données. Größe, naïve café.",
    "今天天气很好，我们去公园散步。人工智能正在改变世界。 😀🚀 https://example.com/a?b=1&c=2",
    "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n4<|im_end|>",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--tokenizer_src", default=None, help="HF id/path of the tokenizer to extend (default: --model); lets tests use a tiny model")
    ap.add_argument("--a1_tokenizer", default=str(ROOT / "assets" / "a1_tokenizer" / "tokenizer.json"))
    ap.add_argument("--num_merges", type=int, default=24000, help="how many of the first (most frequent) Assignment-1 merges to graft")
    ap.add_argument("--out", default=str(ROOT / "runs" / "qwen_urdu_ext"))
    ap.add_argument("--tokenizer_only", action="store_true", help="skip loading model weights (analysis / CI)")
    args = ap.parse_args()
    out = Path(args.out)

    # ---- tokenizer ------------------------------------------------------------------------------
    from huggingface_hub import snapshot_download

    tok_dir = Path(snapshot_download(args.tokenizer_src or args.model, allow_patterns=["tokenizer*", "vocab.json", "merges.txt", "*.jinja", "special_tokens_map.json", "added_tokens.json"]))
    orig = AutoTokenizer.from_pretrained(tok_dir)
    qj = json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8"))
    new_json, info = V.extend_tokenizer_json(qj, args.a1_tokenizer, args.num_merges)
    ext = V.load_hf_tokenizer_from_json(new_json, tok_dir, out)
    print("extension:", info["report"])

    # ---- verification (fertility on parallel text + invariance checks) ----------------------------------
    from datasets import load_dataset

    ur = load_dataset("facebook/belebele", "urd_Arab", split="test")
    seen, urdu = set(), []
    for r in ur:
        if r["link"] not in seen:
            seen.add(r["link"])
            urdu.append(normalize_urdu(r["flores_passage"]))
    urdu_extra = ["پاکستان کا دارالحکومت اسلام آباد ہے۔", "میں کل لاہور جا رہا ہوں! کیا آپ بھی آئیں گے؟", "عمر ۲۵ سال، فون: 0300-1234567, COVID-19 کا ٹیکہ"]
    rep = {
        "args": vars(args),
        "extension": info["report"],
        "fertility_belebele_urdu": {"original": V.fertility(orig, urdu), "extended": V.fertility(ext, urdu)},
        "verification": V.verify_extension(orig, ext, urdu + urdu_extra, OTHER_TEXTS),
    }
    rep["token_reduction_urdu"] = 1 - rep["fertility_belebele_urdu"]["extended"]["tokens"] / rep["fertility_belebele_urdu"]["original"]["tokens"]
    print(json.dumps({k: rep[k] for k in ("fertility_belebele_urdu", "verification", "token_reduction_urdu")}, ensure_ascii=False, indent=1)[:1800])
    assert not rep["verification"]["roundtrip_failures"], "decode(encode(x)) != x for some text"
    assert not rep["verification"]["non_urdu_texts_changed"], "English/code tokenisation changed - extension is unsafe"
    assert rep["verification"]["special_token_ids_unchanged"]
    write_json(out / "extension_report.json", rep)
    if args.tokenizer_only:
        return

    # ---- model: resize embeddings and initialise the new rows --------------------------------------------
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    old_rows = model.get_input_embeddings().weight.shape[0]
    n_total = len(ext)
    new_rows = ((max(n_total, old_rows) + 63) // 64) * 64
    model.resize_token_embeddings(new_rows, mean_resizing=False)
    V.init_new_embeddings(model, orig, info["added"])
    # padding rows between the last real id and new_rows -> mean embedding, so they never produce NaN/garbage logits
    with torch.no_grad():
        emb = model.get_input_embeddings().weight
        emb[n_total:] = emb[:old_rows].mean(0)
    assert model.config.vocab_size == new_rows
    model.to(torch.bfloat16)  # Qwen's native dtype; CPT loads it back as fp32 master weights
    model.save_pretrained(out, safe_serialization=True)
    print(f"model saved -> {out}  (embedding rows {old_rows} -> {new_rows}, +{(new_rows-old_rows)*model.config.hidden_size/1e6:.1f}M params)")


if __name__ == "__main__":
    main()
