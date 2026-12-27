#!/usr/bin/env python
"""Upload merged checkpoints (and LoRA adapters, if any) to the Hugging Face Hub with an auto-generated model card.

  export HF_TOKEN=hf_xxx            # a *write* token; never commit it
  python scripts/09_push_to_hub.py --model_dir runs/sft/sft_from_cpt_u75/final --repo_id <user>/qwen2.5-0.5b-urdu-en-chat
  python scripts/09_push_to_hub.py --model_dir runs/cpt/cpt_u75/final         --repo_id <user>/qwen2.5-0.5b-urdu-cpt   # base CPT
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from urdu_llm.common import ROOT, SYSTEM_PROMPT


def card(repo_id: str, kind: str, extra: str) -> str:
    return f"""---
language: [ur, en]
license: apache-2.0
base_model: Qwen/Qwen2.5-0.5B
library_name: transformers
pipeline_tag: text-generation
tags: [urdu, bilingual, continual-pretraining, sft, qwen2.5, chatml]
datasets: [HuggingFaceFW/fineweb-2, HuggingFaceFW/fineweb-edu, wikimedia/wikipedia, large-traversaal/urdu-instruct, CohereLabs/aya_dataset, yahma/alpaca-cleaned]
---
# {repo_id}

{kind}. Built from **Qwen/Qwen2.5-0.5B** for a university semester project (Urdu-English compact LLM).

## Pipeline
1. **Continual pre-training (CPT)** on cleaned/deduplicated Urdu text (own Assignment-1 corpus + FineWeb-2 `urd_Arab` + Urdu Wikipedia)
   mixed with an English replay buffer (FineWeb-Edu + Wikipedia) to limit catastrophic forgetting.
2. **Supervised fine-tuning (SFT)** with the ChatML template on a bilingual instruction mixture (assistant-only loss).

## Usage
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("{repo_id}")
model = AutoModelForCausalLM.from_pretrained("{repo_id}")
msgs = [{{"role": "system", "content": {json.dumps(SYSTEM_PROMPT)}}},
        {{"role": "user", "content": "پاکستان کا دارالحکومت کون سا شہر ہے؟"}}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
print(tok.decode(model.generate(ids, max_new_tokens=128, repetition_penalty=1.1)[0][ids.shape[1]:], skip_special_tokens=True))
```

## Limitations
0.5B parameters: factual errors and hallucinations are common, especially in Urdu; not safety-tuned; Qwen's tokenizer needs
~3.14 tokens per Urdu word (vs ~1.26 for English on parallel Belebele, 3.15x ratio of means), which limits effective context for Urdu.

{extra}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--repo_id", required=True)
    ap.add_argument("--adapter_dir", default=None, help="optional LoRA adapter folder to upload under /adapter")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--kind", default="Bilingual Urdu-English chat model (CPT + SFT)")
    ap.add_argument("--results", default=None, help="optional markdown file with evaluation tables to embed in the card")
    args = ap.parse_args()

    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("Set HF_TOKEN (write token) first.")
    api = HfApi(token=token)
    api.create_repo(args.repo_id, private=args.private, exist_ok=True)
    mdir = Path(args.model_dir) if Path(args.model_dir).exists() else ROOT / args.model_dir
    extra = Path(args.results).read_text(encoding="utf-8") if args.results else ""
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "README.md").write_text(card(args.repo_id, args.kind, extra), encoding="utf-8")
        api.upload_file(path_or_fileobj=str(Path(td) / "README.md"), path_in_repo="README.md", repo_id=args.repo_id)
    api.upload_folder(folder_path=str(mdir), repo_id=args.repo_id, ignore_patterns=["checkpoints/*", "*.pt", "optimizer*"])
    if args.adapter_dir:
        api.upload_folder(folder_path=args.adapter_dir, path_in_repo="adapter", repo_id=args.repo_id)
    print("uploaded ->", f"https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
