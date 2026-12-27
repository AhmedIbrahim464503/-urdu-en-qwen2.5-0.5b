#!/usr/bin/env python
"""Upload complete v2 model card, RESULTS.md, train_info.json, and eval JSON/JSONL files to Hugging Face Hub.

Reads HF_TOKEN strictly from the environment (never hardcode tokens!).
Usage (PowerShell):
  $env:HF_TOKEN="hf_YOUR_NEW_WRITE_TOKEN"
  python scripts/push_v2_metadata.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ID = os.environ.get("HF_REPO_ID", "AhmedIbrahim491/qwen2.5-0.5b-urdu-en-chat-v2")

FILES = [
    (ROOT / "results_v2" / "hf_card" / "README.md", "README.md"),
    (ROOT / "results_v2" / "hf_card" / "RESULTS.md", "RESULTS.md"),
    (ROOT / "runs" / "sft_v2" / "sft_v2_from_cpt_u80" / "train_info.json", "train_info.json"),
    (ROOT / "results_v2" / "bench" / "sft_v2_from_cpt_u80.json", "eval/bench_sft_v2_from_cpt_u80.json"),
    (ROOT / "results_v2" / "gen" / "sft_v2_from_cpt_u80.jsonl", "eval/gen_sft_v2_from_cpt_u80.jsonl"),
    (ROOT / "results_v2" / "bench" / "sft_v2_direct.json", "eval/bench_sft_v2_direct.json"),
    (ROOT / "results_v2" / "gen" / "sft_v2_direct.jsonl", "eval/gen_sft_v2_direct.jsonl"),
    (ROOT / "results_v2" / "judge" / "summary.json", "eval/judge_v2_summary.json"),
]


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("ERROR: Set HF_TOKEN in your environment first ($env:HF_TOKEN='hf_...').")
    from huggingface_hub import CommitOperationAdd, HfApi

    ops = []
    for src, dst in FILES:
        if not src.exists():
            sys.exit(f"ERROR: Missing required file: {src}")
        ops.append(CommitOperationAdd(path_in_repo=dst, path_or_fileobj=str(src)))

    api = HfApi(token=token)
    api.create_repo(REPO_ID, exist_ok=True)
    api.create_commit(
        repo_id=REPO_ID,
        operations=ops,
        commit_message="Add complete v2 model card, RESULTS.md, train_info.json, and eval files",
    )
    print(f"Uploaded {len(ops)} files -> https://huggingface.co/{REPO_ID}")


if __name__ == "__main__":
    main()
