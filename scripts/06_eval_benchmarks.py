#!/usr/bin/env python
"""Third evaluation dimension: standard downstream benchmarks via lm-evaluation-harness (log-likelihood, 0-shot).

Urdu : belebele_urd_Arab (reading comprehension), xnli_ur (NLI), global_piqa_parallel_cloze_urd_arab (physical commonsense),
       include_base_44_urdu (regional-knowledge MCQ)
English: belebele_eng_Latn, global_piqa_parallel_cloze_eng_latn (the *parallel* English version of the Urdu PIQA),
       hellaswag, arc_easy, arc_challenge, mmlu
These measure (i) Urdu gains and (ii) English forgetting on the same footing for every model.  Note: a 0.5B model is
close to chance on several Urdu MCQ tasks, so differences there are small and need the reported standard errors.

  python scripts/06_eval_benchmarks.py --model runs/sft/sft_from_cpt_u75/final --name sft_from_cpt_u75
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from urdu_llm.common import ROOT, torch_device_and_dtype, write_json

URDU_TASKS = ["belebele_urd_Arab", "xnli_ur", "global_piqa_parallel_cloze_urd_arab", "include_base_44_urdu"]
ENGLISH_TASKS = ["belebele_eng_Latn", "global_piqa_parallel_cloze_eng_latn", "hellaswag", "arc_easy", "arc_challenge", "mmlu"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tasks", nargs="*", default=URDU_TASKS + ENGLISH_TASKS)
    ap.add_argument("--limit", type=int, default=None, help="debug: examples per task")
    ap.add_argument("--batch_size", default="auto")
    ap.add_argument("--out_dir", default=str(ROOT / "results" / "bench"))
    args = ap.parse_args()

    import lm_eval
    from lm_eval.models.huggingface import HFLM

    device, dtype = torch_device_and_dtype()
    path = str(ROOT / args.model) if (ROOT / args.model).exists() else args.model
    lm = HFLM(pretrained=path, dtype=str(dtype).replace("torch.", ""), device=device,
              batch_size=args.batch_size if args.batch_size == "auto" else int(args.batch_size))
    t0 = time.time()
    out = lm_eval.simple_evaluate(model=lm, tasks=args.tasks, num_fewshot=0, limit=args.limit, log_samples=False)
    summary = {}
    for task, r in out["results"].items():
        summary[task] = {k: v for k, v in r.items() if isinstance(v, (int, float))}
    write_json(Path(args.out_dir) / f"{args.name}.json",
               {"model": args.model, "seconds": round(time.time() - t0, 1), "limit": args.limit, "results": summary})
    for t, r in summary.items():
        acc = r.get("acc,none", r.get("acc_norm,none"))
        print(f"{args.name:>22} {t:<45} acc={acc}")


if __name__ == "__main__":
    main()
