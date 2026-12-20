#!/usr/bin/env python
"""LLM-as-a-Judge evaluation over the 60 bilingual prompts.

 1. Absolute, reference-guided rubric scores (correctness / fluency / instruction following / language consistency / overall)
    for every model in --models.
 2. Pairwise comparisons for --pairs "A:B ..." with BOTH answer orders (position-bias control).
    pair score for A = mean of (win=1, tie=.5, loss=0) over the two orders.
 3. Judge-free metrics (language adherence, code-switching, repetition, chrF++).
 4. Writes results/judge/summary.json (+ a CSV audit sheet for human validation of the judge).

  export ANTHROPIC_API_KEY=...        # or: JUDGE_API_KEY=... with --provider openai --base_url ...
  python scripts/08_judge.py --provider anthropic --judge_model claude-sonnet-5-5 \
      --models base qwen_instruct sft_direct sft_from_cpt_u75 \
      --pairs sft_from_cpt_u75:sft_direct sft_from_cpt_u75:qwen_instruct
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from urdu_llm.common import ROOT, read_jsonl, write_json
from urdu_llm.gen_metrics import row_metrics
from urdu_llm.judge import ABS_SYSTEM, PAIR_SYSTEM, JudgeClient, abs_user_prompt, pair_user_prompt, parse_abs, parse_pair

DIMS = ["correctness", "fluency", "instruction_following", "language_consistency", "overall"]


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return [float("nan")] * 3
    rng = np.random.RandomState(seed)
    means = np.array([x[rng.randint(0, len(x), len(x))].mean() for _ in range(n)])
    return [float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="anthropic", choices=["anthropic", "openai", "mock"])
    ap.add_argument("--judge_model", default="claude-sonnet-5-5")
    ap.add_argument("--base_url", default=None)
    ap.add_argument("--models", nargs="+", required=True, help="names of results/gen/<name>.jsonl")
    ap.add_argument("--pairs", nargs="*", default=[], help="A:B (A is the model of interest)")
    ap.add_argument("--gen_dir", default=str(ROOT / "results" / "gen"))
    ap.add_argument("--out_dir", default=str(ROOT / "results" / "judge"))
    ap.add_argument("--audit_n", type=int, default=30)
    ap.add_argument("--sleep", type=float, default=0.0)
    args = ap.parse_args()

    out = Path(args.out_dir)
    judge = JudgeClient(args.provider, args.judge_model, out / f"cache_{args.provider}_{args.judge_model}.jsonl", args.base_url, sleep=args.sleep)
    gens = {m: {r["id"]: r for r in read_jsonl(Path(args.gen_dir) / f"{m}.jsonl")} for m in args.models}
    for a, b in (p.split(":") for p in args.pairs):
        for m in (a, b):
            if m not in gens:
                gens[m] = {r["id"]: r for r in read_jsonl(Path(args.gen_dir) / f"{m}.jsonl")}

    summary = {"judge": {"provider": args.provider, "model": args.judge_model}, "absolute": {}, "pairwise": {}, "free_metrics": {}}

    # ---------------- 1. absolute rubric ------------------------------------------------------------
    per_item = {}
    for m, rows in gens.items():
        scores, fm = [], []
        for pid, r in rows.items():
            s = judge.complete_parsed(ABS_SYSTEM, abs_user_prompt(r, r["response"]), parse_abs)
            per_item[(m, pid)] = s
            if s is None:
                print(f"!! unparsable judge output: {m}/{pid}", file=sys.stderr)
                continue
            scores.append({"id": pid, "task": r["task"], "lang": r["expected_lang"], **s})
            fm.append({"id": pid, "task": r["task"], "lang": r["expected_lang"], **row_metrics(r)})

        def block(sel):
            sub = [x for x in scores if sel(x)]
            return {"n": len(sub), **{d: boot_ci([x[d] for x in sub]) for d in DIMS}} if sub else None

        summary["absolute"][m] = {
            "all": block(lambda x: True),
            **{f"task={t}": block(lambda x, t=t: x["task"] == t) for t in ("qa", "summarization", "translation")},
            **{f"lang={l}": block(lambda x, l=l: x["lang"] == l) for l in ("ur", "en")},
        }

        def fblock(sel):
            sub = [x for x in fm if sel(x)]
            if not sub:
                return None
            keys = ["lang_adherence", "foreign_script_frac", "repetition_4gram", "hit_max", "empty", "n_words"]
            d = {k: float(np.mean([float(x[k]) for x in sub])) for k in keys}
            ch = [x["chrf"] for x in sub if "chrf" in x]
            if ch:
                d["chrf"] = float(np.mean(ch))
            d["n"] = len(sub)
            return d

        summary["free_metrics"][m] = {
            "all": fblock(lambda x: True),
            **{f"task={t}": fblock(lambda x, t=t: x["task"] == t) for t in ("qa", "summarization", "translation")},
            **{f"lang={l}": fblock(lambda x, l=l: x["lang"] == l) for l in ("ur", "en")},
        }
        a = summary["absolute"][m]["all"]
        print(f"{m:>24}  overall={a['overall'][0]:.2f} [{a['overall'][1]:.2f},{a['overall'][2]:.2f}]  correctness={a['correctness'][0]:.2f}")

    # ---------------- 2. pairwise, both orders ---------------------------------------------------------
    audit = []
    for pair in args.pairs:
        A, B = pair.split(":")
        ids = [i for i in gens[A] if i in gens[B]]
        vals, agree, rec = [], 0, []
        for pid in ids:
            item = gens[A][pid]
            ra, rb = gens[A][pid]["response"], gens[B][pid]["response"]
            w1 = judge.complete_parsed(PAIR_SYSTEM, pair_user_prompt(item, ra, rb), parse_pair)  # A shown first
            w2 = judge.complete_parsed(PAIR_SYSTEM, pair_user_prompt(item, rb, ra), parse_pair)  # B shown first
            if w1 is None or w2 is None:
                continue
            s1 = {"A": 1.0, "tie": 0.5, "B": 0.0}[w1]
            s2 = {"B": 1.0, "tie": 0.5, "A": 0.0}[w2]  # in order 2 the answer shown as "B" is model A
            vals.append((s1 + s2) / 2)
            agree += int(abs(s1 - s2) < 1e-9)
            rec.append({"id": pid, "task": item["task"], "lang": item["expected_lang"], "score": (s1 + s2) / 2})
            audit.append((pair, item, ra, rb, w1))
        v = np.array(vals)
        by = lambda f: [r["score"] for r in rec if f(r)]  # noqa: E731
        summary["pairwise"][pair] = {
            "n": len(vals), "score_A": boot_ci(v), "wins": int((v > 0.5).sum()), "ties": int((v == 0.5).sum()), "losses": int((v < 0.5).sum()),
            "order_consistency": agree / max(len(vals), 1),
            **{f"task={t}": boot_ci(by(lambda r, t=t: r["task"] == t)) for t in ("qa", "summarization", "translation")},
            **{f"lang={l}": boot_ci(by(lambda r, l=l: r["lang"] == l)) for l in ("ur", "en")},
        }
        p = summary["pairwise"][pair]
        print(f"{pair:>40}  score_A={p['score_A'][0]:.3f} [{p['score_A'][1]:.3f},{p['score_A'][2]:.3f}] W/T/L={p['wins']}/{p['ties']}/{p['losses']} order-consistency={p['order_consistency']:.2f}")

    # ---------------- 3. human-audit sheet ---------------------------------------------------------------
    rnd = random.Random(0)
    rnd.shuffle(audit)
    with open(out / "human_audit_sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["pair", "id", "task", "prompt", "reference", "response_1", "response_2", "judge_winner(1/2/tie)", "human_winner(1/2/tie)"])
        for pair, item, ra, rb, w1 in audit[: args.audit_n]:
            swap = rnd.random() < 0.5  # humans see the two answers in random order, like the judge does
            r1, r2 = (rb, ra) if swap else (ra, rb)
            jw = {"A": "2" if swap else "1", "B": "1" if swap else "2", "tie": "tie"}[w1]
            w.writerow([pair, item["id"], item["task"], item["prompt"], item.get("reference") or "", r1, r2, jw, ""])
    write_json(out / "summary.json", summary)
    print("api calls made:", judge.calls, "->", out / "summary.json")


if __name__ == "__main__":
    main()
