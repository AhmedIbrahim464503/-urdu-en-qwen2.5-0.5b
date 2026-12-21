#!/usr/bin/env python
"""End-to-end, resumable orchestrator.  Every stage is skipped when its output already exists, so after a Kaggle/Colab
disconnect simply run the same command again.

  python scripts/run_all.py --tier standard --stages data cpt ppl sft gen bench analyze
  python scripts/run_all.py --tier lite     --stages cpt ppl            # just the sweep
  python scripts/run_all.py --stages judge --provider anthropic --judge_model claude-sonnet-5-5
  python scripts/run_all.py --tier standard --stages ext      # vocabulary-extension ablation (Assignment-1 BPE merges)

Tiers (tokens per CPT arm; all arms identical except Urdu share).  Throughput numbers are rough T4-class estimates:
  smoke     0.2 M   CPU-friendly pipeline test
  lite     10 M     ~35-60 min / arm on a free T4
  standard 25 M     ~1.5-2.5 h / arm on a T4, ~25 min on an A100          <- recommended
  full     80 M     for an L4/A100 (or several Kaggle sessions)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from urdu_llm.common import BASE_MODEL, INSTRUCT_MODEL, ROOT, read_json

PY = sys.executable
TIERS = {
    "smoke":    dict(total_tokens=204_800,     eval_every=2,  per_device_bs=2, tps=4096,  docs=dict(fw2=300, wiki=100, fwe=200, wen=80)),
    "lite":     dict(total_tokens=10_000_000,  eval_every=40, per_device_bs=1, tps=65536, docs=dict(fw2=20000, wiki=5000, fwe=15000, wen=4000)),
    "standard": dict(total_tokens=25_000_000,  eval_every=50, per_device_bs=1, tps=65536, docs=dict(fw2=40000, wiki=8000, fwe=30000, wen=6000)),
    "full":     dict(total_tokens=80_000_000,  eval_every=100, per_device_bs="auto", tps=131072, docs=dict(fw2=110000, wiki=20000, fwe=90000, wen=15000)),
}
ARMS = [0.5, 0.7, 0.8, 0.9, 1.0]  # Urdu share of CPT tokens. 0.7/0.8 satisfy the assignment's 20-30 % English replay.


DRY = False


def run(cmd: list[str]):
    print("\n$", " ".join(str(c) for c in cmd), flush=True)
    if DRY:
        return
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT)
    if r.returncode != 0:
        sys.exit(f"stage failed: {' '.join(map(str, cmd))}")


def arm_name(s: float) -> str:
    return f"cpt_u{int(round(s*100))}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="standard", choices=list(TIERS))
    ap.add_argument("--stages", nargs="+", default=["data", "cpt", "ppl", "sft", "gen", "bench", "analyze"],
                    choices=["tok", "data", "cpt", "ext", "ppl", "sft", "gen", "bench", "judge", "analyze"])
    ap.add_argument("--arms", nargs="*", type=float, default=ARMS)
    ap.add_argument("--sft_seeds", nargs="*", type=int, default=[42])
    ap.add_argument("--final_arm", default=None, help="override automatic arm selection, e.g. cpt_u80")
    ap.add_argument("--provider", default="anthropic")
    ap.add_argument("--judge_model", default="claude-sonnet-5-5")
    ap.add_argument("--base_url", default=None)
    ap.add_argument("--method", default="full", choices=["full", "lora"])
    ap.add_argument("--data_dir", default=None, help="override CPT data dir (default data/cpt, or data/cpt_smoke for tier=smoke)")
    ap.add_argument("--ext_share", type=float, default=0.8, help="Urdu share (of the vanilla arm) used for the vocabulary-extended arm")
    ap.add_argument("--ext_merges", type=int, default=24000, help="how many Assignment-1 BPE merges to graft onto Qwen's tokenizer")
    ap.add_argument("--bench_limit", type=int, default=None)
    ap.add_argument("--dry_run", action="store_true", help="print the commands without executing them")
    args = ap.parse_args()
    global DRY
    DRY = args.dry_run
    T = TIERS[args.tier]
    st = set(args.stages)
    data_dir = args.data_dir or ("data/cpt_smoke" if args.tier == "smoke" else "data/cpt")
    runs_cpt = ROOT / "runs" / "cpt"
    suffix = "" if args.method == "full" else "_lora"
    lr_cpt = "3e-5" if args.method == "full" else "2e-4"

    if "tok" in st:
        run([PY, "scripts/00_tokenizer_study.py"])
    if "data" in st:
        if not (ROOT / data_dir / "stats.json").exists():
            d = T["docs"]
            run([PY, "scripts/01_prepare_cpt_data.py", "--set", f"out_dir={data_dir}", f"urdu.fineweb2_docs={d['fw2']}", f"urdu.wiki_docs={d['wiki']}",
                 f"english.fineweb_edu_docs={d['fwe']}", f"english.wiki_docs={d['wen']}"] + (["val.permille=200", "val.max_tokens_per_set=30000"] if args.tier == "smoke" else []))
        if not (ROOT / "data/sft/stats.json").exists():
            run([PY, "scripts/02_prepare_sft_data.py"])

    # ------------------------------------------------------------------ CPT sweep (research question 1)
    if "cpt" in st:
        for s in args.arms:
            n = arm_name(s) + suffix
            if (runs_cpt / n / "final" / "model.safetensors").exists():
                print(f"[skip] {n} already trained")
                continue
            run([PY, "scripts/03_train_cpt.py", "--set", f"name={n}", f"urdu_share={s}", f"total_tokens={T['total_tokens']}", f"data_dir={data_dir}",
                 f"method={args.method}", f"lr={lr_cpt}", f"eval_every_steps={T['eval_every']}", f"per_device_batch_size={T['per_device_bs']}",
                 f"tokens_per_step={T['tps']}"])

    # ------------------------------------------------------------------ perplexity before / after CPT
    if "ppl" in st:
        targets = [("base", BASE_MODEL)] + [(arm_name(s) + suffix, f"runs/cpt/{arm_name(s)+suffix}/final") for s in args.arms]
        for name, path in targets:
            if (ROOT / "results/ppl" / f"{name}.json").exists() or (name != "base" and not (ROOT / path).exists()):
                continue
            run([PY, "scripts/05_eval_ppl.py", "--model", path, "--name", name, "--data_dir", data_dir])

    # ------------------------------------------------------------------ vocabulary-extended arm (ablation)
    data_ext = data_dir + "_ext"
    ext_model = "runs/qwen_urdu_ext"
    ext_name = f"cpt_ext_u{int(round(args.ext_share*100))}"
    if "ext" in st:
        if not (ROOT / ext_model / "model.safetensors").exists():
            run([PY, "scripts/03a_extend_vocab.py", "--num_merges", args.ext_merges, "--out", ext_model] + (["--model", "runs/tiny_qwen", "--tokenizer_src", BASE_MODEL] if args.tier == "smoke" and (ROOT / "runs/tiny_qwen").exists() else []))
        if not (ROOT / data_ext / "stats.json").exists():
            run([PY, "scripts/01b_retokenize.py", "--src", data_dir, "--tokenizer", ext_model, "--out", data_ext])
        # data-matched budget: the extended arm sees exactly the same TEXT as the vanilla arm with the same Urdu share
        mb = None
        if (ROOT / data_ext / "stats.json").exists():
            mb = read_json(ROOT / data_ext / "stats.json")["matched_budgets"].get(str(args.ext_share))
        mb = mb or {"total_tokens_factor": 0.55, "urdu_share_ext": 0.65}
        t_ext = int(T["total_tokens"] * mb["total_tokens_factor"])
        tps_ext = max(2048, int(T["tps"] * mb["total_tokens_factor"]))
        if not (runs_cpt / ext_name / "final" / "model.safetensors").exists():
            run([PY, "scripts/03_train_cpt.py", "--set", f"name={ext_name}", f"model={ext_model}", f"urdu_share={mb['urdu_share_ext']:.4f}", f"total_tokens={t_ext}",
                 f"data_dir={data_ext}", "method=full", "lr=3e-5", f"eval_every_steps={T['eval_every']}", f"per_device_batch_size={T['per_device_bs']}", f"tokens_per_step={tps_ext}"])
        for name, path in (("ext_init", ext_model), (ext_name, f"runs/cpt/{ext_name}/final")):
            if not (ROOT / "results/ppl" / f"{name}.json").exists() and ((ROOT / path).exists() or DRY):
                run([PY, "scripts/05_eval_ppl.py", "--model", path, "--name", name, "--data_dir", data_ext])

    final = args.final_arm
    if not final and ({"sft", "gen", "bench", "judge"} & st):
        run([PY, "scripts/10_analyze.py"])  # (re)computes selected_arm.json from the perplexity results
        sel = ROOT / "results/selected_arm.json"
        final = read_json(sel)["arm"] if sel.exists() else arm_name(0.8) + suffix
    print("final CPT arm:", final)

    # ------------------------------------------------------------------ SFT (research question 2)
    sft_names = {}
    if "sft" in st:
        for seed in args.sft_seeds:
            tag = "" if seed == 42 else f"_s{seed}"
            for name, init in ((f"sft_direct{tag}", BASE_MODEL), (f"sft_from_{final}{tag}", f"runs/cpt/{final}/final")):
                if (ROOT / "runs/sft" / name / "final" / "model.safetensors").exists():
                    print(f"[skip] {name}")
                    continue
                run([PY, "scripts/04_train_sft.py", "--set", f"name={name}", f"init_model={init}", f"seed={seed}", f"method={args.method}",
                     f"lr={'2e-5' if args.method=='full' else '2e-4'}"] + (["--limit", "64", "--max_steps", "4"] if args.tier == "smoke" else []))

    if "sft" in st and "ext" in st or (("sft" in st) and (runs_cpt / ext_name / "final" / "model.safetensors").exists()):
        name = f"sft_from_{ext_name}"
        if not (ROOT / "runs/sft" / name / "final" / "model.safetensors").exists() and ((runs_cpt / ext_name / "final").exists() or DRY):
            run([PY, "scripts/04_train_sft.py", "--set", f"name={name}", f"init_model=runs/cpt/{ext_name}/final", "seed=42", f"method={args.method}",
                 f"lr={'2e-5' if args.method=='full' else '2e-4'}"] + (["--limit", "64", "--max_steps", "4"] if args.tier == "smoke" else []))
    systems = [("base", BASE_MODEL), ("qwen_instruct", INSTRUCT_MODEL), ("sft_direct", "runs/sft/sft_direct/final"),
               (f"sft_from_{final}", f"runs/sft/sft_from_{final}/final")]
    if (ROOT / "runs/sft" / f"sft_from_{ext_name}" / "final").exists():
        systems.append((f"sft_from_{ext_name}", f"runs/sft/sft_from_{ext_name}/final"))
    if "gen" in st:
        for name, path in systems:
            if (ROOT / "results/gen" / f"{name}.jsonl").exists() or (path.startswith("runs") and not (ROOT / path).exists()):
                continue
            run([PY, "scripts/07_generate.py", "--model", path, "--name", name] + (["--limit", "4", "--max_new_tokens", "24"] if args.tier == "smoke" else []))
    if "bench" in st:
        for name, path in systems + [(final, f"runs/cpt/{final}/final")]:
            if (ROOT / "results/bench" / f"{name}.json").exists() or (path.startswith("runs") and not (ROOT / path).exists()):
                continue
            run([PY, "scripts/06_eval_benchmarks.py", "--model", path, "--name", name] + (["--limit", str(args.bench_limit)] if args.bench_limit else []))
    if "judge" in st:
        names = [n for n, _ in systems if (ROOT / "results/gen" / f"{n}.jsonl").exists()]
        if not DRY and len(names) < 2:
            sys.exit("judge stage needs generations first: run  --stages gen  (found: %s)" % names)
        pairs = [f"sft_from_{final}:sft_direct", f"sft_from_{final}:qwen_instruct", f"sft_direct:qwen_instruct", f"sft_from_{final}:base"]
        pairs += [f"sft_from_{ext_name}:sft_from_{final}", f"sft_from_{ext_name}:qwen_instruct"]
        pairs = [p for p in pairs if all(x in names for x in p.split(":"))]
        run([PY, "scripts/08_judge.py", "--provider", args.provider, "--judge_model", args.judge_model, "--models", *names, "--pairs", *pairs]
            + (["--base_url", args.base_url] if args.base_url else []))
    if "analyze" in st:
        run([PY, "scripts/10_analyze.py"])


if __name__ == "__main__":
    main()
