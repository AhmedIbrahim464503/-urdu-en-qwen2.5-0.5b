# Bilingual (Urdu–English) Compact LLM — Qwen2.5-0.5B → Continual Pre-Training → Instruction Tuning

Semester group project. Read **[PLAN.md](PLAN.md)** first (requirements → implementation map, research findings, experiment design, compute plan, risks).

```
Qwen2.5-0.5B ──CPT (Urdu + 20-30 % English replay)──▶ CPT checkpoint ──SFT (ChatML, bilingual)──▶ chat model ──▶ Gradio demo / HF Hub
      │                                                                          ▲
      └───────────────────────────── direct SFT (ablation, Q2) ──────────────────┘
```

## Repository layout
| path | what |
|---|---|
| `urdu_llm/` | library: `text_clean` (normalise + quality filters), `dedup` (exact + MinHash-LSH + n-gram decontamination), `sources` (corpus readers incl. your Assignment-1 files), `blocks` (token streams, *nested* CPT arms), `judge`, `gen_metrics` |
| `scripts/00…10_*.py` | numbered pipeline stages (import Assignment-1 → tokenizer study → data → CPT → *vocabulary extension* → PPL → SFT → benchmarks → generate → judge → push → analyse) |
| `assets/a1_tokenizer/` | your Assignment-1 50 k Urdu BPE (merges are grafted onto Qwen's tokenizer by `03a_extend_vocab.py`) |
| `scripts/run_all.py` | resumable orchestrator for everything above |
| `configs/*.yaml` | all hyper-parameters (override with `--set key=value`) |
| `eval_data/` | 60 hand-written bilingual judge prompts (`build_judge_prompts.py` regenerates the JSONL) |
| `app/demo.py` | Gradio chat demo (also usable as a Hugging Face Space) |
| `notebooks/run_on_kaggle_colab.ipynb` | the notebook you actually run on a free GPU |
| `report/report_template.md` | 4–6 page report skeleton wired to the generated tables |
| `tests/` | 31 unit tests (cleaning incl. wikitext/boilerplate, dedup, decontamination, arms, judge parsing, Assignment-1 loader, vocabulary extension) |

## Quick start
1. **Assignment-1 corpus**: `python scripts/00_import_assignment1.py --src D:/Downloads/llm_assignment` (already done once; writes `data/assignment1/`, 132 MB: raw Wikipedia wikitext, news, and a UFAL sentence sample). Zip it and upload it as a **private** Kaggle/Colab dataset (licences: UFAL CC BY-NC-SA, news 'academic use'). Without it the pipeline falls back to public Urdu data only and says so in `data/cpt/stats.json`.
2. Open `notebooks/run_on_kaggle_colab.ipynb` on Kaggle/Colab (GPU), add secrets `HF_TOKEN` and `ANTHROPIC_API_KEY` (or `JUDGE_API_KEY`), run top to bottom.
   Or from a shell on a GPU machine:
   ```bash
   pip install -r requirements.txt
   python scripts/run_all.py --tier lite      --stages data cpt ppl sft gen bench analyze   # ~1 day-session dry run
   python scripts/run_all.py --tier standard  --stages data cpt ppl sft gen bench analyze   # the real thing
   python scripts/run_all.py --tier standard  --stages ext ppl sft gen bench analyze       # + vocabulary-extension arm (Assignment-1 BPE merges)
   python scripts/run_all.py --stages judge --provider anthropic --judge_model claude-sonnet-5-5
   ```
3. Tables + figures for the report: `results/report_tables.md`, `results/figures/*.png`.
4. Publish + demo: `python scripts/09_push_to_hub.py …`, `python app/demo.py --model <hf-repo>`.

### Local CPU smoke test (what was actually run on the dev laptop)
```bash
python -m pytest tests -q
python scripts/run_all.py --tier smoke --stages data cpt ppl sft gen analyze --arms 0.8
```

## LLM-as-a-Judge providers
| provider | flags | env |
|---|---|---|
| Anthropic | `--provider anthropic --judge_model <model>` | `ANTHROPIC_API_KEY` |
| OpenAI / Groq / OpenRouter / Gemini-compat / local vLLM / Ollama | `--provider openai --base_url <url>/v1 --judge_model <name>` | `JUDGE_API_KEY` |
Responses are cached in `results/judge/cache_*.jsonl` so re-runs are free and reproducible. Use the same judge for every model; keep the cache file with your submission.

## Reproducibility notes
* Seeds fixed (data 42, CPT 42, SFT 42/43); decoding is greedy; arms are nested (same Urdu blocks, same order).
* `train_info.json` / `log_history.json` per run record the config, tokens/s, peak memory, and loss curves.
* Data licences: FineWeb-2 (ODC-By), Wikipedia (CC-BY-SA), urdu-instruct (CC-BY-SA-4.0), Aya (Apache-2.0), Alpaca-cleaned (CC-BY-4.0), Dolly (CC-BY-SA-3.0), **XL-Sum (CC-BY-NC-SA)** and **alpaca_urdu_taco (research use)** → academic use only; say so on the model card.

## Published Models & Final Results (Verified)
- **CPT Base Model (HF Hub):** https://huggingface.co/AhmedIbrahim491/qwen2.5-0.5b-urdu-cpt
- **Chat Model v1 — Frozen-EOS LoRA (HF Hub, 988 MB):** https://huggingface.co/AhmedIbrahim491/qwen2.5-0.5b-urdu-en-chat
- **Final Chat Model v2 — EOS-Fixed LoRA (HF Hub, 988 MB):** https://huggingface.co/AhmedIbrahim491/qwen2.5-0.5b-urdu-en-chat-v2
- **Technical Report (6-page classic formal PDF):** [report/FINAL_REPORT_v2.pdf](report/FINAL_REPORT_v2.pdf) (HTML source: [report/FINAL_REPORT.html](report/FINAL_REPORT.html))
- **Auto-Generated Tables & Figures:** [results/report_tables.md](results/report_tables.md), `results/figures/*.png`, `results_v2/`
- **Live Gradio Demo (CPU-ready):** `python app/demo.py` (defaults to `AhmedIbrahim491/qwen2.5-0.5b-urdu-en-chat-v2`; includes always-visible prompt chips & 18-item Urdu/EN sidebar dropdown)
- **Team & Course:** Ahmed Ibrahim (`464503`) · Abdul Rafay (`466979`) · Zain Amjad (`480507`) — Course: **LLM**, Instructor: **Naima Altaf**

| Experiment | Key Outcome |
|---|---|
| **Q1 — CPT (`cpt_u80`, 80% UR / 20% EN, 25M tok, Full FT)** | Urdu val NLL **−43.0% [−43.9, −42.1]** · Urdu OOD Belebele NLL **−30.7% [−31.2, −30.3]** · English val NLL **+0.1% [−0.1, +0.3]** |
| **Vocab-Extension Ablation (`cpt_ext_u80`, +24k A1 merges)** | −46% tokens (13.6M vs 25.0M, 4.13h vs 6.73h); Urdu val BPB **0.797** (−38.3% vs base) |
| **Q2 v1 — SFT (`sft_from_cpt_u80` vs `sft_direct`, LoRA r64/α128)** | Eval loss **1.262 vs 1.319** · Judge overall **2.45 vs 2.18** · Pairwise **0.534 [0.458, 0.610]** (20W/24T/15L) · chrF++ **15.4 vs 14.2** (`hit_max=60/60` due to frozen `<|im_end|>`) |
| **Q2 v2 — EOS-Fixed SFT (`modules_to_save=[embed_tokens, lm_head]`)** | `sft_v2_from_cpt_u80`: **Judge `5.10/10` vs `3.82` Qwen-Instruct** (pairwise **`0.562`, 28W/11T/21L**, trans **`0.713`**, UR **`0.675`**) · `hit_max` **3/60** · `lang_adh` **99.2%** · `rep4` **0.039** · **chrF++ 33.7** (trans **41.7** vs **13.6**) · `eval_loss` **1.2423** · `0/0/0` leaks! |
| **v2 Direct Control (`sft_v2_direct`, no CPT)** | **Judge `4.50/10` vs `3.82` Qwen-Instruct** (pairwise **`0.579`, 27W/16T/17L**) · `hit_max` **0/60** · `lang_adh` **100.0%** · `rep4` **0.018** · chrF++ **32.3** (trans **37.6**) · `eval_loss` **1.2701** · `0/0/0` leaks! |
| **Verification** | **`pytest tests -q` → 31/31 passed** · Gradio UI build verified · Judge cache (`results/judge/cache_openai_gemini-2.5-flash.jsonl`) preserved · v2 isolated results in `results_v2/` |

## Known limitations
0.5B model → factual hallucinations, no safety tuning; Qwen's tokenizer uses ~3.14 tokens/word for Urdu (vs ~1.26 for English on parallel Belebele, 3.15× ratio of means); v1 frozen `<|im_end|>` embeddings caused 60/60 truncation (fixed in v2 via `modules_to_save=["embed_tokens", "lm_head"], ensure_weight_tying=True`); training full `136.1M` tied embeddings at `lr=2e-4` in v2 shifted English zero-shot log-likelihood scores (`arc_e` −7.5, `mmlu` −3.5, `hella` −3.4 across both arms — future fix: differential LR `1e-5` on embeddings or row-`151645`-only update); several Urdu benchmarks are near chance for 0.5B; 60 judge prompts yield wide CIs; `alpaca_urdu_taco` is machine-translated; `data/assignment1/` stays private via `.gitignore`.
