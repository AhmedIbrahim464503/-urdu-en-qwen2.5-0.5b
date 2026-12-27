# v2 EOS-Fix Complete Evaluation Results

Controlled ablation comparing **v1 (LoRA, frozen `<|im_end|>`)** vs **v2 (LoRA + `modules_to_save=["embed_tokens", "lm_head"]`, `ensure_weight_tying=True`)** across both **Direct SFT** and **CPT+SFT (`cpt_u80`)**.

## Training Summary

| Run | GPU / Precision | Wall Time | `eval_loss` ↓ | Token Acc ↑ | Weight Tied After? | `<|im_end|>` Δ Norm |
|---|---:|---:|---:|---:|---|---:|
| v1 `sft_direct` | L4 / `bf16` | `66.7m` | `1.3192` | `67.39%` | Yes (frozen) | `0.0000` |
| v1 `sft_from_cpt_u80` | L4 / `bf16` | `66.6m` | `1.2618` | `68.55%` | Yes (frozen) | `0.0000` |
| v2 `sft_v2_direct` | L4 / `bf16` | `60.2m` | `1.2701` | `68.47%` | **True** | **`0.1792`** |
| v2 `sft_v2_from_cpt_u80` | L4 / `bf16` | `70.1m` | **`1.2423`** | **`68.75%`** | **True** | **`0.1697`** |

## LLM-as-a-Judge Scores (`openai/gemini-2.5-flash`, 60 Bilingual Prompts)

| Model | Overall (1–10) | Correctness | Fluency | Instr. Fol. | Lang. Cons. | QA | Summ. | Trans. | Urdu | English |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | `2.50 [1.83, 3.22]` | `2.03` | `2.25` | `1.70` | `3.28` | `2.80` | `3.70` | `1.00` | `1.20` | `3.80` |
| `qwen_instruct` | `3.82 [2.93, 4.75]` | `2.35` | `3.55` | `2.43` | `3.95` | `4.80` | **`5.35`** | `1.30` | `1.40` | `6.23` |
| v2 `sft_v2_direct` | `4.50 [3.62, 5.42]` | `2.67` | `4.05` | `3.27` | **`5.00`** | **`6.15`** | `3.85` | `3.50` | `2.33` | `6.67` |
| **v2 `sft_v2_from_cpt_u80`** | **`5.10 [4.18, 5.98]`** | **`2.87`** | **`4.23`** | **`3.45`** | `4.93` | **`6.15`** | `4.15` | **`5.00`** | **`2.97`** | **`7.23`** |

| Pairwise (A : B, both orders) | Score_A [95% CI] | W / T / L | Order Cons. | QA | Summ. | Trans. | Urdu | EN |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `sft_v2_from_cpt_u80 : qwen_instruct` | **`0.562 [0.458, 0.667]`** | **`28 / 11 / 21`** | `0.77` | `0.588` | `0.388` | **`0.713`** | **`0.675`** | `0.450` |
| `sft_v2_direct : qwen_instruct` | **`0.579 [0.475, 0.679]`** | **`27 / 16 / 17`** | `0.85` | `0.650` | `0.375` | **`0.713`** | **`0.708`** | `0.450` |
| `sft_v2_from_cpt_u80 : sft_v2_direct` | `0.492 [0.412, 0.575]` | `16 / 27 / 17` | `0.75` | `0.400` | `0.487` | **`0.588`** | **`0.542`** | `0.442` |

## Generation Metrics (60 Bilingual Prompts, Greedy + `rep_pen=1.1`)

| Model | `hit_max` ↓ | Avg Tok | Words | `lang_adh` ↑ | `foreign` ↓ | `rep4` ↓ | `chrF++` ↑ | Leaks *(FilterWhere/EĞİ/핮)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | `37/60` | `306.2` | `152.8` | `0.700` | `0.240` | `0.383` | `13.6` | `0/0/0` |
| `qwen_instruct` | `10/60` | `129.3` | `59.6` | `0.833` | `0.169` | `0.086` | `21.9` | `0/0/0` |
| v1 `sft_direct` | `60/60` | `400.0` | `197.4` | `0.900` | `0.092` | `0.471` | `14.2` | `18/6/1` |
| v1 `sft_from_cpt_u80` | `60/60` | `400.0` | `182.4` | `0.933` | `0.082` | `0.440` | `15.4` | `15/2/3` |
| v2 `sft_v2_direct` | **`0/60`** | **`62.3`** | **`29.6`** | **`1.000`** | **`0.006`** | **`0.018`** | `32.3` | **`0/0/0`** |
| v2 `sft_v2_from_cpt_u80` | **`3/60`** | `68.7` | `31.8` | **`0.992`** | **`0.007`** | `0.039` | **`33.7`** | **`0/0/0`** |

## Per-Task Breakdown

| Model | QA (`hit_max` / `lang` / `rep4`) | Summarization (`hit_max` / `lang` / `rep4` / `chrF++`) | Translation (`hit_max` / `lang` / `rep4` / `chrF++`) |
|---|---|---|---|
| `qwen_instruct` | `7/20` · `0.925` · `0.210` | `3/20` · `0.825` · `0.039` · `30.3` | `0/20` · `0.750` · `0.010` · `13.6` |
| v1 `sft_direct` | `20/20` · `0.975` · `0.33` | `20/20` · `1.000` · `0.39` · `17.7` | `20/20` · `0.72` · `0.70` · `10.8` |
| v1 `sft_from_cpt_u80` | `20/20` · `0.975` · `0.385` | `20/20` · `1.000` · `0.385` · `19.6` | `20/20` · `0.825` · `0.550` · `11.3` |
| v2 `sft_v2_direct` | **`0/20` · `1.000` · `0.04`** | **`0/20` · `1.000` · `0.01` · `26.9`** | **`0/20` · `1.000` · `0.00` · `37.6`** |
| v2 `sft_v2_from_cpt_u80` | `1/20` · `0.975` · `0.027` | `2/20` · `1.000` · `0.091` · `25.6` | **`0/20` · `1.000` · `0.000` · `41.7`** |

## Zero-Shot Benchmarks (`lm-evaluation-harness`, %)

| Model | `bel_ur` | `xnli_ur` | `piqa_ur` | `incl_ur` | `bel_en` | `piqa_en` | `hella` | `arc_e` | `arc_c` | `mmlu` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | `23.4` | `33.5` | `24.3` | `33.5` | `45.4` | `33.0` | `52.2` | `64.6` | `32.1` | `47.3` |
| `cpt_u80` | `24.6` | `33.5` | `21.4` | `31.5` | `38.0` | `30.1` | `50.5` | `65.7` | `33.2` | `45.7` |
| `qwen_instruct` | `28.2` | `33.3` | `26.2` | `34.4` | `50.1` | `35.9` | `52.5` | `66.0` | `33.4` | `45.9` |
| v1 `sft_direct` | `34.2` | `34.8` | `20.4` | `29.3` | `50.4` | `30.1` | `51.3` | `67.1` | `33.4` | `44.7` |
| v1 `sft_from_cpt_u80` | `29.7` | `34.9` | `22.3` | `28.4` | `47.9` | `31.1` | `50.4` | `67.3` | `32.9` | `44.3` |
| v2 `sft_v2_direct` | `32.0` | `33.8` | `20.4` | `30.4` | `47.7` | `26.2` | `47.7` | `59.5` | `32.3` | `41.5` |
| v2 `sft_v2_from_cpt_u80` | `29.7` | **`35.0`** | `22.3` | `29.8` | `45.2` | `32.0` | `47.0` | `59.8` | `32.3` | `40.8` |

## Key Findings

1. **EOS fix proven across both arms:** `hit_max` dropped `60/60 → 0/60` (`direct`) and `60/60 → 3/60` (`cpt`), leaked tokens dropped to `0/0/0`, and `chrF++` more than doubled (`14.2 → 32.3`, `15.4 → 33.7`).
2. **Identical English log-likelihood shift across both v2 arms:** `arc_e` (`−7.6` vs `−7.5`), `hella` (`−3.6` vs `−3.4`), `mmlu` (`−3.2` vs `−3.5`), isolating the drift to full-embedding updates at `lr=2e-4` rather than CPT.
3. **CPT vs Direct (v2):** `sft_v2_from_cpt_u80` wins on `eval_loss` (`1.2423` vs `1.2701`), token accuracy (`68.75%` vs `68.47%`), translation `chrF++` (`41.7` vs `37.6`), overall `chrF++` (`33.7` vs `32.3`), `xnli_ur` (`35.0` vs `33.8`), `piqa_ur` (`22.3` vs `20.4`), and `piqa_en` (`32.0` vs `26.2`). `sft_v2_direct` wins on `hit_max` (`0/60` vs `3/60`), `lang_adh` (`1.000` vs `0.992`), `rep4` (`0.018` vs `0.039`), `bel_ur` (`32.0` vs `29.7`), and `incl_ur` (`30.4` vs `29.8`).
