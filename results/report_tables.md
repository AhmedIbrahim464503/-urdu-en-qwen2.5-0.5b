# Auto-generated results tables

## 1. Dataset statistics
### 1.1 CPT corpus cleaning funnel
| source | raw docs | after clean/filter | pass rate | after token cap | top reject reasons |
|---|---|---|---|---|---|
| a1_wikipedia | 16185 | 13498 | 83.4% | 13498 | too_short_chars:2305, low_arabic_script:233, residual_markup:81, too_few_words:3 |
| a1_news | 2398 | 2342 | 97.7% | 2342 | dup_5gram:45, dup_lines:4, too_short_chars:3, low_arabic_script:1, too_few_words |
| a1_ufal | 75000 | 74962 | 99.9% | 13301 | too_short_chars:18, dup_5gram:7, top_3gram:6, top_2gram:6, low_arabic_script:1 |
| fineweb2_ur | 40000 | 39600 | 99.0% | 9166 | dup_5gram:384, low_arabic_script:7, top_3gram:4, replacement_chars:3, too_short_ |
| wiki_ur | 8000 | 5694 | 71.2% | 5694 | too_short_chars:1792, top_2gram:158, top_3gram:119, too_few_words:98, not_urdu_f |
| wiki_en | 6000 | 5232 | 87.2% | 5232 | too_few_words:387, too_short_chars:149, dup_5gram:104, top_3gram:62, top_2gram:5 |
| fineweb_edu_en | 30000 | 29855 | 99.5% | 29855 | dup_5gram:102, replacement_chars:9, too_few_words:9, top_3gram:8, low_latin_scri |

Final **ur** training stream - tokens per source: `a1_wikipedia` 6.10M (17%), `a1_ufal` 5.24M (15%), `wiki_ur` 8.17M (23%), `fineweb2_ur` 13.14M (38%), `a1_news` 2.30M (7%).

Final **en** training stream - tokens per source: `fineweb_edu_en` 27.94M (90%), `wiki_en` 3.13M (10%).

Boilerplate removal (`a1_news`): ary: 5 distinct lines / 1566 occurrences; bbc_urdu: 3 distinct lines / 206 occurrences; express: 54 distinct lines / 4745 occurrences; jang: 167 distinct lines / 4403 occurrences; dawn: 0 distinct lines / 0 occurrences.

| lang | docs in | exact dup | near dup | decontaminated | train docs | train tokens | avg words/doc |
|---|---|---|---|---|---|---|---|
| ur | 44001 | 35 | 224 | 189 | 42355 | 34.95M | 267 |
| en | 35087 | 4 | 2 | 191 | 33861 | 31.07M | 695 |

Tokenizer fertility (Qwen2.5): Urdu **3.136** tokens/word vs English **1.357**.

| validation set | docs | tokens | 1024-blocks |
|---|---|---|---|
| val_ur_a1_wikipedia | 418 | 200683 | 195 |
| val_ur_a1_news | 74 | 87241 | 85 |
| val_ur_fineweb2 | 535 | 402620 | 393 |
| val_ur_wiki | 171 | 263699 | 257 |
| val_en_wiki | 130 | 59018 | 57 |
| val_en_fineweb_edu | 899 | 400249 | 390 |
| ood_ur_belebele | 488 | 153323 | 149 |
| ood_en_belebele | 488 | 48705 | 47 |

### 1.2 SFT mixture
| source | raw | kept | dropped (reason:count) |
|---|---|---|---|
| urdu_instruct | 19792 | 18000 | codeswitched_response:1096, lang_mismatch:690, decontaminated:3, empty:3 |
| aya_ur | 654 | 583 | too_long:47, codeswitched_response:6, lang_mismatch:11, duplicate:7 |
| alpaca_urdu_taco | 6074 | 6000 | lang_mismatch:36, codeswitched_response:28, empty:9, decontaminated:1 |
| xlsum_ur | 1500 | 1500 |  |
| alpaca_cleaned | 8010 | 8000 | empty:6, decontaminated:4 |
| dolly | 3070 | 3000 | too_long:68, empty:2 |
| aya_en | 2054 | 2000 | empty:5, duplicate:35, too_long:13, decontaminated:1 |
| xlsum_en | 923 | 923 |  |

Train examples: **39980**; by prompt language {'ur': 22973, 'en': 14789, 'mixed': 2183, 'other': 35}; by task {'sentiment': 1603, 'general': 19863, 'qa': 3091, 'translation': 3795, 'summarization': 2387, 'ethics': 3421, 'generation': 2220, 'reasoning': 1827, 'classification': 1773}; validation 600.

## 1.3 CPT runs
| run | Urdu share | method | tokens | steps | tok/s | peak GPU GB | wall h |
|---|---|---|---|---|---|---|---|
| cpt_u50 | 0.5 | full | 25.0M | 381 | 1037.0 | 11.89 | 6.70 |
| cpt_ext_u80 | 0.6321 | full | 13.6M | 390 | 913.2 | 12.35 | 4.13 |
| cpt_u70 | 0.7 | full | 25.0M | 381 | 985.8 | 11.89 | 7.04 |
| cpt_u80 | 0.8 | full | 25.0M | 381 | 1032.1 | 11.89 | 6.73 |

## 2. Perplexity / bits-per-byte (held-out)
| model | ood_en_belebele<br>PPL / BPB | ood_ur_belebele<br>PPL / BPB | val_en_fineweb_edu<br>PPL / BPB | val_en_wiki<br>PPL / BPB | val_ur_a1_news<br>PPL / BPB | val_ur_a1_wikipedia<br>PPL / BPB | val_ur_fineweb2<br>PPL / BPB | val_ur_wiki<br>PPL / BPB |
|---|---|---|---|---|---|---|---|---|
| base | 19.79 / 0.880 | 15.16 / 1.456 | 15.75 / 0.842 | 13.91 / 0.941 | 12.89 / 1.369 | 5.35 / 0.959 | 14.11 / 1.407 | 12.02 / 1.322 |
| cpt_u50 | 20.59 / 0.891 | 6.97 / 1.040 | 15.83 / 0.843 | 11.72 / 0.879 | 4.79 / 0.839 | 1.48 / 0.223 | 5.65 / 0.920 | 5.52 / 0.908 |
| cpt_ext_u80 | 21.07 / 0.899 | 154.59 / 1.079 | 15.98 / 0.852 | 12.29 / 0.898 | 59.99 / 0.857 | 2.05 / 0.216 | 91.57 / 0.947 | 67.26 / 0.956 |
| cpt_u70 | 20.74 / 0.893 | 6.68 / 1.017 | 15.96 / 0.846 | 12.12 / 0.891 | 4.50 / 0.806 | 1.45 / 0.213 | 5.35 / 0.891 | 5.24 / 0.881 |
| cpt_u80 | 20.84 / 0.895 | 6.57 / 1.008 | 16.09 / 0.848 | 12.37 / 0.899 | 4.40 / 0.794 | 1.44 / 0.210 | 5.23 / 0.879 | 5.13 / 0.870 |
| ext_init | 19.85 / 0.882 | 16693.43 / 2.081 | 16.24 / 0.857 | 14.01 / 0.945 | 11882.09 / 1.964 | 180.27 / 1.562 | 14179.78 / 2.004 | 9501.44 / 2.081 |

| model | ur_val PPL / BPB | ur_ood PPL / BPB | en_val PPL / BPB | en_ood PPL / BPB |
|---|---|---|---|---|
| base | 10.93 / 1.291 | 15.16 / 1.456 | 15.51 / 0.853 | 19.79 / 0.880 |
| cpt_u50 | 4.17 / 0.771 | 6.97 / 1.040 | 15.23 / 0.847 | 20.59 / 0.891 |
| cpt_ext_u80 | 30.78 / 0.797 | 154.59 / 1.079 | 15.46 / 0.857 | 21.07 / 0.899 |
| cpt_u70 | 3.98 / 0.746 | 6.68 / 1.017 | 15.41 / 0.851 | 20.74 / 0.893 |
| cpt_u80 | 3.91 / 0.736 | 6.57 / 1.008 | 15.56 / 0.854 | 20.84 / 0.895 |
| ext_init | 4103.84 / 1.934 | 16693.43 / 2.081 | 15.94 / 0.867 | 19.85 / 0.882 |

**Relative change in held-out NLL vs the untouched base model** (negative = better; paired bootstrap 95 % CI over blocks):

| model | Urdu val | Urdu OOD (Belebele/FLORES) | English val | English OOD |
|---|---|---|---|---|
| cpt_u50 | -40.3% [-41.3, -39.3] | -28.6% [-29.0, -28.2] | -0.7% [-0.9, -0.4] | +1.3% [+1.1, +1.5] |
| cpt_ext_u80 | -38.3% (BPB, no CI) | -25.9% (BPB, no CI) | +0.5% (BPB, no CI) | +2.2% (BPB, no CI) |
| cpt_u70 | -42.2% [-43.2, -41.3] | -30.1% [-30.6, -29.7] | -0.2% [-0.5, -0.0] | +1.6% [+1.3, +1.8] |
| cpt_u80 | -43.0% [-43.9, -42.1] | -30.7% [-31.2, -30.3] | +0.1% [-0.1, +0.3] | +1.7% [+1.5, +1.9] |
| ext_init | +49.9% (BPB, no CI) | +42.9% (BPB, no CI) | +1.6% (BPB, no CI) | +0.2% (BPB, no CI) |

### 2.1 Vocabulary-extension ablation (Assignment-1 BPE merges grafted onto Qwen's tokenizer)
| model | Urdu val BPB | Urdu OOD BPB | English val BPB | English OOD BPB | train tokens | tok/s | wall h |
|---|---|---|---|---|---|---|---|
| base | 1.291 | 1.456 | 0.853 | 0.880 | - | - | - |
| cpt_u80 | 0.736 | 1.008 | 0.854 | 0.895 | 25.0M | 1032.1 | 6.73 |
| ext_init | 1.934 | 2.081 | 0.867 | 0.882 | - | - | - |
| cpt_ext_u80 | 0.797 | 1.079 | 0.857 | 0.899 | 13.6M | 913.2 | 4.13 |

*Bits-per-byte is tokenizer-independent; `ext_init` = extended model before any training (embedding-initialisation quality). The extended arm is data-matched: it reads the same text as the vanilla arm with fewer tokens (see `01b_retokenize.py`).*

**Selected CPT arm: `cpt_u80`** (min Urdu-val BPB s.t. English-val BPB regression <= 3 % among 70-80 % Urdu arms).

## 3. Downstream benchmarks (0-shot, log-likelihood; accuracy %, ± stderr)
| model | arc_challenge | arc_easy | belebele_eng_Latn | belebele_urd_Arab | global_piqa_parallel_cloze_eng_latn | global_piqa_parallel_cloze_urd_arab | hellaswag | include_base_44_urdu | mmlu | xnli_ur |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 32.1 ± 1.4 | 64.6 ± 1.0 | 45.4 ± 1.7 | 23.4 ± 1.4 | 33.0 ± 4.7 | 24.3 ± 4.2 | 52.2 ± 0.5 | 33.5 ± 2.5 | 47.3 ± 0.4 | 33.5 ± 0.9 |
| cpt_u80 | 33.2 ± 1.4 | 65.7 ± 1.0 | 38.0 ± 1.6 | 24.6 ± 1.4 | 30.1 ± 4.5 | 21.4 ± 4.1 | 50.5 ± 0.5 | 31.5 ± 2.5 | 45.7 ± 0.4 | 33.5 ± 0.9 |
| qwen_instruct | 33.4 ± 1.4 | 66.0 ± 1.0 | 50.1 ± 1.7 | 28.2 ± 1.5 | 35.9 ± 4.8 | 26.2 ± 4.4 | 52.5 ± 0.5 | 34.4 ± 2.5 | 45.9 ± 0.4 | 33.3 ± 0.9 |
| sft_direct | 33.4 ± 1.4 | 67.1 ± 1.0 | 50.4 ± 1.7 | 34.2 ± 1.6 | 30.1 ± 4.5 | 20.4 ± 4.0 | 51.3 ± 0.5 | 29.3 ± 2.4 | 44.7 ± 0.4 | 34.8 ± 1.0 |
| sft_from_cpt_u80 | 32.9 ± 1.4 | 67.3 ± 1.0 | 47.9 ± 1.7 | 29.7 ± 1.5 | 31.1 ± 4.6 | 22.3 ± 4.1 | 50.4 ± 0.5 | 28.4 ± 2.4 | 44.3 ± 0.4 | 34.9 ± 1.0 |

## 4. LLM-as-a-Judge (judge: openai/gemini-2.5-flash; 60 prompts)
### 4.1 Absolute rubric scores (mean [95 % bootstrap CI over prompts])
| model | overall (1-10) | correctness | fluency | instr. following | language consistency |
|---|---|---|---|---|---|
| base | 2.50 [1.83, 3.22] | 2.03 [1.65, 2.47] | 2.25 [1.85, 2.67] | 1.70 [1.42, 2.02] | 3.28 [2.85, 3.70] |
| qwen_instruct | 3.82 [2.93, 4.75] | 2.35 [1.95, 2.78] | 3.55 [3.10, 4.02] | 2.43 [2.02, 2.85] | 3.95 [3.57, 4.33] |
| sft_direct | 2.18 [1.75, 2.67] | 2.07 [1.75, 2.40] | 2.17 [1.87, 2.50] | 1.80 [1.53, 2.08] | 4.12 [3.87, 4.37] |
| sft_from_cpt_u80 | 2.45 [1.93, 3.03] | 2.20 [1.83, 2.58] | 2.28 [1.95, 2.62] | 2.00 [1.72, 2.32] | 4.42 [4.18, 4.65] |

| model (overall 1-10) | task=qa | task=summarization | task=translation | lang=ur | lang=en |
|---|---|---|---|---|---|
| base | 2.80 [1.70, 4.15] | 3.70 [2.35, 5.25] | 1.00 [1.00, 1.00] | 1.20 [1.00, 1.47] | 3.80 [2.63, 5.10] |
| qwen_instruct | 4.80 [3.05, 6.60] | 5.35 [3.80, 6.95] | 1.30 [1.00, 1.85] | 1.40 [1.00, 1.90] | 6.23 [4.87, 7.57] |
| sft_direct | 3.25 [2.15, 4.45] | 1.65 [1.30, 2.10] | 1.65 [1.20, 2.20] | 1.47 [1.17, 1.80] | 2.90 [2.13, 3.80] |
| sft_from_cpt_u80 | 3.55 [2.50, 4.70] | 1.80 [1.30, 2.45] | 2.00 [1.20, 3.00] | 1.50 [1.17, 1.90] | 3.40 [2.57, 4.33] |

### 4.2 Pairwise preference (both answer orders; 0.5 = parity; score of the first model)
| pair (A:B) | score_A [95 % CI] | W/T/L | order consistency | QA | summ. | transl. | Urdu | English |
|---|---|---|---|---|---|---|---|---|
| sft_from_cpt_u80:sft_direct | 0.534 [0.458, 0.610] | 20/24/15 | 0.47 | 0.54 | 0.47 | 0.59 | 0.52 | 0.55 |
| sft_from_cpt_u80:qwen_instruct | 0.321 [0.225, 0.417] | 15/7/38 | 0.73 | 0.38 | 0.15 | 0.44 | 0.46 | 0.18 |
| sft_direct:qwen_instruct | 0.356 [0.254, 0.458] | 16/9/34 | 0.76 | 0.41 | 0.17 | 0.47 | 0.52 | 0.20 |

### 4.3 Judge-free metrics
| model | lang adherence | foreign-script frac. | 4-gram repetition | hit max-len | chrF++ (transl.+summ.) | words |
|---|---|---|---|---|---|---|
| base | 0.700 | 0.240 | 0.383 | 0.617 | 13.6 | 153 |
| qwen_instruct | 0.833 | 0.169 | 0.086 | 0.167 | 21.9 | 60 |
| sft_direct | 0.900 | 0.092 | 0.471 | 1.000 | 14.2 | 197 |
| sft_from_cpt_u80 | 0.933 | 0.082 | 0.440 | 1.000 | 15.4 | 182 |
