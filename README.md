# Old Tupi → Portuguese translation with a *small language model*

**English** · [Português](README.pt-BR.md)

Master's project (PUC-Rio) on knowledge distillation from LLMs applied to machine translation for low-resource languages (LRLs), focused on the **Old Tupi → Brazilian Portuguese** pair.
The work builds on the paper *"Are Small Language Models the Silver Bullet
to Low-Resource Languages Machine Translation?"* (LoResMT 2026), extended to Tupi, and evaluates
supervised fine-tuning (SFT) with **LoRA/PEFT** of the **Qwen2.5-3B-Instruct** model, repeated with **five random seeds**.

<p align="center">
  <img src="assets/fluxogram_en.png" alt="Methodological workflow: historical and synthetic data, teacher labels, supervised fine-tuning of the student, and evaluation">
</p>

---

## Contents

- [Overview](#overview)
- [Repository structure](#repository-structure)
- [Data](#data)
- [Training (SFT)](#training-sft)
- [Inference](#inference)
- [Results](#results)
  - [Training and computational cost](#training-and-computational-cost)
  - [Evaluation protocol](#evaluation-protocol)
  - [Fine-tuned student across the five seeds](#fine-tuned-student-across-the-five-seeds)
  - [Before and after fine-tuning](#before-and-after-fine-tuning)
  - [Historical versus synthetic sentences](#historical-versus-synthetic-sentences)
  - [Comparison with the teacher model](#comparison-with-the-teacher-model)
  - [LLM-as-a-Judge](#llm-as-a-judge)
  - [Qualitative analysis](#qualitative-analysis)
  - [Limitations and next steps](#limitations-and-next-steps)

---

## Overview

Low-resource languages pose major challenges for Natural Language Processing (NLP) because
parallel data are scarce. This project investigates whether a *Small Language Model* (SLM)
with 3B parameters, fine-tuned with parameter-efficient fine-tuning (LoRA), can translate
**Old Tupi** sentences into **Brazilian Portuguese** from an augmented dataset
(`dataset_sintetico_aumentado`): historical sentences translated by a teacher model (Google Gemini)
and synthetic pairs generated from grammatical templates. The student learns from the teacher's
translations, not from its internal probabilities (sequence-level distillation).

Main components:

- **Data:** `script/build_datasets.py` builds the training set (Gemini labels + synthetic pairs) and the historical set with the human translations.
- **Experiment code:** `experiments/tupi_exp/` holds the experiment profiles (hyperparameters and seed) and the handling of the per-seed splits.
- **SFT (training):** `experiments/exp01_hparams/sft_exp01.ipynb`, run once per seed.
- **Inference:** `experiments/exp01_hparams/eval_exp01.ipynb` (fine-tuned model) and `experiments/exp01_hparams/inference_base_exp01.ipynb` (model without fine-tuning, the zero-shot baseline).
- **Evaluation:** `avaliacao_exp01_build.py`, in the experiment's log folder, computes the metrics and tests and writes the results workbook.
- **Utilities:** `utils/` handles data cleaning and prompt construction.

Main results of the five-seed experiment (details and caveats in [Results](#results)):

- **Fine-tuning works, and the result is stable across seeds.** On the same test sets, the student's mean chrF++ rises from 8.78 to 61.56 ± 0.93, TER drops from 323.08 to 48.59, and the LLM-as-a-Judge score rises from 0.010 to 0.592. All metrics improve in every subset and in all five seeds, and all 24 before × after comparisons remain significant after Holm's correction. The responses stop echoing the source, commenting on the task or refusing it, and start following the task format.
- **The gain is concentrated on the synthetic structures.** chrF++ reaches 95.34 on the synthetic sentences (89.1% identical to the reference) but only 12.12 on the historical ones (7.89 before fine-tuning). The historical gain (+4.24 ± 0.73 points) is small but significant in each of the five seeds. On the same historical sentences, the teacher (Gemini) reaches a chrF++ of 39.24: the student recovers about 31% of it.
- **The cost is low.** About 14 h 17 min of training per seed on a consumer GPU (RTX 2060, 6 GB), adjusting 3.74% of the model's parameters.

## Repository structure

```
slm_tupi/
├── README.md                  # this file (English)
├── README.pt-BR.md            # Portuguese version
├── requirements.txt           # Python dependencies
├── .gitignore
│
├── data/                      # datasets (see data/README.md)
├── notebooks/                 # exploratory configuration (sft.ipynb, eval_sft.ipynb)
├── script/
│   ├── build_datasets.py      # builds the training and historical sets in data/
│   ├── SFT.py                 # script version of the exploratory training
│   └── EVAL_SFT.py            # script version of the exploratory evaluation
│
├── utils/
│   ├── __init__.py
│   ├── utils_train.py         # pre_process (cleaning) and create_prompt
│   └── utils_nlp.py           # text normalization to detect duplicates
│
└── assets/                    # figures
```

## Data

The data live in `data/` (details in [data/README.md](data/README.md)). From the raw files, `script/build_datasets.py` builds two sets of Tupi/Portuguese pairs, with the columns `input` (Tupi) and `output` (Portuguese):

- **`dataset_sintetico_aumentado.json`: SFT training set (1,975 pairs).**
  - **Historical, labeled by the teacher (824 pairs, ≈ 42%).** Sentences extracted from Old Tupi texts, letters and reference works, mostly translated by Eduardo Navarro (for example, *A vida em Caraguatatuba* and the *Cartas dos Índios Camarões*). The target is the translation generated by the teacher model (Gemini, *zero-shot*), which is the distillation label (`fonte = "gemini"`).
  - **Synthetic (1,151 pairs, ≈ 58%).** Sentences generated by combining a lexicon with grammatical templates inspired by the *Método moderno de tupi antigo*, with at most 100 sentences per template. The target is the translation of the template itself (`fonte = "sintetico"`).
- **`dataset_historico.json`: human reference (829 pairs).** The same historical sentences with the human translation (gold standard), linked to the training set by `id`. Five of them have no Gemini translation and are therefore left out of training.

Example record:

```json
{ "id": "sint_0001", "input": "ixé kunhã", "output": "Eu sou mulher", "fonte": "sintetico" }
```

The script discards empty pairs and repeated Tupi sentences. Each seed has its own 70/30 split of the 1,975 pairs (1,382 for training and 593 for testing), stored in `splits/seed<N>_train_ids.json` and `splits/seed<N>_val_ids.json`; before training, the SFT notebook checks the SHA-256 hash of the test ids. The split actually used is saved in the run folder, next to the checkpoints, and inference reads the test set from that same folder. In the test set, the `Referência` column holds the human translation for historical sentences and the template label for synthetic ones. The test sets of different seeds share between 164 and 188 sentences and together cover 1,654 of the 1,975 sentences (684 historical).

## Training (SFT)

1. Build the datasets (only needed again when the raw files change):

```bash
python script/build_datasets.py
```

2. Train with `experiments/exp01_hparams/sft_exp01.ipynb`, once per seed. The notebook reads the `exp01_hparams` profile from `experiments/tupi_exp/config.py`, which holds the hyperparameters and the seed of the run, and checks the instantiated LoRA against it before training. The paths in the notebooks are absolute (`D:\Dissertacao\slm_tupi`): adjust `project_root` and the `sys.path` entries to your clone.

Configuration, identical across the five seeds:

| Parameter | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-3B-Instruct` (3.09 B parameters) |
| Method | LoRA (PEFT), `r = 64`, `lora_alpha = 64` (α/r = 1), `lora_dropout = 0.05`, bias not trained, no RSLoRA |
| Target modules | `q,k,v,o_proj`, `gate,up,down_proj` |
| Trainable parameters | 119,734,272 (3.74% of the 3.21 B parameters of the model with adapters) |
| Epochs / steps | 3 / 516 (172 per epoch) |
| Batch | 1 per step, gradient accumulation of 8 (effective batch of 8) |
| Optimizer | AdamW (β₁ = 0.9, β₂ = 0.999, ε = 1e-8), `weight_decay = 0.01`, `max_grad_norm = 1.0` |
| Learning rate | 1e-4, cosine scheduler, `warmup_ratio = 0.05` (26 steps) |
| `max_seq_length` | 128 |
| Precision | fp32, no quantization, gradient checkpointing |
| Loss | on the response only; the prompt and the Tupi sentence are masked |
| `packing` / `group_by_length` | no / yes |
| Seeds | 13, 42, 51, 76 and 99 |
| Split | 70% training / 30% test, a different one for each seed |

In each run, the seed controls the training/test split, the initialization of the LoRA matrices, the order of the examples and the dropout; everything else is the same. The examples use Qwen2.5's chat template (`utils_train.create_prompt`): a system message (*"Você é um assistente de IA muito útil para traduções."*), a user message with the instruction (*"Traduza o seguinte texto em Tupi para Português. Não inclua informações adicionais ou conteúdo irrelevante."*) followed by the Tupi sentence, and the assistant's answer with the translation. Padding uses Qwen's own pad token (`<|endoftext|>`), distinct from the token that closes the answer (`<|im_end|>`), so the end of the answer stays in the loss. The human translation is never used in training.

Each run writes to `logs/exp01_hparams/peft_64_Tu_Po/fit_<date>_1.0_dataset_sintetico_aumentado-SEED<N>/`, relative to the notebook folder (`experiments/exp01_hparams/`):

- the LoRA adapter checkpoints at the end of each epoch (`checkpoint-172`, `checkpoint-345` and `checkpoint-516`);
- the TensorBoard logs (`runs/`);
- the split used (`train_dataset.json` and `test_dataset.json`).

The model evaluated in each seed is the one from the last step (`checkpoint-516`); the test set is never used to choose checkpoints or the number of epochs. The seed-99 run stopped at step 197 and was resumed from its last complete checkpoint with `resume_exp01_seed99.py`, which first checks that the training arguments, the LoRA and the split match those of the interrupted run (`--check` runs only this check).

The exploratory configuration (`notebooks/sft.ipynb` and `script/SFT.py`: `r = 128`, `lora_alpha = 8`, learning rate 1e-5, `warmup_ratio = 0.5`, batch of 1) was run only once. The final configuration corrects the effective scale of the LoRA updates (α/r from 0.0625 to 1) and halves the number of trainable parameters (from 239.5 M to 119.7 M).

## Inference

Before and after fine-tuning, the translations are generated by the same procedure: the base model loaded in 4 bits (NF4, with double quantization and FP16 compute), the same prompt as in training (`utils_train.create_prompt`, with the chat template ending in `<|im_start|>assistant\n`) and greedy decoding (`do_sample=False`, `max_new_tokens = 50`), with no filtering of the responses. Only the generated text is decoded, and the `repetition_penalty = 1.05` from Qwen's `generation_config` still applies.

- **After fine-tuning:** `experiments/exp01_hparams/eval_exp01.ipynb` loads the LoRA adapter of a run (`checkpoint-516`) and translates that run's test set (`run_dir/test_dataset.json`). Point `run_dir` to the run folder; the seed is read from its `-SEED<N>` suffix. Output: `predictions_exp01_hparams-SEED<N>.csv`.
- **Before fine-tuning (baseline):** `experiments/exp01_hparams/inference_base_exp01.ipynb` runs the model without the adapter on the test set of each of the five runs. Since the base model is the same in every seed and decoding is deterministic, the responses are cached by prompt (`cache_inferencia_base.json`): the 2,965 test sentences correspond to 1,654 distinct prompts, generated in about 1 h 35 min. Output: `predictions_base-SEED<N>.csv`.

Both files are saved in the run folder, with the columns `Tupi`, `fonte`, `Português_esperado` (reference), `Português_gemini` (teacher translation, historical sentences only), `Português_predito` and `Subconjunto` (`historico` or `sintetico`); the baseline file also has the `id` column.

## Results

Results of experiment `exp01_hparams` (adapter `peft_64_Tu_Po`, five seeds). The metrics per sentence and per seed, the before × after and historical × synthetic comparisons, and the distribution of the judge scores are in the workbook `avaliacao_exp01_peft_64_Tu_Po.xlsx`, written by `avaliacao_exp01_build.py` (both in `experiments/exp01_hparams/logs/exp01_hparams/peft_64_Tu_Po/`).

### Training and computational cost

Memory was the bottleneck: a 3 B model in fp32, without quantization, reached a peak of 14.97 GB reserved against 6 GB of VRAM, which forced the use of the system's shared memory and brought the time to about 100 s per optimization step.

| Item | Value |
|---|---|
| Training time per seed | 13 h 41 min to 14 h 35 min (mean of 14 h 17 min; ≈ 57 GPU hours for the four runs)¹ |
| Optimization steps | 516 per seed |
| GPU | NVIDIA GeForce RTX 2060, 6 GB of VRAM |
| CPU / RAM | AMD Ryzen 5 4500 / 32 GB |
| Peak reserved memory | 14.97 GB in every seed |
| Trainable parameters (LoRA) | ≈ 119.7 M (3.74% of the model) |
| Mean training loss (response only) | 0.927 ± 0.007¹ |
| Software | Python 3.10, PyTorch 2.5.1 (CUDA 12.1), Transformers 4.44.2, TRL 0.9.0, PEFT 0.12.0, bitsandbytes; Windows |

¹ The four uninterrupted runs (seeds 13, 42, 51 and 76). The time and loss logged for seed 99 cover only the resumed part of its run.

Compared with the exploratory configuration, the peak memory went from 17.68 GB to 14.97 GB, and the time per processed example from 15.8 s to 12.4 s.

### Evaluation protocol

- **Test:** for each seed, the 593 sentences of its 30% test partition, set aside before training (between 233 and 250 historical). The baseline is Qwen2.5-3B-Instruct itself without fine-tuning (*zero-shot*), with the same translation instruction and the same sentences. Each condition has 2,965 predictions (1,203 historical and 1,762 synthetic), paired by sentence.
- **References:** human translation for the historical sentences and the template label for the synthetic ones.
- **Metrics:** BLEU (NLTK, sentence level, smoothing method 1), chrF and chrF++ (sacreBLEU), TER (sacreBLEU), ROUGE-L (F1), Jaccard and exact match (EM), computed per sentence on normalized predictions and references (lowercase, punctuation and special characters replaced with spaces, spaces collapsed) and then averaged. BLEU, ROUGE-L and Jaccard are on a 0–1 scale; chrF, chrF++ and TER, on 0–100. TER measures editing effort (**lower is better**) and can exceed 100 when the prediction is much longer than the reference.
- **LLM-as-a-Judge:** Claude Opus 5.5 (Anthropic), with the same model and the same rubric in both conditions. For each prediction, the judge receives the Tupi sentence (as context), the reference and the prediction, and scores the semantic adequacy of the prediction from 0 to 1 in steps of 0.1 (rubric below). Predictions identical to the reference after normalization get 1.0 automatically; every other distinct (source, reference, prediction) triple is judged once (1,339 after fine-tuning and 1,653 before), and the score is reused wherever the triple recurs. Scores: `judge_scores.csv` (after) and `base_judge_scores.csv` (before).
- **Statistics:** in each seed, each metric is the mean over the sentences; across seeds, the five means are summarized by their mean, standard deviation (SD), 95% confidence interval (Student's *t*, 4 degrees of freedom) and coefficient of variation (CV). Before × after: Wilcoxon signed-rank test on the per-sentence differences in each seed, with the matched-pairs rank-biserial correlation (*r*<sub>rb</sub>) as the effect size, and a one-sample *t* test on the five mean gains, with Holm's correction for the 24 comparisons (8 metrics × 3 subsets). Historical × synthetic: Mann–Whitney U test in each seed and *t* test on the five differences. Teacher × student: paired Wilcoxon test in each seed and paired *t* test across seeds. Agreement between the judge and the metrics: Spearman correlation.

| Judge score | Criterion |
|---|---|
| 1.0 | Same meaning as the reference; synonyms and trivial differences in word order or agreement are accepted. |
| 0.7–0.9 | Essentially correct, with a minor deviation: verb tense, number, article, a secondary word, or an untranslated Tupi term. |
| 0.4–0.6 | Partially correct: the core of the meaning is preserved, but an important element is wrong or missing. |
| 0.1–0.3 | Few correct elements; meaning mostly wrong. |
| 0.0 | Unrelated to the reference or with the opposite meaning. |

### Fine-tuned student across the five seeds

Fine-tuned student on the test set of each seed (*n* = 593). "Judge" is the mean LLM-as-a-Judge score; EM is the percentage of translations identical to the reference.

| Seed | BLEU | chrF | chrF++ | TER ↓ | ROUGE-L | Jaccard | EM (%) | Judge |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 13 | 0.521 | 61.23 | 60.28 | 50.45 | 0.593 | 0.569 | 51.9 | 0.580 |
| 42 | 0.533 | 62.52 | 61.56 | 48.85 | 0.603 | 0.581 | 53.5 | 0.591 |
| 51 | 0.542 | 63.59 | 62.63 | 49.14 | 0.615 | 0.593 | 54.5 | 0.605 |
| 76 | 0.535 | 63.16 | 62.23 | 45.75 | 0.615 | 0.590 | 52.4 | 0.599 |
| 99 | 0.535 | 62.03 | 61.12 | 48.74 | 0.600 | 0.579 | 54.1 | 0.587 |
| **Mean** | **0.533** | **62.51** | **61.56** | **48.59** | **0.605** | **0.582** | **53.3** | **0.592** |
| SD | 0.008 | 0.93 | 0.93 | 1.73 | 0.010 | 0.010 | 1.1 | 0.010 |
| 95% CI, lower | 0.523 | 61.35 | 60.41 | 46.44 | 0.593 | 0.570 | 51.9 | 0.580 |
| 95% CI, upper | 0.543 | 63.66 | 62.72 | 50.73 | 0.618 | 0.594 | 54.6 | 0.605 |
| CV (%) | 1.5 | 1.5 | 1.5 | 3.6 | 1.7 | 1.7 | 2.0 | 1.7 |

- **The result is stable.** The best and the worst seed differ by 2.36 chrF++ points and 0.025 in the judge score, and the CV stays between 1.5% and 1.7% for the similarity metrics and the judge (3.6% for TER). Since each seed has its own test set and initialization, the result depends neither on a particular split nor on a lucky run.
- **The behavior changed completely.** Before fine-tuning, over the 1,654 distinct sentences, the responses had 11.0 words on average (the references, 5.3) and rarely stopped at the translation: 59% echoed the Tupi sentence, in full or with spelling changes; 37% commented on the task (247 begin with "A tradução do texto tupi para português"); and 13% said that translation was not possible or that the text was not Tupi. Only one translation was identical to the reference, and 91.8% got a score of zero from the judge. After fine-tuning, none of the 2,965 predictions has line breaks, comments, refusals or empty responses, only 20 repeat the source, and the mean length (5.40 words) is practically that of the references (5.35).

### Before and after fine-tuning

Student before fine-tuning (*zero-shot*) → after it, on the same test sets: mean across the five seeds (593 sentences per seed).

| Metric | Overall | Historical | Synthetic |
|---|---|---|---|
| BLEU | 0.006 → 0.533 | 0.005 → 0.018 | 0.006 → 0.885 |
| chrF | 10.93 → 62.51 | 9.86 → 14.31 | 11.66 → 95.43 |
| chrF++ | 8.78 → 61.56 | 7.89 → 12.12 | 9.40 → 95.34 |
| TER ↓ | 323.08 → 48.59 | 493.60 → 112.49 | 206.32 → 4.93 |
| ROUGE-L | 0.052 → 0.605 | 0.035 → 0.087 | 0.064 → 0.959 |
| Jaccard | 0.020 → 0.582 | 0.015 → 0.051 | 0.024 → 0.945 |
| EM (%) | 0.0 → 53.3 | 0.1 → 0.8 | 0.0 → 89.1 |
| Judge | 0.010 → 0.592 | 0.010 → 0.067 | 0.010 → 0.951 |

All 24 comparisons are significant after Holm's correction (*t* test on the five per-seed gains): *p*<sub>Holm</sub> < 0.001 in the overall and synthetic sets, and between < 0.001 and 0.010 in the historical one. The gain points toward improvement in all five seeds, and the per-seed Wilcoxon test is significant everywhere except for the historical EM. The large relative changes in BLEU, ROUGE-L, Jaccard, EM and the judge score come partly from the near-zero baseline.

![chrF++ and LLM-as-a-Judge score before and after fine-tuning, overall and by subset, with the mean of the five seeds and the value of each seed](assets/fig_before_after_compact.jpg)

Paired comparison in each seed. Δ is the mean per-sentence gain (after − before), with the rank-biserial correlation in parentheses; all overall cells have *n* = 593. The Wilcoxon test is significant in every cell (largest *p*-value: 6.7 × 10⁻⁷). The last row is the *p*-value of the *t* test on the five Δ values, without correction.

| Seed | Overall: Δ chrF++ (*r*<sub>rb</sub>) | Overall: Δ judge (*r*<sub>rb</sub>) | Historical: *n* | Historical: Δ chrF++ (*r*<sub>rb</sub>) | Historical: Δ judge (*r*<sub>rb</sub>) |
|---|---:|---:|---:|---:|---:|
| 13 | +51.89 (0.92) | +0.572 (1.00) | 250 | +4.95 (0.56) | +0.064 (0.93) |
| 42 | +52.53 (0.91) | +0.581 (1.00) | 241 | +3.29 (0.43) | +0.046 (0.91) |
| 51 | +53.87 (0.94) | +0.593 (1.00) | 233 | +4.77 (0.61) | +0.062 (0.89) |
| 76 | +53.35 (0.90) | +0.589 (1.00) | 233 | +4.52 (0.38) | +0.065 (0.94) |
| 99 | +52.27 (0.91) | +0.575 (0.99) | 246 | +3.64 (0.50) | +0.048 (0.87) |
| **Mean** | **+52.78 (0.92)** | **+0.582 (1.00)** | – | **+4.24 (0.50)** | **+0.057 (0.91)** |
| SD | 0.81 | 0.009 | – | 0.73 | 0.009 |
| *p* (*t*) | 1.3 × 10⁻⁸ | 1.4 × 10⁻⁸ | – | 2.0 × 10⁻⁴ | 1.5 × 10⁻⁴ |

- **The improvement is broad and significant.** On the overall set, the chrF++ gain is +52.78 ± 0.81 points, with the Wilcoxon test significant in every seed (largest *p*-value: 7.1 × 10⁻⁸¹), 86.4% of the sentences scoring higher after fine-tuning on average, and a large effect (*r*<sub>rb</sub> ≥ 0.90 in every seed). On the synthetic sentences, 99.9% improve.
- **On the historical sentences, the gain is small but consistent.** chrF++ goes from 7.89 to 12.12 (+4.24 ± 0.73 points; 95% CI: 3.33 to 5.14), significant in each of the five seeds, and the *t* test on the five Δ values rejects a null gain (*t* = 12.99; *p*<sub>Holm</sub> = 0.0011). The gain is not uniform: 66.6% of the historical sentences improve in chrF++ and 32.1% get worse. In the judge score, 29.3% improve and only 1.7% get worse (+0.057): the echoes of the source shared some characters with the reference without being translations, and the judge already gave them zero.
- **Replication matters for small effects.** The historical gain ranged from +3.29 to +4.95 chrF++ points across seeds, so a single run could under- or overestimate it by up to 22%. The historical EM rises from 0.08% to 0.83% (one to three sentences per seed): no per-seed Wilcoxon test is significant (largest *p*-value: 0.56), but since Δ is positive in all five seeds, the test across runs is (*p*<sub>Holm</sub> = 0.0099).
- **Fine-tuning creates the gap between the subsets.** The chrF++ gain is 85.94 points on the synthetic sentences versus 4.24 on the historical ones (difference of 81.70 ± 1.24 across seeds, *p* < 10⁻⁷). Before fine-tuning, the two subsets were practically indistinguishable (judge score of 0.010 in both; *p* = 0.99).

### Historical versus synthetic sentences

Fine-tuned student by subset: mean ± SD across the five seeds (per seed, 233 to 250 historical and 343 to 360 synthetic sentences); *p* is from the *t* test on the five differences.

| Metric | Historical | Synthetic | *p* (*t*) |
|---|---:|---:|---:|
| chrF++ | 12.12 ± 0.50 | 95.34 ± 0.72 | 1.0 × 10⁻⁸ |
| TER ↓ | 112.49 ± 3.36 | 4.93 ± 0.76 | 3.1 × 10⁻⁷ |
| Judge | 0.067 ± 0.007 | 0.951 ± 0.007 | 1.3 × 10⁻⁸ |
| EM (%) | 0.8 ± 0.3 | 89.1 ± 2.3 | 1.6 × 10⁻⁷ |

- **The student learned the controlled compositional patterns.** The synthetic test sentences are new combinations of structures and words seen in training, that is, they come from the same distribution as the training examples. The historical sentences, with variable spelling, dense meaning and mostly unique structures, tend to contain unseen structures and words: 87.9% of the 1,203 historical predictions have chrF++ below 20, and only 1.7% reach 50 or more.
- **The difference is significant in every metric**, both in each seed (Mann–Whitney, largest *p*-value of 6.8 × 10⁻¹⁰⁵ for chrF++) and across seeds. The variation across seeds is relatively larger in the historical subset (CV of 4.1% in chrF++, versus 0.8% in the synthetic one), since a few more correct sentences shift the mean.
- **The overall result is a weighted average of two regimes.** Synthetic sentences make up about 60% of each test set, so the overall numbers should be read with this caveat.

### Comparison with the teacher model

To size the result, the teacher (Gemini, *zero-shot*, without any adaptation to Old Tupi) was evaluated with the same normalization and metrics on the 684 historical sentences of the union of the five test sets: chrF++ of 39.78 (chrF of 41.77), TER of 77.81, BLEU of 0.117 and 13.9% of translations identical to the reference, with answers of the expected length (4.2 words, versus 4.0 in the references). The fair comparison is the paired one, on the historical test sentences of each seed (mean ± SD across seeds):

| Historical test sentences | Teacher (Gemini) | Student before FT | Student after FT | Student × teacher |
|---|---:|---:|---:|---:|
| chrF++ | 39.24 ± 1.40 | 7.89 ± 0.45 | 12.12 ± 0.50 | 13.65 ± 0.88 |
| TER ↓ | 78.6 ± 2.0 | 493.6 ± 50.1 | 112.5 ± 3.4 | – |
| EM (%) | 13.4 ± 0.5 | 0.1 ± 0.2 | 0.8 ± 0.3 | – |

The first three columns are measured against the human reference; *Student × teacher* measures the similarity between the fine-tuned student's translation and the teacher's.

- **The teacher is well ahead on the historical material.** It gets a higher chrF++ on 85.5% of the sentences on average, with significant differences in every seed (Wilcoxon, largest *p*-value of 1.4 × 10⁻³⁰) and across seeds (paired *t* test, *p* < 10⁻⁵). Fine-tuning reduced the chrF++ gap from 31.4 to 27.1 points: the student recovers about 31% of the teacher's chrF++ (20% before fine-tuning).
- **The student does not reproduce the teacher on unseen sentences.** Although it is trained on the teacher's labels, the similarity between student and teacher (chrF++ of 13.65) is only slightly higher than that between student and reference. With about 580 historical training sentences per seed, the student does not reproduce the teacher's translation behavior beyond the examples seen.
- **The teacher is not a high ceiling either.** 34.1% of its translations have chrF++ below 20: the distilled supervision is noisy, and a student can hardly surpass the quality of the labels it receives.

### LLM-as-a-Judge

![Distribution of the LLM-as-a-Judge scores before and after fine-tuning, over the predictions of the five seeds, for the historical and synthetic subsets](assets/fig_judge_distribution.jpg)

- **Before fine-tuning, almost everything gets zero.** 93.1% of the historical translations and 90.9% of the synthetic ones got a score of zero, and the highest score was 0.6.
- **After fine-tuning, the subsets split apart.** 89.4% of the synthetic translations get the maximum score. On the historical ones, 68.8% still get zero, 27.2% fall between 0.1 and 0.3 and only 1.3% reach 0.7 or more: the translations start to get isolated elements right, such as a word or the general structure, without preserving the meaning of the sentence.
- **The judge agrees with the metrics at the extremes and departs from them in the middle.** After fine-tuning, the Spearman correlation between the judge score and chrF++ is 0.96 on the overall set, 0.98 on the synthetic sentences, 0.52 on the historical ones and 0.69 among the 1,385 predictions not identical to the reference (0.26 before fine-tuning; 0.82 with both conditions together). The judge gave the maximum score to 7 non-identical predictions with the same meaning (for example, "por fim a moça veio nos ajudar" for "finalmente a moça veio nos ajudar"), partial credit to historical translations close in meaning ("Conheci muitos cristãos" for "Conhecia muitos brancos": score 0.6, chrF++ 38.6), and zero to fluent hallucinations, which overlap metrics do not always tell apart from minor errors.

### Qualitative analysis

Representative examples before and after fine-tuning (FT). The prediction before FT is the same in every seed in which the sentence appears (`[…]` marks a long response that was shortened); the seed of the prediction after FT is in parentheses, and the last column is its judge score (the predictions before FT got 0.0 or 0.1).

| Pattern | Source (Tupi) | Reference | Before FT | After FT (seed) | Judge |
|---|---|---|---|---|---|
| Clear improvement | `abá kapibara oîpsyky paranãpe` | o homem capturou a capivara no mar | Abá kapíbara ó ipysky paranápe | o homem capturou a capivara no mar (76) | 1.0 |
| Lexical error | `îagûara osó ka'a rupi` | a onça foi pela mata | Iapê-uá: "O gato está no galho da árvore." | a jacaré foi pela mata (76) | 0.7 |
| Partial success (historical) | `pytunybo` | pelas noites | tupiboy | noite (99) | 0.6 |
| Partial success (historical) | `Agoacem apyába cetà;` | Achei muitos índios. | Agora vamos lá, traduzir: […] A tradução é: "Vamos começar a contar". | Encontrei o ladrão; (76) | 0.3 |
| Instability across seeds | `Mocõi ruão peça aipyçó,` | Duas peças de Ruão estendi | Moço, peça aipyçó. | Dei-lhe muitas coisas, (13); Certamente não se deve dar nada grátis, (51); Apenas uma canoa, (76) | 0.0 |
| Fluent hallucination | `Xe py'a xe 'anga eîar nde mba'eramo taûîé.` | Toma logo meu coração e minha alma como coisas tuas. | Xa pya xa 'anga eíar na dáiê. | Eu ensino a todos sobre o mal que me fez. (99) | 0.0 |
| Isolated word | `sarigûeîa` | gambá | saringueiro | sarigûeîa (13); noite (99) | 0.0 |
| Short interrogative | `umãba'epe?` | qual? | O que você disse parece ser uma frase em tupi […] significa "Como você está?" […] | por quê? (13); onde? (99) | 0.1; 0.2 |

- **Clear improvement.** In sentences with a regular compositional structure, typical of the synthetic data, the model without fine-tuning only rewrote the source with altered spelling; the fine-tuned model reproduces the reference. The pattern is stable: of the synthetic sentences that appear in the test sets of two or more seeds, 81.4% get exactly the same translation in all of them.
- **Lexical error.** The model often gets the structure right but swaps a word for another in the same semantic field (*onça* → *jacaré*; *lobo-guará* → *animal doméstico* or *gado*): it learned the templates more solidly than the individual lexical correspondences. In 4 of the 2,965 predictions the model switched to English (for example, "encontrei aquele snake").
- **Partial successes on historical sentences.** A small share of the historical translations keeps part of the meaning ("noite" for *pytunybo*; the verb and the structure, but not the object, in "Encontrei o ladrão"). Cases such as "Eu sou um verdadeiro tupinambá" for "Eu sou o grande tupinambá" (score 0.7) show that the model can translate short and transparent historical sentences, but they are the exception.
- **Fluent hallucination and default responses.** On more complex historical sentences, the fine-tuned model produces grammatical and plausible translations that are unrelated to the source, an error that only someone who reads Tupi can spot. It also repeats the same answer for different sources: in each seed, 15.2% to 35.4% of the historical predictions coincide with the prediction for at least one other sentence (in seed 99, "fui pelo caminho da roça" was produced for 11 different sentences). These default answers change from one seed to another: of the historical sentences present in two or more test sets, only 4.8% get the same translation in all of them.
- **Isolated words and short interrogatives.** About 23% of the historical sentences evaluated are isolated words, often taken from dictionaries. For them, the student tends to answer with words that are frequent in training ("noite", "companheiro") or to copy the Tupi word (12 historical predictions repeat the source literally). Short interrogatives are mapped to a small set of frequent questions ("por quê?", "onde?"). In such short items, any lexical divergence brings the overlap metrics to zero.

### Limitations and next steps

- **Few and short references.** There is a single reference per sentence, with 5.4 words on average (4.1 in the historical ones), and the agglutinative morphology and spelling variation of Old Tupi lower the overlap even for correct translations. The comparison between scenarios, computed under the same conditions, is valid, but the absolute values do not measure linguistic quality.
- **Heterogeneous reference.** The test set mixes historical translations, sometimes interpretive, with synthetic labels that carry small flaws inherited from the templates (for example, "aquele moça"), which adds noise to the evaluation.
- **Runs that are not fully independent.** The test sets of different seeds partially overlap (164 to 188 sentences in common).
- **Different precision in training and inference.** Training used fp32 weights, whereas inference, in both conditions, used the base model in 4 bits, which may introduce small differences from the trained model. The 50-token limit cuts off part of the long baseline responses, so TER underestimates their excess text.
- **Restricted scope.** One direction (Tupi → Portuguese), one student, one teacher and one hyperparameter configuration, with no ablations isolating the effect of the teacher's labels, the synthetic data and LoRA.
- **A single judge.** The judge is one model, whose scores depend on the rubric and may carry its own biases; the two conditions were judged on different dates, with the same model and rubric, and the teacher's translations were not judged.
- **No human evaluation.** There was no systematic evaluation by experts in Old Tupi, which matters given the fluent hallucinations.

Next steps: include in the prompt a small glossary with the meanings of the words of the source sentence, taken from Old Tupi dictionaries, both in training and at inference (which can also improve the teacher's labels); expand the historical part of the dataset; full fine-tuning of the same model, to separate the effect of LoRA from the effect of data scarcity; a reinforcement learning stage after SFT, with a reward that penalizes translations unrelated to the source (to which the LLM-as-a-Judge can contribute); and translation in the reverse direction (Portuguese → Old Tupi), as well as three-step translation (Old Tupi → Tupi → Portuguese). These extensions should be evaluated with the same multi-seed protocol, since the effects expected on the historical sentences are of the same order of magnitude as the variation across runs.
