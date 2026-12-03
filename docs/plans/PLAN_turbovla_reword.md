# TurboVLA: training on reworded instructions

**Status:** planned 2026-12-02; run 2026-12-02/03, results in section 6. Scripts: `cluster/turbovla_reword/`. Code change:
`patches/TurboVLA/0002-train-instruction-rewording.patch`.

## 1. Question
The LIBERO-Plus training data uses only 40 instructions, one per task. Fine-tuned TurboVLA scores 73.1 % on the
Language category (reworded test instructions), its weakest category with clean instructions. On SmolVLA, replacing
half of the training instructions with rewordings raised Language from 33.6 % to 60.4 % (report, FT-reword). Does the
same help TurboVLA, whose BERT text encoder is frozen and reads at most 21 tokens?

## 2. Design
| Run | Start | Training | Instructions |
|---|---|---|---|
| **R** | fine-tuned TurboVLA, step 17,500 EMA weights (the evaluated model) | 1 more epoch, 17,500 steps | half replaced by a rewording |
| **C** (control) | same | same | unchanged |

- **Same recipe as the first fine-tune:** global batch 128 (2 A30 × 32 × 2 accumulation), lr 5e-5 with 1,000 warmup
  steps then constant, AdamW (0.9, 0.95), EMA 0.999, BERT frozen, DINOv3 bf16 autocast, released normalization
  stats. Weights only from the start checkpoint: fresh optimizer and EMA. Data-order seed 43 for both runs.
- **Rewordings:** the frozen table `experiments/instruction_rewording/instruction_reword_v1.json` (20 per task, written
  from the 40 training instructions only). With TurboVLA's tokenizer, 708 of the 800 fit in 21 tokens; the 92 that
  would be cut off (68 Spatial, 24 libero_10) are left out, as the table's README recommends. Probability 0.5,
  rewording seed 1000, drawn from its own random generator per data worker, so R and C see the same frames in the
  same order.
- **No random codes.** Only rewording is tested; the evaluation that matters here uses clean instructions.
- **Text padding:** TurboVLA pads each known training instruction to 11, 14 or 21 tokens by exact text
  (`online_text_layout.json`); rewordings are not in that table and get 21. The clean evaluation instructions are all
  in the table, so evaluation padding is unchanged.

## 3. Evaluation
| Model | LIBERO-Plus | Standard LIBERO |
|---|---|---|
| R | official instructions, all 10,030 (`~/lp_eval_rwR`); clean instructions, the 8,493 affected tasks (`~/lp_t1_rwR_clean`) | 2,000 episodes |
| C | clean instructions, all 10,030 (`~/lp_eval_rwC_clean`) | 2,000 episodes |
| Fine-tuned (existing) | official 10,030 (`lp_eval_ft`); clean 8,493 affected (`lp_t1_turbovla_clean`) | 96.5 % |

Same eval kit, protocol and seed as the existing runs (config copied from `lp_t1_turbovla_clean`; no videos). Clean
full-benchmark rates are the clean affected tasks plus the Language category, as in test 1. Paired comparisons with
`compare_evals.py` (McNemar).

## 4. Hypotheses (fixed before running)
- **H1 (Language):** R solves more Language variants than C (paired McNemar p < 0.05).
- **H2 (no cost elsewhere):** with clean instructions, no other category is significantly lower for R than for C by
  more than 2 points.
- **H3 (standard LIBERO kept):** R ≥ 96.0 %.
- **Reported alongside:** R vs the fine-tuned model under official instructions (68.9 %), and C vs the fine-tuned
  model (the effect of one more epoch).

## 5. Cost
About 21 h of wall time on 2 A30s, before queue waits: smoke test 0.3 h; training 3.9 h per run; LIBERO-Plus about
7 h for R (official + clean) and 3.7 h for C; standard LIBERO about 1.3 h each. Submitted as one dependency chain
(`submit.sh`, 11 jobs).

## 6. Results
Run 2026-12-02/03 (11 jobs, all completed; every evaluation 10,030/10,030 or 8,493/8,493 tasks, no hangs). Smoke test
passed; R logged "708 rewordings kept, 92 over 21 tokens left out" on both ranks, C logged no rewording. Per-task results and
analysis output: `results/turbovla_reword/` (`analysis.txt`, `reports/`). Reproduce from a clone with
`python3 cluster/turbovla_reword/analyze.py .`; standard LIBERO with `cluster/finetune_lp/compare_libero_std.py`.

**LIBERO-Plus, clean instructions (full-benchmark estimate), success %**

| Model | Camera | Robot | Language | Light | Background | Noise | Layout | **All** |
|---|---|---|---|---|---|---|---|---|
| Fine-tuned | 92.2 | 53.8 | 73.1 | 95.3 | 95.1 | 96.3 | 75.4 | **82.1** |
| C (control) | 93.7 | 53.2 | 74.9 | 94.4 | 93.3 | 96.7 | 77.7 | **82.7** |
| R (reworded) | 93.2 | 48.1 | **82.2** | 93.7 | 93.6 | 95.6 | 76.7 | **82.5** |

By suite (clean): Spatial 86.8 → 82.3, Object 89.0 → 89.0, Goal 71.9 → 75.4, Long 83.4 → 83.6 (C → R).

**R vs C, paired (clean, 10,030 tasks):** Language +7.3 (77 C-only / 189 R-only, p = 1e-11); Robot −5.1 (162 / 83,
p = 6e-7); Camera −0.5, Light −0.7, Background +0.3, Noise −1.1, Layout −1.0 (all p > 0.05); overall −0.1 (p = 0.72).

**Standard LIBERO (2,000 episodes):** R 96.1 %, C 96.7 % (R vs C −0.6, p = 0.28; Goal −2.4, p = 0.02, mostly task 6:
98 → 86), fine-tuned 96.5 %.

**Hypotheses**
- **H1 (Language): supported.** 74.9 → 82.2 (+7.3, p = 1e-11).
- **H2 (no cost elsewhere): not supported.** Robot initial states fall 5.1 points (p = 6e-7); all other categories are
  within 1.1 points and not significant. The Robot fall is in Spatial (58.0 → 49.4) and Goal (40.3 → 32.0); Long
  −3.0, Object −0.8. Within single suites there are larger swings that cancel across suites (Spatial Light 99.3 →
  82.2 and Background 98.1 → 90.7, but Goal Light 88.2 → 99.3), so the category totals hide some instability; with
  one trial per task, a suite × category cell (250–450 tasks) is noisier than a category total. Spatial is also the
  suite that lost the most rewordings to the 21-token limit (68 of its 200).
- **H3 (standard LIBERO ≥ 96.0): supported, barely** (96.1).

**Reported alongside**
- **One more epoch (C vs fine-tuned, clean):** 82.1 → 82.7 (+0.6, p = 0.08); Language +1.8 (p = 0.03), Layout +2.3
  (p = 0.008). So most of R's Language gain (+9.1 over the fine-tuned model) comes from the rewordings, not the extra
  epoch.
- **R vs fine-tuned, official instructions: 68.9 → 77.9 (+9.0, p = 1e-98),** with every category up (Camera +15.6,
  Background +10.9, Layout +10.4, Language +9.1, Light +8.1, Noise +6.4, Robot +2.5) and Goal 40.1 → 64.9. Training
  on varied wording makes the model far less sensitive to the perturbation codes that leak into the official
  instructions: the official-vs-clean gap shrinks from 13.2 to 4.6 points. Not a pre-registered hypothesis, and C was
  not evaluated with official instructions, so the extra epoch's share of this gain is not measured (on clean
  instructions it was +0.6).

**Summary:** rewording does for TurboVLA what it did for SmolVLA on Language (+7.3 against the control), at a cost of
5 points on robot initial states and no net change on the clean benchmark. Its largest practical effect is under the
official instructions, where it gains 9 points by making the model robust to the leaked codes.
