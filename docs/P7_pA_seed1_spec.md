# P7: P-A pretraining seed 1 (spec and pre-registration)

Written 2026-11-02, BEFORE the P-A seed-1 run, but AFTER the P-A seed-0 and both P-B seed results were known; the
rule below is therefore pre-registered for P-A seed 1 only, and the output says so. Revised the same day by the human
before the run (effect-size rule as primary, PHOENIX-2014 included).
Status: approved by the human 2026-11-02 (with the revisions above) and launched by hand via scripts/followup_run.sh.

## Question
"Sign video alone changes nothing" rests on P-B (How2Sign, pixel MAE; 2 pretraining seeds) vs P-A (Kinetics, pixel
MAE; 1 pretraining seed). P-B's two pretraining seeds differ by 2.67 dev WER on CSL-Daily (51.93 vs 54.60) and P-A
seed 0 (52.83) lies between them, so P-A's own pretraining-seed variation is unknown. A second P-A pretraining seed
makes the corpus comparison 2 vs 2 pretraining seeds, like P-D vs P-B.

## What the pretraining seed controls (scripts/pretrain_continue.py)
random / numpy / torch seeds (the MAE mask noise), the data order (BudgetSampler: one seeded permutation of the corpus
per pass), each window's time offset and RandomResizedCrop box (an RNG per (seed, draw)). The pixel decoder is
loaded from the K400-MAE checkpoint (not seeded); drop path is 0. The corpus list, the checkpoint and the recipe are
the same for both seeds.

## Runs (identical to P-A seed 0 except --seed 1)
1. P7a: `bash loop/run_pretrain.sh kinetics 3000000 1 results/journal/<date>_pretrain_pA_kinetics_3M_s1 "P7a P-A 3M seed 1"`
   (pixel MAE, mask 0.9, 32 x 1, warmup 150,000 then constant 5e-5; checkpoints every 500k).
2. P7b: `loop/run_extraction_partC.sh` on its clips_3000000.pth -> data/partC_pA_ps1_3M_csl (as P1d / P3d).
3. P7c: 3 frozen CorrNet heads, head seeds 0-2: configs/journal/partC_pA_ps1_3M_frozen_csl_s{0,1,2}.yaml = the P-A
   seed-0 configs with only feature_root and work_dir changed (scripts/make_p7_configs.py).
4. The same on PHOENIX-2014 (human decision 2026-11-02): extraction -> data/partC_pA_ps1_3M_phoenix, 3 heads with
   configs/journal/partC_pA_ps1_3M_frozen_phoenix_s{0,1,2}.yaml (as P4a / P4c).
Launcher: `scripts/p7_run.sh <YYYYMMDD> pretrain|eval --phoenix` (stages; started by scripts/followup_run.sh). Gates: pretraining 30,000 MiB, extraction 28,000,
frozen heads 12,000. Cost on the shared card: pretraining ~21 h (P-A seed 0 took 21.0 h shared; 9.7 GPU-h unshared,
C1), CSL-Daily extraction ~15 GPU-h unshared (longer shared), heads ~1-2 h each in parallel; PHOENIX adds a smaller
extraction and 3 heads.

## Pre-registered decision rule (scripts/p7_stats.py)
- PRIMARY, per dataset, dev WER: r = |mean P-B - mean P-A| / objective effect, with means over 2 pretraining seeds x
  3 head seeds = 6 runs per arm, and the objective effect FIXED now at the recorded |P-D - P-B| over both pretraining
  seeds: **12.07 (CSL-Daily), 6.62 (PHOENIX-2014)**.
  - **r <= 0.25 -> "corpus effect at most a quarter of the objective effect"**;
  - **r > 0.25 -> a corpus effect of that size and sign** (reported as "corpus effect of X WER, <arm> lower").
- Secondary (not deciding): the 6 vs 6 exact two-sided permutation test (924 relabelings), labelled "treats nested
  runs as independent"; the 2 vs 2 test on pretraining-seed means (6 relabelings, cannot go below p = 1/3); each
  arm's pretraining-seed difference; the test split with the same rule and the test-split objective effects (12.08
  CSL-Daily, 6.02 PHOENIX-2014).
- STOP: the run fails the wrapper's checks (non-finite loss, missing checkpoints, extraction verification), or a
  head reaches best dev >= 95.

## What the paper may say (abstract / conclusion "changes nothing" wording is written only after the result)
- r <= 0.25: replace "changes nothing" by a bounded statement: the P-B - P-A difference, at most a quarter of the
  objective effect (give r), with two pretraining seeds per arm.
- r > 0.25: report the corpus effect's size and sign next to the objective effect; the "sign video alone" claim is
  revised.
