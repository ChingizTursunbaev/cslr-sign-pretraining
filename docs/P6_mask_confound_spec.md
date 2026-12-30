# P6: mask ratio and batch composition between P-B and P-D (spec and pre-registration)

Written 2026-11-02, BEFORE any P6 run; revised the same day by the human before any P6 run (three P6b outcomes,
labelling). Status: approved by the human 2026-11-02 (with the revisions above) and launched by hand via scripts/followup_run.sh.

**P6 is a single-seed POST HOC diagnostic.** It was designed after the Part C results were known, in response to a
review of the draft. It does not change P-D: the paper's P-D runs, checkpoints and numbers stay as they are.

## Question
P-B and P-D differ in more than the loss: P-B uses mask ratio 0.9 and 32 videos x 1 window per batch; P-D uses mask
ratio 0.8 (twice as many visible tokens) and 16 videos x 2 windows (the style term needs two windows per video).
How much of the P-D gain over P-B is due to the mask ratio and batch composition rather than the loss?
Second question: does the gain need P-D's variance/covariance regularisers and style term, or do the pose terms alone
carry it?

## Runs (seed 0, How2Sign, 500k clips, recipe of the P-D diagnostic-1 run)
Same as results/journal/20261021_diag1_pD_regmean_500k_s0/train/config.json (batch 32 windows, warmup 150,000 clips,
then constant lr 5e-5, AdamW (0.9, 0.95), wd 0.05, bf16, 16 frames at 4/30 s, RandomResizedCrop 224 scale 0.5-1, no
flip), except:
- **P6a (P-D minus its loss)**: `--objective pixel --mask-ratio 0.8 --pixel-pairs`. Pixel MAE loss with P-D's mask
  ratio and P-D's batch composition. `--pixel-pairs` (new, opt-in, scripts/pretrain_continue.py) draws the two
  windows of each video exactly as P-D's PairClipDataset does for the same seed and draw (tested:
  tests/test_pretrain_diagnostics.py TestPixelPairs). So P6a sees the same windows as the P-D diagnostic-1 run;
  only the loss (and the mask noise stream) differs.
- **P6b (pose terms only)**: `--objective signrep --reg-norm mean --signrep-off var,cov,adv`. P-D's sign decoder
  with angle, keypoint, distance and hand-activity terms; no variance, covariance or adversarial style term. The
  16 x 2 batch composition and mask ratio 0.8 are kept: with --objective signrep the mask ratio defaults to 0.8 and
  the data always come from PairClipDataset (16 videos x 2 windows), whichever --signrep-off groups are set
  (scripts/pretrain_continue.py, the mask default and the dataset choice).
Launcher: `scripts/p6_run.sh <YYYYMMDD>` (tmux p6): P6a then P6b, each gated at 30,000 MiB free, checkpoints at
250k and 500k in checkpoints/partC/<date>_<name>_500k_s0/, then a dev gloss probe of each 500k checkpoint
(loop/run_probe.sh; pooled latent; CSL-Daily dev 1,077 clips; dev-cv seed-0 split).
Cost on the shared card: about 3-6 h per 500k run (the 500k pilots took 3.1 h and 21 h on a busier card) plus
1-3 h per probe. Peak memory: pixel 12.2 GB, signrep 7.0 GB (C1).

## Anchors (existing, same probe, same 500k budget, seed 0)
- P-B 500k: results/journal/20261021_probe_pB_500k, mAP 0.0319 (pixel, mask 0.9, 32 x 1).
- P-D diagnostic 1 500k: results/journal/20261021_probe_pD_diag1_regmean_500k, mAP 0.0948 (full P-D objective).
Both were trained with the same warmup and lr as P6, so the comparison is at equal budget.

## Pre-registered decision rule (scripts/p6_stats.py)
Paired per-gloss AP differences on the same dev clips with a 95% gloss-bootstrap CI (scripts/probe_compare.py),
as in the P-D go/no-go (docs/pD_objective_spec.md).
- share = (mAP P6a - 0.0319) / (0.0948 - 0.0319): how much of the P-B -> P-D gap P6a reaches without the sign loss.
- PRIMARY: CI of the paired difference (P-D diag1 - P6a).
  - **O1 "mask ratio and batch composition explain little of the gain"**: CI lower bound > 0 and share <= 0.25.
  - **O2 "they explain part of the gain"**: CI lower bound > 0 and share > 0.25 (the share is reported).
  - **O3 "they explain the gain"**: CI lower bound <= 0.
- P6b: CI of the paired difference (P6b - P-D diag1), three outcomes:
  - CI entirely below 0 -> **"the regularisers and style term contribute"** (removing them lowers the probe);
  - CI includes 0 -> **"no detectable contribution of the regularisers and style term"**;
  - CI entirely above 0 -> **"the regularisers and style term hurt at 500k"**.
  Also P6b vs P6a with the go/no-go "above" rule (CI lower bound of (P6b - P6a) > 0).
- Reported beside each probe: map_cv_std (split noise) and its own gloss CI.
- STOP (a recipe failure, not a finding): non-finite loss, missing 500k checkpoint, or a probe whose shuffled-label
  control is not near chance. No change of thresholds, flags or the rule after a result is seen.

## What the paper may say with each outcome (the Sec. 3.4 and 5.2 wording is written only after the result)
- O1: P-B vs P-D differs in mask ratio and batch composition as well as the loss; at 500k clips these two account
  for at most a quarter of the probe gap.
- O2: they account for part of it (give the share); the claim becomes "the objective together with its masking".
- O3: the gain cannot be attributed to the loss alone; the attribution claim must be revised.

## Limits stated with the result
Post hoc; one pretraining seed; probe only (no WER, no 3M run); 500k clips, where the P-D probe is near its peak
(0.0928-0.0948 at 500k, 0.0935 at 1M, 0.0843 at 3M). Pretraining seed 1 moved the 3M probe by 0.0018 (P-B) and
0.0068 (P-D).
