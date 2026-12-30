# E8: temporal augmentation on PHOENIX-2014 at 5% and 10% labels (spec and pre-registration)

Written 2026-11-02, BEFORE any E8 run; revised the same day by the human before any E8 run (graded reading,
within-arm effects, TemporalRescale clamps). Status: approved by the human 2026-11-02 (with the revisions above) and launched by hand via scripts/followup_run.sh.

## Question
On PHOENIX-2014, end-to-end ResNet18 beats frozen SignRep down to 5% (E6b) and beats 3-block fine-tuned SignRep at
5% and 10% (E7). The ResNet18 recipe (CorrNet's official PHOENIX-2014 recipe) augments every training video with
temporal rescaling (CorrNet TemporalRescale, length x U[0.8, 1.2]); the cached SignRep features and the E7 recipe get
no temporal augmentation. Does this mismatch explain the result? Two complementary tests: remove the augmentation
from ResNet18 (E8a), and add the same kind of augmentation to frozen SignRep (E8b).

## Runs
- **E8a: ResNet18 end-to-end WITHOUT temporal rescaling**: 5% seeds 0-4, 10% seeds 0-2. Each config is the existing
  E5f / E5b config of the same fraction and seed with only `feeder_args.temporal_rescale: False` (honoured by
  CorrNet/dataset/dataloader_video.py:122) and work_dir changed. Runner loop/run_experiment.sh (unchanged).
- **E8b: frozen SignRep WITH feature-level temporal resampling**: 5% seeds 0-4, 10% seeds 0-2. Each config is the
  existing E5e / E5 config with only `feeder: feat_resample.ResampleFeeder`, the new key
  `feeder_args.feature_temporal_rescale: 0.2` and work_dir changed. corrnet_ext/feat_resample.py applies
  TemporalRescale's sampling to the training feature rows, matching CorrNet/utils/video_augmentation.py:222-242:
  same scale draw (np.random, U[0.8, 1.2]), new length int(n x scale), ordered subset without repeats if shorter,
  ordered draw with repeats if longer (Python random), and TemporalRescale's [32, 230]-frame clamps mapped to rows
  (one row per 16-frame window at stride 1: rows = frames - 15 -> [17, 215]). The clamps matter: on the p05 / p10
  train sets the 230-frame cap can bind for 13.4% / 13.8% of the videos. The only part left out is the rounding of the
  frame count up to a multiple of 4 (it serves the video head's two stride-2 poolings; the frozen K3 head has none).
  The CTC length guard is re-applied; dev/test are never resampled. Runner
  loop/run_featresample_experiment.sh (corrnet_ext on PYTHONPATH, then the unchanged run_experiment.sh). Tests:
  tests/test_feat_resample.py (7 tests: lengths, order, rows from the original sequence, clamps in rows, seeding,
  guard, dev/test identical to the base feeder, scale 0 identical to the base feeder).
- Configs: scripts/make_e8_configs.py (checks each config against its source on the parsed yaml).
- Launcher: `scripts/e8_run.sh <YYYYMMDD> [E8A_GATE_MB]` (tmux e8): the 8 E8b runs in parallel (frozen heads peak
  ~1.2 GB; 12,000 MiB feature gate), then the 8 E8a runs one at a time with NEED_MB_OVERRIDE (E5b/E5f peaked at
  25-31 GB; default 34,000 MiB, human decision; the 48,000 default would block while L1b is resident).
- Cost on the shared card (E5b/E5e/E5f wall clock): E8b ~0.5 h per run (in parallel); E8a ~1.1-2.0 h per run,
  ~12 h for 8 sequential runs.

## Pre-registered decision rule (scripts/e8_stats.py)
Exact two-sided permutation test on the difference of means (scripts/e6_stats.py), dev PRIMARY, test secondary.
Per test and fraction, the E7 outcome rule: a side is "better" if its mean is lower AND every one of its seeds is
below every seed of the other side; otherwise "no difference detected".
- **Test A**: E8a (ResNet18, no rescaling) vs frozen SignRep (E5e 5%, n = 5; E5 + E5c 10%, n = 5).
  5%: 5 vs 5, 252 relabelings (smallest p 0.0079); 10%: 3 vs 5, 56 relabelings (smallest p 0.018).
- **Test B**: E8b (SignRep, resampled) vs ResNet18 with rescaling (E5f 5%, n = 5; E5b 10%, n = 3).
  5%: 5 vs 5 (252); 10%: 3 vs 3, 20 relabelings (smallest p 0.10; report separation).
- **Graded joint reading per fraction (dev), applied in this order.** Gaps, positive = ResNet18 ahead: reference
  G0 = mean frozen SignRep - mean ResNet18 with rescaling (13.14 at 5%, 9.00 at 10%); gap A = mean frozen SignRep -
  mean E8a; gap B = mean E8b - mean ResNet18 with rescaling.
  1. **"the PHOENIX-2014 result depends on temporal augmentation"** if a comparison reverses (gap A or gap B <= 0) or
     a gap shrinks by at least half (gap A or gap B <= 0.5 x G0); Sec. 6.2 must then say so;
  2. else **"the augmentation mismatch does not explain the PHOENIX-2014 result"** if Tests A and B are both
     "ResNet18 better";
  3. else **"inconclusive at this n"** (no complete separation, but most of the gap intact).
- **Within-arm effects**, reported with an exact permutation p (not part of the reading): E8a vs E5f/E5b (what
  rescaling gives ResNet18; 5 vs 5 at 5%, 3 vs 3 at 10%) and E8b vs frozen SignRep (what resampling gives SignRep;
  5 vs 5 at 5%, 3 vs 5 at 10%). Descriptive: E8a vs E7 (3-block fine-tuned SignRep).
- Plausibility STOP (any E8 run): best dev WER >= 95, or "loss is nan" in more than 1% of training steps -> stop E8
  and report; a recipe failure, not a finding.
- Test WER only at the best-dev checkpoint, for final reporting. No change of the rule after a result is seen.

## Limits stated with the result
E8b is our feature-level analogue of TemporalRescale (one row = one 16-frame window at stride 1, so dropping or
repeating a row is not identical to dropping or repeating a frame); E7 (fine-tuned SignRep) is not re-run with
augmentation; 3 seeds at 10% for the new arms.
