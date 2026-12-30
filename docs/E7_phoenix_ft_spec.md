# E7: SignRep 3-block fine-tuning on PHOENIX-2014 at 5% and 10% labels (spec and pre-registration)

Written 2026-10-30, BEFORE any full E7 run (only a 2-epoch and a 1-epoch smoke run on phoenix2014-smoke had run).
Human decision 2026-10-30: add it now, to test whether the PHOENIX-2014 result (end-to-end
ResNet18 beats FROZEN SignRep at every fraction down to 5%, E5/E5b/E5e/E5f/E6b) still holds when SignRep is also
adapted.

## Question
On PHOENIX-2014 at low label budgets, does SignRep with its last 3 Hiera blocks fine-tuned (the conference paper's
3-block recipe) beat, tie or lose to end-to-end ResNet18 (CorrNet's official PHOENIX recipe)?
On CSL-Daily 100% the conference paper found 3-block SignRep 29.3 vs ResNet18 29.8 dev WER.

## Fixed settings
- Recipe: configs/signrep_finetune_deep_csl.yaml unchanged except model (ft_slr.SignRepFTSLRModel = CorrNet's
  slr_network.SLRModel + LAB1 checkpoint paths, corrnet_ext/ft_slr.py), dataset, num_classes 1296, random_seed,
  work_dir (scripts/make_e7_configs.py checks this). Last 3 Hiera blocks + fc + CorrNet head trainable; 16-frame
  windows at stride 2, 224 px; Adam lr 5e-5, wd 1e-4, x0.5 at epochs 18 and 26, 30 epochs, batch 1, beam decoding,
  bf16 encoder, gradient checkpointing. NOT tuned for PHOENIX-2014 (no pilot); the ResNet18 baseline uses its own
  official PHOENIX recipe (40 epochs, lr 1e-4, temporal rescaling). The recipe difference is stated in the paper.
- Data: phoenix2014-p05 (284 train) and phoenix2014-p10 (567 train), the same nested subsets as every other
  PHOENIX-2014 fraction run. No video is CTC-infeasible under the stride-2 pipeline (scripts/make_phoenix_srft_subsets.py,
  dry run: 0 dropped at both fractions), so no srft subset is needed. Dev 540 / test 629.
- Seeds 0, 1, 2. Configs: configs/journal/e7_signrep_ft3_{p05,p10}_phoenix_s{0,1,2}.yaml.
- Runner: loop/run_ft_experiment.sh (= loop/run_experiment.sh with corrnet_ext on PYTHONPATH: smoke, GPU gate,
  metrics.json, ALREADY FINISHED). Launcher: scripts/e7_run.sh. Results: results/journal/<date>_e7_signrep_ft3_<frac>_phoenix_s<seed>.
- Code check: tests/test_ft_slr.py (5 tests, CPU): only the last 3 blocks + fc + head trainable, weights equal the
  SignRep checkpoint, PHOENIX vocabulary 1296, CorrNet's own optimizer.

## Smoke and cost (shared GPU 0, next to the two L1a runs; planning numbers only, not reportable)
- results/journal/20261030_e7devsmoke_signrep_ft3_s0: 2 epochs on phoenix2014-smoke (50 train / 20 dev), loss
  574.9 -> 291.6, exit 0; --phase test on the latest checkpoint: exit 0 (model built from the config in the test phase).
- results/journal/20261030_e7devsmoke_signrep_ft3_s0_mem: 1 epoch, peak 6,214 MiB (3 s sampling; full-length videos
  are up to 296 frames vs 219 in the smoke set, so expect up to ~8 GB).
- Epoch on the smoke set: 4 min 4 s = ~209 s train for 50 videos (~4.2 s/video) + ~35 s dev for 20 (~1.75 s/video).
  Estimate per full run: p05 ~36 min/epoch -> ~18 h; p10 ~55 min/epoch -> ~28 h (30 epochs, dev of 540 each epoch).

## Pre-registered reading (dev primary, per fraction)
- Comparison: E7 fine-tuned SignRep (3 seeds) vs E5f/E5b ResNet18 end-to-end at the same fraction (5%: 5 seeds,
  results/journal/20261025_e5f_resnet18_e2e_p05_phoenix_s{0..4}; 10%: 3 seeds,
  results/journal/20261020_e5b_resnet18_e2e_p10_phoenix_s{0,1,2}). Exact two-sided permutation test on the
  difference of means (scripts/e6_stats.py's function). 3 vs 5: 56 relabelings, smallest p = 1/56 = 0.018;
  3 vs 3: 20 relabelings, smallest p = 0.10 (report separation).
- Outcome per fraction:
  - "fine-tuned SignRep better": SignRep mean lower AND every SignRep seed below every ResNet18 seed.
  - "end-to-end ResNet18 better": the reverse, with complete separation.
  - otherwise: "no difference detected" (do not call it parity unless the means are within 1.0 WER).
- Also reported (descriptive): fine-tuned minus frozen SignRep (E5e 5%, E5/E5c 10%, 5 seeds each).
- Plausibility STOP (any run): best dev WER >= 95, or "loss is nan" in more than 1% of training steps -> stop E7,
  report; a recipe failure, not a finding.
- Test WER only at the best-dev checkpoint, for final reporting.
