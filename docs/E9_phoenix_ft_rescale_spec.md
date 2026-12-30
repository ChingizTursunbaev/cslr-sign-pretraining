# E9: SignRep 3-block fine-tuning WITH temporal rescaling on PHOENIX-2014, 5% and 10% labels (spec and pre-registration)

Written 2026-11-17, BEFORE any E9 run (no smoke run yet; the runner's smoke step runs first). Human decisions:
2026-11-14 (queued as an extra after the size-matched 2x2), 2026-11-17 (write the spec now and start it early, beside
the 2x2's seed-1 phase; scripts/extras_run.sh).

## Question
E7 found end-to-end ResNet18 better than 3-block fine-tuned SignRep on PHOENIX-2014 at 5% and 10% labels
(results/journal/E7_stats.md, complete separation at both). A stated caveat: E7 used the conference recipe without
temporal rescaling, while ResNet18 uses CorrNet's official PHOENIX recipe WITH it. E8 showed that removing rescaling
from ResNet18 shrinks its lead over frozen SignRep (12% / 36%) and that at 10% ResNet18 without rescaling (51.97) is
level with E7 (52.27). E9 asks: **with the same temporal augmentation as ResNet18, is fine-tuned SignRep still behind?**

Reference values (dev mean +- sample std; results/journal/E7_stats.md, E8_stats.md):
| arm | 5% | 10% |
|---|---|---|
| ResNet18 e2e WITH rescaling (E5f n=5 / E5b n=3) | 67.20 +- 0.64 | 48.70 +- 0.20 |
| ResNet18 e2e WITHOUT rescaling (E8a n=5 / n=3) | 68.76 +- 1.15 | 51.97 +- 0.15 |
| SignRep 3-block fine-tuned, no rescaling (E7 n=3) | 72.73 +- 1.37 | 52.27 +- 0.97 |
| SignRep frozen (E5e n=5 / E5+E5c n=5) | 80.34 +- 0.91 | 57.70 +- 1.64 |

## Fixed settings
- Each config is its E7 config with ONLY `feeder_args.temporal_rescale: True` and work_dir changed
  (scripts/make_e9_configs.py checks this on the parsed YAML; tests/test_extras_stats.py). Everything else is E7's:
  the conference 3-block recipe (last 3 Hiera blocks + fc + CorrNet head trainable, 16-frame windows at stride 2,
  224 px, Adam lr 5e-5, wd 1e-4, x0.5 at epochs 18 and 26, 30 epochs, batch 1, beam decoding, bf16 encoder), NOT tuned
  for PHOENIX-2014. Seeds 0, 1, 2; data phoenix2014-p05 (284 train) / phoenix2014-p10 (567), dev 540, test 629.
- Rescaling = CorrNet's TemporalRescale(0.2), training transform only, exactly as in the ResNet18 recipe: length x
  U[0.8, 1.2], clamped to [32, 230] frames, rounded up to 4k+4, frames subsampled (shorter) or repeated (longer) in
  order. Evaluation is unchanged (no rescaling). Consequence stated in advance: training videos longer than 230 frames
  (8 of 284 at 5%, 11 of 567 at 10%; max 296) are always subsampled to <= 232 frames, as for ResNet18.
- CTC feasibility checked before the runs (2026-11-17): with the worst case 0.8x and the clamps, every train video of
  both subsets keeps at least as many feature steps (stride-2 windows, conv_type 0 head) as glosses: 0 infeasible.
- Configs configs/journal/e9_signrep_ft3_rescale_{p05,p10}_phoenix_s{0,1,2}.yaml; runner loop/run_ft_experiment.sh
  (smoke, gate 16000 MiB, metrics.json, ALREADY FINISHED); results results/journal/<date>_e9_signrep_ft3_rescale_<frac>_phoenix_s<seed>.
  Launched by scripts/extras_run.sh, each run holding one of the 3 GPU slots shared with the 2x2 (E7 peaked at ~20 GB
  per run in gpu_procs.log); at most 2 extras slots at once.
- Shared GPU: no GPU-hours from these runs.

## Pre-registered reading (dev primary, per fraction) - E7's rule, unchanged (scripts/e9_stats.py)
- E9 (3 seeds) vs ResNet18 e2e WITH rescaling at the same fraction (5%: E5f, 5 seeds; 10%: E5b, 3 seeds). Exact
  two-sided permutation test on the difference of means (3 vs 5: 56 relabelings, smallest p 0.018; 3 vs 3: 20,
  smallest p 0.10, report separation). Test secondary.
- Outcome per fraction: "fine-tuned SignRep better" / "end-to-end ResNet18 better" = mean lower AND every seed of
  that side below every seed of the other; otherwise "no difference detected" (parity only if means within 1.0 WER).
- Joint reading over both fractions, fixed now:
  - ResNet18 better at both -> **"matching the temporal augmentation does not close the gap for fine-tuned SignRep"**
    (the PHOENIX-2014 result is not an augmentation artefact, for adapted SignRep either);
  - E9 better or no difference at both -> **"with the same temporal augmentation, fine-tuned SignRep is not behind
    end-to-end ResNet18 on PHOENIX-2014: the E7 gap depended on augmentation"** (Sec. 6.2 must then say so);
  - otherwise -> **"mixed: the gap closes at <fraction> only"**.
- Descriptive, no decision: E9 - E7 (the effect of rescaling on fine-tuned SignRep, with complete-separation flag),
  E9 vs E8a, E9 - frozen SignRep.
- Plausibility STOP (any E9 run): best dev >= 95, or "loss is nan" in more than 1% of training steps -> stop E9 and
  report; a recipe failure, not a finding.
- Test WER only at the best-dev checkpoint, for final reporting.

## Limits stated in advance
3 seeds per fraction; one recipe (not tuned for PHOENIX-2014: 30 epochs, lr 5e-5); a 10% seed of E7 peaked at its
last epoch, so a longer schedule might help both E7 and E9 slightly. E9 changes only the augmentation.
