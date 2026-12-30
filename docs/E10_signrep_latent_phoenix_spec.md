# E10: frozen heads on the released SignRep POOLED LATENT, PHOENIX-2014 100% (spec and pre-registration)

Written 2026-11-17, BEFORE any E10 extraction or run. Human decisions: 2026-11-02 (paper-protocol probe of the
released SignRep latent approved; done on CSL-Daily), 2026-11-14 (queued as an extra after the size-matched 2x2),
2026-11-17 (write the spec now and start it early; scripts/extras_run.sh).

## Question
The Part C arms are read at the POOLED LATENT (768-d, pre-projection) of their Hiera encoder; SignRep's published
frozen WER (CSL-Daily 34.77, PHOENIX-2014 32.10) is read at its trained PROJECTION. On CSL-Daily a readout-matched
anchor exists (SignRep pooled latent, 33.67, camera-ready depth-matched row), and the draft reports P-D's share of the
start-to-SignRep gap both ways (55% to the latent, 59% to the projection). On PHOENIX-2014 no latent value exists, so
the draft says "no latent anchor exists for PHOENIX-2014" and reports only the projection share (P-D 37% / 43% per
pretraining seed). E10 measures the missing anchor: **frozen SignRep pooled latent on PHOENIX-2014, 3 head seeds**.

## Fixed settings
- Extraction: scripts/extract_signrep_features.py --dataset phoenix --backbone signrep --feature-key latent (the
  released checkpoint signrep_ckpt.pt, md5 0a0d6e15; the script that wrote every SignRep cache of this project; the
  latent key is the mean-pooled pre-projection latent, the readout of the Part C arms and of the CSL-Daily latent
  anchor). 16-frame windows, stride 1, 224 px, fp32, unchanged. 2 shards per split (disjoint videos). Wrapper
  scripts/e10_run.sh extract: into data/signrep_latent_features_phoenix.partial, verified (file set == index
  5,671 / 540 / 629, shape (max(num_frames,16)-15, 768), finite, labels == gloss ids), published by rename, metrics.json
  in results/journal/<date>_e10_extract_signrep_latent_phoenix. Never overwrites.
- Heads: configs/journal/e10_signrep_latent_frozen_phoenix_s{0,1,2}.yaml = the Part C PHOENIX-2014 head configs
  (partC_pD_3M_frozen_phoenix_s<h>.yaml: CorrNet head, Adam lr 1e-4, 40 epochs) with ONLY feature_root and work_dir
  changed (scripts/make_e10_configs.py checks this; tests/test_extras_stats.py). loop/run_experiment.sh (smoke, gate
  12000 MiB, metrics.json). Results results/journal/<date>_e10_signrep_latent_frozen_phoenix_s<h>. Dev = best-dev epoch.
- Launched by scripts/extras_run.sh; the extraction holds one of the 3 GPU slots shared with the 2x2. Shared GPU: no
  GPU-hours.

## Pre-registered reporting (descriptive, no test; scripts/e10_stats.py)
- E10 anchor = mean dev WER of the 3 head seeds (+- sample std); test secondary.
- Readout-matched share of the start-to-SignRep gap closed by P-D on PHOENIX-2014, per P-D pretraining seed and for
  the two-seed mean: share = (41.90 - P-D) / (41.90 - E10), 41.90 = published frozen Kinetics-MAE (start) dev WER. Printed
  next to the projection share (anchor 32.10). This is the same formula as the CSL-Daily latent share.
- Also reported: E10 - 32.10 (latent minus projection readout of the same released encoder). On CSL-Daily the latent
  read 1.10 WER better than the projection (33.67 vs 34.77); no expectation is fixed for PHOENIX-2014.
- Plausibility STOP: any head with best dev >= 95, or the E10 mean above the start (41.90): a readout failure; report it
  and do not use the anchor.
- Draft use, fixed now: the PHOENIX-2014 share is reported to BOTH anchors, as on CSL-Daily; the sentence "no latent
  anchor exists for PHOENIX-2014" is replaced by the E10 value. No other text depends on E10.
