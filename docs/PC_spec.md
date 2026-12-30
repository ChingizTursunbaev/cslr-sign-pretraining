# Completing the 2x2: the pose objective on generic video (option A, size-matched at duration H)

Written 2026-11-11, revised 2026-11-12 after the screening (human decision: option A). Decision rule: **CONFIRMED
2026-11-12** (v2, Addenda 1-2), `prereg/pc_decision_rule.md`; applied by `scripts/pc_stats.py` (committed before any P-C data).

|                               | pixel reconstruction | P-D pose objective |
|-------------------------------|----------------------|--------------------|
| hand-visible Kinetics (H)     | **P-A'**             | **P-C**            |
| How2Sign subset (H)           | **P-B'**             | **P-D'**           |
| reference at 53.7 h           | P-A (Kinetics), P-B  | P-D                |

## Why option A: the corpus could not reach 53.7 h
Rule: both shoulders and one hand (>= 11/21 keypoints, conf >= 0.5) in more than 50% of 16 screened frames.
- 89-class pool, K400 train (fully screened, 2026-11-11/12): 2,397 of 52,143 readable clips pass (4.60%), **6.39 h**.
- 25 clips from each of the other 310 classes (2026-11-12): 1.70% pass; 224 classes pass 0 of 25. Estimated total for all
  of K400 (train, val, test) under the rule: **about 18 h** (estimate; measured after full screening: **13.48 h**); with the rule loosened to
  25% of frames about 40 h (estimate).
- Unshared timing of the keypoint port (GPU 0 exclusive, 2026-11-12): **40.9 frames/s**, i.e. 36.0 GPU-h for 5.31M
  frames (`results/journal/20261112_pc_timing_pilot_timing`). The shared 2026-11-11 run (12.7 frames/s) is planning-only.

## Alternatives rejected (for the paper's appendix)
- **B. Loosen the rule (hand in > 25% of frames).** Still short of 53.7 h (about 40 h for all of K400), and fewer valid hand
  targets weaken exactly what the pose objective needs, risking the coverage condition and a "not separable" result.
- **C. Top up with non-sign upper-body video (IEMOCAP, MELD, Condensed Movies).** Could reach 53.7 h, but P-C would then
  differ from P-A in source and domain as well as in hand visibility, so a P-C result could not be attributed to video type.
- **D. Drop the hand requirement (shoulders only).** Could reach 53.7 h, but most hand targets would be masked, so the
  pre-registered coverage condition would fail and the primary result could only read "not separable from target coverage".

## Design (option A)
- **Hand-visible Kinetics**: every passing clip of K400 train/val/test in 175 classes (the 89 pool classes plus the 86
  classes with >= 1 pass in the sample; `pc_screen_kinetics.WIDENED_CLASSES`). Its duration **H** is recorded exactly by
  the selection: **H = 13.4778 h** (dry run 2026-11-12: 5,061 clips, 1,363,806 frames; 3.99% of 126,943 readable clips).
  Used by P-A' (pixel) and P-C (pose). Matched How2Sign subset (dry run): 6,588 clips, 13.4779 h.
- **How2Sign subset**: seeded random subset of the usable How2Sign list matched to H; ONE list for P-B' and P-D' (existing
  resized clips and keypoints, no extraction).
- Recipe: the Part C recipe unchanged; config.json differs from P-A/P-B/P-D only in the corpus and its paths
  (`tests/test_pretrain_continue.py`). Every arm: 3M clips. Seeds (human decision 2026-11-12): pose arms P-C and P-D'
  seeds 0 and 1; pixel arms P-A' and P-B' seed 0 only.
- Analyses (prereg): primary P-C vs P-D' at matched size (margins 3.02 / 1.66; "objective suffices" also needs
  P-B' - P-D' >= 2m); interaction at H and corpus-size results P-D vs P-D', P-B vs P-B' (one pretraining seed for the
  pixel arms; each clip repeated about 4.0x more often at H); secondary P-C vs P-A'; 500k early check P-C > P-A'; subset
  checks P-A' and P-B' at 500k (a miss smaller than P-A's seed-0 vs seed-1 probe gap at 1M = "within pretraining-seed
  noise"); pass-matched secondary at 1M (section 9): probe for all six runs, frozen heads for P-C and P-D' seed 0.

## Code (all tested on CPU; GPU used so far only for the gate, the timing and the screening)
| File | Role | Checks |
|---|---|---|
| `scripts/openpose_torch.py` | PyTorch OpenPose 1.7 port (BODY_25 + hand + face); NMS and limb scoring batched over frames, periodic CUDA cache release | `tests/test_openpose_torch.py` 8/8; batched output identical to the per-frame version on 80 frames; gate PASS on CPU and GPU |
| `scripts/openpose_port_validate.py` | the keypoint gate | `results/journal/20261111_openpose_port_validation{,_gpu_batched}` |
| `scripts/make_kinetics_subset.py` | P-A walk, factored (`k400_eligible(classes, split)`, `take_until`) | re-derives the P-A list exactly (20,163 clips, same order) |
| `scripts/pc_screen_kinetics.py` | screening: pool, `--widened` (rest of the 175 classes, train/val/test), `--class-sample` | `tests/test_pc_pipeline.py` |
| `scripts/pc_select_subset.py` | hand-visible Kinetics: all passing clips, coverage check of the screening, exact H | dry run only so far |
| `scripts/make_how2sign_subset.py` | How2Sign subset of duration H (the P-A walk on How2Sign) | dry run at H: 6,588 clips, 13.4779 h |
| `scripts/keypoint_coverage.py` | visibility / coverage table | How2Sign column reproduces `pD_objective_spec.md` |
| `scripts/pc_extract_keypoints.py` | keypoints of every frame, P-D loader format, resumable shards, cost log | 1-clip smoke |
| `scripts/pc_timing_pilot.py` | timing (`--part timing`, optional exclusivity wait), pass rate, loader frame requirements | exclusive timing done |
| `scripts/pretrain_continue.py`, `loop/run_pretrain.sh` | opt-in corpora `kinetics_handvisible`, `how2sign_matched` | old configs byte-identical; new ones differ only in corpus + paths |
| `scripts/make_pc_configs.py` | 48 head configs (pC, pAprime, pBprime, pDprime x 2 pretraining seeds x 2 datasets x 3 head seeds) | 2 changed lines per file vs P-D's |
| `scripts/pc_subset_check.py` | 500k early check and subset checks, mechanically | |
| `scripts/pc_stats.py` | the confirmed rule mechanically: D3 (`--d3`: sections 7, 8, A2) and sections 3-6, 9 (`results/journal/pc_stats.md`) | `tests/test_pc_stats.py`; committed 7589809 / ac9a6d5 before any P-C data |
| `scripts/pc_run.sh` | launcher, one stage at a time (incl. `features1M`, `heads1M` for section 9) | `bash -n`; section 9 stages refuse other arms/seeds |
| `scripts/pc_phase2_chain.sh` | phase 2, unattended, after D3 (not launched) | dry-run order tested |

Loader frame requirements (`results/journal/20261111_pc_frame_requirements`): windows start at a continuous random time,
so only 1.1% of frames can be skipped without changing any target; keypoints are extracted for every frame.

## Order of work and GPU-hours
GPU-h are unshared (GPU 0 exclusive): pretraining 9.7 (pixel, Kinetics), 11.3 (pixel, How2Sign), 11.8 (pose, How2Sign)
per 3M clips (C1); pose on hand-visible Kinetics assumed equal to P-D (11.8, estimate); CSL-Daily features 15.0 (C1);
PHOENIX-2014 features ~6.0 and heads ~0.66 per run are estimates scaled from CSL-Daily by window count; CSL-Daily heads
1.66 per run (Table 8, 100% labels); a dev-cv probe 0.78. H-dependent rows use the measured H = 13.48 h.

**Phase 1: up to the 500k early check (stop here if P-C is dead on arrival)**
| # | stage | GPU-h | note |
|---|---|---|---|
| 1 | `screen-widened` (done 2026-11-12) | ~7.7 | 75,198 clips, 2 parallel slices, 7.7 h wall |
| 2 | `select`, `h2s-subset` (dry runs: exact H) | 0 | CPU |
| | **human: confirm the prereg (D1)**, then `select-apply`, `h2s-subset-apply` | | |
| 3 | `pretrain pBprime 0` | (counted in phase 2) | needs only the How2Sign subset; starts at once |
| 4 | `resize` | 0 | CPU, in parallel with 3 |
| 5 | `coverage` -> **D2: coverage table** | ~0.2 | 2,000 windows x 16 frames |
| 6 | `extract 2` | ~9.3 | 1,363,806 frames at 40.9 frames/s |
| 7 | `pretrain pAprime 0` (after 4), `pretrain pC 0` (after 6) | (phase 2) | in parallel; 500k reached ~2 GPU-h after start |
| 8 | `probes500k` -> **D3: early check and subset checks** | 3.9 | 5 probes (P-A 500k, P-A seed 1 at 1M, P-A' 0, P-B' 0, P-C 0) |
| | **Phase 1 total** (incl. the first 500k clips of P-A', P-B', P-C: ~5.5) | **~27** | |

**Phase 2: only if D3 passes (the human decides)**: the rest of the seed-0 runs, then `pretrain pDprime 0`,
`pretrain pC 1`, `pretrain pDprime 1`; for every 3M checkpoint `features`, `heads`, `paperprobe`; `probes` (1M/2M/3M)
for the pose arms; 1M and 3M probes for the pixel arms; section 9: `features1M` and `heads1M` for P-C seed 0 and
P-D' seed 0 only (configs `configs/journal/partC_{pC,pDprime}_1M_frozen_*`, `make_pc_configs.py --budget 1M`).
Prepared, not launched (2026-11-13): `scripts/pc_phase2_chain.sh <date> <run|hold>` (tmux pcchain2; `hold` = P-C seed 1
and P-D' seed 1 not started, A2). A pretraining lane starts P-D' seed 0 at once, then the seed-1 runs while fewer than
3 pretraining processes run; one evaluation lane works through P-B' 0, P-A' 0, section 9 P-C, P-C 0, section 9 P-D',
P-D' 0, [P-C 1, P-D' 1], each waiting for its checkpoint. `PC_DRY=1` prints the order (tested,
`tests/test_pc_pipeline.py` TestPhase2). Then `scripts/pc_stats.py` by hand.

| per run | pretrain | features | heads | probes | total |
|---|---|---|---|---|---|
| P-C or P-D' (pose) | 11.8 | 21.0 | 7.0 | 2.3 | 42.1 |
| P-A' (pixel) | 9.7 | 21.0 | 7.0 | 0.8 | 38.5 |
| P-B' (pixel) | 11.3 | 21.0 | 7.0 | 0.8 | 40.1 |

| | GPU-h |
|---|---|
| pose arms, 3M (P-C, P-D' x 2 seeds = 4 runs x 42.1) | 168.4 |
| pixel arms, 3M (P-A' 38.5 + P-B' 40.1, seed 0) | 78.6 |
| shared (screening 7.7, coverage 0.2, extraction 9.3, phase-1 probes 3.9) | 21.1 |
| section 9 at 1M: probes for the 2 pixel runs (1.6; the pose runs' 1M probes are in their tracking probes) + features and heads for P-C seed 0 and P-D' seed 0 (2 x 28.0) | 57.6 |
| **total** | **~326 GPU-h** |
| of which phase 1 (up to the 500k early check) | ~27 GPU-h |

Several runs share the A100 at once (pretraining is partly data-loading bound, extraction runs at ~55% GPU), so the wall
time is shorter than the GPU-h sum; CPU stays within the 16-free-cores rule.

## Costs reported in the paper (human decision 2026-11-13; prereg Addendum 2, B2)
Phase 1 runs its jobs in parallel on GPU 0 (human decision 2026-11-12), so the wall times of these runs are shared and
not reportable (`metrics.json`: `gpu_hours` null, `shared_gpu` true). **The size-matched arms are not re-measured.**
- **Pretraining:** P-A', P-B', P-C and P-D' use the recipes of P-A, P-B and P-D (same model, batch, schedule, 3M clips;
  config.json differs only in the corpus and its paths), whose unshared costs are measured (C1): 9.7 (pixel,
  Kinetics), 11.3 (pixel, How2Sign) and 11.8 (pose, How2Sign) GPU-h per 3M clips. These are the costs cited for the
  size-matched arms; P-C's (pose, Kinetics) is taken to be P-D's 11.8 (same objective and model).
- **Keypoint extraction (P-C only):** projected from the unshared timing pilot
  (`results/journal/20261112_pc_timing_pilot_timing`: 64 clips, 17,302 frames, GPU 0 exclusive, 40.9 frames/s end to
  end, decoding included): 1,363,806 frames (1.36M) / 40.9 frames/s = **9.3 GPU-h** (projected from the pilot, not the shared
  wall time of the actual extraction). Per hour of video at the same mix of clips: 9.3 / 13.48 = 0.69 GPU-h.

## Decision points
- **D1 (after the dry runs):** exact H, the How2Sign subset size; confirm the prereg (pixel arms: one seed, decided).
- **D2 (before the keypoint extraction):** coverage table of hand-visible Kinetics vs How2Sign (prereg section 2).
- **D3 (after phase 1):** early check P-C > P-A' at 500k and the subset checks; continue to phase 2 or stop.

## Open points
- The port follows OpenPose's GPU code path with default flags; How2Sign's exact OpenPose version and flags are not
  published. The gate covers one-signer frames; multi-person grouping matters more on Kinetics.
- The pool screening file keeps its old name (`data/subsets/kinetics_pC_screening_seed0.csv`, written before the corpus was
  named): renaming needs `mv`, which is the human's. Everything written from now on is named "hand-visible Kinetics".
