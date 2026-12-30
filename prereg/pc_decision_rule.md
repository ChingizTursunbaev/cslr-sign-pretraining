# Size-matched 2x2 (P-A', P-B', P-C, P-D'): pre-registration

**Status: CONFIRMED 2026-11-12 (v2, Amendment 1; confirmed by the human before any selection, resizing, keypoint
extraction or pretraining run of this design).** v1 (2026-11-11, never confirmed) is kept as `prereg/pc_decision_rule_v1_draft_20261111.md`.

**Why the amendment.** v1 matched P-C to the 53.7 h of P-A/P-B/P-D. Screening showed that hand-visible Kinetics cannot
supply 53.7 h: the 89-class pool gave 6.39 h (2,397 of 52,143 readable clips, 4.60%), and a 25-clip-per-class sample of
the other 310 classes (1.70% pass) put all of K400 at about 18 h. The human chose option A (2026-11-12): run the whole
2x2 at the duration H that hand-visible Kinetics provides. Screening of the full 175-class pool (127,394 clips) finished
2026-11-12; selection dry run: **H = 48,519.97 s = 13.4778 h** (5,061 clips, 3.99% of readable clips pass); the matched
How2Sign subset (dry run): 6,588 clips, 48,520.61 s. Neither list is written before confirmation. Rejected alternatives: `docs/PC_spec.md`.

Context: written after every Part C result is known (P-A, P-B, P-D with 2 pretraining seeds each; P6; P7). The margins
are taken from those results, so the rule is informed by them; it is fixed before any run of this design.

## Design
| arm | objective | corpus | pretraining seeds |
|---|---|---|---|
| P-A' | pixel (P-A/P-B recipe) | hand-visible Kinetics | 0 |
| P-B' | pixel | How2Sign subset of duration H | 0 |
| P-C  | pose (P-D's `signrep-regmean`) | hand-visible Kinetics | 0 and 1 |
| P-D' | pose | the same How2Sign subset as P-B' | 0 and 1 |

- **Seed policy (human decision 2026-11-12): one pretraining seed (seed 0) for the pixel arms P-A' and P-B'; two seeds
  (0 and 1) for the pose arms P-C and P-D'.** The primary result (section 3) uses only the pose arms. Every result that
  uses a pixel arm (sections 4, 5 for P-B vs P-B', 6, the objective-effect condition of section 3, 9) rests on one
  pixel pretraining run, and sections 4 and 5 are labelled **"one pretraining seed"**. The largest pretraining-seed
  spread seen in Part C was a pixel arm's (P-B, 2.67 dev WER on CSL-Daily), so these results are read with that in mind.
- **Hand-visible Kinetics** = every clip of K400 train, val and test in the 175 classes of
  `pc_screen_kinetics.WIDENED_CLASSES` ("sign language interpreting" excluded) that is readable, at least one 64/30 s
  window long, and on its 16 screened frames has both shoulders valid AND at least one hand with >= 11 of 21 keypoints
  valid (conf >= 0.5) in more than 50% of the frames. All passing clips are taken. **H is its total duration**, recorded
  to the millisecond by `scripts/pc_select_subset.py` (it is a consequence of this rule, not a choice).
- **How2Sign subset** = seeded random subset (`np.random.default_rng(0)` permutation of the usable P-B/P-D list, taken
  until the summed duration reaches H; `scripts/make_how2sign_subset.py`): ONE list, used by both P-B' and P-D'.
- Every arm: the Part C recipe unchanged (3M clips, batch 32, lr 5e-5 after 5% warm-up then constant, the P-D objective
  with `--reg-norm mean` for the pose arms); config.json differs from P-A/P-B/P-D only in the corpus and its paths
  (`tests/test_pretrain_continue.py` TestRunConfig). Keypoints of hand-visible Kinetics: the OpenPose port
  (`scripts/openpose_torch.py`), through the same 61-point step as P-D.
- Evaluation as Part C: 3M checkpoint, frozen features, CorrNet head with 3 head seeds on CSL-Daily and PHOENIX-2014
  (6 runs per arm and dataset); dev WER of the best dev epoch.

## 1. Keypoint gate (passed)
The port reproduces How2Sign's shipped OpenPose output through the same 61-point step on 2,000 frames: (i) mean error
on keypoints both call valid < 2% of shoulder width, (ii) hand keypoints masked within 3 percentage points,
(iii) activity label agreement >= 95% of hand-windows unmasked in both. **Passed** on CPU (2026-11-11: 0.96%, 0.12 pp,
156/156) and on GPU with the batched code (2026-11-12: 0.96%, 0.10 pp, 100%).

## 2. Coverage condition (checked on the visibility table before the full keypoint extraction)
`scripts/keypoint_coverage.py`, 2,000 random training windows per corpus (seed 0, the training sampler), valid share of
every `window_targets` output at conf 0.5. Hand targets = right/left hand keypoints, right/left hand angles, right/left
fingertip distances, hand-interaction distances, activity. Reference = How2Sign
(`results/journal/20261111_keypoint_coverage_how2sign.json`; the P-D' subset is a random draw from it).
- If every hand target of hand-visible Kinetics is **>= 0.8 x How2Sign**, all readings are available.
- Otherwise "sign video needed" may not be claimed; that outcome is reported as **"not separable from target
  coverage"**. The other readings are unaffected.

## 3. Primary: corpus effect under the pose objective at matched size (P-C vs P-D')
Per dataset (CSL-Daily, PHOENIX-2014), frozen dev WER, 6 vs 6 runs (2 pretraining seeds x 3 head seeds):
d = mean(P-C) - mean(P-D') (positive = P-D' better). **Margins, fixed before the runs: m = 3.02 dev WER on CSL-Daily
and 1.66 on PHOENIX-2014**, i.e. 0.25 x the objective effect P-B - P-D measured at 53.7 h (12.07 and 6.62; P7).
- **"objective suffices"**: |d| <= m on both datasets, AND on each dataset the objective effect at H is large enough
  to be bounded by m: mean(P-B') - mean(P-D') >= 2m (6.04 dev WER on CSL-Daily, 3.32 on PHOENIX-2014; P-B' from its one
  pretraining seed x 3 head seeds). If |d| <= m on both datasets but this condition fails on either, the primary
  reading is **"inconclusive (objective effect at H too small to bound)"**.
- **"sign video needed"**: d > m with complete run separation (every P-D' run better than every P-C run) on both
  datasets, and the coverage condition met (else "not separable from target coverage").
- **"generic video better"**: d < -m with complete run separation on both datasets.
- **inconclusive**: anything else, including different readings on the two datasets (and the case above).
The exact two-sided permutation test (924 relabelings, Holm over the two datasets) is reported, **descriptive only**:
the runs are nested (3 head seeds within 2 pretraining seeds), so p reflects head-seed noise; the decision uses the
margin and the separation. Each arm's two pretraining-seed means are reported beside it.

## 4. Interaction at H (descriptive; one pretraining seed for the pixel arms)
I_H = (P-D' - P-C) - (P-B' - P-A'), per dataset, from run means (pose arms 6 runs, pixel arms 3 runs), in dev WER;
positive I_H = sign video helps the pose objective more than it helps pixel reconstruction. Reported against the same
margins m; no decision is attached.

## 5. Corpus-size result (descriptive; P-B vs P-B' rests on one pretraining seed of P-B')
P-D vs P-D' (6 vs 6 runs) and P-B vs P-B' (6 vs 3 runs), per dataset, run means and the pretraining-seed means. **Note fixed in advance:** every arm
sees 3M clips, so at duration H each clip is repeated about 53.707 / H times more often than at 53.7 h (H = 13.48 h:
about 4.0x). A difference therefore mixes corpus size with repetition; it is not attributed to either alone.

## 6. Secondary: the pose objective on generic video at matched size (P-C vs P-A')
Carried over from v1 (there P-C vs P-A), now at matched size: d' = mean(P-A') - mean(P-C) (positive = P-C better),
same margins: "helps" if d' > m with complete separation on both datasets; "no effect" if |d'| <= m on both; "hurts" if
d' < -m with complete separation on both; inconclusive otherwise.

## 7. Early check at 500k clips (mirrors Appendix A)
CSL-Daily dev gloss probe (`loop/run_probe.sh`, cross-validated protocol), paired by gloss (`scripts/probe_compare.py`):
**P-C seed 0 above P-A' seed 0 at 500k**: the lower bound of the 95% gloss-bootstrap interval of P-C - P-A' > 0.
Both are the 500k checkpoints of the 3M runs (warm-up 150k clips, as every 3M run). **If the check fails, P-D', the
seed-1 runs and all feature extractions and heads are not started; the human decides** (no automatic continuation).

## 8. Subset checks at 500k (pixel objective)
- **P-A' 500k probe inside P-A's 500k 95% gloss-bootstrap interval** (P-A seed 0, its existing 500k checkpoint).
- **P-B' 500k probe inside P-B's 500k interval** (`results/journal/20261021_probe_pB_500k`: 0.0319 [0.0280, 0.0361]).
Inside: "the subset is inert under pixel reconstruction". Outside: "the subset itself changes the features under the
pixel objective", and the comparisons that use that subset are labelled as confounded by it.
The interval is a gloss bootstrap: it covers probe sampling noise only, not variation between pretraining runs. A miss
(probe outside the interval) by less than the probe difference between P-A's two pretraining seeds at 1M
(|mAP(P-A seed 0, 1M) - mAP(P-A seed 1, 1M)|, dev-cv probe; seed 0 from `results/journal/20261021_probe_pA_1M`, seed 1
probed in phase 1 from its existing 1M checkpoint) is reported as **"within pretraining-seed noise"**, not as a subset effect.

## 9. Pass-matched secondary (descriptive)
At H = 13.48 h, 1M clips repeat each clip about as often as 3M clips over 53.7 h (1M clips / 48,520 s = 20.6 training
windows per second of video, vs 3M / 193,346 s = 15.5; ratio 1.33). At the **1M checkpoint**:
- **probe:** the dev-cv probe for all six pretraining runs (P-A' seed 0, P-B' seed 0, P-C seeds 0 and 1, P-D' seeds 0
  and 1): the four arms side by side, P-C vs P-D' (2 vs 2 pretraining runs), and P-D at 3M vs P-D' at 1M;
- **frozen WER ("one pretraining seed"):** feature extraction and the frozen-head protocol (3 head seeds, CSL-Daily and
  PHOENIX-2014) for **P-C seed 0 and P-D' seed 0 only**: P-C vs P-D' at 1M (3 vs 3 runs per dataset), the corpus effect
  under the pose objective at matched passes, and P-D at 3M (53.7 h, 6 runs) vs P-D' at 1M (H, 3 runs), the
  corpus-size effect at matched passes.
Same margins m as section 3, no decision attached. **The 3M comparison (section 3) stays primary.**

## Caveats written in advance
- **Resolution:** Kinetics clips are lower resolution than How2Sign's 1280x720 frontal close-ups (the 5,061 selected
  clips: 3,580 at 720p, 1,214 at 360p, the rest lower), with smaller hands; hand keypoints will be noisier and more often masked
  than P-D's even after selection. Section 2 measures this, and any P-C deficit is read together with it.
- **Composition:** hand-visible Kinetics is a selected, human-centred subset of generic video, not a random one; P-A' and
  the subset check (section 8) measure what the selection alone does under pixel reconstruction.
- **Size:** at H = 13.48 h the arms are not directly comparable with the 53.7 h arms (section 5); the primary result
  (section 3) compares arms of the same size only.

## Addendum 1 (2026-11-12, written after D2 and before any P-C data; status stays CONFIRMED)
Written after the coverage table (decision point D2) and before the keypoint extraction of hand-visible Kinetics, so
before any P-C pretraining, probe or WER exists. Human decision 2026-11-12: proceed as pre-registered.

**A1. D2 outcome: the coverage condition (section 2) is NOT met.** Table
(`results/journal/20261112_keypoint_coverage_table.md`; 2,000 sampled training windows per corpus, conf >= 0.5;
hand-visible Kinetics with the OpenPose port on the original clips, How2Sign from its shipped keypoints):

| target (valid share) | How2Sign | hand-visible Kinetics | ratio |
|---|---|---|---|
| hand keypoints, right | 0.177 | 0.151 | 0.85 |
| **hand keypoints, left** | 0.246 | 0.119 | **0.48** |
| hand angles, right | 0.319 | 0.338 | 1.06 |
| **hand angles, left** | 0.402 | 0.319 | **0.79** |
| fingertip distances, right | 0.270 | 0.286 | 1.06 |
| fingertip distances, left | 0.342 | 0.279 | 0.82 |
| hand-interaction distances | 0.268 | 0.221 | 0.82 |
| activity (both hands) | 0.627 | 0.570 | 0.91 |
| body keypoints (not in the condition) | 0.605 | 0.530 | 0.88 |
| body angles (not in the condition) | 0.770 | 0.576 | 0.75 |

| per frame | How2Sign | hand-visible Kinetics |
|---|---|---|
| both shoulders valid | 0.989 | 0.929 |
| right hand >= 11/21 valid | 0.509 | 0.554 |
| left hand >= 11/21 valid | 0.605 | 0.530 |
| either hand >= 11/21 valid | 0.761 | 0.808 |
| screening rule (shoulders and a hand) | 0.752 | 0.770 |
| body keypoints masked | 0.139 | 0.308 |
| right / left hand keypoints masked | 0.548 / 0.472 | 0.529 / 0.548 |

Two hand targets fall below 0.8x How2Sign: left-hand keypoints (0.48x) and left-hand angles (0.79x). Consequence, as
section 2 fixed in advance: **"sign video needed" cannot be claimed; a P-C deficit relative to P-D' is reported as "not
separable from target coverage".** "Objective suffices", "generic video better" and inconclusive remain available.
Likely explanation (not tested): many selected clips show hand-held instruments (guitar, ukulele, clarinet,
saxophone, accordion, recorder, flute among the classes with the highest pass rates), where the left hand sits on the
neck or keys, side-on or partly occluded; the left-hand keypoint target needs the left wrist and each left-hand point
valid in the same frame, which such views often break. Not a port error: in the keypoint gate the port matched
How2Sign's shipped left hand (masked share 45.8% vs 46.3%).

**A2. Resource rule at D3 (compute only; it changes no reading).** At D3, P-C seed 0's 500k dev-cv probe is compared
with P-D's existing 500k dev-cv probe, **0.0948** (`results/journal/20261021_probe_pD_diag1_regmean_500k`, 53.7 h; the P-D
3M run's own 500k checkpoint gives 0.0928, `20261022_probe_pD_3Mrun_500k`, recorded for reference only). If the P-C
value is **below the midpoint between P-A' at 500k and 0.0948**, the second P-C seed (P-C seed 1) and P-D' seed 1 are
not started without the human's decision; the seed-0 runs (P-A', P-B', P-C, P-D') are completed and reported. The
early check (section 7), every reading and every margin are unchanged.

**A3. Keypoint-extraction cost.** The extraction runs as one process, alone on GPU 0 (started only after P-B' seed 0
has finished), so that its GPU-hours are reportable; the per-frame rate is also known from the unshared timing pilot
(40.9 frames/s).

**A3 revised (human decision 2026-11-12, 22:05, still before any P-C data):** the keypoint extraction runs in parallel
with the other runs (P-B', P-A') to save time, as two processes; its own wall time is therefore shared and not
reported. The reportable keypoint-extraction cost is the unshared timing-pilot rate (40.9 frames/s, i.e. 9.3 GPU-h for
the 1,363,806 frames), re-measured later on an idle GPU if needed. Nothing else changes.

## Addendum 2 (2026-11-13, written before any P-C data; status stays CONFIRMED)
Written while the keypoint extraction of hand-visible Kinetics was still running, so before P-C seed 0 had started:
no P-C checkpoint, probe or WER existed (checked at each commit below).

**B1. The analysis is code, committed before the data.** `scripts/pc_stats.py` applies this rule mechanically (sections
3, 4, 5, 6 and 9 from the frozen-head records; D3 = sections 7, 8 and A2 from the probe records), with CPU tests on
synthetic records (`tests/test_pc_stats.py`). Commits: **`758980941ae3be6eab89f8e7c612cc86cfd50d98`** (2026-11-13
19:35:31 +0900) and the section 9 correction **`ac9a6d594b73f56b84623182b2ba0eeb2f031ea1`** (19:35:57 +0900; P-D at 3M
from both of its pretraining seeds' probes, since P-D' has two runs). The readings are produced by this code; any later
change to it is listed in a further addendum with its reason. Details the text above leaves implicit, fixed by the code:
- WER = dev WER of the best dev epoch (`best_dev_wer`), as in Part C.
- |d| = m counts as within the margin, and P-B' - P-D' = 2m meets the condition (tolerance 1e-9, for float error only).
- Complete separation is strict: every run of one arm has a lower WER than every run of the other.
- A reading needs every run of its design (section 3: 2 pretraining seeds x 3 head seeds for P-C and P-D', 3 runs of
  P-B'); if any run is missing (e.g. seed-1 runs held under A2), the section is reported as not available, not read from
  a partial design.
- Section 4: I_H is computed exactly as written, (P-D' - P-C) - (P-B' - P-A') in dev WER. **Sign label:** with WER
  (lower is better) a NEGATIVE I_H means that sign video lowers the pose objective's WER more than the pixel
  objective's; the label "positive I_H = sign video helps the pose objective more" in section 4 has the sign reversed.
  Section 4 is descriptive and has no decision attached, so only the label is corrected; the formula is unchanged.
- The coverage condition is recomputed from the two coverage records (section 2, A1): not met.

**B2. Costs (human decision 2026-11-13).** The size-matched arms are **not re-measured**. P-A', P-B', P-C and P-D' use
the recipes of P-A, P-B and P-D (P-C: P-D's objective on P-A's corpus type), whose unshared costs are measured (C1);
the keypoint-extraction cost is the unshared timing pilot: 1,363,806 frames / 40.9 frames/s = 9.3 GPU-h (projected from
the pilot). This replaces "re-measured later on an idle GPU if needed" in A3 (revised). No reading changes.

## Addendum 3 (2026-11-14, D3; revised the same morning before any 3M frozen WER of the size-matched arms existed; status stays CONFIRMED)

**C1. D3 outcome** (`results/journal/20261112_pc_early_check.json`, `20261112_pc_subset_check.json`;
`scripts/pc_stats.py --d3 --date 20261112`). Section 7 passed: P-C seed 0 0.0511 [0.0456, 0.0569] vs P-A' seed 0 0.0338
[0.0293, 0.0384] at 500k, paired P-C - P-A' +0.0173 [0.0130, 0.0219]. Section 8: both subsets inside their intervals,
"the subset is inert under pixel reconstruction" (P-A' 0.0338 in P-A's [0.0300, 0.0396]; P-B' 0.0339 in P-B's
[0.0280, 0.0361]; pretraining-seed noise 0.0008 not needed). **A2 triggered:** P-C 0.0511 < midpoint 0.0643 (between
P-A' 0.0338 and 0.0948).

**C2. Human decision 2026-11-14: hold, with a sequential seed rule.** History: the human first chose "run" (about 09:20;
phase 2 started 09:25 with P-D' seed 0 and P-B''s feature extraction), then revised it to "hold" at about 09:35. The
run-mode chain was stopped before P-C seed 1 started (its start was due 09:35:40; no seed-1 run, checkpoint or record
exists). P-B''s first CSL-Daily extraction was killed by the stop after 242 of 18,401 train files (an operational
error, not a result; its partial cache and record are removed by the human and it restarts). Phase 2 continues with
`scripts/pc_phase2_chain.sh 20261112 hold` (seed 0 of all four arms). In place of A2's hold:

1. **Sequential seed rule.** After the seed-0 runs of all four arms are evaluated (3M, 3 head seeds, CSL-Daily and
   PHOENIX-2014: 24 frozen heads), the seed-1 runs of P-C and P-D' are started **unless**, on **both** datasets, every
   P-D' run is better than every P-C run **and** mean(P-C) - mean(P-D') >= 2 x the largest pretraining-seed spread seen
   in Part C on that dataset: **5.34** dev WER on CSL-Daily, **2.54** on PHOENIX-2014.
2. **If seed 1 is not run:** sections 3-6 are computed from seed 0 and every result is labelled **"one pretraining
   seed, descriptive"**; no pre-registered reading is claimed. With the coverage condition not met (A1), a P-C deficit
   is described as **"not separable from target coverage"**.
3. **If seed 1 is run:** the design and readings are as confirmed (sections 3-6 with 2 pretraining seeds of P-C and P-D').

Details fixed by the code (`scripts/pc_stats.py`, `--sequential`; tests in `tests/test_pc_stats.py`; commit
**`d4ab913c3f698c53094d133de6945c36b890a9d8`**, 2026-11-14 09:41:38 +0900, before any 3M frozen WER of the size-matched
arms existed):
- "Better" = lower dev WER of the best dev epoch (`best_dev_wer`); every-run separation is strict, over the 3 seed-0
  runs of each arm per dataset; d >= threshold counts as met (tolerance 1e-9, for float error only).
- The rule is applied only when all 24 seed-0 3M heads of P-A', P-B', P-C and P-D' exist; before that it is "not yet
  decidable". The rule itself uses only P-C and P-D'.
- Thresholds: the largest Part C pretraining-seed spread is P-B's on both datasets, |mean over head seeds of seed 0 -
  seed 1| = 2.67 (CSL-Daily: 51.93 vs 54.60) and 1.27 (PHOENIX-2014: 43.97 vs 45.23); the thresholds are 2 x these
  rounded spreads, as fixed by the human (unrounded 2 x: 5.33 and 2.53). P-A: 0.77 / 0.53; P-D: 0.73 / 0.50.
- In item 2, "P-C deficit" on a dataset = the section 3 category "P-D' better" computed on seed 0 (d > m and every P-D'
  run lower); the categories are shown as descriptions ("within m", "P-C deficit beyond m, ..."), never as readings.
- If seed-1 runs exist for both P-C and P-D', the confirmed readings are produced whatever the rule said (item 3).
- When the rule says "seed 1 run", the seed-1 runs are started by hand through `scripts/pc_run.sh` (pretrain, then
  features, heads, paperprobe, probes), as in the confirmed design; sections 3, 4 and 6 stay not available until
  they are in.

**C3. Descriptive addition (no decision attached).** P-D' seed 0's 500k checkpoint is probed (dev-cv,
`loop/run_probe.sh`, `results/journal/20261112_probe_pDprime_500k`) and reported next to P-C and P-A' at 500k, all at H.
It enters no reading.

**C4. Order.** Two queued extras (PHOENIX-2014 3-block SignRep fine-tuning with temporal rescaling; frozen heads on
the released SignRep pooled latent on PHOENIX-2014) run only after every run of this design has finished.
