# B1: 500k frozen-WER control and regulariser-normalisation checks

Status: APPROVED 2026-11-25 (human), written before any B1 run (none has run). Arm IDs are the internal P-A..P-D'
(NOTE_ARM_NAMING.md); manuscript names: Kin-Pix (P-A), Sign-Pix (P-B), Sign-Pose (P-D). B1 trains no encoder: every
input checkpoint already exists.

Scope decision (human, 2026-11-25): the three-block fine-tuning of P-A / P-B / P-D is dropped.
This is addressed in the text (attribution claims scoped to frozen pooled-latent features); it is not part of B1.

## 1. Questions
- **Q2, 500k control with WER.** The mask-ratio / batch-composition control ("pixel at P-D settings") has
  only the gloss probe (Table A.10), and the paper shows that the probe can dissociate from frozen WER. Does it
  explain the P-B -> P-D gap in frozen WER?
- **Q3, regulariser normalisation.** Does the released SignRep code sum or average the variance and
  covariance terms over the latent dimension D, and what gradient share does each form send into the encoder at
  initialisation?

## 2. Q2: frozen WER of the 500k checkpoints
- **Checkpoints (all exist; 500k clips, 15,625 steps, not stopped early):**
  - pixel at P-D settings (P6a; mask 0.8, 16 videos x 2 windows):
    checkpoints/partC/20261102_p6a_pB_mask08_pairs_500k_s0/clips_500000.pth
  - P-B 500k (saved inside the P-B 3M run): checkpoints/partC/20261020_pretrain_pB_how2sign_3M_s0/clips_500000.pth
  - P-D 500k (the diag1 run of Table A.10, regulariser divided by D):
    checkpoints/partC/20261021_diag1_pD_regmean_500k_s0/clips_500000.pth
  - P-D pose terms only (P6b): checkpoints/partC/20261102_p6b_pD_poseonly_500k_s0/clips_500000.pth (descriptive)
- **Schedule check before any launch:** all four runs must share the same learning-rate schedule up to 500k clips
  (linear warm-up over 150k clips, then constant 5e-5), read from each run's train/config.json and train_log.jsonl
  (lr at the logged steps up to 500k). If they differ, the check is reported and B1 stops.
- **Evaluation:** PHOENIX-2014 100% labels (5,671 / 540 / 629 effective), frozen features with the Part C extractor
  (loop/run_extraction_partC.sh: 2 shards, fp32, pooled latent, 16-frame windows at stride 1), CorrNet head with
  head seeds 0, 1, 2: the protocol of Table 3 (configs as the Part C PHOENIX-2014 frozen heads, only the cache path,
  seed and work_dir changed). Primary split: dev (best dev epoch); test is reported only.
- **Quantity:** with m(.) the mean dev WER over the three head seeds,
  s = (m(P-B 500k) - m(pixel at P-D settings)) / (m(P-B 500k) - m(P-D 500k)).
- **Outcome rule:**
  - **uninformative** if m(P-B 500k) - m(P-D 500k) < 1.5 dev WER (twice the largest head-seed sd on PHOENIX-2014 dev
    in Table 3, 0.75); s is computed only if this gap is >= 1.5; otherwise
  - **explains little** if s < 0.25;
  - **partial** if 0.25 <= s <= 0.50;
  - **explains** if s > 0.50.
- P-D pose terms only is reported descriptively (its share of the same gap); it enters no rule.
- **Report:** per head seed dev and test WER for all four checkpoints, next to the means.
- Reference only (enters no rule): the 3M frozen PHOENIX-2014 dev WER of pretraining seed 0 (Table 3): P-A 43.63,
  P-B 43.97, P-D 38.23.

## 3. Q3: regulariser normalisation
- **Code check (done, read only, 2026-11-24): outcome "not released".** The released SignRep code, both the local
  copy (SignRep/: example_usage.py, models/final_models/FINAL_hiera_latent_model_head_v25_active.py,
  models/head_models/dict_head_v6_FINAL_thoughtful.py, models/hiera/*.py, augmentation/) and the upstream repository
  (github.com/ryanwongsa/SignRep, same layout), is inference only: no training loop, no loss, no variance /
  covariance regulariser, no discriminator. The SignRep paper (arXiv 2503.08529) writes both regularisers as sums
  over D: L_var = sum_{j=1..D} max(0, 1 - sigma_j) (Eq. 4) and L_cov = sum_{j != k} C_jk^2 (Eq. 6), with no 1/D.
- **Step-0 gradient share (descriptive, no rule):** from the shared initialisation of the 500k runs (start
  checkpoint md5 50bd5631; sign decoder and style discriminator initialised as in training with seed 0), on fixed
  batches (data and mask seed 1000, the batches of scripts/pd_grad_attribution.py), with no optimiser step:
  - encoder gradient norm of 1.0 L_var divided by that of the weighted pose terms, and the same for 0.004 L_cov,
    for the summed form; the D-normalised ratios equal the summed ones divided by 768 by construction (the losses
    are linear in that factor on the same batch), so the new information is the summed-form ratio at initialisation;
  - the mean and the maximum over dimensions of the per-dimension batch std of the pooled projection z_avg (the
    variance hinge has zero gradient in a dimension whose std is >= 1).
  The adversarial style term is excluded: at initialisation its gate is off (the running averages of the
  discriminator's matched and unmatched outputs both start at 0.5, so E_M > E_U is false and the term is zero).
  No replay beyond step 0 and no change to scripts/pretrain_continue.py.

## 4. Text changes by outcome (fixed now)
Every Q2 outcome is reported as one pretraining seed and descriptive, as for Table A.10.
- Q2 **explains little:** Table A.10 gains a frozen PHOENIX-2014 WER column; Sec. 5.2 "Mask ratio and batching"
  keeps "the two settings that come with the sign objective do not explain the gain" and adds the frozen-WER share s.
- Q2 **partial:** Sec. 5.2's sentence becomes: the mask ratio and batch composition explain part of the gain (s of
  the frozen WER gap at 500k, against 10% of the probe gap), so the objective effect is partly confounded with them;
  the abstract and Sec. 5.3 describe the P-B -> P-D gain as the effect of the objective together with its settings,
  each such sentence qualified as resting on a one-pretraining-seed, descriptive control;
  Limitations add the confound; Table A.10 gains the WER column.
- Q2 **explains:** Sec. 5.2 states that, in frozen WER at 500k, the mask ratio and batch composition account for most
  of the P-B -> P-D gap; the attribution of the gain to the objective (abstract, introduction, Sec. 5.2-5.3,
  conclusion) is withdrawn in favour of "the objective together with its mask ratio and batch composition", each
  such sentence qualified as resting on a one-pretraining-seed, descriptive control; the
  confound becomes a main limitation; Table A.10 gains the WER column.
- Q2 **uninformative:** reported in App. A only (frozen gap at 500k below 1.5 dev WER); Sec. 5.2 unchanged apart from noting that
  the WER control could not be read.
- Q3 **not released** (the outcome found): App. A replaces "We cannot tell from the SignRep paper whether its
  implementation averaged over dimensions" with: the released SignRep code is inference only and contains no
  training loss; the paper writes both terms as sums over D (its Eqs. 4 and 6); we report the normalisation as a
  deviation. The step-0 ratios are added next to the 500k ratios (App. A and the caption of Fig. 3b).
  (Pre-specified alternatives, not applicable: **normalises** -> described as SignRep's own implementation;
  **sums** -> kept as a deviation, citing the code.)

## 5. Run handling (fixed now)
- No recipe, setting or seed change after launch. Head configs are generated, smoke-tested on the PHOENIX-2014 smoke
  subset and committed before launch; each run writes results/journal/{date}_b1_*_s{seed}/ with metrics.json.
- **No inspection of partial results:** during runs only liveness and failure checks (process alive, non-finite loss
  in train.log); no dev WER is read before all 12 heads have finished; s and the outcome are computed by a stats
  script committed before launch.
- **Diverged run** (non-finite mean training loss for an epoch, or best dev WER >= 95): kept and reported with its
  values; it counts in the outcome as it is. **Infrastructure failure** (killed, OOM, machine fault): rerun with the
  identical config into the next series folder (_r2), as for E9.
- **Best dev epoch = last epoch:** flagged in the text, not extended.
- GPU-hours are reported only where gpu_procs.log shows no other process on GPU 0.

## 6. Cost (planning)
- 4 PHOENIX-2014 extractions x ~5.9 GPU-h (861,048 windows at ~40 windows/s; the unshared P-B 3M PHOENIX-2014
  extraction took 5.914 GPU-h, results/journal/20261028_extract_pB_3M_phoenix) = ~24 GPU-h.
- 12 frozen heads at ~2.5 min/epoch x 40 epochs (Part C PHOENIX-2014 heads, 3 in parallel): ~1.7 h wall per
  checkpoint, <= ~20 GPU-h.
- Step-0 gradient share: a few minutes of GPU.

## 7. Deviation (recorded 2026-11-27, after the results)
- Human decision: the step-0 gradient-share numbers (results/journal/20261125_b1_grad_step0) are not reported in the manuscript; section 4's plan to add them to App. A and the Fig. 3b caption is not carried out.
