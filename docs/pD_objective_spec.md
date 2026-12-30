# P-D objective specification: SignRep objective on How2Sign (Part C Phase 2)

Status: written 2026-10-21, before any P-D code; updated through 2026-10-22. Implementation:
`scripts/pretrain_continue.py --objective signrep [--reg-norm mean]` (pixel MAE stays the default). This file is the reference for every target, loss term, weight, mask
ratio and head; each place where we must differ from the paper is marked **DEVIATION** and says how we
handle it.

## The P-D objective from 2026-10-22: SignRep objective + `--reg-norm mean`
The objective used for every P-D run from 2026-10-22 on (3M run P2a and items P2b-P2e) is the SignRep
objective specified below, with L_var and L_cov divided by D = 768 (`--reg-norm mean`, VICReg convention).
The runner objective is `loop/run_pretrain.sh ... signrep-regmean`. Everything else is unchanged and
identical to P-B: paper loss weights, mask 0.8, targets, decoder, discriminator, optimizer, schedule,
corpus, batches.

**Why** (details in "Pre-registered interpretation" below):
1. **The paper-literal objective failed its 500k pilot.**
   - The probe fell to 0.0079, below P-B 500k (paired -0.0240, CI [-0.0279, -0.0204]) and below its own
     shuffled-label control.
   - The summed regularizers dominated: 0.004 L_cov = 88 and 1.0 L_var = 40 against L_recon 4.1 at
     500k. They sent 410x (var) and 719x (cov) the reconstruction gradient into the encoder, so the pose
     signal was ~0.1% of the encoder update, and L_recon stopped improving after ~50k windows.
2. **Pre-registered diagnostic 1 (`--reg-norm mean`, the only change) passed the criterion.**
   - The probe reached 0.0948 vs P-B 500k 0.0319: paired +0.0629, CI [+0.0554, +0.0713].
   - L_recon carried the encoder gradient (7.9 vs 0.58 / 0.65) and was still falling at 500k.
3. **This is an objective-internal change.** P-B has no regularizers, so the P-B vs P-D comparison stays
   "only the objective differs" (human, 2026-10-21). Diagnostics 2-3 (SignRep optimizer recipe,
   consecutive frames) were not needed for the go signal.
4. **How to report it:** as a deviation from the paper. The paper writes plain sums with weights 1.0 and
   0.004, and per its Table "tab:hyp" these weights apply to the summed terms. Our 768-dim z_avg with
   paper-literal sums made the regularizers dominate under our recipe (lr 5e-5, no layer decay, no
   clipping). We cannot tell from the paper whether its code averaged over dimensions.

## Sources (read in full)
- **Paper:** Wong, Camgoz, Bowden, *SignRep: Enhancing Self-Supervised Sign Representations*,
  arXiv 2503.08529v1 (11 Mar 2025). Read from the arXiv LaTeX source: Sec. 3 *Sign Priors*, Sec. 4
  *SignRep Architecture*, Sec. 5 *Objectives*, Sec. 6.x setting and ablation (Table "retrieval_ab"),
  Appendix A1 *Human Pose Extraction* (keypoint indices, activity rule), A3 *Implementation Details*
  (weights and target scales, Table "tab:hyp"), A4 *Discriminator Setup*, and Fig. A1 (61-keypoint
  layout).
- **Released SignRep inference code** (`SignRep/`, read only): the paper describes the decoder in
  prose; the code pins it exactly.
  - `models/final_models/FINAL_hiera_latent_model_head_v25_active.py`: `fc`, `active_head`.
  - `models/head_models/dict_head_v6_FINAL_thoughtful.py`: upsampler and per-prior heads.
  - `models/hiera/hiera_nodec_mae.py`: encoder pooling.
  - `example_usage.py`: head dimensions.
- **Our data:** How2Sign train 2D OpenPose release, verified 2026-10-21
  (`docs/how2sign_keypoint_coverage.tsv`); statistics measured below.

## What stays IDENTICAL to P-B (EXTENSION_PLAN.md Part C; user rule: only the objective changes)
- **Start:** K400-MAE Hiera-B 16x224 checkpoint (md5 50bd5631), strict load.
- **Corpus:** the same 26,051 usable How2Sign clips (`data/subsets/how2sign_pB_train_usable.tsv`), the
  same resized clips (`rgb_front_256`).
- **Frames:** time-based sampling, 16 frames one every 4/30 s (2.133 s window), whatever the fps.
- **Pixel pipeline:** RandomResizedCrop 224 (scale 0.5-1, ratio 3/4-4/3, one crop for all frames of a
  window), no flip, ImageNet normalization, bf16 autocast.
- **Optimizer:** AdamW (0.9, 0.95), weight decay 0.05 (not on biases, norms, pos embeds); lr 5e-5;
  warmup 5% of the budget, then CONSTANT; batch 32 windows; budget 3M windows; checkpoint every 500k;
  seed 0; drop path 0.

## Encoder pass (paper Sec. 4; released `hiera_nodec_mae.py`)
- **Mask:** ratio **0.8** (paper A3). Official Hiera mask units (1x8x8 tokens at stage 1): 392 units,
  80% removed, 78 kept per clip, drawn with `get_random_mask`.
- **Encoder output:** `Hiera.forward(x, mask)` from the official code (third_party/hiera, unmodified).
  It returns the last-stage tokens of the KEPT units, `z_emb` of shape (B, K = 312, 768): 78 units x
  2 x 2 tokens, since the MAE config has q_pool = 2 (SignRep's `mae_hiera_base_16x224` has the same
  config). This is exactly what SignRep's `forward_encoder` pools (its `norm` and `head` are Identity).
- **Pooling:** `z_lat = mean_k z_emb` (B, 768). This is the "latent" that our feature extractor writes
  at test time (no mask), so P-D checkpoints are probed with the same code as P-A/P-B.
- **No pixel decoder:** the MAE decoder, multi-scale fusion heads and encoder_norm are not used and not
  trained (requires_grad False). They are saved unchanged in `model_state`, so P-D checkpoints keep the
  key layout that `check_ckpt_loads.py` / `extract_ckpt_features.py` / `run_extraction_partC.sh` load.

## Sign decoder (paper Sec. 4 "Sign Decoder"; exact layers from the released code)
| part | layers | output |
|---|---|---|
| projection `fc` | LayerNorm(768) -> Linear(768, 768, bias=False) on `z_lat` | `z_avg` (B, 768) |
| temporal upsampler | Conv1d(768, 512, k=1) -> GELU -> ConvTranspose1d(512, 384, k=16) on `z_avg` as (B, 768, 1) | `z_up` (B, 16, 384): one vector per input frame |
| prior heads g_P | one Linear(384, dim_P) per prior, applied per frame (released config: `hidden_dim None`) | (B, 16, dim_P) |
| activity head | Linear(768, 128) -> GELU -> Linear(128, 2) on `z_avg` (no sigmoid in the released code) | (B, 2) = [LH, RH] |

Init: PyTorch defaults. The decoder is dropped after pretraining; downstream uses the encoder only.

## Keypoints: 61-point skeleton built from OpenPose (paper A1, Fig. A1)
The paper's layout is 19 body + 21 right-hand + 21 left-hand points. How2Sign's OpenPose output
(BODY_25 + 2 x 21 hand + 70 face, pixel coordinates in the 1280x720 frame, with confidences) covers every
one of them:
| paper index | meaning | OpenPose source |
|---|---|---|
| 0, 1, 2 | right shoulder, elbow, wrist | BODY_25 2, 3, 4 |
| 3, 4, 5 | left shoulder, elbow, wrist | BODY_25 5, 6, 7 |
| 6, 7 | right hip, left hip | BODY_25 9, 12 |
| 8 | nose | BODY_25 0 |
| 9, 10, 11 | left eye: inner corner, centre (pupil), outer corner | face 42, 69, 45 |
| 12, 13, 14 | right eye: inner corner, centre (pupil), outer corner | face 39, 68, 36 |
| 15, 16 | left ear, right ear | BODY_25 18, 17 |
| 17, 18 | left / right mouth corner | face 54, 48 |
| 19-39 | right hand: wrist, thumb 4, index 4, middle 4, ring 4, pinky 4 | hand_right 0-20 (same order) |
| 40-60 | left hand, same order | hand_left 0-20 |

"Right" means the signer's right. The paper figure draws the right hand on the image's left, and
OpenPose's right hand and iBUG face points 36-41 are also the signer's right.

**Measured on 2,671 frames from 300 random usable clips:**
- Exactly one person in every frame.
- Share of keypoints with confidence > 0.5:

  | keypoints | conf > 0.5 |
  |---|---|
  | shoulders, elbows, body wrists | 97-100% |
  | nose, eyes, pupils, mouth corners, left ear | >= 99.4% |
  | right ear | 33% |
  | hips | 3-6% (the frame ends near the waist) |
  | hand keypoints | right 44.5%, left 51.6% |
- Shoulder width: median 221 px (p5-p95: 200-243).
- **Frame alignment:** in 200 sampled clips, the resized clip, the original and the JSON count agree on
  frame count and fps (0 mismatches). The keypoint for sampled frame index i is therefore JSON
  `<clip>_<i:012d>_keypoints.json`.

**Cache:** the 61 x (x, y, conf) array per frame is precomputed once into
`data/how2sign_kp61/<clip>.npy` (float32, (num_frames, 61, 3), raw pixel coordinates; frames without a
JSON get conf 0) by `scripts/build_how2sign_kp61.py`. All target maths runs at training time from this
cache, in tested code.

**DEVIATION 1 (2D vs 3D):** the paper uses 3D keypoints and joint angles from a sign-specific 3D pose
estimator (Ivashechkin et al. 2023). How2Sign gives 2D OpenPose only. Every coordinate prior has 2
components instead of 3, and the angles are redefined as 2D planar angles (below). We cannot run their
estimator (its 3D lifting model is not part of this workspace), and the go/no-go question is whether
pose-derived targets help at all. 2D frontal keypoints carry the hand-shape, position and interaction
information the priors are built for. Depth is lost.

**DEVIATION 2 (no bone-length standardization):** the paper converts angles back to keypoints with
median bone lengths, so every signer gets the same body shape. In 2D a bone's projected length also
encodes its out-of-plane angle (foreshortening), so forcing fixed lengths would delete real
information. We normalize position and size only:
- **origin:** the window's median shoulder midpoint;
- **scale:** the window's median shoulder width `s` (both over frames whose two shoulders are valid);
- **coordinates:** `(p - origin) / s * U`, with `U = 0.35`.

`U = 0.35` makes one unit approximately a metre (adult shoulder-joint width ~0.35 m). That keeps the
paper's target scales ψ, the smooth-L1 transition (beta = 1) and the activity threshold in the same
numeric range as the paper's (presumably metric) 3D units. This is an ASSUMPTION; the paper does not
state its units. Windows with no frame where both shoulders are valid get no pose targets at all
(everything masked).

**DEVIATION 3 (confidence):** paper: "only using keypoints with over 50% confidence ... masking missing
keypoints". We keep 0.5 (`--kp-conf 0.5`), but OpenPose confidences are not calibrated like their
estimator's. As measured above, about half of all hand keypoints fall below 0.5 and are masked. The
flag allows a later threshold ablation; we do not tune it.

## Sign priors (targets), per sampled frame t = 1..16 (paper Sec. 3, A1, Table "tab:hyp")
Valid keypoint = conf >= kp-conf in a frame that has a JSON. A derived value is valid only if every
keypoint it uses is valid. Masked values add nothing to the loss and do not count in its mean.

| prior | paper shape | ours | definition (ours) | weight w | scale ψ |
|---|---|---|---|---|---|
| body keypoints P^{b,k} | 61 x 3 | 61 x 2 | all 61 points, normalized as above | 10 | 1 |
| right / left hand keypoints P^{h,k} | 21 x 3 each | 21 x 2 each | hand points minus that hand's wrist (19 / 40), then `/ s * U` | 10 each | 2 |
| right / left hand angles P^{h,a} | 41 x 2 each | 35 x 2 each | sin, cos of 35 2D angles (see below) | 10 each | 1 |
| body angles P^{b,a} | 22 x 2 | 17 x 2 | sin, cos of 17 2D angles (see below) | 10 | 1 |
| fingertip distances P^{h,d} | 5 x 11 x 3 each | 5 x 11 x 2 each | vector (dst - src) `/ s * U`; left src {44,48,52,56,60}, dst {40,41,44,45,48,49,52,53,56,57,60}; right: same minus 21 | 20 each | 4 |
| hand-interaction distances P^{b,d} | 12 x 22 x 3 | 12 x 22 x 2 | vector (dst - src) `/ s * U`; src = wrist + 5 fingertips of each hand {19,23,27,31,35,39,40,44,48,52,56,60}; dst {0,3,6,7,10,13,15,16,17,18,19,23,27,31,35,39,40,44,48,52,56,60} | 20 | 1 |
| signer activity P^{h,act} | 2 per window | 2 per window | see below | 0.2 | - |

The paper's "distance" priors have a trailing dimension of 3 = (dx, dy, dz), so they are coordinate
differences, not scalar norms. We use (dx, dy). Self-pairs (for example a fingertip to itself) give a
constant zero and are kept so the layout matches the paper's.

**Angles (DEVIATION 1, our 2D definitions).** The angle of a bone a->b is `atan2(y_b - y_a, x_b - x_a)`.
The angle at a joint is the signed difference between the child bone and its parent bone, wrapped to
(-pi, pi]. The target is (sin, cos) of each angle.
- **Hand, 35 per hand:**
  - 20 bone orientations: wrist -> each finger base (5), then base -> j2 -> j3 -> tip along each finger
    (15);
  - 15 joint angles: 3 per finger, at the base, j2 and j3.
- **Body, 17:**
  - 11 bone orientations: right upper arm 0->1, right forearm 1->2, left upper arm 3->4, left forearm
    4->5, shoulder line 0->3, right hand axis 19->28 (wrist -> middle base), left hand axis 40->49, eye
    line 13->10, mouth line 18->17, ear line 16->15, head axis 8 -> mouth centre (17+18)/2;
  - 6 joint angles: shoulder (shoulder line vs upper arm), elbow (upper arm vs forearm), wrist (forearm
    vs hand axis), each side.

The paper's 41 and 22 are 3D joint rotations from their estimator. The counts differ; the content
(finger flexion, hand orientation, arm and head posture) is the same kind.

**Signer activity (paper Sec. 3 and A1).** A hand is inactive (target 0), otherwise active (1), if
BOTH hold over the window:
1. its wrist is below the "middle of the stomach" in every frame where the wrist is valid;
2. the sum, over its 21 keypoints and 2 coordinates, of the temporal std (in U units) is below 0.4.

The paper's line is the mean y of {0, 3, 6, 7} (shoulders and hips).
- **DEVIATION 4 (hips):** hips are almost never valid in How2Sign framing (3-6%). Where the hips are
  visible (conf > 0.3, 1,692 frames) they sit a median 1.30 shoulder widths below the shoulders (p10
  1.17, p90 1.45). So the line is `shoulder-mid y + 0.65 * s` (half way between shoulders and hips).
- **DEVIATION 5 (threshold, recalibrated after measuring):** the paper's 0.26 sums 63 values (21 x 3D),
  i.e. 0.173 for our 42. On 2,000 random P-B windows, the 5th percentile of our std-sum is already 0.61
  for all hands. Two reasons: 2D OpenPose jitters more than their bone-normalized 3D estimator, and our
  windows last 2.133 s instead of ~0.5 s of consecutive frames. With 0.173 only 0.4-0.8% of hands came
  out inactive, an almost constant target. Among the hands below the stomach line (24% of hands with
  enough keypoints), the std-sum histogram has a small still mode below 0.4 (34 + 20 of 597 hands), then
  a flat stretch, then the moving bulk at 1.5-3. We set the threshold to 0.4, the end of that still
  mode. Inactive hands remain rare: 0.9% of valid activity targets at kp-conf 0.5 (1.2% at 0.3), measured
  with `activity()` on the same 2,000 windows. The histogram above counted hands with no valid wrist as
  "below"; `activity()` does not, hence fewer than the 54 hands below 0.4. How2Sign sentence clips
  seldom contain a resting pose.
  Missing keypoints: the sum is (mean std over valid keypoint-coordinates) x 42.
- **Masking bias:** hands with too few valid keypoints are masked. That is 37% of hands, and about a
  fifth of them (328 of 1,490) have the BODY wrist below the stomach line, i.e. probably resting hands
  that OpenPose misses. So inactive hands are under-represented among the valid targets.
- **Masking:** the target is masked if the hand has fewer than 8 frames with at least 11 valid hand
  keypoints. Both conditions come from A1's description.

**Measured target coverage** (share of valid elements on the same 2,000 random P-B windows at both
thresholds; measurement only, the objective uses 0.5):

| prior | valid at kp-conf 0.5 | at 0.3 | ratio |
|---|---|---|---|
| body angles | 0.770 | 0.865 | x1.12 |
| body keypoints | 0.605 | 0.740 | x1.22 |
| hand angles (right / left) | 0.319 / 0.402 | 0.545 / 0.620 | x1.71 / x1.54 |
| hand keypoints (right / left) | 0.177 / 0.246 | 0.477 / 0.569 | x2.69 / x2.31 |
| fingertip distances (right / left) | 0.270 / 0.342 | 0.489 / 0.564 | x1.81 / x1.65 |
| hand-interaction distances | 0.268 | 0.495 | x1.84 |
| activity (both hands) | 0.627 | 0.855 | x1.36 |

Every ψ-scaled target is within about ±1 (p99 of the per-window maximum <= 1.0). Hand keypoints have
low coverage because both the keypoint and its wrist must reach 0.5.

## Losses (paper Sec. 5; weights from Table "tab:hyp")
- **Reconstruction:** `L_recon = sum_P w_P * SmoothL1(y_hat_P, psi_P * y_P)`. SmoothL1 has beta = 1
  (PyTorch default; the paper says "smooth L1" without a beta). Each prior's term is the mean over its
  valid elements in the batch (masked elements excluded from numerator and denominator); a prior with
  no valid element contributes 0. The activity term is SmoothL1 on (B, 2) against 0/1 (released head
  outputs raw values, so no sigmoid), weight 0.2.
- **Variance:** `L_var = sum_j max(0, 1 - sigma_j)` over the 768 dims of `z_avg`, where `sigma_j` is
  the batch std with N - 1 (paper eq. 3-4), weight 1.0. **DEVIATION 6 (numerical):**
  `sigma_j = sqrt(var_j + 1e-4)` as in VICReg; the paper writes no epsilon, but the plain sqrt has an
  infinite gradient at 0.
- **Covariance:** `C = (1/N) sum_i (z_i - zbar)(z_i - zbar)^T` (paper eq. 5, 1/N),
  `L_cov = sum_{j != k} C_jk^2`, weight 0.004. Both regularizer sums are the paper's (VICReg divides by
  D; the paper does not). The pilot logs each term so its scale against `L_recon` is visible.
- **Adversarial style:**
  - `z_style`: the Gram matrix of `z_emb` tokens averaged over its column dimension, so
    `z_style = mean_k (Z^T Z / K)[:, k]` (768). **DEVIATION 7 (assumption):** the Gram normalization
    is not stated. We divide by the token count K; with the column mean this gives the "relatively
    small magnitude" the paper mentions, which the discriminator scales by 100.
  - Pairs: for window i, the positive is (z_avg_i, z_style of the OTHER window of the same video), the
    negative is (z_avg_i, z_style of a window from a different video, drawn uniformly from the rest of
    the batch).
  - Encoder loss, only when `E_M > E_U`:
    `L_adv = mean_i [ max(0, D(pos_i) - E_U)^2 + max(0, E_M - D(neg_i))^2 ]`, weight 2.0. The gradient
    reaches the encoder through both `z_avg` and `z_style`; discriminator weights get no gradient from
    it.
  - `E_M` / `E_U`: EMAs of the discriminator's mean output on matched / unmatched pairs, momentum 0.1
    (`E <- 0.9 E + 0.1 batch_mean`), initialized at 0.5. The adversarial loss is therefore off until
    the discriminator separates the pairs.
- **Total encoder loss:** `L = L_recon + 1.0 L_var + 0.004 L_cov + 2.0 L_adv`.
- **Ablation switches:** `--signrep-off` takes any subset of
  `{angle, kpt, dist, act, var, cov, adv}`; a switched-off term is not computed and is logged as
  null. `--mask-ratio` stays available (paper ablation "mask"). The defaults are the full objective.

## Discriminator (paper Sec. 5 "Style Agnostic", A4)
- **Style branch:** `100 * z_style` -> Linear(768, 768) -> GELU -> Linear(768, 768) -> GELU ->
  LayerNorm(768).
  - **Interpretation:** A4 says "all linear layers, except the final linear layer, are followed by
    GELU". We read "final" as the discriminator's output layer, so the style branch's second Linear is
    followed by GELU too.
- **Judge:** concat [`z_avg`, style] (1536) -> four spectral-normalized Linear layers
  1536 -> 768 -> 768 -> 768 -> 1, GELU after the first three, sigmoid output.
- **Training:** BCE (1 matched, 0 unmatched) on DETACHED `z_avg` / `z_style`, positives and negatives
  of the same batch, trained simultaneously, one discriminator step per encoder step.
- **Optimizer:** AdamW betas (0.5, 0.9), weight decay 1e-3, lr 1e-4.
  - **DEVIATION 8:** the paper uses 50k warmup iterations then cosine; we use the same 5% warmup +
    constant shape as the encoder.

## Batches (paper A2: "two sequences from the same video" per batch item)
**DEVIATION 9 (vs P-B, needed by the style loss):** a batch is 16 videos x 2 windows = 32 windows,
instead of P-B's 32 videos x 1 window. The two windows of a video get independent time offsets and
independent random crops, with the P-B crop policy. Everything counts in WINDOWS: 3M windows = 93,750
steps of 32, as in P-B. Per epoch, the 26,051 videos are a seeded permutation, as in P-B. P-D keeps
the pairing even when `adv` is switched off, so the ablations differ only in the loss.

## Recipe differences from the paper that we keep at P-B's values on purpose (user rule)
The paper's own SignRep recipe is not reproduced; P-D is P-B with the objective swapped.
| item | paper (A3) | P-D (= P-B) |
|---|---|---|
| frames | 16 CONSECUTIVE frames | 16 frames one every 4/30 s (2.133 s) |
| lr / schedule | 1e-4, 50k warmup, cosine | 5e-5, 5% warmup, constant |
| layer-wise lr decay | 0.85 | none |
| gradient clipping | 1.0 | none |
| weight decay | 0.5 (AdamW) | 0.05 |
| batch / iterations | 20 / 500k (10M windows) | 32 / 93,750 (3M windows) |
| drop path | 0.1 | 0 |
| augmentation | RRC 256->224, Planckian jitter, Gaussian blur, grayscale | RRC (scale 0.5-1) only |
| corpus | YouTube-SL-25 (large, many signers, upper-torso crops) | How2Sign train, 53.707 h, ~11 signers, full 16:9 frame |
| model selection | best WLASL retrieval checkpoint | fixed budget, checkpoints every 500k, no selection |

Risks from these:
- **No gradient clipping with an adversarial term:** possible spikes; logged per step.
- **Full 16:9 frame instead of an upper-torso crop:** hands occupy fewer pixels.
- **Consecutive vs strided frames:** CSL-Daily probes extract 16 consecutive frames (stride 1), so all
  three arms are evaluated off their pretraining stride. This is equal across arms.

## What the pilot must show (EXTENSION_PLAN go/no-go, early)
- **Losses:** every term logged per `--log-every` steps, plus the share of valid targets per prior and
  `D` accuracy, `E_M`, `E_U`.
- **Collapse check:** the batch std of `z_avg` and of `z_lat` (mean over dims) must not fall towards
  0. The variance loss should approach 0 without the reconstruction terms rising.
- **Probe:** dev-cv gloss probe (`loop/run_probe.sh`, latent features, same extractor as P-A/P-B) on
  the P-D 500k checkpoint and on P-B's own 500k checkpoint, each with the repeated-CV std and the gloss
  bootstrap CI, plus the paired comparison below.
- **Anchors (latent readout):** the start checkpoint (Kinetics-MAE latent, 0.0325) and SignRep LATENT
  (`results/journal/20261021_probe_anchor_signrep_latent`: SignRep's mean-pooled pre-norm encoder
  output, `extract_signrep_features.py --feature-key latent`, CSL-Daily dev). Every P-D comparison uses
  the latent anchor. The projected-feature value 0.1355 (`z_avg`, `data/signrep_features`) is a note
  only: it is a different readout.

## Pre-registered interpretation
Written 2026-10-21 while the 500k pilot was still training, before any P-D probe result existed. It is
not changed after the results are seen.

**Primary comparison.** P-D 500k (`checkpoints/partC/20261021_pilot_pD_signrep_500k_s0/clips_500000.pth`)
against P-B 500k (`checkpoints/partC/20261020_pretrain_pB_how2sign_3M_s0/clips_500000.pth`). The schedules
are identical up to 500k (warmup 150k, then constant 5e-5), so the comparison is at equal budget.
- **Method:** paired per-gloss AP difference on the same CSL-Daily dev clips, same dev-cv seed-0 split
  (`scripts/probe_compare.py` on both `probe_scores.npz`).
- **"Above":** the lower bound of the 95% gloss-bootstrap CI of (P-D - P-B) is > 0. Each probe's
  `map_cv_std` (split noise) is reported next to it.

**Context, not part of the criterion:**
- the SignRep-latent anchor and the start checkpoint (same readout);
- the training sanity checks: finite losses, reconstruction terms decreasing, no collapse (`std_z_avg`
  and `std_z_lat` not falling towards 0).

**Outcome A: P-D above P-B.** P-D continues to 3M under the Part C plan (3M run, CSL-Daily + PHOENIX-2014
extraction, frozen WER). The decisive go/no-go is P-D vs P-A in frozen WER, not this probe.

**Outcome B: P-D not above P-B.** No conclusion about the objective yet. The diagnostic order below was
revised by the human on 2026-10-21, while the pilot was still training and before any P-D probe result
existed. Each step is ONE 500k pilot under the pilot's settings plus the listed change. Each is read
with the same primary criterion (paired CI against P-B 500k) and goes ahead only if the previous one is
also "not above".

1. **`--reg-norm mean`:** L_var and L_cov divided by D = 768 (VICReg convention); weights unchanged.
   This is an objective-internal change, so no P-B counterpart is needed.
2. **SignRep optimizer recipe ON TOP of `--reg-norm mean`:** lr 1e-4, `--layer-decay 0.85`,
   `--grad-clip 1.0`, 5% warmup then constant (no cosine). If this rescues P-D, P-B gets the same
   recipe (P-B-diag 500k) before any objective-vs-corpus attribution: "only the objective changes" no
   longer holds.
3. **Consecutive frames on BOTH arms** (`--frames consecutive`, P-B-consec and P-D-consec 500k, on top of
   steps 1-2 for P-D). Main runs stay at 2.133 s.

**Why reg-norm comes first and clipping second.** At the start of training P-D's pre-clip gradient norm
is ~1,100-1,350 (10-step smoke test), and almost all of it comes from the variance and covariance
terms. Clipping at 1.0 under the paper-literal sums would shrink the whole update, the pose
(reconstruction) gradient included, ~1,000-fold. That would test "a tiny pose gradient", not SignRep's
recipe. With `--reg-norm mean` the regularizer gradients become comparable to the reconstruction
gradient, so the clip acts as intended. Gradient attribution on the 640-window test checkpoint (a code
check, not a result) points the same way: encoder gradient norm from L_recon 8.3, from 1.0 L_var 5,708,
from 0.004 L_cov 3,371; under mean, var 7.4 and cov 4.4. The pilot report gives the same measurement on
the 500k checkpoint (`scripts/pd_grad_attribution.py`).

**Note on `--reg-norm mean` with the paper's weights:** 0.004 x L_cov / 768 makes the covariance term very
small. At 140k windows of the pilot, 0.004 L_cov = 86 would become ~0.11 and 1.0 L_var = 45 ~0.06. Step
1 therefore tests "regularizers present but no longer dominant", not a re-tuned VICReg balance.

**Remaining suspects (read from the pilot's logs; no separate run in the order above):**
- **Hand coverage:** at kp-conf 0.5 the hand-keypoint targets cover 18% (right) / 25% (left) of their
  elements; 48% / 57% at 0.3 (table above). The per-prior hand losses show whether these priors are
  learned at all.
- **Window length** (confirmed by the human): the decoder predicts 16 poses spread
  over 2.133 s from ONE pooled vector; SignRep uses 16 consecutive frames (~0.5 s). This is diagnostic
  step 3.

**Window-length rule (human, 2026-10-21):** any window-length diagnostic runs on BOTH P-B and P-D, with
16 consecutive frames (`--frames consecutive`). Main runs stay at 2.133 s.

**Diagnostic flags, ready (code + tests, no runs; all off by default).** In `scripts/pretrain_continue.py`:
- `--reg-norm {sum,mean}` (signrep);
- `--layer-decay 0.85`: lr x 0.85^(25 - layer); embeddings = layer 0, block i = i + 1, decoders/heads =
  25;
- `--grad-clip 1.0`: global norm, main optimizer only, pre-clip norm logged as `grad_norm`;
- `--frames consecutive` (both objectives).

Tests: `tests/test_pretrain_diagnostics.py` and `tests/test_pd_grad_attribution.py`. 10-step GPU smoke
tests pass for both objectives with the flags on.

**Pilot result (2026-10-21, recorded after the pre-registration above; criterion unchanged):** OUTCOME B.
- **Probes:** P-D 500k 0.0079 (cv 0.0080 +- 0.0002) vs P-B 500k 0.0319 (cv 0.0305 +- 0.0006). Paired
  P-D - P-B = -0.0240, 95% CI [-0.0279, -0.0204]; P-D is better on 16% of glosses.
- **Anomaly:** P-D sits below its own shuffled-label control (0.0103), while every other encoder is at
  ~0.011.
- **Not a collapse:** the features have effective rank 73 (P-B 22, SignRep latent 64), but vary ~6x
  more between windows of one clip than between clips (1.18 vs 0.20).
- **Losses:** the regularizers dominated throughout. At 500k, 0.004 L_cov = 88 and 1.0 L_var = 40 vs
  L_recon 4.1. Encoder gradient norms: L_recon 163, var 66,812, cov 116,969. L_recon flat since ~50k.
  The discriminator stayed at chance.
- **Records:** `results/journal/20261021_pD_pilot_500k_comparison/` (metrics.json, feature_stats.json),
  `results/journal/20261021_pilot_pD_signrep_500k_s0/` (train log, grad_attribution_500k.json).
- **Next per the order above:** diagnostic 1, `--reg-norm mean`.

**Diagnostic 1 result (2026-10-22; `--reg-norm mean`, otherwise identical to the pilot): ABOVE.**
- **Probes:** P-D diag1 500k 0.0948 (cv 0.0883 +- 0.0053, CI [0.0858, 0.1038]) vs P-B 500k 0.0319. Paired
  P-D diag1 - P-B = +0.0629, CI [+0.0554, +0.0713]; P-D is better on 66% of glosses.
- **Against the pilot and the anchor:** vs the pilot +0.0869 [+0.0781, +0.0957]. Still below the SignRep
  latent anchor: -0.0614 [-0.0691, -0.0534].
- **Gradients:** L_recon now carries the encoder gradient (norm 7.9 vs var 0.58, cov 0.65). L_recon
  9.81 -> 2.19 and still falling at 500k.
- **Features:** effective rank 28; within- vs across-clip variation 1.37 / 0.64 (ratio 2.2, as in
  SignRep latent 2.3).
- **Record:** `results/journal/20261022_pD_diag1_500k_comparison/`.
- **Consequence:** per the order above, diagnostics 2-3 are not needed for the go signal. The
  regularizer normalization belongs to P-D's objective only (P-B has no regularizers), so no P-B
  counterpart is needed (human, 2026-10-21). Outcome A applies to P-D with `--reg-norm mean`: next is
  the 3M P-D run, extraction and frozen WER vs P-A (human decision to launch).

**Not done, whatever the outcome:** no tuning on test; no checkpoint selection by probe; no change of
thresholds, weights or the criterion after seeing a probe result.
