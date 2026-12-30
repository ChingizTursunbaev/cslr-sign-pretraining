# How2Sign pretraining windows: share of Hiera mask units overlapping the signer (descriptive)

Commit (worktree HEAD): `742d932a8b8c2afd5f35a6b8ac9b2f9ddd6e30ba` (uncommitted: this script and its outputs)
Command: `CUDA_VISIBLE_DEVICES="" nice -n 19 python scripts/h2s_mask_unit_overlap.py --out-json results/journal/20261130_h2s_mask_unit_overlap.json --out-md results/journal/20261130_h2s_mask_unit_overlap.md`
Runtime: 10 s (CPU, 4 processes, nice 19)

## Definition

- Windows: the first 2000 draws of the P-B seed-0 training stream on the full usable How2Sign train corpus (26,051 clips, 53.7 h; `data/subsets/how2sign_pB_train_usable.tsv`): `BudgetSampler`, `default_rng([seed, draw])`, `frame_indices` (16 frames, one every 4/30 s, window 2.13 s) then `random_resized_crop_box` (scale 0.5-1, ratio 3/4-4/3, no flip) on the resized clip (456x256), imported from `scripts/pretrain_continue.py`; the same calls in the same order as `ClipDataset`/`load_clip`. 2000 distinct clips. No video decoded (container metadata only).
- Mask units: Hiera-B 16x224, 392 = 8 temporal slots (frames 2t, 2t+1) x 7x7 cells of 32x32 px in the 224x224 crop.
- Keypoints: How2Sign's shipped OpenPose JSON for the sampled frames, most confident person, conf >= 0.5. Primary set: BODY_25 (all 25 body points) + both hands; mapped from the raw clip's native size (1280x720; 1920x1080 for 5 of the 2000 windows) -> resized 456x256 -> crop -> 224.
- Per slot: bbox = union of the valid points of the slot's 2 frames, clipped to the crop; a cell counts if it overlaps the bbox (any overlap). Window share = overlapping cells over 8 slots / 392. Slots with no valid keypoint count as 0. Statistics over windows.
- Padded: bbox grown by 10% of the shoulder width (BODY_25 points 2, 5) on each side.
- The bbox includes head, shoulders and arms (and, for BODY_25, hips or any other visible body point), so it is an UPPER bound on the sign-relevant area; the hands-only bbox is a lower-bound reference. It is NOT the signer's silhouette: hair above the eyes/ears, the torso below the lowest valid keypoint and a forearm/hand whose hand keypoints are below conf 0.5 lie outside it, so the share of cells touching ANY signer pixel is somewhat higher (the padded row is a partial correction).

## Results

| keypoint bbox | mean | median | p10 | p90 | mean units of 392 | slots without valid keypoint | windows without any |
|---|---|---|---|---|---|---|---|
| BODY_25 + hands (primary) | 0.376 | 0.378 | 0.304 | 0.459 | 147.4 | 0 / 16000 | 0 |
| BODY_25 + hands, padded 10% shoulder width | 0.444 | 0.431 | 0.332 | 0.548 | 173.9 | 0 / 16000 | 0 |
| kp61 (P-D target layout: upper body, 11 face points, hands) | 0.371 | 0.367 | 0.296 | 0.449 | 145.3 | 0 / 16000 | 0 |
| hands only (reference) | 0.128 | 0.128 | 0.079 | 0.181 | 50.3 | 403 / 16000 | 10 |

Background share (1 - primary): mean 0.624, median 0.622; padded: mean 0.556.

- Slots without any valid keypoint (primary set): 0 of 16000 (0.0000); windows with at least one such slot: 0; windows with no valid keypoint in any slot: 0. Mean over the 2000 windows with every slot valid: 0.376.
- Slots whose valid keypoints all fall outside the crop (zero overlap): 0.
- Sampled frames without a JSON file or without a person: 0 of 32000.
- Padding: 62 slots used the window-median shoulder width (no frame of the slot had both shoulders valid); 0 slots had none (no padding).
- Checks: every sampled raw clip is 1280x720 (1995) or 1920x1080 (5), every resized clip 456x256, raw and resized frame counts equal; list frame count vs container frame count mismatches: 0.
