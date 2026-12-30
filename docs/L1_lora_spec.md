# L1: parameter-efficient adaptation (LoRA), both Hiera-B arms

Status 2026-10-22: code, tests and smoke done. All L1 runs are **BLOCKED** in STATUS.md.

**Scope (human decision 2026-10-22, after the cost measurement below): L1 is OPTIONAL** - CSL-Daily 10% labels,
1 seed per arm, run only if GPU time remains at the end. The 100% budget (former L1c, ~826 h per run on the
shared card) and PHOENIX (former L1d) are dropped. The pilot is cut to 2 learning rates x both arms x 4 epochs.

## Design (matched, like the paper's adaptation-depth table)

| | paper 3-block fine-tuning | L1 LoRA |
|---|---|---|
| arms | SignRep, Kinetics-MAE (same Hiera-B) | same |
| pipeline | `c2d_type: signrep_ft`: raw video, 16-frame windows at stride 2, 224 px, ImageNet norm, Hiera-B, SignRep `fc`, CorrNet head | **same** (same module, CorrNet/modules/signrep_encoder.py) |
| encoder adaptation | last 3 blocks fully trainable | **every original encoder weight frozen**; LoRA rank 8 on `attn.qkv` and `attn.proj` of all 24 blocks (48 linears) |
| `fc` (LayerNorm + Linear 768x768) | trainable (Kinetics arm: fresh init) | same |
| head | CorrNet head, trained | same |
| recipe | 30 epochs, Adam, lr 5e-5, wd 1e-4, x0.5 at epochs 18 and 26, bf16 encoder, batch 1, grad checkpointing | **same**; LoRA tensors get their own `lora_lr` (one value for both arms, from the L1a pilot); head and fc keep 5e-5; both groups use the same milestones |
| train set | CSL-Daily-srft (100%) | CSL-Daily-srft-p10 (10%) only (100% dropped, see Scope) |

LoRA: `y = W x + b + (alpha/r) B A x`, A (r x in) kaiming-uniform, B (out x r) zeros, r = 8, alpha = 8
(scaling 1; with Adam, alpha only rescales the effective LoRA lr, which the pilot tunes), no LoRA dropout.
The Hiera block's own `proj` (the residual projection at stage transitions) is not an attention projection
and gets no LoRA.

`encoder_clip_chunk: 8`: windows per encoder call and per checkpoint segment (the 3-block runs used CorrNet's
default 4). It only batches the same per-window computation (LayerNorm only, per-sample drop path), so it
changes speed and memory, not the model. Measured: 17% faster than 4 at 13.3 GB peak (16: 26% faster, 22.4 GB).

## Implementation (out-of-tree; CorrNet/ is not edited)

CorrNet/ is the training code both loops import, and the project settings deny edits to it. So:
- `corrnet_ext/lora.py`: `LoRALinear`, `inject_lora`, `lora_parameters`, `merge_lora` (written in-house, no new package).
- `corrnet_ext/lora_slr.py`: `LoRASLRModel(slr_network.SLRModel)`, selected by `model: lora_slr.LoRASLRModel`.
  It builds the paper's `signrep_ft` model (`signrep_trainable_blocks: 0`), freezes the whole SignRep model,
  re-enables `fc`, injects LoRA. Two runtime patches, only in a process that imports it:
  (1) `modules.signrep_encoder`'s hard-coded UNI paths are repointed to configs/machine/lab1.yaml
  (the 3-block pipeline would not run on LAB1 without this);
  (2) `utils.Optimizer` -> `LoRAOptimizer` (two Adam param groups for a LoRASLRModel; CorrNet's own
  optimizer for every other model).
- `loop/run_lora_experiment.sh`: puts `corrnet_ext/` on PYTHONPATH and calls the unchanged
  `loop/run_experiment.sh` (smoke, gate, full run, `--phase test`, metrics.json all as before).
- `scripts/make_csl_srft_p10_subset.py` -> `CSL-Daily-srft-p10` (see below).
- `scripts/make_l1_configs.py` (pilot / main configs; checks each against its template on the parsed yaml).
- `scripts/l1_lora_cost.py` (memory/time probe).
- `tests/test_lora.py` (14 tests, CPU, real checkpoints).

### CSL-Daily-srft-p10

The fine-tuned arms train on CSL-Daily-srft: train minus the videos whose stride-2 window sequence is
shorter than their gloss label (CTC infeasible). Re-derived from the LAB1 frames, the filter reproduces
CorrNet/preprocess/CSL-Daily-srft exactly (drops 17 of 18,401; make_srft_dataset.py's docstring says 21, the
data say 17). Applied to the existing p10 subset (no re-draw, p10 order kept), it drops 2
(S003045_P0002_T00, S003520_P0000_T00): **1,838 files, 1,837 effective** (frozen p10: 1,839 effective).
100%: CSL-Daily-srft, 18,384 files, **18,383 effective**. Dev/test unchanged: 1,076 / 1,175.

## Parameters (per arm; identical for SignRep and Kinetics-MAE)

| | elements |
|---|---|
| LoRA (48 linears, r 8) | 436,992 (= analytic Hiera-B count) |
| SignRep `fc` (LayerNorm + Linear 768x768) | 591,360 |
| CorrNet head | 17,010,688 |
| **trainable** | **18,039,040** |
| frozen Hiera-B backbone | 50,783,424 |
| **total used by the forward** | **68,822,464** |
| not counted: SignRep pretraining heads (built and loaded, never read) | 4,269,545 |

For reference, the 3-block arms train the last 3 Hiera blocks (stage 4, 768-d) + fc + head.

## Tests (tests/test_lora.py, all pass)

LoRALinear: exact zero-init equality, only A/B trainable, original tensor kept, B gets gradient and A none at
step 0, merge reproduces the output. Model: exactly `blocks.{0..23}.attn.{qkv,proj}` wrapped; LoRA count
436,992 = the analytic Hiera-B formula; trainable set = LoRA + fc + head; every backbone tensor equals the
SignRep / Kinetics-MAE checkpoint (no missing key); **step 0 = the frozen model bit-for-bit**
(features vs an independently built SignRep model); **merge check** (random B: merged weights reproduce the
LoRA features, rtol/atol 1e-4); a full CorrNet training step through the gradient-checkpointing branch (finite
CTC loss, gradients only where expected, frozen weights unchanged after `opt.step()`); LoRAOptimizer groups
(5e-5 / lora_lr, disjoint, union = trainable, both halved at epoch 18), guards; every L1 config equals its
3-block template except the L1 keys.

## Cost (measured 2026-10-22, results/journal/20261022_l1_cost_probe)

Real CSL-Daily videos (12 random srft-p10 train videos + the longest srft video, 493 frames), CorrNet's exact
step (fp16 autocast + GradScaler, bf16 encoder) and eval (incl. beam search). **Shared GPU 0 at 100%
utilization** (E5b, P-D 3M run, Part C extraction): times are planning estimates, not reportable GPU-h.

| variant | train s/window | eval s/window | peak reserved |
|---|---|---|---|
| 3-block (paper), chunk 4 | 0.042 | 0.020 | 6.0 GB |
| LoRA, chunk 4 | 0.114-0.123 | 0.024-0.027 | 8.8 GB |
| **LoRA, chunk 8 (configs)** | **0.102** | **0.025** | **13.3 GB** |
| LoRA, chunk 16 | 0.092 | 0.024 | 22.4 GB |

Windows per epoch: srft-p10 96,308; srft 959,121; dev 58,116 (dev eval every epoch). LoRA backpropagates
through all 24 blocks for every window, so it costs ~2.4x the 3-block step. Gradient checkpointing is required
(and on): without it the activations of all ~52 windows of a video would be kept.

| one run (30 epochs), shared card, chunk 8 | estimate |
|---|---|
| CSL-Daily 10% | ~3.1 h/epoch, **~94 h (~4 days)** |
| CSL-Daily 100% | ~27.5 h/epoch, **~826 h (~34 days)** |
| L1a pilot run (4 epochs, 10%) | ~12.5 h |
| 3-block reference, 100% (same card, chunk 4) | ~343 h |

Planned at first: 100% x 3 seeds x 2 arms ~7 months on the shared card, not feasible; hence the scope above.
Plan totals now: L1a 4 x ~12.5 h = **~2 days**; L1b (10%, 2 arms x 1 seed) 2 x ~94 h = **~8 days**.

## Pre-registered L1a pilot (lr choice), written before any pilot run

Revised 2026-10-22 (human decision, before any pilot run): grid {2e-4, 8e-4} instead of {5e-5, 2e-4, 8e-4},
4 epochs instead of 8; the rule itself is unchanged. The two lr5e-5 configs written earlier were removed (human request).

- Runs: both arms x `lora_lr` in {2e-4, 8e-4} (x4 apart; 4x and 16x the recipe's 5e-5), seed 0,
  CSL-Daily-srft-p10, the first 4 epochs of the 30-epoch recipe (constant lr; milestones 18/26 not reached).
- Score of a run: its best dev WER over the 4 epochs (min of `dev_wer_by_epoch`).
- Exclusion: an lr is excluded if either arm's run diverges (best dev WER >= 100, or main.py logs
  `loss is nan` in more than 1% of its training steps).
- Choice: the lr with the lowest mean score over the two arms. If the two means are within 0.5 WER,
  take the smaller lr (2e-4, closer to the paper's recipe).
- Edge rule: both grid points are edges. If the winner beats the other by more than 0.5 WER, report it and
  let the human decide whether to add one more grid point beyond it (5e-5 if 2e-4 wins, 3.2e-3 if 8e-4 wins)
  before L1b.
- Pilot numbers are for selection only: never reported as results, test never used.
- Known limitation: a 4-epoch window favours fast early progress; a higher lr can win early and lose by
  epoch 30, and at 4 epochs dev WER may still be high (ResNet18 end-to-end at 15% labels and lr 5e-5 was at
  81-87 dev WER after epochs 3-4, E1b seed 3). Accepted for cost (a full-length pilot would cost 4 x 94 h).

## Smoke (CorrNet main.py, both arms)

Same as loop/run_experiment.sh's smoke step (config of the lr 2e-4 pilot, dataset CSL-Daily-srft-smoke, 4 epochs,
then `--phase test` on `_latest_model.pt`), with corrnet_ext/ on PYTHONPATH, GPU 0 (shared):
results/journal/20261022_smoke_l1_build_lora_{signrep,kinetics}_s0.

| arm | train loss by epoch | dev / test WER | train + eval time | peak (20 s samples) |
|---|---|---|---|---|
| SignRep | 215.9, 126.0, 92.9, 75.1 | 100 / 100 (as every 4-epoch smoke) | 266 s + 54 s | 11.4 GB |
| Kinetics-MAE | 207.9, 110.5, 78.6, 65.2 | 100 / 100 | 250 s + 48 s | 11.4 GB |

Checked on the saved checkpoints: all 298 frozen backbone tensors still equal the SignRep / Kinetics-MAE
checkpoint; all 48 `lora_B` are non-zero (trained); `fc` changed. CorrNet built the model from the config
(`model: lora_slr.LoRASLRModel`) in both the train and the test phase.

## Open for the human

1. **Loop prompt gap** (left as is by human decision 2026-10-22, L1 stays blocked): loop/PLAN_PROMPT.md lets
   next_cmd.sh call only loop/run_experiment.sh; L1 items need loop/run_lora_experiment.sh allowed first.
2. **Gate** (left at 48000 MiB by human decision 2026-10-22): run_experiment.sh gates every 'video' config on
   48000 MiB; LoRA peaks at ~13 GB.
