# H1: two more recognition heads for the frozen comparison (spec and pre-registration)

Written 2026-10-28, BEFORE any full H1 run (only smoke tests and a 3-epoch dev-only learning pilot had run).
Human decision 2026-10-28: build both TLP and a Transformer-CTC head.

## Why
The camera-ready's Limitation (3): "two datasets and two recognition heads (CorrNet and a plain BiLSTM-CTC); a fully
separate architecture (e.g., SEN, TLP) is future work." The journal has three datasets now; H1 adds two heads.
With frozen features, SEN's and TLP's changes to the CNN backbone do not apply; what remains of TLP is its temporal
module (learned lift pooling, 4x downsampling). SEN reduces to our head. So H1 runs:
- **TLP**: the closest to the camera-ready's wording (names TLP).
- **Transformer-CTC**: a genuinely different temporal model (self-attention; no temporal convolution, no BiLSTM, no
  VAC/SMKD losses).

## Fixed settings (both heads)
CSL-Daily 100% labels (effective 18,400 / 1,076 / 1,175), frozen SignRep (data/signrep_features) vs frozen Kinetics-MAE
(data/kinetics_latent_features), head seeds 0, 1, 2. Everything not listed below is the published frozen config
(configs/signrep_frozen_csl.yaml / configs/kinetics_latent_frozen_csl.yaml): Adam lr 1e-4, wd 1e-4, MultiStepLR
[20, 35] gamma 0.5, 40 epochs, batch 2, beam decoding, best-dev epoch reported, test only at that checkpoint.
Configs: configs/journal/h1_{tlp,transformer}_{signrep,kinetics}_frozen_csl_s{0,1,2}.yaml (scripts/make_h1_configs.py,
which checks that only the keys below differ from the template). Code: corrnet_ext/h1_heads.py (out-of-tree; CorrNet/
unchanged), tests/test_h1_heads.py. Runner: loop/run_h1_experiment.sh (= loop/run_experiment.sh with corrnet_ext on
PYTHONPATH: its smoke, GPU gate, metrics.json).

### TLP head (model h1_heads.TLPSLRModel)
Our frozen CorrNet head with TLP's temporal module: conv_type 2 (K5, P2, K5, P2) with both P2 = Temporal_LiftPool
(reimplemented from github.com/hulianyuyy/Temporal-Lift-Pooling @ 21be215, which has no license; a unit test checks
equality with the official module on even lengths), plus TLP's auxiliary losses Cu 0.001, Cp 0.001 (its official
weights). BiLSTM, VAC/SMKD (ConvCTC 1, SeqCTC 1, Dist 25), shared weight-normalised classifier unchanged.
Two adaptations to frozen features:
1. Padding: the TLP / CorrNet video collate pads each sequence with 6 copies of its first frame and 6 + round-up-to-4
   copies of its last (output length ceil(L/4)); CorrNet's feature collate does not pad. The head applies the video
   collate's padding to the features (same formula). Without it, 81 of 18,401 train sequences reach length <= 0.
2. CTCLoss(zero_infinity=True): even padded, 29 of 18,401 train videos (0 dev, 0 test) are shorter than their CTC
   target; their CTC term is zeroed instead of CorrNet's inf guard skipping the batch.

### Transformer-CTC head (model h1_heads.TransformerSLRModel)
Linear(768 -> 512) + sinusoidal positions + dropout 0.1 -> 4 pre-LN TransformerEncoder layers (8 heads, feed-forward
2048, ReLU, dropout 0.1, padding mask from the lengths) -> LayerNorm -> Linear(512 -> 2001). SeqCTC only. No
downsampling (CTC feasibility as our K3 head: 8 train videos infeasible, handled by CorrNet's guard as in every
frozen run). Settings chosen from common practice, fixed here, not tuned. About 13M trainable parameters.

## Learning pilot (dev only, before the full runs)
results/journal/20261028_h1pilot_transformer_signrep_s0: the SignRep seed-0 Transformer config, 3 epochs, full
CSL-Daily. Purpose: check that the fixed Transformer settings learn at all. Rule fixed before it ended: if dev WER is
still >= 95 after epoch 2, H1 Transformer does NOT start; the human decides on a change (e.g. lr warmup). Otherwise the
settings above stay unchanged. No test evaluation.

## Pre-registered reading (per head)
- Primary: dev WER, Kinetics-MAE minus SignRep, mean over 3 head seeds, and seed separation (every SignRep seed below
  every Kinetics seed). Exact two-sided permutation test (3 vs 3, 20 relabelings, floor p = 0.10): report separation,
  as the camera-ready did at n = 3, not a sub-0.05 test.
- "The frozen advantage holds under this head": SignRep lower, with complete separation.
- Reported next to the published heads: CorrNet 15.6 dev gap (34.77 vs 50.40), BiLSTM-CTC 18.9 (35.63 vs 54.53).
  Absolute WER of a new head is not compared with the CorrNet head (not the question).
- Plausibility STOP for a head: SignRep seed-0 best dev WER >= 60 (published heads: 34.8 / 35.6), or any "loss is nan"
  line in a TLP run (zero_infinity makes them impossible) -> stop that head, report; a recipe failure, not a finding.
