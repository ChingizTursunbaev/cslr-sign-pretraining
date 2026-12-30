# Focusing Supervision on the Signer: A Controlled Study of Sign-Specific Pretraining for Continuous Sign Language Recognition

Code, configurations, dated analysis rules and per-run metrics of the article (journal extension of the ACCV 2026 paper
"Cold Hands, Warm Start: When Sign-Specific Pretraining Pays for Continuous Sign Language Recognition").

The code and records name the pretraining arms by short codes (P-A, P-B, P-D, ...); **[ARM_NAMES.md](ARM_NAMES.md)** maps them to the names in the article.

## Contents

| Path | What it holds |
|---|---|
| `scripts/pretrain_continue.py`, `scripts/signrep_objective.py` | continued pretraining of the Kinetics-400 MAE checkpoint (pixel targets) and our reimplementation of the pose objective |
| `scripts/extract_*.py` | frozen feature extraction (pooled latent, 2x2 grid, stage 3) |
| `corrnet_ext/`, `corrnet_patch/` | recognition heads, LoRA, block fine-tuning, feature-level temporal rescaling; our changes to CorrNet |
| `loop/run_*.sh` | runners: one command per pretraining, extraction, probe or recognition run |
| `configs/` | the configuration of every recognition run (`configs/journal/`) and the conference templates |
| `scripts/*_stats.py`, `scripts/gloss_probe.py` | statistics and the linear gloss probe |
| `scripts/cr_signer_crop.py`, `scripts/build_how2sign_kp61.py`, `scripts/pc_*.py` | signer crop, keypoint conversion, and the size-matched corpora |
| `prereg/`, `docs/*_spec.md` | the dated analysis rules, and where to find the OSF registration ([prereg/README.md](prereg/README.md)) |
| `results/journal/` | `config.yaml` and `metrics.json` of every full run, pretraining logs, statistics records, `summary.csv` |
| `data/subsets/` | corpus lists and label subsets as video IDs (no annotations, no video) |
| `scripts/paper_assets.py` | builds the tables and data figures of the article from `results/journal/` |

## Setup

```bash
pip install -r requirements.txt            # Python 3.10; install PyTorch for your CUDA version first
bash setup_third_party.sh                  # pinned CorrNet (with our patch) and SignRep
python tools/set_root.py --apply           # writes this checkout's path into configs and scripts
python tools/rebuild_label_subsets.py      # label subsets from the ID lists
export SSLCSLR_PROJ=$PWD
```

Put these checkpoints into `checkpoints/pretrained_encoders/`:

| File | Source | md5 |
|---|---|---|
| `kinetics_mae_hiera_base_16x224.pth` | Hiera (MAE, Kinetics-400, with decoder) | `50bd5631a45e8288d76ebb748a2a346a` |
| `signrep_ckpt.pt` | SignRep release v0.0.1 (`ckpt.pt`) | `0a0d6e15dab9dc3312b31c1240d3a9c4` |
| `hiera_base_16x224.mae_k400_ft_k400.safetensors` | Hiera (MAE + supervised Kinetics-400) | `566f42903f9ec5de3444dd84b12c9a9f` |

WER uses `sclite` (SCTK), linked to `CorrNet/software/sclite`. Request CSL-Daily, PHOENIX-2014, PHOENIX-2014T, How2Sign and Kinetics-400 from their
providers; their licences apply. Frames are resized to 256x256 (CorrNet's preprocessing; `scripts/resize_phoenix2014T.py` for PHOENIX-2014T).

## Reproduce the numbers from the records (CPU, after the setup above; no video, features or checkpoints needed)

```bash
python scripts/b2_stats.py --help          # registered comparisons
mkdir -p paper/journal/tex/tables paper/journal/tex/figures
python scripts/paper_assets.py             # tables and data figures of the article
```

The design figure also needs the How2Sign keypoints and is skipped without them.

## Run the pipeline

Each runner documents its arguments in its header.

```bash
bash loop/run_pretrain.sh                  # continued pretraining (3M clips)
bash loop/run_extraction_partC.sh          # features of a continued checkpoint
bash loop/run_experiment.sh                # recognition head or end-to-end run
bash loop/run_probe.sh                     # gloss probe
```

The runners were written for one GPU server: `loop/wait_for_gpu.sh` waits until the card has enough free memory. Lower `NEED_MB_OVERRIDE` or edit it for your machine.

## Keypoints for new video

How2Sign ships with OpenPose keypoints; `scripts/build_how2sign_kp61.py` converts them to the 61-point layout of the pose objective. For the
Kinetics clips we used our own PyTorch port of OpenPose. It is **not included**, because the OpenPose licence restricts distribution of derivatives.
To extract keypoints on new video, run the official [OpenPose](https://github.com/CMU-Perceptual-Computing-Lab/openpose) (BODY_25, hands and face) and convert its output to the same
layout. Scripts that import `openpose_torch` (`pc_extract_keypoints.py`, `pc_screen_kinetics.py`, `pc_timing_pilot.py`, `openpose_port_validate.py`, and
`keypoint_coverage.py --source port`) document our procedure but do not run without the port.

## About the records

- Machine paths, host names and network addresses were replaced by placeholders. Measured values are unchanged.
- Decoded hypotheses and full training logs are left out: they contain reference annotations of the datasets. The counts that the
  statistics read from those logs are in `results/journal/nan_counts.json`.
- CSL-Daily's effective splits are 18,400 / 1,076 / 1,175, because CorrNet's data loader drops one sentence per split.
- Comments may refer to internal notes (`STATUS.md`, `EXTENSION_PLAN.md`, the project decision log) that are not part of this release.

## Tests

```bash
CUDA_VISIBLE_DEVICES= python -m unittest tests/test_b2_stats.py -v
```

Tests that read videos, keypoints or checkpoints need those files in place.

## License

This repository is released under [CC BY-NC-SA 4.0](LICENSE) for non-commercial research use. Upstream third-party components (the
SignRep-derived objective, the CorrNet patch and Hiera) remain governed by their own licenses, listed in [THIRD_PARTY.md](THIRD_PARTY.md).
