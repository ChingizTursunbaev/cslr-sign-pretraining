# Third-party code and data

| Component | How it is used here | Terms |
|---|---|---|
| [CorrNet](https://github.com/hulianyuyy/CorrNet) @ `a812814` | not redistributed; fetched by `setup_third_party.sh`, our changes are in `corrnet_patch/` | no licence file upstream |
| [SignRep](https://github.com/ryanwongsa/SignRep) @ `06f40b5` | not redistributed; fetched unmodified. `scripts/signrep_objective.py` reimplements the training objective from the paper; its sign-decoder layers follow the released code | CC BY-NC-SA 4.0 |
| [Hiera](https://github.com/facebookresearch/hiera) | `third_party/hiera/`, model code with its licence | Apache 2.0 (weights: see upstream) |
| [OpenPose](https://github.com/CMU-Perceptual-Computing-Lab/openpose) 1.7 | not redistributed. Our PyTorch port of its inference (`openpose_torch`) is not included; use the official OpenPose to extract keypoints on new video | OpenPose licence: academic or non-profit, non-commercial research use only; restricts distribution of the software and its derivatives |
| [Temporal Lift Pooling](https://github.com/hulianyuyy/Temporal-Lift-Pooling) @ `21be215` | not redistributed; reimplemented in `corrnet_ext/h1_heads.py` | no licence file upstream |

Datasets (CSL-Daily, PHOENIX-2014, PHOENIX-2014T, How2Sign, Kinetics-400) are not included. `data/subsets/` holds video IDs and measurements only.
