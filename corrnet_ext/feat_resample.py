"""E8b: temporal resampling of cached frozen features (spec: docs/E8_phoenix_augmentation_spec.md).

Out-of-tree on purpose, like h1_heads.py: CorrNet/ is never edited. A config selects the feeder with
    feeder: feat_resample.ResampleFeeder
and loop/run_featresample_experiment.sh puts corrnet_ext/ on PYTHONPATH before calling the unchanged
loop/run_experiment.sh. Everything else is CorrNet's BaseFeeder (feature path, CTC length guard, collate).

The end-to-end ResNet18 recipe on PHOENIX-2014 augments each training video with CorrNet's TemporalRescale
(utils/video_augmentation.py): a length scale drawn uniformly from [0.8, 1.2], then an ordered random subset of the
frames (shorter) or an ordered draw with repeats (longer). Cached features get no augmentation. ResampleFeeder applies
the same operation to the training feature sequence (one row per 16-frame window), with the same random calls
(np.random for the scale, Python's random for the indices; CorrNet seeds both per worker). TemporalRescale clamps the
new length to [32, 230] frames; a cached sequence has one row per 16-frame window at stride 1 (rows = frames - 15),
so the same clamps are applied in rows: [32 - 15, 230 - 15] = [17, 215]. Left out: the rounding of the new frame
count up to a multiple of 4 (it serves the video head's two stride-2 poolings; the frozen K3 head has no pooling).
After resampling, BaseFeeder's CTC guard is applied again (pad with the last row to max(3, len(label) + 2)). Dev and test (transform_mode 'test') are never resampled.
Config key: feeder_args.feature_temporal_rescale (the 0.2 of TemporalRescale; 0 switches resampling off).
"""
import random

import numpy as np
import torch

from dataset.dataloader_video import BaseFeeder   # CorrNet (main.py's directory is on sys.path)


WINDOW = 16                                        # frames per cached row (stride 1): rows = frames - 15
MIN_ROWS, MAX_ROWS = 32 - (WINDOW - 1), 230 - (WINDOW - 1)   # TemporalRescale's [32, 230] frames, in rows


def resample_rows(feat, temp_scaling):
    """TemporalRescale's sampling on rows: same scale draw and index draw, its clamps mapped to rows, no x4 rounding."""
    n = feat.shape[0]
    lo, hi = 1.0 - temp_scaling, 1.0 + temp_scaling
    new_len = min(max(int(n * (lo + (hi - lo) * np.random.random())), MIN_ROWS), MAX_ROWS)
    if new_len <= n:
        index = sorted(random.sample(range(n), new_len))
    else:
        index = sorted(random.choices(range(n), k=new_len))
    return feat[index]


def ctc_guard(feat, label):
    """BaseFeeder.read_features' guard, re-applied after resampling."""
    min_t = max(3, len(label) + 2)
    if feat.shape[0] < min_t:
        pad = feat[-1:].repeat(min_t - feat.shape[0], *([1] * (feat.dim() - 1)))
        feat = torch.cat([feat, pad], dim=0)
    return feat


class ResampleFeeder(BaseFeeder):
    def __init__(self, *args, feature_temporal_rescale=0.2, **kwargs):
        self.feature_temporal_rescale = float(feature_temporal_rescale)
        super().__init__(*args, **kwargs)
        if self.data_type != "feature":
            raise ValueError("ResampleFeeder is for datatype 'feature' only")

    def read_features(self, index):
        feat, label = super().read_features(index)
        if self.transform_mode == "train" and self.feature_temporal_rescale > 0:
            if not torch.is_tensor(feat):
                feat = torch.from_numpy(np.asarray(feat))
            feat = ctc_guard(resample_rows(feat, self.feature_temporal_rescale), label)
        return feat, label
