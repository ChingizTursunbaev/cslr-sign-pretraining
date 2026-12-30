#!/usr/bin/env python3
"""B2 readout test (prereg/b2_matched_settings.md, A5): ONE extraction pass that writes three frozen caches of an MAE
checkpoint for every 16-frame window (stride 1):
  latent   (N, 768)   the pooled latent, computed exactly as scripts/extract_ckpt_features.py computes it (same module,
                      same model build, same windows, same batches of 32, same model call; bitwise identical);
  grid2x2  (N, 3072)  final-stage tokens (8 x 14 x 14 x 768) averaged over time, then adaptively average-pooled to a 2 x 2
                      spatial grid (non-overlapping 7 x 7 cells), cells in row-major order (top-left, top-right,
                      bottom-left, bottom-right), each 768-d, concatenated;
  stage3   (N, 384)   third-stage tokens (8 x 14 x 14 x 384) averaged over all positions.
Both readouts come from the intermediates of the SAME forward pass (y["intermediates_feature_map"], rerolled by the
released Hiera code; un-windowed with its own undo_windowing), so they add no model calls. The mean of the final-stage
map over all positions equals the pooled latent (tests/test_b2.py).

Thin wrapper like scripts/extract_ckpt_features.py: loads scripts/extract_signrep_features.py (NOT modified) for the
model build (kinetics backbone path), the frame loading and the split/shard/key logic, which is reproduced here line by
line because three files are written per video.

Usage: extract_ckpt_readouts.py --ckpt PATH --dataset csl|phoenix|phoenixT --mode train|dev|test --out-root DIR
                                --grid-root DIR --stage3-root DIR [--shard s --num-shards n] [--limit N]
"""
import argparse, importlib.util, os, sys

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
READOUT_DIMS = {"latent": 768, "grid2x2": 3072, "stage3": 384}


def load_extractor():
    os.environ.setdefault("SSLCSLR_PROJ", REPO)
    spec = importlib.util.spec_from_file_location("extract_signrep_features",
                                                  os.path.join(REPO, "scripts", "extract_signrep_features.py"))
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    return ex


def _spatial(fmap, mask_spatial_shape):
    """Rerolled masked-format map (B, #MUs, mu_t, mu_y, mu_x, C) -> spatial (B, T, H, W, C) with Hiera's undo_windowing."""
    from models.hiera.hiera_utils import undo_windowing   # SignRep's copy of the released Hiera utils (path set by ex)
    mu = list(fmap.shape[2:-1])
    return undo_windowing(fmap, [a * b for a, b in zip(mask_spatial_shape, mu)], mu)


def readouts_from_output(y, mask_spatial_shape):
    """Model output dict -> (latent (B,768), grid2x2 (B,3072), stage3 (B,384)), all float32."""
    final = _spatial(y["intermediates_feature_map"][3], mask_spatial_shape)          # (B, 8, 14, 14, 768)
    s3 = _spatial(y["intermediates_feature_map"][2], mask_spatial_shape)             # (B, 8, 14, 14, 384)
    t_mean = final.float().mean(dim=1).permute(0, 3, 1, 2)                           # (B, 768, 14, 14)
    grid = F.adaptive_avg_pool2d(t_mean, (2, 2))                                     # (B, 768, 2, 2)
    grid = grid.permute(0, 2, 3, 1).reshape(grid.shape[0], -1)                       # cells row-major, 768 each
    return y["latent"].float(), grid, s3.float().mean(dim=(1, 2, 3))


@torch.no_grad()
def extract_one_readouts(ex, model, x, batch_clips=32):
    """== extract_ckpt_features.extract_one_gpu_windows for the latent (same starts, chunks, stack, permute, model call,
    .float().cpu()), plus the two readouts of the same forward pass."""
    T = x.shape[0]
    dev = next(model.parameters()).device
    xg = x.to(dev)
    starts = list(range(0, T - ex.WINDOW + 1, ex.STRIDE))
    out = {k: [] for k in READOUT_DIMS}
    shape = model.backbone.mask_spatial_shape
    for i in range(0, len(starts), batch_clips):
        chunk = starts[i:i + batch_clips]
        clips = torch.stack([xg[s:s + ex.WINDOW] for s in chunk]).permute(0, 2, 1, 3, 4)   # (b,3,16,224,224)
        y = model(clips)
        lat, grid, s3 = readouts_from_output(y, shape)
        out["latent"].append(y["latent"].float().cpu())
        out["grid2x2"].append(grid.cpu())
        out["stage3"].append(s3.cpu())
    return {k: torch.cat(v, 0) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset", required=True, choices=["csl", "phoenix", "phoenixT"])
    ap.add_argument("--mode", required=True, choices=["train", "dev", "test"])
    ap.add_argument("--out-root", required=True, help="latent cache root")
    ap.add_argument("--grid-root", required=True)
    ap.add_argument("--stage3-root", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    a = ap.parse_args()
    if not os.path.isfile(a.ckpt):
        sys.exit(f"ERROR: checkpoint {a.ckpt} not found")
    ex = load_extractor()
    ex.KINETICS_CKPT = os.path.abspath(a.ckpt)

    # == scripts/extract_signrep_features.py main(): index, key order, sharding, limit, labels
    PREP = {"csl": "CSL-Daily", "phoenix": "phoenix2014", "phoenixT": "phoenix2014-T"}[a.dataset]
    BASE = {"csl": ex.FRAMES_ROOT, "phoenix": ex.PHOENIX_BASE, "phoenixT": ex.PHOENIX_T_BASE}[a.dataset]
    if not os.path.isdir(BASE):
        sys.exit(f"ERROR: frame root {BASE} does not exist ({a.dataset})")
    gloss_dict = np.load(f"{ex.CORRNET}/preprocess/{PREP}/gloss_dict.npy", allow_pickle=True).item()
    info = np.load(f"{ex.CORRNET}/preprocess/{PREP}/{a.mode}_info.npy", allow_pickle=True).item()
    keys = sorted(k for k in info if isinstance(k, int))
    if a.num_shards > 1:
        keys = keys[a.shard::a.num_shards]
    if a.limit:
        keys = keys[:a.limit]
    roots = {"latent": a.out_root, "grid2x2": a.grid_root, "stage3": a.stage3_root}
    for r in roots.values():
        os.makedirs(f"{r}/{a.mode}", exist_ok=True)
    model = ex.build_model("kinetics")
    print(f"[{a.mode}/readouts] {len(keys)} videos, shard {a.shard}/{a.num_shards} -> {roots}")
    done, missing = 0, []
    for k in keys:
        fi = info[k]
        fid = fi["fileid"]
        outp = {n: f"{r}/{a.mode}/{fid}_features.npy" for n, r in roots.items()}
        if all(os.path.exists(p) for p in outp.values()):
            done += 1; continue
        pattern = f"{BASE}/{fid}/*.jpg" if a.dataset == "csl" else f"{BASE}/{fi['folder']}"
        x = ex.load_frames(pattern)
        if x is None:
            print(f"  WARN no frames: {fid}  ({pattern})"); missing.append(fid); continue
        feats = extract_one_readouts(ex, model, x)
        label = [gloss_dict[g][0] for g in fi["label"].split() if g in gloss_dict]
        for n, p in outp.items():
            np.save(p, {"features": feats[n], "label": label})
        done += 1
        if done % 200 == 0:
            print(f"  {done}/{len(keys)}  last {fid}: " + ", ".join(f"{n} {tuple(v.shape)}" for n, v in feats.items()))
    print(f"[{a.mode}] done {done}/{len(keys)}")
    if missing:
        sys.exit(f"ERROR: {len(missing)} videos had no frames, e.g. {missing[:3]}")


if __name__ == "__main__":
    main()
