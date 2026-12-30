#!/usr/bin/env python3
"""Extract frozen Hiera-B latent features from ANY MAE checkpoint (Part C continued-pretraining runs).

Thin wrapper around scripts/extract_signrep_features.py, which is NOT modified (the main loop uses
it): it loads that module, points its KINETICS_CKPT at --ckpt and runs its main() with the
'kinetics' backbone path (backbone-only load of 'model_state', strict=False + "loaded > 100"
assert, latent = mean-pooled encoder output). So the features are produced by exactly the code
that made data/kinetics_latent_features*. The extractor itself only asserts that > 100 backbone
tensors load; the stricter check (298 loaded, 0 missing, values equal) is scripts/check_ckpt_loads.py,
which loop/run_extraction_partC.sh runs before extracting.

Speedup (2026-10-22, human-approved): ex.extract_one is replaced by extract_one_gpu_windows, which runs the SAME
windows in the SAME batches of 32 through the SAME model calls, but moves the video's frames to the GPU once and
slices the windows there, instead of stacking each 32-window batch (~300 MB) on the CPU and copying it over. Profiled
on 5 CSL-Daily videos (P-A 3M): the CPU stack + copy was ~35% of the time; the replacement is ~1.4x faster and its
features are bitwise identical to the cached P1d features (max abs diff 0 on 5/5 videos).

Usage: extract_ckpt_features.py --ckpt PATH --dataset csl|phoenix|phoenixT --mode train|dev|test
                                --out-root DIR [--limit N]
"""
import argparse, importlib.util, os, sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_extractor():
    os.environ.setdefault("SSLCSLR_PROJ", REPO)
    spec = importlib.util.spec_from_file_location("extract_signrep_features",
                                                  os.path.join(REPO, "scripts", "extract_signrep_features.py"))
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    return ex


def make_extract_one_gpu_windows(ex):
    @torch.no_grad()
    def extract_one_gpu_windows(model, x, batch_clips=32, feature_key='features'):
        # == ex.extract_one (same starts, same chunks, same permute, same per-chunk .float().cpu()), except that
        # x goes to the GPU once and each chunk's windows are stacked there
        T = x.shape[0]
        xg = x.cuda()
        starts = list(range(0, T - ex.WINDOW + 1, ex.STRIDE))
        feats = []
        for i in range(0, len(starts), batch_clips):
            chunk = starts[i:i + batch_clips]
            clips = torch.stack([xg[s:s + ex.WINDOW] for s in chunk]).permute(0, 2, 1, 3, 4)   # (b,3,16,224,224)
            y = model(clips)
            feats.append(y[feature_key].float().cpu())
        return torch.cat(feats, 0)  # (N,768)
    return extract_one_gpu_windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    a, rest = ap.parse_known_args()
    if not os.path.isfile(a.ckpt):
        sys.exit(f"ERROR: checkpoint {a.ckpt} not found")
    for bad in ("--backbone", "--feature-key"):
        if bad in rest:
            sys.exit(f"ERROR: {bad} is fixed by this wrapper (kinetics backbone path, latent)")
    ex = load_extractor()
    ex.KINETICS_CKPT = os.path.abspath(a.ckpt)
    ex.extract_one = make_extract_one_gpu_windows(ex)      # main() looks extract_one up in the module at call time
    sys.argv = [sys.argv[0]] + rest + ["--backbone", "kinetics", "--feature-key", "latent"]
    ex.main()


if __name__ == "__main__":
    main()
