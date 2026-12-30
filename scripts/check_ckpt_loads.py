#!/usr/bin/env python3
"""Does an MAE checkpoint load in the feature extractor? (Part C: run_pretrain.sh / run_extraction_partC.sh)

Uses scripts/extract_signrep_features.py's own build_model('kinetics') with KINETICS_CKPT pointed at
the checkpoint (the same path that extracts features), then requires:
  - 298 backbone tensors loaded, 0 missing (the extractor itself only asserts > 100)
  - every loaded backbone tensor equals the checkpoint's tensor
  - one real 16-frame CSL-Daily dev window -> latent of shape (1, 768), all finite
Prints one JSON line; exit code 0 = loadable, 1 = not.
Usage: check_ckpt_loads.py CHECKPOINT  (needs GPU 0: build_model moves the model to CUDA)
"""
import contextlib, glob, json, os, sys
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from extract_ckpt_features import load_extractor  # noqa: E402


def main():
    ckpt = os.path.abspath(sys.argv[1])
    ex = load_extractor()
    ex.KINETICS_CKPT = ckpt
    res = {"checkpoint": ckpt}
    try:
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = sd.get("model_state", sd.get("model", sd))
        with contextlib.redirect_stdout(sys.stderr):    # the extractor prints status lines; stdout = JSON only
            m = ex.build_model("kinetics")
        bb = m.backbone.state_dict()
        missing = [k for k in bb if k not in sd]
        differ = [k for k in bb if k in sd and not torch.equal(bb[k].cpu(), sd[k])]
        res.update(backbone_tensors=len(bb), missing=len(missing), differ=len(differ))
        frames = sorted(glob.glob(os.path.join(ex.FRAMES_ROOT, "*")))
        frames = [f for f in frames if os.path.isdir(f)][0]
        x = ex.load_frames(f"{frames}/*.jpg")[:16].unsqueeze(0).permute(0, 2, 1, 3, 4).cuda()
        with torch.no_grad():
            lat = m(x)["latent"].float()
        res.update(latent_shape=list(lat.shape), latent_finite=bool(torch.isfinite(lat).all()))
        ok = len(bb) == 298 and not missing and not differ and res["latent_shape"] == [1, 768] and res["latent_finite"]
    except Exception as e:  # any failure means "not loadable"
        res["error"] = f"{type(e).__name__}: {e}"
        ok = False
    res["loadable"] = ok
    print(json.dumps(res))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
