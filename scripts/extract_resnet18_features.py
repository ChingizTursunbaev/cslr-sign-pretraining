"""Extract frozen ImageNet ResNet18 penultimate features (512-d/frame) for CSL-Daily, in the same
per-video cache format as the SignRep/Kinetics features, for the mechanism analyses (generic-image
reference). NOTE: this is the *frozen torchvision ImageNet ResNet18*, not the fine-tuned CorrNet
front-end -- the right generic-image control for representation analysis. Run in slr_bf16 on a GPU."""
import os, sys, glob, argparse
import numpy as np, torch, cv2
import torchvision.models as tvm

PROJ = "/path/to/repo"
FRAMES = f"{PROJ}/data/CSL-Daily_256x256px"
CORR = f"{PROJ}/CorrNet"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def build():
    m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = torch.nn.Identity()          # -> 512-d penultimate
    return m.eval().cuda()

def load(fid):
    ps = sorted(glob.glob(f"{FRAMES}/{fid}/*.jpg"))
    if not ps: return None
    im = [cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), (224, 224)) for p in ps]
    x = torch.from_numpy(np.stack(im)).float().permute(0, 3, 1, 2) / 255.0
    return (x - MEAN) / STD

@torch.no_grad()
def feats(m, x, bs=64):
    out = []
    for i in range(0, x.shape[0], bs):
        out.append(m(x[i:i+bs].cuda()).float().cpu())
    return torch.cat(out, 0).numpy()    # (T,512)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "dev", "test"])
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    gd = np.load(f"{CORR}/preprocess/CSL-Daily/gloss_dict.npy", allow_pickle=True).item()
    info = np.load(f"{CORR}/preprocess/CSL-Daily/{a.mode}_info.npy", allow_pickle=True).item()
    keys = sorted(k for k in info if isinstance(k, int))
    if a.num_shards > 1: keys = keys[a.shard::a.num_shards]
    if a.limit: keys = keys[:a.limit]
    outdir = f"{PROJ}/data/resnet18_features/{a.mode}"; os.makedirs(outdir, exist_ok=True)
    m = build(); done = 0
    for k in keys:
        fi = info[k]; fid = fi["fileid"]; outp = f"{outdir}/{fid}_features.npy"
        if os.path.exists(outp): done += 1; continue
        x = load(fid)
        if x is None: print("no frames", fid); continue
        f = feats(m, x); lab = [gd[g][0] for g in fi["label"].split() if g in gd]
        # store as torch.Tensor to match signrep/kinetics (CorrNet feature feeder calls .expand())
        np.save(outp, {"features": torch.from_numpy(f.astype(np.float32)), "label": lab}); done += 1
        if done % 500 == 0: print(f"{a.mode} {done}/{len(keys)}")
    print(f"{a.mode} done {done}/{len(keys)}")

if __name__ == "__main__":
    main()
