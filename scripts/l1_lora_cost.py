#!/usr/bin/env python3
"""L1 cost probe: peak GPU memory and time per video for LoRA (all 24 blocks) vs the paper's 3-block
fine-tuning, on real CSL-Daily videos, with exactly CorrNet's step (seq_scripts.seq_train: fp16
autocast + GradScaler around the model, the encoder's own bf16 autocast inside) and eval (seq_eval:
eval mode, no grad, beam-search decode). Nothing is saved except the --out json; no weights change on disk.

Videos: --n random videos of CSL-Daily-srft-p10 train (seed 0, for the mean time per video) plus the
longest CSL-Daily-srft train video (for the peak). Frames: cv2 RGB resize 256 -> 224, scaled to
CorrNet's [-1, 1]; data loading is not timed (CorrNet's workers overlap it).
Times on a shared GPU measure contention too: they are estimates for planning, not reportable GPU-h.

Usage (GPU 0 only; refuses below --min-free-mb):
  cd CorrNet && CUDA_VISIBLE_DEVICES=0 PYTHONPATH=../corrnet_ext python ../scripts/l1_lora_cost.py \
      --out <new .json> [--variants lora_ckpt,block3_ckpt] [--n 12]
"""
import argparse, json, os, subprocess, sys, time

import cv2
import numpy as np
import torch

CORRNET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "CorrNet")
sys.path.insert(0, CORRNET)
import lora_slr  # noqa: E402  (needs PYTHONPATH=corrnet_ext; patches the UNI paths)
import slr_network  # noqa: E402

PRE = f"{CORRNET}/preprocess"
FRAMES = f"{CORRNET}/dataset/CSL-Daily"
BASE = dict(num_classes=2001, c2d_type="signrep_ft", conv_type=0, use_bn=1,
            loss_weights={"SeqCTC": 1.0, "ConvCTC": 1.0, "Dist": 25.0}, weight_norm=True,
            share_classifier=True, signrep_ft_init="signrep", signrep_stride=2)
VARIANTS = {   # name -> (model class kwargs)
    "lora_ckpt":   dict(cls="lora", signrep_trainable_blocks=0, encoder_grad_ckpt=True),
    "lora_nockpt": dict(cls="lora", signrep_trainable_blocks=0, encoder_grad_ckpt=False),
    "block3_ckpt": dict(cls="slr", signrep_trainable_blocks=3, encoder_grad_ckpt=True),
    "lora_ckpt_chunk8":  dict(cls="lora", signrep_trainable_blocks=0, encoder_grad_ckpt=True, encoder_clip_chunk=8),
    "lora_ckpt_chunk16": dict(cls="lora", signrep_trainable_blocks=0, encoder_grad_ckpt=True, encoder_clip_chunk=16),
}


def gpu0_free_mb():
    out = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.strip())


def load_video(fid):
    ps = sorted(os.listdir(f"{FRAMES}/{fid}"))
    ims = [cv2.resize(cv2.cvtColor(cv2.imread(f"{FRAMES}/{fid}/{p}"), cv2.COLOR_BGR2RGB), (224, 224)) for p in ps]
    return torch.from_numpy(np.stack(ims)).float().permute(0, 3, 1, 2).div(127.5).sub(1).unsqueeze(0)


def build(name, gd):
    v = dict(VARIANTS[name])
    cls = lora_slr.LoRASLRModel if v.pop("cls") == "lora" else slr_network.SLRModel
    return cls(gloss_dict=gd, **BASE, **v)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="lora_ckpt,block3_ckpt")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--min-free-mb", type=int, default=30000)
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        sys.exit("ERROR: set CUDA_VISIBLE_DEVICES=0 (GPU 0 is ours; GPU 1 is not)")
    if os.path.exists(a.out):
        sys.exit(f"ERROR: {a.out} exists; results are never overwritten")
    if gpu0_free_mb() < a.min_free_mb:
        sys.exit(f"ERROR: GPU 0 has {gpu0_free_mb()} MiB free < {a.min_free_mb}; not starting")

    gd = np.load(f"{PRE}/CSL-Daily-srft-p10/gloss_dict.npy", allow_pickle=True).item()
    tr = np.load(f"{PRE}/CSL-Daily-srft-p10/train_info.npy", allow_pickle=True).item()
    full = np.load(f"{PRE}/CSL-Daily-srft/train_info.npy", allow_pickle=True).item()
    pick = [tr[int(i)] for i in np.random.default_rng(0).choice(len(tr), a.n, replace=False)]
    longest = max(full.values(), key=lambda fi: len(os.listdir(f"{FRAMES}/{fi['fileid']}")))
    vids = [(fi, "sample") for fi in pick] + [(longest, "longest")]
    dev = torch.device("cuda:0")
    res = {"kind": "l1_cost_probe", "n_sample": a.n, "variants": {}}
    for name in a.variants.split(","):
        torch.manual_seed(0)
        m = build(name, gd).to(dev)
        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-6)
        scaler = torch.cuda.amp.GradScaler()
        rows = []
        for i, (fi, kind) in enumerate(vids):
            x = load_video(fi["fileid"]).to(dev)
            T = x.shape[1]
            lab = [gd[g][0] for g in fi["label"].split() if g in gd]
            y, yl, xl = torch.LongTensor(lab).to(dev), torch.LongTensor([len(lab)]).to(dev), torch.LongTensor([T]).to(dev)
            r = {"fileid": fi["fileid"], "kind": kind, "frames": T, "clips": max(4, (max(T, 16) - 16) // 2 + 1)}
            m.train()
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            opt.zero_grad()
            with torch.cuda.amp.autocast():
                out = m(x, xl, label=y, label_lgt=yl)
                loss = m.criterion_calculation(out, y, yl)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            torch.cuda.synchronize()
            r["train_s"] = time.time() - t0
            r["train_peak_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
            r["train_peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 2**30
            del out, loss
            m.eval()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            with torch.no_grad(), torch.cuda.amp.autocast():
                m(x, xl)                                    # includes beam-search decode, as seq_eval
            torch.cuda.synchronize()
            r["eval_s"] = time.time() - t0
            r["eval_peak_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
            if i == 0:
                r["warmup"] = True                          # first step pays cudnn/allocator warm-up
            rows.append(r)
            print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
        samp = [r for r in rows if r["kind"] == "sample" and not r.get("warmup")]
        summ = {"mean_frames": float(np.mean([r["frames"] for r in samp])),
                "mean_train_s": float(np.mean([r["train_s"] for r in samp])),
                "mean_eval_s": float(np.mean([r["eval_s"] for r in samp])),
                "train_s_per_clip": float(np.sum([r["train_s"] for r in samp]) / np.sum([r["clips"] for r in samp])),
                "eval_s_per_clip": float(np.sum([r["eval_s"] for r in samp]) / np.sum([r["clips"] for r in samp])),
                "peak_alloc_gb": max(r["train_peak_alloc_gb"] for r in rows),
                "peak_reserved_gb": max(r["train_peak_reserved_gb"] for r in rows)}
        if isinstance(m, lora_slr.LoRASLRModel):
            summ["param_counts"] = m.param_counts()
        res["variants"][name] = {"per_video": rows, "summary": summ}
        print(name, "SUMMARY", json.dumps(summ), flush=True)
        del m, opt
        torch.cuda.empty_cache()
    others = subprocess.run(["nvidia-smi", "--id=0", "--query-compute-apps=pid", "--format=csv,noheader"],
                            capture_output=True, text=True).stdout.split()
    res["shared_gpu"] = any(int(p) != os.getpid() for p in others)
    with open(a.out, "x") as fh:
        json.dump(res, fh, indent=2)


if __name__ == "__main__":
    main()
