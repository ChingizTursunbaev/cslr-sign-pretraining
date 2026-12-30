"""Extract frozen SignRep clip features for CSL-Daily / PHOENIX-2014 / PHOENIX-2014T (--dataset
csl|phoenix|phoenixT), in CorrNet read_features format.

For each video: load 256x256 frames -> center-crop/resize 224 + SignRep normalization ->
slide a 16-frame window (stride 1) -> frozen SignRep -> (N, 768) feature sequence, N=T-15.
Saved as CorrNet/features/{mode}/{fileid}_features.npy = {'features': FloatTensor(N,768),
'label': [gloss_id,...]}.

Usage:
  python extract_signrep_features.py --mode train [--limit 50] [--shard k --num-shards n]
  --only-fileids FILE  (opt-in) extract only the videos whose fileid is listed in FILE (one per line), e.g. the
                       12,000 train clips the paper-protocol gloss probe samples (scripts/latent_probe_run.sh)
Run inside the slr_bf16 env on a GPU. Frozen encoder => deterministic, run once.
"""
import os, sys, glob, argparse
import numpy as np
import torch
import cv2

PROJ = os.environ.get("SSLCSLR_PROJ", "/path/to/repo")
SIGNREP = f"{PROJ}/SignRep"
CKPT = f"{PROJ}/checkpoints/pretrained_encoders/signrep_ckpt.pt"
KINETICS_CKPT = f"{PROJ}/checkpoints/pretrained_encoders/kinetics_mae_hiera_base_16x224.pth"
K400_SUP_CKPT = os.environ.get(
    "K400_SUP_CKPT",
    f"{PROJ}/checkpoints/pretrained_encoders/hiera_base_16x224.mae_k400_ft_k400.safetensors")
CORRNET = f"{PROJ}/CorrNet"
FRAMES_ROOT = os.environ.get("FRAMES_ROOT", f"{PROJ}/data/CSL-Daily_256x256px")   # {fileid}/*.jpg
# PHOENIX frame trees, through the CorrNet/dataset symlinks that scripts/apply_machine_paths.py
# points at configs/machine/<host>.yaml (the old {PROJ}/data/phoenix2014/... path does not exist on LAB1).
PHOENIX_BASE = os.environ.get(
    "PHOENIX_BASE", f"{PROJ}/CorrNet/dataset/phoenix2014/features/fullFrame-256x256px")    # {folder}=train/<id>/1/*.png
PHOENIX_T_BASE = os.environ.get(
    "PHOENIX_T_BASE", f"{PROJ}/CorrNet/dataset/phoenix2014-T/features/fullFrame-256x256px")  # {folder}=train/<id>/*.png

WINDOW = 16
STRIDE = 1
# SignRep / Hiera-MAE expect ImageNet normalization at 224 (matches base_video_aug).
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_model(backbone="signrep"):
    sys.path.insert(0, SIGNREP)
    from models.final_models.FINAL_hiera_latent_model_head_v25_active import Model
    mp = {'ckpt_dir': None, 'backbone_params': {'drop_path_rate': 0.0, 'num_cls_tokens': 0},
          'out_dim': 768, 'mask_ratio': 0.0, 'init_weights': False,
          'cls_head_name': 'models.head_models.dict_head_v6_FINAL_thoughtful',
          'cls_head_params': {'latents_params': {'hidden_dim': 512, 'out_dim': 384}, 'total_frames': 16,
            'projection_params': {
                'full_body_angles': {'hidden_dim': None, 'output_dim': 44},
                'full_right_angles': {'hidden_dim': None, 'output_dim': 82},
                'full_left_angles': {'hidden_dim': None, 'output_dim': 82},
                'body_pose': {'hidden_dim': None, 'output_dim': 183},
                'right_pose': {'hidden_dim': None, 'output_dim': 63},
                'left_pose': {'hidden_dim': None, 'output_dim': 63},
                'body_dist': {'hidden_dim': None, 'output_dim': 792},
                'right_dist': {'hidden_dim': None, 'output_dim': 165},
                'left_dist': {'hidden_dim': None, 'output_dim': 165}}}}
    m = Model(**mp)
    if backbone == "signrep":
        sd = torch.load(CKPT, map_location='cpu')['model']
        res = m.load_state_dict(sd, strict=False)
        assert len(res.missing_keys) == 0, f"signrep missing keys: {res.missing_keys[:5]}"
    elif backbone == "kinetics":
        # CONTROL arm: same Hiera-B architecture, Kinetics-400 MAE init (generic video),
        # NOT sign pretraining. Load K400 weights into the backbone only; head stays random
        # (we only read backbone 'features'). This isolates the sign-SSL effect.
        kck = torch.load(KINETICS_CKPT, map_location='cpu')
        kck = kck.get('model_state', kck.get('model', kck))
        res = m.backbone.load_state_dict(kck, strict=False)
        loaded = len(m.backbone.state_dict()) - len(res.missing_keys)
        print(f"[kinetics] backbone loaded {loaded} tensors, missing {len(res.missing_keys)}")
        assert loaded > 100, "kinetics backbone load matched too few tensors"
    elif backbone == "k400_sup":
        # STRONG NON-MASKED generic-video CONTROL.
        # Official Meta hiera_base_16x224.mae_k400_ft_k400: identical Hiera-B architecture and
        # identical K400 corpus to the `kinetics` arm above, and verified to share the same MAE
        # initialisation (all 298 encoder tensors of mae_k400 are numerically identical to our
        # kinetics ckpt) -- so this arm differs ONLY by the added supervised K400 stage.
        # The ckpt also carries `norm.*` and `head.projection.*`, which this backbone does not
        # define; strict=False drops them, exactly as the `kinetics` arm drops its own extras
        # (encoder_norm/multi_scale_fusion_heads). Both arms therefore read the same
        # mean-pooled pre-norm latent -> the comparison stays matched.
        if K400_SUP_CKPT.endswith(".safetensors"):
            from safetensors.torch import load_file
            kck = load_file(K400_SUP_CKPT)
        else:
            kck = torch.load(K400_SUP_CKPT, map_location='cpu')
            kck = kck.get('model_state', kck.get('model', kck))
        res = m.backbone.load_state_dict(kck, strict=False)
        loaded = len(m.backbone.state_dict()) - len(res.missing_keys)
        print(f"[k400_sup] backbone loaded {loaded} tensors, missing {len(res.missing_keys)}")
        # hard gate: a silent key mismatch would leave a RANDOM encoder and fake a result
        assert len(res.missing_keys) == 0, f"k400_sup missing keys: {res.missing_keys[:5]}"
        assert loaded == 298, f"k400_sup expected 298 tensors, got {loaded}"
    else:
        raise ValueError(backbone)
    m.eval().cuda()
    return m


def load_frames(pattern):
    paths = sorted(glob.glob(pattern))
    imgs = []
    for p in paths:
        im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (224, 224), interpolation=cv2.INTER_LINEAR)
        imgs.append(im)
    if len(imgs) == 0:
        return None
    x = torch.from_numpy(np.stack(imgs)).float().permute(0, 3, 1, 2) / 255.0  # T,3,224,224
    x = (x - MEAN) / STD
    # pad to at least WINDOW frames by repeating the last frame (rare sub-16 videos)
    if x.shape[0] < WINDOW:
        pad = x[-1:].expand(WINDOW - x.shape[0], -1, -1, -1)
        x = torch.cat([x, pad], 0)
    return x


@torch.no_grad()
def extract_one(model, x, batch_clips=32, feature_key='features'):
    # x: (T,3,224,224) -> clips (N,3,16,224,224) -> (N,768)
    # feature_key: 'features'=fc(latent) [SignRep's trained projection]; 'latent'=raw pooled
    # encoder output [fair for Kinetics-MAE, which has no trained fc].
    T = x.shape[0]
    starts = list(range(0, T - WINDOW + 1, STRIDE))
    feats = []
    for i in range(0, len(starts), batch_clips):
        chunk = starts[i:i + batch_clips]
        clips = torch.stack([x[s:s + WINDOW] for s in chunk])      # (b,16,3,224,224)
        clips = clips.permute(0, 2, 1, 3, 4).cuda()                # (b,3,16,224,224)
        y = model(clips)
        feats.append(y[feature_key].float().cpu())
    return torch.cat(feats, 0)  # (N,768)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['train', 'dev', 'test'])
    ap.add_argument('--dataset', default='csl', choices=['csl', 'phoenix', 'phoenixT'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    ap.add_argument('--backbone', default='signrep', choices=['signrep', 'kinetics', 'k400_sup'])
    ap.add_argument('--feature-key', default='features', choices=['features', 'latent'])
    ap.add_argument('--out-root', default=f"{PROJ}/data/signrep_features")
    ap.add_argument('--only-fileids', default=None, help="opt-in: file with one fileid per line to extract")
    args = ap.parse_args()

    PREP = {'csl': 'CSL-Daily', 'phoenix': 'phoenix2014', 'phoenixT': 'phoenix2014-T'}[args.dataset]
    BASE = {'csl': FRAMES_ROOT, 'phoenix': PHOENIX_BASE, 'phoenixT': PHOENIX_T_BASE}[args.dataset]
    if not os.path.isdir(BASE):
        sys.exit(f"ERROR: frame root {BASE} does not exist ({args.dataset})")
    gloss_dict = np.load(f"{CORRNET}/preprocess/{PREP}/gloss_dict.npy", allow_pickle=True).item()
    info = np.load(f"{CORRNET}/preprocess/{PREP}/{args.mode}_info.npy", allow_pickle=True).item()
    keys = [k for k in info if isinstance(k, int)]
    keys.sort()
    if args.only_fileids:
        want = {l.strip() for l in open(args.only_fileids) if l.strip()}
        keys = [k for k in keys if info[k]['fileid'] in want]
        if len(keys) != len(want):
            sys.exit(f"ERROR: {len(want) - len(keys)} listed fileids are not in the {args.mode} split")
    if args.num_shards > 1:
        keys = keys[args.shard::args.num_shards]
    if args.limit:
        keys = keys[:args.limit]

    outdir = f"{args.out_root}/{args.mode}"
    os.makedirs(outdir, exist_ok=True)
    model = build_model(args.backbone)
    print(f"[{args.mode}/{args.backbone}] {len(keys)} videos, shard {args.shard}/{args.num_shards} -> {outdir}")

    done = 0
    missing = []
    for k in keys:
        fi = info[k]
        fid = fi['fileid']
        outp = f"{outdir}/{fid}_features.npy"
        if os.path.exists(outp):
            done += 1; continue
        pattern = f"{BASE}/{fid}/*.jpg" if args.dataset == 'csl' else f"{BASE}/{fi['folder']}"
        x = load_frames(pattern)
        if x is None:
            print(f"  WARN no frames: {fid}  ({pattern})"); missing.append(fid); continue
        feats = extract_one(model, x, feature_key=args.feature_key)
        label = [gloss_dict[g][0] for g in fi['label'].split() if g in gloss_dict]
        np.save(outp, {'features': feats, 'label': label})
        done += 1
        if done % 200 == 0:
            print(f"  {done}/{len(keys)}  last {fid}: feats {tuple(feats.shape)} label {len(label)}")
    print(f"[{args.mode}] done {done}/{len(keys)}")
    if missing:   # an incomplete cache must not look like a finished one
        sys.exit(f"ERROR: {len(missing)} videos had no frames, e.g. {missing[:3]}")


if __name__ == "__main__":
    main()
