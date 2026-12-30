#!/usr/bin/env python3
"""Part C, Phase 1: continue the K400-MAE Hiera-B 16x224 checkpoint with the pixel-MAE objective.

    P-A: --corpus kinetics  (random K400 train subset, same total duration as How2Sign train,
                              'sign language interpreting' excluded; scripts/make_kinetics_subset.py)
    P-B: --corpus how2sign  (How2Sign train, frontal RGB sentence clips)
    P-A'/P-C:  --corpus kinetics_handvisible  (hand-visible Kinetics: every K400 train/val/test clip of 175 classes that
                              passes the hand-visibility screening, duration H; keypoints from the OpenPose port)
    P-B'/P-D': --corpus how2sign_matched      (seeded random How2Sign subset of duration H, ONE list for both arms;
                              the existing How2Sign resized clips and keypoints). docs/PC_spec.md (option A).
                              Opt-in: the two corpora above are unchanged.
    Sign-Pix-C: --corpus how2sign_crop (opt-in; the 26,051 clips of --corpus how2sign, each cropped to a fixed signer box
                              and rendered to 256x256 by scripts/cr_signer_crop.py render; pixel objectives only).
Both read clips pre-resized by scripts/resize_clips.py (short side 256, aspect kept, original fps,
same recipe) and get the same crop policy below.

Model and loss are the OFFICIAL Hiera code (third_party/hiera, commit b12b842, unmodified):
MaskedAutoencoderHiera with the checkpoint's own decoder (strict load, md5 50bd5631) and its
forward_loss: per-patch normalized pixel MSE on masked tokens, every 2nd frame as target.

Fixed recipe (identical for both corpora; only --corpus / --seed / --budget-clips change):
  clip      16 frames chosen by timestamp, one every 4/30 s (the checkpoint's 16 x stride 4 at
            30 fps; window 64/30 = 2.133 s), whatever the video's fps; one random window per
            sampled clip. Clips shorter than one window are excluded from both corpus lists.
  corpora   P-A: data/subsets/kinetics_pA_usable-how2sign-duration_seed0.tsv (K400 train, same
            total measured duration as usable How2Sign); P-B: data/subsets/how2sign_pB_train_usable.tsv
  augment   RandomResizedCrop 224, scale (0.5, 1.0), ratio (3/4, 4/3), same crop for all frames;
            NO horizontal flip (it swaps the signing hand)
  normalize ImageNet mean/std (as in our feature extraction)
  mask      0.9 (Hiera video MAE)
  optimizer AdamW betas (0.9, 0.95), weight decay 0.05 (not on biases, norms, pos embeds,
            mask token), lr = 8e-4 * batch / 512 (Hiera K400 MAE lr, linearly scaled) unless
            --lr; linear warmup over --warmup-clips, then --schedule: cosine to 0 at the clip
            budget (pilots) or constant (Part C Phase 1 runs, EXTENSION_PLAN.md)
  precision bf16 autocast; drop path 0
Sampling: an epoch is a seeded permutation of the corpus (np.random.default_rng(seed + epoch));
epochs repeat until --budget-clips clips have been seen (rounded down to whole batches).

Outputs (refuses to reuse an existing --out): <out>/config.json, train_log.jsonl (one line per
--log-every steps), metrics.json; checkpoints (unless --no-save) in checkpoints/partC/<out name>/,
same key layout as the input ('model_state', 'epoch', 'clips_seen', 'optimizer_state').

GPU: GPU 0 only (CUDA_VISIBLE_DEVICES=0 is required); refuses to start unless GPU 0 has
--min-free-mb free (default 30000). Never runs on GPU 1.

--objective signrep (Part C Phase 2, P-D; how2sign only): everything above stays identical except the
objective, as specified in docs/pD_objective_spec.md (code: scripts/signrep_objective.py):
  - no pixel decoder: decoder, fusion heads, encoder_norm and mask token are frozen and unused (saved
    unchanged, so checkpoints keep the key layout the feature extractor loads); the 298 encoder tensors train
  - mask 0.8; encoder tokens of the kept units = official Hiera.forward(x, mask); z_lat = token mean
  - sign decoder (released SignRep head) regressing 2D sign priors from data/how2sign_kp61 (OpenPose,
    conf >= --kp-conf, masked otherwise) with smooth-L1 at the paper's weights, + variance + covariance
    on z_avg + adversarial style loss against a spectral-norm MLP discriminator (own AdamW, betas (0.5, 0.9),
    wd 1e-3, --disc-lr, same warmup + constant shape)
  - batches of 16 videos x 2 windows (matched style pairs); budget and logs count windows
  - --signrep-off angle,kpt,dist,act,var,cov,adv switches loss components off (ablations)

Diagnostics (pre-registered in docs/pD_objective_spec.md; both objectives; all OFF by default, so the
Phase 1 / P-D recipe above is unchanged):
  --layer-decay 0.85  layer-wise lr decay (SignRep A3): lr x 0.85^(25 - layer); embeddings = layer 0,
                      block i = i + 1, everything above the encoder (decoders/heads) = 25 (full lr)
  --grad-clip 1.0     global grad-norm clipping of the main optimizer (not the discriminator)
  --reg-norm mean     signrep: L_var and L_cov divided by D = 768 (VICReg); default sum (paper)
  --frames consecutive 16 consecutive native frames instead of 16 x 4/30 s (window-length diagnostic;
                      applied to BOTH P-B and P-D; main runs stay at 2.133 s), same crop policy and clips

Mask/batch control (P6a, docs/P6_mask_confound_spec.md; OFF by default):
  --pixel-pairs       pixel objective with P-D's batch composition: --batch/2 videos x 2 windows of the same
                      video (same window/crop draws as PairClipDataset for a given seed and draw), flattened to
                      --batch windows; combine with --mask-ratio 0.8 to match P-D in everything but the loss
"""
import argparse, csv, glob, hashlib, json, math, os, random, re, subprocess, sys, time

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "third_party"))
from hiera.hiera_mae import mae_hiera_base_16x224  # noqa: E402  official, unmodified
import hiera.hiera as _hiera_module  # noqa: E402
import torch.nn.functional as _F  # noqa: E402


def sdpa_fold_windows(q, k, v, *args, **kwargs):
    """Drop-in for F.scaled_dot_product_attention inside the vendored hiera.py ONLY.

    Hiera's MaskUnitAttention calls SDPA on 5-D tensors [B, heads, windows, N, d]. PyTorch's fused
    (flash / memory-efficient) kernels accept 4-D input only, so 5-D input falls back to the math
    kernel, which materializes the full attention matrix: 2.35 GiB per decoder layer at batch 32
    (B 32 x 16 heads x 1568^2 x bf16) -> CUDA OOM on the shared GPU. Folding the window axis into
    the head axis is mathematically identical (attention is computed per window independently).
    tests/test_pretrain_continue.py checks equality with the unpatched call."""
    if q.dim() == 5:
        b, h, w, n, d = q.shape
        o = _F.scaled_dot_product_attention(q.reshape(b, h * w, n, d), k.reshape(b, h * w, k.shape[3], d),
                                            v.reshape(b, h * w, v.shape[3], v.shape[4]), *args, **kwargs)
        return o.reshape(b, h, w, n, v.shape[4])
    return _F.scaled_dot_product_attention(q, k, v, *args, **kwargs)


class _FunctionalWithFoldedSDPA:
    """Module-local stand-in for torch.nn.functional in hiera.py (torch itself is left untouched)."""
    scaled_dot_product_attention = staticmethod(sdpa_fold_windows)

    def __getattr__(self, name):
        return getattr(_F, name)


_hiera_module.F = _FunctionalWithFoldedSDPA()
sys.path.insert(0, os.path.join(REPO, "scripts"))
import signrep_objective as so  # noqa: E402  P-D objective (docs/pD_objective_spec.md)

CKPT = os.path.join(REPO, "checkpoints/pretrained_encoders/kinetics_mae_hiera_base_16x224.pth")
CKPT_MD5 = "50bd5631"
# P-A: same seed as the first list, matched to the USABLE How2Sign hours (measured durations,
# clips >= one window). The first list (..._how2sign-train-duration_seed0.tsv, matched to the CSV
# hours) is kept but no longer used.
KINETICS_LIST = os.path.join(REPO, "data/subsets/kinetics_pA_usable-how2sign-duration_seed0.tsv")
KINETICS_256 = os.path.join(REPO, "data/kinetics_pA_256")
HOW2SIGN_LIST = os.path.join(REPO, "data/subsets/how2sign_pB_train_usable.tsv")
HOW2SIGN_256 = os.path.join(REPO, "data/how2sign/How2Sign/sentence_level/train/rgb_front_256")
HOW2SIGN_KP61 = os.path.join(REPO, "data/how2sign_kp61")  # scripts/build_how2sign_kp61.py (P-D targets)
# Option A of docs/PC_spec.md (size-matched 2x2 at duration H). Hand-visible Kinetics (P-A', P-C): every passing clip
# (scripts/pc_select_subset.py), resized like P-A (scripts/resize_clips.py), keypoints from the OpenPose port
# (scripts/pc_extract_keypoints.py, same 61-point layout). How2Sign subset (P-B', P-D'): scripts/make_how2sign_subset.py.
KINETICS_HV_LIST = os.path.join(REPO, "data/subsets/kinetics_handvisible_seed0.tsv")
KINETICS_HV_256 = os.path.join(REPO, "data/kinetics_handvisible_256")
KINETICS_HV_KP61 = os.path.join(REPO, "data/kinetics_handvisible_kp61")
HOW2SIGN_MATCHED_LIST = os.path.join(REPO, "data/subsets/how2sign_matched-handvisible-duration_seed0.tsv")
# Sign-Pix-C (crop arm, prereg/c1_signer_crop.md; OSF Addendum 2): the same 26,051 clips as --corpus how2sign (same list,
# same order), each cropped to its signer box and rendered to 256x256 by scripts/cr_signer_crop.py render. No keypoints.
HOW2SIGN_CROP256 = os.path.join(REPO, "data/how2sign/How2Sign/sentence_level/train/rgb_front_crop256")
KP_ROOT = {"how2sign": HOW2SIGN_KP61, "kinetics_handvisible": KINETICS_HV_KP61,
           "how2sign_matched": HOW2SIGN_KP61}                                      # corpora with a keypoint cache
ENCODER_PREFIXES = ("patch_embed.", "pos_embed_spatial", "pos_embed_temporal", "blocks.")  # the 298 encoder tensors
EXCLUDED_LABEL = "sign language interpreting"
NUM_FRAMES, SIZE = 16, 224
STEP_S = 4 / 30                      # time between sampled frames (stride 4 at 30 fps)
WINDOW_S = NUM_FRAMES * STEP_S       # 64/30 s = 2.133 s, minimum usable clip length
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)


# ------------------------------------------------------------------------------- data
def corpus_files(corpus):
    """Return the list of pre-resized clip paths for a corpus (fails loudly if incomplete)."""
    if corpus in ("kinetics", "kinetics_handvisible"):
        lst, root = (KINETICS_LIST, KINETICS_256) if corpus == "kinetics" else (KINETICS_HV_LIST, KINETICS_HV_256)
        rows = list(csv.DictReader((l for l in open(lst) if not l.startswith("#")), delimiter="\t"))
        if any(r["label"] == EXCLUDED_LABEL for r in rows):
            raise RuntimeError(f"{lst} contains '{EXCLUDED_LABEL}' clips")
        files = [os.path.join(root, os.path.basename(r["path"])) for r in rows]
    elif corpus in ("how2sign", "how2sign_matched", "how2sign_crop"):
        lst = HOW2SIGN_MATCHED_LIST if corpus == "how2sign_matched" else HOW2SIGN_LIST
        root = HOW2SIGN_CROP256 if corpus == "how2sign_crop" else HOW2SIGN_256
        rows = list(csv.DictReader((l for l in open(lst) if not l.startswith("#")), delimiter="\t"))
        files = [os.path.join(root, r["name"]) for r in rows]
    else:
        raise ValueError(corpus)
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise RuntimeError(f"{len(missing)} of {len(files)} resized clips missing, e.g. {missing[:2]}")
    return files


def frame_indices(n, fps, rng, frames="time"):
    """16 frame indices chosen by TIMESTAMP, whatever the video's fps: frame k is the frame shown at
    t0 + k * 4/30 s (the K400-MAE checkpoint's sampling: 16 frames at stride 4 at 30 fps, one
    window = 64/30 s). At 30 fps this is exactly stride 4. t0 is uniform in [0, duration - window].
    Clips shorter than one window are an error (the corpus lists exclude them; no padding/looping).
    frames="consecutive" (window-length DIAGNOSTIC only, docs/pD_objective_spec.md; applied to both P-B
    and P-D): 16 consecutive native frames from a uniform random start (SignRep's sampling); the corpus
    lists are unchanged, so the same clips are used."""
    if frames == "consecutive":
        if n < NUM_FRAMES:
            raise ValueError(f"clip shorter than {NUM_FRAMES} frames: {n}")
        s = int(rng.integers(0, n - NUM_FRAMES + 1))
        return list(range(s, s + NUM_FRAMES))
    if frames != "time":
        raise ValueError(f"frames must be 'time' or 'consecutive', got {frames!r}")
    dur = n / fps
    if dur < WINDOW_S - 1e-6:
        raise ValueError(f"clip shorter than one window: {dur:.3f} s < {WINDOW_S:.4f} s")
    t0 = rng.uniform(0.0, max(0.0, dur - WINDOW_S))
    return [min(int(math.floor((t0 + k * STEP_S) * fps + 1e-6)), n - 1) for k in range(NUM_FRAMES)]


def random_resized_crop_box(h, w, rng, scale=(0.5, 1.0), ratio=(3 / 4, 4 / 3)):
    area = h * w
    for _ in range(10):
        a = area * rng.uniform(*scale)
        r = math.exp(rng.uniform(math.log(ratio[0]), math.log(ratio[1])))
        cw, ch = int(round(math.sqrt(a * r))), int(round(math.sqrt(a / r)))
        if 0 < cw <= w and 0 < ch <= h:
            return int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1)), ch, cw
    s = min(h, w)  # fallback: centre square
    return (h - s) // 2, (w - s) // 2, s, s


def load_clip(path, rng, frames="time"):
    """-> float tensor (3, 16, 224, 224), ImageNet-normalized, and the frame indices used.
    frames: 'time' (default, 16 x 4/30 s) or 'consecutive' (see frame_indices); same crop policy."""
    import cv2
    cv2.setNumThreads(1)
    c = cv2.VideoCapture(path)
    n, fps = int(c.get(cv2.CAP_PROP_FRAME_COUNT)), float(c.get(cv2.CAP_PROP_FPS))
    if n <= 0 or fps <= 0:
        raise RuntimeError(f"unreadable clip {path}")
    idx = frame_indices(n, fps, rng, frames)
    c.set(cv2.CAP_PROP_POS_FRAMES, idx[0])
    frames, pos, last = {}, idx[0], None
    for want in sorted(set(idx)):
        while pos <= want:
            ok, f = c.read()
            if not ok:
                break
            last = f
            pos += 1
        if last is None:
            raise RuntimeError(f"could not decode {path}")
        frames[want] = last  # if the stream ended early, the last decoded frame stands in
    c.release()
    h, w = last.shape[:2]
    y, x, ch, cw = random_resized_crop_box(h, w, rng)
    out = np.stack([cv2.resize(cv2.cvtColor(frames[i][y:y + ch, x:x + cw], cv2.COLOR_BGR2RGB), (SIZE, SIZE),
                               interpolation=cv2.INTER_LINEAR) for i in idx])          # T,H,W,3
    t = torch.from_numpy(out).permute(3, 0, 1, 2).float().div_(255.0)                  # 3,T,H,W
    return (t - MEAN) / STD, idx


class ClipDataset(torch.utils.data.Dataset):
    def __init__(self, files, seed, frames="time"):
        self.files, self.seed, self.frames = files, seed, frames

    def __len__(self):
        return len(self.files)

    def __getitem__(self, key):
        i, draw = key                                  # draw: global sample counter -> own RNG stream
        rng = np.random.default_rng([self.seed, draw])
        return load_clip(self.files[i], rng, self.frames)[0]


def kp_file(clip_path, kp_root=HOW2SIGN_KP61):
    return os.path.join(kp_root, os.path.splitext(os.path.basename(clip_path))[0] + ".npy")


class PairClipDataset(torch.utils.data.Dataset):
    """P-D: two windows of the same video (independent time offsets and crops, P-B policy each) + their
    sign-prior targets from the 61-point keypoint cache. Item: (x (2, 3, 16, 224, 224), targets, masks)
    with targets/masks dicts of (2, ...) arrays (signrep_objective.window_targets)."""

    def __init__(self, files, seed, kp_conf=0.5, kp_root=HOW2SIGN_KP61, frames="time"):
        self.files, self.seed, self.kp_conf, self.kp_root, self.frames = files, seed, kp_conf, kp_root, frames

    def __len__(self):
        return len(self.files)

    def __getitem__(self, key):
        i, draw = key
        rng = np.random.default_rng([self.seed, draw])
        kp = np.load(kp_file(self.files[i], self.kp_root))
        xs, ts, ms = [], [], []
        for _ in range(2):
            x, idx = load_clip(self.files[i], rng, self.frames)
            t, m = so.window_targets(kp, idx, self.kp_conf)
            xs.append(x); ts.append(t); ms.append(m)
        return (torch.stack(xs), {k: np.stack([t[k] for t in ts]) for k in ts[0]},
                {k: np.stack([m[k] for m in ms]) for k in ms[0]})


class PixelPairDataset(torch.utils.data.Dataset):
    """--pixel-pairs: two windows of the same video, drawn exactly as PairClipDataset draws them (same RNG
    stream per (seed, draw)), without keypoint targets. Item: x (2, 3, 16, 224, 224)."""

    def __init__(self, files, seed, frames="time"):
        self.files, self.seed, self.frames = files, seed, frames

    def __len__(self):
        return len(self.files)

    def __getitem__(self, key):
        i, draw = key
        rng = np.random.default_rng([self.seed, draw])
        return torch.stack([load_clip(self.files[i], rng, self.frames)[0] for _ in range(2)])


class BudgetSampler(torch.utils.data.Sampler):
    """Yields (clip index, draw id) for exactly `total` samples: seeded permutation per epoch."""

    def __init__(self, n, total, seed):
        self.n, self.total, self.seed = n, total, seed

    def __len__(self):
        return self.total

    def __iter__(self):
        draw, epoch = 0, 0
        while draw < self.total:
            for i in np.random.default_rng(self.seed + epoch).permutation(self.n):
                if draw >= self.total:
                    return
                yield int(i), draw
                draw += 1
            epoch += 1


# ------------------------------------------------------------------------------- model
def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def load_model(ckpt=CKPT):
    m = mae_hiera_base_16x224()
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["model_state"]
    m.load_state_dict(sd, strict=True)            # encoder + fusion heads + decoder, nothing missing
    return m


NUM_BLOCKS = 24                                   # Hiera-B blocks (stages 2 + 3 + 16 + 3)
_BLOCK_RE = re.compile(r"(?:^|\.)blocks\.(\d+)\.")         # encoder blocks, not decoder_blocks
_EMBED_RE = re.compile(r"(?:^|\.)(patch_embed|pos_embed)")  # encoder embeddings, not decoder_pos_embed


def layer_id(name, num_layers=NUM_BLOCKS):
    """Layer index for layer-wise lr decay (BEiT/ELECTRA convention, SignRep A3): patch + position
    embeddings 0, encoder block i -> i + 1, everything on top of the encoder (MAE decoder, fusion heads,
    encoder_norm, mask token, SignRep sign decoder) num_layers + 1 (full lr)."""
    m = _BLOCK_RE.search(name)
    if m:
        return int(m.group(1)) + 1
    return 0 if _EMBED_RE.search(name) else num_layers + 1


def param_groups(model, wd, layer_decay=None, num_layers=NUM_BLOCKS):
    """AdamW groups: weight decay except on biases, norms, pos embeds, mask token. With layer_decay
    (e.g. 0.85), one group per (layer, decay) with lr_scale = layer_decay ** (num_layers + 1 - layer);
    without it, the two original groups (no lr_scale = 1)."""
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        nd = p.ndim <= 1 or "pos_embed" in n or "mask_token" in n
        lid = layer_id(n, num_layers) if layer_decay is not None else 0
        g = groups.setdefault((lid, nd), {"params": [], "weight_decay": 0.0 if nd else wd})
        if layer_decay is not None:
            g["lr_scale"] = layer_decay ** (num_layers + 1 - lid)
        g["params"].append(p)
    if layer_decay is None:                       # original layout: [decay, no_decay]
        return [groups.get((0, False), {"params": [], "weight_decay": wd}),
                groups.get((0, True), {"params": [], "weight_decay": 0.0})]
    return [groups[k] for k in sorted(groups)]


def set_lrs(opt, lr):
    """Base lr for this step; layer-decay groups get lr * lr_scale."""
    for g in opt.param_groups:
        g["lr"] = lr * g.get("lr_scale", 1.0)


def clip_grads(opt, max_norm):
    """Global-norm gradient clipping over the optimizer's parameters -> pre-clip norm (0/None: off)."""
    if not max_norm:
        return None
    return torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"] if p.grad is not None],
                                          max_norm)


def freeze_non_encoder(model):
    """P-D: only the 298 encoder tensors train; decoder, fusion heads, encoder_norm, mask token are frozen."""
    n = 0
    for name, p in model.named_parameters():
        p.requires_grad_(name.startswith(ENCODER_PREFIXES))
        n += p.requires_grad
    return n


def encoder_tokens(model, x, mask_ratio):
    """Official Hiera encoder on the kept mask units -> last-stage tokens (B, K, 768) (SignRep's pooling input)."""
    mask = model.get_random_mask(x, mask_ratio)
    return _hiera_module.Hiera.forward(model, x, mask=mask)


def lr_at(clips, base_lr, warmup, budget, schedule="cosine"):
    if clips < warmup:
        return base_lr * clips / max(1, warmup)
    if schedule == "constant":                    # Part C Phase 1: every checkpoint is a valid point
        return base_lr
    return 0.5 * base_lr * (1 + math.cos(math.pi * min(1.0, (clips - warmup) / max(1, budget - warmup))))


def pixel_step(model, opt, x, mask_ratio, grad_clip=0.0):
    """One pixel-MAE step (official Hiera loss) -> (loss, pre-clip grad norm or None)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(x, mask_ratio=mask_ratio)[0]
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = clip_grads(opt, grad_clip)
    opt.step()
    return loss, gn


def signrep_terms(model, head, disc, x, tg, mk, mask_ratio, off, ema_m, ema_u, gen, reg_norm="sum"):
    """Forward pass of the P-D objective (docs/pD_objective_spec.md). -> (terms, log, ctx):
    terms = WEIGHTED loss tensors {'recon': sum_P w_P L_P, 'var': 1.0 L_var, 'cov': 0.004 L_cov,
    'adv': 2.0 L_adv} for the active components (the training loss is their sum, in this order);
    ctx = (z_avg, z_style, tokens, pair, neg) for the discriminator step. Shared by signrep_step and
    scripts/pd_grad_attribution.py, so the attribution measures exactly the training terms.
    reg_norm 'sum' (paper) or 'mean' (L_var and L_cov divided by D = 768, VICReg convention)."""
    B = x.shape[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tokens = encoder_tokens(model, x, mask_ratio)                 # (B, K, 768)
        z_avg, pred = head(tokens.mean(1))
    z_avg, tokens = z_avg.float(), tokens.float()
    log, terms = {}, {}
    rec = so.recon_losses(pred, tg, mk, off)
    terms["recon"] = so.weighted_recon(rec) if rec else z_avg.sum() * 0.0
    log.update({f"l_{k}": v.detach() for k, v in rec.items()})
    log["l_recon_weighted"] = terms["recon"].detach()
    if "var" not in off:
        lv = so.variance_loss(z_avg, norm=reg_norm); terms["var"] = so.W_VAR * lv; log["l_var"] = lv.detach()
    if "cov" not in off:
        lc = so.covariance_loss(z_avg, norm=reg_norm); terms["cov"] = so.W_COV * lc; log["l_cov"] = lc.detach()
    z_style = so.style_vector(tokens)
    pair = neg = None
    if disc is not None and "adv" not in off:                       # training passes disc=None when adv is off
        pair, neg = (t.to(x.device) for t in so.pair_and_negatives(B, gen))
        disc.requires_grad_(False)                                    # adversarial term: encoder side only
        d_pos, d_neg = disc(z_avg, z_style[pair]), disc(z_avg, z_style[neg])
        disc.requires_grad_(True)
        la = so.adversarial_loss(d_pos.float(), d_neg.float(), ema_m, ema_u)
        terms["adv"] = so.W_ADV * la
        log["l_adv"] = la.detach(); log["adv_active"] = torch.tensor(float(ema_m > ema_u))
    return terms, log, (z_avg, z_style, tokens, pair, neg)


def signrep_step(model, head, disc, opt, dopt, x, tg, mk, mask_ratio, off, ema_m, ema_u, gen, grad_clip=0.0,
                 reg_norm="sum"):
    """One P-D step (docs/pD_objective_spec.md): encoder + sign decoder update on recon + var + cov + adv,
    then one discriminator update on detached features. grad_clip clips the encoder + sign decoder only
    (paper A3), not the discriminator. -> (total loss, dict of logged scalars, ema_m, ema_u)."""
    terms, log, (z_avg, z_style, tokens, pair, neg) = signrep_terms(model, head, disc, x, tg, mk, mask_ratio, off,
                                                                    ema_m, ema_u, gen, reg_norm)
    total = terms["recon"]
    for k in ("var", "cov", "adv"):
        if k in terms:
            total = total + terms[k]
    opt.zero_grad(set_to_none=True)
    total.backward()
    gn = clip_grads(opt, grad_clip)
    if gn is not None:
        log["grad_norm"] = gn.detach()
    opt.step()
    if disc is not None and pair is not None:
        zd, sd = z_avg.detach(), z_style.detach()
        dp, dn = disc(zd, sd[pair]).float(), disc(zd, sd[neg]).float()
        bce = F.binary_cross_entropy(torch.cat([dp, dn]), torch.cat([torch.ones_like(dp), torch.zeros_like(dn)]))
        dopt.zero_grad(set_to_none=True)
        bce.backward()
        dopt.step()
        ema_m, ema_u = so.ema(ema_m, dp.mean().item()), so.ema(ema_u, dn.mean().item())
        log.update(d_bce=bce.detach(), d_acc=((dp > 0.5).float().mean() + (dn < 0.5).float().mean()) / 2,
                   d_matched=dp.mean().detach(), d_unmatched=dn.mean().detach())
    log["std_z_avg"] = z_avg.detach().std(0).mean()                   # collapse monitors
    log["std_z_lat"] = tokens.detach().mean(1).std(0).mean()
    log["style_abs"] = z_style.detach().abs().mean()
    for k, v in mk.items():
        log[f"valid_{k}"] = v.float().mean()
    return total, log, ema_m, ema_u


def run_config(a, lr, warmup, steps, n_files, ckpt_md5, commit, free, other_pids, torch_version):
    """config.json content. The kinetics / how2sign dict is exactly the one written before the option-A corpora existed
    (tests/test_pretrain_continue.py TestRunConfig); kinetics_handvisible / how2sign_matched add their paths."""
    cfg = dict(vars(a), lr_effective=lr, warmup_clips_effective=warmup, steps=steps, corpus_clips=n_files,
               checkpoint=os.path.relpath(CKPT, REPO), checkpoint_md5=ckpt_md5, git_commit=commit,
               gpu0_free_mb_at_start=free, gpu0_other_pids_at_start=other_pids, torch=torch_version, recipe="see scripts/pretrain_continue.py docstring")
    if a.corpus == "kinetics_handvisible":
        cfg.update(corpus_list=os.path.relpath(KINETICS_HV_LIST, REPO), corpus_clip_dir=os.path.relpath(KINETICS_HV_256, REPO),
                   kp_root=os.path.relpath(KINETICS_HV_KP61, REPO))
    elif a.corpus == "how2sign_matched":
        cfg.update(corpus_list=os.path.relpath(HOW2SIGN_MATCHED_LIST, REPO), corpus_clip_dir=os.path.relpath(HOW2SIGN_256, REPO),
                   kp_root=os.path.relpath(HOW2SIGN_KP61, REPO))
    elif a.corpus == "how2sign_crop":
        cfg.update(corpus_list=os.path.relpath(HOW2SIGN_LIST, REPO), corpus_clip_dir=os.path.relpath(HOW2SIGN_CROP256, REPO))
    return cfg


# ------------------------------------------------------------------------------- main
def gpu0_free_mb():
    out = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.strip())


def gpu0_other_pids():
    out = subprocess.run(["nvidia-smi", "--id=0", "--query-compute-apps=pid", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout
    return sorted(int(p) for p in out.split() if p.strip() and int(p) != os.getpid())


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--corpus", required=True, choices=["kinetics", "how2sign", "kinetics_handvisible", "how2sign_matched",
                                                          "how2sign_crop"])
    ap.add_argument("--budget-clips", type=int, required=True, help="total clips to train on")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True, help="new results folder")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None, help="default 8e-4 * batch / 512")
    ap.add_argument("--warmup-clips", type=int, default=None, help="default 5%% of the budget")
    ap.add_argument("--schedule", choices=["cosine", "constant"], default="cosine")
    ap.add_argument("--mask-ratio", type=float, default=None, help="default 0.9 (pixel) / 0.8 (signrep)")
    ap.add_argument("--objective", choices=["pixel", "signrep"], default="pixel")
    ap.add_argument("--kp-conf", type=float, default=0.5, help="signrep: keypoint confidence threshold")
    ap.add_argument("--signrep-off", default="", help="signrep: comma list of " + ",".join(so.GROUPS) + " to switch off")
    ap.add_argument("--disc-lr", type=float, default=1e-4, help="signrep: discriminator lr (paper A4)")
    # diagnostics (docs/pD_objective_spec.md "Pre-registered interpretation"); defaults = Phase 1 recipe
    ap.add_argument("--reg-norm", choices=["sum", "mean"], default="sum",
                    help="signrep: L_var / L_cov summed over D (paper, default) or divided by D=768 (VICReg)")
    ap.add_argument("--layer-decay", type=float, default=None, help="layer-wise lr decay (SignRep: 0.85); default off")
    ap.add_argument("--grad-clip", type=float, default=0.0, help="global grad-norm clip (SignRep: 1.0); 0 = off")
    ap.add_argument("--frames", choices=["time", "consecutive"], default="time",
                    help="time: 16 x 4/30 s (default); consecutive: 16 native frames (window-length diagnostic)")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop early after this wall time (pilots)")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--save-every-clips", type=int, default=1_000_000)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--ckpt-dir", default=None, help="default checkpoints/partC/<basename of --out>; must not exist")
    ap.add_argument("--min-free-mb", type=int, default=30000)
    ap.add_argument("--pixel-pairs", action="store_true",
                    help="pixel objective with 2 windows per video (P-D batch composition); default off")
    return ap


def main():
    a = build_parser().parse_args()

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        sys.exit("ERROR: set CUDA_VISIBLE_DEVICES=0 (GPU 0 is ours; GPU 1 is not)")
    free = gpu0_free_mb()
    if free < a.min_free_mb:
        sys.exit(f"ERROR: GPU 0 has {free} MiB free < {a.min_free_mb}; not starting")
    if os.path.exists(a.out):
        sys.exit(f"ERROR: {a.out} exists; results folders are never reused")
    if md5(CKPT)[:8] != CKPT_MD5:
        sys.exit("ERROR: checkpoint md5 mismatch")
    signrep = a.objective == "signrep"
    off = {g for g in a.signrep_off.split(",") if g}
    if off - set(so.GROUPS):
        sys.exit(f"ERROR: unknown --signrep-off {sorted(off - set(so.GROUPS))}; choose from {so.GROUPS}")
    if signrep and a.corpus not in KP_ROOT:
        sys.exit("ERROR: --objective signrep needs a corpus with a keypoint cache: " + " or ".join(KP_ROOT))
    if signrep and a.batch % 2:
        sys.exit("ERROR: --objective signrep needs an even --batch (16 videos x 2 windows)")
    if off and not signrep:
        sys.exit("ERROR: --signrep-off needs --objective signrep")
    if a.pixel_pairs and (signrep or a.batch % 2):
        sys.exit("ERROR: --pixel-pairs needs --objective pixel and an even --batch")
    if a.mask_ratio is None:
        a.mask_ratio = 0.8 if signrep else 0.9
    lr = a.lr if a.lr is not None else 8e-4 * a.batch / 512
    warmup = a.warmup_clips if a.warmup_clips is not None else int(0.05 * a.budget_clips)
    steps = a.budget_clips // a.batch

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    files = corpus_files(a.corpus)
    if signrep:
        missing_kp = [f for f in files if not os.path.exists(kp_file(f, KP_ROOT[a.corpus]))]
        if missing_kp:
            sys.exit(f"ERROR: {len(missing_kp)} clips have no keypoint cache file, e.g. {missing_kp[:2]}")
        per_step = a.batch // 2                                        # videos per batch, 2 windows each
        ds = PairClipDataset(files, a.seed, a.kp_conf, kp_root=KP_ROOT[a.corpus], frames=a.frames)
    elif a.pixel_pairs:
        per_step, ds = a.batch // 2, PixelPairDataset(files, a.seed, a.frames)   # videos per batch, 2 windows each
    else:
        per_step, ds = a.batch, ClipDataset(files, a.seed, a.frames)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=per_step, sampler=BudgetSampler(len(files), steps * per_step, a.seed),
        num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=a.workers > 0,
        prefetch_factor=4 if a.workers > 0 else None)
    dev = torch.device("cuda:0")
    model = load_model().to(dev).train()
    head = disc = dopt = None
    if signrep:
        n_enc = freeze_non_encoder(model)
        assert n_enc == 298, n_enc
        head = so.SignDecoder().to(dev).train()
        opt = torch.optim.AdamW(param_groups(torch.nn.ModuleList([model, head]), 0.05, a.layer_decay), lr=lr,
                                betas=(0.9, 0.95),
                                fused=True)
        if "adv" not in off:
            disc = so.StyleDiscriminator().to(dev).train()
            dopt = torch.optim.AdamW(disc.parameters(), lr=a.disc_lr, betas=(0.5, 0.9), weight_decay=1e-3)
        gen = torch.Generator().manual_seed(a.seed)                    # negatives for the style pairs
        ema_m = ema_u = 0.5
    else:
        opt = torch.optim.AdamW(param_groups(model, 0.05, a.layer_decay), lr=lr, betas=(0.9, 0.95), fused=True)

    name = os.path.basename(os.path.normpath(a.out))
    ckdir = os.path.abspath(a.ckpt_dir) if a.ckpt_dir else os.path.join(REPO, "checkpoints/partC", name)
    if not a.no_save and os.path.exists(ckdir):
        sys.exit(f"ERROR: checkpoint dir {ckdir} exists; checkpoints are never overwritten")
    os.makedirs(a.out)
    commit = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    cfg = run_config(a, lr, warmup, steps, len(files), md5(CKPT), commit, free, gpu0_other_pids(), torch.__version__)
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    print(json.dumps({k: cfg[k] for k in ("corpus", "corpus_clips", "budget_clips", "batch", "steps",
                                          "lr_effective", "warmup_clips_effective", "seed")}), flush=True)

    log = open(os.path.join(a.out, "train_log.jsonl"), "w")
    t_start = time.time()
    t_last, clips, losses, wait, step = t_start, 0, [], 0.0, 0
    next_save = a.save_every_clips
    t_fetch = time.time()
    stopped_early = False
    terms = {}                                            # signrep: logged scalars since the last log line

    def ckpt_payload():
        d = {"model_state": model.state_dict(), "clips_seen": clips, "epoch": None,
             "optimizer_state": opt.state_dict(), "objective": a.objective}
        if signrep:                                       # encoder keys stay in model_state (extractor layout)
            d.update(signrep_head_state=head.state_dict(), signrep_off=sorted(off), reg_norm=a.reg_norm, ema_matched=ema_m,
                     ema_unmatched=ema_u, disc_state=disc.state_dict() if disc else None,
                     disc_optimizer_state=dopt.state_dict() if dopt else None)
        return d

    for batch in loader:
        wait += time.time() - t_fetch
        lr_now = lr_at(clips, lr, warmup, a.budget_clips, a.schedule)
        set_lrs(opt, lr_now)                                                    # x lr_scale with --layer-decay
        if signrep:
            x, tg, mk = batch
            x = x.flatten(0, 1).to(dev, non_blocking=True)                     # (16, 2, ...) -> 32 windows
            tg = {k: v.flatten(0, 1).to(dev, non_blocking=True) for k, v in tg.items()}
            mk = {k: v.flatten(0, 1).to(dev, non_blocking=True) for k, v in mk.items()}
            if dopt is not None:
                for g in dopt.param_groups:
                    g["lr"] = lr_at(clips, a.disc_lr, warmup, a.budget_clips, a.schedule)
            loss, st, ema_m, ema_u = signrep_step(model, head, disc, opt, dopt, x, tg, mk, a.mask_ratio, off,
                                                  ema_m, ema_u, gen, a.grad_clip, a.reg_norm)
            for k, v in st.items():
                terms.setdefault(k, []).append(v)
        else:
            x = (batch.flatten(0, 1) if a.pixel_pairs else batch).to(dev, non_blocking=True)
            loss, gn = pixel_step(model, opt, x, a.mask_ratio, a.grad_clip)
            if gn is not None:
                terms.setdefault("grad_norm", []).append(gn.detach())
        step += 1
        clips += x.shape[0]
        losses.append(loss.detach())
        if step % a.log_every == 0:
            now = time.time()
            rec = {"step": step, "clips": clips, "loss": float(torch.stack(losses).float().mean()),
                   "lr": lr_now, "clips_per_s": a.log_every * a.batch / (now - t_last),
                   "data_wait_frac": wait / (now - t_last), "elapsed_min": (now - t_start) / 60}
            rec.update({k: float(torch.stack([v.float().cpu() for v in vs]).mean()) for k, vs in terms.items()})
            terms = {}                                    # pixel: only grad_norm (with --grad-clip); signrep: all terms
            if signrep:
                rec.update(ema_matched=ema_m, ema_unmatched=ema_u)
            if not math.isfinite(rec["loss"]):
                sys.exit(f"ERROR: non-finite loss at step {step}")
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(json.dumps(rec), flush=True)
            t_last, losses, wait = now, [], 0.0
        if not a.no_save and clips >= next_save:
            os.makedirs(ckdir, exist_ok=True)
            torch.save(ckpt_payload(), os.path.join(ckdir, f"clips_{clips}.pth"))
            next_save += a.save_every_clips
        if a.max_minutes and time.time() - t_start > a.max_minutes * 60:
            stopped_early = True
            break
        t_fetch = time.time()

    wall = time.time() - t_start
    if not a.no_save:
        os.makedirs(ckdir, exist_ok=True)
        torch.save(ckpt_payload(), os.path.join(ckdir, "last.pth"))
    lines = [json.loads(l) for l in open(os.path.join(a.out, "train_log.jsonl"))]
    m = {"corpus": a.corpus, "objective": a.objective, "signrep_off": sorted(off), "mask_ratio": a.mask_ratio,
         "frames": a.frames, "layer_decay": a.layer_decay, "grad_clip": a.grad_clip, "reg_norm": a.reg_norm,
         "seed": a.seed, "clips_seen": clips, "steps": step, "budget_clips": a.budget_clips,
         "stopped_early": stopped_early, "pixel_pairs": a.pixel_pairs, "wall_min": wall / 60, "clips_per_s_overall": clips / wall,
         "max_gpu_mem_gb": round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2),
         "first_logged_loss": lines[0]["loss"] if lines else None,
         "last_logged_loss": lines[-1]["loss"] if lines else None, "git_commit": commit,
         # other processes on GPU 0 -> timings are contention-affected, never report them as cost
         "shared_gpu": bool(cfg["gpu0_other_pids_at_start"] or gpu0_other_pids()),
         "checkpoint_dir": None if a.no_save else os.path.relpath(ckdir, REPO)}
    json.dump(m, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    print(json.dumps(m), flush=True)


if __name__ == "__main__":
    main()
