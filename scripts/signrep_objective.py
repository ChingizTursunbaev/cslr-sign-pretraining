"""SignRep objective for Part C P-D (scripts/pretrain_continue.py --objective signrep).

Every number and every deviation from the paper is documented in docs/pD_objective_spec.md
(arXiv 2503.08529v1 Sec. 3-5, A1-A4; sign-decoder layers from the released SignRep inference code).
This module holds:
  window_targets()  sign-prior targets + masks for one 16-frame window, from the 61-point 2D keypoint
                    cache (scripts/build_how2sign_kp61.py); numpy, runs in dataloader workers
  SignDecoder       fc (LN + Linear, no bias) -> z_avg; Conv1d/GELU/ConvTranspose1d upsampler -> 16 x 384;
                    one Linear per prior; activity MLP on z_avg
  StyleDiscriminator style MLP (x100 input) + spectral-norm 4-layer judge, sigmoid output
  losses            masked smooth-L1, variance, covariance, Gram style vector, adversarial style loss
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

U = 0.35                      # 1 unit = shoulder width / 0.35, i.e. ~metres (ASSUMPTION, spec DEVIATION 2)
STOMACH_OFFSET = 0.65         # stomach line = shoulder-mid y + 0.65 shoulder widths (spec DEVIATION 4)
# Paper: 0.26 over 21 x 3 coords (-> 0.173 for 21 x 2). Recalibrated to OpenPose 2D jitter and 2.133 s windows:
# 0.4 = end of the still mode of below-stomach-line hands, measured on 2,000 windows (spec DEVIATION 5).
ACT_STD_SUM = 0.4
ACT_MIN_FRAMES, ACT_MIN_KPTS = 8, 11
NUM_FRAMES = 16

# ---- 61-point layout (paper Fig. A1): 0-18 body, 19-39 right hand, 40-60 left hand
RH, LH = 19, 40
FINGER_TIPS = (4, 8, 12, 16, 20)                    # relative to a hand's wrist index
HAND_BONES = [(0 if j == 0 else f * 4 + j, f * 4 + j + 1) for f in range(5) for j in range(4)]  # 20 (parent, child)
# 15 joints (a, b, c): angle at b = angle(b->c) - angle(a->b), with a = wrist for the first joint of each finger
HAND_JOINTS = [(0 if j == 0 else f * 4 + j, f * 4 + j + 1, f * 4 + j + 2) for f in range(5) for j in range(3)]
BODY_BONES = [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (RH, RH + 9), (LH, LH + 9), (13, 10), (18, 17), (16, 15)]
BODY_JOINTS = [((3, 0), (0, 1)), ((0, 1), (1, 2)), ((1, 2), (RH, RH + 9)),     # right shoulder, elbow, wrist
               ((0, 3), (3, 4)), ((3, 4), (4, 5)), ((4, 5), (LH, LH + 9))]     # left shoulder, elbow, wrist
TIP_SRC = {RH: [RH + t for t in FINGER_TIPS], LH: [LH + t for t in FINGER_TIPS]}
TIP_DST = {h: [h + d for d in (0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20)] for h in (RH, LH)}   # paper A1 (left: 40,41,44,...)
INTER_SRC = [RH] + TIP_SRC[RH] + [LH] + TIP_SRC[LH]                                      # 12
INTER_DST = [0, 3, 6, 7, 10, 13, 15, 16, 17, 18] + INTER_SRC                             # 22

# name -> (group, weight w, target scale psi, dim per frame); paper Table tab:hyp
PRIORS = {
    "body_ang": ("angle", 10.0, 1.0, 17 * 2), "rh_ang": ("angle", 10.0, 1.0, 35 * 2), "lh_ang": ("angle", 10.0, 1.0, 35 * 2),
    "body_kpt": ("kpt", 10.0, 1.0, 61 * 2), "rh_kpt": ("kpt", 10.0, 2.0, 21 * 2), "lh_kpt": ("kpt", 10.0, 2.0, 21 * 2),
    "body_dist": ("dist", 20.0, 1.0, 12 * 22 * 2), "rh_dist": ("dist", 20.0, 4.0, 5 * 11 * 2), "lh_dist": ("dist", 20.0, 4.0, 5 * 11 * 2),
}
W_ACT, W_VAR, W_COV, W_ADV = 0.2, 1.0, 0.004, 2.0
GROUPS = ("angle", "kpt", "dist", "act", "var", "cov", "adv")


# ------------------------------------------------------------------------------------------- targets
def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _bone_angle(xy, a, b):
    d = xy[:, b] - xy[:, a]
    return np.arctan2(d[:, 1], d[:, 0])


def _angles(xy, valid, bones, joints):
    """-> (T, 2 * n_angles) [sin..., cos...] interleaved per angle, mask same shape."""
    vals, masks = [], []
    for a, b in bones:
        vals.append(_bone_angle(xy, a, b)); masks.append(valid[:, a] & valid[:, b])
    for j in joints:
        if len(j) == 3:                                  # hand: (a, b, c), bones a->b and b->c
            (p1, p2), (c1, c2) = (j[0], j[1]), (j[1], j[2])
        else:                                            # body: (parent bone), (child bone)
            (p1, p2), (c1, c2) = j
        vals.append(_wrap(_bone_angle(xy, c1, c2) - _bone_angle(xy, p1, p2)))
        masks.append(valid[:, p1] & valid[:, p2] & valid[:, c1] & valid[:, c2])
    v, m = np.stack(vals, 1), np.stack(masks, 1)                       # (T, n)
    out = np.stack([np.sin(v), np.cos(v)], 2).reshape(len(v), -1)      # (T, 2n): sin, cos per angle
    return out.astype(np.float32), np.repeat(m, 2, axis=1)


def _diffs(xy, valid, src, dst):
    d = xy[:, dst][:, None, :, :] - xy[:, src][:, :, None, :]          # (T, S, D, 2) = dst - src
    m = valid[:, src][:, :, None] & valid[:, dst][:, None, :]           # (T, S, D)
    return d.reshape(len(xy), -1), np.repeat(m[..., None], 2, axis=3).reshape(len(xy), -1)


def head_angle(xy, valid):
    """Head axis: nose (8) -> mouth centre ((17 + 18) / 2)."""
    d = (xy[:, 17] + xy[:, 18]) / 2 - xy[:, 8]
    return np.arctan2(d[:, 1], d[:, 0]), valid[:, 8] & valid[:, 17] & valid[:, 18]


def activity(xy, valid, hand):
    """-> (target 1 active / 0 inactive, mask) for one hand over the window (paper A1, spec DEVIATIONS 4-5)."""
    hv = valid[:, hand:hand + 21]
    if int((hv.sum(1) >= ACT_MIN_KPTS).sum()) < ACT_MIN_FRAMES:
        return 0.0, False
    w = hv[:, 0]                                                       # hand wrist valid per frame
    below = bool(np.all(xy[w, hand, 1] > STOMACH_OFFSET * U)) if w.any() else False   # y grows downwards
    stds = []
    for k in range(21):
        vk = hv[:, k]
        if vk.sum() >= 2:
            stds.extend(np.std(xy[vk, hand + k], axis=0))              # x and y, population std over time
    still = bool(stds) and float(np.mean(stds)) * 42 < ACT_STD_SUM
    return (0.0 if (below and still) else 1.0), True


def window_targets(kp, idx, conf=0.5):
    """kp: (n_frames, 61, 3) pixel x, y, conf of one clip; idx: the 16 sampled frame indices.
    -> (targets, masks): dict name -> float32 (16, dim) for each prior in PRIORS, plus 'act' (2,)
    [left, right] with mask (2,). All masks False if no frame of the window has both shoulders valid."""
    p = kp[np.asarray(idx)]
    valid = p[..., 2] >= conf
    T = len(idx)
    sh = valid[:, 0] & valid[:, 3]
    t, m = {}, {}
    if not sh.any():
        for name, (_, _, _, dim) in PRIORS.items():
            t[name], m[name] = np.zeros((T, dim), np.float32), np.zeros((T, dim), bool)
        t["act"], m["act"] = np.zeros(2, np.float32), np.zeros(2, bool)
        return t, m
    s = float(np.median(np.linalg.norm(p[sh, 0, :2] - p[sh, 3, :2], axis=1)))
    origin = np.median((p[sh, 0, :2] + p[sh, 3, :2]) / 2, axis=0)
    xy = (p[..., :2] - origin) / s * U                                  # (T, 61, 2), ~metres, y down
    t["body_kpt"] = xy.reshape(T, -1); m["body_kpt"] = np.repeat(valid, 2, axis=1)
    for name, h in (("rh", RH), ("lh", LH)):
        rel = xy[:, h:h + 21] - xy[:, h:h + 1]
        t[f"{name}_kpt"] = rel.reshape(T, -1)
        m[f"{name}_kpt"] = np.repeat(valid[:, h:h + 21] & valid[:, h:h + 1], 2, axis=1)
        hb = [(h + a, h + b) for a, b in HAND_BONES]
        hj = [(h + a, h + b, h + c) for a, b, c in HAND_JOINTS]
        t[f"{name}_ang"], m[f"{name}_ang"] = _angles(xy, valid, hb, hj)
        t[f"{name}_dist"], m[f"{name}_dist"] = _diffs(xy, valid, TIP_SRC[h], TIP_DST[h])
    ba, bm = _angles(xy, valid, BODY_BONES, BODY_JOINTS)                # 10 bones + 6 joints = 16 angles
    ha, hm = head_angle(xy, valid)                                      # + head axis = 17
    t["body_ang"] = np.concatenate([ba, np.stack([np.sin(ha), np.cos(ha)], 1)], 1).astype(np.float32)
    m["body_ang"] = np.concatenate([bm, np.stack([hm, hm], 1)], 1)
    t["body_dist"], m["body_dist"] = _diffs(xy, valid, INTER_SRC, INTER_DST)
    al, ml = activity(xy, valid, LH)
    ar, mr = activity(xy, valid, RH)
    t["act"], m["act"] = np.array([al, ar], np.float32), np.array([ml, mr])
    for k in PRIORS:                                                   # finite and masked-out values zeroed
        t[k] = np.where(m[k], t[k], 0.0).astype(np.float32)
        assert t[k].shape == (T, PRIORS[k][3]), (k, t[k].shape)
    return t, m


# ------------------------------------------------------------------------------------------- modules
class SignDecoder(nn.Module):
    """Released SignRep head (FINAL_hiera_latent_model_head_v25_active + dict_head_v6_FINAL_thoughtful)."""

    def __init__(self, dim=768, hidden=512, up_dim=384, frames=NUM_FRAMES, priors=PRIORS):
        super().__init__()
        self.fc = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim, bias=False))
        self.up = nn.Sequential(nn.Conv1d(dim, hidden, 1), nn.GELU(), nn.ConvTranspose1d(hidden, up_dim, frames))
        self.heads = nn.ModuleDict({k: nn.Linear(up_dim, v[3]) for k, v in priors.items()})
        self.active = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, 2))

    def forward(self, z_lat):
        z_avg = self.fc(z_lat)                                          # (B, D)
        z_up = self.up(z_avg.unsqueeze(-1)).permute(0, 2, 1)            # (B, 16, 384)
        out = {k: h(z_up) for k, h in self.heads.items()}               # (B, 16, dim)
        out["act"] = self.active(z_avg)                                 # (B, 2)
        return z_avg, out


class StyleDiscriminator(nn.Module):
    """Paper A4: style x100 -> 2-layer MLP (768) -> LN; concat with z_avg -> 4 spectral-norm linear layers -> 1."""

    def __init__(self, dim=768, scale=100.0):
        super().__init__()
        self.scale = scale
        self.style = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim), nn.GELU(), nn.LayerNorm(dim))
        sn = nn.utils.parametrizations.spectral_norm
        self.judge = nn.Sequential(sn(nn.Linear(2 * dim, dim)), nn.GELU(), sn(nn.Linear(dim, dim)), nn.GELU(),
                                   sn(nn.Linear(dim, dim)), nn.GELU(), sn(nn.Linear(dim, 1)))

    def forward(self, z_avg, z_style):
        s = self.style(z_style * self.scale)
        return torch.sigmoid(self.judge(torch.cat([z_avg, s], -1)).squeeze(-1))


# ------------------------------------------------------------------------------------------- losses
def masked_smooth_l1(pred, target, mask):
    """Mean SmoothL1 (beta 1) over valid elements; 0 (graph-connected) if none is valid."""
    mask = mask.to(pred.dtype)
    n = mask.sum()
    if n.item() == 0:
        return pred.sum() * 0.0
    return (F.smooth_l1_loss(pred, target, reduction="none") * mask).sum() / n


def variance_loss(z, eps=1e-4, norm="sum"):
    """Paper eq. 3-4: sum_j max(0, 1 - std_j), std over the batch with N - 1 (eps: spec DEVIATION 6).
    norm='mean' divides by D (VICReg convention; --reg-norm mean diagnostic)."""
    loss = F.relu(1.0 - torch.sqrt(z.var(dim=0, unbiased=True) + eps)).sum()
    return _reg_norm(loss, z.shape[1], norm)


def covariance_loss(z, norm="sum"):
    """Paper eq. 5-6: C = (1/N) Zc^T Zc, sum of squared off-diagonal entries.
    norm='mean' divides by D (VICReg convention; --reg-norm mean diagnostic)."""
    zc = z - z.mean(0)
    c = zc.T @ zc / z.shape[0]
    return _reg_norm((c ** 2).sum() - (torch.diagonal(c) ** 2).sum(), z.shape[1], norm)


def _reg_norm(loss, d, norm):
    if norm == "sum":
        return loss
    if norm == "mean":
        return loss / d
    raise ValueError(f"reg norm must be 'sum' or 'mean', got {norm!r}")


def style_vector(tokens):
    """Gram matrix of the encoder tokens (B, K, D), G = Z^T Z / K, averaged over its column dim -> (B, D).
    Computed without forming G: mean_k G[j, k] = (1/K) sum_t Z[t, j] * mean_k Z[t, k]."""
    return torch.einsum("btj,bt->bj", tokens, tokens.mean(-1)) / tokens.shape[1]


def pair_and_negatives(batch, generator=None):
    """Batch layout = [v0 w0, v0 w1, v1 w0, v1 w1, ...]. -> (pair index, negative index) per item:
    the pair is the other window of the same video, the negative a uniformly drawn item of another video."""
    assert batch % 2 == 0 and batch >= 4
    pair = torch.arange(batch) ^ 1
    r = torch.randint(0, batch - 2, (batch,), generator=generator)
    own = torch.arange(batch) // 2 * 2                                  # first index of own video
    neg = r + (r >= own).long() * 2                                     # skip the 2 items of the own video
    return pair, neg


def adversarial_loss(d_pos, d_neg, e_m, e_u):
    """Paper eq. 7-9: encoder pushes D(matched) down to E_U and D(unmatched) up to E_M; only if E_M > E_U."""
    if not e_m > e_u:
        return d_pos.sum() * 0.0
    return (F.relu(d_pos - e_u) ** 2 + F.relu(e_m - d_neg) ** 2).mean()


def ema(old, new, momentum=0.1):
    return (1 - momentum) * old + momentum * new


def recon_losses(pred, targets, masks, off=()):
    """-> dict name -> loss (unweighted; psi applied to the target), for every prior whose group is on."""
    out = {}
    for name, (group, _, psi, _) in PRIORS.items():
        if group not in off:
            out[name] = masked_smooth_l1(pred[name].float(), targets[name] * psi, masks[name])
    if "act" not in off:
        out["act"] = masked_smooth_l1(pred["act"].float(), targets["act"], masks["act"])
    return out


def weighted_recon(losses):
    w = {k: v[1] for k, v in PRIORS.items()} | {"act": W_ACT}
    total = None
    for k, v in losses.items():
        total = w[k] * v if total is None else total + w[k] * v
    return total
