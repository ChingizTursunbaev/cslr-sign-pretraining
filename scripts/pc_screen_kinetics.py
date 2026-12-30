#!/usr/bin/env python3
"""P-C Step 2: screen Kinetics-400 train clips for visible signer-like upper bodies and hands (docs/PC_spec.md).

Random K400 clips rarely show hands, so P-D's pose objective on the P-A subset would see mostly masked hand targets.
This screens a candidate pool with the OpenPose port (scripts/openpose_torch.py) on a frame subsample and records,
per clip, what the selection rule (scripts/pc_select_subset.py) needs.

Candidate pool = K400 train rows of the classes in POOL_CLASSES (file present, "sign language interpreting" never
included: make_kinetics_subset.k400_eligible excludes it before the class filter), visited in the P-A walk order
(np.random.default_rng(--seed).permutation of the name-sorted pool), so selection can take the screened clips as a
prefix of that order. --start / --limit screen a slice of the order; reruns append and skip clips already screened.

Per clip (CSV columns): path label youtube_id time_start time_end frames fps duration_s width height screened
frac_shoulders frac_rhand frac_lhand frac_anyhand frac_rule seconds
  screened       frames run through the port: 16 evenly spaced (np.round(np.linspace(0, frames - 1, 16)))
  frac_shoulders both shoulders (61-point indices 0 and 3) at conf >= 0.5
  frac_rhand/lhand >= 11 of the 21 hand keypoints at conf >= 0.5 (right 19-39, left 40-60; the activity rule's count)
  frac_anyhand   at least one of the two hands as above
  frac_rule      both shoulders AND at least one hand: the selection rule is frac_rule > 0.5
  duration_s     frames / fps from OpenCV (as P-A); frames 0 = unreadable
Usable duration is decided at selection (>= one 64/30 s window, as P-A).
GPU 0 only (CUDA_VISIBLE_DEVICES=0); run through scripts/pc_run.sh (memory gate). Do not launch without the human's OK.
"""
import argparse, csv, json, os, sys, time

import cv2
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import make_kinetics_subset as mk  # noqa: E402
import build_how2sign_kp61 as bk  # noqa: E402

# Classes whose typical clip shows ONE person at roughly upper-body range, facing the camera, with the hands in front
# of the torso or face as part of the action: the closest generic analogue of a signer's framing (How2Sign: one
# signer, frontal, waist up). Groups: (a) talking or gesturing to the camera, (b) hand actions at face level,
# (c) eating and drinking, (d) hand-held instruments played seated or standing, (e) table-top manipulation facing the
# camera, (f) upper-body exercises facing the camera. Left out on purpose: far-field and full-body sports, vehicles,
# water and snow, crowds, animals as the subject, and close-ups of hands alone (nails, knots), which fail the shoulder
# rule anyway. The list only sets the pool; the per-clip screening decides which clips enter. "sign language
# interpreting" is excluded (as for P-A) so that P-C contains no signing.
POOL_CLASSES = {
    # (a) talking or gesturing to the camera
    "answering questions", "news anchoring", "presenting weather forecast", "testifying", "auctioning", "beatboxing",
    "singing", "laughing", "crying", "whistling", "sneezing", "yawning", "celebrating", "pumping fist", "applauding",
    "clapping", "finger snapping", "drumming fingers", "air drumming", "rock scissors paper", "counting money",
    "texting", "using computer", "playing controller", "tapping pen", "writing", "drawing", "reading book",
    "reading newspaper",
    # (b) hand actions at face level
    "applying cream", "brushing hair", "brushing teeth", "blowing nose", "curling hair", "fixing hair",
    "filling eyebrows", "braiding hair", "trimming or shaving beard", "tying tie", "tying bow tie", "smoking",
    "smoking hookah", "gargling",
    # (c) eating and drinking
    "drinking", "drinking beer", "drinking shots", "eating burger", "eating cake", "eating chips", "eating doughnuts",
    "eating hotdog", "eating ice cream", "eating spaghetti", "eating carrots", "eating watermelon", "tasting food",
    "tasting beer",
    # (d) hand-held instruments
    "playing guitar", "strumming guitar", "tapping guitar", "playing ukulele", "playing bass guitar", "playing violin",
    "playing harmonica", "playing keyboard", "playing piano", "playing flute", "playing recorder", "playing clarinet",
    "playing trumpet", "playing saxophone", "playing accordion",
    # (e) table-top manipulation facing the camera
    "knitting", "folding paper", "folding napkins", "wrapping present", "unboxing", "opening present",
    "shuffling cards", "playing cards", "making jewelry", "making tea", "tossing coin", "contact juggling",
    "sharpening pencil",
    # (f) upper-body exercises facing the camera
    "exercising arm", "stretching arm", "front raises", "dancing macarena",
}
# Hand-visible Kinetics, widened pool (human decision 2026-11-12, option A in docs/PC_spec.md): the 89 classes above plus
# the 86 classes outside them with at least one passing clip in the 25-clip-per-class sample
# (data/subsets/kinetics_pC_class_sample25_seed0.csv); the other 224 classes passed 0 of 25. Over K400 train, val and
# test (no part of the study evaluates on Kinetics).
ADDED_CLASSES = {
    "archery", "arm wrestling", "arranging flowers", "assembling computer", "baking cookies", "balloon blowing",
    "bandaging", "barbequing", "bartending", "bench pressing", "blasting sand", "bouncing on trampoline",
    "breading or breadcrumbing", "breakdancing", "building cabinet", "busking", "carving pumpkin", "catching fish",
    "chopping wood", "clean and jerk", "cleaning gutters", "climbing a rope", "cooking chicken", "cooking egg",
    "cooking on campfire", "cooking sausages", "cracking neck", "cutting watermelon", "dining",
    "exercising with an exercise ball", "feeding birds", "flipping pancake", "frying vegetables",
    "giving or receiving award", "golf chipping", "grooming horse", "headbanging", "high kick", "hockey stop",
    "holding snake", "hopscotch", "hugging", "hula hooping", "juggling soccer ball", "lunge", "making sushi",
    "massaging feet", "moving furniture", "opening bottle", "paragliding", "parasailing", "parkour", "peeling apples",
    "planting trees", "playing bagpipes", "playing cello", "playing didgeridoo", "playing harp", "playing monopoly",
    "playing poker", "pumping gas", "push up", "recording music", "riding unicycle", "robot dancing", "setting table",
    "shaking head", "shearing sheep", "shredding paper", "situp", "slacklining", "spray painting", "squat",
    "stomping grapes", "stretching leg", "swing dancing", "swinging legs", "tai chi", "tap dancing", "throwing ball",
    "using segway", "waxing chest", "waxing eyebrows", "waxing legs", "windsurfing", "zumba",
}
WIDENED_CLASSES = POOL_CLASSES | ADDED_CLASSES
SPLITS = ("train", "val", "test")
N_SCREEN, CONF, MIN_HAND_KP = 16, 0.5, 11
COLS = ["path", "label", "youtube_id", "time_start", "time_end", "frames", "fps", "duration_s", "width", "height",
        "screened", "frac_shoulders", "frac_rhand", "frac_lhand", "frac_anyhand", "frac_rule", "seconds"]


def pool(seed=0):
    """The candidate pool in walk order: [(name, csv row)]."""
    assert mk.EXCLUDE not in POOL_CLASSES
    rows, _, _ = mk.k400_eligible(POOL_CLASSES)
    order = np.random.default_rng(seed).permutation(len(rows))
    return [rows[i] for i in order]


def widened_rest():
    """Everything of the widened pool NOT already in the pool screening (which covered POOL_CLASSES on train):
    POOL_CLASSES on val/test and ADDED_CLASSES on train/val/test, in (split, name) order. Selection takes every
    passing clip, so the order only affects the order of the CSV rows."""
    assert mk.EXCLUDE not in WIDENED_CLASSES and len(WIDENED_CLASSES) == 175
    out = []
    for split in SPLITS:
        rows, _, _ = mk.k400_eligible(WIDENED_CLASSES if split != "train" else ADDED_CLASSES, split)
        out += rows
    return out


def clip_path(name, r):
    return f"{mk.K400}/{r.get('split', 'train')}/{name}"


def class_sample(per_class, seed=0):
    """For the widening proposal (not a selection): per K400 class OUTSIDE POOL_CLASSES ("sign language interpreting"
    excluded), the first `per_class` clips of np.random.default_rng([seed, class index]).permutation of its name-sorted
    eligible clips. Classes in sorted order."""
    rows, _, _ = mk.k400_eligible()
    by = {}
    for name, r in rows:
        if r["label"] not in POOL_CLASSES:
            by.setdefault(r["label"], []).append((name, r))
    out = []
    for ci, lab in enumerate(sorted(by)):
        L = by[lab]
        out += [L[i] for i in np.random.default_rng([seed, ci]).permutation(len(L))[:per_class]]
    return out


def frame_stats(kp61):
    """kp61 (T, 61, 3) -> per-frame booleans: shoulders, right hand, left hand."""
    c = kp61[..., 2] >= CONF
    return c[:, 0] & c[:, 3], c[:, 19:40].sum(1) >= MIN_HAND_KP, c[:, 40:61].sum(1) >= MIN_HAND_KP


def read_screen_frames(path):
    cv2.setNumThreads(1)
    c = cv2.VideoCapture(path)
    n, fps = int(c.get(cv2.CAP_PROP_FRAME_COUNT)), float(c.get(cv2.CAP_PROP_FPS))
    w, h = int(c.get(3)), int(c.get(4))
    if n <= 0 or fps <= 0:
        return n, fps, w, h, []
    want = sorted(set(np.round(np.linspace(0, n - 1, N_SCREEN)).astype(int).tolist()))
    out, i = {}, 0
    while i <= want[-1]:
        ok, f = c.read()
        if not ok:
            break
        if i in want:
            out[i] = f
        i += 1
    c.release()
    return n, fps, w, h, [out[j] for j in want if j in out]


def keep_as_is(x):
    return x                                   # collate: frames stay numpy (DataLoader would convert them to tensors)


class Frames(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, r = self.items[i]
        return name, r, read_screen_frames(clip_path(name, r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO, "data/subsets/kinetics_pC_screening_seed0.csv"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, required=True, help="clips of the walk order to screen in this call")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=6, help="CPU decoding processes")
    ap.add_argument("--widened", action="store_true",
                    help="screen the rest of the widened pool (hand-visible Kinetics; use its own --out)")
    ap.add_argument("--class-sample", type=int, default=0,
                    help="screen this many clips per class outside the pool (widening proposal; use its own --out)")
    a = ap.parse_args()
    if a.device != "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        sys.exit("ERROR: set CUDA_VISIBLE_DEVICES=0 (GPU 0 is ours; GPU 1 is not)")
    import openpose_torch as opt
    if (a.class_sample or a.widened) and a.out == ap.get_default("out"):
        sys.exit("ERROR: --class-sample / --widened need their own --out (the pool screening file is kept as it is)")
    src = class_sample(a.class_sample, a.seed) if a.class_sample else (widened_rest() if a.widened else pool(a.seed))
    items = src[a.start:a.start + a.limit]
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {r["path"] for r in csv.DictReader((l for l in f if not l.startswith("#")))}
    todo = [(n, r) for n, r in items if clip_path(n, r) not in done]
    new = not os.path.exists(a.out)
    fh = open(a.out, "a", newline="")
    w = csv.writer(fh)
    if new:
        fh.write(f"# P-C screening, scripts/pc_screen_kinetics.py: pool = {len(POOL_CLASSES)} classes "
                 f"(POOL_CLASSES), walk order np.random.default_rng({a.seed}).permutation, {N_SCREEN} frames per clip, "
                 f"conf >= {CONF}, hand >= {MIN_HAND_KP}/21; rows appended per call (start/limit in the log)\n")
        w.writerow(COLS)
    op = opt.OpenPose(a.device, batch=16)
    dl = torch.utils.data.DataLoader(Frames(todo), batch_size=None, collate_fn=keep_as_is, num_workers=a.workers, prefetch_factor=4 if a.workers else None)
    t0, k = time.time(), 0
    for name, r, (n, fps, wd, ht, frames) in dl:
        t = time.time()
        if frames:
            kp = np.stack([bk.person_to_kp61(p) if p is not None else np.zeros((61, 3), np.float32) for p in op(frames)])
            sh, rh, lh = frame_stats(kp)
            fr = [float(sh.mean()), float(rh.mean()), float(lh.mean()), float((rh | lh).mean()), float((sh & (rh | lh)).mean())]
        else:
            fr = [0.0] * 5
        dur = n / fps if n > 0 and fps > 0 else 0.0
        w.writerow([clip_path(name, r), r["label"], r["youtube_id"], r["time_start"], r["time_end"], n,
                    f"{fps:.4f}", f"{dur:.3f}", wd, ht, len(frames)] + [f"{x:.4f}" for x in fr] + [f"{time.time() - t:.2f}"])
        k += 1
        if k % 200 == 0:
            fh.flush()
            print(json.dumps({"screened": k, "of": len(todo), "clips_per_s": round(k / (time.time() - t0), 3),
                              "gpu_reserved_gb": round(torch.cuda.memory_reserved() / 2 ** 30, 1) if a.device != "cpu" else None}), flush=True)
    fh.close()
    print(json.dumps({"screened": k, "skipped_already_done": len(items) - len(todo), "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
