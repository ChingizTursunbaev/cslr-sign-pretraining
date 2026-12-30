#!/usr/bin/env python3
"""Sign-Pix-C (prereg/c1_signer_crop.md, run tag `cr`): per-clip signer boxes, crop rendering, and the pre-launch
correctness checks. CPU only; never touches the GPU; never overwrites (outputs are new paths opened with mode "x" or
written to a temp name and renamed).

Box rule (one box per clip, fixed for all its frames; plan section 1; human decision 2026-12-03, after the pre-launch
check: union with margins 0.5 / 0.25 and percentiles with margin 0.5 miss the 0.70 overlap threshold, union with margin 0
passes (0.841) with no margin; chosen before any run of this arm, no outcome data):
  points   61-point layout (scripts/build_how2sign_kp61.py): 0-5 shoulders/elbows/wrists, 8-18 face, 19-60 hands;
           hips (6-7) excluded; valid = confidence >= 0.5; coordinates in the raw video's pixels.
  extent   all valid points of all frames of the clip are pooled; x_lo, x_hi = the 2nd and 98th percentiles of their
           x coordinates and y_lo, y_hi those of their y coordinates, per coordinate separately (numpy.percentile,
           linear interpolation). Points beyond these percentiles (extreme gestures, stray detections) may fall
           outside the box; their share is reported.
  margin   m = 0.25 x s on every side, s = median shoulder width (points 0 and 3) over frames with both shoulders valid.
  square   side = max(x_hi - x_lo, y_hi - y_lo) + 2m, rounded up to an even number of pixels, centred on the centre of
           the margined box (top-left corner rounded to the nearest pixel). Per axis: if side <= the frame size along
           that axis, the square is shifted to lie inside the frame; otherwise it covers the whole frame along that
           axis and only the excess (side - frame size) is padded black, placed as close to the box's centre as
           possible.
  fallback a clip with both shoulders valid in fewer than 10% of its frames gets the corpus-median box (centre and
           side relative to the frame), counted and reported.
  (--extent-pct none --margin 0.5 reproduces the first, rejected union rule; sensitivity only.)
Rendering: ffmpeg pad (if needed) + crop to the square + scale 256x256 lanczos, libx264 veryfast crf 18 g 16 yuv420p,
fps kept, audio dropped (the encoder recipe of scripts/resize_clips.py).

Render (mode `render`, record in results/journal/<date>_cr_render/): recomputes every box, refuses unless they are
byte-identical to the registered record's boxes.tsv (results/journal/20261203_cr_crop_checks_final), then renders all
26,051 clips into data/how2sign/How2Sign/sentence_level/train/rgb_front_crop256/ (pretrain_continue.py --corpus
how2sign_crop) and checks each one (256x256, frame count within 2 of the raw clip, same fps). Never overwrites.

Checks (mode `checks`, written to results/journal/<date>_cr_crop_checks/):
  (1) share of valid hand keypoints (all frames, all clips) outside the box, in total and among those inside the
      video frame (OpenPose also places points beyond the frame border, which no crop of the frame can contain);
  (2) clips whose square exceeds the frame (padded) and how much is padded;
  (3) fallback clips;
  (4) mask-unit overlap: for the first 2,000 draws of the seed-0 training stream (ClipDataset order, as
      results/journal/20261130_h2s_mask_unit_overlap.md), the share of the 392 Hiera mask units (8 slots x 7x7 cells
      of 32 px) that overlap the per-slot bounding box of the box's point set, on the uncropped (456x256) and on the
      cropped (256x256) clips; pre-launch threshold 0.70 (cropped mean);
  (5) share of valid hand keypoints of the window frames that RandomResizedCrop (scale 0.5-1, ratio 3/4-4/3; the
      training recipe, unchanged) cuts out of the training crop, uncropped vs cropped (descriptive);
  (6) 20 random clips rendered with the real ffmpeg pipeline into the record folder and shown as contact sheets
      (8 frames each, keypoints drawn), plus a check that each rendered clip is 256x256 with the source frame count.
"""
import argparse, csv, datetime, json, math, os, subprocess, sys, time
from multiprocessing import Pool

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import pretrain_continue as pc  # noqa: E402  frame_indices, random_resized_crop_box, BudgetSampler, lists
from resize_clips import FFMPEG_ENV  # noqa: E402

H2S = os.path.join(REPO, "data/how2sign/How2Sign/sentence_level/train")
RAW = os.path.join(H2S, "rgb_front/raw_videos")
OUT_SIZE, CONF, MARGIN, MIN_SHOULDER_FRAC = 256, 0.5, 0.25, 0.10
EXTENT_PCT = (2.0, 98.0)   # registered rule; None = union (min, max), sensitivity only
BOX_POINTS = np.r_[0:6, 8:19, 19:61]
HANDS = np.r_[19:61]
N_WIN, SIZE, CELL, NCELL, NSLOT = 2000, 224, 32, 7, 8


def video_meta(path):
    import cv2
    cv2.setNumThreads(1)
    c = cv2.VideoCapture(path)
    m = dict(n=int(c.get(cv2.CAP_PROP_FRAME_COUNT)), fps=float(c.get(cv2.CAP_PROP_FPS)),
             w=int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), h=int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    c.release()
    return m


def signer_box(kp, W, H, fallback=None):
    """kp (frames, 61, 3) in raw pixels -> dict(x0, y0, side, pad (l, t, r, b), fallback, shoulder_frac, extent)."""
    sh_ok = (kp[:, 0, 2] >= CONF) & (kp[:, 3, 2] >= CONF)
    frac = float(sh_ok.mean()) if len(kp) else 0.0
    if frac < MIN_SHOULDER_FRAC:
        if fallback is None:
            return dict(fallback=True, shoulder_frac=frac)
        cx, cy, side = fallback[0] * W, fallback[1] * H, fallback[2] * H
        used_fb = True
    else:
        pts = kp[:, BOX_POINTS]
        v = pts[..., 2] >= CONF
        xs, ys = pts[..., 0][v], pts[..., 1][v]
        s = float(np.median(np.linalg.norm(kp[sh_ok, 0, :2] - kp[sh_ok, 3, :2], axis=1)))
        m = MARGIN * s
        if EXTENT_PCT is None:
            x_lo, x_hi, y_lo, y_hi = xs.min() - m, xs.max() + m, ys.min() - m, ys.max() + m
        else:
            (x_lo, x_hi), (y_lo, y_hi) = np.percentile(xs, EXTENT_PCT), np.percentile(ys, EXTENT_PCT)
            x_lo, x_hi, y_lo, y_hi = x_lo - m, x_hi + m, y_lo - m, y_hi + m
        cx, cy, side = (x_lo + x_hi) / 2, (y_lo + y_hi) / 2, max(x_hi - x_lo, y_hi - y_lo)
        used_fb = False
    side = int(math.ceil(side / 2.0) * 2)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    # along each axis: if the side fits, shift the square inside the frame; if it does not, the square covers the
    # whole frame along that axis and only the excess (side - frame size) is padded, placed as close to the box's
    # centre as possible (fixed 2026-12-02: the first version kept the box-centred position, which cut frame rows on
    # one side while padding more than the excess on the other; record 20261202_cr_crop_checks)
    x0 = min(max(x0, 0), W - side) if side <= W else min(max(x0, W - side), 0)
    y0 = min(max(y0, 0), H - side) if side <= H else min(max(y0, H - side), 0)
    pad = (max(0, -x0), max(0, -y0), max(0, x0 + side - W), max(0, y0 + side - H))
    return dict(x0=x0, y0=y0, side=side, pad=pad, fallback=used_fb, shoulder_frac=frac,
                rel=((x0 + side / 2) / W, (y0 + side / 2) / H, side / H))


def clip_record(name):
    stem = os.path.splitext(name)[0]
    kp = np.load(os.path.join(REPO, "data/how2sign_kp61", stem + ".npy"))
    raw = video_meta(os.path.join(RAW, name))
    return name, raw, kp


def first_pass(name):
    name, raw, kp = clip_record(name)
    b = signer_box(kp, raw["w"], raw["h"])
    return name, raw, b


def hands_outside(kp, b, W, H):
    """-> (valid hand keypoints, outside the box, outside the box but inside the video frame)."""
    h = kp[:, HANDS]
    v = h[..., 2] >= CONF
    x, y = h[..., 0][v], h[..., 1][v]
    out = (x < b["x0"]) | (x > b["x0"] + b["side"]) | (y < b["y0"]) | (y > b["y0"] + b["side"])
    inframe = (x >= 0) & (x <= W) & (y >= 0) & (y <= H)
    return int(v.sum()), int(out.sum()), int((out & inframe).sum())


def ffmpeg_render(src, dst, b):
    l, t, r, bt = b["pad"]
    vf = (f"pad=iw+{l + r}:ih+{t + bt}:{l}:{t}:black," if any(b["pad"]) else "") + \
         f"crop={b['side']}:{b['side']}:{b['x0'] + l}:{b['y0'] + t},scale={OUT_SIZE}:{OUT_SIZE}:flags=lanczos"
    tmp = dst + ".tmp.mp4"
    r_ = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-filter_threads", "1", "-threads", "1", "-i", src,
                         "-an", "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-g", "16",
                         "-pix_fmt", "yuv420p", "-threads", "1", tmp], capture_output=True, text=True, env=FFMPEG_ENV)
    if r_.returncode != 0:
        raise RuntimeError(f"ffmpeg failed on {src}: {r_.stderr[-300:]}")
    os.rename(tmp, dst)
    return vf


def to_crop_px(xy, b, scale_to):
    """raw pixel coords -> coords in the rendered square (scale_to x scale_to)."""
    return (xy - np.array([b["x0"], b["y0"]])) * (scale_to / b["side"])


def window_stats(args):
    """One training draw: overlap share and RRC hand-cut share, uncropped and cropped."""
    name, draw, raw, res, b, kp = args
    out = {}
    for mode in ("uncropped", "cropped"):
        rng = np.random.default_rng([0, draw])
        idx = pc.frame_indices(res["n"], res["fps"], rng)
        if mode == "uncropped":
            h, w = res["h"], res["w"]
            sx, sy = w / raw["w"], h / raw["h"]
            conv = lambda p: np.stack([(p[..., 0] + 0.5) * sx, (p[..., 1] + 0.5) * sy], -1)
        else:
            h = w = OUT_SIZE
            conv = lambda p: to_crop_px(np.stack([p[..., 0] + 0.5, p[..., 1] + 0.5], -1), b, OUT_SIZE)
        y, x, ch, cw = pc.random_resized_crop_box(h, w, rng)
        pts = kp[np.minimum(idx, len(kp) - 1)][:, BOX_POINTS]               # 16, P, 3
        v = pts[..., 2] >= CONF
        q = conv(pts)                                                        # 16, P, 2 in clip pixels
        inside_img = (q[..., 0] >= 0) & (q[..., 0] <= w) & (q[..., 1] >= 0) & (q[..., 1] <= h)
        c = np.stack([(q[..., 0] - x) * SIZE / cw, (q[..., 1] - y) * SIZE / ch], -1)
        units = 0
        for s in range(NSLOT):
            vv = v[2 * s:2 * s + 2] & inside_img[2 * s:2 * s + 2]
            if not vv.any():
                continue
            cs = c[2 * s:2 * s + 2][vv]
            if cs[:, 0].max() < 0 or cs[:, 0].min() > SIZE or cs[:, 1].max() < 0 or cs[:, 1].min() > SIZE:
                continue                                                     # box entirely outside the crop
            x0, x1 = np.clip(cs[:, 0].min(), 0, SIZE), np.clip(cs[:, 0].max(), 0, SIZE)
            y0, y1 = np.clip(cs[:, 1].min(), 0, SIZE), np.clip(cs[:, 1].max(), 0, SIZE)
            ci = [k for k in range(NCELL) if k * CELL < max(x1, x0 + 1e-6) and (k + 1) * CELL > x0]
            ri = [k for k in range(NCELL) if k * CELL < max(y1, y0 + 1e-6) and (k + 1) * CELL > y0]
            units += len(ci) * len(ri)
        hv = v[:, len(np.r_[0:6, 8:19]):] & inside_img[:, len(np.r_[0:6, 8:19]):]  # hand points present in the clip
        hc = c[:, len(np.r_[0:6, 8:19]):]
        cut = hv & ((hc[..., 0] < 0) | (hc[..., 0] > SIZE) | (hc[..., 1] < 0) | (hc[..., 1] > SIZE))
        out[mode] = dict(share=units / (NSLOT * NCELL * NCELL), hands=int(hv.sum()), hands_cut=int(cut.sum()))
    return name, draw, out


def contact_sheet(mp4, kp, b, png):
    import cv2
    cv2.setNumThreads(1)
    c = cv2.VideoCapture(mp4)
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in range(n):
        ok, f = c.read()
        if not ok:
            break
        frames.append(f)
    c.release()
    pick = np.linspace(0, len(frames) - 1, 8).astype(int)
    tiles = []
    for i in pick:
        f = frames[i].copy()
        p = kp[min(i, len(kp) - 1)]
        for j in range(61):
            if p[j, 2] >= CONF and j not in (6, 7):
                u, w_ = to_crop_px(p[j, :2] + 0.5, b, OUT_SIZE)
                cv2.circle(f, (int(u), int(w_)), 2, (0, 255, 0) if j >= 19 else (0, 0, 255), -1)
        cv2.putText(f, f"frame {i}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        tiles.append(f)
    sheet = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    cv2.imwrite(png, sheet)
    return len(frames)


def all_boxes(names, procs):
    """Boxes of every clip (registered rule; corpus-median fallback) -> ({name: (raw meta, box)}, median box)."""
    with Pool(procs) as pool:
        first = pool.map(first_pass, names, chunksize=64)
    ok = [b for _, _, b in first if not b["fallback"]]
    med = tuple(float(np.median([b["rel"][k] for b in ok])) for k in range(3))
    boxes = {}
    for name, raw, b in first:
        if b["fallback"]:
            kp = np.load(os.path.join(REPO, "data/how2sign_kp61", os.path.splitext(name)[0] + ".npy"))
            b = signer_box(kp, raw["w"], raw["h"], fallback=med)
        boxes[name] = (raw, b)
    return boxes, med


BOXES_HEADER = "name\traw_w\traw_h\tx0\ty0\tside\tpad_l\tpad_t\tpad_r\tpad_b\tfallback\tshoulder_frac\n"


def box_line(name, raw, b):
    return (f"{name}\t{raw['w']}\t{raw['h']}\t{b['x0']}\t{b['y0']}\t{b['side']}\t" + "\t".join(map(str, b["pad"]))
            + f"\t{int(b['fallback'])}\t{b['shoulder_frac']:.4f}\n")


def checks(out_dir, procs, n_win=N_WIN, n_sheets=20):
    os.makedirs(out_dir)                                                  # fails if it exists: never overwrite
    t_start = time.time()
    files = pc.corpus_files("how2sign")
    names = [os.path.basename(f) for f in files]
    boxes, med = all_boxes(names, procs)
    with open(os.path.join(out_dir, "boxes.tsv"), "x") as f:
        f.write(BOXES_HEADER)
        for name, (raw, b) in boxes.items():
            f.write(box_line(name, raw, b))
    # (1)-(3)
    tot_h = out_h = out_in = 0
    for name, (raw, b) in boxes.items():
        kp = np.load(os.path.join(REPO, "data/how2sign_kp61", os.path.splitext(name)[0] + ".npy"))
        a, o, oi = hands_outside(kp, b, raw["w"], raw["h"])
        tot_h += a; out_h += o; out_in += oi
    padded = [(n, b) for n, (r, b) in boxes.items() if any(b["pad"])]
    pad_frac = [max(b["pad"]) / b["side"] for _, b in padded]
    sides = np.array([b["side"] / r["h"] for r, b in boxes.values()])
    sizes = {}
    for r, _ in boxes.values():
        sizes[f"{r['w']}x{r['h']}"] = sizes.get(f"{r['w']}x{r['h']}", 0) + 1
    # (4)-(5): first N_WIN draws of the seed-0 ClipDataset stream
    sampler = pc.BudgetSampler(len(files), n_win, 0)
    jobs = []
    for i, draw in sampler:
        name = names[i]
        raw, b = boxes[name]
        res = video_meta(files[i])
        kp = np.load(os.path.join(REPO, "data/how2sign_kp61", os.path.splitext(name)[0] + ".npy"))
        jobs.append((name, draw, raw, res, b, kp))
    with Pool(procs) as pool:
        win = pool.map(window_stats, jobs, chunksize=16)
    agg = {}
    for mode in ("uncropped", "cropped"):
        sh = np.array([o[mode]["share"] for _, _, o in win])
        hands = sum(o[mode]["hands"] for _, _, o in win)
        cut = sum(o[mode]["hands_cut"] for _, _, o in win)
        agg[mode] = dict(mean=float(sh.mean()), median=float(np.median(sh)), p10=float(np.percentile(sh, 10)),
                         p90=float(np.percentile(sh, 90)), hands=hands, hands_cut=cut,
                         hands_cut_share=cut / max(hands, 1))
    # (6) 20 random clips through the real renderer, contact sheets
    rs = np.random.default_rng(20261202)
    pick = sorted(rs.choice(len(names), n_sheets, replace=False).tolist())
    sheets = os.path.join(out_dir, "contact_sheets")
    os.makedirs(sheets)
    rendered = []
    for k in pick:
        name = names[k]
        raw, b = boxes[name]
        dst = os.path.join(sheets, name)
        vf = ffmpeg_render(os.path.join(RAW, name), dst, b)
        m = video_meta(dst)
        kp = np.load(os.path.join(REPO, "data/how2sign_kp61", os.path.splitext(name)[0] + ".npy"))
        nf = contact_sheet(dst, kp, b, os.path.join(sheets, os.path.splitext(name)[0] + ".png"))
        rendered.append(dict(name=name, w=m["w"], h=m["h"], frames=m["n"], decoded=nf, src_frames=raw["n"],
                             frames_ok=abs(m["n"] - raw["n"]) <= 2 and m["w"] == m["h"] == OUT_SIZE,
                             vf=vf, box=[b["x0"], b["y0"], b["side"]], pad=list(b["pad"]), fallback=b["fallback"]))
    rec = dict(
        created=datetime.datetime.now().isoformat(timespec="seconds"),
        commit=subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        clips=len(boxes), raw_sizes=sizes, rule=dict(points="0-5, 8-18, 19-60 (hips excluded)", conf=CONF,
                                                      extent=("union over all frames" if EXTENT_PCT is None else f"percentiles {EXTENT_PCT} per coordinate, pooled over all frames"), margin=f"{MARGIN} x median shoulder width",
                                                      exceed="shift inside; if side > frame dimension: pad black",
                                                      fallback=f"both shoulders valid in < {MIN_SHOULDER_FRAC:.0%} of frames -> corpus-median box",
                                                      corpus_median_box_rel=med),
        check1_hand_keypoints=dict(valid=tot_h, outside_box=out_h, share=out_h / max(tot_h, 1), outside_box_inside_frame=out_in,
                                   share_inside_frame=out_in / max(tot_h, 1)),
        check2_padded=dict(clips=len(padded), share=len(padded) / len(boxes),
                           max_pad_fraction_of_side=float(max(pad_frac)) if pad_frac else 0.0,
                           median_pad_fraction_of_side=float(np.median(pad_frac)) if pad_frac else 0.0),
        side_over_frame_height=dict(median=float(np.median(sides)), p10=float(np.percentile(sides, 10)),
                                    p90=float(np.percentile(sides, 90)), max=float(sides.max())),
        check3_fallback=dict(clips=sum(b["fallback"] for _, b in boxes.values())),
        check4_mask_unit_overlap={m: {k: agg[m][k] for k in ("mean", "median", "p10", "p90")} for m in agg},
        check4_threshold=0.70, check4_pass=agg["cropped"]["mean"] >= 0.70,
        check5_rrc_hands_cut={m: {k: agg[m][k] for k in ("hands", "hands_cut", "hands_cut_share")} for m in agg},
        check6_rendered=rendered, windows=n_win, runtime_s=round(time.time() - t_start, 1))
    with open(os.path.join(out_dir, "checks.json"), "x") as f:
        json.dump(rec, f, indent=2)
    return rec


REGISTERED_BOXES = os.path.join(REPO, "results/journal/20261203_cr_crop_checks_final/boxes.tsv")
RENDER_MAX_PROCS = 16


def render_one(job):
    """Render one clip unless it already exists (a clip appears only after ffmpeg succeeded: temp name + rename), then
    check it: 256x256, frame count within 2 of the raw clip (as check 6), same fps."""
    name, b, raw, out_root = job
    dst, t = os.path.join(out_root, name), time.time()
    rendered = not os.path.exists(dst)
    if rendered:
        ffmpeg_render(os.path.join(RAW, name), dst, b)
    m = video_meta(dst)
    ok = m["w"] == m["h"] == OUT_SIZE and abs(m["n"] - raw["n"]) <= 2 and abs(m["fps"] - raw["fps"]) < 0.01
    return dict(name=name, rendered=rendered, frames=m["n"], src_frames=raw["n"], fps=m["fps"], src_fps=raw["fps"],
                ok=ok, seconds=round(time.time() - t, 2))


def render(record_dir, out_root, procs, limit=None):
    """Mode `render`: the Sign-Pix-C corpus. Recomputes every box with the registered rule and refuses unless the boxes
    are byte-identical to the registered check record's boxes.tsv; then renders each clip of the How2Sign list (same
    names as Sign-Pix-M's clips) into out_root with ffmpeg_render. Never overwrites: existing clips are only checked."""
    os.makedirs(record_dir)                                               # fails if it exists: never overwrite
    t_start = time.time()
    names = [os.path.basename(f) for f in pc.corpus_files("how2sign")]
    boxes, med = all_boxes(names, procs)
    mine = BOXES_HEADER + "".join(box_line(n, *boxes[n]) for n in names)
    reg = open(REGISTERED_BOXES).read()
    if mine != reg:
        raise RuntimeError(f"recomputed boxes differ from the registered {REGISTERED_BOXES}; nothing rendered")
    os.makedirs(out_root, exist_ok=True)
    stale = sorted(f for f in os.listdir(out_root) if ".tmp." in f)
    if stale:
        raise RuntimeError(f"{len(stale)} temp files from an interrupted render in {out_root} (e.g. {stale[:2]}); a human decides")
    todo = names if limit is None else names[:limit]
    rows = []
    with Pool(procs) as pool, open(os.path.join(record_dir, "clips.tsv"), "x") as f:
        f.write("name\trendered\tframes\tsrc_frames\tfps\tsrc_fps\tok\tseconds\n")
        for r in pool.imap_unordered(render_one, [(n, boxes[n][1], boxes[n][0], out_root) for n in todo], chunksize=2):
            rows.append(r)
            f.write("\t".join(str(r[k]) for k in ("name", "rendered", "frames", "src_frames", "fps", "src_fps", "ok", "seconds")) + "\n")
            f.flush()
    sha = lambda path: __import__("hashlib").sha256(open(path, "rb").read()).hexdigest()
    git = lambda *a: subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True).stdout.strip()
    new = [r for r in rows if r["rendered"]]
    rec = dict(created=datetime.datetime.now().isoformat(timespec="seconds"), commit=git("rev-parse", "HEAD"),
               dirty=bool(git("status", "--porcelain", "--untracked-files=no")), script_sha256=sha(os.path.abspath(__file__)),
               registered_boxes=os.path.relpath(REGISTERED_BOXES, REPO), registered_boxes_sha256=sha(REGISTERED_BOXES),
               boxes_identical_to_registered=True, corpus_median_box_rel=med, out_root=os.path.relpath(out_root, REPO),
               clips_requested=len(todo), rendered_now=len(new), already_present=len(rows) - len(new),
               ok=sum(r["ok"] for r in rows), not_ok=[r["name"] for r in rows if not r["ok"]],
               complete=(limit is None and len(rows) == len(names) and all(r["ok"] for r in rows)),
               procs=procs, runtime_s=round(time.time() - t_start, 1),
               mean_s_per_rendered_clip=round(sum(r["seconds"] for r in new) / max(len(new), 1), 2))
    with open(os.path.join(record_dir, "render.json"), "x") as f:
        json.dump(rec, f, indent=2)
    return rec


def main():
    global MARGIN
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["checks", "render"])
    ap.add_argument("--out-dir", required=True, help="record folder (new)")
    ap.add_argument("--clip-root", default=pc.HOW2SIGN_CROP256, help="render: where the cropped clips go")
    ap.add_argument("--limit", type=int, default=None, help="render: only the first N clips of the list (timing)")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--windows", type=int, default=N_WIN)
    ap.add_argument("--sheets", type=int, default=20)
    ap.add_argument("--margin", type=float, default=MARGIN, help="sensitivity only; the registered rule is 0.25")
    ap.add_argument("--extent-pct", nargs="+", default=["2", "98"], help="registered: 2 98; 'none' = union (sensitivity)")
    a = ap.parse_args()
    if a.mode == "render":
        if a.procs > RENDER_MAX_PROCS:
            sys.exit(f"render: at most {RENDER_MAX_PROCS} processes")
        if (a.margin, a.extent_pct) != (0.25, ["2", "98"]):
            sys.exit("render uses the registered rule only (no --margin / --extent-pct)")
        rec = render(a.out_dir, a.clip_root, a.procs, a.limit)
        print(json.dumps({k: v for k, v in rec.items() if k != "not_ok"}, indent=1), "\nnot ok:", rec["not_ok"][:20])
        sys.exit(0 if rec["ok"] == rec["clips_requested"] else 1)
    if a.procs > 6:
        sys.exit("at most 6 processes (B2 shares this host)")
    MARGIN = a.margin
    global EXTENT_PCT
    if a.extent_pct != ["none"] and len(a.extent_pct) != 2:
        sys.exit("--extent-pct takes exactly two values (lo hi) or 'none'")
    EXTENT_PCT = None if a.extent_pct == ["none"] else tuple(float(v) for v in a.extent_pct)
    rec = checks(a.out_dir, a.procs, a.windows, a.sheets)
    print(json.dumps({k: v for k, v in rec.items() if k != "check6_rendered"}, indent=1))
    print("rendered:", sum(r["frames_ok"] for r in rec["check6_rendered"]), "/", len(rec["check6_rendered"]), "ok")


if __name__ == "__main__":
    main()
