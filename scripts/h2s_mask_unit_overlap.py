#!/usr/bin/env python3
"""Descriptive (CPU only): share of Hiera-B 16x224 mask units that overlap the How2Sign signer during continued
pretraining (manuscript limitation "many mask units cover static background").

Mask units: Hiera-B 16x224 (patch stride 2x4x4, mask unit 1x8x8 tokens) -> 392 units = 8 temporal slots (2 frames
each: frames 2t, 2t+1 of the 16-frame window) x 7x7 spatial cells of 32x32 px in the 224x224 crop.

Windows: exactly the first N draws of the P-B seed-0 training stream (corpus "how2sign" = all usable How2Sign train
clips, 26,051 clips, 53.7 h): BudgetSampler(len(files), N, seed) gives (clip, draw); rng = default_rng([seed, draw]);
frame_indices(n, fps, rng) then random_resized_crop_box(h, w, rng) on the RESIZED clip (scripts/resize_clips.py,
1280x720 -> 456x256), i.e. the same calls in the same order as ClipDataset / load_clip in scripts/pretrain_continue.py
(imported, not copied). n, fps, w, h are read from each resized clip's container with cv2 (as load_clip does); no
video is decoded. The original size is read from each raw clip's container (1280x720, or 1920x1080 for a few
recording sessions; OpenPose coordinates are in that native size, checked by overlay) and checked.

Keypoints: How2Sign's shipped OpenPose JSON (rgb_front/features/openpose_output/json), video frame i ->
<clip>_<i:012d>_keypoints.json, person = most confident body (same rule as scripts/build_how2sign_kp61.py).
Valid = conf >= 0.5. Point sets:
  primary  "pose25+hands": pose_keypoints_2d (BODY_25, all 25) + hand_left + hand_right (67 points)
  kp61     the P-D target layout (person_to_kp61: upper body + 11 face points + both hands)
  hands    hand_left + hand_right only (lower bound on the signer box; supplementary)
Mapping: edge coordinates u = x + 0.5 (OpenPose pixel-index coords), scaled by resized/original size per axis,
minus the crop origin, times 224 / crop size per axis. Per slot: bbox = union of the valid points of its 2 frames,
clipped to [0, 224]; a cell [32j, 32j+32) x [32i, 32i+32) overlaps if the open intersection is non-empty.
Padded variant: bbox grown by 10% of the shoulder width (BODY_25 points 2 and 5, both valid, crop coords) on each
side; shoulder width = mean over the slot's frames with both shoulders valid, else the median over the window's 16
frames, else no padding (counted).
Slots without any valid point count as zero overlap (and are reported separately).

Outputs (never overwritten; opened with mode "x"): --out-json, --out-md.
Run: CUDA_VISIBLE_DEVICES="" nice -n 19 python scripts/h2s_mask_unit_overlap.py --out-json ... --out-md ...
"""
import argparse, json, os, subprocess, sys, time
from multiprocessing import Pool

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import pretrain_continue as pc  # noqa: E402  frame_indices, random_resized_crop_box, BudgetSampler, corpus lists
import build_how2sign_kp61 as bk  # noqa: E402  person_to_kp61

N_WIN, CONF, SIZE, CELL, NCELL, NSLOT = 2000, 0.5, 224, 32, 7, 8
PAD_FRAC = 0.10
H2S_REL = "data/how2sign/How2Sign/sentence_level/train"
SETS = ("pose25_hands", "kp61", "hands")


def read_people(json_root, stem, i):
    f = os.path.join(json_root, stem, f"{stem}_{i:012d}_keypoints.json")
    if not os.path.exists(f):
        return None
    with open(f) as fh:
        ppl = json.load(fh).get("people") or []
    if not ppl:
        return None
    return max(ppl, key=lambda q: float(np.mean((q.get("pose_keypoints_2d") or [0, 0, 0])[2::3])))


def point_sets(p):
    """-> dict name -> (k, 3) array (x, y, conf) in original pixel coords; shoulders (2, 3) (BODY_25 2, 5)."""
    arr = {k: np.asarray(p.get(v) or [], np.float32).reshape(-1, 3) for k, v in bk.PARTS.items()}
    pose = arr["pose"] if len(arr["pose"]) == 25 else np.zeros((25, 3), np.float32)
    hands = np.concatenate([a if len(a) == 21 else np.zeros((21, 3), np.float32)
                            for a in (arr["hand_left"], arr["hand_right"])])
    return {"pose25_hands": np.concatenate([pose, hands]), "kp61": bk.person_to_kp61(p), "hands": hands}, pose[[2, 5]]


def cells_overlap(box):
    """box (x0, y0, x1, y1) in crop coords -> (7, 7) bool grid [row=y, col=x]."""
    e = np.arange(NCELL) * CELL

    def axis(a0, a1):
        if a1 < 0 or a0 >= SIZE:                     # entirely outside the crop on this axis
            return np.zeros(NCELL, bool)
        if a1 > a0:                                  # interval: open intersection with [e, e + CELL)
            c0, c1 = max(a0, 0.0), min(a1, float(SIZE))
            return (c0 < e + CELL) & (c1 > e)
        return (a0 >= e) & (a0 < e + CELL)           # single coordinate: the one cell containing it

    return axis(box[1], box[3])[:, None] & axis(box[0], box[2])[None, :]


def job(args):
    k, clip_idx, draw, name, seed, data_root = args
    import cv2
    cv2.setNumThreads(1)
    stem = os.path.splitext(name)[0]
    res_path = os.path.join(data_root, H2S_REL, "rgb_front_256", name)
    raw_path = os.path.join(data_root, H2S_REL, "rgb_front/raw_videos", name)
    c = cv2.VideoCapture(res_path)
    n, fps, w, h = int(c.get(cv2.CAP_PROP_FRAME_COUNT)), float(c.get(cv2.CAP_PROP_FPS)), \
        int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))
    c.release()
    c = cv2.VideoCapture(raw_path)
    W, H, n_raw = int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    c.release()
    # the same calls, in the same order, on the same RNG stream as ClipDataset.__getitem__ / load_clip
    rng = np.random.default_rng([seed, draw])
    idx = pc.frame_indices(n, fps, rng)
    y, x, ch, cw = pc.random_resized_crop_box(h, w, rng)
    sx, sy = (w / W) * SIZE / cw, (h / H) * SIZE / ch            # original edge coords -> crop coords
    ox, oy = x * SIZE / cw, y * SIZE / ch

    json_root = os.path.join(data_root, H2S_REL, "rgb_front/features/openpose_output/json")
    pts = {s: [] for s in SETS}                                  # per frame: (m, 2) valid points in crop coords
    sw = []                                                      # per frame: shoulder width (crop coords) or nan
    missing_json = 0
    for i in idx:
        p = read_people(json_root, stem, i)
        if p is None:
            missing_json += 1
            for s in SETS:
                pts[s].append(np.zeros((0, 2)))
            sw.append(np.nan)
            continue
        ps, sh = point_sets(p)
        for s in SETS:
            a = ps[s][ps[s][:, 2] >= CONF]
            pts[s].append(np.stack([(a[:, 0] + 0.5) * sx - ox, (a[:, 1] + 0.5) * sy - oy], 1))
        if (sh[:, 2] >= CONF).all():
            d = np.array([(sh[0, 0] - sh[1, 0]) * sx, (sh[0, 1] - sh[1, 1]) * sy])
            sw.append(float(np.hypot(*d)))
        else:
            sw.append(np.nan)
    sw = np.asarray(sw)
    win_sw = float(np.nanmedian(sw)) if np.isfinite(sw).any() else np.nan

    out = {"k": k, "clip": name, "draw": draw, "n": n, "fps": fps, "w": w, "h": h, "W": W, "H": H, "n_raw": n_raw,
           "idx": idx, "crop_yxhw": [y, x, ch, cw], "missing_json_frames": missing_json, "pad_fallback": 0,
           "pad_none": 0}
    for s in SETS:
        for pad in (False, True):
            if pad and s != "pose25_hands":
                continue
            key = s + ("_pad10" if pad else "")
            units, empty, outside = 0, 0, 0
            for t in range(NSLOT):
                a = np.concatenate([pts[s][2 * t], pts[s][2 * t + 1]])
                if len(a) == 0:
                    empty += 1
                    continue
                box = np.array([a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()])
                if pad:
                    v = sw[2 * t:2 * t + 2]
                    if np.isfinite(v).any():
                        width = float(np.nanmean(v))
                    elif np.isfinite(win_sw):
                        width, out["pad_fallback"] = win_sw, out["pad_fallback"] + 1
                    else:
                        width, out["pad_none"] = 0.0, out["pad_none"] + 1
                    box = box + PAD_FRAC * width * np.array([-1, -1, 1, 1])
                g = cells_overlap(box)
                if not g.any():
                    outside += 1
                units += int(g.sum())
            out[key] = {"units": units, "empty_slots": empty, "outside_slots": outside}
    return out


def summarize(rows, key):
    share = np.array([r[key]["units"] for r in rows]) / (NSLOT * NCELL * NCELL)
    empty = np.array([r[key]["empty_slots"] for r in rows])
    outside = np.array([r[key]["outside_slots"] for r in rows])
    valid = empty == 0
    return {"mean": float(share.mean()), "median": float(np.median(share)),
            "p10": float(np.percentile(share, 10)), "p90": float(np.percentile(share, 90)),
            "mean_units_of_392": float(share.mean() * 392),
            "windows_no_valid_keypoint_any_slot": int((empty == NSLOT).sum()),
            "windows_with_at_least_one_empty_slot": int((empty > 0).sum()),
            "slots_no_valid_keypoint": int(empty.sum()), "slots_total": int(NSLOT * len(rows)),
            "slots_box_outside_crop": int(outside.sum()),
            "mean_over_windows_all_slots_valid": float(share[valid].mean()) if valid.any() else None,
            "n_windows_all_slots_valid": int(valid.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/path/to/repo", help="workspace holding data/how2sign")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--windows", type=int, default=N_WIN)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    a = ap.parse_args()
    if a.procs > 4:
        sys.exit("ERROR: at most 4 processes")
    for p in (a.out_json, a.out_md):
        if os.path.exists(p):
            sys.exit(f"ERROR: {p} exists; results are never overwritten")
    t_start = time.time()
    rows = [l.rstrip("\n").split("\t") for l in open(pc.HOW2SIGN_LIST) if not l.startswith("#")][1:]
    names = [r[0] for r in rows]                                  # same order as corpus_files("how2sign")
    assert len(names) == 26051, len(names)
    draws = list(pc.BudgetSampler(len(names), a.windows, a.seed))
    jobs = [(k, i, d, names[i], a.seed, a.data_root) for k, (i, d) in enumerate(draws)]
    with Pool(a.procs) as pool:
        res = sorted(pool.map(job, jobs, chunksize=25), key=lambda r: r["k"])

    # faithfulness checks (fail loudly instead of approximating)
    bad = [r["clip"] for r in res if (r["W"], r["H"]) not in ((1280, 720), (1920, 1080)) or (r["w"], r["h"]) != (456, 256)
           or r["n"] != r["n_raw"]]
    n1080 = sum((r["W"], r["H"]) == (1920, 1080) for r in res)
    if bad:
        sys.exit(f"ERROR: {len(bad)} clips with unexpected size or frame count, e.g. {bad[:3]}")
    lst = {r[0]: (int(r[1]), float(r[2])) for r in rows}
    n_mismatch = sum(lst[r["clip"]][0] != r["n"] for r in res)
    miss = sum(r["missing_json_frames"] for r in res)

    commit = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", REPO, "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
    cmd = "CUDA_VISIBLE_DEVICES=\"\" nice -n 19 python " + " ".join([os.path.relpath(sys.argv[0], REPO)] + sys.argv[1:])
    summ = {k: summarize(res, k) for k in ("pose25_hands", "pose25_hands_pad10", "kp61", "hands")}
    out = {"what": "share of the 392 Hiera-B 16x224 mask units overlapping the signer keypoint bbox, How2Sign "
                   "pretraining windows (descriptive)",
           "corpus": "how2sign (data/subsets/how2sign_pB_train_usable.tsv, 26,051 clips, 53.707 h)",
           "sampling": f"first {a.windows} draws of the P-B seed-{a.seed} training stream: BudgetSampler, "
                       "default_rng([seed, draw]), frame_indices then random_resized_crop_box (pretrain_continue.py)",
           "windows": len(res), "distinct_clips": len({r["clip"] for r in res}), "conf": CONF, "pad_frac": PAD_FRAC,
           "frame_size_original": {"1280x720": len(res) - n1080, "1920x1080": n1080}, "frame_size_resized": [456, 256],
           "list_vs_container_frame_count_mismatches": n_mismatch, "sampled_frames_missing_json_or_person": miss,
           "sampled_frames_total": 16 * len(res),
           "pad_fallback_slots_window_median": int(sum(r["pad_fallback"] for r in res)),
           "pad_none_slots": int(sum(r["pad_none"] for r in res)),
           "summary": summ, "commit": commit, "worktree_dirty_files": dirty.splitlines(), "command": cmd,
           "runtime_s": round(time.time() - t_start, 1),
           "per_window": [{k: r[k] for k in ("clip", "draw", "idx", "crop_yxhw")} |
                          {s: r[s]["units"] for s in ("pose25_hands", "pose25_hands_pad10", "kp61", "hands")}
                          for r in res]}
    with open(a.out_json, "x") as f:
        json.dump(out, f, indent=1)

    def line(lab, s):
        return (f"| {lab} | {s['mean']:.3f} | {s['median']:.3f} | {s['p10']:.3f} | {s['p90']:.3f} | "
                f"{s['mean_units_of_392']:.1f} | {s['slots_no_valid_keypoint']} / {s['slots_total']} | "
                f"{s['windows_no_valid_keypoint_any_slot']} |")
    P = summ["pose25_hands"]
    md = [f"# How2Sign pretraining windows: share of Hiera mask units overlapping the signer (descriptive)", "",
          f"Commit (worktree HEAD): `{commit}`" + (" (uncommitted: this script and its outputs)" if dirty else ""),
          f"Command: `{cmd}`", f"Runtime: {out['runtime_s']:.0f} s (CPU, {a.procs} processes, nice 19)", "",
          "## Definition", "",
          f"- Windows: the first {len(res)} draws of the P-B seed-{a.seed} training stream on the full usable How2Sign "
          "train corpus (26,051 clips, 53.7 h; `data/subsets/how2sign_pB_train_usable.tsv`): `BudgetSampler`, "
          "`default_rng([seed, draw])`, `frame_indices` (16 frames, one every 4/30 s, window 2.13 s) then "
          "`random_resized_crop_box` (scale 0.5-1, ratio 3/4-4/3, no flip) on the resized clip (456x256), imported from "
          f"`scripts/pretrain_continue.py`; the same calls in the same order as `ClipDataset`/`load_clip`. "
          f"{out['distinct_clips']} distinct clips. No video decoded (container metadata only).",
          "- Mask units: Hiera-B 16x224, 392 = 8 temporal slots (frames 2t, 2t+1) x 7x7 cells of 32x32 px in the 224x224 crop.",
          "- Keypoints: How2Sign's shipped OpenPose JSON for the sampled frames, most confident person, conf >= 0.5. "
          f"Primary set: BODY_25 (all 25 body points) + both hands; mapped from the raw clip's native size (1280x720; 1920x1080 for {n1080} of the {len(res)} windows) -> resized 456x256 -> crop -> 224.",
          "- Per slot: bbox = union of the valid points of the slot's 2 frames, clipped to the crop; a cell counts if it "
          "overlaps the bbox (any overlap). Window share = overlapping cells over 8 slots / 392. Slots with no valid "
          "keypoint count as 0. Statistics over windows.",
          "- Padded: bbox grown by 10% of the shoulder width (BODY_25 points 2, 5) on each side.",
          "- The bbox includes head, shoulders and arms (and, for BODY_25, hips or any other visible body point), so it is "
          "an UPPER bound on the sign-relevant area; the hands-only bbox is a lower-bound reference. It is NOT the "
          "signer's silhouette: hair above the eyes/ears, the torso below the lowest valid keypoint and a forearm/hand "
          "whose hand keypoints are below conf 0.5 lie outside it, so the share of cells touching ANY signer pixel is "
          "somewhat higher (the padded row is a partial correction).", "",
          "## Results", "",
          "| keypoint bbox | mean | median | p10 | p90 | mean units of 392 | slots without valid keypoint | windows without any |",
          "|---|---|---|---|---|---|---|---|",
          line("BODY_25 + hands (primary)", P),
          line("BODY_25 + hands, padded 10% shoulder width", summ["pose25_hands_pad10"]),
          line("kp61 (P-D target layout: upper body, 11 face points, hands)", summ["kp61"]),
          line("hands only (reference)", summ["hands"]), "",
          f"Background share (1 - primary): mean {1 - P['mean']:.3f}, median {1 - P['median']:.3f}; padded: mean "
          f"{1 - summ['pose25_hands_pad10']['mean']:.3f}.", "",
          f"- Slots without any valid keypoint (primary set): {P['slots_no_valid_keypoint']} of {P['slots_total']} "
          f"({P['slots_no_valid_keypoint'] / P['slots_total']:.4f}); windows with at least one such slot: "
          f"{P['windows_with_at_least_one_empty_slot']}; windows with no valid keypoint in any slot: "
          f"{P['windows_no_valid_keypoint_any_slot']}. Mean over the {P['n_windows_all_slots_valid']} windows with every "
          f"slot valid: {P['mean_over_windows_all_slots_valid']:.3f}.",
          f"- Slots whose valid keypoints all fall outside the crop (zero overlap): {P['slots_box_outside_crop']}.",
          f"- Sampled frames without a JSON file or without a person: {miss} of {16 * len(res)}.",
          f"- Padding: {out['pad_fallback_slots_window_median']} slots used the window-median shoulder width "
          f"(no frame of the slot had both shoulders valid); {out['pad_none_slots']} slots had none (no padding).",
          f"- Checks: every sampled raw clip is 1280x720 ({len(res) - n1080}) or 1920x1080 ({n1080}), every resized clip 456x256, raw and resized frame counts equal; "
          f"list frame count vs container frame count mismatches: {n_mismatch}.", ""]
    with open(a.out_md, "x") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
