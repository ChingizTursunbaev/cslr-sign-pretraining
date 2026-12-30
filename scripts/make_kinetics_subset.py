#!/usr/bin/env python3
"""P-A corpus: a random Kinetics-400 train subset with the SAME total duration as How2Sign train.

Part C, Phase 1 (EXTENSION_PLAN.md): P-A (Kinetics) and P-B (How2Sign) get the same clip budget AND
the same corpus size. How2Sign train = sum(END_REALIGNED - START_REALIGNED) over the official
re-aligned train CSV (31,165 sentences, 59.3 h).

Method (deterministic):
  1. eligible = K400 train.csv rows whose label is NOT "sign language interpreting" (304 rows
     excluded) and whose file {youtube_id}_{start:06d}_{end:06d}.mp4 exists in the train folder;
     sorted by file name.
  2. order = np.random.default_rng(SEED).permutation(len(eligible))
  3. walk `order`; probe each file (OpenCV: opens, has frames, fps > 0; duration = frames / fps);
     skip unreadable files (listed in the header); stop as soon as the summed duration reaches the
     How2Sign train duration.
Output (refuses to overwrite): a TSV with '#' header lines (provenance, totals) and one row per clip:
    path  label  youtube_id  time_start  time_end  frames  fps  duration_s
Default is a dry run (prints totals); --apply writes the TSV.
"""
import argparse, csv, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

K400 = "/path/to/k400"
H2S_TRAIN_CSV = ("data/how2sign/How2Sign/sentence_level/train/text/en/raw_text/re_aligned/"
                 "how2sign_realigned_train.csv")
EXCLUDE = "sign language interpreting"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def how2sign_seconds():
    rows = list(csv.DictReader(open(os.path.join(REPO, H2S_TRAIN_CSV), encoding="utf-8"), delimiter="\t"))
    return len(rows), sum(float(r["END_REALIGNED"]) - float(r["START_REALIGNED"]) for r in rows)


def probe(path):
    import cv2
    cv2.setNumThreads(1)
    c = cv2.VideoCapture(path)
    if not c.isOpened():
        return path, 0, 0.0
    n, fps = int(c.get(cv2.CAP_PROP_FRAME_COUNT)), float(c.get(cv2.CAP_PROP_FPS))
    ok, _ = c.read()
    c.release()
    if not ok or n <= 0 or fps <= 0:
        return path, 0, 0.0
    return path, n, fps


def k400_eligible(classes=None, split="train"):
    """K400 rows of one split (label != EXCLUDE, file present, optionally label in `classes`) sorted by file name.
    -> (rows [(name, csv row)], n_excluded, n_missing). Shared with scripts/pc_screen_kinetics.py (P-C); the default
    (train, all classes) is the P-A input, unchanged."""
    present = set(os.listdir(f"{K400}/{split}"))
    rows, n_excl, n_missing = [], 0, 0
    with open(f"{K400}/annotations/{split}.csv") as f:
        for r in csv.DictReader(f):
            if r["label"] == EXCLUDE:
                n_excl += 1
                continue
            if classes is not None and r["label"] not in classes:
                continue
            name = f"{r['youtube_id']}_{int(r['time_start']):06d}_{int(r['time_end']):06d}.mp4"
            if name not in present:
                n_missing += 1
                continue
            rows.append((name, r))
    rows.sort(key=lambda x: x[0])
    return rows, n_excl, n_missing


def target_seconds(target_list=None):
    """-> (n_clips, seconds, description) of the duration to match (P-A: the usable How2Sign list)."""
    if target_list:
        tl = list(csv.DictReader((l for l in open(os.path.join(REPO, target_list)) if not l.startswith("#")), delimiter="\t"))
        return len(tl), sum(float(r["duration_s"]) for r in tl), f"{target_list} (measured durations)"
    n, sec = how2sign_seconds()
    return n, sec, "How2Sign train re-aligned CSV"


def take_until(rows, seed, target, measure, min_duration=0.0, accept=None, batch=512):
    """The P-A walk: visit rows in np.random.default_rng(seed).permutation order and take clips until their summed
    duration reaches `target`. measure(list of (name, row)) -> list of (path, frames, fps) (frames 0 = unreadable).
    accept(name, row) -> bool filters clips before measuring (P-C: the hand-visibility rule); None takes all.
    -> (chosen tuples, unreadable names, short names, rejected names, total seconds)."""
    order = np.random.default_rng(seed).permutation(len(rows))
    chosen, unreadable, short, rejected, total, i = [], [], [], [], 0.0, 0
    if accept is not None:                             # P-C: one clip at a time, nothing visited past the stop point
        batch = 1
    while total < target and i < len(order):
        cand = [rows[j] for j in order[i:i + batch]]
        i += batch
        if accept is not None:
            if not accept(*cand[0]):
                rejected.append(cand[0][0])
                continue
        for (name, r), (path, n, fps) in zip(cand, measure(cand)):
            if total >= target:
                break
            if n == 0:
                unreadable.append(name)
                continue
            if n / fps < min_duration:
                short.append(name)
                continue
            chosen.append((path, r["label"], r["youtube_id"], r["time_start"], r["time_end"], n, fps, n / fps))
            total += n / fps
    return chosen, unreadable, short, rejected, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default="data/subsets/kinetics_pA_how2sign-train-duration_seed0.tsv")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--target-list", default=None,
                    help="match the summed duration_s of this TSV (e.g. the usable How2Sign list) instead of the CSV hours")
    ap.add_argument("--min-duration", type=float, default=0.0,
                    help="skip clips shorter than this (s); 64/30 = one MAE window. Skipped names go in the header")
    a = ap.parse_args()
    out = os.path.join(REPO, a.out)
    if a.apply and os.path.exists(out):
        sys.exit(f"ERROR: {a.out} exists; subsets are never regenerated")

    n_h2s, target, target_desc = target_seconds(a.target_list)
    rows, n_excl, n_missing = k400_eligible()
    print(f"How2Sign train: {n_h2s} clips, {target / 3600:.3f} h (target)")
    print(f"K400 train.csv: excluded '{EXCLUDE}': {n_excl}; file missing: {n_missing}; eligible: {len(rows)}")

    with ProcessPoolExecutor(a.procs) as ex:
        chosen, unreadable, short, _, total = take_until(
            rows, a.seed, target, lambda batch: list(ex.map(probe, [f"{K400}/train/{nm}" for nm, _ in batch])),
            a.min_duration)
    if total < target:
        sys.exit("ERROR: ran out of clips before reaching the target duration")
    labels = {c[1] for c in chosen}
    assert EXCLUDE not in labels and len({c[0] for c in chosen}) == len(chosen)
    print(f"chosen: {len(chosen)} clips, {total / 3600:.3f} h (target {target / 3600:.3f} h), "
          f"{len(labels)} classes, unreadable skipped: {len(unreadable)}, shorter than {a.min_duration:.4f} s skipped: {len(short)}")
    if not a.apply:
        print("(dry run - re-run with --apply to write the list)")
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "x", newline="") as f:
        f.write(f"# P-A Kinetics corpus for Part C Phase 1, written by scripts/make_kinetics_subset.py --seed {a.seed}\n"
                f"# source: {K400}/annotations/train.csv + {K400}/train/*.mp4; excluded label '{EXCLUDE}' "
                f"({n_excl} rows); missing files {n_missing}; eligible {len(rows)} (sorted by name)\n"
                f"# order: np.random.default_rng({a.seed}).permutation(eligible); taken until the summed duration "
                f">= {target_desc} ({n_h2s} clips, {target:.2f} s = {target / 3600:.3f} h)\n"
                f"# result: {len(chosen)} clips, {total:.2f} s = {total / 3600:.3f} h, {len(labels)} classes\n"
                f"# unreadable (skipped): {' '.join(unreadable) or 'none'}\n"
                + (f"# shorter than {a.min_duration:.4f} s (skipped): {' '.join(short) or 'none'}\n" if a.min_duration else ""))
        w = csv.writer(f, delimiter="\t")
        w.writerow(["path", "label", "youtube_id", "time_start", "time_end", "frames", "fps", "duration_s"])
        for c in chosen:
            w.writerow([c[0], c[1], c[2], c[3], c[4], c[5], f"{c[6]:.4f}", f"{c[7]:.3f}"])
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
