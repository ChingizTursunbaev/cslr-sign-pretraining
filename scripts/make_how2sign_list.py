#!/usr/bin/env python3
"""P-B corpus list: How2Sign train clips usable for one MAE window (Part C, Phase 1).

Frame sampling for both arms is time-based and matches the K400-MAE checkpoint's pretraining:
16 frames, one every 4/30 s, so one window spans 16 * 4/30 = 64/30 s (about 2.133 s). Clips
shorter than that are EXCLUDED (no padding, no looping). Duration = frames / fps of the file
(measured with OpenCV, not the CSV timestamps).

Input: data/how2sign/How2Sign/sentence_level/train/rgb_front/raw_videos/*.mp4 (official release
layout) and the official re-aligned train CSV (for the clip <-> sentence check).
Output (refuses to overwrite): a TSV with '#' header lines (totals, exclusions) and one row per
USABLE clip:  name  frames  fps  duration_s
Default dry run; --apply writes the list.
"""
import argparse, csv, glob, os, sys
from concurrent.futures import ProcessPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN = os.path.join(REPO, "data/how2sign/How2Sign/sentence_level/train")
WINDOW_S = 16 * 4 / 30          # 2.1333 s: one MAE window at the checkpoint's sampling


def probe(path):
    import cv2
    cv2.setNumThreads(1)
    c = cv2.VideoCapture(path)
    n, fps = (int(c.get(cv2.CAP_PROP_FRAME_COUNT)), float(c.get(cv2.CAP_PROP_FPS))) if c.isOpened() else (0, 0.0)
    c.release()
    return os.path.basename(path), n, fps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--out", default="data/subsets/how2sign_pB_train_usable.tsv")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    out = os.path.join(REPO, a.out)
    if a.apply and os.path.exists(out):
        sys.exit(f"ERROR: {a.out} exists; lists are never regenerated")
    files = sorted(glob.glob(os.path.join(TRAIN, "rgb_front/raw_videos/*.mp4")))
    rows = list(csv.DictReader(open(os.path.join(TRAIN, "text/en/raw_text/re_aligned/how2sign_realigned_train.csv"),
                                    encoding="utf-8"), delimiter="\t"))
    csv_names = {r["SENTENCE_NAME"] for r in rows}
    with ProcessPoolExecutor(a.procs) as ex:
        probed = list(ex.map(probe, files, chunksize=64))
    bad = [p for p in probed if p[1] <= 0 or p[2] <= 0]
    ok = [(nm, n, fps, n / fps) for nm, n, fps in probed if n > 0 and fps > 0]
    usable = [r for r in ok if r[3] >= WINDOW_S]
    short = [r for r in ok if r[3] < WINDOW_S]
    not_in_csv = [r for r in ok if r[0][:-4] not in csv_names]
    h = lambda rs: sum(r[3] for r in rs) / 3600
    lines = [f"clips on disk: {len(files)} (CSV sentences {len(rows)}); unreadable: {len(bad)}; not in CSV: {len(not_in_csv)}",
             f"measured duration, all readable clips: {len(ok)} clips, {h(ok):.3f} h",
             f"EXCLUDED, shorter than one window ({WINDOW_S:.4f} s = 16 x 4/30 s): {len(short)} clips, {h(short):.3f} h",
             f"USABLE: {len(usable)} clips, {h(usable):.3f} h ({sum(r[3] for r in usable):.2f} s)"]
    print("\n".join(lines))
    if bad or not_in_csv:
        sys.exit("ERROR: unreadable clips or clips not in the CSV; nothing written")
    if not a.apply:
        print("(dry run - re-run with --apply to write the list)")
        return
    with open(out, "x", newline="") as f:
        f.write("# P-B How2Sign train corpus (usable clips), written by scripts/make_how2sign_list.py\n"
                f"# source: {os.path.relpath(TRAIN, REPO)}/rgb_front/raw_videos (official release, 31,047 clips)\n")
        for l in lines:
            f.write(f"# {l}\n")
        w = csv.writer(f, delimiter="\t")
        w.writerow(["name", "frames", "fps", "duration_s"])
        for nm, n, fps, d in usable:
            w.writerow([nm, n, f"{fps:.4f}", f"{d:.3f}"])
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
