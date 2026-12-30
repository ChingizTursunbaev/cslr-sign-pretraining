#!/usr/bin/env python3
"""Replace the placeholder /path/to/repo by the absolute path of this checkout in configs, scripts and run records.

Run once after cloning:  python tools/set_root.py           (dry run: lists the files)
                         python tools/set_root.py --apply
Dataset roots keep their own placeholders (/path/to/phoenix-2014, /path/to/PHOENIX-2014-T, /path/to/k400, /path/to/openpose);
set them in configs/machine/lab1.yaml or in the file that names them. The registered texts (prereg/*_OSF.md) are never touched.
"""
import argparse, os, re
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD = "/path/to/" + "repo"
PAT = re.compile(re.escape(OLD) + r"(?![A-Za-z0-9_-])")
ap = argparse.ArgumentParser(); ap.add_argument("--apply", action="store_true"); a = ap.parse_args()
n = 0
for top in ("configs", "scripts", "loop", "corrnet_ext", "tests", "corrnet_patch", "CorrNet", "docs", "results"):
    for d, dirs, files in os.walk(os.path.join(REPO, top)):
        dirs[:] = [x for x in dirs if x != ".git"]
        for f in files:
            p = os.path.join(d, f)
            if os.path.islink(p) or not f.endswith((".yaml", ".py", ".sh", ".json", ".md", ".jsonl", ".patch")): continue
            t = open(p, encoding="utf-8", errors="surrogateescape").read()
            if not PAT.search(t): continue
            n += 1
            if a.apply: open(p, "w", encoding="utf-8", errors="surrogateescape").write(PAT.sub(lambda m: REPO, t))
print(f"{n} files {'updated' if a.apply else 'would be updated (add --apply)'}; root = {REPO}")
