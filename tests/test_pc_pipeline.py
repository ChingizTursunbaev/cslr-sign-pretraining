"""Unit tests for the P-C pipeline (docs/PC_spec.md): the shared P-A walk with a filter, the screening statistics, the
loader frame-requirement analysis, the selection rule, and P-D's pair loader on a hand-visible-Kinetics-style keypoint root.
CPU only; writes only to a temporary directory.

Run:  CUDA_VISIBLE_DEVICES= nice -n 10 python -m unittest tests/test_pc_pipeline.py -v
"""
import importlib.util, os, sys, tempfile, unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import make_kinetics_subset as mk  # noqa: E402
import pc_screen_kinetics as ps  # noqa: E402
import pc_timing_pilot as tp  # noqa: E402
spec = importlib.util.spec_from_file_location("pcont", os.path.join(REPO, "scripts", "pretrain_continue.py"))
pcont = importlib.util.module_from_spec(spec); spec.loader.exec_module(pcont)


def row(i, label="x"):
    return (f"c{i:03d}.mp4", {"label": label, "youtube_id": f"y{i}", "time_start": "0", "time_end": "10"})


class TestWalk(unittest.TestCase):
    def test_filter_skips_rejected_and_stops_at_target(self):
        rows = [row(i) for i in range(50)]
        seen = []

        def accept(name, r):
            seen.append(name)
            return int(name[1:4]) % 2 == 0                 # even clips pass
        measure = lambda b: [(n, 100, 10.0) for n, _ in b]  # 10 s each
        chosen, unread, short, rej, total = mk.take_until(rows, 0, 55.0, measure, 64 / 30, accept)
        self.assertEqual(len(chosen), 6)                   # 6 x 10 s >= 55 s
        self.assertTrue(all(int(os.path.basename(c[0])[1:4]) % 2 == 0 for c in chosen))
        order = [rows[i][0] for i in np.random.default_rng(0).permutation(50)]
        self.assertEqual(seen, order[:len(seen)])          # walk order, nothing visited past the stop point
        self.assertEqual(seen[-1], os.path.basename(chosen[-1][0]))
        self.assertEqual(len(rej) + len(chosen), len(seen))

    def test_unfiltered_walk_unchanged(self):
        """accept=None keeps the batched P-A path (verified to reproduce the P-A list exactly, docs/PC_spec.md)."""
        rows = [row(i) for i in range(30)]
        calls = []

        def measure(b):
            calls.append(len(b)); return [(n, 100, 10.0) for n, _ in b]
        chosen, *_ = mk.take_until(rows, 0, 35.0, measure, 0.0, None, batch=8)
        self.assertEqual(calls[0], 8)
        self.assertEqual([os.path.basename(c[0]) for c in chosen],
                         [rows[i][0] for i in np.random.default_rng(0).permutation(30)[:4]])


class TestScreening(unittest.TestCase):
    def test_frame_stats_and_rule(self):
        kp = np.zeros((4, 61, 3), np.float32)
        kp[:, [0, 3], 2] = 0.9                             # shoulders valid in all frames
        kp[0, 19:30, 2] = 0.6                              # frame 0: right hand 11/21 -> valid
        kp[1, 40:50, 2] = 0.6                              # frame 1: left hand 10/21 -> not valid
        kp[2, 40:51, 2] = 0.6; kp[2, 3, 2] = 0.4           # frame 2: left hand valid but a shoulder missing
        sh, rh, lh = ps.frame_stats(kp)
        self.assertEqual(sh.tolist(), [True, True, False, True])
        self.assertEqual(rh.tolist(), [True, False, False, False])
        self.assertEqual(lh.tolist(), [False, False, True, False])
        self.assertEqual((sh & (rh | lh)).mean(), 0.25)

    def test_pool_excludes_sign_language(self):
        self.assertNotIn(mk.EXCLUDE, ps.POOL_CLASSES)


class TestFrameRequirements(unittest.TestCase):
    def test_reachable_matches_sampling(self):
        rng = np.random.default_rng(0)
        for n, fps in ((300, 30.0), (250, 25.0), (68, 30.0), (240, 23.976)):
            got = tp.reachable(n, fps)
            seen = set()
            for _ in range(4000):
                seen.update(pcont.frame_indices(n, fps, rng))
            self.assertTrue(seen <= got, (n, fps))
            self.assertGreater(len(seen) / len(got), 0.97)  # sampling covers the analytic set
        self.assertEqual(tp.reachable(300, 30.0), set(range(297)))   # 30 fps: the last 3 frames are never read


class TestPairLoaderKpRoot(unittest.TestCase):
    def test_pair_dataset_reads_given_kp_root(self):
        import cv2
        with tempfile.TemporaryDirectory() as d:
            vid = os.path.join(d, "clip.mp4")
            vw = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
            for k in range(90):
                vw.write(np.full((240, 320, 3), k, np.uint8))
            vw.release()
            kp = np.zeros((90, 61, 3), np.float32)
            kp[:, :, 2] = 0.9
            kp[:, 0, :2] = (100, 100); kp[:, 3, :2] = (200, 100)            # shoulders
            kp[:, 19:, :2] = np.random.default_rng(0).uniform(50, 250, (90, 42, 2))
            os.makedirs(os.path.join(d, "kp"))
            np.save(os.path.join(d, "kp", "clip.npy"), kp)
            ds = pcont.PairClipDataset([vid], seed=0, kp_root=os.path.join(d, "kp"))
            x, t, m = ds[(0, 0)]
            self.assertEqual(tuple(x.shape), (2, 3, 16, 224, 224))
            self.assertTrue(m["rh_kpt"].all() and m["body_kpt"].any())


class TestPhase2(unittest.TestCase):
    def test_section9_configs_differ_from_pD_only_in_cache_and_work_dir(self):
        for arm in ("pC", "pDprime"):
            for ds in ("csl", "phoenix"):
                for h in range(3):
                    ref = open(os.path.join(REPO, f"configs/journal/partC_pD_3M_frozen_{ds}_s{h}.yaml")).read().splitlines()
                    new = open(os.path.join(REPO, f"configs/journal/partC_{arm}_1M_frozen_{ds}_s{h}.yaml")).read().splitlines()
                    diff = [(x, y) for x, y in zip(ref, new) if x != y]
                    self.assertEqual(len(ref), len(new))
                    self.assertEqual([y.split(":")[0].strip() for _, y in diff], ["work_dir", "feature_root"])
                    self.assertTrue(all(x.replace("partC_pD_3M_", f"partC_{arm}_1M_") == y for x, y in diff))

    def test_phase2_chain_order(self):
        import subprocess
        def order(mode):
            out = subprocess.run(["bash", os.path.join(REPO, "scripts/pc_phase2_chain.sh"), "20261112", mode],
                                 env={**os.environ, "PC_DRY": "1"}, capture_output=True, text=True, check=True).stdout
            return [l.split("DRY pc_run.sh 20261112 ")[1] for l in out.splitlines() if "DRY pc_run.sh" in l], out
        hold, out = order("hold")
        self.assertNotIn("pretrain", " ".join(hold))                     # pretraining starts only in the lane
        self.assertIn("start pDprime seed 0", out)
        self.assertNotIn("seed 1", out)
        self.assertEqual(hold[:4], ["features pBprime 0", "heads pBprime 0", "paperprobe pBprime 0", "probes pBprime 0 1 3"])
        self.assertLess(hold.index("heads1M pC 0"), hold.index("features pC 0"))
        run, out = order("run")
        self.assertIn("start pC seed 1", out)
        self.assertEqual(run[-1], "probes pDprime 1 1 2 3")


if __name__ == "__main__":
    unittest.main()
