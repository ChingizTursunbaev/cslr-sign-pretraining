"""Unit tests for scripts/pretrain_continue.py (loss and data loading). CPU only.

Run:  python -m unittest tests/test_pretrain_continue.py -v
"""
import csv, importlib.util, json, os, sys, tempfile, unittest

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("pc", os.path.join(REPO, "scripts", "pretrain_continue.py"))
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)


def write_video(path, n, h=180, w=320, fps=25.0):
    """Synthetic clip: frame k is a uniform gray of value 4*k (k < 64), so sampled indices are readable."""
    import cv2
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for k in range(n):
        vw.write(np.full((h, w, 3), min(4 * k, 255), np.uint8))
    vw.release()


class TestLoss(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = pc.mae_hiera_base_16x224().eval()   # random init is enough for the loss algebra
        cls.x = torch.randn(2, 3, 16, 224, 224)

    def _mask(self):
        # forward_encoder's mask is [B, #MU] (True = visible); forward_loss wants the prediction-
        # resolution mask with True = masked, exactly as MaskedAutoencoderHiera.forward builds it.
        with torch.no_grad():
            latent, mask = self.model.forward_encoder(self.x, 0.9)
            pred, pred_mask = self.model.forward_decoder(latent, mask)
        return pred, ~pred_mask

    def test_perfect_prediction_gives_zero_loss(self):
        pred, masked = self._mask()
        label = self.model.get_pixel_label_3d(self.x, masked)
        perfect = torch.zeros_like(pred)
        perfect[masked] = label
        loss, _, _ = self.model.forward_loss(self.x, perfect, masked)
        self.assertLess(float(loss), 1e-10)
        loss_rand, _, _ = self.model.forward_loss(self.x, torch.randn_like(pred), masked)
        self.assertGreater(float(loss_rand), 1.0)

    def test_loss_ignores_visible_tokens(self):
        pred, masked = self._mask()
        l1, _, _ = self.model.forward_loss(self.x, pred, masked)
        pred2 = pred.clone()
        pred2[~masked] += 100.0
        l2, _, _ = self.model.forward_loss(self.x, pred2, masked)
        self.assertEqual(float(l1), float(l2))
        self.assertAlmostEqual(float(masked.float().mean()), 0.9, delta=0.03)   # mask ratio 0.9

    def test_label_is_patch_normalized_every_second_frame(self):
        _, masked = self._mask()
        label = self.model.get_pixel_label_3d(self.x, masked)
        self.assertEqual(label.shape[-1], 16 * 16 * 3)                         # 16x16 pixels x 3, one frame
        self.assertLess(float(label.mean(-1).abs().max()), 1e-4)
        self.assertLess(float((label.var(-1) - 1).abs().max()), 1e-2)
        x2 = self.x.clone()
        x2[:, :, 1::2] = 0.0                                                   # odd frames never enter the target
        self.assertTrue(torch.equal(label, self.model.get_pixel_label_3d(x2, masked)))


class TestFoldedAttention(unittest.TestCase):
    def test_fold_equals_5d_sdpa(self):
        torch.manual_seed(0)
        for shape in ((2, 4, 49, 64, 24), (2, 16, 1, 1568, 32), (1, 2, 8, 16, 8)):
            q, k, v = (torch.randn(*shape) for _ in range(3))
            ref = torch.nn.functional.scaled_dot_product_attention(q, k, v)   # 5-D: math kernel
            got = pc.sdpa_fold_windows(q, k, v)
            self.assertEqual(got.shape, ref.shape)
            self.assertLess(float((got - ref).abs().max()), 1e-5)

    def test_patch_is_local_to_hiera(self):
        import hiera.hiera as hm
        self.assertIs(hm.F.scaled_dot_product_attention, pc.sdpa_fold_windows)
        self.assertIsNot(torch.nn.functional.scaled_dot_product_attention, pc.sdpa_fold_windows)

    def test_model_loss_unchanged_by_patch(self):
        import hiera.hiera as hm
        torch.manual_seed(0)
        m = pc.mae_hiera_base_16x224().eval()
        x = torch.randn(1, 3, 16, 224, 224)
        mask = m.get_random_mask(x, 0.9)
        with torch.no_grad():
            patched = float(m(x, mask=mask)[0])
            saved, hm.F = hm.F, torch.nn.functional
            try:
                original = float(m(x, mask=mask)[0])
            finally:
                hm.F = saved
        self.assertAlmostEqual(patched, original, delta=1e-5)


class TestCheckpoint(unittest.TestCase):
    def test_md5_and_strict_load_with_decoder(self):
        self.assertEqual(pc.md5(pc.CKPT)[:8], "50bd5631")
        m = pc.load_model()                                   # strict=True inside: raises on any mismatch
        sd = torch.load(pc.CKPT, map_location="cpu", weights_only=False)["model_state"]
        self.assertTrue(torch.equal(m.decoder_pred.weight, sd["decoder_pred.weight"]))
        self.assertEqual(sum(p.numel() for p in m.parameters()), 79_367_104)

    def test_checkpoint_decoder_beats_random_decoder_on_real_clip(self):
        clip = "/path/to/00cwEcZZcu4_000003_000013.mp4"
        if not os.path.exists(clip):
            self.skipTest("no local K400 clip")
        x, _ = pc.load_clip(clip, np.random.default_rng(0))
        x = x.unsqueeze(0)
        torch.manual_seed(0)
        with torch.no_grad():
            l_ck = float(pc.load_model().eval()(x, mask_ratio=0.9)[0])
            torch.manual_seed(0)
            l_rand = float(pc.mae_hiera_base_16x224().eval()(x, mask_ratio=0.9)[0])
        print(f"\n  loss on a real K400 clip: checkpoint {l_ck:.3f}, random init {l_rand:.3f}")
        self.assertLess(l_ck, 0.8 * l_rand)


class TestData(unittest.TestCase):
    def test_frame_indices_time_based(self):
        rng = np.random.default_rng(0)
        for _ in range(50):                                   # 30 fps -> exactly stride 4 (checkpoint recipe)
            idx = pc.frame_indices(300, 30.0, rng)
            self.assertEqual(len(idx), 16)
            self.assertEqual(set(np.diff(idx)), {4})
        for fps, n in ((24.0, 120), (23.976, 100), (60.0, 400), (25.0, 60)):
            for _ in range(50):
                idx = pc.frame_indices(n, fps, rng)
                t = np.array(idx) / fps                       # timestamps of the chosen frames
                steps = np.diff(t)
                self.assertTrue(np.all(np.abs(steps - 4 / 30) <= 1 / fps + 1e-9), (fps, idx))
                self.assertAlmostEqual(t[-1] - t[0], 15 * 4 / 30, delta=1 / fps + 1e-9)
                self.assertTrue(0 <= idx[0] and idx[-1] < n)
        self.assertEqual(pc.frame_indices(64, 30.0, rng), list(range(0, 61, 4)))   # exactly one window
        with self.assertRaises(ValueError):                   # shorter than 64/30 s: excluded, never padded
            pc.frame_indices(63, 30.0, rng)
        with self.assertRaises(ValueError):
            pc.frame_indices(51, 24.0, rng)                   # 2.125 s < 2.133 s

    def test_load_clip_shapes_sampling_and_normalization(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "v.mp4")
            write_video(p, 120, fps=30)
            x, idx = pc.load_clip(p, np.random.default_rng(1))
            self.assertEqual(tuple(x.shape), (3, 16, 224, 224))
            self.assertEqual(x.dtype, torch.float32)
            self.assertEqual(set(np.diff(idx)), {4})
            # undo normalization; uniform frames keep their gray level through crop + resize
            raw = (x * pc.STD + pc.MEAN) * 255
            got = raw.mean(dim=(0, 2, 3)).numpy()
            want = np.minimum(4 * np.array(idx), 255)
            self.assertLess(np.abs(got - want).max(), 4.0, (got, want))   # mp4v compression tolerance
            # same rng seed -> same clip
            x2, idx2 = pc.load_clip(p, np.random.default_rng(1))
            self.assertEqual(idx, idx2)
            self.assertTrue(torch.equal(x, x2))

    def test_crop_is_shared_by_all_frames(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "v.mp4")
            import cv2
            vw = cv2.VideoWriter(p, cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 180))
            img = np.zeros((180, 320, 3), np.uint8)
            img[:, :160] = 200                                              # left half bright, every frame
            for _ in range(80):
                vw.write(img)
            vw.release()
            x, _ = pc.load_clip(p, np.random.default_rng(3))
            per_frame = x.mean(dim=(0, 2, 3))
            self.assertLess(float(per_frame.max() - per_frame.min()), 0.05)

    def test_short_clip_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "v.mp4")
            write_video(p, 40, fps=24)                        # 1.67 s < one window
            with self.assertRaises(ValueError):
                pc.load_clip(p, np.random.default_rng(0))

    def test_load_clip_24fps_uses_timestamps(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "v.mp4")
            write_video(p, 60, fps=24)                        # 2.5 s
            _, idx = pc.load_clip(p, np.random.default_rng(2))
            self.assertTrue(set(np.diff(idx)) <= {3, 4})      # 24 fps x 4/30 s = 3.2 frames per step

    def test_budget_sampler(self):
        s = list(pc.BudgetSampler(n=7, total=20, seed=5))
        self.assertEqual(len(s), 20)
        self.assertEqual([d for _, d in s], list(range(20)))                # unique draw ids
        first = [i for i, _ in s[:7]]
        self.assertEqual(sorted(first), list(range(7)))                     # epoch 0 = a permutation
        self.assertEqual(first, list(np.random.default_rng(5).permutation(7)))
        self.assertEqual(s, list(pc.BudgetSampler(n=7, total=20, seed=5)))  # deterministic
        self.assertNotEqual(first, [i for i, _ in s[7:14]])                 # epochs reshuffle

    def test_lr_schedule(self):
        self.assertEqual(pc.lr_at(0, 1.0, 100, 1000), 0.0)
        self.assertAlmostEqual(pc.lr_at(50, 1.0, 100, 1000), 0.5)
        self.assertAlmostEqual(pc.lr_at(100, 1.0, 100, 1000), 1.0)
        self.assertAlmostEqual(pc.lr_at(1000, 1.0, 100, 1000), 0.0)
        for c in (100, 500, 1000, 5000):                       # constant after warmup
            self.assertEqual(pc.lr_at(c, 1.0, 100, 1000, "constant"), 1.0)
        self.assertAlmostEqual(pc.lr_at(50, 1.0, 100, 1000, "constant"), 0.5)


def _read_list(path):
    lines = open(path).read().splitlines()
    return [l for l in lines if l.startswith("#")], list(csv.DictReader([l for l in lines if not l.startswith("#")], delimiter="\t"))


class TestCorpusLists(unittest.TestCase):
    OLD_KINETICS = os.path.join(REPO, "data/subsets/kinetics_pA_how2sign-train-duration_seed0.tsv")

    def _need(self, p):
        if not os.path.exists(p):
            self.skipTest(f"{os.path.relpath(p, REPO)} not written yet")

    def test_how2sign_list_usable_only(self):
        self._need(pc.HOW2SIGN_LIST)
        _, rows = _read_list(pc.HOW2SIGN_LIST)
        self.assertTrue(all(float(r["duration_s"]) >= pc.WINDOW_S - 1e-3 for r in rows))
        self.assertEqual(len({r["name"] for r in rows}), len(rows))
        raw = os.path.join(REPO, "data/how2sign/How2Sign/sentence_level/train/rgb_front/raw_videos")
        self.assertTrue(all(os.path.exists(os.path.join(raw, r["name"])) for r in rows))

    def test_kinetics_list_matches_usable_how2sign(self):
        self._need(pc.KINETICS_LIST); self._need(pc.HOW2SIGN_LIST)
        _, rows = _read_list(pc.KINETICS_LIST)
        _, h2s = _read_list(pc.HOW2SIGN_LIST)
        target = sum(float(r["duration_s"]) for r in h2s)
        total = sum(float(r["duration_s"]) for r in rows)
        self.assertFalse(any(r["label"] == pc.EXCLUDED_LABEL for r in rows))
        self.assertEqual(len({r["path"] for r in rows}), len(rows))
        self.assertTrue(all(float(r["duration_s"]) >= pc.WINDOW_S - 1e-3 for r in rows))
        self.assertGreaterEqual(total + 0.01, target)
        self.assertLess(total - float(rows[-1]["duration_s"]), target)
        print(f"\n  P-A list: {len(rows)} clips, {total / 3600:.3f} h; usable How2Sign {len(h2s)} clips, {target / 3600:.3f} h")

    def _prefix_check(self, path, skipped_lines):
        sys.path.insert(0, os.path.join(REPO, "scripts"))
        import make_kinetics_subset as mk
        header, rows = _read_list(path)
        present = set(os.listdir(f"{mk.K400}/train"))
        elig = []
        with open(f"{mk.K400}/annotations/train.csv") as f:
            for r in csv.DictReader(f):
                name = f"{r['youtube_id']}_{int(r['time_start']):06d}_{int(r['time_end']):06d}.mp4"
                if r["label"] != mk.EXCLUDE and name in present:
                    elig.append(name)
        elig.sort()
        skipped = set()
        for k in skipped_lines:
            skipped |= set(header[k].split(":", 1)[1].split()) - {"none"}
        order = np.random.default_rng(0).permutation(len(elig))
        expect = [elig[j] for j in order if elig[j] not in skipped][:len(rows)]
        self.assertEqual([os.path.basename(r["path"]) for r in rows], expect)
        return rows

    def test_kinetics_lists_are_seeded_shuffle_prefixes(self):
        """Both lists = prefix of the same seed-0 permutation minus skipped clips -> new list nested in old."""
        self._need(self.OLD_KINETICS)
        old = self._prefix_check(self.OLD_KINETICS, [4])
        if os.path.exists(pc.KINETICS_LIST):
            new = self._prefix_check(pc.KINETICS_LIST, [4, 5])
            self.assertTrue({r["path"] for r in new} <= {r["path"] for r in old})   # all already resized


def legacy_config(a, lr, warmup, steps, n_files, ckpt_md5, commit, free, other_pids, torch_version):
    """config.json exactly as main() built it before the option-A corpora existed (git 4f91487, copied verbatim)."""
    CKPT = pc.CKPT
    return dict(vars(a), lr_effective=lr, warmup_clips_effective=warmup, steps=steps, corpus_clips=n_files,
               checkpoint=os.path.relpath(CKPT, REPO), checkpoint_md5=ckpt_md5, git_commit=commit,
               gpu0_free_mb_at_start=free, gpu0_other_pids_at_start=other_pids, torch=torch_version, recipe="see scripts/pretrain_continue.py docstring")


# command lines exactly as loop/run_pretrain.sh builds them (P-A, P-B, P-D, and the P6 pixel-pairs diagnostic)
RUNNER = ["--budget-clips", "3000000", "--seed", "1", "--batch", "32", "--schedule", "constant",
          "--save-every-clips", "500000", "--workers", "10", "--log-every", "20", "--out", "results/journal/x/train",
          "--ckpt-dir", "checkpoints/partC/x"]
ARGVS = {"P-A": ["--corpus", "kinetics", "--objective", "pixel"] + RUNNER,
         "P-B": ["--corpus", "how2sign", "--objective", "pixel"] + RUNNER,
         "P-D": ["--corpus", "how2sign", "--objective", "signrep", "--reg-norm", "mean"] + RUNNER,
         "P6a": ["--corpus", "how2sign", "--objective", "pixel", "--pixel-pairs", "--mask-ratio", "0.8"] + RUNNER}
RUN = (5e-05, 150000, 93750, 26051, "50bd5631" + "0" * 24, "abc123", 70000, [], "2.x")


class TestRunConfig(unittest.TestCase):
    """The option-A corpora are opt-in: the config.json of every existing corpus/objective is byte-identical."""

    def test_existing_configs_byte_identical(self):
        for name, argv in ARGVS.items():
            a = pc.build_parser().parse_args(argv)
            new = json.dumps(pc.run_config(a, *RUN), indent=2)
            old = json.dumps(legacy_config(a, *RUN), indent=2)
            self.assertEqual(new, old, name)

    def test_option_a_arms_differ_from_pd_only_in_corpus_and_paths(self):
        pd = pc.run_config(pc.build_parser().parse_args(ARGVS["P-D"]), *RUN)
        for corpus, kp in (("kinetics_handvisible", "data/kinetics_handvisible_kp61"), ("how2sign_matched", "data/how2sign_kp61")):
            argv = [corpus if x == "how2sign" else x for x in ARGVS["P-D"]]
            cfg = pc.run_config(pc.build_parser().parse_args(argv), *RUN)
            changed = {k for k in set(pd) | set(cfg) if pd.get(k) != cfg.get(k)}
            self.assertEqual(changed, {"corpus", "corpus_list", "corpus_clip_dir", "kp_root"}, corpus)
            self.assertEqual(cfg["kp_root"], kp)
        pb = pc.run_config(pc.build_parser().parse_args(ARGVS["P-B"]), *RUN)
        pbp = pc.run_config(pc.build_parser().parse_args(["how2sign_matched" if x == "how2sign" else x for x in ARGVS["P-B"]]), *RUN)
        self.assertEqual(pbp["corpus_list"], "data/subsets/how2sign_matched-handvisible-duration_seed0.tsv")
        self.assertEqual({k for k in set(pb) | set(pbp) if pb.get(k) != pbp.get(k)}, {"corpus", "corpus_list", "corpus_clip_dir", "kp_root"})

    def test_keypoint_roots(self):
        self.assertEqual(pc.KP_ROOT["how2sign"], pc.HOW2SIGN_KP61)          # P-D's dataset default, unchanged
        self.assertNotIn("kinetics", pc.KP_ROOT)                              # P-A has no keypoints
        self.assertEqual(pc.kp_file("/x/a.mp4", pc.KP_ROOT["kinetics_handvisible"]), os.path.join(pc.KINETICS_HV_KP61, "a.npy"))
        self.assertEqual(pc.KP_ROOT["how2sign_matched"], pc.HOW2SIGN_KP61)                 # P-D' reads P-D's keypoints
        self.assertNotIn("how2sign_crop", pc.KP_ROOT)                         # crop arm: pixel only, signrep refused


class TestCropCorpus(unittest.TestCase):
    """Sign-Pix-C (--corpus how2sign_crop): Sign-Pix-M's clips, same list and order, only the clip directory changes."""

    def test_config_differs_from_sign_pix_m_only_in_corpus_and_paths(self):
        pbm = pc.run_config(pc.build_parser().parse_args(ARGVS["P6a"]), *RUN)
        crop = pc.run_config(pc.build_parser().parse_args(["how2sign_crop" if x == "how2sign" else x for x in ARGVS["P6a"]]), *RUN)
        self.assertEqual({k for k in set(pbm) | set(crop) if pbm.get(k) != crop.get(k)}, {"corpus", "corpus_list", "corpus_clip_dir"})
        self.assertEqual(crop["corpus_list"], "data/subsets/how2sign_pB_train_usable.tsv")
        self.assertEqual(crop["corpus_clip_dir"], "data/how2sign/How2Sign/sentence_level/train/rgb_front_crop256")

    def test_same_clips_same_order(self):
        from unittest import mock
        with mock.patch.object(pc.os.path, "exists", return_value=True):
            full, crop = pc.corpus_files("how2sign"), pc.corpus_files("how2sign_crop")
        self.assertEqual(len(full), 26051)
        self.assertEqual([os.path.basename(f) for f in full], [os.path.basename(f) for f in crop])
        self.assertTrue(all(os.path.dirname(f) == pc.HOW2SIGN_CROP256 for f in crop))
        self.assertTrue(all(os.path.dirname(f) == pc.HOW2SIGN_256 for f in full))


if __name__ == "__main__":
    unittest.main()
