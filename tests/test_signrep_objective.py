"""Unit tests for the P-D SignRep objective (scripts/signrep_objective.py, scripts/pretrain_continue.py
--objective signrep, scripts/build_how2sign_kp61.py). CPU only. Spec: docs/pD_objective_spec.md.

Run:  python -m unittest tests/test_signrep_objective.py -v
"""
import importlib.util, json, math, os, sys, tempfile, unittest

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import signrep_objective as so  # noqa: E402
import build_how2sign_kp61 as bk  # noqa: E402

spec = importlib.util.spec_from_file_location("pc", os.path.join(REPO, "scripts", "pretrain_continue.py"))
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)

T = 16
S_PX = 200.0                     # synthetic shoulder width in pixels
ORIGIN = np.array([600.0, 300.0])


def to_u(px):
    """pixel offset -> normalized units (shoulder width 200 px = U)."""
    return np.asarray(px) / S_PX * so.U


def skeleton(n=T, conf=1.0):
    """Synthetic 61-point clip: shoulders at (500, 300) / (700, 300), every other point at a distinct
    position, all with the given confidence. Hands: wrist + 4 joints per finger along straight lines."""
    kp = np.zeros((n, 61, 3), np.float32)
    rng = np.random.default_rng(0)
    kp[:, :, :2] = rng.uniform(300, 900, (61, 2))
    kp[:, 0, :2] = (500, 300)                      # right shoulder (image left)
    kp[:, 3, :2] = (700, 300)                      # left shoulder
    for h, wx in ((so.RH, 450.0), (so.LH, 750.0)):
        kp[:, h, :2] = (wx, 600.0)                 # wrist
        for f in range(5):
            for j in range(4):
                kp[:, h + 1 + f * 4 + j, :2] = (wx - 40 + 20 * f, 600.0 - 15 * (j + 1))   # fingers point up
    kp[:, :, 2] = conf
    return kp


class TestKp61Mapping(unittest.TestCase):
    def test_person_to_kp61_indices(self):
        """Paper Fig. A1 layout from OpenPose parts (spec table)."""
        pose = np.zeros((25, 3)); face = np.zeros((70, 3)); rh = np.zeros((21, 3)); lh = np.zeros((21, 3))
        pose[:, 0] = np.arange(25); face[:, 0] = 100 + np.arange(70); rh[:, 0] = 200 + np.arange(21); lh[:, 0] = 300 + np.arange(21)
        p = {"pose_keypoints_2d": pose.ravel().tolist(), "face_keypoints_2d": face.ravel().tolist(),
             "hand_right_keypoints_2d": rh.ravel().tolist(), "hand_left_keypoints_2d": lh.ravel().tolist()}
        k = bk.person_to_kp61(p)[:, 0]
        expect = [2, 3, 4, 5, 6, 7, 9, 12, 0, 142, 169, 145, 139, 168, 136, 18, 17, 154, 148]
        self.assertEqual(k[:19].tolist(), expect)
        self.assertEqual(k[19:40].tolist(), list(range(200, 221)))
        self.assertEqual(k[40:61].tolist(), list(range(300, 321)))

    def test_clip_kp61_frame_index_and_missing_frames(self):
        with tempfile.TemporaryDirectory() as d:
            stem = "clipA-rgb_front"; os.makedirs(f"{d}/{stem}")
            for i in (0, 2):                                   # frame 1 has no JSON, frame 3 no person
                pose = np.zeros((25, 3)); pose[:, 2] = 0.9; pose[0, 0] = 10 + i
                json.dump({"people": [{"pose_keypoints_2d": pose.ravel().tolist()}]},
                          open(f"{d}/{stem}/{stem}_{i:012d}_keypoints.json", "w"))
            json.dump({"people": []}, open(f"{d}/{stem}/{stem}_{3:012d}_keypoints.json", "w"))
            kp, found = bk.clip_kp61(stem, 4, json_root=d)
        self.assertEqual(kp.shape, (4, 61, 3)); self.assertEqual(found, 2)
        self.assertEqual(kp[2, 8, 0], 12.0)                    # nose x of frame 2 (OpenPose pose 0)
        self.assertTrue((kp[1, :, 2] == 0).all() and (kp[3, :, 2] == 0).all())


class TestTargets(unittest.TestCase):
    def setUp(self):
        self.kp = skeleton()
        self.idx = list(range(T))

    def test_shapes_match_priors(self):
        t, m = so.window_targets(self.kp, self.idx)
        for k, (_, _, _, dim) in so.PRIORS.items():
            self.assertEqual(t[k].shape, (T, dim), k); self.assertEqual(m[k].shape, (T, dim), k)
            self.assertTrue(m[k].all(), k)                    # every keypoint valid
        self.assertEqual(t["act"].shape, (2,))

    def test_body_keypoints_normalized(self):
        """(p - median shoulder midpoint) / median shoulder width * U."""
        t, _ = so.window_targets(self.kp, self.idx)
        b = t["body_kpt"].reshape(T, 61, 2)
        np.testing.assert_allclose(b[0, 0], to_u([-100, 0]), atol=1e-6)
        np.testing.assert_allclose(b[0, 3], to_u([100, 0]), atol=1e-6)
        np.testing.assert_allclose(b[5, 8], to_u(self.kp[5, 8, :2] - ORIGIN), atol=1e-5)

    def test_scale_and_translation_invariance(self):
        t1, _ = so.window_targets(self.kp, self.idx)
        kp2 = self.kp.copy(); kp2[..., :2] = kp2[..., :2] * 1.7 + 55
        t2, _ = so.window_targets(kp2, self.idx)
        for k in so.PRIORS:
            np.testing.assert_allclose(t1[k], t2[k], atol=1e-5, err_msg=k)

    def test_hand_keypoints_relative_to_wrist(self):
        t, _ = so.window_targets(self.kp, self.idx)
        rh = t["rh_kpt"].reshape(T, 21, 2)
        np.testing.assert_allclose(rh[:, 0], 0, atol=1e-7)
        np.testing.assert_allclose(rh[3, 8], to_u(self.kp[3, so.RH + 8, :2] - self.kp[3, so.RH, :2]), atol=1e-6)

    def test_angles_sin_cos_known_geometry(self):
        """Fingers point straight up (-y in image coords): bone angle -pi/2; joints straight: joint angle 0."""
        t, _ = so.window_targets(self.kp, self.idx)
        a = t["rh_ang"].reshape(T, 35, 2)                     # (sin, cos) per angle
        # bones 1..3 of finger 0 (base->j2, j2->j3, j3->tip) are bones index 1, 2, 3
        np.testing.assert_allclose(a[0, 1], [-1.0, 0.0], atol=1e-6)
        # joints (indices 20..34): joint 1 of finger 0 = angle at j2 between straight bones = 0
        np.testing.assert_allclose(a[0, 21], [0.0, 1.0], atol=1e-6)
        np.testing.assert_allclose((a ** 2).sum(-1), 1.0, atol=1e-6)   # unit circle

    def test_joint_angle_sign_and_wrap(self):
        kp = skeleton()
        h = so.RH                                              # bend index finger tip 90 degrees to the right
        kp[:, h + 8, :2] = kp[:, h + 7, :2] + np.array([15.0, 0.0])
        t, _ = so.window_targets(kp, self.idx)
        a = t["rh_ang"].reshape(T, 35, 2)
        self.assertAlmostEqual(math.atan2(a[0, 7, 0], a[0, 7, 1]), 0.0, places=5)          # tip bone now points +x
        joint = 20 + 1 * 3 + 2                                 # finger 1 (index), joint at j3 (b = base + 7)
        self.assertAlmostEqual(math.atan2(a[0, joint, 0], a[0, joint, 1]), math.pi / 2, places=5)
        self.assertAlmostEqual(float(so._wrap(np.array(3 * math.pi / 2))), -math.pi / 2, places=6)

    def test_angle_counts(self):
        self.assertEqual(len(so.HAND_BONES) + len(so.HAND_JOINTS), 35)
        self.assertEqual(len(so.BODY_BONES) + len(so.BODY_JOINTS) + 1, 17)

    def test_distance_index_sets_match_paper(self):
        self.assertEqual(so.TIP_SRC[so.LH], [44, 48, 52, 56, 60])
        self.assertEqual(so.TIP_DST[so.LH], [40, 41, 44, 45, 48, 49, 52, 53, 56, 57, 60])
        self.assertEqual(so.TIP_SRC[so.RH], [23, 27, 31, 35, 39])
        self.assertEqual(so.INTER_SRC, [19, 23, 27, 31, 35, 39, 40, 44, 48, 52, 56, 60])
        self.assertEqual(so.INTER_DST, [0, 3, 6, 7, 10, 13, 15, 16, 17, 18, 19, 23, 27, 31, 35, 39, 40, 44, 48, 52, 56, 60])

    def test_distances_are_dst_minus_src(self):
        t, _ = so.window_targets(self.kp, self.idx)
        d = t["lh_dist"].reshape(T, 5, 11, 2)
        src, dst = so.TIP_SRC[so.LH][1], so.TIP_DST[so.LH][0]     # index tip -> wrist
        np.testing.assert_allclose(d[0, 1, 0], to_u(self.kp[0, dst, :2] - self.kp[0, src, :2]), atol=1e-6)
        np.testing.assert_allclose(d[:, 0, 2], 0, atol=1e-7)       # thumb tip to itself
        b = t["body_dist"].reshape(T, 12, 22, 2)
        np.testing.assert_allclose(b[2, 6, 4], to_u(self.kp[2, 10, :2] - self.kp[2, 40, :2]), atol=1e-6)

    def test_low_confidence_and_missing_frames_masked(self):
        kp = skeleton()
        kp[:, so.RH + 8, 2] = 0.3                              # index tip below 0.5
        kp[4, :, 2] = 0.0                                      # frame 4 has no JSON
        t, m = so.window_targets(kp, self.idx)
        rk = m["rh_kpt"].reshape(T, 21, 2)
        self.assertFalse(rk[:, 8].any()); self.assertTrue(rk[0, 7].all())
        self.assertFalse(m["body_kpt"][4].any())
        for k in so.PRIORS:
            self.assertFalse(m[k][4].any(), k)
            self.assertTrue((t[k][~m[k]] == 0).all(), k)       # masked values zeroed
        bones = [b for b, (p, c) in enumerate(so.HAND_BONES) if 8 in (p, c)]
        self.assertFalse(m["rh_ang"].reshape(T, 35, 2)[:, bones].any())
        t2, m2 = so.window_targets(kp, self.idx, conf=0.2)     # threshold flag
        self.assertTrue(m2["rh_kpt"].reshape(T, 21, 2)[0, 8].all())

    def test_no_shoulders_masks_everything(self):
        kp = skeleton(); kp[:, 0, 2] = 0.1
        t, m = so.window_targets(kp, self.idx)
        for k in list(so.PRIORS) + ["act"]:
            self.assertFalse(m[k].any(), k)

    def test_frame_selection_uses_idx(self):
        kp = skeleton(40); kp[30:, 8, :2] += 50
        t, _ = so.window_targets(kp, list(range(24, 40)))
        b = t["body_kpt"].reshape(T, 61, 2)
        np.testing.assert_allclose(b[6, 8] - b[5, 8], to_u([50, 50]), atol=1e-5)   # frame 30 vs 29


class TestActivity(unittest.TestCase):
    def _hand_at(self, y, jitter=0.0, n_valid=21):
        kp = skeleton()
        rng = np.random.default_rng(1)
        for h in (so.RH, so.LH):
            kp[:, h:h + 21, 1] += y - 600.0
            kp[:, h:h + 21, :2] += rng.normal(0, jitter, (T, 21, 2))
            kp[:, h + n_valid:h + 21, 2] = 0.0
        return kp

    def test_still_hand_below_line_is_inactive(self):
        line_px = 300 + so.STOMACH_OFFSET * S_PX               # 430 px
        t, m = so.window_targets(self._hand_at(line_px + 200), list(range(T)))
        self.assertEqual(t["act"].tolist(), [0.0, 0.0]); self.assertTrue(m["act"].all())

    def test_moving_hand_is_active(self):
        t, _ = so.window_targets(self._hand_at(650, jitter=30.0), list(range(T)))
        self.assertEqual(t["act"].tolist(), [1.0, 1.0])

    def test_still_hand_above_line_is_active(self):
        t, _ = so.window_targets(self._hand_at(380), list(range(T)))
        self.assertEqual(t["act"].tolist(), [1.0, 1.0])

    def test_threshold_boundary(self):
        """All 21 right-hand points move +-a (U units) in x on alternate frames: x std = a, y std = 0, so
        std-sum = mean(std) x 42 = 21 a. Just under the threshold -> inactive, just over -> active."""
        for factor, expect in ((0.9, 0.0), (1.1, 1.0)):
            kp = self._hand_at(650)
            a_px = factor * so.ACT_STD_SUM / 21 / so.U * S_PX
            for f in range(T):
                kp[f, so.RH:so.RH + 21, 0] += a_px * (1 if f % 2 else -1)
            t, _ = so.window_targets(kp, list(range(T)))
            self.assertEqual(t["act"][1], expect, factor)

    def test_too_few_keypoints_masked(self):
        _, m = so.window_targets(self._hand_at(650, n_valid=10), list(range(T)))
        self.assertFalse(m["act"].any())


class TestLosses(unittest.TestCase):
    def test_masked_smooth_l1(self):
        p = torch.tensor([[0.0, 0.5, 3.0, 9.0]], requires_grad=True)
        y = torch.zeros(1, 4)
        m = torch.tensor([[1, 1, 1, 0]], dtype=torch.bool)
        loss = so.masked_smooth_l1(p, y, m)
        self.assertAlmostEqual(loss.item(), (0 + 0.125 + 2.5) / 3, places=6)   # beta 1: 0.5x^2 | |x| - 0.5
        loss.backward(); self.assertEqual(p.grad[0, 3].item(), 0.0)
        z = so.masked_smooth_l1(p, y, torch.zeros_like(m))
        self.assertEqual(z.item(), 0.0); self.assertTrue(z.requires_grad)

    def test_recon_applies_psi_and_switches(self):
        tg = {k: torch.ones(2, T, v[3]) for k, v in so.PRIORS.items()} | {"act": torch.ones(2, 2)}
        mk = {k: torch.ones_like(v, dtype=torch.bool) for k, v in tg.items()}
        pred = {k: torch.zeros_like(v) for k, v in tg.items()}
        l = so.recon_losses(pred, tg, mk)
        self.assertAlmostEqual(l["rh_kpt"].item(), 1.5)          # psi 2 -> |2| - 0.5
        self.assertAlmostEqual(l["lh_dist"].item(), 3.5)         # psi 4
        self.assertAlmostEqual(l["body_kpt"].item(), 0.5)        # psi 1
        w = so.weighted_recon(l)
        expect = sum(so.PRIORS[k][1] * l[k].item() for k in so.PRIORS) + so.W_ACT * l["act"].item()
        self.assertAlmostEqual(w.item(), expect, places=4)
        l2 = so.recon_losses(pred, tg, mk, off={"dist", "act"})
        self.assertEqual(set(l2), {k for k, v in so.PRIORS.items() if v[0] != "dist"})

    def test_paper_weights(self):
        w = {k: (v[1], v[2]) for k, v in so.PRIORS.items()}
        self.assertEqual(w, {"body_ang": (10, 1), "rh_ang": (10, 1), "lh_ang": (10, 1), "body_kpt": (10, 1),
                             "rh_kpt": (10, 2), "lh_kpt": (10, 2), "body_dist": (20, 1), "rh_dist": (20, 4),
                             "lh_dist": (20, 4)})
        self.assertEqual((so.W_ACT, so.W_VAR, so.W_COV, so.W_ADV), (0.2, 1.0, 0.004, 2.0))

    def test_variance_loss(self):
        torch.manual_seed(0)
        z = torch.randn(512, 8) * 3
        self.assertEqual(so.variance_loss(z).item(), 0.0)        # every std > 1
        c = torch.zeros(10, 8)
        self.assertAlmostEqual(so.variance_loss(c).item(), 8 * (1 - math.sqrt(1e-4)), places=5)
        z = torch.randn(32, 4) * 0.5
        manual = torch.clamp(1 - torch.sqrt(z.var(0, unbiased=True) + 1e-4), min=0).sum()
        self.assertAlmostEqual(so.variance_loss(z).item(), manual.item(), places=6)

    def test_covariance_loss(self):
        torch.manual_seed(0)
        z = torch.randn(64, 5)
        zc = z - z.mean(0); c = zc.T @ zc / 64
        manual = sum(c[i, j] ** 2 for i in range(5) for j in range(5) if i != j)
        self.assertAlmostEqual(so.covariance_loss(z).item(), manual.item(), places=5)
        d = torch.zeros(4, 3); d[0, 0], d[1, 1], d[2, 2] = 1, 1, 1      # uncorrelated? no: check identity cov
        self.assertGreaterEqual(so.covariance_loss(d).item(), 0.0)
        u = torch.tensor([[1., 0], [-1, 0], [0, 1], [0, -1]])            # exactly uncorrelated
        self.assertAlmostEqual(so.covariance_loss(u).item(), 0.0, places=7)

    def test_style_vector_equals_gram_column_mean(self):
        torch.manual_seed(0)
        z = torch.randn(3, 7, 5)
        g = z.transpose(1, 2) @ z / 7                                    # (B, D, D)
        torch.testing.assert_close(so.style_vector(z), g.mean(-1))

    def test_pairs_and_negatives(self):
        gen = torch.Generator().manual_seed(0)
        counts = torch.zeros(8, 8)
        for _ in range(2000):
            pair, neg = so.pair_and_negatives(8, gen)
            self.assertEqual(pair.tolist(), [1, 0, 3, 2, 5, 4, 7, 6])
            self.assertTrue(((neg // 2) != (torch.arange(8) // 2)).all())
            counts[torch.arange(8), neg] += 1
        allowed = counts[0, 2:]                                          # item 0: 6 allowed negatives
        self.assertTrue((counts[0, :2] == 0).all())
        self.assertLess((allowed.max() - allowed.min()).item() / allowed.mean().item(), 0.25)

    def test_adversarial_loss(self):
        d_pos = torch.tensor([0.9, 0.2], requires_grad=True); d_neg = torch.tensor([0.1, 0.8], requires_grad=True)
        self.assertEqual(so.adversarial_loss(d_pos, d_neg, 0.4, 0.6).item(), 0.0)    # E_M <= E_U: off
        self.assertEqual(so.adversarial_loss(d_pos, d_neg, 0.5, 0.5).item(), 0.0)
        l = so.adversarial_loss(d_pos, d_neg, 0.7, 0.3)
        manual = ((0.9 - 0.3) ** 2 + 0 + 0 + (0.7 - 0.1) ** 2) / 2
        self.assertAlmostEqual(l.item(), manual, places=6)
        l.backward()
        self.assertAlmostEqual(d_pos.grad[0].item(), 2 * 0.6 / 2, places=6)
        self.assertEqual(d_pos.grad[1].item(), 0.0)                      # 0.2 < E_U: no push
        self.assertAlmostEqual(d_neg.grad[0].item(), -2 * 0.6 / 2, places=6)

    def test_ema(self):
        self.assertAlmostEqual(so.ema(0.5, 1.0), 0.55)


class TestModules(unittest.TestCase):
    def test_sign_decoder_matches_released_upsampler(self):
        """Same layers as the released dict_head_v6_FINAL_thoughtful.ProjectionModel.latent_proj."""
        sys.path.insert(0, os.path.join(REPO, "SignRep"))
        from models.head_models.dict_head_v6_FINAL_thoughtful import ProjectionModel
        ref = ProjectionModel({"hidden_dim": 512, "out_dim": 384}, {"x": {"hidden_dim": None, "output_dim": 4}}, 16, 768)
        ours = so.SignDecoder()
        ours.up.load_state_dict({k.replace("latent_proj.", ""): v for k, v in ref.state_dict().items()
                                 if k.startswith("latent_proj.")})
        z = torch.randn(3, 768)
        torch.testing.assert_close(ours.up(z.unsqueeze(-1)).permute(0, 2, 1), ref(z)["post_latent"])
        z_avg, out = ours(z)
        self.assertEqual(z_avg.shape, (3, 768))
        self.assertIsNone(ours.fc[1].bias)                               # Linear(768, 768, bias=False)
        self.assertEqual(out["act"].shape, (3, 2))
        for k, v in so.PRIORS.items():
            self.assertEqual(out[k].shape, (3, 16, v[3]))

    def test_discriminator(self):
        torch.manual_seed(0)
        d = so.StyleDiscriminator()
        sn = [m for m in d.judge if isinstance(m, torch.nn.Linear)]
        self.assertEqual(len(sn), 4)
        self.assertTrue(all(hasattr(m, "parametrizations") for m in sn))
        self.assertFalse(any(hasattr(m, "parametrizations") for m in d.style if isinstance(m, torch.nn.Linear)))
        self.assertEqual([m.out_features for m in sn], [768, 768, 768, 1])
        out = d(torch.randn(5, 768), torch.randn(5, 768))
        self.assertEqual(out.shape, (5,)); self.assertTrue(((out > 0) & (out < 1)).all())
        seen = {}
        h = d.style[0].register_forward_hook(lambda m, i, o: seen.setdefault("x", i[0]))
        s = torch.randn(2, 768); d(torch.randn(2, 768), s); h.remove()
        torch.testing.assert_close(seen["x"], s * 100)                   # style scaled by 100


class TestEncoderAndStep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.model = pc.mae_hiera_base_16x224()

    def test_freeze_and_tokens(self):
        m = self.model
        self.assertEqual(pc.freeze_non_encoder(m), 298)
        frozen = {n.split(".")[0] for n, p in m.named_parameters() if not p.requires_grad}
        self.assertEqual(frozen, {"mask_token", "decoder_pos_embed", "encoder_norm", "multi_scale_fusion_heads",
                                  "decoder_embed", "decoder_blocks", "decoder_norm", "decoder_pred"})
        with torch.no_grad():
            tok = pc.encoder_tokens(m.eval(), torch.randn(2, 3, 16, 224, 224), 0.8)
        # int(392 * 0.2) = 78 kept mask units x 2 x 2 last-stage tokens each (MAE config q_pool = 2, as SignRep's)
        self.assertEqual(tuple(tok.shape), (2, 312, 768))

    def test_signrep_step_updates_only_encoder_head_disc(self):
        m = self.model.train(); pc.freeze_non_encoder(m)
        head, disc = so.SignDecoder(), so.StyleDiscriminator()
        opt = torch.optim.AdamW(pc.param_groups(torch.nn.ModuleList([m, head]), 0.05), lr=1e-3)
        dopt = torch.optim.AdamW(disc.parameters(), lr=1e-3, betas=(0.5, 0.9), weight_decay=1e-3)
        before = {n: p.detach().clone() for n, p in m.named_parameters()}
        dbefore = [p.detach().clone() for p in disc.parameters()]
        B = 4
        tg = {k: torch.rand(B, T, v[3]) for k, v in so.PRIORS.items()} | {"act": torch.ones(B, 2)}
        mk = {k: torch.ones_like(v, dtype=torch.bool) for k, v in tg.items()}
        x = torch.randn(B, 3, 16, 224, 224)
        loss, log, em, eu = pc.signrep_step(m, head, disc, opt, dopt, x, tg, mk, 0.8, set(), 0.7, 0.3,
                                            torch.Generator().manual_seed(0))
        self.assertTrue(torch.isfinite(loss))
        changed = {n.split(".")[0] for n, p in m.named_parameters() if not torch.equal(p, before[n])}
        self.assertEqual(changed, {"pos_embed_spatial", "pos_embed_temporal", "patch_embed", "blocks"})
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(dbefore, disc.parameters())))
        for k in ("l_body_kpt", "l_act", "l_var", "l_cov", "l_adv", "d_bce", "std_z_avg", "valid_rh_kpt"):
            self.assertIn(k, log)
        self.assertNotEqual((em, eu), (0.7, 0.3))                        # EMAs updated
        _, log2, _, _ = pc.signrep_step(m, head, None, opt, None, x, tg, mk, 0.8, {"adv", "var", "angle"},
                                        0.5, 0.5, torch.Generator().manual_seed(0))
        self.assertNotIn("l_adv", log2); self.assertNotIn("l_var", log2); self.assertNotIn("l_rh_ang", log2)


class TestPairDataset(unittest.TestCase):
    def test_two_windows_with_targets(self):
        import cv2
        with tempfile.TemporaryDirectory() as d:
            path = f"{d}/vid-rgb_front.mp4"
            vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (320, 180))
            for k in range(120):
                vw.write(np.full((180, 320, 3), 2 * k, np.uint8))
            vw.release()
            kp = skeleton(120); kp[:, 8, 0] = np.arange(120)              # nose x encodes the frame index
            np.save(f"{d}/vid-rgb_front.npy", kp)
            ds = pc.PairClipDataset([path], seed=0, kp_root=d)
            x, t, m = ds[(0, 5)]
            x2, t2, _ = ds[(0, 5)]
        self.assertEqual(tuple(x.shape), (2, 3, 16, 224, 224))
        torch.testing.assert_close(x, x2)                                # seeded per draw
        self.assertFalse(torch.equal(x[0], x[1]))                        # independent windows
        for k, v in so.PRIORS.items():
            self.assertEqual(t[k].shape, (2, T, v[3]))
        self.assertEqual(t["act"].shape, (2, 2))
        nose = t["body_kpt"].reshape(2, T, 61, 2)[:, :, 8, 0] / so.U * S_PX + ORIGIN[0]
        frames = np.round(nose).astype(int)                              # recover the sampled frame indices
        for w in range(2):
            self.assertTrue((np.diff(frames[w]) >= 2).all() and (np.diff(frames[w]) <= 4).all())   # 4/30 s at 24 fps


class TestRealCache(unittest.TestCase):
    def test_real_window(self):
        p = os.path.join(REPO, "data/how2sign_kp61/--7E2sU6zP4_10-5-rgb_front.npy")
        if not os.path.exists(p):
            self.skipTest("keypoint cache not built")
        kp = np.load(p)
        self.assertEqual(kp.shape, (365, 61, 3))
        t, m = so.window_targets(kp, pc.frame_indices(365, 23.976, np.random.default_rng(0)))
        for k in so.PRIORS:
            self.assertTrue(np.isfinite(t[k]).all(), k)
        self.assertGreater(m["body_kpt"].mean(), 0.4)


if __name__ == "__main__":
    unittest.main()
