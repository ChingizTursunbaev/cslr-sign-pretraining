#!/usr/bin/env python3
"""Per-term gradient attribution for a P-D checkpoint (docs/pD_objective_spec.md, pre-registered diagnostics).

On a few fixed batches of the P-D corpus, measures the gradient norm that EACH weighted loss term alone sends to
  - the ENCODER (the 298 Hiera encoder tensors that P-D trains), and separately
  - the fc projection of the sign decoder (LayerNorm + Linear, z_lat -> z_avg),
for L_recon (= sum_P w_P L_P), 1.0 L_var, 0.004 L_cov, 2.0 L_adv, and for their sum (the training loss).
The terms come from pretrain_continue.signrep_terms, the function the training step uses, with the
checkpoint's own sign decoder, discriminator, EMA gate state, switched-off components and reg-norm. For a
reg-norm 'sum' checkpoint the output also gives the var/cov rows under 'mean' (= 'sum' / 768 exactly: the
losses are linear in that factor), so one run shows what the --reg-norm mean diagnostic would change.
Nothing is trained: no optimizer step, model in train mode (as in training; drop path 0), bf16 autocast.

Init mode (B1, prereg/b1_readout_and_controls.md section 3): --init-seed S instead of --ckpt measures at the shared
initialisation of the P-D runs (step 0, no optimiser step): the start checkpoint plus a sign decoder and style
discriminator drawn from torch's RNG in the order of pretrain_continue.main with seed S (init_like_training). The
terms are measured in the summed form (the paper's); summary_if_reg_norm_mean gives the /768 form. Each batch also
reports the per-dimension batch std of the pooled projection z_avg (mean, max, share of dimensions >= 1).

Usage (GPU 0; refuses unless GPU 0 has --min-free-mb free):
  CUDA_VISIBLE_DEVICES=0 python scripts/pd_grad_attribution.py (--ckpt <clips_500000.pth> | --init-seed 0)
      --out <new .json> [--batches 4] [--seed 1000] [--workers 4]
"""
import argparse, json, math, os, random, sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import pretrain_continue as pc  # noqa: E402
import signrep_objective as so  # noqa: E402

TERMS = ("recon", "var", "cov", "adv")


def _norm(grads):
    gs = [g.float().norm() for g in grads if g is not None]
    return float(torch.norm(torch.stack(gs))) if gs else 0.0


def term_grad_norms(model, head, disc, x, tg, mk, mask_ratio, off, ema_m, ema_u, gen, reg_norm="sum"):
    """-> dict term -> {value, grad_norm_encoder, grad_norm_fc} for each active weighted term and 'total'."""
    enc = [p for p in model.parameters() if p.requires_grad]
    fc = list(head.fc.parameters())
    terms, log, ctx = pc.signrep_terms(model, head, disc, x, tg, mk, mask_ratio, off, ema_m, ema_u, gen, reg_norm)
    total = terms["recon"]
    for k in TERMS[1:]:
        if k in terms:
            total = total + terms[k]
    out = {}
    for k, t in list(terms.items()) + [("total", total)]:
        if t.requires_grad:
            g = torch.autograd.grad(t, enc + fc, retain_graph=True, allow_unused=True)
            ge, gf = _norm(g[:len(enc)]), _norm(g[len(enc):])
        else:
            ge = gf = 0.0
        out[k] = {"value": float(t.detach()), "grad_norm_encoder": ge, "grad_norm_fc": gf}
    out["adv_gate_open"] = bool(ema_m > ema_u) if "adv" in terms else None
    sd = ctx[0].detach().float().std(0, unbiased=True)          # per-dimension batch std of z_avg (the hinge's sigma_j)
    out["z_avg_std_mean"], out["z_avg_std_max"] = float(sd.mean()), float(sd.max())
    out["z_avg_frac_dims_std_ge_1"] = float((sd >= 1).float().mean())
    return out


def init_like_training(seed, build_model=None):
    """(model, head, disc) at the shared initialisation of the P-D runs: torch's RNG is drawn in the order of
    pretrain_continue.main (seeds, then load_model, freeze_non_encoder, SignDecoder, StyleDiscriminator; the corpus
    list and PairClipDataset in between draw nothing, see tests). build_model defaults to pc.load_model (the start
    checkpoint); tests pass pc.mae_hiera_base_16x224, which draws the same random numbers."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = (build_model or pc.load_model)()
    assert pc.freeze_non_encoder(model) == 298
    head = so.SignDecoder()
    disc = so.StyleDiscriminator()
    return model, head, disc


def summarize(per_batch):
    keys = [k for k in per_batch[0] if isinstance(per_batch[0][k], dict)]
    s = {}
    for k in keys:
        s[k] = {f: {"mean": float(np.mean([b[k][f] for b in per_batch])), "sd": float(np.std([b[k][f] for b in per_batch], ddof=1)) if len(per_batch) > 1 else 0.0}
                for f in ("value", "grad_norm_encoder", "grad_norm_fc")}
    recon = s["recon"]["grad_norm_encoder"]["mean"]
    for k in keys:
        s[k]["encoder_norm_over_recon"] = s[k]["grad_norm_encoder"]["mean"] / recon if recon > 0 else None
    return s


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt", default=None)
    src.add_argument("--init-seed", type=int, default=None,
                     help="step 0: start checkpoint + sign decoder / discriminator initialised as in training")
    ap.add_argument("--out", required=True, help="NEW .json file")
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1000, help="data/mask seed, distinct from the training seed 0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-free-mb", type=int, default=30000)
    return ap


def main():
    a = build_parser().parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        sys.exit("ERROR: set CUDA_VISIBLE_DEVICES=0 (GPU 0 is ours; GPU 1 is not)")
    if os.path.exists(a.out):
        sys.exit(f"ERROR: {a.out} exists; results are never overwritten")
    free = pc.gpu0_free_mb()
    if free < a.min_free_mb:
        sys.exit(f"ERROR: GPU 0 has {free} MiB free < {a.min_free_mb}; not starting")
    dev = torch.device("cuda:0")
    if a.init_seed is not None:
        model, head, disc = init_like_training(a.init_seed)
        model, head, disc = model.to(dev).train(), head.to(dev).train(), disc.to(dev).train()
        ck = {"clips_seen": 0}
        off, ema_m, ema_u, reg_norm = set(), 0.5, 0.5, "sum"       # pretrain_continue.main: ema_m = ema_u = 0.5
        source = f"init (start checkpoint {pc.CKPT}, init seed {a.init_seed})"
    else:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        if ck.get("objective") != "signrep":
            sys.exit("ERROR: not a P-D (--objective signrep) checkpoint")
        model = pc.load_model()
        model.load_state_dict(ck["model_state"], strict=True)
        assert pc.freeze_non_encoder(model) == 298
        model = model.to(dev).train()
        head = so.SignDecoder(); head.load_state_dict(ck["signrep_head_state"]); head = head.to(dev).train()
        off = set(ck.get("signrep_off") or [])
        disc = None
        if ck.get("disc_state") is not None:
            disc = so.StyleDiscriminator(); disc.load_state_dict(ck["disc_state"]); disc = disc.to(dev).train()
        ema_m, ema_u = ck.get("ema_matched", 0.5), ck.get("ema_unmatched", 0.5)
        reg_norm = ck.get("reg_norm", "sum")
        source = os.path.abspath(a.ckpt)

    torch.manual_seed(a.seed)
    files = pc.corpus_files("how2sign")
    order = np.random.default_rng(a.seed).permutation(len(files))[:a.batches * 16]
    ds = pc.PairClipDataset(files, a.seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=16, sampler=[(int(i), d) for d, i in enumerate(order)],
                                         num_workers=a.workers)
    gen = torch.Generator().manual_seed(a.seed)
    per_batch = []
    for x, tg, mk in loader:
        x = x.flatten(0, 1).to(dev)
        tg = {k: v.flatten(0, 1).to(dev) for k, v in tg.items()}
        mk = {k: v.flatten(0, 1).to(dev) for k, v in mk.items()}
        r = term_grad_norms(model, head, disc, x, tg, mk, 0.8, off, ema_m, ema_u, gen, reg_norm)
        per_batch.append(r)
        print(json.dumps({k: (round(v["grad_norm_encoder"], 4) if isinstance(v, dict) else v) for k, v in r.items()}),
              flush=True)
    res = {"kind": "grad_attribution", "checkpoint": source, "init_seed": a.init_seed, "clips_seen": ck.get("clips_seen"),
           "reg_norm": reg_norm, "signrep_off": sorted(off), "ema_matched": ema_m, "ema_unmatched": ema_u,
           "batches": a.batches, "windows_per_batch": 32, "seed": a.seed, "mask_ratio": 0.8,
           "per_batch": per_batch, "summary": summarize(per_batch)}
    res["z_avg_std"] = {"mean_of_per_batch_mean": float(np.mean([b["z_avg_std_mean"] for b in per_batch])),
                        "max_of_per_batch_max": float(np.max([b["z_avg_std_max"] for b in per_batch])),
                        "mean_frac_dims_std_ge_1": float(np.mean([b["z_avg_frac_dims_std_ge_1"] for b in per_batch]))}
    if reg_norm == "sum":                          # what --reg-norm mean would give (exactly /768: linear)
        res["summary_if_reg_norm_mean"] = {k: {f: res["summary"][k][f]["mean"] / 768 for f in ("value", "grad_norm_encoder", "grad_norm_fc")}
                                           for k in ("var", "cov") if k in res["summary"]}
    res["shared_gpu"] = bool(pc.gpu0_other_pids())
    with open(a.out, "x") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps({k: {f: round(v[f]["mean"], 4) for f in ("value", "grad_norm_encoder", "grad_norm_fc")}
                      for k, v in res["summary"].items()}))


if __name__ == "__main__":
    main()
