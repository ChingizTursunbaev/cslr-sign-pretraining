"""W1 defense: does the SignRep>Kinetics gloss-decodability gap survive a STRONGER probe?
Same cached frozen features, same 2001-class gloss-presence target, same macro-mAP as the
linear ridge in mech_analysis.py -- but three readouts of increasing capacity:
  (L)  linear ridge  (closed form; reproduces mech_analysis.py)
  (M)  2-layer MLP   (768->512->2001, ReLU+dropout, BCE, early-stop on held-out train split)
  (A)  attention-pooled readout (learned per-frame attention over the clip, then linear)
If Kinetics stays well below SignRep under (M)/(A), the gap is NOT a linear-probe artifact.
Pure torch on cached features -- NO encoder retraining.
"""
import os, glob, math, random
import numpy as np, torch, torch.nn as nn
random.seed(0); np.random.seed(0); torch.manual_seed(0)
P = "/path/to/repo"
ENCS = [("SignRep", f"{P}/data/signrep_features"),
        ("Kinetics", f"{P}/data/kinetics_latent_features"),
        ("DINOv2", f"{P}/data/dinov2_features"),
        ("ResNet18", f"{P}/data/resnet18_features")]
ENCS = [(n, d) for n, d in ENCS if os.path.isdir(d)]
NCLS = 2001; TRAIN_SUB = 12000; TCAP = 250
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def file_list(d, split, limit=None):
    fs = sorted(glob.glob(f"{d}/{split}/*.npy"))
    if limit and len(fs) > limit:
        fs = [fs[i] for i in sorted(random.sample(range(len(fs)), limit))]
    return fs

def load(fs):
    seqs, labs = [], []
    for f in fs:
        o = np.load(f, allow_pickle=True).item()
        ft = o["features"]; ft = ft.numpy() if hasattr(ft, "numpy") else np.asarray(ft)
        seqs.append(ft.astype(np.float32)[:TCAP]); labs.append(o.get("label", []))
    return seqs, labs

def multihot(labels):
    Y = np.zeros((len(labels), NCLS), np.float32)
    for i, lab in enumerate(labels):
        for g in lab:
            if 0 <= int(g) < NCLS: Y[i, int(g)] = 1.0
    return Y

def ap(scores, y):
    o = np.argsort(-scores); y = y[o]; n = y.sum()
    if n == 0: return None
    cum = np.cumsum(y); prec = cum / (np.arange(len(y)) + 1)
    return float((prec * y).sum() / n)

def macro_map(S, Y):
    aps = [ap(S[:, g], Y[:, g]) for g in range(NCLS)]
    aps = [a for a in aps if a is not None]
    return float(np.mean(aps)), len(aps)

def ridge(Xtr, Ytr, Xde, lam=100.0):
    W = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]), Xtr.T @ Ytr)
    return Xde @ W

class MLP(nn.Module):
    def __init__(s, din, dh, dout):
        super().__init__(); s.net = nn.Sequential(nn.Linear(din, dh), nn.ReLU(),
                                                  nn.Dropout(0.1), nn.Linear(dh, dout))
    def forward(s, x): return s.net(x)

class Attn(nn.Module):
    def __init__(s, din, dout):
        super().__init__(); s.a = nn.Linear(din, 1); s.drop = nn.Dropout(0.1); s.cls = nn.Linear(din, dout)
    def forward(s, x, m):  # x:(B,T,D) m:(B,T) bool
        w = s.a(x).squeeze(-1).masked_fill(~m, -1e9); w = torch.softmax(w, 1)
        return s.cls(s.drop((x * w.unsqueeze(-1)).sum(1)))

def pad_batch(seqs, idx):
    T = max(len(seqs[i]) for i in idx)
    B = len(idx); D = seqs[idx[0]].shape[1]
    x = np.zeros((B, T, D), np.float32); m = np.zeros((B, T), bool)
    for k, i in enumerate(idx):
        s = seqs[i]; x[k, :len(s)] = s; m[k, :len(s)] = True
    return torch.from_numpy(x).to(DEV), torch.from_numpy(m).to(DEV)

EPOCHS = 400; LOSSF = nn.MSELoss()  # MSE-to-multihot == same objective as the ridge -> pure capacity test

def train_mlp(Xtr, Ytr, Xde, mu, sd):
    n = len(Xtr); vi = int(n * 0.9)
    Xt = torch.from_numpy(((Xtr - mu) / sd).astype(np.float32)).to(DEV)
    Yt = torch.from_numpy(Ytr).to(DEV)
    net = MLP(Xtr.shape[1], 512, NCLS).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    Xde_t = torch.from_numpy(((Xde - mu) / sd).astype(np.float32)).to(DEV)
    best, best_S = -1, None
    for ep in range(EPOCHS):
        net.train(); perm = torch.randperm(vi, device=DEV)
        for b in range(0, vi, 512):
            bi = perm[b:b + 512]; opt.zero_grad()
            loss = LOSSF(net(Xt[bi]), Yt[bi]); loss.backward(); opt.step()
        sched.step()
        if ep % 15 == 14 or ep == EPOCHS - 1:
            net.eval()
            with torch.no_grad(): Sv = net(Xt[vi:]).cpu().numpy()
            vm, _ = macro_map(Sv, Ytr[vi:])
            if vm > best:
                best = vm
                with torch.no_grad(): best_S = net(Xde_t).cpu().numpy()
    return best_S

def train_attn(seq_tr, Ytr, seq_de, mu, sd):
    n = len(seq_tr); vi = int(n * 0.9)
    seq_tr = [((s - mu) / sd).astype(np.float32) for s in seq_tr]
    seq_de = [((s - mu) / sd).astype(np.float32) for s in seq_de]
    Yt = torch.from_numpy(Ytr).to(DEV)
    net = Attn(seq_tr[0].shape[1], NCLS).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    def infer(seqs):
        out = []; net.eval()
        with torch.no_grad():
            for b in range(0, len(seqs), 128):
                idx = list(range(b, min(b + 128, len(seqs))))
                x, m = pad_batch(seqs, idx); out.append(net(x, m).cpu().numpy())
        return np.concatenate(out, 0)
    best, best_S = -1, None
    for ep in range(EPOCHS):
        net.train(); order = list(range(vi)); random.shuffle(order)
        for b in range(0, vi, 128):
            idx = order[b:b + 128]; x, m = pad_batch(seq_tr, idx)
            opt.zero_grad(); loss = LOSSF(net(x, m), Yt[idx]); loss.backward(); opt.step()
        sched.step()
        if ep % 15 == 14 or ep == EPOCHS - 1:
            Sv = infer(seq_tr[vi:]); vm, _ = macro_map(Sv, Ytr[vi:])
            if vm > best: best = vm; best_S = infer(seq_de)
    return best_S

md = ["# W1: nonlinear / attentive probe — dev macro-mAP (higher = more gloss-decodable)\n",
      "Same cached features, target and metric as the linear ridge; three readouts of rising capacity.\n",
      "| Encoder | (L) linear ridge | (M) 2-layer MLP | (A) attention-pooled |",
      "|---|---|---|---|"]
print("Encoders:", [n for n, _ in ENCS], "device:", DEV)
res = {}
for name, d in ENCS:
    random.seed(0); np.random.seed(0); torch.manual_seed(0)  # identical subsample across encoders
    tr_fs = file_list(d, "train", TRAIN_SUB); de_fs = file_list(d, "dev")
    seq_tr, Ltr = load(tr_fs); seq_de, Lde = load(de_fs)
    Xtr = np.stack([s.mean(0) for s in seq_tr]).astype(np.float64)
    Xde = np.stack([s.mean(0) for s in seq_de]).astype(np.float64)
    Ytr, Yde = multihot(Ltr), multihot(Lde)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    S_l = ridge((Xtr - mu) / sd, Ytr, (Xde - mu) / sd)
    m_l, ng = macro_map(S_l, Yde)
    S_m = train_mlp(Xtr, Ytr, Xde, mu, sd); m_m, _ = macro_map(S_m, Yde)
    S_a = train_attn(seq_tr, Ytr, seq_de, mu.astype(np.float32), sd.astype(np.float32))
    m_a, _ = macro_map(S_a, Yde)
    res[name] = (m_l, m_m, m_a)
    md.append(f"| {name} | {m_l:.4f} | {m_m:.4f} | {m_a:.4f} |")
    print(f"[{name}] linear={m_l:.4f} mlp={m_m:.4f} attn={m_a:.4f}  (glosses={ng})")

# gap summary
if "SignRep" in res and "Kinetics" in res:
    sr, kn = res["SignRep"], res["Kinetics"]
    md.append("\n**SignRep − Kinetics gap by probe:** "
              f"linear {sr[0]-kn[0]:+.4f} ({sr[0]/kn[0]:.2f}x), "
              f"MLP {sr[1]-kn[1]:+.4f} ({sr[1]/kn[1]:.2f}x), "
              f"attention {sr[2]-kn[2]:+.4f} ({sr[2]/kn[2]:.2f}x). "
              "Gap persisting (or widening) under higher-capacity probes => not a linear-probe artifact.")
    ok = all(res[e][1] >= 0.9 * res[e][0] and res[e][2] >= 0.9 * res[e][0] for e in res)
    md.append(("\n**VALIDITY: OK** — nonlinear probes reach >=90% of the linear ridge, so this is a fair capacity test."
               if ok else
               "\n**VALIDITY: UNTRUSTWORTHY** — a nonlinear probe fell below the linear ridge (underfit/overfit); "
               "do NOT report; retune before using."))
open(f"{P}/results/mech_probe_nonlinear_out.md", "w", encoding="utf-8").write("\n".join(md))
print("\n=== RESULTS ===\n" + "\n".join(md))
