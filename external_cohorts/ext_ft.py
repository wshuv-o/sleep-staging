import copy, glob, json, os, sys, time
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import f1_score

fold, DATA, OUTR, INIT, CACHER = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
QUICK = os.environ.get("EXT_QUICK") == "1"
DEV = "cuda"; L = 60; PASSES = 1 if QUICK else 8; SEED = 7; BS = 1
FTLR = [1e-4, 2e-5, 1e-5]
torch.manual_seed(SEED); rng = np.random.RandomState(SEED)
OUT = "%s/fold%d" % (OUTR, fold); os.makedirs(OUT, exist_ok=True)
CACHE = "%s/fold%d" % (CACHER, fold)

subs = sorted(int(os.path.basename(p)[2:5]) for p in glob.glob(DATA + "/SN*_meta.npz"))
SUBJ = {k: int(np.load("%s/SN%03d_meta.npz" % (DATA, k))["subj"]) for k in subs}
us = sorted(set(SUBJ.values()))
r = np.random.RandomState(42); s_ = list(us); r.shuffle(s_)
folds = [s_[i::10] for i in range(10)]
te_s = folds[fold]; tr_s = [x for j, f in enumerate(folds) if j != fold for x in f]
r = np.random.RandomState(100 + fold); r.shuffle(tr_s)
nv = max(10, len(tr_s) // 9) if len(tr_s) >= 40 else max(2, len(tr_s) // 9)
va_s, tr_s = tr_s[:nv], tr_s[nv:]
pick = lambda S: [k for k in subs if SUBJ[k] in S]
te, va, tr = pick(te_s), pick(va_s), pick(tr_s)
print("fold %d: train %d val %d test %d nights" % (fold, len(tr), len(va), len(te)), flush=True)


if not te:
    print("EMPTY FOLD %d: no test subjects, skipped" % fold, flush=True); sys.exit(0)


class Expand:
    def __init__(self, xc, present):
        self.xc, self.ix = xc, np.flatnonzero(present)
    def __len__(self):
        return len(self.xc)
    def __getitem__(self, k):
        v = np.asarray(self.xc[k], np.float32)
        out = np.zeros(v.shape[:-2] + (14, v.shape[-1]), np.float32); out[..., self.ix, :] = v
        return out


def night(k):
    m = np.load("%s/SN%03d_meta.npz" % (DATA, k)); pres = m["present"].astype(bool)
    p = "%s/SN%03d_x.npy" % (DATA, k)
    x = np.load(p, mmap_mode="r") if os.path.exists(p) else Expand(np.load("%s/SN%03d_xc.npy" % (DATA, k), mmap_mode="r"), pres)
    return x, m["y"].astype(np.int64), pres, m["side"].astype(np.float32)


data = {k: night(k) for k in tr + va + te}
n_side = data[tr[0]][3].shape[1]

sys.path.insert(0, os.environ.get("CODE", os.path.dirname(os.path.abspath(__file__))))
from our_model import scratch_model
MODALITY = ["BAS"] * 8 + ["RESP"] * 4 + ["EKG", "EMG"]
sfm0, arch = scratch_model(INIT, MODALITY, DEV)
assert arch == "permod", arch
sfm0.load_state_dict(torch.load(INIT, map_location="cpu", weights_only=False), strict=True)
print("scratch model, all weights from", INIT, flush=True)


class Joint(torch.nn.Module):
    def __init__(self, sfm, n_side, d=128):
        super().__init__()
        nn = torch.nn
        self.sfm = sfm
        self.side = nn.Sequential(nn.Linear(n_side * 2, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, d), nn.LayerNorm(d))
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(0.3)
        self.lstm = nn.LSTM(2 * d, d, batch_first=True, bidirectional=True)
        self.stage, self.resp = nn.Linear(2 * d, 5), nn.Linear(2 * d, 1)
        self.trans = nn.Linear(2 * d, 1)

    def forward(self, x, present, side):
        b, n = x.shape[:2]
        f = self.sfm(x.transpose(1, 2).reshape(b, 14, n * 3840), return_features=True, ch_mask=present)["features"]
        f = f.reshape(b, n, 6, -1).mean(2)
        own = self.sfm.final_layer(f)
        dv = torch.cat([torch.zeros_like(side[:, :1]), side[:, 1:] - side[:, :-1]], 1)
        sv = self.side(torch.cat([side, dv], -1))
        h = self.drop(self.lstm(self.drop(torch.cat([self.norm(f), sv], -1)))[0])
        self.trans_out = self.trans(h)[..., 0]
        return own + self.stage(h), own, self.resp(h)[..., 0]


model = Joint(sfm0, n_side).to(DEV)
_stg = ("sfm.staging_head", "sfm.final_layer")
for p_ in model.parameters():
    p_.requires_grad = True
new = [p_ for n_, p_ in model.named_parameters() if not n_.startswith("sfm.")]
stg = [p_ for n_, p_ in model.named_parameters() if n_.startswith(_stg)]
enc = [p_ for n_, p_ in model.named_parameters() if n_.startswith("sfm.") and not n_.startswith(_stg)]
opt = torch.optim.AdamW([{"params": new, "lr": FTLR[0]}, {"params": stg, "lr": FTLR[1]}, {"params": enc, "lr": FTLR[2]}], weight_decay=0.05)


def batches():
    w = []
    for s in tr:
        y = data[s][1]; n = len(y)
        off = rng.randint(0, L)
        w += [(s, min(i, n - L)) for i in range(off - L + 1 if off else 0, n, L)]
    w = [(s, max(i, 0)) for s, i in w]
    w = [(s, i) for s, i in w if (data[s][1][i:i + L] >= 0).any()]
    rng.shuffle(w)
    return [w[i:i + BS] for i in range(0, len(w) - BS + 1, BS)]


def step_loss(model, batch):
    x = np.stack([np.array(data[s][0][i:i + L], np.float32) for s, i in batch])
    y = np.stack([data[s][1][i:i + L] for s, i in batch])
    present = np.stack([data[s][2] for s, _ in batch]).copy()
    for k in range(len(batch)):
        if rng.rand() < 0.2:
            present[k, :2] = False
        if rng.rand() < 0.3:
            on = np.flatnonzero(present[k])
            if len(on) > 4:
                present[k, rng.choice(on)] = False
    x *= np.exp(rng.normal(0, 0.1, (len(batch), 1, 14, 1))).astype(np.float32)
    sd = torch.from_numpy(np.stack([data[s][3][i:i + L] for s, i in batch])).to(DEV)
    tv = torch.from_numpy((y[:, 1:] >= 0) & (y[:, :-1] >= 0)).to(DEV)
    yt = torch.from_numpy(y[:, 1:] != y[:, :-1]).to(DEV).float()
    y = torch.from_numpy(y).to(DEV).reshape(-1)
    out, own, _ = model(torch.from_numpy(x).to(DEV), torch.from_numpy(present).to(DEV), sd)
    ce = lambda v: F.cross_entropy(v.reshape(-1, 5), y, ignore_index=-1, label_smoothing=0.1)
    loss = ce(out) + 0.3 * ce(own)
    if tv.any():
        loss = loss + 0.3 * F.binary_cross_entropy_with_logits(model.trans_out[:, 1:][tv], yt[tv], pos_weight=torch.tensor(5.0, device=DEV))
    return loss


@torch.no_grad()
def predict(model, s):
    model.eval()
    x, y, present, side = data[s]
    n = len(y); pr = torch.from_numpy(present)[None].to(DEV)
    P, c = np.zeros((n, 5), np.float32), np.zeros((n, 1), np.float32)
    Ln = min(L, n)
    for i in sorted(set(list(range(0, n - Ln + 1, Ln // 2)) + [n - Ln])):
        w = torch.from_numpy(np.array(x[i:i + Ln], np.float32))[None].to(DEV)
        with torch.autocast("cuda", dtype=torch.float16):
            o, _, _ = model(w, pr, torch.from_numpy(side[i:i + Ln])[None].to(DEV))
        P[i:i + Ln] += o.float().softmax(-1)[0].cpu().numpy(); c[i:i + Ln] += 1
    return P / c


def score(model, subs):
    P = {s: predict(model, s) for s in subs}
    y = np.concatenate([data[s][1] for s in subs]); h = np.concatenate([P[s].argmax(1) for s in subs]); ok = y >= 0
    f = f1_score(y[ok], h[ok], average=None, labels=range(5), zero_division=0)
    return dict(acc=100 * float((h[ok] == y[ok]).mean()), mf1=float(f.mean()), f1=[float(v) for v in f]), P


per_pass = len(batches())
if QUICK:
    per_pass = min(per_pass, 20)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=FTLR, total_steps=per_pass * PASSES + 10, pct_start=0.1)
scaler = torch.amp.GradScaler("cuda")
ema = copy.deepcopy(model).eval()
live = dict(model.named_buffers())
ema_bn = [(d_, live[k_]) for k_, d_ in ema.named_buffers() if k_.endswith((".running_mean", ".running_var", ".num_batches_tracked"))]


@torch.no_grad()
def ema_step(d=0.998):
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p, 1 - d)
    for d_, s_ in ema_bn:
        d_.copy_(s_)


print("fold %d: %d steps per pass" % (fold, per_pass), flush=True)
best, state, bad = -1.0, None, 0
for ep in range(PASSES):
    if bad >= 3:
        break
    model.train(); model.sfm.train()
    for b_ in model.sfm.modules():
        if isinstance(b_, torch.nn.modules.batchnorm._BatchNorm):
            b_.eval()
    t0, tot, n = time.time(), 0.0, 0
    for batch in batches()[:per_pass]:
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = step_loss(model, batch)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step(); ema_step()
        tot += float(loss.detach()); n += 1
    m, _ = score(ema, va)
    print("pass %d loss %.3f val acc %.2f mf1 %.3f [%.1f min]" % (ep + 1, tot / max(n, 1), m["acc"], m["mf1"], (time.time() - t0) / 60), flush=True)
    if m["acc"] > best:
        best, state, bad = m["acc"], copy.deepcopy({k: v.cpu() for k, v in ema.state_dict().items()}), 0
    else:
        bad += 1
model.load_state_dict(state)
torch.save(state, OUT + "/weights.pt")
mv, V = score(model, va)
np.savez_compressed(OUT + "/val_probs.npz", **{"SN%d" % s: V[s] for s in va}, **{"Y%d" % s: data[s][1] for s in va})
json.dump(dict(va=mv, tr=tr, va_n=va, te=te), open(OUT + "/result.json", "w"), indent=1)
print("FTVAL fold %d val %.2f mf1 %.3f" % (fold, mv["acc"], mv["mf1"]), flush=True)

os.makedirs(CACHE, exist_ok=True)
json.dump(dict(tr=tr, va=va, te=te, src=OUT + "/weights.pt", fold=fold, L=L), open(CACHE + "/split.json", "w"))
model.eval()
for s in tr + va + te:
    x, y, present, side = data[s]; n = len(y); Ln = min(L, n); pr = torch.from_numpy(present)[None].to(DEV)
    Fs, Os, c = None, None, np.zeros((n, 1), np.float32)
    with torch.no_grad():
        for i in sorted(set(list(range(0, n - Ln + 1, Ln // 2)) + [n - Ln])):
            w = torch.from_numpy(np.array(x[i:i + Ln], np.float32))[None].to(DEV)
            with torch.autocast("cuda", dtype=torch.float16):
                f = model.sfm(w.transpose(1, 2).reshape(1, 14, Ln * 3840), return_features=True, ch_mask=pr)["features"]
                f = f.reshape(1, Ln, 6, -1).mean(2); o = model.sfm.final_layer(f)
            f, o = f.float()[0].cpu().numpy(), o.float()[0].cpu().numpy()
            if Fs is None:
                Fs, Os = np.zeros((n, f.shape[1]), np.float32), np.zeros((n, 5), np.float32)
            Fs[i:i + Ln] += f; Os[i:i + Ln] += o; c[i:i + Ln] += 1
    np.savez(CACHE + "/SN%d.npz" % s, f=(Fs / c).astype(np.float16), own=(Os / c).astype(np.float32), side=side.astype(np.float16), y=y)
print("CACHED fold %d: %d nights" % (fold, len(tr + va + te)), flush=True)
