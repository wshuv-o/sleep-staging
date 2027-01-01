import argparse, copy, ctypes, gc, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("STROKE_MODEL_DIR", os.path.join(HERE, "..", "common", "model")))
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score

from data import DEV, MODALITY, patient
import grouped_folds

ap = argparse.ArgumentParser(allow_abbrev=False)
ap.add_argument("fold", type=int)
ap.add_argument("--init", default="", help="pretrained encoder checkpoint (best.pt with arch.json beside it)")
ap.add_argument("--tag", default="ft_e1f_all")
ap.add_argument("--passes", type=int, default=8)
ap.add_argument("--bs", type=int, default=1)
ap.add_argument("--L", type=int, default=60)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--ft-lr", default="1e-4,2e-5,1e-5", help="maximum lr of head, staging layers, encoder")
ap.add_argument("--test", action="store_true", help="also save test predictions of the fine-tuned network")
ap.add_argument("--cache-from-weights", metavar="PATH", help="export features from these fine-tuned weights")
ap.add_argument("--cache", default="", help="with --cache-from-weights: output directory .../foldK")
ap.add_argument("--cache-test", action="store_true", help="with --cache-from-weights: add the test nights to an existing cache")
ap.add_argument("--probe", action="store_true", help="20 training steps (or one exported night), to check speed and memory")
a = ap.parse_args()
FTLR = [float(v) for v in a.ft_lr.split(",")]
EXPORT = bool(a.cache_from_weights)
if EXPORT and not a.cache:
    ap.error("--cache-from-weights needs --cache .../foldK")
if not EXPORT and not a.init:
    ap.error("fine-tuning needs --init (pretrained encoder)")
if EXPORT and (os.environ.get("CUDA_VISIBLE_DEVICES") == "-1" or not torch.cuda.is_available()):
    DEV = "cpu"

import stroke_data as C

L = a.L
torch.manual_seed(a.seed)
rng = np.random.RandomState(a.seed)
if DEV == "cuda":
    torch.cuda.set_per_process_memory_fraction(0.9)
OUT = os.environ.get("SFM_OUT_ROOT", HERE) + "/%s/fold%d" % (a.tag, a.fold)

va, tr, te = grouped_folds.split(C.SUBS, a.fold)
print("patient-grouped fold %d: train %d val %d test %d" % (a.fold, len(tr), len(va), len(te)), flush=True)
if EXPORT:
    nights = te if a.cache_test else tr + va
    if a.probe:
        nights = nights[:1]
    data = {s: patient(s) for s in nights}
else:
    data = {s: patient(s) for s in (tr if a.probe else tr + va + (te if a.test else []))}

DROP11 = os.environ.get("SFM_DROP11") == "1"
DROP_SLOTS, DROP_SIDE = [0, 1, 11], [188, 189, 190, 191, 192, 193, 200]
class _Zx:
    def __init__(self, x): self.x = x
    def __len__(self): return len(self.x)
    @property
    def shape(self): return self.x.shape
    def __getitem__(self, i):
        v = np.array(self.x[i]); v[..., DROP_SLOTS, :] = 0; return v
if DROP11:
    for _s in list(data):
        _x, _y, _p = data[_s]
        _p = np.array(_p, bool).copy(); _p[DROP_SLOTS] = False
        data[_s] = (_Zx(_x), _y, _p)
    print("DROP11 on: slots", DROP_SLOTS, "forced absent for", len(data), "nights", flush=True)

SIDE, RESP = {}, {}
for s in data:
    if len(C.DATA[s][2]) != len(data[s][1]):
        raise ValueError(f"Feature label mismatch for SN{s}")
    SIDE[s] = np.concatenate([C.DATA[s][0], C.DATA[s][1]], 1).astype(np.float32)
    RESP[s] = C.DATA[s][3].astype(np.float32)
if DROP11:
    for _s in SIDE:
        SIDE[_s][:, DROP_SIDE] = 0
    print("DROP11 on: SIDE columns", DROP_SIDE, "zeroed", flush=True)
C.DATA.clear()
gc.collect()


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


def trim():
    if os.name == "nt":
        ctypes.windll.kernel32.K32EmptyWorkingSet(ctypes.c_void_p(-1))


from our_model import PerModSleepFMStager, scratch_model

if EXPORT:
    sfm0 = PerModSleepFMStager(n_chans=14, n_outputs=5, sfreq=128, n_times=20 * 3840, channel_modalities=MODALITY)
    model = Joint(sfm0, SIDE[next(iter(SIDE))].shape[1]).to(DEV)
    w = torch.load(a.cache_from_weights, map_location="cpu", weights_only=True)
    if any(k.startswith("sfm.") for k in w):
        model.load_state_dict(w, strict=True)
    else:
        model.sfm.load_state_dict(w, strict=True)
    print("Loaded", a.cache_from_weights, "on", DEV, flush=True)
    os.makedirs(a.cache, exist_ok=a.cache_test)
    model.eval()
    if not a.cache_test:
        json.dump(dict(tr=tr, va=va, te=te, fold=a.fold, L=L), open(a.cache + "/split.json", "w"))
    for s_ in data:
        x_, y_, pres_ = data[s_]; n_ = len(y_); L_ = min(L, n_)
        pr_ = torch.from_numpy(pres_)[None].to(DEV)
        Fs, Os, c_ = None, None, np.zeros((n_, 1), np.float32)
        with torch.no_grad():
            for i in sorted(set(list(range(0, n_ - L_ + 1, L_ // 2)) + [n_ - L_])):
                w_ = torch.from_numpy(np.array(x_[i:i + L_], np.float32))[None].to(DEV)
                with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                    f_ = model.sfm(w_.transpose(1, 2).reshape(1, 14, L_ * 3840), return_features=True, ch_mask=pr_)["features"]
                    f_ = f_.reshape(1, L_, 6, -1).mean(2)
                    o_ = model.sfm.final_layer(f_)
                f_, o_ = f_.float()[0].cpu().numpy(), o_.float()[0].cpu().numpy()
                if Fs is None:
                    Fs, Os = np.zeros((n_, f_.shape[1]), np.float32), np.zeros((n_, 5), np.float32)
                Fs[i:i + L_] += f_; Os[i:i + L_] += o_; c_[i:i + L_] += 1
        np.savez(a.cache + "/SN%d.npz" % s_, f=(Fs / c_).astype(np.float16), own=(Os / c_).astype(np.float32),
                 side=SIDE[s_].astype(np.float16), resp=RESP[s_].astype(np.float32), y=np.asarray(y_, np.int64))
        trim()
    print("CACHED fold %d: %d nights -> %s" % (a.fold, len(data), a.cache), flush=True)
    sys.exit()

A = np.ones((5, 5))
pi = np.ones(5)
for s in tr:
    v = data[s][1]
    pi[v[0]] += 1
    np.add.at(A, (v[:-1], v[1:]), 1)
A_log, pi_log = np.log(A / A.sum(1, keepdims=True)), np.log(pi / pi.sum())
pw = torch.tensor(float(np.sqrt(1 / np.mean(np.concatenate([RESP[s] for s in tr])) - 1)), device=DEV)


def batches():
    w = []
    for s in tr:
        n = len(data[s][1])
        off = rng.randint(0, L)
        w += [(s, min(i, n - L)) for i in range(off - L + 1 if off else 0, n, L)]
    w = [(s, max(i, 0)) for s, i in w]
    rng.shuffle(w)
    return [w[i:i + a.bs] for i in range(0, len(w) - a.bs + 1, a.bs)]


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
    sd = torch.from_numpy(np.stack([SIDE[s][i:i + L] for s, i in batch])).to(DEV)
    q = torch.from_numpy(np.stack([RESP[s][i:i + L] for s, i in batch])).to(DEV)
    yt = torch.from_numpy(y[:, 1:] != y[:, :-1]).to(DEV).float()
    y = torch.from_numpy(y).to(DEV).reshape(-1)
    out, own, resp = model(torch.from_numpy(x).to(DEV), torch.from_numpy(present).to(DEV), sd)

    def ce(v):
        return F.cross_entropy(v.reshape(-1, 5), y, label_smoothing=0.1)

    trans = 0.3 * F.binary_cross_entropy_with_logits(model.trans_out[:, 1:], yt, pos_weight=torch.tensor(5.0, device=DEV))
    return ce(out) + 0.3 * ce(own) + trans + 0.3 * F.binary_cross_entropy_with_logits(resp, q, pos_weight=pw)


@torch.no_grad()
def predict(model, s):
    model.eval()
    x, y, present = data[s]
    n = len(y)
    pr = torch.from_numpy(present)[None].to(DEV)
    P, c = np.zeros((n, 6), np.float32), np.zeros((n, 1), np.float32)
    Lw = min(L, n)
    for i in sorted(set(list(range(0, n - Lw + 1, Lw // 2)) + [n - Lw])):
        w = torch.from_numpy(np.array(x[i:i + Lw], np.float32))[None].to(DEV)
        with torch.autocast("cuda", dtype=torch.float16):
            o, _, q = model(w, pr, torch.from_numpy(SIDE[s][i:i + Lw])[None].to(DEV))
        P[i:i + Lw] += torch.cat([o.float().softmax(-1), q.float().sigmoid()[..., None]], -1)[0].cpu().numpy()
        c[i:i + Lw] += 1
    return P / c


def score(model, subs):
    Y, R, H, P, Q = [], [], [], {}, {}
    for s in subs:
        p = predict(model, s)
        Q[s], p = p[:, 5], p[:, :5]
        y = data[s][1]
        Y.append(y); R.append(p.argmax(1))
        H.append(np.asarray(C.hmm(A_log, pi_log, np.log(p + 1e-8))))
        P[s], P["R%d" % s] = p, Q[s]
        trim()
    y, raw, h = map(np.concatenate, (Y, R, H))
    f = f1_score(y, raw, average=None, labels=range(5), zero_division=0)
    auc = float(roc_auc_score(np.concatenate([RESP[s] for s in subs]), np.concatenate([Q[s] for s in subs])))
    return dict(auc=auc, acc=100 * float((raw == y).mean()), acc_hmm=100 * float((h == y).mean()),
                mf1=float(f.mean()), f1=[float(v) for v in f]), P


sfm0, arch = scratch_model(a.init, MODALITY, DEV)
assert arch == "permod", arch
sfm0.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False), strict=True)
print("encoder weights from", a.init, flush=True)
model = Joint(sfm0, SIDE[tr[0]].shape[1]).to(DEV)

STG = ("sfm.staging_head", "sfm.final_layer")
new = [p for n, p in model.named_parameters() if not n.startswith("sfm.")]
stg = [p for n, p in model.named_parameters() if n.startswith(STG)]
enc = [p for n, p in model.named_parameters() if n.startswith("sfm.") and not n.startswith(STG)]
opt = torch.optim.AdamW([{"params": new, "lr": FTLR[0]}, {"params": stg, "lr": FTLR[1]}, {"params": enc, "lr": FTLR[2]}], weight_decay=0.05)
per_pass = len(batches())
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=FTLR, total_steps=per_pass * a.passes + 10, pct_start=0.1)
scaler = torch.amp.GradScaler("cuda")
ema = copy.deepcopy(model).eval()
live_buffers = dict(model.named_buffers())
ema_bn_pairs = [(dest, live_buffers[key]) for key, dest in ema.named_buffers()
                if key.endswith((".running_mean", ".running_var", ".num_batches_tracked"))]


@torch.no_grad()
def ema_step(d=0.998):
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p, 1 - d)
    for dest, src in ema_bn_pairs:
        dest.copy_(src)


print("fold %d: train %d val %d test %d patients, %d steps per pass" % (a.fold, len(tr), len(va), len(te), per_pass), flush=True)
best, state, bad, start = -1.0, None, 0, 0
CKPT = OUT + "/resume.pt"
os.makedirs(OUT, exist_ok=True)
if os.path.exists(CKPT) and not a.probe:
    k = torch.load(CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(k["model"]); opt.load_state_dict(k["opt"]); sched.load_state_dict(k["sched"])
    scaler.load_state_dict(k["scaler"]); rng.set_state(k["rng"])
    ema.load_state_dict(k["ema"])
    best, state, bad, start = k["best"], k["state"], k["bad"], k["ep"]
    print("resumed after pass %d" % start, flush=True)
for ep in range(start, a.passes):
    if bad >= 3:
        break
    model.train()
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
        scaler.step(opt)
        scaler.update()
        sched.step()
        ema_step()
        tot += float(loss.detach())
        n += 1
        if n % 50 == 0:
            trim()
        if a.probe and n == 20:
            print("probe: %.2f s/step, est %.1f min per pass" % ((time.time() - t0) / n, (time.time() - t0) / n * per_pass / 60), flush=True)
            sys.exit()
    m, _ = score(ema, va)
    print("pass %d loss %.3f val acc %.2f (hmm %.2f) mf1 %.3f resp AUC %.3f [%.1f min]"
          % (ep + 1, tot / n, m["acc"], m["acc_hmm"], m["mf1"], m["auc"], (time.time() - t0) / 60), flush=True)
    if m["acc"] > best:
        best, state, bad = m["acc"], copy.deepcopy({k: v.cpu() for k, v in ema.state_dict().items()}), 0
    else:
        bad += 1
    torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                    scaler=scaler.state_dict(), rng=rng.get_state(), best=best, state=state, bad=bad, ep=ep + 1), CKPT + ".tmp")
    os.replace(CKPT + ".tmp", CKPT)
model.load_state_dict(state)
torch.save(state, OUT + "/weights.pt")
mv, V = score(model, va)
np.savez_compressed(OUT + "/val_probs.npz", **{"SN%d" % s: V[s] for s in va}, **{"RSN%d" % s: V["R%d" % s] for s in va})
mt = None
if a.test:
    mt, P = score(model, te)
    np.savez_compressed(OUT + "/test_probs.npz", A_log=A_log, pi_log=pi_log,
                        **{"SN%d" % s: P[s] for s in te}, **{"RSN%d" % s: P["R%d" % s] for s in te})
json.dump(dict(va=mv, te=mt), open(OUT + "/result.json", "w"), indent=1)
print("RESULT fold %d  val %.2f mf1 %.3f (%s)" % (a.fold, mv["acc"], mv["mf1"], "test saved" if a.test else "validation only"), flush=True)
if os.path.exists(CKPT):
    os.remove(CKPT)
