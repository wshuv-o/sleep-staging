import glob, json, os, queue, random, sys, threading, time, zlib
import numpy as np, torch, torch.nn as nn
from scipy.signal import resample_poly
from sklearn.metrics import accuracy_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import types
_c = types.ModuleType("stroke_data"); _c.DUP, _c.DATA, _c.FOLDS = {28}, {}, []
sys.modules["stroke_data"] = _c
import run_psg_models as R

name, OUT, HOURS, DIRS = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4].split(",")
EVAL_MIN = float(os.environ.get("PRE_EVAL_MIN", "25")); NVAL = int(os.environ.get("PRE_NVAL", "30"))
WORKERS = int(os.environ.get("PRE_WORKERS", "3")); CACHE = int(os.environ.get("PRE_CACHE", "16"))
os.makedirs(OUT, exist_ok=True); T0 = time.time(); DEV = R.DEV
def log(*a): print("[%6.1f min]" % ((time.time() - T0) / 60), *a, flush=True)

files = sorted(f for d in DIRS for f in glob.glob(os.path.join(d, "**", "*.npz"), recursive=True) if "convert_log" not in f)
rs = random.Random(100); order = files[:]; rs.shuffle(order)
n_val = max(2, len(order) // 20) if len(order) > 4 else 1
val_files, tr_files = sorted(order[:n_val]), sorted(order[n_val:]) or sorted(order[:1])
json.dump(dict(train=tr_files, val=val_files), open(os.path.join(OUT, "split_%s.json" % name), "w"), indent=1)
log(name, "nights: train %d, held-out %d" % (len(tr_files), len(val_files)))

HI, ECG, FLOW, THO, ABD = [2, 3, 4, 5, 6, 7, 13], 12, 10, 8, 9


def conv(f):
    z = np.load(f); shape = tuple(int(v) for v in z["shape"]); y = z["y"].astype(np.int64)
    x = np.frombuffer(zlib.decompress(z["xz"].tobytes()), np.uint8).reshape(2, -1).T.copy().view(np.float16).reshape(shape)
    n = shape[0]; x = np.clip(x.astype(np.float32), -20, 20)
    hi = x[:, HI].transpose(1, 0, 2).reshape(7, -1)
    hi = resample_poly(hi, 25, 32, axis=1)[:, :n * 3000].reshape(7, n, 3000).transpose(1, 0, 2)
    lo = x[:, [ECG, FLOW, THO, ABD]].transpose(1, 0, 2).reshape(4, -1)
    lo = np.concatenate([lo, lo[2:3] + lo[3:4]], 0)
    lo = resample_poly(lo, 25, 128, axis=1)[:, :n * 750].reshape(5, n, 750).transpose(1, 0, 2)
    lo = np.concatenate([lo, np.zeros((n, 2, 750), np.float32)], 1)
    out = np.concatenate([hi, np.repeat(lo, 4, axis=2)], 1)
    out = (out - out.mean((0, 2), keepdims=True)) / (out.std((0, 2), keepdims=True) + 1e-6)
    return torch.from_numpy(np.nan_to_num(out).astype(np.float16)), y


L, bs = R.SEQ[name], R.BS[name]
q, pool = queue.Queue(maxsize=4), []
def producer(k):
    r = random.Random(1000 + k)
    while True:
        f = r.choice(tr_files)
        try:
            x, y = conv(f)
        except Exception as e:
            print("load fail", os.path.basename(f), type(e).__name__, str(e)[:100], flush=True); continue
        if (y >= 0).sum() >= L: q.put((x, y))
for k in range(WORKERS): threading.Thread(target=producer, args=(k,), daemon=True).start()
while len(pool) < min(CACHE, len(tr_files)): pool.append(q.get())
log("pool ready", len(pool))

vsub = [val_files[int(i)] for i in np.linspace(0, len(val_files) - 1, min(NVAL, len(val_files))).round()]
vdata = {}
for i, f in enumerate(sorted(set(vsub))): vdata[i] = conv(f)
log("held-out nights for checkpoint selection:", len(vdata))

cnt = np.zeros(5)
for f in random.Random(5).sample(tr_files, min(400, len(tr_files))):
    yy = np.load(f)["y"]; cnt += np.bincount(yy[yy >= 0], minlength=5)[:5]
log("train epochs per stage", cnt.astype(int).tolist())
torch.manual_seed(42); np.random.seed(42); random.seed(42)
model = R.BUILD[name]().to(DEV)
npar = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=float(os.environ.get("PSG_LR", "1e-3")), weight_decay=1e-4)
ce = nn.CrossEntropyLoss(weight=torch.tensor((cnt.sum() / np.maximum(cnt, 1)) ** 0.5, dtype=torch.float32, device=DEV), ignore_index=-1)
scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
log(name, "params %.2fM, L %d, bs %d, budget %.1f h" % (npar / 1e6, L, bs, HOURS))


def window(x, y):
    n = len(y)
    if n <= L: i = 0
    else:
        for _ in range(10):
            i = random.randint(0, n - L)
            if (y[i:i + L] >= 0).mean() >= 0.5: break
    xs, ys = x[i:i + L], y[i:i + L]
    if len(ys) < L:
        xs = torch.cat([xs, torch.zeros(L - len(ys), R.NCH, R.SAMP, dtype=xs.dtype)]); ys = np.concatenate([ys, np.full(L - len(ys), -1)])
    return xs, ys


def held_out():
    P = R.probs(model, vdata, list(vdata), L, bs * 2)
    yt = np.concatenate([vdata[s][1] for s in vdata]); yp = np.concatenate([P[s].argmax(1) for s in vdata]); m = yt >= 0
    return 100 * accuracy_score(yt[m], yp[m])


best, step, tl, nl, last_eval, hist = -1.0, 0, 0.0, 0, time.time(), []
while True:
    if not q.empty(): pool[random.randrange(len(pool))] = q.get()
    model.train()
    b = [window(*random.choice(pool)) for _ in range(bs)]
    xb = torch.stack([u[0] for u in b]).to(DEV).float(); yb = torch.tensor(np.stack([u[1] for u in b]), device=DEV)
    opt.zero_grad()
    with torch.amp.autocast("cuda", enabled=DEV == "cuda"):
        loss = ce(model(xb).float().reshape(-1, 5), yb.reshape(-1))
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(model.parameters(), 5.0); scaler.step(opt); scaler.update()
    step += 1; tl += float(loss); nl += 1
    done = time.time() - T0 > HOURS * 3600
    if time.time() - last_eval > EVAL_MIN * 60 or done:
        acc = held_out(); hist.append((step, tl / nl, acc))
        log("step %d loss %.3f held-out acc %.2f (%.0f sequences/min)" % (step, tl / nl, acc, nl * bs / ((time.time() - last_eval) / 60)))
        tl, nl, last_eval = 0.0, 0, time.time()
        if acc > best:
            best = acc; torch.save(model.state_dict(), os.path.join(OUT, "%s.pt" % name))
        json.dump(dict(model=name, params=npar, best_heldout_acc=best, hist=hist, n_train=len(tr_files), n_val=len(val_files),
                       n_val_eval=len(vdata)), open(os.path.join(OUT, "%s_pre.json" % name), "w"), indent=1)
    if done: break
log("PREDONE", name, "best held-out %.2f" % best)
