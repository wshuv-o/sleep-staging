import argparse, glob, json, os, queue, random, sys, threading, time, zlib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "stroke_model"))
import numpy as np
import torch
import torch.nn.functional as F
from our_model import PerModSleepFMStager

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--init", default="", help="warm start from our own checkpoint (fresh optimizer)")
ap.add_argument("--steps", type=int, default=40000)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--L", type=int, default=20)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--warmup", type=int, default=1000)
ap.add_argument("--eval", type=int, default=2000)
ap.add_argument("--cache", type=int, default=24)
ap.add_argument("--workers", type=int, default=3)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--probe", action="store_true")
ap.add_argument("--hours", type=float, default=11.0)
a = ap.parse_args()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MODALITY = ["BAS"] * 8 + ["RESP"] * 4 + ["EKG", "EMG"]
EP = 3840
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
os.makedirs(a.out, exist_ok=True)

files = sorted(f for d in a.data.split(",") for f in glob.glob(os.path.join(d, "**", "*.npz"), recursive=True)
               if "convert_log" not in f)
rs = random.Random(100)
order = files[:]; rs.shuffle(order)
n_val = max(2, len(order) // 20) if len(order) > 4 else 1
val_files, tr_files = sorted(order[:n_val]), sorted(order[n_val:]) or sorted(order[:1])
print("nights: train %d, held-out %d" % (len(tr_files), len(val_files)), flush=True)
json.dump(dict(train=tr_files, val=val_files), open(os.path.join(a.out, "split.json"), "w"), indent=1)


def load(f):
    z = np.load(f)
    shape = tuple(int(v) for v in z["shape"])
    x = np.frombuffer(zlib.decompress(z["xz"].tobytes()), np.uint8).reshape(2, -1).T.copy().view(np.float16).reshape(shape)
    np.clip(x, -20, 20, out=x)
    return x, z["y"].astype(np.int64), z["present"].astype(bool)


pool, lock, q = [], threading.Lock(), queue.Queue(maxsize=2)
def producer(k):
    r = random.Random(a.seed * 100 + k)
    while True:
        f = r.choice(tr_files)
        try:
            x, y, pr = load(f)
        except Exception as e:
            print("load fail", os.path.basename(f), type(e).__name__, flush=True); continue
        if (y >= 0).sum() < a.L: continue
        q.put((x, y, pr))
for k in range(a.workers):
    threading.Thread(target=producer, args=(k,), daemon=True).start()
def refresh(n=1):
    for _ in range(n):
        item = q.get()
        with lock:
            if len(pool) < a.cache: pool.append(item)
            else: pool[random.randrange(len(pool))] = item
while len(pool) < min(a.cache, len(tr_files)):
    refresh()


def batch():
    if not q.empty(): refresh()
    X, Y, P = [], [], []
    for _ in range(a.bs):
        x, y, pr = random.choice(pool)
        n = len(y)
        for _ in range(10):
            i = random.randint(0, n - a.L)
            if (y[i:i + a.L] >= 0).mean() >= 0.5: break
        pr = pr.copy()
        if random.random() < 0.2: pr[:2] = False
        if random.random() < 0.3:
            on = np.flatnonzero(pr)
            if len(on) > 4: pr[random.choice(on)] = False
        X.append(np.asarray(x[i:i + a.L], np.float32)); Y.append(y[i:i + a.L]); P.append(pr)
    X = np.stack(X) * np.exp(np.random.normal(0, 0.1, (a.bs, 1, 14, 1))).astype(np.float32)
    return torch.from_numpy(X), torch.from_numpy(np.stack(Y)), torch.from_numpy(np.stack(P))


def logits(model, x, pr):
    b, L = x.shape[:2]
    out = model(x.transpose(1, 2).reshape(b, 14, L * EP), ch_mask=pr)
    return out.transpose(1, 2).reshape(b, L, 6, 5).mean(2)


model = PerModSleepFMStager(n_chans=14, n_outputs=5, sfreq=128, n_times=a.L * EP, channel_modalities=MODALITY).to(DEV)
if a.init:
    model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)); print("warm start from", a.init, flush=True)
print("params %.2f M (trainable)" % (sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6), flush=True)
net = torch.nn.DataParallel(model) if DEV == "cuda" and torch.cuda.device_count() > 1 else model
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / a.warmup) * 0.5 * (1 + np.cos(np.pi * min(1, s / a.steps))))
scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
start, best = 0, -1.0
CK = os.path.join(a.out, "resume.pt")
if os.path.exists(CK) and not a.probe:
    k = torch.load(CK, map_location="cpu", weights_only=False)
    model.load_state_dict(k["model"]); opt.load_state_dict(k["opt"]); sched.load_state_dict(k["sched"])
    start, best = k["step"], k["best"]; print("resumed step", start, "best", best, flush=True)
if not a.probe:
    json.dump({"arch": "permod"}, open(os.path.join(a.out, "arch.json"), "w"))


@torch.no_grad()
def evaluate():
    model.eval()
    c = n = 0
    for f in val_files:
        x, y, pr = load(f)
        prt = torch.from_numpy(pr)[None].to(DEV)
        P = np.zeros((len(y), 5), np.float32); C = np.zeros((len(y), 1), np.float32)
        L = min(a.L, len(y))
        for i in sorted(set(list(range(0, len(y) - L + 1, L // 2)) + [len(y) - L])):
            w = torch.from_numpy(np.asarray(x[i:i + L], np.float32))[None].to(DEV)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                P[i:i + L] += logits(model, w, prt).float().softmax(-1)[0].cpu().numpy()
            C[i:i + L] += 1
        p = (P / C).argmax(1); ok = y >= 0
        c += int((p[ok] == y[ok]).sum()); n += int(ok.sum())
    model.train()
    return 100 * c / max(n, 1)


t0, tl, nl = time.time(), 0.0, 0
model.train()
for step in range(start, a.steps):
    x, y, pr = batch()
    x, y, pr = x.to(DEV, non_blocking=True), y.to(DEV), pr.to(DEV)
    with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
        lg = logits(net, x, pr)
        loss = F.cross_entropy(lg.reshape(-1, 5).float(), y.reshape(-1), ignore_index=-1)
    if not torch.isfinite(loss):
        sched.step(); continue
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update(); sched.step()
    tl += float(loss.detach()); nl += 1
    if a.probe and step - start == 19:
        dt = (time.time() - t0) / 20
        print("probe: %.2f s/step, est %.1f h for %d steps" % (dt, dt * a.steps / 3600, a.steps), flush=True)
        sys.exit()
    last = step + 1 == a.steps or (time.time() - t0) / 3600 > a.hours
    if (step + 1) % a.eval == 0 or last:
        acc = evaluate()
        print("step %d loss %.3f held-out acc %.2f lr %.2e [%.1f min]" % (step + 1, tl / max(nl, 1), acc, sched.get_last_lr()[0], (time.time() - t0) / 60), flush=True)
        tl, nl = 0.0, 0
        if acc > best:
            best = acc; torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step + 1, best=best), CK + ".tmp")
        os.replace(CK + ".tmp", CK)
        json.dump(dict(step=step + 1, best=best, last=acc), open(os.path.join(a.out, "progress.json"), "w"))
    if last:
        break
print("PRETRAIN DONE best held-out %.2f" % best, flush=True)
