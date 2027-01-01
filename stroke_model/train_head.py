import argparse, copy, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("fold", type=int)
ap.add_argument("--cache", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--trans", type=float, default=0.3, help="weight of the stage-change auxiliary loss")
ap.add_argument("--d", type=int, default=128)
ap.add_argument("--L", type=int, default=60)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--passes", type=int, default=30)
ap.add_argument("--patience", type=int, default=5)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--ntr", type=int, default=0, help="use only this many training patients (learning curve, Supplementary Fig.)")
ap.add_argument("--test", action="store_true")
a = ap.parse_args()
torch.manual_seed(a.seed); rng = np.random.RandomState(a.seed)
DEV = os.environ.get("HL_DEV", "cuda")
D = "%s/fold%d" % (a.cache, a.fold)
sp = json.load(open(D + "/split.json"))
tr, va, te = sp["tr"], sp["va"], sp["te"]
if a.ntr:
    tr = list(np.random.RandomState(1000 + a.fold).permutation(tr)[:a.ntr])
N = {s: dict(np.load(D + "/SN%d.npz" % s)) for s in tr + va + (te if a.test else [])}
for v in N.values():
    v["f"] = v["f"].astype(np.float32); v["side"] = v["side"].astype(np.float32)
n_f, n_side = N[tr[0]]["f"].shape[1], N[tr[0]]["side"].shape[1]
pw = torch.tensor(float(np.sqrt(1 / np.mean(np.concatenate([N[s]["resp"] for s in tr])) - 1)), device=DEV)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        d = a.d
        self.side = nn.Sequential(nn.Linear(n_side * 2, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.3),
                                  nn.Linear(256, d), nn.LayerNorm(d))
        self.norm = nn.LayerNorm(n_f)
        self.drop = nn.Dropout(0.3)
        self.lstm = nn.LSTM(n_f + d, d, num_layers=1, batch_first=True, bidirectional=True)
        self.stage, self.resp, self.trans = nn.Linear(2 * d, 5), nn.Linear(2 * d, 1), nn.Linear(2 * d, 1)

    def forward(self, f, own, side):
        side = torch.cat([side, torch.cat([torch.zeros_like(side[:, :1]), side[:, 1:] - side[:, :-1]], 1)], -1)
        h = self.drop(self.lstm(self.drop(torch.cat([self.norm(f), self.side(side)], -1)))[0])
        return own + self.stage(h), self.resp(h)[..., 0], self.trans(h)[..., 0]


model = Head().to(DEV)


@torch.no_grad()
def predict(m, s):
    m.eval()
    v = N[s]; n = len(v["y"]); L = min(a.L, n)
    P, c = np.zeros((n, 5), np.float32), np.zeros((n, 1), np.float32)
    for i in sorted(set(list(range(0, n - L + 1, L // 2)) + [n - L])):
        t = lambda k: torch.from_numpy(v[k][i:i + L])[None].to(DEV)
        o, _, _ = m(t("f"), t("own"), t("side"))
        P[i:i + L] += o.softmax(-1)[0].cpu().numpy(); c[i:i + L] += 1
    return P / c


def score(m, subs):
    P = {s: predict(m, s) for s in subs}
    y = np.concatenate([N[s]["y"] for s in subs]); h = np.concatenate([P[s].argmax(1) for s in subs])
    return 100 * float((h == y).mean()), P


win = [(s, i) for s in tr for i in range(0, max(1, len(N[s]["y"]) - a.L + 1))]
steps = sum(len(N[s]["y"]) for s in tr) // (a.L * a.bs)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps * a.passes + 10, pct_start=0.1)
ema = copy.deepcopy(model)
cw = torch.ones(5, device=DEV)
best, best_state, bad = -1.0, None, 0
t0 = time.time()
for ep in range(a.passes):
    model.train()
    for _ in range(steps):
        b = [win[j] for j in rng.randint(0, len(win), a.bs)]
        g = lambda k, dt=torch.float32: torch.from_numpy(np.stack([N[s][k][i:i + a.L] for s, i in b])).to(DEV)
        y = g("y", None)
        o, r, tz = model(g("f"), g("own"), g("side"))
        loss = F.cross_entropy(o.reshape(-1, 5), y.reshape(-1), weight=cw, label_smoothing=0.1) \
            + 0.3 * F.binary_cross_entropy_with_logits(r, g("resp"), pos_weight=pw)
        if a.trans:
            yt = (y[:, 1:] != y[:, :-1]).float()
            loss = loss + a.trans * F.binary_cross_entropy_with_logits(tz[:, 1:], yt, pos_weight=torch.tensor(5.0, device=DEV))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        with torch.no_grad():
            for e, p in zip(ema.parameters(), model.parameters()):
                e.lerp_(p, 0.002)
    acc, _ = score(ema, va)
    if acc > best:
        best, best_state, bad = acc, copy.deepcopy(ema.state_dict()), 0
    else:
        bad += 1
    print("pass %d val %.2f (best %.2f) [%.1f min]" % (ep + 1, acc, best, (time.time() - t0) / 60), flush=True)
    if bad >= a.patience:
        break
OUT = os.environ.get("HL_OUT_ROOT", os.path.dirname(os.path.abspath(__file__))) + "/%s/fold%d" % (a.tag, a.fold)
os.makedirs(OUT, exist_ok=True)
model.load_state_dict(best_state)
torch.save({k: v.cpu() for k, v in best_state.items()}, OUT + "/head.pt")
res = dict(va=best, args=vars(a))
_, Pv = score(model, va)
np.savez_compressed(OUT + "/val_probs.npz", **{"SN%d" % s: Pv[s] for s in va})
if a.test:
    acc, P = score(model, te)
    res["te"] = acc
    np.savez_compressed(OUT + "/test_probs.npz", **{"SN%d" % s: p for s, p in P.items()})
json.dump(res, open(OUT + "/result.json", "w"), indent=1)
print("RESULT fold %d val %.2f%s" % (a.fold, best, (" test %.2f" % res["te"]) if a.test else " (validation only)"), flush=True)
