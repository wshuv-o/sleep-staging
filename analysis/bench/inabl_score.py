import json, sys, numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score
from scipy.stats import wilcoxon
R = "stroke_model"; D = sys.argv[1]; layout = sys.argv[2]
comp = sys.argv[3:]
GROUPS = [[31,61],[15,28,38],[5,17],[29,46],[53,89],[4,26],[30,56],[92,93],[12,22],[2,57,59],[74,75],[49,50]]
pid = {s: min(g) for g in GROUPS for s in g}
fa, fk, ff, rec = [], [], [], {}
for k in range(10):
    d = D + ("/f%d" % k if layout == "flat" else "/fold%d" % k)
    sp = json.load(open(R + "/cache_ftf/fold%d/split.json" % k)); P = np.load(d + "/test_probs.npz")
    if layout == "flat":
        s2 = json.load(open(d + "/split.json")); assert sorted(s2["te"]) == sorted(sp["te"]) and sorted(s2["va"]) == sorted(sp["va"]), k
    ys, hs = [], []
    for s in sp["te"]:
        y = np.load(R + "/cache_ftf/fold%d/SN%d.npz" % (k, s))["y"].astype(int); h = P["SN%d" % s].argmax(1); assert len(y) == len(h)
        ys.append(y); hs.append(h); rec[s] = (k, 100 * (y == h).mean())
    y, h = np.concatenate(ys), np.concatenate(hs)
    fa.append(100 * (y == h).mean()); fk.append(cohen_kappa_score(y, h)); ff.append(f1_score(y, h, average="macro"))
sd = lambda v: np.std(v, ddof=1)
print("TEST acc %.2f±%.2f mF1 %.3f±%.3f k %.3f±%.3f | folds %s" % (np.mean(fa), sd(fa), np.mean(ff), sd(ff), np.mean(fk), sd(fk), " ".join("%.2f" % v for v in fa)))
if comp:
    Z = comp[0]; m = comp[1]; diff, fb = {}, []
    for k in range(10):
        z = np.load(Z + "/%s_fold%d.npz" % (m, k)); A = []
        for n in [n for n in z.files if n.startswith("SN")]:
            s = int(n[2:]); yb = z["Y" + n[2:]].astype(int); hb = z[n].argmax(1); A.append(hb == yb); diff[s] = rec[s][1] - 100 * (hb == yb).mean()
        fb.append(100 * np.concatenate(A).mean())
    dv = np.array(list(diff.values())); pp = {}
    for s, v in diff.items(): pp.setdefault(pid.get(s, s), []).append(v)
    pv = np.array([np.mean(v) for v in pp.values()])
    print("vs %s %.2f: folds %d/10, recordings %d/%d p=%.1e, patients %d/%d p=%.1e" % (m, np.mean(fb), sum(a > b for a, b in zip(fa, fb)), (dv > 0).sum(), len(dv), wilcoxon(dv).pvalue, (pv > 0).sum(), len(pv), wilcoxon(pv).pvalue))
